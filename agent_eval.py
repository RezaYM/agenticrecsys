"""
Shared evaluation harness for the MASCRS ranking pipelines.

Provides everything common to the single-agent and multi-agent rankers so they
are scored identically and write comparable rows into pulic_data/results/:
  - dataset loading (processed user_dataset_2023_*.jsonl),
  - the title-based ranking prompt (rank by product TITLES, return candidate NUMBERS),
  - robust output parsing/repair,
  - recommendation-quality metrics (MRR / HitRate@k / NDCG@k / Recall@k / MAP@k),
  - cost (tokens, LLM calls, est. USD) and latency (per-query, sequential + parallel),
  - results logging (peruser/*.jsonl + an appended, schema-stable summary.csv).

A pipeline is a function `pipeline(client, model, record, temperature) -> dict` with:
  ranking          : list[int]  final ranked candidate numbers (1..N)
  agent_calls      : list[dict]  one per LLM call: prompt_tokens, completion_tokens, latency_s, role
  stage_latencies  : list[float] critical-path latency per sequential stage
                                 (a parallel stage, e.g. M evaluators, contributes max())
  valid_output     : bool        did the final ranking parse cleanly
  error            : str | None
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from openai import OpenAI

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

# Set when the daily request quota is hit so all in-flight calls stop fast,
# instead of retry-storming (which wastes whatever quota remains).
_ABORT = threading.Event()

# Optional pause (seconds) after every successful LLM call, to pace requests
# gently. Note: this throttles requests-per-minute, not the requests-per-DAY cap.
_CALL_SLEEP = 0.0


def set_call_sleep(seconds: float) -> None:
    """Set the post-call throttle (seconds) applied after each successful LLM call."""
    global _CALL_SLEEP
    _CALL_SLEEP = max(0.0, float(seconds))


def _is_daily_quota(message: str) -> bool:
    m = (message or "").lower()
    return "per day" in m or "requests per day" in m or "rpd" in m


# ----------------------------------------------------------------------------- config
BASE_DIR = Path(__file__).resolve().parent
# Read the fixed sampled subset (built by data/03_build_category_2023.py and
# data/04_random_sample.py) so all pipelines evaluate the same users.
# MASCRS_SAMPLE_DIR / MASCRS_RESULTS_DIR let a runner redirect to an alternate
# sample set without touching any pipeline code.
PROCESSED_DIR = Path(os.getenv("MASCRS_SAMPLE_DIR")) if os.getenv("MASCRS_SAMPLE_DIR") \
    else BASE_DIR / "data" / "processed_data_sample"
RESULTS_DIR = Path(os.getenv("MASCRS_RESULTS_DIR")) if os.getenv("MASCRS_RESULTS_DIR") \
    else BASE_DIR / "data" / "results"
DATASET_PREFIX = "user_dataset_2023_"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL") or os.getenv("OPENAI_DEFAULT_MODEL") or "gpt-4o-mini"
DEFAULT_KS = (1, 5, 10)

# Approximate USD per 1M tokens (input, output). Estimate only -- prices change.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-5-mini": (0.25, 2.00),  # $0.25/$2.00 per 1M in/out -- OpenAI API pricing, retrieved May 2026
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}

# ----------------------------------------------------------------------------- prompts
RANKER_SYSTEM_PROMPT = (
    "You are a next-item recommendation ranking engine. "
    "Given a user's purchase history (product titles, chronological) and a numbered "
    "list of candidate products, rank ALL candidates from most to least likely to be "
    "the user's next purchase. "
    'Respond ONLY with JSON of the form {"ranking": [list of candidate numbers]}, '
    "each candidate number appearing exactly once, most likely first."
)

PLANNER_SYSTEM_PROMPT = (
    "You are a planning agent for next-item recommendation. In 3-6 brief, high-level "
    "steps, outline how to infer the user's next purchase from their history and the "
    "candidates. Output only the short steps -- no detailed reasoning, no ranking."
)

PROFILER_SYSTEM_PROMPT = (
    "You are a user-profiling agent for recommendation. Given a user's purchase "
    "history (product titles, chronological), summarize in 1-3 sentences what kinds "
    "of products this user tends to want: their interests, preferred categories, "
    "attributes (brand, scent, format, size), and any price/quality signals. Be "
    "specific and concise. Output only the profile -- no preamble, no candidate list, "
    "no ranking."
)

EVALUATOR_SYSTEM_PROMPT = (
    "You are an evaluation agent reviewing a next-item recommendation ranking. Given "
    "the user's purchase history and a candidate ranking (best first), point out likely "
    "mistakes and suggest concrete improvements (which candidates should move up or down "
    "and why). Be concise: at most 6 short bullet points. Do NOT output a full ranking."
)

ARBITRATOR_SYSTEM_PROMPT = (
    "You are an arbitrator agent. Given several evaluators' feedback on a ranking, "
    "synthesize ONE concise, actionable verdict (at most 6 bullet points) telling the "
    "ranking agent how to improve. Do NOT output a full ranking."
)

# v2 evaluator: may APPROVE an already-good ranking instead of being forced to
# manufacture criticism. Used by the *_v2 pipelines; v1 prompts above are unchanged.
EVALUATOR_SYSTEM_PROMPT_V2 = (
    "You are an evaluation agent reviewing a next-item recommendation ranking. Given "
    "the user's purchase history and a candidate ranking (best first), first decide "
    "whether the ranking is already good. If it is reasonable, APPROVE it as-is -- do "
    "not invent problems. Only ask to revise if you see a concrete, likely mistake. "
    'Respond ONLY with JSON: {"verdict": "approve" | "revise", "feedback": "<concise '
    'reasons / which candidates to move and why; empty if approving>"}. '
    "Keep feedback to at most 6 short bullet points."
)

# v3 evaluator: approval is the DEFAULT. Revising requires naming a specific
# misranked candidate AND a low confidence that the ranking is already good. The
# pipeline reranks only when verdict == "revise", a candidate is named, and
# confidence < threshold. Used by the *_v3 pipelines.
EVALUATOR_SYSTEM_PROMPT_V3 = (
    "You are an evaluation agent reviewing a next-item recommendation ranking. "
    "Approval is the default: assume the ranking is good unless you can point to a "
    "SPECIFIC candidate that is clearly misranked. Do NOT invent problems or nitpick "
    "small reorderings. Only ask to revise if you can name at least one candidate "
    "number that is clearly in the wrong position and say where it should go. "
    "Also report your confidence (0.0-1.0) that the current ranking is already good. "
    'Respond ONLY with JSON: {"verdict": "approve" | "revise", '
    '"confidence_good": <float 0..1>, "bad_candidate": <candidate number or null>, '
    '"feedback": "<concise: which candidate to move and where; empty if approving>"}.'
)


def format_history(title_hist: list[str]) -> str:
    return "\n".join(f"{i + 1}. {t}" for i, t in enumerate(title_hist))


def format_candidates(recall_titles: list[str]) -> str:
    return "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(recall_titles))


def ranking_str(ranking: list[int], recall_titles: list[str]) -> str:
    return "\n".join(
        f"{pos + 1}. [{c}] {recall_titles[c - 1]}" for pos, c in enumerate(ranking)
    )


def ranker_messages(
    title_hist: list[str], recall_titles: list[str], guidance: dict | None = None
) -> list[dict]:
    """Ranker prompt: history + numbered candidates + optional named guidance blocks."""
    parts = [
        "User purchase history (oldest to newest):",
        format_history(title_hist),
        "",
        "Candidate products (rank all of these):",
        format_candidates(recall_titles),
        "",
    ]
    for label, text in (guidance or {}).items():
        if text:
            parts.append(f"{label}:\n{text}\n")
    parts.append(
        f'Return JSON {{"ranking": [...]}} with the {len(recall_titles)} candidate '
        "numbers ordered from most to least likely to be the next purchase."
    )
    return [
        {"role": "system", "content": RANKER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(parts)},
    ]


def planner_user(title_hist: list[str], recall_titles: list[str]) -> str:
    return (
        f"User purchase history (oldest to newest):\n{format_history(title_hist)}\n\n"
        f"Candidate products:\n{format_candidates(recall_titles)}\n\n"
        "Provide the plan now."
    )


def profiler_user(title_hist: list[str]) -> str:
    """User message for the profiler: history only (it does not see the candidates)."""
    return (
        f"User purchase history (oldest to newest):\n{format_history(title_hist)}\n\n"
        "Summarize what kinds of products this user tends to want."
    )


def evaluator_user(title_hist: list[str], recall_titles: list[str], ranking: list[int]) -> str:
    return (
        f"User purchase history (oldest to newest):\n{format_history(title_hist)}\n\n"
        f"Candidates:\n{format_candidates(recall_titles)}\n\n"
        f"Current ranking (best first):\n{ranking_str(ranking, recall_titles)}\n\n"
        "Give concise feedback to improve the ranking."
    )


def arbitrator_user(
    title_hist: list[str], recall_titles: list[str], ranking: list[int], opinions: str
) -> str:
    return (
        f"User purchase history (oldest to newest):\n{format_history(title_hist)}\n\n"
        f"Candidates:\n{format_candidates(recall_titles)}\n\n"
        f"Current ranking (best first):\n{ranking_str(ranking, recall_titles)}\n\n"
        f"Evaluator opinions:\n{opinions}\n\n"
        "Provide one synthesized verdict to improve the ranking."
    )


def evaluator_user_v2(title_hist: list[str], recall_titles: list[str], ranking: list[int]) -> str:
    """User message for the v2 evaluator: neutral wording that allows approval."""
    return (
        f"User purchase history (oldest to newest):\n{format_history(title_hist)}\n\n"
        f"Candidates:\n{format_candidates(recall_titles)}\n\n"
        f"Current ranking (best first):\n{ranking_str(ranking, recall_titles)}\n\n"
        "Decide whether this ranking is already good. Approve it if so; otherwise give "
        "concise feedback on what to change."
    )


def parse_verdict(content: str) -> tuple[str, str]:
    """Parse a v2 evaluator response into (verdict, feedback).

    verdict is 'approve' or 'revise'. Defaults to 'revise' when unparseable, so an
    unclear evaluator behaves conservatively (like v1) rather than skipping review.
    """
    verdict, feedback = "revise", (content or "").strip()
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            v = str(data.get("verdict", "")).strip().lower()
            if v in ("approve", "revise"):
                verdict = v
            feedback = str(data.get("feedback", "")).strip()
            return verdict, feedback
    except (json.JSONDecodeError, TypeError):
        pass
    low = (content or "").lower()
    if "approve" in low and "revise" not in low:
        verdict = "approve"
    return verdict, feedback


def eval_call_v2(client, model, title_hist, recall_titles, ranking, temperature):
    """Run the v2 evaluator (JSON mode). Returns (verdict, feedback, call_record)."""
    call = call_llm(
        client, model,
        [{"role": "system", "content": EVALUATOR_SYSTEM_PROMPT_V2},
         {"role": "user", "content": evaluator_user_v2(title_hist, recall_titles, ranking)}],
        temperature, role="evaluator", json_mode=True,
    )
    verdict, feedback = parse_verdict(call["content"])
    return verdict, feedback, call


def evaluator_user_v3(title_hist: list[str], recall_titles: list[str], ranking: list[int]) -> str:
    """User message for the v3 evaluator: approval-by-default, name a candidate to revise."""
    return (
        f"User purchase history (oldest to newest):\n{format_history(title_hist)}\n\n"
        f"Candidates:\n{format_candidates(recall_titles)}\n\n"
        f"Current ranking (best first):\n{ranking_str(ranking, recall_titles)}\n\n"
        "Approve unless a specific candidate is clearly misranked. If revising, name "
        "the candidate number and where it should go, and report your confidence the "
        "ranking is already good."
    )


def parse_verdict_v3(content: str) -> tuple[str, float, object, str]:
    """Parse a v3 evaluator response into (verdict, confidence_good, bad_candidate, feedback).

    Defaults are conservative-toward-approval: if unparseable, confidence is treated
    as high (1.0) and bad_candidate as None, so the gate keeps the ranking rather than
    reranking on a malformed reply.
    """
    verdict, conf, bad, feedback = "approve", 1.0, None, (content or "").strip()
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            v = str(data.get("verdict", "")).strip().lower()
            if v in ("approve", "revise"):
                verdict = v
            try:
                conf = float(data.get("confidence_good", 1.0))
            except (TypeError, ValueError):
                conf = 1.0
            bad = data.get("bad_candidate", None)
            feedback = str(data.get("feedback", "")).strip()
    except (json.JSONDecodeError, TypeError):
        pass
    return verdict, conf, bad, feedback


def eval_call_v3(client, model, title_hist, recall_titles, ranking, temperature, threshold):
    """Run the v3 evaluator and apply the gate.

    Reranks only when ALL hold: verdict == 'revise', a valid candidate number is
    named, and confidence_good < threshold. Returns (do_rerank, feedback, conf, call).
    """
    call = call_llm(
        client, model,
        [{"role": "system", "content": EVALUATOR_SYSTEM_PROMPT_V3},
         {"role": "user", "content": evaluator_user_v3(title_hist, recall_titles, ranking)}],
        temperature, role="evaluator", json_mode=True,
    )
    verdict, conf, bad, feedback = parse_verdict_v3(call["content"])
    n = len(recall_titles)
    named = False
    try:
        named = bad is not None and 1 <= int(bad) <= n
    except (TypeError, ValueError):
        named = False
    do_rerank = (verdict == "revise") and named and (conf < threshold)
    return do_rerank, feedback, conf, call


# ----------------------------------------------------------------------------- parsing
def parse_ranking(content: str, n: int) -> tuple[list[int], bool]:
    """Parse candidate numbers; repair to a full permutation of 1..n. Returns (ranking, valid)."""
    import re

    arr: list = []
    try:
        data = json.loads(content)
        if isinstance(data, dict) and "ranking" in data:
            arr = data["ranking"]
        elif isinstance(data, list):
            arr = data
    except (json.JSONDecodeError, TypeError):
        match = re.search(r"\[[\s\S]*?\]", content or "")
        if match:
            arr = re.findall(r"-?\d+", match.group(0))

    seen, ordered = set(), []
    for x in arr:
        try:
            v = int(x)
        except (TypeError, ValueError):
            continue
        if 1 <= v <= n and v not in seen:
            seen.add(v)
            ordered.append(v)

    valid = len(ordered) == n
    if not valid:
        for v in range(1, n + 1):
            if v not in seen:
                ordered.append(v)
    return ordered, valid


# ----------------------------------------------------------------------------- metrics
def metric_set(rank: int, ks: tuple[int, ...]) -> dict[str, float]:
    """Per-user metrics given the 1-based rank of the single relevant item."""
    out: dict[str, float] = {"RR": 1.0 / rank}
    for k in ks:
        hit = 1.0 if rank <= k else 0.0
        out[f"HitRate@{k}"] = hit
        out[f"NDCG@{k}"] = (1.0 / math.log2(rank + 1)) if rank <= k else 0.0
        out[f"Recall@{k}"] = hit                       # == HitRate@k (single positive)
        out[f"MAP@{k}"] = (1.0 / rank) if rank <= k else 0.0  # == truncated RR
    return out


def random_baseline(n: int, ks: tuple[int, ...]) -> dict[str, float]:
    """Analytic metrics for a uniformly random ranking of n candidates."""
    ranks = range(1, n + 1)
    agg: dict[str, float] = {"MRR": mean(1.0 / r for r in ranks)}
    for k in ks:
        agg[f"HitRate@{k}"] = min(k, n) / n
        agg[f"NDCG@{k}"] = mean((1.0 / math.log2(r + 1)) if r <= k else 0.0 for r in ranks)
        agg[f"Recall@{k}"] = min(k, n) / n
        agg[f"MAP@{k}"] = mean((1.0 / r) if r <= k else 0.0 for r in ranks)
    return agg


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(pct / 100.0 * len(s)) - 1))
    return s[idx]


# ----------------------------------------------------------------------------- data
def load_dataset(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.exists() or path.stat().st_size == 0:
        return records
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def discover_categories() -> list[str]:
    return sorted(
        p.name[len(DATASET_PREFIX):-len(".jsonl")]
        for p in PROCESSED_DIR.glob(f"{DATASET_PREFIX}*.jsonl")
    )


def evaluate_record(rec: dict, ranking: list[int], ks: tuple[int, ...]) -> dict:
    """Map ranked candidate numbers back to ASINs and score against the target."""
    recall_asins = rec["recall_asins"]
    target_cand = recall_asins.index(rec["target_asin"]) + 1
    target_rank = ranking.index(target_cand) + 1
    return {"target_rank": target_rank, **metric_set(target_rank, ks)}


# ----------------------------------------------------------------------------- llm calls
def call_llm(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float,
    role: str,
    json_mode: bool = False,
    max_retries: int = 4,
) -> dict:
    """One chat completion with retry/backoff; records tokens, latency, and role.

    If the daily request quota is hit, sets the global abort flag so the rest of
    the run drains immediately instead of retry-storming a dead cap.
    """
    empty = {
        "role": role, "content": "", "prompt_tokens": 0, "completion_tokens": 0,
        "latency_s": 0.0, "error": None,
    }
    if _ABORT.is_set():
        return {**empty, "error": "skipped (daily quota reached)"}
    last_err = None
    for attempt in range(max_retries):
        start = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {}
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            # gpt-5 reasoning models only accept the default temperature (1);
            # sending temperature=0 errors, so omit it for those models.
            if not model.startswith("gpt-5"):
                kwargs["temperature"] = temperature
            resp = client.chat.completions.create(
                model=model, messages=messages, **kwargs
            )
            usage = resp.usage
            result = {
                "role": role,
                "content": resp.choices[0].message.content or "",
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "latency_s": time.perf_counter() - start,
                "error": None,
            }
            if _CALL_SLEEP:
                time.sleep(_CALL_SLEEP)  # gentle pacing between calls
            return result
        except Exception as exc:  # transient API / rate-limit -> backoff
            last_err = str(exc)
            if _is_daily_quota(last_err):
                _ABORT.set()  # a daily cap will not clear by retrying
                break
            time.sleep(min(2 ** attempt, 8))
    return {**empty, "error": last_err}


def rank_call(
    client: OpenAI,
    model: str,
    title_hist: list[str],
    recall_titles: list[str],
    temperature: float,
    guidance: dict | None = None,
) -> tuple[list[int], bool, dict]:
    """A ranking LLM call; returns (ranking, valid, call_record)."""
    call = call_llm(
        client, model, ranker_messages(title_hist, recall_titles, guidance),
        temperature, role="ranker", json_mode=True,
    )
    ranking, valid = parse_ranking(call["content"], len(recall_titles))
    return ranking, valid, call


def text_call(
    client: OpenAI, model: str, system: str, user: str, temperature: float, role: str
) -> tuple[str, dict]:
    """A free-text agent call (planner / evaluator / arbitrator); returns (text, call_record)."""
    call = call_llm(
        client, model,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature, role=role, json_mode=False,
    )
    return call["content"].strip(), call


# ----------------------------------------------------------------------------- harness
def _safe_pipeline(pipeline_fn, client, model, rec, temperature) -> dict:
    try:
        return pipeline_fn(client, model, rec, temperature)
    except Exception as exc:  # one user's failure must not kill the run
        n = len(rec["recall_titles"])
        return {
            "ranking": list(range(1, n + 1)), "agent_calls": [],
            "stage_latencies": [0.0], "valid_output": False, "error": str(exc),
        }


def _aggregate(method, model, category, rows, n_cand, ks) -> dict:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    tp = sum(r["prompt_tokens"] for r in rows)
    tc = sum(r["completion_tokens"] for r in rows)
    seq = [r["latency_seq_s"] for r in rows if r["latency_seq_s"] > 0]
    par = [r["latency_par_s"] for r in rows if r["latency_par_s"] > 0]
    n_invalid = sum(1 for r in rows if not r["valid_output"])

    s = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": method, "model": model, "category": category,
        "n_users": len(rows), "n_invalid": n_invalid,
        "invalid_rate": round(n_invalid / len(rows), 4), "candidates_n": n_cand,
        "avg_calls_per_query": round(mean(r["n_calls"] for r in rows), 2),
        "MRR": round(mean(r["RR"] for r in rows), 4),
    }
    for k in ks:
        for m in ("HitRate", "NDCG", "Recall", "MAP"):
            s[f"{m}@{k}"] = round(mean(r[f"{m}@{k}"] for r in rows), 4)
    s["latency_mean_s"] = round(mean(seq), 3) if seq else 0.0
    s["latency_p50_s"] = round(percentile(seq, 50), 3)
    s["latency_p95_s"] = round(percentile(seq, 95), 3)
    s["latency_p99_s"] = round(percentile(seq, 99), 3)
    s["latency_par_mean_s"] = round(mean(par), 3) if par else 0.0
    s["latency_par_p95_s"] = round(percentile(par, 95), 3)
    s["total_prompt_tokens"] = tp
    s["total_completion_tokens"] = tc
    s["total_calls"] = sum(r["n_calls"] for r in rows)
    s["est_cost_usd"] = round(tp / 1e6 * pin + tc / 1e6 * pout, 4)
    print(
        f"[{method}/{category}] MRR={s['MRR']}  HitRate@1={s['HitRate@1']}  "
        f"NDCG@10={s['NDCG@10']}  calls/q={s['avg_calls_per_query']}  "
        f"${s['est_cost_usd']}  invalid={n_invalid}"
    )
    return s


def _run_category(client, method, pipeline_fn, category, records, model, temperature, workers, ks, tag=""):
    if not records:
        print(f"[{method}/{category}] empty dataset -- skipped")
        return None
    n_cand = len(records[0]["recall_asins"])
    print(f"[{method}/{category}] {len(records)} users, model={model}, workers={workers} ...")

    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_safe_pipeline, pipeline_fn, client, model, rec, temperature): rec
            for rec in records
        }
        for future in as_completed(futures):
            rec = futures[future]
            res = future.result()
            scored = evaluate_record(rec, res["ranking"], ks)
            calls = res["agent_calls"]
            rows.append({
                "reviewerID": rec["reviewerID"], "category": category, "model": model,
                "method": method, "target_asin": rec["target_asin"],
                "valid_output": res["valid_output"], "error": res["error"],
                "n_calls": len(calls),
                "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                "completion_tokens": sum(c["completion_tokens"] for c in calls),
                "latency_seq_s": sum(c["latency_s"] for c in calls),
                "latency_par_s": sum(res["stage_latencies"]),
                **scored,
            })
            done += 1
            if done % 50 == 0 or done == len(records):
                print(f"  [{method}/{category}] {done}/{len(records)}")

    suffix = f"__{tag}" if tag else ""
    peruser = RESULTS_DIR / "peruser" / f"{method}__{model}__{category}{suffix}.jsonl"
    peruser.parent.mkdir(parents=True, exist_ok=True)
    with open(peruser, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return _aggregate(method, model, category, rows, n_cand, ks)


def append_summary(path: Path, new_rows: list[dict]) -> None:
    """Rewrite summary.csv with existing + new rows under the union schema (blanks where missing).

    Robust to schema evolution and dedupes random_baseline rows by candidate count.
    """
    if not new_rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict] = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            existing = list(csv.DictReader(fh))

    all_rows = existing + [{k: ("" if v is None else v) for k, v in r.items()} for r in new_rows]

    # Keep one random-baseline row per candidate count.
    seen_base, deduped = set(), []
    for row in all_rows:
        if row.get("method") == "random_baseline":
            key = str(row.get("candidates_n"))
            if key in seen_base:
                continue
            seen_base.add(key)
        deduped.append(row)

    fieldnames: list[str] = []
    for row in deduped:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in deduped:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def run_benchmark(
    method: str,
    pipeline_fn: Callable,
    *,
    category: str,
    model: str,
    temperature: float,
    workers: int,
    limit: int,
    k: str,
    tag: str = "",
    sleep: float = 0.0,
) -> list[dict]:
    """Run one pipeline over the requested categories and log results."""
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set.")
    _ABORT.clear()
    set_call_sleep(sleep)
    ks = tuple(int(x) for x in k.split(","))
    categories = discover_categories() if category.lower() == "all" else [category]
    if not categories:
        raise SystemExit(f"No datasets found under {PROCESSED_DIR}")

    # max_retries=0 stops the SDK's own retries from multiplying ours into a
    # request storm; timeout keeps a call from hanging forever. 60s gives slower
    # reasoning models (e.g. gpt-5-mini) headroom under concurrency before we retry.
    client = OpenAI(timeout=60.0, max_retries=0)
    summary_rows: list[dict] = []
    seen_baseline: set[int] = set()
    for cat in categories:
        records = load_dataset(PROCESSED_DIR / f"{DATASET_PREFIX}{cat}.jsonl")
        if limit > 0:
            records = records[:limit]
        summary = _run_category(client, method, pipeline_fn, cat, records, model, temperature, workers, ks, tag)
        if summary is not None:
            summary_rows.append(summary)
            n_cand = summary["candidates_n"]
            if n_cand not in seen_baseline:
                seen_baseline.add(n_cand)
                base = random_baseline(n_cand, ks)
                row = {
                    "timestamp": summary["timestamp"], "method": "random_baseline", "model": "-",
                    "category": f"(reference, N={n_cand})", "n_users": 0, "n_invalid": 0,
                    "invalid_rate": 0.0, "candidates_n": n_cand,
                }
                row.update({m: round(v, 4) for m, v in base.items()})
                summary_rows.append(row)
        if _ABORT.is_set():
            print("\n!! Daily API request quota reached -- stopping early; partial "
                  "results saved. Re-run after the quota resets (00:00 UTC).")
            break

    summary_name = f"summary_{tag}.csv" if tag else "summary.csv"
    append_summary(RESULTS_DIR / summary_name, summary_rows)
    print(f"\n========== {method} summary ==========")
    for row in summary_rows:
        if row["method"] != "random_baseline":
            print(f"  {row['category']:26s} n={row['n_users']:>4}  MRR={row['MRR']}  "
                  f"HitRate@1={row['HitRate@1']}  NDCG@10={row['NDCG@10']}  "
                  f"calls/q={row['avg_calls_per_query']}  ${row['est_cost_usd']}")
    print(f"Results -> {RESULTS_DIR}\\{summary_name}  (+ peruser/*.jsonl)")
    return summary_rows


def common_argparser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--category", default="all",
                   help="Category name, or 'all' for every processed dataset.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0,
                   help="Max users per category (0 = all). Useful for smoke tests / subsampling.")
    p.add_argument("--k", default="1,5,10", help="Comma-separated cutoffs.")
    p.add_argument("--tag", default="",
                   help="Suffix for results files (e.g. sub100 -> summary_sub100.csv).")
    p.add_argument("--sleep", type=float, default=0.0,
                   help="Seconds to pause after each LLM call (gentle pacing; use with --workers 1).")
    return p
