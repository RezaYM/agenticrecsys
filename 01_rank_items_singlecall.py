"""
Single-agent baseline for next-item recommendation ranking.

For each user in a processed dataset (built by pulic_data/01_userdata_construction*.py)
this script:
  - builds a ranking prompt from the user's purchase history and the recall set,
    using product TITLES (semantically meaningful) rather than opaque ASINs,
  - asks one LLM to rank the candidates (returns ranked candidate numbers),
  - scores the ranking against the held-out true next item, and
  - logs recommendation-quality, cost, and latency metrics for later comparison.

Why titles + numbered candidates: an LLM cannot reason about opaque IDs like
"B00JHONN1S"; it ranks by what the titles tell it. The model returns candidate
NUMBERS (1..N), which we map back to ASINs for scoring -- robust to long or
duplicate titles.

Metrics (single positive per user, N candidates):
  - MRR, HitRate@k, NDCG@k, and -- for completeness -- Recall@k, MAP@k.
    With exactly one relevant item, Recall@k == HitRate@k and MAP@k == truncated MRR.
  - Cost: prompt/completion tokens, number of LLM calls, estimated USD.
  - Latency: per-call seconds (mean / p50 / p95 / p99).
  - Reliability: fraction of calls whose output had to be repaired.

Outputs (under pulic_data/results/):
  - peruser/single_agent__<model>__<category>.jsonl  (one row per user)
  - summary.csv                                       (one row per run, appended)

Requirements: OPENAI_API_KEY in the environment. Optional OPENAI_MODEL override.

Usage:
  python rank_items.py --category all
  python rank_items.py --category All_Beauty --limit 20
  python rank_items.py --category Gift_Cards --model gpt-4o-mini --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from openai import OpenAI

# UTF-8 console (product titles contain unicode).
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

# ----------------------------------------------------------------------------- paths
BASE_DIR = Path(__file__).resolve().parent
# Read the fixed sampled subset (built by pulic_data/02_sample.py).
PROCESSED_DIR = Path(os.getenv("MASCRS_SAMPLE_DIR")) if os.getenv("MASCRS_SAMPLE_DIR") \
    else BASE_DIR / "pulic_data" / "processed_data_sample"
RESULTS_DIR = Path(os.getenv("MASCRS_RESULTS_DIR")) if os.getenv("MASCRS_RESULTS_DIR") \
    else BASE_DIR / "pulic_data" / "results_100samples"
DATASET_PREFIX = "user_dataset_2023_"

DEFAULT_MODEL = os.getenv("OPENAI_MODEL") or os.getenv("OPENAI_DEFAULT_MODEL") or "gpt-4o-mini"
DEFAULT_KS = (1, 5, 10)
_CALL_SLEEP = 0.0  # seconds to pause after each LLM call; set from --sleep in main

# Approximate USD per 1M tokens (input, output). Estimate only -- prices change.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-5-mini": (0.25, 2.00),  # rough placeholder -- update with real pricing
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}

SYSTEM_PROMPT = (
    "You are a next-item recommendation ranking engine. "
    "Given a user's purchase history (product titles, chronological) and a numbered "
    "list of candidate products, rank ALL candidates from most to least likely to be "
    "the user's next purchase. "
    'Respond ONLY with JSON of the form {"ranking": [list of candidate numbers]}, '
    "each candidate number appearing exactly once, most likely first."
)


# ----------------------------------------------------------------------------- prompt
def build_messages(title_hist: list[str], recall_titles: list[str]) -> list[dict]:
    """Build the chat messages: history as titles, candidates as a numbered list."""
    hist_lines = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(title_hist))
    cand_lines = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(recall_titles))
    user = (
        "User purchase history (oldest to newest):\n"
        f"{hist_lines}\n\n"
        "Candidate products (rank all of these):\n"
        f"{cand_lines}\n\n"
        f"Return JSON {{\"ranking\": [...]}} with the {len(recall_titles)} candidate "
        "numbers ordered from most to least likely to be the next purchase."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_ranking(content: str, n: int) -> tuple[list[int], bool]:
    """Parse candidate numbers from model output; repair to a full permutation of 1..n.

    Returns (ranking, valid) where ranking is a permutation of 1..n and valid is
    True only if the model already returned a clean permutation.
    """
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
    # Repair: append any missing candidate numbers so every user still gets a rank.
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
        out[f"Recall@{k}"] = hit              # == HitRate@k for a single positive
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
    """Nearest-rank percentile (pct in [0, 100])."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(pct / 100.0 * len(s)) - 1))
    return s[idx]


# ----------------------------------------------------------------------------- model call
def rank_one(
    client: OpenAI,
    model: str,
    title_hist: list[str],
    recall_titles: list[str],
    temperature: float,
    max_retries: int = 4,
) -> dict[str, Any]:
    """Call the LLM once; return ranking, validity, latency, and token usage."""
    n = len(recall_titles)
    messages = build_messages(title_hist, recall_titles)
    last_err = None
    for attempt in range(max_retries):
        start = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {"response_format": {"type": "json_object"}}
            # gpt-5 reasoning models only accept the default temperature (1);
            # sending temperature=0 errors, so omit it for those models.
            if not model.startswith("gpt-5"):
                kwargs["temperature"] = temperature
            resp = client.chat.completions.create(
                model=model, messages=messages, **kwargs
            )
            latency = time.perf_counter() - start
            content = resp.choices[0].message.content or ""
            ranking, valid = parse_ranking(content, n)
            usage = resp.usage
            if _CALL_SLEEP:
                time.sleep(_CALL_SLEEP)  # gentle pacing between calls
            return {
                "ranking": ranking,
                "valid_output": valid,
                "latency_s": latency,
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "error": None,
            }
        except Exception as exc:  # transient API / rate-limit errors -> backoff
            last_err = str(exc)
            if "per day" in last_err.lower() or "rpd" in last_err.lower():
                break  # daily request cap will not clear by retrying
            time.sleep(min(2 ** attempt, 8))
    # Exhausted retries: identity ranking so the run still completes.
    return {
        "ranking": list(range(1, n + 1)),
        "valid_output": False,
        "latency_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "error": last_err,
    }


# ----------------------------------------------------------------------------- dataset run
def load_dataset(path: Path) -> list[dict]:
    """Load a processed jsonl dataset, skipping blank lines (empty datasets -> [])."""
    records: list[dict] = []
    if not path.exists() or path.stat().st_size == 0:
        return records
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def evaluate_record(rec: dict, ranking: list[int], ks: tuple[int, ...]) -> dict:
    """Map the ranked candidate numbers back to ASINs and score against the target."""
    recall_asins = rec["recall_asins"]
    target_asin = rec["target_asin"]
    target_cand = recall_asins.index(target_asin) + 1     # candidate number of target
    target_rank = ranking.index(target_cand) + 1          # its position in the ranking
    ranking_asins = [recall_asins[c - 1] for c in ranking]
    metrics = metric_set(target_rank, ks)
    return {
        "target_cand": target_cand,
        "target_rank": target_rank,
        "ranking_asins": ranking_asins,
        **metrics,
    }


def run_category(
    client: OpenAI,
    category: str,
    records: list[dict],
    model: str,
    temperature: float,
    workers: int,
    ks: tuple[int, ...],
    peruser_path: Path,
) -> dict | None:
    """Evaluate one category; write per-user log; return aggregate summary."""
    if not records:
        print(f"[{category}] empty dataset -- skipped")
        return None

    n_candidates = len(records[0]["recall_asins"])
    print(f"[{category}] {len(records)} users, model={model}, workers={workers} ...")

    rows: list[dict] = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_rec = {
            pool.submit(
                rank_one, client, model, rec["title_hist"], rec["recall_titles"], temperature
            ): rec
            for rec in records
        }
        for future in as_completed(future_to_rec):
            rec = future_to_rec[future]
            call = future.result()
            scored = evaluate_record(rec, call["ranking"], ks)
            rows.append(
                {
                    "reviewerID": rec["reviewerID"],
                    "category": category,
                    "model": model,
                    "target_asin": rec["target_asin"],
                    "valid_output": call["valid_output"],
                    "latency_s": call["latency_s"],
                    "prompt_tokens": call["prompt_tokens"],
                    "completion_tokens": call["completion_tokens"],
                    "error": call["error"],
                    **scored,
                }
            )
            done += 1
            if done % 50 == 0 or done == len(records):
                print(f"  [{category}] {done}/{len(records)}")

    # Write per-user log.
    peruser_path.parent.mkdir(parents=True, exist_ok=True)
    with open(peruser_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Aggregate.
    latencies = [r["latency_s"] for r in rows if r["latency_s"] > 0]
    pin, pout = PRICES.get(model, (0.0, 0.0))
    total_prompt = sum(r["prompt_tokens"] for r in rows)
    total_completion = sum(r["completion_tokens"] for r in rows)
    n_invalid = sum(1 for r in rows if not r["valid_output"])

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": "single_agent",
        "model": model,
        "category": category,
        "n_users": len(rows),
        "n_invalid": n_invalid,
        "invalid_rate": round(n_invalid / len(rows), 4),
        "candidates_n": n_candidates,
        "MRR": round(mean(r["RR"] for r in rows), 4),
    }
    for k in ks:
        for m in ("HitRate", "NDCG", "Recall", "MAP"):
            summary[f"{m}@{k}"] = round(mean(r[f"{m}@{k}"] for r in rows), 4)
    summary["latency_mean_s"] = round(mean(latencies), 3) if latencies else 0.0
    summary["latency_p50_s"] = round(percentile(latencies, 50), 3)
    summary["latency_p95_s"] = round(percentile(latencies, 95), 3)
    summary["latency_p99_s"] = round(percentile(latencies, 99), 3)
    summary["total_prompt_tokens"] = total_prompt
    summary["total_completion_tokens"] = total_completion
    summary["total_calls"] = len(rows)
    summary["est_cost_usd"] = round(total_prompt / 1e6 * pin + total_completion / 1e6 * pout, 4)

    print(
        f"[{category}] MRR={summary['MRR']}  HitRate@1={summary['HitRate@1']}  "
        f"NDCG@10={summary['NDCG@10']}  est_cost=${summary['est_cost_usd']}  "
        f"invalid={n_invalid}"
    )
    return summary


# ----------------------------------------------------------------------------- summary csv
def append_summary(summary_path: Path, rows: list[dict]) -> None:
    """Append summary rows to the shared results/summary.csv (write header if new)."""
    if not rows:
        return
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    # Union of keys keeps the schema stable even if new metrics are added later.
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    existing = summary_path.exists()
    # If the file exists, keep its header; extend with any new fields.
    if existing:
        with open(summary_path, newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            header = next(reader, [])
        for key in fieldnames:
            if key not in header:
                header.append(key)
        fieldnames = header
    with open(summary_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not existing:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ----------------------------------------------------------------------------- main
def discover_categories() -> list[str]:
    return sorted(
        p.name[len(DATASET_PREFIX):-len(".jsonl")]
        for p in PROCESSED_DIR.glob(f"{DATASET_PREFIX}*.jsonl")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Single-agent ranking baseline + metrics.")
    parser.add_argument("--category", default="all",
                        help="Category name, or 'all' for every processed dataset.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0,
                        help="Max users per category (0 = all). Useful for smoke tests.")
    parser.add_argument("--k", default="1,5,10", help="Comma-separated cutoffs.")
    parser.add_argument("--tag", default="",
                        help="Suffix for results files (e.g. sub100 -> summary_sub100.csv).")
    parser.add_argument("--sleep", type=float, default=0.0,
                        help="Seconds to pause after each LLM call (gentle pacing).")
    args = parser.parse_args()

    global _CALL_SLEEP
    _CALL_SLEEP = args.sleep

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set.")

    ks = tuple(int(x) for x in args.k.split(","))
    categories = discover_categories() if args.category.lower() == "all" else [args.category]
    if not categories:
        raise SystemExit(f"No datasets found under {PROCESSED_DIR}")

    # max_retries=0 stops the SDK's own retries from amplifying a request storm;
    # timeout keeps a call from hanging forever.
    client = OpenAI(timeout=30.0, max_retries=0)
    summary_rows: list[dict] = []
    seen_baseline: set[int] = set()

    for category in categories:
        path = PROCESSED_DIR / f"{DATASET_PREFIX}{category}.jsonl"
        records = load_dataset(path)
        if args.limit > 0:
            records = records[: args.limit]

        suffix = f"__{args.tag}" if args.tag else ""
        peruser_path = RESULTS_DIR / "peruser" / f"single_agent__{args.model}__{category}{suffix}.jsonl"
        summary = run_category(
            client, category, records, args.model, args.temperature,
            args.workers, ks, peruser_path,
        )
        if summary is None:
            continue
        summary_rows.append(summary)

        # One random-baseline reference row per candidate-set size, for context.
        n_cand = summary["candidates_n"]
        if n_cand not in seen_baseline:
            seen_baseline.add(n_cand)
            base = random_baseline(n_cand, ks)
            base_row = {
                "timestamp": summary["timestamp"], "method": "random_baseline",
                "model": "-", "category": f"(reference, N={n_cand})",
                "n_users": 0, "n_invalid": 0, "invalid_rate": 0.0, "candidates_n": n_cand,
            }
            base_row.update({m: round(v, 4) for m, v in base.items()})
            summary_rows.append(base_row)

    summary_name = f"summary_{args.tag}.csv" if args.tag else "summary.csv"
    append_summary(RESULTS_DIR / summary_name, summary_rows)

    print("\n========== Run summary ==========")
    for row in summary_rows:
        if row["method"] == "single_agent":
            print(f"  {row['category']:26s} n={row['n_users']:>4}  "
                  f"MRR={row['MRR']}  HitRate@1={row['HitRate@1']}  "
                  f"HitRate@5={row['HitRate@5']}  NDCG@10={row['NDCG@10']}  "
                  f"${row['est_cost_usd']}")
    print(f"\nResults -> {RESULTS_DIR}\\{summary_name}  (+ peruser/*.jsonl)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
