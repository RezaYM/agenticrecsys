"""
run_experiments.py -- drive the 7 ranking workflows over the high-diversity /
random (and optional low-diversity) samples, one (dataset, method) at a time,
resumably.

For each dataset it runs the seven pipelines as subprocesses with a fixed config:
    --model gpt-5-mini --workers 10 --k 1,3,5,7,10 --tag gpt5mini
logging into data/results/ (summary_gpt5mini.csv +
peruser/<method>__gpt-5-mini__<cat>__gpt5mini.jsonl).

Resumable: a (dataset, method) is SKIPPED when its per-user log already holds one
row per user with no "daily quota" abort marker, so re-running after a quota reset
continues where it stopped. If a run hits the daily quota the driver stops early
(every later call would just abort too).

Method order runs the single-call baseline (01) LAST so the harness pipelines
(which rewrite summary_gpt5mini.csv with the @3/@7 columns) establish the schema
before 01 appends -- otherwise 01's append-mode writer would ragged-pad the CSV.

Usage:
  python run_experiments.py --sets highdiv                 # 4 cats x highdiv
  python run_experiments.py --sets highdiv,random          # the two paper samples
  python run_experiments.py --datasets Appliances_highdiv,Amazon_Fashion_highdiv
  python run_experiments.py --sets highdiv --dry-run
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
# MASCRS_SAMPLE_DIR / MASCRS_RESULTS_DIR redirect the whole sweep to an alternate
# sample set (e.g. the embedding-diversity one). Child scripts read the same vars.
SAMPLE_DIR = Path(os.getenv("MASCRS_SAMPLE_DIR")) if os.getenv("MASCRS_SAMPLE_DIR") \
    else BASE / "data" / "processed_data_sample"
RESULTS_DIR = Path(os.getenv("MASCRS_RESULTS_DIR")) if os.getenv("MASCRS_RESULTS_DIR") \
    else BASE / "data" / "results"
PERUSER = RESULTS_DIR / "peruser"
PREFIX = "user_dataset_2023_"

MODEL = "gpt-5-mini"
TAG = "gpt5mini"
WORKERS = 10
KS = "1,3,5,7,10"

NEW_CATEGORIES = ["Amazon_Fashion", "Electronics", "Toys_and_Games", "Appliances"]
SETS = ["highdiv", "lowdiv", "random"]

# (code, script, peruser method key). 01 last on purpose (see module docstring).
METHODS = [
    ("02", "02_rank_items_two_agents.py", "two_agent"),
    ("05", "05_two_agents_user_ranker.py", "user_ranker"),
    ("06", "06_rank_items_three_agents_planner_profiler_ranker.py", "planner_profiler_ranker"),
    ("07", "07_planner_3ranker_arbitrator.py", "planner_3ranker_arbitrator"),
    ("08", "08_planner_profiler_3ranker_arbitrator.py", "planner_profiler_3ranker_arbitrator"),
    ("09", "09_2agent_debate.py", "two_agent_debate"),
    ("01", "01_rank_items_singlecall.py", "single_agent"),
]


def n_users(dataset: str) -> int:
    path = SAMPLE_DIR / f"{PREFIX}{dataset}.jsonl"
    if not path.exists():
        return -1
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _rows_tokens(path: Path) -> tuple[int, int, bool]:
    """(n_rows, n_rows_with_tokens>0, saw_quota_marker) for a per-user log."""
    import json
    rows = toks = 0
    quota = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            if "daily quota" in line:
                quota = True
            rows += 1
            try:
                if (json.loads(line).get("prompt_tokens", 0) or 0) > 0:
                    toks += 1
            except Exception:
                pass
    return rows, toks, quota


def is_done(dataset: str, key: str, expected: int) -> bool:
    """Complete == one row/user, no quota marker, and at least one real (token>0)
    call. The token check rejects all-zero-token files left by an API/billing
    failure so a resume re-runs them instead of skipping garbage."""
    path = PERUSER / f"{key}__{MODEL}__{dataset}__{TAG}.jsonl"
    if not path.exists() or expected <= 0:
        return False
    rows, toks, quota = _rows_tokens(path)
    return rows >= expected and toks > 0 and not quota


def run_failed(dataset: str, key: str) -> bool:
    """True if the just-written log signals an API stop: an explicit daily-quota
    marker, or a file that has rows but ZERO with tokens (every call 429'd, e.g.
    insufficient_quota / billing exhausted). Either way every later call would
    fail too, so the driver should stop."""
    path = PERUSER / f"{key}__{MODEL}__{dataset}__{TAG}.jsonl"
    if not path.exists():
        return False
    rows, toks, quota = _rows_tokens(path)
    return quota or (rows > 0 and toks == 0)


def run_one(dataset: str, code: str, script: str) -> None:
    cmd = [sys.executable, str(BASE / script),
           "--category", dataset, "--model", MODEL,
           "--workers", str(WORKERS), "--k", KS, "--tag", TAG]
    print(f"\n>>> [{code}] {dataset}\n    {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(BASE), check=False)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the 7 workflows over diversity samples.")
    ap.add_argument("--sets", default="", help="Comma list of highdiv,lowdiv,random.")
    ap.add_argument("--categories", default=",".join(NEW_CATEGORIES),
                    help="Comma list of base categories (default: the 4 new ones).")
    ap.add_argument("--datasets", default="",
                    help="Explicit dataset names (overrides --sets/--categories).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.datasets:
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    else:
        sets = [s.strip() for s in args.sets.split(",") if s.strip()] or ["highdiv"]
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]
        datasets = [f"{c}_{s}" for s in sets for c in cats]

    print(f"Datasets ({len(datasets)}): {', '.join(datasets)}")
    print(f"Methods : {', '.join(c for c, _s, _k in METHODS)}  (01 last)")
    print(f"Config  : model={MODEL} workers={WORKERS} k={KS} tag={TAG}\n")

    for ds in datasets:
        nu = n_users(ds)
        if nu <= 0:
            print(f"-- {ds}: dataset file missing ({SAMPLE_DIR / (PREFIX + ds + '.jsonl')}) -- skipping")
            continue
        print(f"== {ds} ({nu} users) ==")
        for code, script, key in METHODS:
            if is_done(ds, key, nu):
                print(f"   [{code}] already complete -- skip")
                continue
            if args.dry_run:
                print(f"   [{code}] WOULD RUN")
                continue
            run_one(ds, code, script)
            if run_failed(ds, key):
                print("\n!! API stopped (daily quota OR insufficient_quota/billing: "
                      "every call returned 0 tokens) -- stopping so we don't burn "
                      "through the rest producing invalid output. Fix billing/quota, "
                      "then re-run this command; completed runs are skipped and the "
                      "zero-token file is re-run.")
                return 0
    print("\nAll requested (dataset, method) runs complete (or already present).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
