"""
04_random_sample.py -- add a 100-user RANDOM sample (no diversity restriction)
for each new category, to sit beside the _highdiv / _lowdiv samples written by
03_build_category_2023.py.

Reads the full dataset processed_data/user_dataset_2023_<cat>.jsonl and writes a
fixed, reproducible 100-row sample (seed 42, like 02_sample.py) to
processed_data_sample/user_dataset_2023_<cat>_random.jsonl.

Run:
  python 04_random_sample.py                       # all 4 new categories
  python 04_random_sample.py --category Electronics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

DEFAULT_N = 100
DEFAULT_SEED = 42
NEW_CATEGORIES = ["Amazon_Fashion", "Electronics", "Toys_and_Games", "Appliances"]

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "processed_data"
DST_DIR = BASE_DIR / "processed_data_sample"
PREFIX = "user_dataset_2023_"


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if path.exists() and path.stat().st_size > 0:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def sample_category(category: str, n: int, seed: int) -> None:
    src = SRC_DIR / f"{PREFIX}{category}.jsonl"
    rows = load_jsonl(src)
    if not rows:
        print(f"  {category:20s} SKIP (no full dataset at {src.name})")
        return
    DST_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    k = min(n, len(df))
    sample = df.sample(n=k, random_state=seed).reset_index(drop=True)
    dst = DST_DIR / f"{PREFIX}{category}_random.jsonl"
    sample.to_json(dst, orient="records", lines=True, force_ascii=False)
    print(f"  {category:20s} {k:>4} / {len(df):<7} -> {dst.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Add 100-user random samples (seed 42).")
    parser.add_argument("--category", default="all",
                        help="Category name, or 'all' for the 4 new categories.")
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    cats = NEW_CATEGORIES if args.category.lower() == "all" else [args.category]
    print(f"Random sampling {args.n} users/category (seed={args.seed})")
    print(f"  src: {SRC_DIR}\n  dst: {DST_DIR}")
    for cat in cats:
        sample_category(cat, args.n, args.seed)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
