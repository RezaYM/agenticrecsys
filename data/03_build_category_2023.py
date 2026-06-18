"""
03_build_category_2023.py -- end-to-end builder for ONE Amazon Reviews 2023
category, tuned for *long-history* users (the follow-up the history-length /
diversity analysis in reports/gpt5mini_history_analysis.tex asks for).

Per --category it runs the whole pipeline and cleans up after itself:
  1. Download the raw review + metadata gz from the McAuley-Lab 2023 release.
  2. Process: drop dummy / very-short item titles, keep 5-star verified
     positives, drop ultra-popular (head) items, and restrict to users with
     >= MIN_HISTORY_LEN (7) items in their history.
  3. Save the full dataset to processed_data/user_dataset_2023_<cat>.{jsonl,pickle,csv}.
  4. Sample the 100 users with the HIGHEST history diversity.
  5. Sample the 100 users with the LOWEST history diversity.
  6. Write both to processed_data_sample/user_dataset_2023_<cat>_{highdiv,lowdiv}.jsonl.
  7. Delete the downloaded raw gz files to keep local disk free.

Diversity = mean pairwise Jaccard distance between history-title token sets,
identical to title_diversity() in 12_comparePerformanceVSHist.py so the sampled
strata line up with that analysis.

Memory note: Electronics is ~44M reviews / 6 GB compressed. To avoid loading the
whole file, reviews are read in two streaming passes -- pass 1 counts 5-star
verified reviews per user, pass 2 keeps rows only for users above the busy
threshold -- so peak memory scales with the (tiny) qualifying set, not the file.

Run:
  python 03_build_category_2023.py --category Amazon_Fashion
  python 03_build_category_2023.py --category Appliances --keep-raw
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import urllib.request
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

# Windows consoles default to cp1252; titles contain unicode -> force UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

RANDOM_SEED = 42

BASE_DIR = Path(__file__).resolve().parent
RAW_BASE = BASE_DIR / "raw_data"
PROCESSED_DIR = BASE_DIR / "processed_data"
SAMPLE_DIR = BASE_DIR / "processed_data_sample"

# Filtering knobs. Longer-history variant of the 01_ pipeline.
MIN_USER_REVIEWS = 8      # coarse pre-filter: >= this many 5-star verified reviews
MIN_HISTORY_LEN = 7       # FINAL rule: users must have >= 7 items in their history
MIN_TITLE_LEN = 25        # drop dummy / junk / empty item titles
POPULARITY_DIVISOR = 10   # drop items seen by >= num_users / POPULARITY_DIVISOR users
NUM_NEGATIVES = 9         # recall set size = NUM_NEGATIVES + 1 (the target)

SAMPLE_N = 100            # users per diversity stratum
DIVERSITY_TITLE_CAP = 100 # bound pairwise cost for pathologically long histories

# McAuley-Lab Amazon Reviews 2023 (raw, ungated) download endpoints.
URL_BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"

FINAL_COLUMNS = [
    "reviewerID",
    "asin_hist", "title_hist", "time_hist",
    "target_asin", "target_title", "target_time",
    "recall_asins", "recall_titles",
]
LIST_COLUMNS = ["asin_hist", "title_hist", "time_hist", "recall_asins", "recall_titles"]


# --------------------------------------------------------------------------- download
def download(url: str, dest: Path) -> None:
    """Stream a URL to disk (skip if already present), printing coarse progress."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  exists, skip download: {dest.name} ({dest.stat().st_size/1e6:,.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as resp:  # noqa: S310 - trusted host
        total = int(resp.headers.get("Content-Length", 0))
        done = next_mark = 0
        with open(tmp, "wb") as fh:
            while chunk := resp.read(1 << 20):  # 1 MB
                fh.write(chunk)
                done += len(chunk)
                if done >= next_mark:
                    pct = f" ({100*done/total:.0f}%)" if total else ""
                    print(f"    {done/1e6:,.0f} MB{pct}", flush=True)
                    next_mark += 200 << 20  # every ~200 MB
    tmp.replace(dest)
    print(f"  saved {dest.name} ({dest.stat().st_size/1e6:,.1f} MB)")


def fetch_raw(category: str) -> tuple[Path, Path]:
    """Download review + metadata gz for a category into raw_data/<category>/."""
    cat_dir = RAW_BASE / category
    review = cat_dir / f"{category}.jsonl.gz"
    meta = cat_dir / f"meta_{category}.jsonl.gz"
    download(f"{URL_BASE}/review_categories/{category}.jsonl.gz", review)
    download(f"{URL_BASE}/meta_categories/meta_{category}.jsonl.gz", meta)
    return review, meta


# --------------------------------------------------------------------------- reviews
def load_busy_reviews(path: Path) -> pd.DataFrame:
    """Two-pass streamed read: keep 5-star verified rows for busy users only.

    Peak memory scales with the busy set, not the whole file, so this handles
    the multi-GB categories (e.g. Electronics) without materialising every row.
    """
    # Pass 1: count 5-star verified reviews per user.
    counts: Counter = Counter()
    seen_lines = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            seen_lines += 1
            if seen_lines % 5_000_000 == 0:
                print(f"    pass1: {seen_lines:,} reviews scanned", flush=True)
            r = json.loads(line)
            if r.get("rating") == 5 and r.get("verified_purchase") is True:
                uid = r.get("user_id")
                if uid is not None:
                    counts[uid] += 1
    busy = {u for u, c in counts.items() if c >= MIN_USER_REVIEWS}
    print(f"    pass1: {len(counts):,} users w/ a 5* verified review; "
          f"{len(busy):,} busy (>= {MIN_USER_REVIEWS})")
    del counts

    # Pass 2: retain (deduped) 5-star verified rows for busy users.
    uids, asins, times = [], [], []
    seen: set = set()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("rating") != 5 or r.get("verified_purchase") is not True:
                continue
            uid = r.get("user_id")
            if uid not in busy:
                continue
            asin, t = r.get("parent_asin"), r.get("timestamp")
            if asin is None or t is None:
                continue
            key = (uid, asin, t)
            if key in seen:
                continue
            seen.add(key)
            uids.append(uid)
            asins.append(asin)
            times.append(t)
    return pd.DataFrame({"reviewerID": uids, "asin": asins, "unixReviewTime": times})


def filter_users_and_items(df: pd.DataFrame) -> pd.DataFrame:
    """Drop ultra-popular (head) items, then re-check the busy-user threshold."""
    if df.empty:
        return df.reset_index(drop=True)
    num_users = df["reviewerID"].nunique()
    popularity_cap = max(1, int(num_users / POPULARITY_DIVISOR))
    item_counts = df.groupby("asin")["reviewerID"].size()
    normal_items = item_counts[item_counts < popularity_cap].index
    df = df[df["asin"].isin(normal_items)]

    user_counts = df.groupby("reviewerID")["asin"].size()
    busy = user_counts[user_counts >= MIN_USER_REVIEWS].index
    df = df[df["reviewerID"].isin(busy)]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- items
def load_items(path: Path) -> pd.DataFrame:
    """Stream item metadata; keep one (asin, title) per item with a usable title."""
    asin, title = [], []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            m = json.loads(line)
            asin.append(m.get("parent_asin"))
            title.append(m.get("title"))
    df_item = pd.DataFrame({"asin": asin, "title": title})
    df_item = df_item.dropna(subset=["asin", "title"])
    df_item["title"] = df_item["title"].astype(str).str.strip()
    df_item = df_item.drop_duplicates(subset=["asin"], keep="first").reset_index(drop=True)
    # Drop dummy / very-short titles.
    return df_item[df_item["title"].str.len() > MIN_TITLE_LEN].reset_index(drop=True)


# --------------------------------------------------------------------------- sequences
def build_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """Per-user chronological lists, split into history + held-out target."""
    seq = (
        df.sort_values("unixReviewTime")
        .groupby("reviewerID")
        .agg(
            sorted_asins=("asin", list),
            sorted_times=("unixReviewTime", list),
            sorted_titles=("title", list),
        )
        .reset_index()
    )
    seq["target_asin"] = seq["sorted_asins"].apply(lambda x: x[-1])
    seq["target_title"] = seq["sorted_titles"].apply(lambda x: x[-1])
    seq["target_time"] = seq["sorted_times"].apply(lambda x: x[-1])
    seq["asin_hist"] = seq["sorted_asins"].apply(lambda x: x[:-1])
    seq["title_hist"] = seq["sorted_titles"].apply(lambda x: x[:-1])
    seq["time_hist"] = seq["sorted_times"].apply(lambda x: x[:-1])
    seq = seq.drop(columns=["sorted_asins", "sorted_times", "sorted_titles"])

    seq = seq[seq["asin_hist"].apply(len) >= MIN_HISTORY_LEN]
    return seq.reset_index(drop=True)


def make_recall_builder(df_item: pd.DataFrame):
    """Return a fn building a (target + negatives) recall set; O(NUM_NEGATIVES)/user."""
    all_asins = df_item["asin"].to_numpy()
    title_by_asin = df_item.set_index("asin")["title"]
    n_items = len(all_asins)

    def build_recall(row: pd.Series, n_neg: int = NUM_NEGATIVES):
        banned = set(row["asin_hist"]) | {row["target_asin"]}
        n = min(n_neg, n_items - len(banned))
        picked: list = []
        chosen: set = set()
        # Rejection sampling: banned is ~tiny vs the catalogue, so collisions are rare.
        while len(picked) < n:
            a = all_asins[np.random.randint(0, n_items)]
            if a in banned or a in chosen:
                continue
            chosen.add(a)
            picked.append(a)
        recall_asins = picked + [row["target_asin"]]
        np.random.shuffle(recall_asins)
        recall_titles = title_by_asin.loc[recall_asins].tolist()
        return recall_asins, recall_titles

    return build_recall


# --------------------------------------------------------------------------- diversity
def title_diversity(titles: list[str]) -> float:
    """Mean pairwise Jaccard distance between title token-sets (1 = all disjoint).

    Matches title_diversity() in 12_comparePerformanceVSHist.py. Long histories
    are capped at DIVERSITY_TITLE_CAP titles to bound the O(n^2) pair count.
    """
    toks = [set(t.lower().split()) for t in titles[:DIVERSITY_TITLE_CAP]]
    toks = [s for s in toks if s]
    if len(toks) < 2:
        return float("nan")
    dists = []
    for a, b in combinations(toks, 2):
        u = len(a | b)
        dists.append(1.0 - (len(a & b) / u if u else 0.0))
    return mean(dists)


# --------------------------------------------------------------------------- output
def write_full(seq: pd.DataFrame, category: str) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    stem = PROCESSED_DIR / f"user_dataset_2023_{category}"

    # Stream jsonl + csv row by row (constant memory). pandas.to_json builds the
    # entire string in RAM via ujson and OOMs on very large categories (Electronics
    # has ~376k users), so we write line by line via itertuples instead.
    import csv as _csv
    with open(stem.with_suffix(".jsonl"), "w", encoding="utf-8") as fj, \
            open(stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fc:
        writer = _csv.DictWriter(fc, fieldnames=FINAL_COLUMNS)
        writer.writeheader()
        for tup in seq[FINAL_COLUMNS].itertuples(index=False, name=None):
            rec = dict(zip(FINAL_COLUMNS, tup))
            fj.write(json.dumps(rec, ensure_ascii=False) + "\n")
            csv_row = dict(rec)
            for col in LIST_COLUMNS:
                csv_row[col] = json.dumps(csv_row[col])
            writer.writerow(csv_row)

    # Pickle preserves the native list columns; wrap in case a huge category
    # exhausts memory during serialization (jsonl/csv are the portable fallback).
    try:
        seq.to_pickle(stem.with_suffix(".pickle"))
        print(f"  full dataset -> {stem.name}.{{jsonl,pickle,csv}}  ({len(seq):,} users)")
    except (MemoryError, OverflowError) as exc:
        print(f"  full dataset -> {stem.name}.{{jsonl,csv}}  ({len(seq):,} users); "
              f"pickle skipped ({exc})")


def write_diversity_samples(seq: pd.DataFrame, category: str) -> None:
    """Save the 100 most- and 100 least-diverse users to processed_data_sample/."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    seq = seq.copy()
    seq["_div"] = seq["title_hist"].apply(title_diversity)
    seq = seq[seq["_div"].notna()].sort_values("_div", kind="mergesort").reset_index(drop=True)
    n = len(seq)
    k = min(SAMPLE_N, n)

    low = seq.head(k)
    high = seq.tail(k).iloc[::-1]  # most diverse first
    cols = FINAL_COLUMNS  # drop the helper _div column on write

    for tag, part in (("lowdiv", low), ("highdiv", high)):
        dst = SAMPLE_DIR / f"user_dataset_2023_{category}_{tag}.jsonl"
        part[cols].to_json(dst, orient="records", lines=True, force_ascii=False)
        rng = f"{part['_div'].min():.3f}-{part['_div'].max():.3f}"
        print(f"  {tag:8s} sample -> {dst.name}  ({len(part):,} users, diversity {rng})")

    if 2 * k > n:
        overlap = 2 * k - n
        print(f"  NOTE: only {n:,} users -> high/low strata overlap by {overlap:,} users")


# --------------------------------------------------------------------------- pipeline
def build_for_category(category: str, keep_raw: bool) -> int:
    np.random.seed(RANDOM_SEED)
    print(f"\n=== {category} ===")
    review_path, meta_path = fetch_raw(category)

    print("Reading reviews (2-pass, memory-safe)...")
    reviews = load_busy_reviews(review_path)
    print(f"  5* verified rows for busy users: {len(reviews):>12,}")

    reviews = filter_users_and_items(reviews)
    print(f"  after popularity + busy filter:  {len(reviews):>12,}")

    print("Reading item metadata...")
    df_item = load_items(meta_path)
    print(f"  items w/ usable titles:          {len(df_item):>12,}")

    if reviews.empty:
        seq = pd.DataFrame(columns=FINAL_COLUMNS)
    else:
        reviews = reviews.merge(df_item, on="asin", how="inner").reset_index(drop=True)
        seq = build_sequences(reviews)
    print(f"  users w/ history >= {MIN_HISTORY_LEN}:           {len(seq):>12,}")

    if not seq.empty:
        build_recall = make_recall_builder(df_item)
        recall = seq.apply(lambda r: pd.Series(build_recall(r)), axis=1)
        recall.columns = ["recall_asins", "recall_titles"]
        seq = pd.concat([seq, recall], axis=1)

        assert seq["recall_asins"].apply(lambda x: len(x) == len(set(x))).all(), \
            "recall set contains duplicates"
        assert seq.apply(lambda r: r["target_asin"] in r["recall_asins"], axis=1).all(), \
            "target missing from recall set"
        assert seq.apply(lambda r: len(r["recall_asins"]) == len(r["recall_titles"]),
                         axis=1).all(), "recall asin/title length mismatch"
        seq = seq[FINAL_COLUMNS]
    else:
        seq = pd.DataFrame(columns=FINAL_COLUMNS)

    write_full(seq, category)
    if not seq.empty:
        write_diversity_samples(seq, category)

    if not keep_raw:
        for p in (review_path, meta_path):
            if p.exists():
                size = p.stat().st_size
                p.unlink()
                print(f"  deleted raw {p.name} ({size/1e6:,.1f} MB freed)")
        # Remove the now-empty category dir.
        cat_dir = review_path.parent
        if cat_dir.exists() and not any(cat_dir.iterdir()):
            cat_dir.rmdir()

    return len(seq)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download, process (>=7 history), diversity-sample, and clean up "
                    "one Amazon Reviews 2023 category."
    )
    parser.add_argument("--category", required=True,
                        help="Category name, e.g. Amazon_Fashion, Electronics, "
                             "Toys_and_Games, Appliances.")
    parser.add_argument("--keep-raw", action="store_true",
                        help="Do not delete the downloaded raw gz files afterwards.")
    args = parser.parse_args()
    n = build_for_category(args.category, args.keep_raw)
    print(f"\nDone: {args.category} -> {n:,} qualifying users.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
