# Agentic Recommender Systems: When Do Added Agents Pay?

Reproducibility code and data for the empirical study of multi-agent LLM
workflows for next-item recommendation ranking. The central question is **when
extra agents are worth their cost**: on typical users a single LLM call is
already strong and added structure mostly hurts, while on *high-diversity*
users decomposition and ensembling begin to pay.

Every workflow turns one ranking question — given a user's purchase history and
ten candidate items (exactly one is the held-out next purchase), return a
ranking of the ten — into one or more LLM calls, and is scored by an identical
evaluation harness so the numbers are directly comparable.

## Repository layout

```
.
├── agent_eval.py                 # shared harness: data loading, prompt, parsing,
│                                 #   metrics (MRR/NDCG/HitRate), cost, latency, logging
├── 01_rank_items_singlecall.py                       # SA    single-shot LLM call
├── 02_rank_items_two_agents.py                       # RC    ranker -> critic -> revise
├── 05_two_agents_user_ranker.py                      # PR    profiler -> ranker
├── 06_rank_items_three_agents_planner_profiler_ranker.py  # PPR  planner+profiler -> ranker
├── 07_planner_3ranker_arbitrator.py                  # PEns  planner -> 3 rankers -> arbitrator
├── 08_planner_profiler_3ranker_arbitrator.py         # PPEns planner+profiler -> 3 rankers -> arbitrator
├── 09_2agent_debate.py                               # Deb   two-agent debate (4 turns)
├── run_experiments.py            # driver: runs all 7 workflows over all samples, resumably
├── requirements.txt
└── data/
    ├── 03_build_category_2023.py # downloads + builds full datasets, samples high/low-diversity
    ├── 04_random_sample.py       # adds the random-cohort sample
    └── processed_data_sample/    # the released 100-user samples (see "Data" below)
```

## The seven workflows

Each workflow maps to the identifier used in the paper. "Calls/q" is the number
of LLM invocations per query.

| ID      | Script                                              | Role family                    | Calls/q |
|---------|-----------------------------------------------------|--------------------------------|:-------:|
| `SA`    | `01_rank_items_singlecall.py`                       | baseline                       | 1 |
| `PR`    | `05_two_agents_user_ranker.py`                      | decomposition / specialization | 2 |
| `PPR`   | `06_rank_items_three_agents_planner_profiler_ranker.py` | decomposition / specialization | 3 |
| `PEns`  | `07_planner_3ranker_arbitrator.py`                  | ensembling / aggregation       | 5 |
| `PPEns` | `08_planner_profiler_3ranker_arbitrator.py`         | decomposition + ensembling     | 6 |
| `RC`    | `02_rank_items_two_agents.py`                       | iterative / adversarial        | 3 |
| `Deb`   | `09_2agent_debate.py`                               | iterative / adversarial        | 4 |

All rankers reason over product **titles** (not opaque ASINs) and return
candidate **numbers** (1..N), which are mapped back to ASINs for scoring — this
is robust to long or duplicate titles. The ensemble rankers (`PEns`, `PPEns`)
and the debate turns (`Deb`) are sampled at higher temperature so the agents
genuinely diverge before being reconciled.

## Data

We use the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) corpus
across four categories — **Amazon Fashion, Appliances, Electronics, Toys and
Games** — restricted to users with at least seven history items. For each
category we release two contrastive 100-user cohorts:

- **`*_highdiv`** — the 100 users with the highest history diversity, where
  diversity is the mean pairwise Jaccard distance over the token sets of the
  history item titles.
- **`*_random`** — 100 users drawn uniformly at random (seed 42) from the
  eligible users, a typical-population baseline.

Pooled over the four categories this gives two samples of **n = 400** (the
`highdiv` sample and the `random` sample), the backbone of the analysis.

```
data/processed_data_sample/
├── user_dataset_2023_Amazon_Fashion_highdiv.jsonl   (100 users)
├── user_dataset_2023_Amazon_Fashion_random.jsonl    (100 users)
├── user_dataset_2023_Appliances_highdiv.jsonl       (100 users)
├── user_dataset_2023_Appliances_random.jsonl        (100 users)
├── user_dataset_2023_Electronics_highdiv.jsonl      (100 users)
├── user_dataset_2023_Electronics_random.jsonl       (100 users)
├── user_dataset_2023_Toys_and_Games_highdiv.jsonl   (100 users)
└── user_dataset_2023_Toys_and_Games_random.jsonl    (100 users)
```

Each line is one user, a JSON object with:

| field           | description                                              |
|-----------------|----------------------------------------------------------|
| `reviewerID`    | user id                                                  |
| `asin_hist`     | chronological list of history item ASINs                 |
| `title_hist`    | the matching item titles (what the ranker actually reads)|
| `time_hist`     | history timestamps                                       |
| `target_asin` / `target_title` / `target_time` | the held-out next purchase (the single positive) |
| `recall_asins`  | candidate set = target + 9 sampled negatives             |
| `recall_titles` | the candidate titles, in the same order                  |

### Rebuilding the data from scratch (optional)

The released samples are sufficient to reproduce every result; you only need
this if you want to regenerate the cohorts. `03` streams the raw category dumps
(Electronics is large), so expect significant download time and disk.

```bash
# 1. Build full datasets + highdiv/lowdiv samples (downloads raw data on demand)
python data/03_build_category_2023.py --category Amazon_Fashion
python data/03_build_category_2023.py --category Appliances
python data/03_build_category_2023.py --category Electronics
python data/03_build_category_2023.py --category Toys_and_Games

# 2. Add the random-cohort sample for the same four categories
python data/04_random_sample.py
```

Outputs land in `data/processed_data_sample/` under the filenames above.

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...        # Windows PowerShell:  $env:OPENAI_API_KEY="sk-..."
```

The paper uses `gpt-5-mini-2025-08-07`. Cost is reported at **$0.25 / $2.00 per
million input / output tokens**.

## Reproducing the experiments

Run all seven workflows over both released samples (4 categories × {highdiv,
random}). The driver is **resumable**: a (dataset, workflow) pair is skipped
once its per-user log is complete, so you can stop and restart freely (e.g.
around a daily API quota).

```bash
python run_experiments.py --sets highdiv,random
```

Useful variants:

```bash
python run_experiments.py --sets highdiv,random --dry-run        # show the plan, no API calls
python run_experiments.py --datasets Appliances_highdiv          # one cohort
```

Or run a single workflow directly (any script shares the harness CLI):

```bash
python 07_planner_3ranker_arbitrator.py \
    --category Appliances_highdiv --model gpt-5-mini --k 1,3,5,7,10 --limit 5
```

Useful flags: `--category`, `--model`, `--workers`, `--k`, `--limit` (cap users
per category for a smoke test), `--temperature`, `--tag` (suffix for the output
files).

### Outputs

Results are written under `data/results/` (git-ignored):

- `peruser/<method>__<model>__<category>__<tag>.jsonl` — one scored row per user.
- `summary_<tag>.csv` — aggregated quality (MRR, NDCG, HitRate@k), cost
  (tokens, USD, calls/query), and latency (sequential + parallel critical-path).

## Metrics and cost basis

Ranking quality is reported with **MRR**, **NDCG**, and **HitRate** (= Recall,
since there is exactly one positive) at cutoffs `k ∈ {3, 10}`. Cost is reported
as input/output tokens, USD, and LLM calls per query. Latency is reported both
sequentially and along the **parallel critical path** — the longest chain of
dependent calls once mutually independent calls (e.g. the three rankers in
`PEns`) are dispatched concurrently.

## Notes

- API outputs are not deterministic, so re-running will not reproduce the paper
  numbers to the last digit; the qualitative ordering across workflows and the
  high-diversity-vs-random contrast are the reproducible findings.
- `MASCRS_SAMPLE_DIR` / `MASCRS_RESULTS_DIR` environment variables let you point
  the harness and the driver at an alternate sample/results directory without
  editing any code.

## License

Released under the [MIT License](LICENSE). The Amazon Reviews 2023 data is
subject to its own [terms of use](https://amazon-reviews-2023.github.io/).
