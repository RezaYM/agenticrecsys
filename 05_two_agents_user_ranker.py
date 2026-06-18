"""
Two-agent ranking pipeline (decomposition, not critique):
  user-history agent (profiler) -> ranker.

Rather than generate-then-critique, this splits the task by *role*:
  1. A user-history agent reads ONLY the user's purchase history and summarizes, in
     1-3 sentences, what kinds of products the user tends to want (interests,
     categories, attributes, price/quality signals). It does not see the candidates.
  2. A ranking agent takes that profile (plus the candidates) and produces the
     ranking.

The hypothesis: an explicit, compressed user profile is a more useful signal for
the ranker than the raw history, and -- unlike self-critique (which the v1-v4
ablation showed to be net-destructive) -- it adds information instead of second-
guessing an already-good ranking.

Scored with the shared harness (agent_eval) so results are directly comparable to
the single-agent baseline and the other pipelines, and written to the same
results folder. Logged as method "user_ranker".

Requirements: OPENAI_API_KEY in the environment.

Usage:
  python 05_two_agents_user_ranker.py --category all
  python 05_two_agents_user_ranker.py --category All_Beauty --limit 20
"""

from __future__ import annotations

import agent_eval as ae

METHOD = "user_ranker"


def pipeline(client, model, rec, temperature) -> dict:
    th, rt = rec["title_hist"], rec["recall_titles"]
    calls, stages = [], []

    # 1. User-history agent: summarize what this user tends to want (history only).
    profile, c_prof = ae.text_call(
        client, model, ae.PROFILER_SYSTEM_PROMPT,
        ae.profiler_user(th), temperature, role="profiler",
    )
    calls.append(c_prof)
    stages.append(c_prof["latency_s"])

    # 2. Ranker: rank the candidates, guided by the user profile.
    ranking, valid, c_rank = ae.rank_call(
        client, model, th, rt, temperature,
        {"User profile (what this user tends to want)": profile},
    )
    calls.append(c_rank)
    stages.append(c_rank["latency_s"])

    return {
        "ranking": ranking, "agent_calls": calls, "stage_latencies": stages,
        "valid_output": valid, "error": None,
    }


def main() -> int:
    args = ae.common_argparser(
        "Two-agent (user-history profiler + ranker) ranking benchmark."
    ).parse_args()
    ae.run_benchmark(
        METHOD, pipeline, category=args.category, model=args.model,
        temperature=args.temperature, workers=args.workers, limit=args.limit, k=args.k,
        tag=args.tag, sleep=args.sleep,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
