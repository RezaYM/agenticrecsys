"""
Three-agent ranking pipeline (parallel decomposition): planner + profiler -> ranker.

Two specialists feed a single ranker, splitting the task by *role* rather than by
generate-then-critique:
  1. A planning agent reads the history + candidates and lays out the steps the
     ranker should follow to infer the next purchase (HOW to rank).
  2. A user-profiling agent reads ONLY the history and summarizes, in 1-3 sentences,
     what kinds of products this user tends to want (WHO the user is). It never sees
     the candidates.
  3. A ranking agent produces the ranking, guided by BOTH the plan and the profile.

The planner and profiler are independent, so the harness counts them as ONE parallel
stage (critical-path latency = max of the two), while sequential latency sums them.

This combines the planner of pipeline 03 with the user-history profiler of pipeline
05, testing whether "how to rank" + "who the user is" together beat either alone.
Scored with the shared harness (agent_eval) for direct comparison, logged as method
"planner_profiler_ranker".

Requirements: OPENAI_API_KEY in the environment.

Usage:
  python 06_rank_items_three_agents_planner_profiler_ranker.py --category all
  python 06_rank_items_three_agents_planner_profiler_ranker.py --category All_Beauty --limit 20
"""

from __future__ import annotations

import agent_eval as ae

METHOD = "planner_profiler_ranker"


def pipeline(client, model, rec, temperature) -> dict:
    th, rt = rec["title_hist"], rec["recall_titles"]
    calls, stages = [], []

    # 1. Planner (how to rank) and profiler (who the user is) are independent ->
    #    one parallel stage (critical path = max of the two latencies).
    plan, c_plan = ae.text_call(
        client, model, ae.PLANNER_SYSTEM_PROMPT,
        ae.planner_user(th, rt), temperature, role="planner",
    )
    calls.append(c_plan)
    profile, c_prof = ae.text_call(
        client, model, ae.PROFILER_SYSTEM_PROMPT,
        ae.profiler_user(th), temperature, role="profiler",
    )
    calls.append(c_prof)
    stages.append(max(c_plan["latency_s"], c_prof["latency_s"]))

    # 2. Ranker, guided by both the plan and the user profile.
    guidance = {
        "Planner guidance (how to rank)": plan,
        "User profile (what this user tends to want)": profile,
    }
    ranking, valid, c_rank = ae.rank_call(client, model, th, rt, temperature, guidance)
    calls.append(c_rank)
    stages.append(c_rank["latency_s"])

    return {
        "ranking": ranking, "agent_calls": calls, "stage_latencies": stages,
        "valid_output": valid, "error": None,
    }


def main() -> int:
    args = ae.common_argparser(
        "Three-agent (planner + user-profiler + ranker) ranking benchmark."
    ).parse_args()
    ae.run_benchmark(
        METHOD, pipeline, category=args.category, model=args.model,
        temperature=args.temperature, workers=args.workers, limit=args.limit, k=args.k,
        tag=args.tag, sleep=args.sleep,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
