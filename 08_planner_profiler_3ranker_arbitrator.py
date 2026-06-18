"""
Ensemble ranking pipeline with a user profile:
  planner + profiler -> N independent rankers -> arbitrator.

This is pipeline 07 (planner -> N rankers -> arbitrator) plus the user-history
profiler of pipeline 05, so every ranker is conditioned on BOTH "how to rank" and
"who the user is":
  1. A planning agent lays out the steps to follow when ranking (HOW to rank), and a
     user-profiling agent summarizes, in 1-3 sentences, what the user tends to want
     (WHO the user is) from the history alone. These two are independent -> ONE
     parallel stage (critical path = max of the two latencies).
  2. N ranking agents independently rank, each guided by the plan + the profile,
     sampled at a higher temperature (--ranker-temperature) so the ensemble diverges.
     They are independent -> ONE parallel stage (critical path = max).
  3. An arbitrator weighs the N rankings (with the same plan + profile in view) and
     produces the ONE final consensus ranking.

The arbitrator is the shared ranking agent given the N rankings as guidance, so it
returns a clean, parseable permutation. Each run is logged as method
"planner_profiler_<N>ranker_arbitrator". Scored with the shared harness (agent_eval).

Requirements: OPENAI_API_KEY in the environment.

Usage:
  python 08_planner_profiler_3ranker_arbitrator.py --category all --num-rankers 3
  python 08_planner_profiler_3ranker_arbitrator.py --category All_Beauty --limit 20 --num-rankers 3
"""

from __future__ import annotations

from functools import partial

import agent_eval as ae


def pipeline(client, model, rec, temperature, *, num_rankers, ranker_temperature) -> dict:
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

    base_guidance = {
        "Planner guidance (how to rank)": plan,
        "User profile (what this user tends to want)": profile,
    }

    # 2. N independent rankers (one parallel stage -> critical path = max latency),
    #    each guided by the plan + the profile, sampled hot for diversity.
    rankings, ranker_latencies = [], []
    for i in range(num_rankers):
        ranking, _, c_rank = ae.rank_call(
            client, model, th, rt, ranker_temperature, base_guidance
        )
        calls.append(c_rank)
        ranker_latencies.append(c_rank["latency_s"])
        rankings.append(ranking)
    stages.append(max(ranker_latencies) if ranker_latencies else 0.0)

    # 3. Arbitrator reconciles the N rankings into the final ranking.
    rankings_block = "\n".join(
        f"Ranker {i + 1}: " + ", ".join(map(str, r)) for i, r in enumerate(rankings)
    )
    guidance = {
        **base_guidance,
        f"{num_rankers} independent rankings to arbitrate "
        "(best first, candidate numbers)": rankings_block,
        "Your task": "Weigh the rankings above -- their agreements and disagreements -- "
                     "and output the single best consensus ranking of all candidates.",
    }
    final, valid, c_arb = ae.rank_call(client, model, th, rt, temperature, guidance)
    calls.append(c_arb)
    stages.append(c_arb["latency_s"])

    return {
        "ranking": final, "agent_calls": calls, "stage_latencies": stages,
        "valid_output": valid, "error": None,
    }


def main() -> int:
    parser = ae.common_argparser(
        "Ensemble (planner + profiler + N independent rankers + arbitrator) benchmark."
    )
    parser.add_argument("--num-rankers", type=int, default=3,
                        help="Number of independent ranking agents (default: 3).")
    parser.add_argument("--ranker-temperature", type=float, default=0.4,
                        help="Sampling temperature for the independent rankers, for "
                             "diversity (default: 0.4; higher than the free-text "
                             "evaluators since rankings are more constrained).")
    args = parser.parse_args()
    if args.num_rankers < 1:
        raise SystemExit("--num-rankers must be >= 1.")

    method = f"planner_profiler_{args.num_rankers}ranker_arbitrator"
    pipe = partial(pipeline, num_rankers=args.num_rankers,
                   ranker_temperature=args.ranker_temperature)
    ae.run_benchmark(
        method, pipe, category=args.category, model=args.model,
        temperature=args.temperature, workers=args.workers, limit=args.limit, k=args.k,
        tag=args.tag, sleep=args.sleep,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
