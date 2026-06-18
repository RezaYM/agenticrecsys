"""
Ensemble ranking pipeline: planner -> N independent rankers -> arbitrator.

Instead of one ranker (optionally critiqued), this draws on the "wisdom of several
rankers" and reconciles them:
  1. A planning agent lays out the steps to follow when ranking (HOW to rank).
  2. N ranking agents independently produce a ranking from the same history +
     candidates + plan. They are sampled at a higher temperature (--ranker-temperature)
     so their rankings genuinely diverge -- at temperature 0 they would be identical
     and the ensemble would add nothing.
  3. An arbitrator weighs the N rankings (their agreements and disagreements) and
     produces the ONE final consensus ranking.

The N rankers are independent, so the harness counts them as ONE parallel stage
(critical-path latency = max), while sequential latency sums them.

The arbitrator is the shared ranking agent given the N rankings as guidance, so it
returns a clean, parseable permutation (same robust JSON handling as every other
ranker) rather than free text we'd have to re-parse.

Each run is logged as method "planner_<N>ranker_arbitrator" (e.g. planner_3ranker_
arbitrator), so different ensemble sizes are saved side by side. Scored with the
shared harness (agent_eval).

Requirements: OPENAI_API_KEY in the environment.

Usage:
  python 07_planner_3ranker_arbitrator.py --category all --num-rankers 3
  python 07_planner_3ranker_arbitrator.py --category All_Beauty --limit 20 --num-rankers 3
"""

from __future__ import annotations

from functools import partial

import agent_eval as ae


def pipeline(client, model, rec, temperature, *, num_rankers, ranker_temperature) -> dict:
    th, rt = rec["title_hist"], rec["recall_titles"]
    calls, stages = [], []

    # 1. Planner outlines how to rank.
    plan, c_plan = ae.text_call(
        client, model, ae.PLANNER_SYSTEM_PROMPT,
        ae.planner_user(th, rt), temperature, role="planner",
    )
    calls.append(c_plan)
    stages.append(c_plan["latency_s"])

    # 2. N independent rankers (one parallel stage -> critical path = max latency),
    #    sampled hot for diversity so the ensemble actually disagrees.
    plan_guidance = {"Planner guidance (how to rank)": plan}
    rankings, ranker_latencies = [], []
    for i in range(num_rankers):
        ranking, _, c_rank = ae.rank_call(
            client, model, th, rt, ranker_temperature, plan_guidance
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
        "Planner guidance (how to rank)": plan,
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
        "Ensemble (planner + N independent rankers + arbitrator) ranking benchmark."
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

    method = f"planner_{args.num_rankers}ranker_arbitrator"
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
