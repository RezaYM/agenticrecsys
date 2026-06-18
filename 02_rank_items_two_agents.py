"""
Two-agent ranking pipeline: ranker -> evaluator -> ranker (revise).

A Ranking Agent produces an initial ranking from the user's purchase history and
the candidate titles; an Evaluation Agent critiques it; the Ranking Agent then
revises using that feedback. Scored with the shared harness (agent_eval) so the
results are directly comparable to the single-agent baseline.

Requirements: OPENAI_API_KEY in the environment.

Usage:
  python rank_items_two_agents.py --category all
  python rank_items_two_agents.py --category All_Beauty --limit 20
"""

from __future__ import annotations

import agent_eval as ae

METHOD = "two_agent"


def pipeline(client, model, rec, temperature) -> dict:
    th, rt = rec["title_hist"], rec["recall_titles"]
    calls, stages = [], []

    # 1. Initial ranking.
    ranking, _, c_rank = ae.rank_call(client, model, th, rt, temperature)
    calls.append(c_rank)
    stages.append(c_rank["latency_s"])

    # 2. Evaluator critiques the ranking.
    feedback, c_eval = ae.text_call(
        client, model, ae.EVALUATOR_SYSTEM_PROMPT,
        ae.evaluator_user(th, rt, ranking), temperature, role="evaluator",
    )
    calls.append(c_eval)
    stages.append(c_eval["latency_s"])

    # 3. Ranker revises using the feedback.
    guidance = {
        "Your previous ranking (candidate numbers, best first)": ", ".join(map(str, ranking)),
        "Reviewer feedback to address": feedback,
    }
    final, valid, c_rerank = ae.rank_call(client, model, th, rt, temperature, guidance)
    calls.append(c_rerank)
    stages.append(c_rerank["latency_s"])

    return {
        "ranking": final, "agent_calls": calls, "stage_latencies": stages,
        "valid_output": valid, "error": None,
    }


def main() -> int:
    args = ae.common_argparser("Two-agent (ranker + evaluator) ranking benchmark.").parse_args()
    ae.run_benchmark(
        METHOD, pipeline, category=args.category, model=args.model,
        temperature=args.temperature, workers=args.workers, limit=args.limit, k=args.k,
        tag=args.tag, sleep=args.sleep,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
