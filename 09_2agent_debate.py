"""
Two-agent debate ranking pipeline (4 sequential turns).

Two ranking agents argue toward a better ranking, then one delivers the verdict:
  1. Ranker 1 ranks the candidates from the history (opening position).
  2. Ranker 2 sees Ranker 1's ranking, critiques it, and gives its own ranking
     (the rebuttal).
  3. Ranker 1 sees Ranker 2's counter-ranking alongside its own opening, then defends
     or revises into an updated ranking.
  4. Ranker 2 reads the FULL debate transcript and outputs the single final ranking
     (the verdict).

All four turns are on the critical path (each depends on the previous), so sequential
and parallel latency coincide here -- the cost of debate is real round-trips, not
parallelizable.

The first three turns run at --debate-temperature (>0) so the two agents genuinely
diverge instead of instantly agreeing; the closing verdict runs at the base
temperature for a stable final answer. Every turn is the shared ranking agent given
the running debate as guidance, so each output is a clean, parseable permutation.

Logged as method "two_agent_debate". Scored with the shared harness (agent_eval).

Requirements: OPENAI_API_KEY in the environment.

Usage:
  python 09_2agent_debate.py --category all
  python 09_2agent_debate.py --category All_Beauty --limit 20 --debate-temperature 0.4
"""

from __future__ import annotations

from functools import partial

import agent_eval as ae

METHOD = "two_agent_debate"


def _csv(ranking) -> str:
    return ", ".join(map(str, ranking))


def pipeline(client, model, rec, temperature, *, debate_temperature) -> dict:
    th, rt = rec["title_hist"], rec["recall_titles"]
    calls, stages = [], []

    # Turn 1: Ranker 1 opens with its own ranking.
    r1, _, c1 = ae.rank_call(client, model, th, rt, debate_temperature)
    calls.append(c1)
    stages.append(c1["latency_s"])

    # Turn 2: Ranker 2 rebuts -- critique Ranker 1's ranking, then give its own.
    g2 = {
        "Another agent's ranking (best first, candidate numbers)": _csv(r1),
        "Your task": "Critique the ranking above where you disagree, then give your own "
                     "ranking of all candidates.",
    }
    r2, _, c2 = ae.rank_call(client, model, th, rt, debate_temperature, g2)
    calls.append(c2)
    stages.append(c2["latency_s"])

    # Turn 3: Ranker 1 responds -- weigh Ranker 2's rebuttal against its own opening.
    g3 = {
        "Your own previous ranking (best first, candidate numbers)": _csv(r1),
        "The other agent's counter-ranking (best first, candidate numbers)": _csv(r2),
        "Your task": "Weigh the other agent's disagreements against your own view; "
                     "defend or revise, then give your updated ranking.",
    }
    r1b, _, c3 = ae.rank_call(client, model, th, rt, debate_temperature, g3)
    calls.append(c3)
    stages.append(c3["latency_s"])

    # Turn 4: Ranker 2 reads the whole debate and delivers the final verdict.
    transcript = (
        f"Ranker 1 (opening): {_csv(r1)}\n"
        f"Ranker 2 (rebuttal): {_csv(r2)}\n"
        f"Ranker 1 (response): {_csv(r1b)}"
    )
    g4 = {
        "Full debate transcript (rankings best first, candidate numbers)": transcript,
        "Your task": "As the final arbiter, weigh the whole debate and output the single "
                     "best final ranking of all candidates.",
    }
    final, valid, c4 = ae.rank_call(client, model, th, rt, temperature, g4)
    calls.append(c4)
    stages.append(c4["latency_s"])

    return {
        "ranking": final, "agent_calls": calls, "stage_latencies": stages,
        "valid_output": valid, "error": None,
    }


def main() -> int:
    parser = ae.common_argparser(
        "Two-agent debate (ranker1 -> ranker2 -> ranker1 -> ranker2 verdict) benchmark."
    )
    parser.add_argument("--debate-temperature", type=float, default=0.4,
                        help="Sampling temperature for the debate turns so the two "
                             "agents diverge (default: 0.4). The closing verdict uses "
                             "the base --temperature.")
    args = parser.parse_args()

    pipe = partial(pipeline, debate_temperature=args.debate_temperature)
    ae.run_benchmark(
        METHOD, pipe, category=args.category, model=args.model,
        temperature=args.temperature, workers=args.workers, limit=args.limit, k=args.k,
        tag=args.tag, sleep=args.sleep,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
