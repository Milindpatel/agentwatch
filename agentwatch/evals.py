"""A small golden eval: does the agent cite the right note, and is the answer grounded?

Run it on a schedule (weekly by default, from the server) or by hand with
`python -m agentwatch eval`. The score is exported as agent_eval_score{suite="golden"}.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .agent import ResearchAgent

GOLDEN = Path(__file__).parent / "data" / "golden.json"


@dataclass
class EvalCase:
    question: str
    note: str
    cited_right_note: bool
    groundedness: float
    score: float
    status: str


def run_eval(agent: ResearchAgent, path: Path = GOLDEN, suite: str = "golden") -> tuple[float, list[EvalCase]]:
    cases = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        result = agent.run(item["question"], user="eval-runner", track_drift=False)
        right = item["note"] in result.citations
        g = result.groundedness or 0.0
        # Half for citing the expected note, half for how well the text is supported.
        score = (0.5 if right else 0.0) + 0.5 * g if result.status == "ok" else 0.0
        cases.append(EvalCase(item["question"], item["note"], right, g, score, result.status))
    overall = sum(c.score for c in cases) / len(cases) if cases else 0.0
    agent.metrics.eval_score.labels(suite).set(overall)
    agent.metrics.eval_timestamp.labels(suite).set(time.time())
    return overall, cases
