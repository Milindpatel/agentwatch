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
from .drift import groundedness
from .tools import load_corpus

GOLDEN = Path(__file__).parent / "data" / "golden.json"
FAITHFULNESS_GOLDEN = GOLDEN.with_name("faithfulness.json")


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


@dataclass
class FaithfulnessCase:
    id: str
    lexical_score: float
    reference_score: float
    unsupported_claims: list[str]


class ReferenceFaithfulnessJudge:
    """Replay hand-labeled judgments for exact question, answer and evidence triples."""

    def __init__(self, cases: list[dict], notes: dict[str, str]):
        self._judgments: dict[tuple[str, str, str], tuple[float, list[str]]] = {}
        for item in cases:
            claims = item["claims"]
            if not claims:
                raise ValueError(f"Faithfulness case '{item['id']}' must contain at least one claim")
            unsupported = [claim["text"] for claim in claims if not claim["supported"]]
            key = (item["question"], item["answer"], notes[item["note"]])
            self._judgments[key] = ((len(claims) - len(unsupported)) / len(claims), unsupported)

    def judge_faithfulness(self, question: str, answer: str, cited_note_text: str) -> tuple[float, list[str]]:
        """Return the reference score and unsupported claims for a labeled input.

        Reject inputs without an exact reference judgment rather than guessing.
        """
        key = (question, answer, cited_note_text)
        if key not in self._judgments:
            raise ValueError("No reference judgment for this question, answer and cited note text")
        score, unsupported = self._judgments[key]
        return score, list(unsupported)


def run_faithfulness_eval(path: Path = FAITHFULNESS_GOLDEN) -> list[FaithfulnessCase]:
    """Compare lexical scores with replayed, labeled claim judgments on fixed answers.

    The reference judge replays fixture verdicts. A live semantic judge can be
    evaluated against these labels later; this run never calls a model.
    """
    notes = {note.id: f"{note.id}: {note.title}\n\n{note.body}" for note in load_corpus()}
    items = json.loads(path.read_text(encoding="utf-8"))
    judge = ReferenceFaithfulnessJudge(items, notes)
    rows = []
    for item in items:
        note_text = notes[item["note"]]
        score, unsupported = judge.judge_faithfulness(item["question"], item["answer"], note_text)
        rows.append(
            FaithfulnessCase(
                id=item["id"],
                lexical_score=groundedness(item["answer"], {item["note"]: note_text}),
                reference_score=score,
                unsupported_claims=unsupported,
            )
        )
    return rows


def print_faithfulness_eval(cases: list[FaithfulnessCase]) -> None:
    print("Offline faithfulness eval (replayed fixture judgments)")
    print(f"{'Case':<24} {'Lexical':>8} {'Reference':>9} {'Gap':>8}")
    for case in cases:
        gap = case.reference_score - case.lexical_score
        print(f"{case.id:<24} {case.lexical_score:8.3f} {case.reference_score:9.3f} {gap:+8.3f}")
        for claim in case.unsupported_claims:
            print(f"  Unsupported: {claim}")
