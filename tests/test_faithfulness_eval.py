import pytest

from agentwatch.__main__ import main
from agentwatch.evals import ReferenceFaithfulnessJudge, run_faithfulness_eval


def test_faithfulness_comparison():
    cases = {case.id: case for case in run_faithfulness_eval()}
    exact = cases["dns-exact"]
    assert exact.lexical_score == exact.reference_score == 1.0
    paraphrase = cases["dns-paraphrase"]
    assert paraphrase.reference_score == 1.0
    assert paraphrase.lexical_score < 0.7
    assert paraphrase.unsupported_claims == []
    for case_id in ("indexes-contradiction", "tcp-wrong-number"):
        case = cases[case_id]
        assert case.lexical_score == 1.0
        assert case.reference_score == 0.0
        assert len(case.unsupported_claims) == 1
    mixed = cases["indexes-mixed"]
    assert mixed.lexical_score == 1.0
    assert mixed.reference_score == pytest.approx(0.5)
    assert mixed.unsupported_claims == ["Indexes speed up writes."]


def test_reference_judge_requires_exact_labeled_evidence():
    cases = [
        {
            "id": "test",
            "question": "How do indexes affect writes?",
            "answer": "Indexes speed up writes.",
            "note": "indexes",
            "claims": [{"text": "Indexes speed up writes.", "supported": False}],
        }
    ]
    note_text = "Indexes slow down writes."
    judge = ReferenceFaithfulnessJudge(cases, {"indexes": note_text})
    assert judge.judge_faithfulness(cases[0]["question"], cases[0]["answer"], note_text) == (
        0.0,
        ["Indexes speed up writes."],
    )
    with pytest.raises(ValueError, match="No reference judgment"):
        judge.judge_faithfulness(cases[0]["question"], cases[0]["answer"], "Different evidence")


def test_reference_judge_rejects_empty_claims():
    with pytest.raises(ValueError, match="empty.*at least one claim"):
        ReferenceFaithfulnessJudge([{"id": "empty", "claims": []}], {})


def test_faithfulness_cli_runs_without_credentials(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("AGENT_BACKEND", "claude")
    assert main(["eval-faithfulness"]) == 0
    report = capsys.readouterr().out
    assert "replayed fixture judgments" in report
    assert "Lexical" in report and "Reference" in report and "Gap" in report
    assert "dns-paraphrase" in report and "indexes-contradiction" in report
    assert "Unsupported: Indexes speed up writes." in report
