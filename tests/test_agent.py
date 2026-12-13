from opentelemetry.trace import StatusCode

from agentwatch.pricing import Usage, cost_usd
from tests.conftest import sample


def test_answers_with_a_citation_and_records_cost(make_agent):
    agent = make_agent()
    result = agent.run("Why lower the DNS TTL before a migration?", user="alice")
    assert result.status == "ok"
    assert result.citations == ["net-dns"]
    assert result.turns == 3
    assert result.groundedness == 1.0
    assert result.cost_usd == cost_usd("claude-opus-5-5", result.usage) > 0
    assert sample(agent, "agent_requests_total", {"status": "ok"}) == 1
    assert sample(agent, "agent_llm_calls_total", {"model": "claude-opus-5-5", "status": "ok"}) == 3
    assert sample(agent, "agent_tool_calls_total", {"tool": "search_notes", "status": "ok"}) == 1
    assert sample(agent, "agent_cost_usd_total", {"model": "claude-opus-5-5"}) == result.cost_usd
    tokens = sample(agent, "agent_tokens_total", {"model": "claude-opus-5-5", "kind": "input"})
    assert tokens == result.usage.input_tokens


def test_one_trace_per_request_with_model_and_tool_spans(make_agent, spans):
    agent = make_agent()
    result = agent.run("Why lower the DNS TTL before a migration?", user="alice")
    finished = spans.get_finished_spans()
    names = [s.name for s in finished]
    assert names == [
        "gen_ai.chat claude-opus-5-5",
        "execute_tool search_notes",
        "gen_ai.chat claude-opus-5-5",
        "execute_tool read_note",
        "gen_ai.chat claude-opus-5-5",
        "agent.run",
    ]
    root = finished[-1]
    assert format(root.context.trace_id, "032x") == result.trace_id
    assert all(s.context.trace_id == root.context.trace_id for s in finished)
    assert all(s.parent.span_id == root.context.span_id for s in finished[:-1])
    chat = finished[0]
    assert chat.attributes["gen_ai.usage.input_tokens"] > 0
    assert chat.attributes["agent.cost_usd"] > 0
    assert root.attributes["agent.topic"] == "networking"
    # Raw user ids and question text stay out of spans unless content tracing is on.
    assert "alice" not in str(root.attributes)
    assert "agent.question" not in root.attributes


def test_content_tracing_is_opt_in(make_agent, spans):
    make_agent(trace_content=True).run("What is 6 * 7?", user="bob")
    root = spans.get_finished_spans()[-1]
    assert root.attributes["agent.question"] == "What is 6 * 7?"
    assert root.attributes["agent.answer"] == "The result is 42."


def test_model_failure_is_a_failed_request(make_agent, spans):
    agent = make_agent()
    agent.faults.update({"llm_error_rate": 1.0})
    result = agent.run("Why do indexes slow down writes?", user="carol")
    assert result.status == "error"
    assert sample(agent, "agent_requests_total", {"status": "error"}) == 1
    assert sample(agent, "agent_llm_calls_total", {"model": "claude-opus-5-5", "status": "error"}) == 1
    root = spans.get_finished_spans()[-1]
    assert root.status.status_code is StatusCode.ERROR


def test_tool_failures_are_retried_then_reported_without_citation(make_agent):
    agent = make_agent()
    agent.faults.update({"tool_error_rate": 1.0})
    result = agent.run("Why do indexes slow down writes?", user="dave")
    assert result.status == "ok"
    assert result.citations == []
    assert result.groundedness == 0.0
    assert sample(agent, "agent_tool_calls_total", {"tool": "search_notes", "status": "error"}) == 2


def test_answer_drift_shows_up_as_low_groundedness(make_agent):
    agent = make_agent()
    agent.faults.update({"answer_drift": 1.0})
    result = agent.run("Why do indexes slow down writes?", user="erin")
    assert result.status == "ok"
    assert result.groundedness == 0.0
    assert sample(agent, "agent_answer_groundedness") == 0.0


def test_daily_cap_blocks_after_the_budget_is_spent(make_agent):
    agent = make_agent(cap=0.001)
    first = agent.run("Why lower the DNS TTL before a migration?", user="frank")
    second = agent.run("Why lower the DNS TTL before a migration?", user="frank")
    other = agent.run("Why lower the DNS TTL before a migration?", user="grace")
    assert (first.status, second.status, other.status) == ("ok", "budget_exceeded", "ok")
    assert sample(agent, "agent_requests_total", {"status": "budget_exceeded"}) == 1


def test_user_label_cardinality_is_capped(make_agent):
    agent = make_agent(max_user_labels=2)
    for user in ("u1", "u2", "u3", "u4"):
        agent.run("What is 1 + 1?", user=user)
    users = {
        s.labels["user"]
        for metric in agent.metrics.registry.collect()
        if metric.name == "agent_user_cost_usd"
        for s in metric.samples
    }
    assert len(users) == 3 and "other" in users


def test_request_log_has_metadata_only(make_agent, tmp_path):
    log = tmp_path / "requests.jsonl"
    agent = make_agent(request_log=log)
    agent.run("Where should API keys be stored?", user="heidi")
    line = log.read_text()
    assert '"topic": "security"' in line
    assert "heidi" not in line and "API keys" not in line


def test_cost_uses_cache_prices():
    usage = Usage(input_tokens=1000, output_tokens=100, cache_read_tokens=10_000, cache_write_tokens=2000)
    assert round(cost_usd("claude-opus-5-5", usage), 6) == round((4000 + 2000 + 2000 + 10_000) / 1e6, 6)
