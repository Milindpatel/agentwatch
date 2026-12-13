import json

import pytest

from agentwatch.tools import Toolbox, ToolError, calculate, find_expression


def test_search_ranks_the_matching_note_first(index):
    hits = index.search("why can a read replica return stale data", k=3)
    assert hits[0][0].id == "db-replication"


def test_topic_labels(index):
    assert index.topic_of("How do I store API keys safely?") == "security"
    assert index.topic_of("What is 12 * 7?") == "math"
    assert index.topic_of("zzzz qqqq") == "other"


@pytest.mark.parametrize(
    ("expr", "value"), [("2 + 3 * 4", 14), ("(1 + 1) ** 3", 8), ("-4 / 2", -2), ("10 % 4", 2), ("2 ^ 3", 8)]
)
def test_calculator(expr, value):
    assert calculate(expr) == value


@pytest.mark.parametrize("expr", ["__import__('os')", "a + 1", "2 ** 1000", "1 / 0", "x" * 300])
def test_calculator_rejects_anything_but_arithmetic(expr):
    with pytest.raises(ToolError):
        calculate(expr)


def test_find_expression():
    assert find_expression("What is 17.5 * 4 + 3?") == "17.5 * 4 + 3"
    assert find_expression("HTTP/2 multiplexing") is None


def test_toolbox_errors_are_tool_errors(index):
    box = Toolbox(index)
    assert json.loads(box.run("search_notes", {"query": "dns ttl", "limit": 9}))[0]["id"] == "net-dns"
    with pytest.raises(ToolError):
        box.run("read_note", {"note_id": "missing"})
    with pytest.raises(ToolError):
        box.run("rm_rf", {})


def test_tool_specs_are_strict(index):
    for spec in Toolbox(index).specs:
        assert spec["strict"] is True
        schema = spec["input_schema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
