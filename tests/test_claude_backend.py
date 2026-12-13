"""ClaudeModel against a local stub of the Messages API, through the real SDK.

Checks the request the agent sends (adaptive thinking, effort, refusal fallback,
caching, strict tools) and that cost is priced on the model that served the call.
No network and no API key.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import pytest

from agentwatch.agent import ResearchAgent
from agentwatch.drift import DriftMonitor, load_baseline
from agentwatch.models import ClaudeModel
from agentwatch.pricing import Usage, cost_usd
from agentwatch.telemetry import AgentMetrics


def _message(content, stop_reason, model="claude-opus-5-5", **usage):
    return {
        "id": "msg_stub",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("input", 900),
            "output_tokens": usage.get("output", 120),
            "cache_read_input_tokens": usage.get("cache_read", 0),
            "cache_creation_input_tokens": usage.get("cache_write", 0),
        },
    }


SCRIPT = [
    _message(
        [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "tool_use", "id": "toolu_1", "name": "search_notes", "input": {"query": "dns ttl", "limit": 3}},
        ],
        "tool_use",
        cache_write=900,
    ),
    _message(
        [{"type": "tool_use", "id": "toolu_2", "name": "read_note", "input": {"note_id": "net-dns"}}],
        "tool_use",
        cache_read=900,
    ),
    _message(
        [
            {
                "type": "text",
                "text": "Lower the TTL a day ahead so the new address spreads quickly. [net-dns]",
            }
        ],
        "end_turn",
        # Served by a different model, as after a refusal fallback.
        model="claude-sonnet-5-5",
    ),
]


@pytest.fixture
def stub():
    servers = []

    def start(script: list[dict]) -> tuple[str, list[dict]]:
        requests: list[dict] = []
        responses = list(script)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                payload = json.dumps(responses.pop(0)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}", requests

    yield start
    for server in servers:
        server.shutdown()


def _agent(base_url: str, index) -> ResearchAgent:
    client = anthropic.Anthropic(api_key="test-key", base_url=base_url, max_retries=0)
    return ResearchAgent(
        model=ClaudeModel("claude-opus-5-5", effort="medium", client=client),
        index=index,
        metrics=AgentMetrics(),
        drift=DriftMonitor(load_baseline()),
    )


def test_claude_backend_end_to_end(stub, index, spans):
    base_url, requests = stub(SCRIPT)
    agent = _agent(base_url, index)
    result = agent.run("Why lower the DNS TTL before a migration?", user="ivan")

    assert result.status == "ok"
    assert result.citations == ["net-dns"]
    assert result.turns == 3
    assert result.groundedness and result.groundedness > 0.8

    first = requests[0]["body"]
    assert first["model"] == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["output_config"] == {"effort": "medium"}
    assert first["fallbacks"] == "default"
    assert first["cache_control"] == {"type": "ephemeral"}
    assert all(t["strict"] for t in first["tools"])
    assert "server-side-fallback-2026-07-01" in requests[0]["headers"]["anthropic-beta"]
    # The thinking block from turn 1 goes back unchanged (append-only history).
    assert requests[1]["body"]["messages"][1]["content"][0]["type"] == "thinking"
    assert requests[2]["body"]["messages"][4]["content"][0]["type"] == "tool_result"

    expected = (
        cost_usd("claude-opus-5-5", Usage(900, 120, 0, 900))
        + cost_usd("claude-opus-5-5", Usage(900, 120, 900, 0))
        + cost_usd("claude-sonnet-5-5", Usage(900, 120))
    )
    assert result.cost_usd == pytest.approx(expected)
    reg = agent.metrics.registry
    assert reg.get_sample_value("agent_llm_calls_total", {"model": "claude-sonnet-5-5", "status": "ok"}) == 1
    assert reg.get_sample_value("agent_tokens_total", {"model": "claude-opus-5-5", "kind": "cache_read"}) == 900

    # The SDK's own span for each API request nests under the agent's model-call span.
    finished = spans.get_finished_spans()
    chats = {s.context.span_id for s in finished if s.name.startswith("gen_ai.chat")}
    sdk_spans = [s for s in finished if s.name.startswith("anthropic.")]
    assert len(sdk_spans) == 3
    assert all(s.parent.span_id in chats for s in sdk_spans)
    # The SDK sends W3C trace context so API-side spans can join the same trace.
    assert requests[0]["headers"].get("traceparent", "").startswith("00-")


def test_refusal_is_reported_not_retried(stub, index):
    refusal = _message([], "refusal")
    refusal["stop_details"] = {"type": "refusal", "category": "cyber", "explanation": "declined"}
    base_url, requests = stub([refusal])
    agent = _agent(base_url, index)
    result = agent.run("Why lower the DNS TTL before a migration?", user="judy")
    assert result.status == "refused"
    assert len(requests) == 1
    assert agent.metrics.registry.get_sample_value("agent_requests_total", {"status": "refused"}) == 1


def test_api_errors_become_failed_requests(index):
    # Nothing listens on this port, so the SDK raises a connection error.
    agent = _agent("http://127.0.0.1:9", index)
    result = agent.run("Why lower the DNS TTL before a migration?", user="ken")
    assert result.status == "error"
    assert result.error and "connection" in result.error
