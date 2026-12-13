from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from agentwatch.config import Settings
from agentwatch.server import make_server


def _settings(admin: bool) -> Settings:
    env = {"AGENT_BACKEND": "offline", "AGENT_SIM_LATENCY_SCALE": "0", "AGENT_PORT": "0", "AGENT_HOST": "127.0.0.1"}
    if admin:
        env["AGENT_ENABLE_ADMIN"] = "1"
    return Settings.from_env(env)


@pytest.fixture
def serve():
    servers = []

    def start(admin: bool = False) -> str:
        server = make_server(_settings(admin))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for s in servers:
        s.shutdown()


def call(url: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, bytes, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as err:
        return err.code, err.read(), dict(err.headers)


def test_ask_and_metrics(serve):
    url = serve()
    status, body, _ = call(f"{url}/ask", {"question": "Why lower the DNS TTL before a migration?", "user": "u1"})
    assert status == 200
    payload = json.loads(body)
    assert payload["status"] == "ok" and payload["citations"] == ["net-dns"]

    status, text, headers = call(f"{url}/metrics")
    assert status == 200 and headers["Content-Type"].startswith("text/plain")
    metrics = text.decode()
    for name in (
        "agent_requests_total",
        "agent_request_duration_seconds_bucket",
        "agent_cost_usd_total",
        "agent_daily_budget_usd 50.0",
        "agent_user_hourly_budget_usd 10.0",
    ):
        assert name in metrics


def test_openmetrics_scrape_carries_trace_exemplars(serve):
    url = serve()
    _, body, _ = call(f"{url}/ask", {"question": "What is 2 + 2?", "user": "u2"})
    trace_id = json.loads(body)["trace_id"]
    _, text, headers = call(f"{url}/metrics", headers={"Accept": "application/openmetrics-text; version=1.0.0"})
    assert headers["Content-Type"].startswith("application/openmetrics-text")
    assert f'# {{trace_id="{trace_id}"}}' in text.decode()


def test_callers_trace_context_is_joined(serve):
    url = serve()
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    _, body, _ = call(
        f"{url}/ask",
        {"question": "What is 2 + 2?", "user": "u3"},
        headers={"traceparent": f"00-{trace_id}-00f067aa0ba902b7-01"},
    )
    assert json.loads(body)["trace_id"] == trace_id


def test_bad_requests(serve):
    url = serve()
    assert call(f"{url}/ask", {"question": ""})[0] == 400
    assert call(f"{url}/ask", {"question": "x" * 5000})[0] == 400
    assert call(f"{url}/nope")[0] == 404


def test_admin_routes_are_off_by_default(serve):
    url = serve()
    assert call(f"{url}/admin/faults", {"llm_error_rate": 1})[0] == 403


def test_fault_injection_and_alert_sink(serve):
    url = serve(admin=True)
    status, body, _ = call(f"{url}/admin/faults", {"llm_error_rate": 1})
    assert status == 200 and json.loads(body)["llm_error_rate"] == 1
    assert call(f"{url}/admin/faults", {"bogus": 1})[0] == 400
    assert call(f"{url}/ask", {"question": "What is 2 + 2?"})[0] == 502
    call(f"{url}/admin/faults/reset", {})
    assert call(f"{url}/ask", {"question": "What is 2 + 2?"})[0] == 200

    alert = {"alerts": [{"status": "firing", "labels": {"alertname": "AgentHighErrorRate"}}]}
    assert call(f"{url}/alerts", alert)[0] == 200
    text = call(f"{url}/metrics")[1].decode()
    assert 'agent_alert_notifications_total{alertname="AgentHighErrorRate",status="firing"} 1.0' in text


def test_eval_route_sets_the_score(serve):
    url = serve(admin=True)
    status, body, _ = call(f"{url}/admin/eval", {})
    assert status == 200 and json.loads(body)["score"] == 1.0
    assert 'agent_eval_score{suite="golden"} 1.0' in call(f"{url}/metrics")[1].decode()
