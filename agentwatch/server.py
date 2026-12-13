"""HTTP service: POST /ask, GET /metrics, GET /healthz, plus admin and alert-sink routes.

Standard library http.server on threads: the agent spends its time waiting on
the model, so threads are enough and the service stays dependency-light.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from opentelemetry.propagate import extract
from prometheus_client.exposition import choose_encoder

from .agent import BudgetGuard, ResearchAgent
from .config import Settings
from .drift import DriftMonitor, load_baseline
from .evals import run_eval
from .faults import FaultInjector
from .models import ClaudeModel, OfflineModel
from .telemetry import AgentMetrics
from .tools import NoteIndex, load_corpus

log = logging.getLogger("agentwatch")
STATUS_CODES = {"ok": 200, "refused": 200, "budget_exceeded": 429, "error": 502, "max_turns": 502}


def build_agent(settings: Settings, metrics: AgentMetrics | None = None) -> ResearchAgent:
    faults = FaultInjector()
    index = NoteIndex(load_corpus())
    model: Any
    if settings.backend == "claude":
        model = ClaudeModel(settings.model, settings.effort)
    else:
        model = OfflineModel(faults, latency_scale=settings.sim_latency_scale, price_as=settings.model)
    metrics = metrics or AgentMetrics(max_user_labels=settings.max_user_labels)
    metrics.daily_budget.set(settings.daily_budget_usd)
    metrics.user_hourly_budget.set(settings.user_hourly_budget_usd)
    return ResearchAgent(
        model=model,
        index=index,
        metrics=metrics,
        drift=DriftMonitor(load_baseline(), window=settings.drift_window),
        faults=faults,
        budget=BudgetGuard(settings.user_daily_cap_usd),
        max_turns=settings.max_turns,
        trace_content=settings.trace_content,
        request_log=settings.request_log,
    )


class Handler(BaseHTTPRequestHandler):
    agent: ResearchAgent
    settings: Settings
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        log.debug("%s %s", self.address_string(), format % args)

    def _send(self, code: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: Any) -> None:
        self._send(code, json.dumps(payload).encode())

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 64_000:
            raise ValueError("body too large")
        data = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("body must be a JSON object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/metrics":
            encoder, content_type = choose_encoder(self.headers.get("Accept", ""))
            self._send(200, encoder(self.agent.metrics.registry), content_type)
        elif self.path == "/healthz":
            self._json(200, {"ok": True, "backend": self.settings.backend, "model": self.agent.model.name})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
            return
        if self.path == "/ask":
            self._ask(body)
        elif self.path == "/alerts":
            for alert in body.get("alerts", []):
                name = str(alert.get("labels", {}).get("alertname", "unknown"))[:64]
                self.agent.metrics.alerts_received.labels(name, str(alert.get("status", "unknown"))[:16]).inc()
                log.warning("alert %s %s", name, alert.get("status"))
            self._json(200, {"received": len(body.get("alerts", []))})
        elif self.path.startswith("/admin/") and not self.settings.enable_admin:
            self._json(403, {"error": "admin routes are off; set AGENT_ENABLE_ADMIN=1"})
        elif self.path == "/admin/faults":
            try:
                config = self.agent.faults.update(body) if body else self.agent.faults.config
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, asdict(config))
        elif self.path == "/admin/faults/reset":
            self.agent.faults.reset()
            self._json(200, asdict(self.agent.faults.config))
        elif self.path == "/admin/eval":
            score, cases = run_eval(self.agent)
            self._json(200, {"score": round(score, 4), "cases": [asdict(c) for c in cases]})
        else:
            self._json(404, {"error": "not found"})

    def _ask(self, body: dict[str, Any]) -> None:
        question, user = body.get("question"), body.get("user", "anonymous")
        if not isinstance(question, str) or not question.strip() or len(question) > 4000:
            self._json(400, {"error": "question must be a non-empty string under 4000 characters"})
            return
        parent = extract(
            {k.lower(): v for k, v in self.headers.items()}
        )  # join the caller's trace if it sent traceparent
        result = self.agent.run(question.strip(), str(user)[:128], parent=parent)
        payload = asdict(result)
        payload["usage"] = asdict(result.usage)
        self._json(STATUS_CODES.get(result.status, 500), payload)


def schedule_eval(agent: ResearchAgent, interval_s: float, stop: threading.Event) -> threading.Thread:
    def loop() -> None:
        while not stop.wait(interval_s):
            try:
                score, _ = run_eval(agent)
                log.info("scheduled eval score %.3f", score)
            except Exception:  # keep the scheduler alive
                log.exception("scheduled eval failed")

    thread = threading.Thread(target=loop, name="eval-scheduler", daemon=True)
    thread.start()
    return thread


def make_server(settings: Settings, agent: ResearchAgent | None = None) -> ThreadingHTTPServer:
    agent = agent or build_agent(settings)
    handler = type("BoundHandler", (Handler,), {"agent": agent, "settings": settings})
    server = ThreadingHTTPServer((settings.host, settings.port), handler)
    server.daemon_threads = True
    return server
