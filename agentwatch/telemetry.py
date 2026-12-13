"""Tracing setup and the Prometheus metrics the dashboards and alerts read."""

from __future__ import annotations

import os
import threading

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

TRACER_NAME = "agentwatch"

# Seconds. Dense around 5-30 s, where a three-call agent request with a large
# model actually lands, so p95 is precise near the alert threshold.
REQUEST_BUCKETS = (0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 45, 60, 120)
LLM_BUCKETS = (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 60)
TOOL_BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1)
COST_BUCKETS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.25, 0.5, 1)


def setup_tracing(
    service_name: str = "agentwatch", extra_processors: list[SpanProcessor] | None = None
) -> TracerProvider:
    """Register a global tracer provider.

    Spans go over OTLP/HTTP when OTEL_EXPORTER_OTLP_ENDPOINT (or the traces-only
    variant) is set: Jaeger locally, or Langfuse / any OTLP backend in production.
    The exporter reads its endpoint and headers from the standard OTEL_* variables.
    """
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    if os.getenv("AGENT_TRACE_CONSOLE") == "1":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    for processor in extra_processors or []:
        provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)
    return provider


class AgentMetrics:
    """All metrics on one registry, so tests and benchmarks can use a fresh one."""

    def __init__(self, registry: CollectorRegistry | None = None, max_user_labels: int = 50):
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.max_user_labels = max_user_labels
        self._users: set[str] = set()
        self._users_lock = threading.Lock()

        self.requests = Counter("agent_requests", "Agent requests by outcome.", ["status"], registry=r)
        self.request_duration = Histogram(
            "agent_request_duration_seconds",
            "End-to-end request time, all model and tool calls included.",
            buckets=REQUEST_BUCKETS,
            registry=r,
        )
        self.request_cost = Histogram(
            "agent_request_cost_usd", "Cost of one request.", buckets=COST_BUCKETS, registry=r
        )
        self.request_turns = Histogram(
            "agent_request_turns", "Model calls per request.", buckets=(1, 2, 3, 4, 5, 6, 8, 10), registry=r
        )
        self.llm_calls = Counter(
            "agent_llm_calls", "Model calls by served model and outcome.", ["model", "status"], registry=r
        )
        self.llm_duration = Histogram(
            "agent_llm_call_duration_seconds", "Model call time.", ["model"], buckets=LLM_BUCKETS, registry=r
        )
        self.tool_calls = Counter("agent_tool_calls", "Tool calls by tool and outcome.", ["tool", "status"], registry=r)
        self.tool_duration = Histogram(
            "agent_tool_call_duration_seconds", "Tool call time.", ["tool"], buckets=TOOL_BUCKETS, registry=r
        )
        self.tokens = Counter("agent_tokens", "Tokens by served model and kind.", ["model", "kind"], registry=r)
        self.cost = Counter("agent_cost_usd", "Spend in US dollars by served model.", ["model"], registry=r)
        self.user_cost = Counter(
            "agent_user_cost_usd",
            "Spend per user (pseudonymous id). Distinct users are capped; the rest count as 'other'.",
            ["user"],
            registry=r,
        )
        self.topic_requests = Counter("agent_topic_requests", "Requests by question topic.", ["topic"], registry=r)
        self.daily_budget = Gauge("agent_daily_budget_usd", "Spend budget for one day.", registry=r)
        self.user_hourly_budget = Gauge("agent_user_hourly_budget_usd", "Spend budget per user per hour.", registry=r)
        self.topic_drift = Gauge(
            "agent_topic_drift_jsd",
            "Jensen-Shannon divergence of recent question topics from the baseline (0 same, 1 disjoint).",
            registry=r,
        )
        self.groundedness = Gauge(
            "agent_answer_groundedness",
            "Rolling mean groundedness of recent answers (0 to 1).",
            registry=r,
        )
        self.eval_score = Gauge("agent_eval_score", "Latest offline eval score (0 to 1).", ["suite"], registry=r)
        self.eval_timestamp = Gauge(
            "agent_eval_last_run_timestamp_seconds", "When the eval last ran.", ["suite"], registry=r
        )
        self.alerts_received = Counter(
            "agent_alert_notifications",
            "Alert notifications received from Alertmanager.",
            ["alertname", "status"],
            registry=r,
        )

    def user_label(self, user: str) -> str:
        """Keep label cardinality bounded: the first N users keep their own series."""
        with self._users_lock:
            if user in self._users:
                return user
            if len(self._users) < self.max_user_labels:
                self._users.add(user)
                return user
        return "other"
