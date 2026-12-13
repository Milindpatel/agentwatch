"""The research agent loop, with a span, metrics and a log line for everything it does.

Trace shape for one request:

    agent.run                       user, topic, status, turns, tokens, cost
    ├── gen_ai.chat <model>         one per model call: tokens, cost, stop reason
    │   └── (anthropic SDK span)    only with the real Claude backend
    ├── execute_tool search_notes
    ├── gen_ai.chat <model>
    ├── execute_tool read_note
    └── gen_ai.chat <model>
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from .drift import DriftMonitor, citations, groundedness
from .faults import FaultInjector
from .models import Model, ModelError
from .pricing import Usage, cost_usd
from .telemetry import TRACER_NAME, AgentMetrics
from .tools import NoteIndex, Toolbox, ToolError


@dataclass
class Result:
    status: str  # ok | error | refused | budget_exceeded | max_turns
    answer: str
    citations: list[str]
    turns: int
    usage: Usage
    cost_usd: float
    latency_s: float
    topic: str
    trace_id: str
    groundedness: float | None = None
    error: str | None = None
    tools_used: list[str] = field(default_factory=list)


class BudgetGuard:
    """Optional hard cap on one user's spend per UTC day."""

    def __init__(self, daily_cap_usd: float | None):
        self.cap = daily_cap_usd
        self._spent: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(user: str) -> tuple[str, str]:
        return user, datetime.now(UTC).strftime("%Y-%m-%d")

    def allowed(self, user: str) -> bool:
        if self.cap is None:
            return True
        with self._lock:
            return self._spent.get(self._key(user), 0.0) < self.cap

    def add(self, user: str, amount: float) -> None:
        with self._lock:
            key = self._key(user)
            self._spent[key] = self._spent.get(key, 0.0) + amount


class ResearchAgent:
    def __init__(
        self,
        model: Model,
        index: NoteIndex,
        metrics: AgentMetrics,
        drift: DriftMonitor,
        faults: FaultInjector | None = None,
        budget: BudgetGuard | None = None,
        max_turns: int = 8,
        trace_content: bool = False,
        request_log: Path | None = None,
    ):
        self.model = model
        self.index = index
        self.toolbox = Toolbox(index)
        self.metrics = metrics
        self.drift = drift
        self.faults = faults or FaultInjector()
        self.budget = budget or BudgetGuard(None)
        self.max_turns = max_turns
        self.trace_content = trace_content
        self.request_log = request_log
        self._log_lock = threading.Lock()
        self.tracer = trace.get_tracer(TRACER_NAME)

    def run(
        self,
        question: str,
        user: str,
        parent: otel_context.Context | None = None,
        track_drift: bool = True,
    ) -> Result:
        start = time.perf_counter()
        topic = self.index.topic_of(question)
        with self.tracer.start_as_current_span("agent.run", context=parent, kind=SpanKind.SERVER) as span:
            span.set_attribute("agent.user.hash", _user_hash(user))
            span.set_attribute("agent.topic", topic)
            span.set_attribute("gen_ai.agent.name", "research-agent")
            if self.trace_content:
                span.set_attribute("agent.question", question)
            trace_id = format(span.get_span_context().trace_id, "032x")

            if not self.budget.allowed(user):
                result = Result("budget_exceeded", "", [], 0, Usage(), 0.0, 0.0, topic, trace_id)
                span.set_status(Status(StatusCode.ERROR, "user over daily budget"))
            else:
                result = self._loop(question, topic, trace_id, span)
            result.latency_s = time.perf_counter() - start

            span.set_attribute("agent.status", result.status)
            span.set_attribute("agent.turns", result.turns)
            span.set_attribute("gen_ai.usage.input_tokens", result.usage.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", result.usage.output_tokens)
            span.set_attribute("agent.cost_usd", round(result.cost_usd, 6))
            if result.groundedness is not None:
                span.set_attribute("agent.groundedness", round(result.groundedness, 4))
            if self.trace_content and result.answer:
                span.set_attribute("agent.answer", result.answer)

        self._record(result, user, track_drift)
        return result

    def _loop(self, question: str, topic: str, trace_id: str, span: trace.Span) -> Result:
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        usage, cost, turns = Usage(), 0.0, 0
        notes_read: dict[str, str] = {}
        tools_used: list[str] = []
        turn = None
        while turns < self.max_turns:
            turns += 1
            try:
                turn = self._call_model(messages, turns)
            except ModelError as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, "model call failed"))
                return Result(
                    "error", "", [], turns, usage, cost, 0.0, topic, trace_id, error=str(exc), tools_used=tools_used
                )
            usage += turn.usage
            cost += turn.extra["cost_usd"]
            if turn.stop_reason == "refusal":
                span.set_attribute("agent.refusal_category", turn.refusal_category or "unspecified")
                return Result("refused", turn.text, [], turns, usage, cost, 0.0, topic, trace_id, tools_used=tools_used)
            messages.append({"role": "assistant", "content": turn.assistant_content})
            if not turn.tool_uses:
                break
            results = []
            for tool_use in turn.tool_uses:
                tools_used.append(tool_use.name)
                content, is_error = self._call_tool(tool_use.name, tool_use.input, tool_use.id)
                if not is_error and tool_use.name == "read_note":
                    notes_read[str(tool_use.input.get("note_id"))] = content
                block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_use.id, "content": content}
                if is_error:
                    block["is_error"] = True
                results.append(block)
            messages.append({"role": "user", "content": results})
        else:
            span.set_status(Status(StatusCode.ERROR, "hit max turns"))
            return Result("max_turns", "", [], turns, usage, cost, 0.0, topic, trace_id, tools_used=tools_used)

        answer = turn.text if turn else ""
        score = None if "calculator" in tools_used else groundedness(answer, notes_read)
        return Result(
            "ok",
            answer,
            citations(answer),
            turns,
            usage,
            cost,
            0.0,
            topic,
            trace_id,
            groundedness=score,
            tools_used=tools_used,
        )

    def _call_model(self, messages: list[dict[str, Any]], turn_no: int):
        m = self.metrics
        with self.tracer.start_as_current_span(f"gen_ai.chat {self.model.name}", kind=SpanKind.CLIENT) as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.system", "anthropic")
            span.set_attribute("gen_ai.request.model", self.model.name)
            span.set_attribute("agent.turn", turn_no)
            started = time.perf_counter()
            served = self.model.name
            try:
                cfg = self.faults.config
                if self.faults.roll(cfg.slow_rate):
                    span.add_event("fault.slow", {"seconds": cfg.slow_seconds})
                    time.sleep(cfg.slow_seconds)
                if self.faults.roll(cfg.llm_error_rate):
                    raise ModelError("injected fault: upstream 529 overloaded")
                turn = self.model.complete(self.model.system, messages, self.toolbox.specs)
            except ModelError as exc:
                elapsed = time.perf_counter() - started
                m.llm_calls.labels(served, "error").inc()
                m.llm_duration.labels(served).observe(elapsed)
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise
            elapsed = time.perf_counter() - started
            served = turn.model
            cost = cost_usd(served, turn.usage)
            turn.extra["cost_usd"] = cost
            u = turn.usage
            span.set_attribute("gen_ai.response.model", served)
            span.set_attribute("gen_ai.response.finish_reasons", [turn.stop_reason])
            span.set_attribute("gen_ai.usage.input_tokens", u.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", u.output_tokens)
            span.set_attribute("gen_ai.usage.cache_read_input_tokens", u.cache_read_tokens)
            span.set_attribute("gen_ai.usage.cache_creation_input_tokens", u.cache_write_tokens)
            span.set_attribute("agent.cost_usd", round(cost, 6))
            status = "refused" if turn.stop_reason == "refusal" else "ok"
            m.llm_calls.labels(served, status).inc()
            m.llm_duration.labels(served).observe(elapsed)
            for kind, n in (
                ("input", u.input_tokens),
                ("output", u.output_tokens),
                ("cache_read", u.cache_read_tokens),
                ("cache_write", u.cache_write_tokens),
            ):
                if n:
                    m.tokens.labels(served, kind).inc(n)
            m.cost.labels(served).inc(cost)
            return turn

    def _call_tool(self, name: str, tool_input: dict[str, Any], call_id: str) -> tuple[str, bool]:
        with self.tracer.start_as_current_span(f"execute_tool {name}", kind=SpanKind.INTERNAL) as span:
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", name)
            span.set_attribute("gen_ai.tool.call.id", call_id)
            started = time.perf_counter()
            try:
                if self.faults.roll(self.faults.config.tool_error_rate):
                    raise ToolError("injected fault: notes store timed out")
                content, status = self.toolbox.run(name, tool_input), "ok"
            except ToolError as exc:
                content, status = f"Error: {exc}", "error"
                span.set_status(Status(StatusCode.ERROR, str(exc)))
            self.metrics.tool_duration.labels(name).observe(time.perf_counter() - started)
            self.metrics.tool_calls.labels(name, status).inc()
            span.set_attribute("agent.tool.status", status)
            return content, status == "error"

    def _record(self, result: Result, user: str, track_drift: bool) -> None:
        m = self.metrics
        m.requests.labels(result.status).inc()
        m.topic_requests.labels(result.topic).inc()
        if result.status != "budget_exceeded":
            m.request_duration.observe(result.latency_s, exemplar={"trace_id": result.trace_id})
            m.request_cost.observe(result.cost_usd)
            m.request_turns.observe(result.turns)
            m.user_cost.labels(m.user_label(_user_hash(user))).inc(result.cost_usd)
            self.budget.add(user, result.cost_usd)
        if result.status == "ok" and track_drift:
            jsd, mean = self.drift.record(result.topic, result.groundedness)
            m.topic_drift.set(jsd)
            if mean is not None:
                m.groundedness.set(mean)
        if self.request_log:
            line = json.dumps(
                {
                    "ts": time.time(),
                    "user": _user_hash(user),
                    "topic": result.topic,
                    "status": result.status,
                    "latency_s": round(result.latency_s, 4),
                    "turns": result.turns,
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                    "cost_usd": round(result.cost_usd, 6),
                    "groundedness": None if result.groundedness is None else round(result.groundedness, 4),
                    "trace_id": result.trace_id,
                }
            )
            with self._log_lock, self.request_log.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def _user_hash(user: str) -> str:
    """A stable pseudonym for logs and spans, so raw user ids stay out of trace storage."""
    return hashlib.sha256(user.encode()).hexdigest()[:12]
