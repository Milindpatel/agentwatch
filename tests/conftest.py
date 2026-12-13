from __future__ import annotations

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentwatch.agent import BudgetGuard, ResearchAgent
from agentwatch.drift import DriftMonitor, load_baseline
from agentwatch.faults import FaultInjector
from agentwatch.models import OfflineModel
from agentwatch.telemetry import AgentMetrics, setup_tracing
from agentwatch.tools import NoteIndex, load_corpus

EXPORTER = InMemorySpanExporter()
setup_tracing("agentwatch-tests", extra_processors=[SimpleSpanProcessor(EXPORTER)])


@pytest.fixture
def spans():
    EXPORTER.clear()
    return EXPORTER


@pytest.fixture(scope="session")
def index() -> NoteIndex:
    return NoteIndex(load_corpus())


@pytest.fixture
def make_agent(index):
    def factory(cap: float | None = None, max_user_labels: int = 50, **kwargs) -> ResearchAgent:
        faults = FaultInjector(seed=3)
        return ResearchAgent(
            model=OfflineModel(faults, latency_scale=0),
            index=index,
            metrics=AgentMetrics(max_user_labels=max_user_labels),
            drift=DriftMonitor(load_baseline(), window=50),
            faults=faults,
            budget=BudgetGuard(cap),
            **kwargs,
        )

    return factory


def sample(agent: ResearchAgent, name: str, labels: dict[str, str] | None = None) -> float:
    value = agent.metrics.registry.get_sample_value(name, labels or {})
    return value or 0.0
