"""Drift: are users asking different things, and are answers getting worse?

Two signals, both exported as gauges and both summarised per week from the
request log:
- topic drift: Jensen-Shannon divergence between the topic mix of recent
  questions and a baseline mix;
- groundedness: whether each answer cites a note the agent actually read and
  how much of the answer is supported by that note's text.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .tools import tokenize

DEFAULT_BASELINE = Path(__file__).parent / "data" / "baseline_topics.json"
CITATION = re.compile(r"\[([a-z0-9-]+)\]")


def jensen_shannon(p: dict[str, float], q: dict[str, float]) -> float:
    """JS divergence in bits: 0 for identical mixes, 1 for disjoint ones."""
    keys = set(p) | set(q)
    ps, qs = sum(p.values()) or 1.0, sum(q.values()) or 1.0
    total = 0.0
    for k in keys:
        a, b = p.get(k, 0.0) / ps, q.get(k, 0.0) / qs
        m = (a + b) / 2
        if a > 0:
            total += 0.5 * a * math.log2(a / m)
        if b > 0:
            total += 0.5 * b * math.log2(b / m)
    return max(0.0, min(1.0, total))


def citations(answer: str) -> list[str]:
    return CITATION.findall(answer)


def groundedness(answer: str, notes_read: dict[str, str]) -> float:
    """0 when the answer cites nothing or cites a note it never read; otherwise the
    share of the answer's content words that appear in the cited notes."""
    cited = citations(answer)
    if not cited or any(c not in notes_read for c in cited):
        return 0.0
    support = set()
    for c in cited:
        support |= set(tokenize(notes_read[c]))
    words = [w for w in tokenize(CITATION.sub("", answer)) if not w.isdigit()]
    if not words:
        return 0.0
    return sum(w in support for w in words) / len(words)


def load_baseline(path: Path = DEFAULT_BASELINE) -> dict[str, float]:
    return json.loads(path.read_text(encoding="utf-8"))


class DriftMonitor:
    """Rolling windows of recent topics and groundedness scores."""

    def __init__(self, baseline: dict[str, float], window: int = 200):
        self.baseline = baseline
        self._topics: deque[str] = deque(maxlen=window)
        self._scores: deque[float] = deque(maxlen=window)
        self._lock = threading.Lock()

    def record(self, topic: str, score: float | None) -> tuple[float, float | None]:
        with self._lock:
            self._topics.append(topic)
            if score is not None:
                self._scores.append(score)
            jsd = jensen_shannon(dict(Counter(self._topics)), self.baseline)
            mean = sum(self._scores) / len(self._scores) if self._scores else None
        return jsd, mean


@dataclass
class WeekRow:
    week: str
    requests: int
    errors: int
    topic_mix: dict[str, float]
    topic_jsd: float
    groundedness: float | None
    p95_latency_s: float
    spend_usd: float


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def weekly_report(records: Iterable[dict], baseline: dict[str, float]) -> list[WeekRow]:
    """Group request-log records by ISO week."""
    weeks: dict[str, list[dict]] = {}
    for rec in records:
        ts = datetime.fromtimestamp(rec["ts"], tz=UTC)
        year, week, _ = ts.isocalendar()
        weeks.setdefault(f"{year}-W{week:02d}", []).append(rec)
    rows = []
    for week in sorted(weeks):
        recs = weeks[week]
        topics = Counter(r["topic"] for r in recs)
        n = sum(topics.values())
        scores = [r["groundedness"] for r in recs if r.get("groundedness") is not None]
        rows.append(
            WeekRow(
                week=week,
                requests=len(recs),
                errors=sum(r["status"] != "ok" for r in recs),
                topic_mix={t: round(c / n, 3) for t, c in sorted(topics.items())},
                topic_jsd=round(jensen_shannon(dict(topics), baseline), 4),
                groundedness=round(sum(scores) / len(scores), 4) if scores else None,
                p95_latency_s=round(_p95([r["latency_s"] for r in recs]), 3),
                spend_usd=round(sum(r["cost_usd"] for r in recs), 4),
            )
        )
    return rows


def read_log(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
