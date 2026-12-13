import pytest

from agentwatch.drift import DriftMonitor, groundedness, jensen_shannon, weekly_report

BASE = {"databases": 0.3, "networking": 0.2, "observability": 0.3, "security": 0.1, "math": 0.1}


def test_jensen_shannon_bounds():
    assert jensen_shannon(BASE, BASE) == pytest.approx(0)
    assert jensen_shannon({"a": 1}, {"b": 1}) == pytest.approx(1)
    assert jensen_shannon({"a": 3, "b": 1}, {"a": 1, "b": 3}) == pytest.approx(
        jensen_shannon({"a": 1, "b": 3}, {"a": 3, "b": 1})
    )


def test_security_heavy_traffic_crosses_the_alert_threshold():
    shifted = {"databases": 0.1, "networking": 0.05, "observability": 0.1, "security": 0.7, "math": 0.05}
    assert jensen_shannon(shifted, BASE) > 0.1
    slightly_off = {"databases": 0.33, "networking": 0.18, "observability": 0.28, "security": 0.12, "math": 0.09}
    assert jensen_shannon(slightly_off, BASE) < 0.01


def test_groundedness():
    notes = {"net-dns": "net-dns: DNS caching\n\nLower the TTL a day ahead so the change spreads quickly."}
    assert groundedness("Lower the TTL a day ahead. [net-dns]", notes) == 1.0
    assert groundedness("Lower the TTL a day ahead.", notes) == 0.0  # no citation
    assert groundedness("Lower the TTL. [obs-slos]", notes) == 0.0  # cites a note it never read
    assert 0 < groundedness("Lower the TTL and buy a faster router. [net-dns]", notes) < 1


def test_monitor_window():
    monitor = DriftMonitor(BASE, window=10)
    for _ in range(10):
        jsd, mean = monitor.record("security", 0.4)
    assert jsd > 0.5 and mean == pytest.approx(0.4)


def test_weekly_report_groups_by_iso_week():
    def rec(ts, topic, status="ok", g=1.0):
        return {"ts": ts, "topic": topic, "status": status, "latency_s": 5.0, "cost_usd": 0.03, "groundedness": g}

    monday = 1_765_152_000  # 2025-12-08, a Monday (UTC)
    week = 7 * 86400
    rows = weekly_report(
        [
            rec(monday, "databases"),
            rec(monday + 60, "networking", "error", None),
            rec(monday + week, "security", g=0.5),
        ],
        BASE,
    )
    assert [r.week for r in rows] == ["2025-W50", "2025-W51"]
    assert rows[0].requests == 2 and rows[0].errors == 1
    assert rows[1].groundedness == 0.5
    assert rows[1].topic_jsd > rows[0].topic_jsd
