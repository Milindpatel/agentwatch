"""Generate the Grafana dashboards from one place.

    python deploy/grafana/build_dashboards.py

Writes deploy/grafana/dashboards/*.json, which Grafana loads through
provisioning. A test fails if the committed JSON is out of date with this file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT = Path(__file__).parent / "dashboards"
PROM = {"type": "prometheus", "uid": "prometheus"}


def _thresholds(*steps: tuple[float | None, str]) -> dict[str, Any]:
    return {"mode": "absolute", "steps": [{"value": v, "color": c} for v, c in steps]}


def panel(
    kind: str,
    title: str,
    targets: list[tuple[str, str]],
    grid: tuple[int, int, int, int],
    unit: str = "short",
    description: str = "",
    thresholds: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
    custom: dict[str, Any] | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
) -> dict[str, Any]:
    x, y, w, h = grid
    defaults: dict[str, Any] = {"unit": unit}
    if thresholds:
        defaults["thresholds"] = thresholds
    if custom:
        defaults["custom"] = custom
    if min_value is not None:
        defaults["min"] = min_value
    if max_value is not None:
        defaults["max"] = max_value
    return {
        "type": kind,
        "title": title,
        "description": description,
        "datasource": PROM,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [
            {"datasource": PROM, "expr": expr, "legendFormat": legend, "refId": chr(65 + i)}
            for i, (expr, legend) in enumerate(targets)
        ],
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": options or {},
    }


def threshold_line() -> dict[str, Any]:
    return {"thresholdsStyle": {"mode": "line+area"}, "fillOpacity": 10}


def dashboard(uid: str, title: str, panels: list[dict[str, Any]], tags: list[str]) -> dict[str, Any]:
    for i, p in enumerate(panels, start=1):
        p["id"] = i
    return {
        "uid": uid,
        "title": title,
        "tags": tags,
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "refresh": "30s",
        "time": {"from": "now-1h", "to": "now"},
        "panels": panels,
        "templating": {"list": []},
        "annotations": {"list": []},
        "links": [
            {"title": "Quality and drift", "type": "link", "url": "/d/agentwatch-quality"},
            {"title": "Overview", "type": "link", "url": "/d/agentwatch-overview"},
        ],
    }


def overview() -> dict[str, Any]:
    red_at = lambda v: _thresholds((None, "green"), (v, "red"))  # noqa: E731
    panels = [
        panel("stat", "Requests per second", [("agent:requests:rate5m", "req/s")], (0, 0, 4, 4), "reqps"),
        panel(
            "stat",
            "Error ratio (5m)",
            [("agent:request_error_ratio:rate5m", "errors")],
            (4, 0, 4, 4),
            "percentunit",
            "Alert AgentHighErrorRate pages above 5%.",
            red_at(0.05),
        ),
        panel(
            "stat",
            "p95 response time (5m)",
            [("agent:request_latency_seconds:p95_5m", "p95")],
            (8, 0, 4, 4),
            "s",
            "Alert AgentSlowResponses pages above 20 s.",
            red_at(20),
        ),
        panel(
            "stat",
            "Spend, last 24 h",
            [("sum(increase(agent_cost_usd_total[24h]))", "spend")],
            (12, 0, 4, 4),
            "currencyUSD",
        ),
        panel("stat", "Daily budget", [("max(agent_daily_budget_usd)", "budget")], (16, 0, 4, 4), "currencyUSD"),
        panel(
            "stat",
            "Alerts firing",
            [('count(ALERTS{alertstate="firing", alertname=~"Agent.*"}) or vector(0)', "firing")],
            (20, 0, 4, 4),
            "short",
            thresholds=red_at(1),
        ),
        panel(
            "timeseries",
            "Response time",
            [
                ("agent:request_latency_seconds:p50_5m", "p50"),
                ("agent:request_latency_seconds:p95_5m", "p95"),
            ],
            (0, 4, 12, 8),
            "s",
            "End to end, every model and tool call included. Exemplars link to traces.",
            red_at(20),
            custom=threshold_line(),
        ),
        panel(
            "timeseries",
            "Requests by outcome",
            [("sum by (status) (rate(agent_requests_total[5m]))", "{{status}}")],
            (12, 4, 12, 8),
            "reqps",
            custom={"stacking": {"mode": "normal"}, "fillOpacity": 30},
        ),
        panel(
            "timeseries",
            "Model call p95 by served model",
            [("agent:llm_latency_seconds:p95_5m", "{{model}}")],
            (0, 12, 8, 8),
            "s",
        ),
        panel(
            "timeseries",
            "Tool error ratio",
            [
                ("agent:tool_error_ratio:rate5m", "all tools"),
                (
                    'sum by (tool) (rate(agent_tool_calls_total{status="error"}[5m]))'
                    " / clamp_min(sum by (tool) (rate(agent_tool_calls_total[5m])), 1e-9)",
                    "{{tool}}",
                ),
            ],
            (8, 12, 8, 8),
            "percentunit",
            thresholds=red_at(0.1),
            custom=threshold_line(),
        ),
        panel(
            "timeseries",
            "Tokens per second",
            [("sum by (kind) (agent:tokens:rate5m)", "{{kind}}")],
            (16, 12, 8, 8),
            "short",
        ),
        panel(
            "timeseries",
            "Spend rate vs daily budget",
            [
                ("agent:spend_usd_per_hour:rate1h * 24", "projected spend per day"),
                ("max(agent_daily_budget_usd)", "daily budget"),
            ],
            (0, 20, 12, 8),
            "currencyUSD",
            "Alert AgentSpendBurnHigh opens a ticket when the projection stays above budget for 15 minutes.",
        ),
        panel(
            "timeseries",
            "Cost per request",
            [
                ("histogram_quantile(0.5, sum by (le) (rate(agent_request_cost_usd_bucket[5m])))", "p50"),
                ("histogram_quantile(0.95, sum by (le) (rate(agent_request_cost_usd_bucket[5m])))", "p95"),
                ("sum(rate(agent_request_cost_usd_sum[5m])) / sum(rate(agent_request_cost_usd_count[5m]))", "mean"),
            ],
            (12, 20, 12, 8),
            "currencyUSD",
        ),
        panel(
            "bargauge",
            "Top users by spend per hour (15m rate)",
            [("topk(10, agent:user_spend_usd_per_hour:rate15m)", "{{user}}")],
            (0, 28, 24, 8),
            "currencyUSD",
            "Users are pseudonymous ids. Red past the per-user hourly budget (AgentUserSpendHigh).",
            red_at(10),
            options={
                "orientation": "horizontal",
                "displayMode": "gradient",
                "reduceOptions": {"calcs": ["lastNotNull"]},
            },
        ),
    ]
    return dashboard("agentwatch-overview", "Agent overview: latency, errors, tokens, spend", panels, ["agentwatch"])


def quality() -> dict[str, Any]:
    panels = [
        panel(
            "timeseries",
            "Question topics (share of traffic)",
            [
                (
                    "sum by (topic) (rate(agent_topic_requests_total[30m]))"
                    " / ignoring(topic) group_left sum(rate(agent_topic_requests_total[30m]))",
                    "{{topic}}",
                )
            ],
            (0, 0, 12, 9),
            "percentunit",
            custom={"stacking": {"mode": "normal"}, "fillOpacity": 40},
            min_value=0,
            max_value=1,
        ),
        panel(
            "timeseries",
            "Topic drift from baseline (JS divergence)",
            [("max(agent_topic_drift_jsd)", "drift")],
            (12, 0, 12, 9),
            "short",
            "0 means the same mix as the baseline, 1 means no overlap. AgentTopicDrift fires above 0.1 for 30 minutes.",
            _thresholds((None, "green"), (0.1, "orange")),
            custom=threshold_line(),
            min_value=0,
        ),
        panel(
            "timeseries",
            "Answer groundedness (rolling)",
            [("max(agent_answer_groundedness)", "groundedness")],
            (0, 9, 12, 9),
            "percentunit",
            "Share of recent answers' words supported by the notes they cite. 0 when an answer cites nothing.",
            _thresholds((None, "red"), (0.7, "green")),
            custom=threshold_line(),
            min_value=0,
            max_value=1,
        ),
        panel(
            "stat",
            "Golden eval score",
            [('agent_eval_score{suite="golden"}', "score")],
            (12, 9, 6, 9),
            "percentunit",
            "Runs weekly. AgentEvalScoreLow fires below 0.8.",
            _thresholds((None, "red"), (0.8, "green")),
        ),
        panel(
            "stat",
            "Eval last ran",
            [('(time() - agent_eval_last_run_timestamp_seconds{suite="golden"})', "age")],
            (18, 9, 6, 9),
            "s",
            "AgentEvalStale fires after 8 days.",
            _thresholds((None, "green"), (8 * 86400, "red")),
        ),
        panel(
            "timeseries",
            "Refusals and turns per request",
            [
                ('sum(rate(agent_requests_total{status="refused"}[15m]))', "refusals/s"),
                (
                    "sum(rate(agent_request_turns_sum[15m])) / sum(rate(agent_request_turns_count[15m]))",
                    "turns/request",
                ),
            ],
            (0, 18, 24, 8),
            "short",
            "A rise in turns per request is often the first sign of a model or prompt change.",
        ),
    ]
    return dashboard("agentwatch-quality", "Agent quality and drift", panels, ["agentwatch"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, board in (("agent-overview.json", overview()), ("agent-quality.json", quality())):
        (OUT / name).write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
