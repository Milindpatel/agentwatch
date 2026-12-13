"""Static checks on the Prometheus, Alertmanager, Grafana and Compose files.

promtool runs the rule unit tests in CI (see .github/workflows/ci.yml). These
checks catch the mistakes that slip past it: a metric name the app never emits,
a threshold annotation that disagrees with the expression, a stale dashboard.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

from agentwatch.drift import DriftMonitor, load_baseline
from agentwatch.evals import run_eval
from agentwatch.telemetry import AgentMetrics

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
RULES = DEPLOY / "prometheus" / "rules"
METRIC = re.compile(r"\b(agent_[a-z_]+)")
RECORDED = re.compile(r"\b(agent:[a-z0-9_:]+)")


def _load(path: Path):
    return yaml.safe_load(path.read_text())


def _rules():
    for path in sorted(RULES.glob("*.yml")):
        for group in _load(path)["groups"]:
            yield from group["rules"]


def _emitted_metric_names(make_agent) -> set[str]:
    agent = make_agent()
    agent.run("Why lower the DNS TTL before a migration?", user="a")
    agent.faults.update({"tool_error_rate": 1.0})
    agent.run("What is 2 + 2?", user="b")
    agent.faults.reset()
    agent.metrics.daily_budget.set(1)
    agent.metrics.user_hourly_budget.set(1)
    run_eval(agent)
    agent.metrics.alerts_received.labels("x", "firing").inc()
    names = set()
    for metric in agent.metrics.registry.collect():
        for s in metric.samples:
            names.add(s.name)
    return names


def _referenced(text: str) -> set[str]:
    return set(METRIC.findall(text))


def test_every_metric_in_rules_and_dashboards_is_emitted(make_agent):
    emitted = _emitted_metric_names(make_agent)
    texts = [p.read_text() for p in RULES.glob("*.yml")]
    texts += [p.read_text() for p in (DEPLOY / "grafana" / "dashboards").glob("*.json")]
    missing = set().union(*(_referenced(t) for t in texts)) - emitted
    assert not missing, f"referenced but never emitted: {sorted(missing)}"


def test_every_recording_rule_used_is_defined():
    defined = {r["record"] for r in _rules() if "record" in r}
    texts = [p.read_text() for p in RULES.glob("*.yml")]
    texts += [p.read_text() for p in (DEPLOY / "grafana" / "dashboards").glob("*.json")]
    used = set().union(*(set(RECORDED.findall(t)) for t in texts))
    assert used <= defined, sorted(used - defined)


def test_alerts_have_runbooks_and_matching_thresholds():
    runbooks = (ROOT / "docs" / "runbooks.md").read_text()
    anchors = {"#" + h.lower() for h in re.findall(r"^## (\w+)$", runbooks, flags=re.M)}
    alerts = [r for r in _rules() if "alert" in r]
    assert len(alerts) >= 10
    for rule in alerts:
        notes = rule["annotations"]
        assert notes["runbook"].split("docs/runbooks.md")[1] in anchors, rule["alert"]
        assert rule["labels"]["severity"] in {"page", "ticket"}
        if "threshold" in notes:
            assert re.search(rf"[<>] {re.escape(notes['threshold'])}\b", rule["expr"]), rule["alert"]


def test_promtool_tests_cover_the_paging_alerts():
    tests = _load(DEPLOY / "prometheus" / "tests" / "alerts_test.yml")
    covered = {t["alertname"] for case in tests["tests"] for t in case["alert_rule_test"]}
    paging = {r["alert"] for r in _rules() if r.get("labels", {}).get("severity") == "page"}
    assert paging - {"AgentDailySpendOverBudget"} <= covered


def test_dashboards_are_up_to_date_and_valid(tmp_path):
    script = DEPLOY / "grafana" / "build_dashboards.py"
    before = {p.name: p.read_text() for p in (DEPLOY / "grafana" / "dashboards").glob("*.json")}
    subprocess.run([sys.executable, str(script)], check=True)
    after = {p.name: p.read_text() for p in (DEPLOY / "grafana" / "dashboards").glob("*.json")}
    assert before == after, "run deploy/grafana/build_dashboards.py and commit the result"
    datasources = _load(DEPLOY / "grafana" / "provisioning" / "datasources" / "datasources.yml")
    uids = {d["uid"] for d in datasources["datasources"]}
    for text in after.values():
        board = json.loads(text)
        ids = [p["id"] for p in board["panels"]]
        assert len(ids) == len(set(ids))
        for p in board["panels"]:
            assert p["datasource"]["uid"] in uids
            assert p["targets"] and all(t["expr"] for t in p["targets"])


def test_compose_mounts_files_that_exist():
    compose = _load(DEPLOY / "docker-compose.yml")
    for service in compose["services"].values():
        for volume in service.get("volumes", []):
            source = volume.split(":")[0]
            if source.startswith("."):
                assert (DEPLOY / source).exists(), source
    am = _load(DEPLOY / "alertmanager" / "alertmanager.yml")
    assert am["receivers"][0]["webhook_configs"][0]["url"].endswith("/alerts")


def test_baseline_is_a_distribution():
    baseline = load_baseline()
    assert abs(sum(baseline.values()) - 1) < 1e-9
    assert DriftMonitor(baseline).record("databases", 1.0)[0] > 0
    assert AgentMetrics() is not None
