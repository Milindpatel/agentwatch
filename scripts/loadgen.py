"""Load run with injected faults, measured from the agent's own /metrics.

Starts the agent in this process (offline model, simulated latency), drives it
with virtual users over HTTP, and walks through phases that each inject one
problem the alerts are meant to catch. At every phase boundary it scrapes
/metrics and computes, from the counter and bucket deltas, the same quantities
the recording rules compute (p95 by bucket interpolation like
histogram_quantile, error ratios, spend per hour). It then checks each against
the threshold written in deploy/prometheus/rules/alerts.yml.

This measures whether a threshold was crossed over the phase. It does not run
Prometheus, so it says nothing about `for:` durations or about alerts firing.

    python scripts/loadgen.py --out bench/results
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from prometheus_client.parser import text_string_to_metric_families

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TOPIC_OF_PREFIX = {"db": "databases", "net": "networking", "obs": "observability", "sec": "security"}


@dataclass
class Phase:
    name: str
    seconds: float
    faults: dict[str, float] = field(default_factory=dict)
    topic_weights: dict[str, float] | None = None
    heavy_sessions: int = 0
    note: str = ""


def phases(scale: float) -> list[Phase]:
    s = scale
    return [
        Phase("baseline", 120 * s, note="normal traffic, baseline topic mix"),
        Phase("error_spike", 60 * s, {"llm_error_rate": 0.15}, note="15% of model calls fail"),
        Phase("slow_model", 60 * s, {"slow_rate": 0.3, "slow_seconds": 12}, note="30% of model calls +12 s"),
        Phase("tool_errors", 60 * s, {"tool_error_rate": 0.25}, note="25% of tool calls fail"),
        Phase("heavy_user", 60 * s, heavy_sessions=8, note="one user runs 8 sessions with no pauses"),
        Phase(
            "topic_shift",
            120 * s,
            topic_weights={"security": 0.7, "databases": 0.1, "networking": 0.1, "observability": 0.05, "math": 0.05},
            note="questions swing to security",
        ),
        Phase("quality_regression", 90 * s, {"answer_drift": 1.0}, note="answers use the wrong note, uncited"),
    ]


def question_pool() -> dict[str, list[str]]:
    golden = json.loads((ROOT / "agentwatch" / "data" / "golden.json").read_text())
    pool: dict[str, list[str]] = {}
    for case in golden:
        topic = TOPIC_OF_PREFIX[case["note"].split("-")[0]]
        pool.setdefault(topic, []).append(case["question"])
    return pool


def pick_question(rng: random.Random, pool: dict[str, list[str]], weights: dict[str, float]) -> str:
    topic = rng.choices(list(weights), weights=list(weights.values()))[0]
    if topic == "math":
        a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(1, 9)
        return f"What is {a} * {b} + {c}?"
    return rng.choice(pool[topic])


class Scrape:
    def __init__(self, text: str):
        self.samples: list[tuple[str, dict[str, str], float]] = []
        for family in text_string_to_metric_families(text):
            for s in family.samples:
                self.samples.append((s.name, dict(s.labels), s.value))

    def sum(self, name: str, **match: Any) -> float:
        total = 0.0
        for n, labels, value in self.samples:
            if n != name:
                continue
            if all(_matches(labels.get(k), want) for k, want in match.items()):
                total += value
        return total

    def buckets(self, name: str) -> dict[float, float]:
        out: dict[float, float] = {}
        for n, labels, value in self.samples:
            if n == f"{name}_bucket":
                le = float(labels["le"])
                out[le] = out.get(le, 0.0) + value
        return out


def _matches(got: str | None, want: Any) -> bool:
    if callable(want):
        return got is not None and bool(want(got))
    return got == want


def quantile(q: float, buckets: dict[float, float]) -> float | None:
    """histogram_quantile: linear interpolation inside the bucket holding the rank."""
    edges = sorted(buckets)
    total = buckets[edges[-1]] if edges else 0
    if total <= 0:
        return None
    rank = q * total
    prev_le, prev_count = 0.0, 0.0
    for le in edges:
        count = buckets[le]
        if count >= rank:
            if le == float("inf"):
                return prev_le
            return prev_le + (le - prev_le) * (rank - prev_count) / max(count - prev_count, 1e-12)
        prev_le, prev_count = le, count
    return prev_le


def thresholds() -> dict[str, float]:
    rules = yaml.safe_load((ROOT / "deploy" / "prometheus" / "rules" / "alerts.yml").read_text())
    out = {}
    for group in rules["groups"]:
        for rule in group["rules"]:
            if "threshold" in rule.get("annotations", {}):
                out[rule["alert"]] = float(rule["annotations"]["threshold"])
    return out


def measure(a: Scrape, b: Scrape, seconds: float, heavy_label: str) -> dict[str, Any]:
    def d(name: str, **m: Any) -> float:
        return b.sum(name, **m) - a.sum(name, **m)

    total = d("agent_requests_total")
    counted = total - d("agent_requests_total", status="budget_exceeded")
    failed = d("agent_requests_total", status=lambda s: s in ("error", "max_turns"))
    tools = d("agent_tool_calls_total")
    tool_err = d("agent_tool_calls_total", status="error")
    hb = {
        le: b.buckets("agent_request_duration_seconds")[le] - a.buckets("agent_request_duration_seconds").get(le, 0)
        for le in b.buckets("agent_request_duration_seconds")
    }
    lb = {
        le: b.buckets("agent_llm_call_duration_seconds")[le] - a.buckets("agent_llm_call_duration_seconds").get(le, 0)
        for le in b.buckets("agent_llm_call_duration_seconds")
    }
    cost = d("agent_cost_usd_total")
    return {
        "seconds": round(seconds, 1),
        "requests": int(total),
        "requests_per_s": round(total / seconds, 2),
        "by_status": {
            s: int(d("agent_requests_total", status=s))
            for s in ("ok", "error", "refused", "budget_exceeded", "max_turns")
        },
        "error_ratio": round(failed / counted, 4) if counted else None,
        "tool_error_ratio": round(tool_err / tools, 4) if tools else None,
        "latency_p50_s": _r(quantile(0.5, hb)),
        "latency_p95_s": _r(quantile(0.95, hb)),
        "llm_call_p95_s": _r(quantile(0.95, lb)),
        "llm_calls": int(d("agent_llm_calls_total")),
        "input_tokens": int(d("agent_tokens_total", kind="input")),
        "output_tokens": int(d("agent_tokens_total", kind="output")),
        "cost_usd": round(cost, 4),
        "cost_per_request_usd": round(cost / total, 5) if total else None,
        "spend_usd_per_hour": round(cost / seconds * 3600, 2),
        "heavy_user_spend_usd_per_hour": round(d("agent_user_cost_usd_total", user=heavy_label) / seconds * 3600, 2),
        "max_other_user_spend_usd_per_hour": round(
            max(
                (
                    (b.sum("agent_user_cost_usd_total", user=u) - a.sum("agent_user_cost_usd_total", user=u))
                    for u in {lab.get("user") for n, lab, _ in b.samples if n == "agent_user_cost_usd_total"}
                    if u not in (heavy_label, None)
                ),
                default=0.0,
            )
            / seconds
            * 3600,
            2,
        ),
        "topic_drift_jsd": _r(b.sum("agent_topic_drift_jsd"), 4),
        "answer_groundedness": _r(b.sum("agent_answer_groundedness"), 4),
        "daily_budget_usd": b.sum("agent_daily_budget_usd"),
        "user_hourly_budget_usd": b.sum("agent_user_hourly_budget_usd"),
    }


def _r(x: float | None, n: int = 2) -> float | None:
    return None if x is None else round(x, n)


def crossings(m: dict[str, Any], t: dict[str, float]) -> dict[str, bool]:
    def gt(x: float | None, y: float) -> bool:
        return x is not None and x > y

    return {
        "AgentHighErrorRate": gt(m["error_ratio"], t["AgentHighErrorRate"]),
        "AgentSlowResponses": gt(m["latency_p95_s"], t["AgentSlowResponses"]),
        "AgentToolErrors": gt(m["tool_error_ratio"], t["AgentToolErrors"]),
        "AgentSpendBurnHigh": m["spend_usd_per_hour"] * 24 > m["daily_budget_usd"],
        "AgentUserSpendHigh": max(m["heavy_user_spend_usd_per_hour"], m["max_other_user_spend_usd_per_hour"])
        > m["user_hourly_budget_usd"],
        "AgentTopicDrift": gt(m["topic_drift_jsd"], t["AgentTopicDrift"]),
        "AgentAnswerGroundednessLow": m["answer_groundedness"] is not None
        and m["answer_groundedness"] < t["AgentAnswerGroundednessLow"],
    }


def post(url: str, payload: dict[str, Any], timeout: float = 300) -> int:
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
            return resp.status
    except urllib.error.HTTPError as err:
        err.read()
        return err.code


def get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read().decode()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=30)
    parser.add_argument("--think", type=float, default=12.0, help="mean seconds between a user's questions")
    parser.add_argument("--scale", type=float, default=1.0, help="multiplies every phase length")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--settle",
        type=float,
        default=30.0,
        help="seconds after a phase starts before measuring, so requests begun under the previous phase finish first",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "bench" / "results")
    args = parser.parse_args()

    os.environ.update(
        {
            "AGENT_BACKEND": "offline",
            "AGENT_ENABLE_ADMIN": "1",
            "AGENT_HOST": "127.0.0.1",
            "AGENT_PORT": str(args.port),
            "AGENT_DRIFT_WINDOW": os.environ.get("AGENT_DRIFT_WINDOW", "100"),
            "AGENT_DAILY_BUDGET_USD": os.environ.get("AGENT_DAILY_BUDGET_USD", "3500"),
            "AGENT_USER_HOURLY_BUDGET_USD": os.environ.get("AGENT_USER_HOURLY_BUDGET_USD", "10"),
        }
    )
    from agentwatch.config import Settings
    from agentwatch.server import make_server

    server = make_server(Settings.from_env())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{args.port}"

    pool = question_pool()
    baseline = json.loads((ROOT / "agentwatch" / "data" / "baseline_topics.json").read_text())
    state: dict[str, Any] = {"weights": baseline, "heavy": 0, "stop": False}

    def user_loop(i: int) -> None:
        rng = random.Random(args.seed * 1000 + i)
        time.sleep(rng.uniform(0, args.think))
        while not state["stop"]:
            post(f"{base}/ask", {"question": pick_question(rng, pool, state["weights"]), "user": f"user-{i:03d}"})
            time.sleep(rng.expovariate(1 / args.think))

    def heavy_loop(j: int) -> None:
        rng = random.Random(args.seed * 7 + j)
        while not state["stop"]:
            if j >= state["heavy"]:
                time.sleep(0.2)
                continue
            post(f"{base}/ask", {"question": pick_question(rng, pool, baseline), "user": "heavy-user-1"})

    threads = [threading.Thread(target=user_loop, args=(i,), daemon=True) for i in range(args.users)]
    threads += [threading.Thread(target=heavy_loop, args=(j,), daemon=True) for j in range(8)]
    for t in threads:
        t.start()

    import hashlib

    heavy_label = hashlib.sha256(b"heavy-user-1").hexdigest()[:12]
    limits = thresholds()
    results = []
    for ph in phases(args.scale):
        post(f"{base}/admin/faults/reset", {})
        if ph.faults:
            post(f"{base}/admin/faults", ph.faults)
        state["weights"] = ph.topic_weights or baseline
        state["heavy"] = ph.heavy_sessions
        time.sleep(args.settle)
        before, t0 = Scrape(get(f"{base}/metrics")), time.monotonic()
        time.sleep(ph.seconds)
        after, t1 = Scrape(get(f"{base}/metrics")), time.monotonic()
        m = measure(before, after, t1 - t0, heavy_label)
        row = {"phase": ph.name, "injected": ph.note, "metrics": m, "crossed": crossings(m, limits)}
        results.append(row)
        crossed = [k for k, v in row["crossed"].items() if v] or ["none"]
        print(
            f"{ph.name:<19} {m['requests']:>5} req  p95 {m['latency_p95_s']}s  err {m['error_ratio']}  "
            f"tool_err {m['tool_error_ratio']}  ${m['spend_usd_per_hour']}/h  "
            f"heavy ${m['heavy_user_spend_usd_per_hour']}/h  "
            f"jsd {m['topic_drift_jsd']}  grounded {m['answer_groundedness']}  -> {', '.join(crossed)}",
            flush=True,
        )

    state["stop"] = True
    post(f"{base}/admin/faults/reset", {})
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "settings": {
            "users": args.users,
            "think_time_mean_s": args.think,
            "phase_scale": args.scale,
            "model_priced_as": "claude-opus-5-5",
            "backend": "offline (simulated latency and token counts)",
            "daily_budget_usd": float(os.environ["AGENT_DAILY_BUDGET_USD"]),
            "user_hourly_budget_usd": float(os.environ["AGENT_USER_HOURLY_BUDGET_USD"]),
            "drift_window": int(os.environ["AGENT_DRIFT_WINDOW"]),
            "settle_s": args.settle,
        },
        "thresholds": limits,
        "phases": results,
    }
    (args.out / "load_run.json").write_text(json.dumps(report, indent=2) + "\n")
    server.shutdown()


if __name__ == "__main__":
    main()
