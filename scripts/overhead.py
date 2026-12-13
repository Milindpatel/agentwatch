"""How much time does the instrumentation add to one request?

Runs the agent in-process with the offline model's latency turned off, so the
measured time is the agent loop, the tools and the telemetry, not a model. Three
setups, same questions, interleaved in rounds so machine noise hits all three:

  bare      no-op tracer (metrics still recorded; they can't be switched off)
  traced    real tracer, spans batched to an exporter that drops them
  exported  real tracer, spans serialised to OTLP protobuf as if sent

    python scripts/overhead.py --requests 2000
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opentelemetry import trace  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult  # noqa: E402

from agentwatch.config import Settings  # noqa: E402
from agentwatch.server import build_agent  # noqa: E402


class Drop(SpanExporter):
    def __init__(self, encode: bool = False):
        self.encode = encode
        self.spans = 0
        self.bytes = 0

    def export(self, spans):  # type: ignore[no-untyped-def]
        self.spans += len(spans)
        if self.encode:
            from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

            self.bytes += len(encode_spans(spans).SerializeToString())
        return SpanExportResult.SUCCESS


def make(mode: str):  # type: ignore[no-untyped-def]
    settings = Settings.from_env({"AGENT_BACKEND": "offline", "AGENT_SIM_LATENCY_SCALE": "0"})
    agent = build_agent(settings)
    exporter = None
    if mode == "bare":
        agent.tracer = trace.NoOpTracer()
    else:
        exporter = Drop(encode=mode == "exported")
        provider = TracerProvider()
        provider.add_span_processor(BatchSpanProcessor(exporter, max_queue_size=65536))
        agent.tracer = provider.get_tracer("agentwatch")
        agent._provider = provider  # keep for flush
    return agent, exporter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=ROOT / "bench" / "results")
    args = parser.parse_args()

    questions = [c["question"] for c in json.loads((ROOT / "agentwatch" / "data" / "golden.json").read_text())]
    questions += ["What is 12 * 7 + 5?", "What is 3.5 * 4 - 1?"]
    modes = ["bare", "traced", "exported"]
    setups = {m: make(m) for m in modes}
    times: dict[str, list[float]] = {m: [] for m in modes}
    for agent, _ in setups.values():  # warm up
        for q in questions:
            agent.run(q, user="warmup")
    rounds = args.requests // len(questions)
    for r in range(rounds):
        for m in modes if r % 2 == 0 else reversed(modes):
            agent, _ = setups[m]
            for q in questions:
                t0 = time.perf_counter()
                agent.run(q, user=f"u{r % 40}")
                times[m].append(time.perf_counter() - t0)

    rows = {}
    for m in modes:
        agent, exporter = setups[m]
        if exporter is not None:
            agent._provider.force_flush()
        xs = sorted(times[m])
        rows[m] = {
            "requests": len(xs),
            "mean_ms": round(statistics.fmean(xs) * 1000, 3),
            "p50_ms": round(xs[len(xs) // 2] * 1000, 3),
            "p95_ms": round(xs[int(len(xs) * 0.95)] * 1000, 3),
            "spans_per_request": round(exporter.spans / (len(xs) + len(questions)), 2) if exporter else 0,
            "otlp_bytes_per_request": round(exporter.bytes / (len(xs) + len(questions)))
            if exporter and exporter.bytes
            else None,
        }
    for m in ("traced", "exported"):
        rows[m]["added_mean_ms_vs_bare"] = round(rows[m]["mean_ms"] - rows["bare"]["mean_ms"], 3)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "overhead.json").write_text(
        json.dumps({"python": sys.version.split()[0], "results": rows}, indent=2) + "\n"
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
