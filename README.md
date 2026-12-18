# agentwatch

Observability for a live AI agent: a tool-using research agent on the Claude API,
with every request, model call and tool call traced through OpenTelemetry, Prometheus
metrics for latency, errors, tokens and spend, provisioned Grafana dashboards,
alert rules with runbooks, and weekly drift tracking on question topics and answer
quality.

It runs without an API key: an offline model stands in for Claude, with realistic
token counts and latency, priced as Claude Opus 5.5. Set `ANTHROPIC_API_KEY` and the
same code calls the real model.

## What's in it

| Part | What it does |
| --- | --- |
| `agentwatch/agent.py` | The agent loop. Claude searches a small set of team notes, reads one, and answers with citations. Calculator tool for arithmetic. |
| `agentwatch/models.py` | `ClaudeModel` (Messages API: adaptive thinking, effort, prompt caching, strict tools, server-side fallback on refusal) and `OfflineModel`. |
| `agentwatch/telemetry.py` | Tracer setup (OTLP to Jaeger, Langfuse or any collector) and every Prometheus metric. |
| `agentwatch/drift.py` | Topic drift (Jensen-Shannon divergence from a baseline mix), answer groundedness, weekly report. |
| `agentwatch/evals.py` | Golden eval: 16 questions with the note each answer should cite. Runs weekly in the service. |
| `agentwatch/server.py` | HTTP service: `POST /ask`, `GET /metrics`, `GET /healthz`, Alertmanager webhook, fault injection. |
| `deploy/` | Prometheus scrape config, recording and alert rules with promtool tests, Alertmanager, Grafana provisioning and two dashboards, Docker Compose for the whole stack. |
| `docs/runbooks.md` | What each alert means and what to check first. |
| `scripts/loadgen.py` | Load run that injects faults phase by phase and checks each alert threshold against the measured metrics. |
| `scripts/overhead.py` | What tracing costs per request. |

## One request, as a trace

```
agent.run                       SERVER  agent.user.hash, agent.topic, status, turns, tokens, cost, groundedness
├── gen_ai.chat claude-opus-5-5 CLIENT  gen_ai.usage.input_tokens / output_tokens / cache tokens, agent.cost_usd,
│   └── anthropic.* (SDK spans)         gen_ai.response.model (the model that actually served it)
├── execute_tool search_notes   INTERNAL
├── gen_ai.chat claude-opus-5-5
├── execute_tool read_note
└── gen_ai.chat claude-opus-5-5         final answer
```

Incoming `traceparent` headers are honoured, so the agent's spans join the caller's
trace, and the Anthropic SDK forwards the context to the API. Span and attribute
names follow the OpenTelemetry GenAI semantic conventions, which is what Langfuse
reads to show model calls, tokens and cost.

## Offline faithfulness comparison

```bash
python -m agentwatch eval-faithfulness
```

The fixed answers in `agentwatch/data/faithfulness.json` include a factual
paraphrase, contradictions, a wrong number, and a partially supported answer.
The report shows the existing lexical groundedness score next to a reference
score (the fraction of labeled claims supported by the cited note), the
signed difference and any unsupported claims. `ReferenceFaithfulnessJudge`
replays the curated claim verdicts through
`judge_faithfulness(question, answer, cited_note_text)`, which returns a score
and unsupported claims for an exact labeled input. The reference scores can
be used to evaluate a future live judge. No API key or network connection is
needed. The weekly golden score is evaluated independently.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

python -m agentwatch ask "Why lower the DNS TTL before a migration?"
python -m agentwatch eval                 # golden eval score
python -m agentwatch serve                # http://localhost:8000
pytest -q
```

To use Claude instead of the offline model:

```bash
ant auth login   # or set ANTHROPIC_API_KEY
AGENT_BACKEND=claude python -m agentwatch serve
```

The whole stack (agent, Prometheus, Alertmanager, Grafana, Jaeger):

```bash
docker compose -f deploy/docker-compose.yml up --build
# Grafana http://localhost:3000   Jaeger http://localhost:16686   Prometheus http://localhost:9090
python scripts/loadgen.py --port 8765   # or point your own traffic at :8000
```

### Sending traces to Langfuse

The exporter reads the standard OpenTelemetry variables, so Langfuse needs no code:

```bash
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=https://cloud.langfuse.com/api/public/otel/v1/traces
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic $(printf '%s:%s' "$LANGFUSE_PUBLIC_KEY" "$LANGFUSE_SECRET_KEY" | base64 -w0)"
```

Use your region's host (for example `us.cloud.langfuse.com`) or your self-hosted URL.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `AGENT_BACKEND` | `claude` if a key is set, else `offline` | Which model to use |
| `AGENT_MODEL` | `claude-opus-5-5` | Model id (also the price list the offline model uses) |
| `AGENT_EFFORT` | `medium` | Effort level sent to Claude |
| `AGENT_DAILY_BUDGET_USD` | `50` | Daily spend the burn-rate alerts compare against |
| `AGENT_USER_HOURLY_BUDGET_USD` | `10` | Per-user spend per hour before `AgentUserSpendHigh` |
| `AGENT_USER_DAILY_CAP_USD` | unset | Hard per-user cap: requests over it get HTTP 429 |
| `AGENT_TRACE_CONTENT` | off | Set to `1` to put questions and answers on spans |
| `AGENT_REQUEST_LOG` | unset | JSONL file of request metadata, for the weekly drift report |
| `AGENT_DRIFT_WINDOW` | `200` | Requests in the rolling drift window |
| `AGENT_EVAL_INTERVAL_S` | one week | How often the service runs the golden eval |
| `AGENT_ENABLE_ADMIN` | off | Turns on `/admin/faults` and `/admin/eval` (demo and load tests only) |
| `AGENT_MAX_USER_LABELS` | `50` | Distinct users that get their own metric series |

## Dashboards and alerts

**Agent overview** shows requests per second, error ratio, p95 response time with
exemplars that open the trace in Jaeger, outcomes, model-call p95 by the model that
actually served the call, tool errors, tokens per second by kind (input, output,
cache read, cache write), spend rate against the daily budget, cost per request and
the top users by spend.

**Agent quality and drift** shows the topic mix, its divergence from the baseline,
rolling answer groundedness, the golden eval score and when it last ran, refusals,
and turns per request.

| Alert | Fires when | Severity |
| --- | --- | --- |
| AgentDown | Prometheus can't scrape the agent for 1 m | page |
| AgentHighErrorRate | Over 5% of requests fail for 2 m (with real traffic) | page |
| AgentSlowResponses | p95 response time over 20 s for 5 m | page |
| AgentToolErrors | Over 10% of tool calls fail for 5 m | ticket |
| AgentSpendBurnHigh | Last hour's spend rate would pass the daily budget, for 15 m | ticket |
| AgentDailySpendOverBudget | Last 24 h spend is over the daily budget | page |
| AgentUserSpendHigh | One user spends over the hourly budget, for 5 m | ticket |
| AgentTopicDrift | Topic mix diverges from baseline by over 0.1 for 30 m | ticket |
| AgentAnswerGroundednessLow | Rolling groundedness under 0.7 for 15 m | ticket |
| AgentEvalScoreLow | Golden eval under 0.8 | ticket |
| AgentEvalStale | Eval hasn't run for 8 days | ticket |

Alertmanager posts notifications back to the agent's `/alerts` route, which counts
them in `agent_alert_notifications_total`, so the overview dashboard shows what fired.

## Design choices

- **A hand-written agent loop on the Messages API.** The tool runner and Managed
  Agents would run the loop for me, but then I can't put a span around each model
  call and each tool call, or attribute tokens and cost to one request. Owning the
  loop is the point of the project.
- **Cost from the model that answered.** With server-side fallback, a refused request
  can be answered by another model. Cost and the `model` label come from
  `response.model`, not from the model that was asked, so spend stays right when
  fallback happens. Cache reads and writes are priced separately.
- **Prompt caching on.** The system prompt and tool definitions are the same on every
  call, so the request carries `cache_control`, and the dashboard shows cache-read
  tokens. If they drop to zero, something changed the prompt prefix.
- **Users are pseudonyms, and the label count is capped.** Spans, metrics and logs
  carry the first 12 hex digits of a SHA-256 of the user id, never the id itself.
  Only the first 50 users get their own `user` series, the rest share `other`, so a
  traffic spike can't blow up Prometheus.
- **Metadata on spans by default.** Questions and answers can hold personal or
  confidential text, so they go on spans only with `AGENT_TRACE_CONTENT=1`. Topic,
  status, tokens, cost and groundedness are always there.
- **Exemplars link metrics to traces.** Each latency observation carries its trace
  id, so a slow point on the p95 graph opens the exact trace.
- **Thresholds live in one place.** Every alert repeats its threshold in an
  annotation; a test checks it matches the expression, and the load run reads it from
  there.
- **Drift is two signals.** Topic drift says people ask different things than the
  baseline and eval cover. Groundedness says answers have stopped matching the notes
  they cite. The weekly golden eval catches a regression even when traffic looks normal.
- **Dashboards are generated.** `deploy/grafana/build_dashboards.py` writes the JSON;
  CI fails if the committed files differ from its output.

## Performance

All numbers below were measured on a 4-core cloud container with Python 3.13, using
the offline model. Raw results are in `bench/results/`.

### Load run with injected faults

`python scripts/loadgen.py` starts the agent, sends traffic from 30 users (mean
12 s between a user's questions) and moves through seven phases. Each phase injects
one fault through the admin API, waits 30 s so requests started under the previous
phase finish, then measures 60 to 120 s. Quantities are computed from `/metrics`
deltas the same way the recording rules compute them, and compared with the
thresholds in `alerts.yml`. For the run, the daily budget was set to $3,500 so normal
traffic sits at about 75% of it, and the drift window to 100 requests.

| Phase | Fault injected | Requests | p95 (s) | Error ratio | Tool errors | Spend $/h | Measured signal | Thresholds crossed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| baseline | none | 181 | 13.7 | 0 | 0 | 108.51 | JSD 0.001, groundedness 1.00 | none |
| error_spike | 15% of model calls fail | 105 | 13.4 | 0.391 | 0 | 87.01 | | AgentHighErrorRate |
| slow_model | 30% of model calls +12 s | 50 | 42.5 | 0 | 0 | 62.30 | model-call p95 18.6 s | AgentSlowResponses |
| tool_errors | 25% of tool calls fail | 74 | 14.9 | 0 | 0.288 | 104.17 | groundedness 0.84 | AgentToolErrors |
| heavy_user | one user, 8 sessions, no pauses | 141 | 14.1 | 0 | 0 | 174.22 | that user $63.34/h | AgentSpendBurnHigh, AgentUserSpendHigh |
| topic_shift | 70% security questions | 174 | 13.8 | 0 | 0 | 105.45 | JSD 0.303 | AgentTopicDrift |
| quality_regression | answers use the wrong note | 127 | 14.4 | 0 | 0 | 99.39 | groundedness 0.05 | AgentAnswerGroundednessLow |

Each fault crossed the threshold of the alert written for it and no other, and the
baseline crossed none. Some notes on reading it:

- A 15% failure rate per model call became a 39% failure rate per request, because a
  request makes about three model calls and any one failing fails the request
  (1 − 0.85³ ≈ 0.39). That's why the error alert is on requests, not on calls.
- Normal users peaked at $6.80/h each against the $10/h per-user threshold; the heavy
  user reached $63.34/h. Total spend at $174/h projects to $4,181 a day, over the
  $3,500 budget; baseline projects to $2,604.
- With tool errors, the agent retries once and then answers without a citation, so
  groundedness dipped to 0.84 but stayed above the 0.7 threshold, and only the tool
  alert crossed.
- At baseline a request averaged 2.9 model calls, 1,798 input and 639 output tokens
  (thinking included), and $0.020 at Claude Opus 5.5 prices. p50 was 9.3 s.

This shows each threshold separates the fault from normal traffic. It does not show
Prometheus evaluating the rules or Alertmanager firing: the phases are shorter than
the 5 m rate windows and the `for:` durations. The promtool unit tests in
`deploy/prometheus/tests/` cover the rules' timing, and run in CI.

### Tracing overhead

`python scripts/overhead.py` runs 3,600 requests per setup with the offline model's
latency set to zero, so the time measured is the agent loop, tools and telemetry.

| Setup | Mean | p50 | p95 | Spans per request |
| --- | ---: | ---: | ---: | ---: |
| No-op tracer (metrics still on) | 0.41 ms | 0.33 ms | 0.49 ms | 0 |
| Spans recorded and batched | 0.63 ms | 0.51 ms | 0.81 ms | 5.8 |
| Spans also encoded to OTLP | 0.61 ms | 0.50 ms | 0.78 ms | 5.8 |

Tracing adds about 0.2 ms to a request that takes about 9 s at the median, under
0.01%. Each request's spans come to about 2.3 KB of OTLP protobuf. Encoding happens
on the batch processor's background thread, which is why it doesn't show in request
time.

## What was and wasn't run live

Run for this README:

- The test suite (47 tests), including the Claude backend against a local stub of
  the Messages API through the real Anthropic SDK, which checks the request shape,
  thinking-block replay, fallback pricing and the SDK's own spans.
- The load run and overhead benchmark above, using the offline model.
- `ruff` and the dashboard generator.

Not run here:

- **No real Claude API calls.** Token counts, latency and cost in the numbers above
  come from the offline model, priced at Claude Opus 5.5 list prices. Real answers
  paraphrase, so real groundedness scores will be lower than the offline 1.0.
- **Prometheus, Alertmanager, Grafana, Jaeger and Langfuse weren't running.** The
  environment I built this in had no Docker. The promtool unit tests and
  `amtool check-config` are in CI, and the load run checks thresholds against
  measured metrics, but no alert was seen firing end to end and the dashboards
  weren't opened in Grafana.
- The container image tags in `deploy/docker-compose.yml` weren't pulled.

## License

MIT
