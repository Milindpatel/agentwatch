# Runbooks

One section per alert in `deploy/prometheus/rules/alerts.yml`. Each says what the
alert means, what to look at first, and the usual fixes. Dashboards: **Agent
overview** and **Agent quality and drift** in Grafana; traces in Jaeger (or
Langfuse). Every latency exemplar on the overview dashboard links to its trace.

## AgentDown

Prometheus can't scrape the agent. Check the container or process is running and
`GET /healthz` answers. If it restarts in a loop, read its logs for a bad setting
(for example `AGENT_BACKEND=claude` with no credentials).

## AgentHighErrorRate

More than 5% of requests that reached the model failed for 2 minutes.

1. Overview, "Requests by outcome": is it `error` (model call failed) or `max_turns`?
2. Overview, "Model call p95 by served model" and the `agent_llm_calls_total{status="error"}`
   series: which model is failing?
3. Open a failed trace: the `gen_ai.chat` span holds the exception. HTTP 429 or 529
   from the API means rate limits or overload: lower concurrency or add backoff at
   the edge. `max_turns` usually means a prompt or tool change made the model loop.

## AgentSlowResponses

p95 end-to-end time is above 20 seconds for 5 minutes.

1. Click a slow exemplar on "Response time" to open its trace.
2. Compare the `gen_ai.chat` spans with the `execute_tool` spans: model time or tool time?
3. Model time: check "Tokens per second" for longer outputs, and the effort setting
   (`AGENT_EFFORT`). Turns per request rising (quality dashboard) means more round trips.
4. Tool time: the notes store or calculator is slow; check its own dashboards.

## AgentToolErrors

More than 10% of tool calls failed for 5 minutes. The agent retries once and then
answers without a citation, so this shows up as lower groundedness too. Use the
"Tool error ratio" panel to find the tool, then the `execute_tool` spans for the error text.

## AgentSpendBurnHigh

At the last hour's spend rate, the day would end over `AGENT_DAILY_BUDGET_USD`.
Check "Top users by spend per hour" (one heavy user?), "Cost per request" (longer
prompts or answers after a change?), and "Tokens per second" by kind (cache reads
dropping to zero means the prompt prefix changed and caching stopped working).

## AgentDailySpendOverBudget

The last 24 hours spent more than the daily budget. Decide with the budget owner
whether to raise the budget, set `AGENT_USER_DAILY_CAP_USD` to cap heavy users, or
move routine questions to a smaller model.

## AgentUserSpendHigh

One user is spending above `AGENT_USER_HOURLY_BUDGET_USD` per hour. The `user`
label is a pseudonymous id (the first 12 hex digits of a SHA-256 of the user id),
the same id that appears on spans and in the request log, so the request log shows
what they are doing. A script in a loop is the usual cause. Set a per-user daily
cap if it keeps happening.

## AgentTopicDrift

The mix of question topics has stayed more than 0.1 (Jensen-Shannon divergence)
from the baseline for 30 minutes. This is not an outage: it means people are
asking about different things than the eval set and baseline cover. Look at the
"Question topics" panel, then decide whether to add notes and golden questions for
the new topic, or update `agentwatch/data/baseline_topics.json` if the change is
expected.

## AgentAnswerGroundednessLow

Recent answers are less supported by the notes they cite (rolling mean below 0.7
for 15 minutes). Common causes: a prompt or model change, tool errors (answers
without citations score 0), or a new topic the notes don't cover. Run
`python -m agentwatch eval` against the current version and compare with the last
weekly score.

## AgentEvalScoreLow

The golden eval scored below 0.8. Run `python -m agentwatch eval` to see which
questions failed: a wrong citation points to retrieval, a low groundedness score
points to the answer step.

## AgentEvalStale

The weekly eval hasn't run for 8 days. Check the agent's logs for
"scheduled eval failed", and that `AGENT_EVAL_INTERVAL_S` is set as intended.
