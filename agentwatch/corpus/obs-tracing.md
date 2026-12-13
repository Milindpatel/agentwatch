id: obs-tracing
title: Distributed tracing
topic: observability
---
A trace follows one request across services as a tree of spans. Each span has a start time, a duration, attributes and a parent. Context propagation passes the trace id between services, usually in the W3C traceparent header. Sampling keeps the cost down; tail-based sampling decides after the request finishes, so it can keep every slow or failed trace.
