id: obs-percentiles
title: Latency percentiles
topic: observability
---
Averages hide slow requests, so latency is reported as percentiles. The p95 is the value that 95 percent of requests come in under. Percentiles cannot be averaged across servers; aggregate histogram buckets first and compute the percentile from the combined histogram. Choose bucket boundaries around your objectives so the estimate is precise where it matters.
