id: sec-rate-limits
title: Rate limiting abuse
topic: security
---
Rate limits protect a service from abuse and from runaway clients. A token bucket allows short bursts while holding the long-run rate. Limit per user or per key rather than only globally, so one client cannot starve the others. Return HTTP 429 with a Retry-After header so well-behaved clients back off.
