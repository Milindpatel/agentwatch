id: net-dns
title: DNS caching and TTLs
topic: networking
---
DNS answers carry a time to live that tells resolvers how long to cache them. A long TTL reduces lookups but slows down failover, because clients keep using the old address until the cached answer expires. Before a planned migration, lower the TTL a day ahead so the change spreads quickly. Some clients ignore TTLs and cache longer, so keep the old address serving for a while.
