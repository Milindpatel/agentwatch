id: net-load-balancing
title: Load balancing strategies
topic: networking
---
Round robin spreads requests evenly but ignores how busy each server is. Least connections sends new work to the server with the fewest open requests, which suits requests of uneven length. Consistent hashing sends the same key to the same server, which keeps caches warm. Health checks remove failing servers from the pool so the balancer stops sending them traffic.
