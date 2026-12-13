id: net-tcp-handshake
title: TCP handshake and latency
topic: networking
---
A TCP connection starts with a three-way handshake: SYN, SYN-ACK, ACK. That costs one round trip before any data flows, and TLS adds at least one more. Connection reuse with keep-alive avoids paying the handshake on every request. On high-latency links the round trips dominate, so reusing connections often matters more than raw bandwidth.
