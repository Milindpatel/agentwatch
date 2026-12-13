id: net-http2
title: HTTP/2 multiplexing
topic: networking
---
HTTP/2 carries many requests over one TCP connection as independent streams, so a slow response no longer blocks the ones behind it at the HTTP layer. Headers are compressed with HPACK. A lost TCP packet still stalls every stream on the connection, which is one reason HTTP/3 moved to QUIC over UDP.
