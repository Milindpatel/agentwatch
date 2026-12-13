id: db-replication
title: Read replicas and lag
topic: databases
---
A read replica applies the primary's write-ahead log and serves read traffic. Replication is usually asynchronous, so a replica can lag behind the primary by milliseconds or, under heavy load, by seconds. Reads that must see a user's own recent write should go to the primary or wait until the replica has caught up to that write's log position. Monitor replication lag in bytes and in seconds.
