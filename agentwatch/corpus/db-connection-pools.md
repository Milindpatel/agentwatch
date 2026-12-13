id: db-connection-pools
title: Connection pooling
topic: databases
---
Opening a database connection is expensive, so applications keep a pool of open connections and lend them to requests. A pool that is too small makes requests queue; a pool that is too large overloads the database with concurrent work. A common starting point is a few connections per CPU core on the database server. Track pool wait time as a metric, since queueing shows up there before it shows up as errors.
