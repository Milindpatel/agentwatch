id: db-indexes
title: B-tree indexes
topic: databases
---
A B-tree index keeps keys sorted so the database can find a row in logarithmic time instead of scanning the whole table. Indexes speed up reads but slow down writes, because every insert and update must also update each index. A composite index on (a, b) helps queries that filter on a, or on a and b together, but not queries that filter on b alone. Use EXPLAIN to confirm the planner actually uses an index before adding another one.
