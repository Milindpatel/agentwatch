id: db-transactions
title: Transaction isolation
topic: databases
---
Isolation levels decide which anomalies a transaction can see. Read committed prevents dirty reads but allows non-repeatable reads. Repeatable read keeps a stable snapshot for the whole transaction. Serializable makes concurrent transactions behave as if they ran one after another, and the database aborts one of them when it detects a conflict, so the client must retry. Higher isolation means more aborts under contention.
