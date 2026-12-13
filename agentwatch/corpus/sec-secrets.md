id: sec-secrets
title: Managing secrets
topic: security
---
Secrets such as API keys and database passwords should live in a secrets manager, not in source code or container images. Inject them at runtime and rotate them on a schedule and after any suspected leak. Scan repositories for committed secrets, since deleting a file does not remove it from git history.
