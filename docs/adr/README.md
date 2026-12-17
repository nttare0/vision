# Architecture Decision Records

Short, dated records of decisions that shaped the platform. One file per
decision; status is one of *accepted*, *superseded by ADR-NNN*, or
*deprecated*.

| ADR | Decision |
|---|---|
| [001](001-home-assistant-adapter.md) | Home Assistant integration is a legacy-compatibility adapter over vision-core |
| [002](002-single-token-api.md) | API auth is bearer tokens in a role registry (`reader`/`writer`/`admin`); OIDC and multi-user identity deferred |
| [003](003-sqlite-first-storage.md) | SQLite now, repository protocols sized for Postgres later |
| [004](004-local-onnx-detection.md) | Detection runs locally via ONNX as an opt-in alternative to the VLM |
