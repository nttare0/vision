# vision-core

Framework-independent engine core for the Vision platform: provider protocol,
capability checks, normalized errors, factory/registry, fallback routing and a
thin analysis pipeline.

**Rules (enforced by tests):**

- Never imports `homeassistant`, `fastapi`, `redis` or `sqlalchemy`
- Receives dependencies via constructor injection (no `hass`, no globals)
- Never logs secrets — errors redact any credential material

Depends on `vision-contracts` for the shared request/result/event types.
