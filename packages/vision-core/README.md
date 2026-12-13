# vision-core

Framework-independent engine core for the Vision platform: provider protocol,
capability checks, normalized errors, factory/registry, fallback routing,
provider adapters (OpenAI-compatible, Anthropic), a thin analysis pipeline and
the storage layer (`EventRepository`/`JobStore`/`MediaStorage` protocols with
SQLite and local-filesystem implementations). The `media/` package provides
generic decode/resize/convert and scene-change sampling (blueprint §5.3 media
split).

**Rules (enforced by tests):**

- Never imports `homeassistant`, `fastapi`, `redis` or `sqlalchemy`
- Receives dependencies via constructor injection (no `hass`, no globals)
- Never logs secrets — errors redact any credential material
- HTTP transports are injected; adapters unit-test without a network

Depends on `vision-contracts` for the shared request/result/event types.
