# vision-edge

Edge runtime slice of the hybrid deployment (blueprint §9.1 / Phase 5):

- **`SqliteOutbox`** — durable local queue; analysis results recorded while
  offline survive restarts
- **`SyncEngine`** — drains the outbox to the platform with per-record
  checkpoints, bounded retries and dead-lettering
- **`HttpPlatformClient`** — pushes events to `POST /api/v1/events` with
  bearer auth; the platform's idempotent ingest guarantees sync-once
  semantics even after partial failures
- **`EdgeAgent`** — runs the local `VisionEngine` and records the
  normalized event to the outbox (same normalization as the worker)

Deferred: RTSP/ONVIF camera adapters, device enrollment/mTLS, local health
endpoints.
