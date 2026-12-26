# API

The versioned HTTP surface (`vision-api`). OpenAPI docs at `/docs` when
running. All routes live under `/api/v1`.

## Routes

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/metrics` | bearer | Prometheus text exposition (jobs, outbox, stream, cameras, request counters); `VISION_METRICS=0` disables |
| `GET` | `/api/v1/health` | **none** (probe-safe) | Component status (`events`, `jobs`, `cameras`, `detector`), queue depth, stream counters (`subscribers`/`published`/`dropped`), `ok`/`degraded` |
| `POST` | `/api/v1/analysis-jobs` | bearer | Submit an analysis job → `202` + job id |
| `GET` | `/api/v1/analysis-jobs` | bearer | List jobs (filter: `status`, cursor pagination) |
| `GET` | `/api/v1/analysis-jobs/{job_id}` | bearer | Job state; on success `event_id` points at the result event |
| `POST` | `/api/v1/media` | bearer | Upload image or video bytes → `201` + deduplicated `asset://` reference |
| `GET` | `/api/v1/media?uri=…` | bearer | Fetch a stored asset (original upload or derived, e.g. annotated frame) |
| `POST` | `/api/v1/events` | bearer | Ingest an event → `202`; **idempotent on `event_id`** |
| `GET` | `/api/v1/events` | bearer | List events (filter: `source_id`, `domain`, time window, `acked`, cursor pagination) |
| `GET` | `/api/v1/events/stream` | bearer | **Server-Sent Events**: newly persisted events pushed live (filters: `source_id`, `event_type`, `min_severity`) |
| `GET` | `/api/v1/events/{event_id}` | bearer | One event |
| `POST` | `/api/v1/events/{event_id}/ack` | bearer | Acknowledge as handled → `200` (`404` unknown); audited as `event.ack` |
| `GET` | `/api/v1/audit` | bearer | Audit trail (`?action=`, `?limit=`); `503` when audit is not wired |
| `POST` | `/api/v1/cameras` | bearer | Register a camera → `201` (`409` when the id exists) |
| `GET` | `/api/v1/cameras` | bearer | List cameras with live health (`state`, `last_frame_at`, counters) |
| `GET` | `/api/v1/cameras/health` | bearer | Fleet snapshot for dashboards: `totals` by state, summed `counters`, `attention` list (`error` / `stale-frame`) |
| `GET` | `/api/v1/cameras/{camera_id}` | bearer | One camera: registry row + runtime status |
| `PUT` | `/api/v1/cameras/{camera_id}` | bearer | Replace configuration (`422` on id mismatch); a running camera restarts onto the new settings |
| `DELETE` | `/api/v1/cameras/{camera_id}` | bearer | Stop any session and remove the camera → `204` |
| `POST` | `/api/v1/cameras/{camera_id}/start` | bearer | Start the sampling session (`409` when disabled) |
| `POST` | `/api/v1/cameras/{camera_id}/stop` | bearer | Stop the session (idempotent) |
| `POST` | `/api/v1/rules` | bearer | Create a zone/line rule → `201` (`404` unknown camera, `409` duplicate) |
| `GET` | `/api/v1/rules` | bearer | List rules (filter: `camera_id`) |
| `GET` | `/api/v1/rules/{rule_id}` | bearer | One rule |
| `PUT` | `/api/v1/rules/{rule_id}` | bearer | Replace a rule (`422` on id mismatch); live-reloads the camera's engine |
| `DELETE` | `/api/v1/rules/{rule_id}` | bearer | Remove a rule → `204`; live-reloads the camera's engine |

## Authentication

- Every route except `GET /api/v1/health` requires
  `Authorization: Bearer <token>` (RBAC v1 — several scoped tokens).
- **Roles**: `reader` (GET/HEAD only) < `writer` (+ POST/PUT/PATCH, no
  audit) < `admin` (everything incl. `GET /api/v1/audit`).
- **Configuration**:
  - `VISION_API_TOKEN` — single token, acts as `admin` (name `default`).
  - `VISION_API_TOKENS` — JSON list for scoped tokens:

    ```bash
    export VISION_API_TOKENS='[
      {"token": "ci-reader-token", "role": "reader", "name": "ci"},
      {"token": "ingest-token",    "role": "writer", "name": "ingest"}
    ]'
    ```

- Failures: `401 {"detail": "unauthorized"}` (missing/invalid token) or
  `403 {"detail": "forbidden"}` (valid token, insufficient role).
  Both are **recorded** in the audit log (`auth.rejected`, with reason
  `missing header` / `invalid token` / `forbidden`; forbidden entries
  carry the token's `name` and `role` — never the credential).
- Successful writes are audited under the token's name (`job.submit`,
  `media.upload`).
- The API refuses to start without at least one token configured.

## Rate limiting

- Fixed window per client IP (`VISION_RATE_LIMIT` per `VISION_RATE_WINDOW`,
  default 120/60s; `0` disables).
- Over the limit → `429 {"detail": "rate limit exceeded"}` with a
  `Retry-After` header.
- Health probes are exempt. The limiter is **in-memory and
  single-process**; there is no Redis-backed variant in this codebase
  (a shared limiter is a platform-scale option for later).

## Submitting a job

```bash
curl -X POST http://localhost:8000/api/v1/analysis-jobs \
  -H "Authorization: Bearer $VISION_API_TOKEN" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: my-unique-key" \
  -d '{"source_id": "camera.driveway", "task": "describe",
       "prompt": "What is happening?", "media": ["asset://…"]}'
→ 202 {"job_id": "…", "status": "queued"}
```

`Idempotency-Key` makes retries safe: the same key returns the same job.

## Uploading media

Job submission takes `asset://` references; `POST /api/v1/media` is how
clients get them:

```bash
curl -X POST http://localhost:8000/api/v1/media \
  -H "Authorization: Bearer $VISION_API_TOKEN" \
  -H "Content-Type: image/png" \
  --data-binary @frame.png
→ 201 {"asset_ref": "asset://uploads/<sha256>", "bytes": 12345, "content_type": "image/png"}
```

- The body is **decoded** to validate it (Pillow), never trusted from
  the `Content-Type` header; non-image/truncated → `400`, decodable but
  disallowed format → `415`.
- **Video uploads** (mp4/mov/webm/mkv/avi/mpegts, detected from magic
  bytes) are validated with FFmpeg instead: a real container with a
  video stream must decode (`unreadable` → `400`, no video stream →
  `415`) and the duration cap `VISION_MEDIA_MAX_DURATION_SECONDS`
  (default 300) applies → `413`. FFmpeg (`ffmpeg` + `ffprobe`) must be
  on PATH; without it video uploads are refused with `415`. Video assets
  are consumed by `task=detect` jobs, which sample frames with FFmpeg
  (1 fps, first 64 frames / 64 s, ≤1280 px wide) and run them
  sequentially through one tracker session per clip — detections carry
  `ts` (seconds from clip start) and per-frame `frame_id`s.
- Streaming size cap: `VISION_MEDIA_MAX_BYTES` (default 20 MiB) → `413`.
- Store quota: `VISION_MEDIA_MAX_TOTAL_BYTES` (default 512 MiB) → `507`.
- Identical bytes deduplicate to the same `asset_ref` (content-addressed
  by SHA-256) and never re-count against quota.

Stored assets are fetched with `GET /api/v1/media?uri=asset://…`
(bearer auth): detect jobs return the original frame **and** an
annotated copy (`asset://annotated/…png` with boxes and labels drawn)
in the event's `asset_refs`.

## Errors

All errors use FastAPI's shape: `{"detail": <str or dict>}`.

| Status | Meaning |
|---|---|
| `400` | Invalid input (e.g. bad cursor) |
| `401` | Missing/invalid bearer token (audited) |
| `429` | Rate limited (`Retry-After` header) |
| `503` | Audit endpoint when no audit store is wired |

Job failures are **not** HTTP errors — poll the job: `status: failed` with
`error_category` (`authentication`, `rate_limit`, `timeout`, …). On
success the job carries `event_id`: fetch the analysis result with
`GET /api/v1/events/{event_id}`.

## Event ingest

`POST /api/v1/events` accepts the full [`event-schema`](event-schema.md)
body and returns `202`. Re-sending the same `event_id` is a no-op success
(edge sync depends on this).

Two producers rely on that idempotency: the edge re-push (V-07) and the
HA integration's timeline sync (V-10) — with `headless_url` +
`headless_token` set in Settings → Sync, every new HA timeline
event arrives here with its `uid` as `event_id` and immediately gains
ack, webhook and dashboard visibility.

The HA side of that bridge is **durable (V-16b)**: each scheduled
event is written to a restart-safe outbox in the HA config directory
before the first attempt, retried with bounded exponential backoff
while this instance is unreachable, and resumed automatically when HA
restarts. Failures beyond the retry cap are dead-lettered instead of
dropped; the `llmvision.sync_status` service reports
`pending`/`delivered`/`dead` counts plus the dead-letter rows. The
bridge stays **one-way** — timeline updates and deletes remain
HA-local and are never pushed back (documented at the call sites in
`timeline.py`).

## Cameras

Registry + lifecycle for RTSP sources (blueprint V-03):

- **Register** (`POST /cameras`) stores `camera_id`, `name`, `url`
  (`rtsp://`/`rtsps://`), `location`, `enabled`, `auto_start`, `fps`,
  `transport` (`tcp`/`udp`) — validation rejects anything else with
  `422`.
- **Lifecycle is explicit**: registering never starts a stream;
  `POST /{id}/start` spawns the session task, `POST /{id}/stop` cancels
  it (idempotent). `enabled: false` cameras answer `409` on start.
- **Auto-start recovery (V-15)**: `auto_start: true` cameras resume
  when the platform starts — the lifespan schedules a staggered
  restore (default 0.5 s between spawns) as a background task, so a
  large fleet cannot cause a reconnect storm. Disabled cameras never
  resume; cameras that fail to connect stay in the normal
  retry/`error` health loop. `GET /cameras/health` totals include
  `auto_start` (intended fleet size) beside the live
  `starting`/`running` counts so recovery progress is visible.
- **States**: `disabled` → `stopped` → `starting` → `running` (first
  frame received) → `error` (session failed; the manager retries after
  a delay while the camera is desired). `GET` reports `last_frame_at`,
  `last_error`, `frames_processed`, `detections_total` and `restarts`.
- **Update semantics**: `PUT` replaces the whole row; a *running*
  camera is restarted onto the new configuration, a disabled one is
  stopped.
- **Credential redaction (V-12)**: responses never include RTSP
  credentials — `url` is returned with `user:password@` stripped and
  query strings dropped (signed tokens); `last_error`, audit records
  and log lines pass through the same redaction. Reader tokens can
  GET camera data but receive `403` on every mutation.
- **Model optional**: with `VISION_DETECTION_MODEL` set, each session
  gets its own detection pipeline (fresh tracker per camera); without
  it the manager runs health-only (frames counted, nothing inferred).
- **Events** (V-04): with a model configured, detections from a running
  session aggregate into one `camera_observation` event per time window
  (`VISION_CAMERA_EVENT_INTERVAL`, default 60 s; `0` disables), with the
  best-frame JPEG as `asset_refs` and `count.<label>` metrics. Query
  them via `GET /api/v1/events?source_id={camera_id}` — they persist
  across API restarts. Camera status reports `events_emitted` and
  `last_event_at` for the current run.
- Mutations are audited as `camera.create` / `camera.update` /
  `camera.delete` / `camera.start` / `camera.stop`.

## Rules

Configurable per-camera zone/line rules (blueprint V-06, gap M3).
Per-track analytics (V-14): when camera detections carry ByteTrack
ids, each object's entry/exit/crossing is evaluated and emitted
independently (event ids carry `:t<track>`); detections without track
ids keep the aggregate occupancy behaviour:

- **Create** (`POST /rules`) stores a `RuleConfig`: `rule_id`,
  `camera_id` (must exist → else `404`), `name`, `kind`
  (`zone_entry` | `zone_exit` | `line_cross`), plus the geometry —
  `region` (normalized rect) for zone kinds, `line` (segment with
  `forward`/`backward` direction names) for `line_cross`. Pairing is
  validated (`422`); `label` scopes a rule to one detection class,
  `cooldown_s` (default 60) rate-limits emissions per rule+kind:
  **`0` disables the cooldown** (every qualifying transition emits);
  any other value must be ≥ 1 s — the engine's minimum window and
  the event-id time-bucket width — and sub-second values are
  rejected with `422`.
- **Read** (`GET /rules`, `GET /rules/{id}`) lists/gets rules, optional
  `?camera_id=` filter. **Update** (`PUT /rules/{id}`) replaces the row
  (body `rule_id` must match the URL → else `422`); **delete**
  (`DELETE /rules/{id}` → `204`).
- **Live reload**: every mutation reloads the camera's running rule
  engine — edits apply to an active session without a restart.
- **Fleet health** (`GET /cameras/health`, V-08): one dashboard-ready
  snapshot — `totals` per lifecycle state, summed `counters`
  (`frames_processed`, `detections_total`, `restarts`,
  `events_emitted`), and `attention`: cameras in `error` state, or
  `running` without a frame inside `max(5 s, 3/fps)` (reason
  `stale-frame`). No URLs or credentials in the payload; the camera_id
  `health` is reserved for this route. The unauthenticated
  `/api/v1/health` probe reports a `cameras` component (ok/error read
  check only — ids and counters stay on the authenticated route).
- **Emission**: each state transition (entry, exit, crossing) becomes
  one event with a deterministic id `rule:<rule_id>:<kind>:w<bucket>`
  (replay overwrites, never duplicates), `severity: warning` by
  default, the triggering detections on the event, and the frame as an
  `asset://rules/...` keyframe. Query via
  `GET /api/v1/events?event_type=zone_entry`.
- Mutations are audited as `rule.create` / `rule.update` /
  `rule.delete`.

## Ack & notifications

Event acknowledgement and outbound webhooks (blueprint V-07):

- **Ack** (`POST /api/v1/events/{event_id}/ack`) marks an event as
  handled: `acked_by` = the token's name, `acked_at` = now. Idempotent
  (re-ack refreshes actor/time), audited as `event.ack`, and durable —
  it survives content replays of the same `event_id` and API restarts
  (old databases gain the columns via migration). `GET /events`
  accepts `?acked=true|false` to split pending from handled; the
  fields ride on `EventView`.
- **Webhook notifications**: set `VISION_WEBHOOK_URL` (one URL, or a
  comma-separated list to fan out — each destination gets its own
  outbox row) and every
  persisted event at or above `VISION_WEBHOOK_MIN_SEVERITY` (default
  `warning`; `debug`/`info`/`critical` also accepted) is POSTed as
  the full event JSON with `X-Vision-Event-Type` /
  `X-Vision-Event-Id` headers. `VISION_WEBHOOK_TIMEOUT` (seconds,
  default `5`) bounds each attempt. Delivery is **persist-first and
  durable (V-16)**: each notification is written to the
  `webhook_outbox` table before any attempt, so a process restart or
  a temporary outage never loses queued work. A delivery loop retries
  transient failures (network, 429, 5xx) with bounded exponential
  backoff (2 s → 300 s cap, 8 attempts), treats 409 as already
  delivered, parks permanent rejections (other 4xx) as **dead
  letters** immediately, and resumes pending rows on startup. One
  wrapper in `_build_stores` covers every emission path — analysis
  jobs, camera windows, rule events, edge ingest — and the emitter
  is never blocked by a dead endpoint.
- **Delivery status** (`GET /api/v1/webhook-outbox`, authenticated):
  `{"pending", "delivered", "dead", "dead_letters": [...]}` with the
  dead-letter rows' `event_id`, `attempts`, `last_status` and a
  credential-redacted `destination` — the audit's "expose delivery
  status and dead-letter failures" surface. Delivered rows are kept
  24 h for reporting, then purged.
