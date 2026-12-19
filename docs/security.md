# Security & privacy

Defaults that hold for every deployment (blueprint §10).

## Authentication & authorization

- **Token registry with three roles** (RBAC v1) gates every route
  except the probe-safe health endpoint; no token configured → the API
  **refuses to start**:
  - `reader` — safe methods only (`GET`/`HEAD`),
  - `writer` — readers plus submissions (`POST`/`PUT`/`PATCH`),
  - `admin` — everything, including the audit trail.
- Configured via `VISION_API_TOKENS` (JSON list of
  `{"token": "…", "role": "reader", "name": "ci"}` entries);
  `VISION_API_TOKEN` keeps working as a single **admin** token for
  simple deployments.
- Failed auth is not just rejected, it is **audited** (`auth.rejected`
  with reason) — rejections are queryable via `GET /api/v1/audit`.
- Rejection logs carry the sanitized reason only (`missing header` /
  `invalid token`) — raw `Authorization` headers and bearer tokens are
  never written to logs (regression-tested).
- Submissions are audited too (`job.submit` with job id).
- **Camera connection secrets stay internal (V-12)**: RTSP URLs are
  stored with credentials for connecting, but every API response
  (`url`), `last_error`, fleet-health attention entries, audit records
  and log lines redact `user:password@` and drop query strings (signed
  tokens). Reader-role tokens get `403` on all camera mutations.

**Explicitly deferred** (documented posture, not implemented): tenant
isolation, OIDC / external identity providers, per-token quotas, and
distributed identity across processes.

## Rate limiting & abuse

- Fixed-window limiter per client IP with `429 + Retry-After`; health
  probes exempt so monitoring never causes self-inflicted outages.
- In-memory per process — a single-process, single-node local
  deployment. **No Redis-backed shared limiter exists today**; a shared
  limiter is a platform-scale option for later, not a shipped feature.

## Privacy defaults

- **No face recognition** anywhere in the pipeline — identity
  recognition remains a separately governed, opt-in capability
  requiring explicit legal/privacy review (blueprint §5.4).
- **License-plate reading is explicit opt-in only**: the
  `llmvision.plate_analyzer` service runs only when called (never in a
  default pipeline) and sends the frame to the configured analysis
  provider (local or cloud, per operator choice). **Storing readings is
  a second opt-in** (`plate_history_enabled`, default off) in a local
  SQLite table under the data directory, with automatic retention
  (`plate_retention_days`, default 30; `0` = keep forever) and explicit
  `plate_delete` / `plate_clear` / `plate_export` services (see
  PRIVACY.md).
- **Temporary tracks only**: centroid tracks are in-memory integers with
  miss tolerance; no identity is attached and nothing about a track is
  persisted after it drops.
- **No raw media in rows**: events and database rows store references
  (`asset://…`) and metadata, never frame bytes or absolute paths as the
  only identifier.
- **Health output is probe-safe**: no token, api key, config or media in
  any health payload (asserted by test).
- Shelf/equipment checks are deterministic pixel diffs — no model sees or
  stores the image beyond the comparison.

## Data & storage

- SQLite stores with WAL-safe locking via `claim_next` (atomic claim,
  BEGIN IMMEDIATE); cross-process access is coordinated by SQLite.
- **Backup**: consistent online backups (`backup_to`, sqlite3 backup API)
  safe while running. **Restore**: atomic file swap + live-connection
  rebind; recovery drills are part of the test suite.
- Provider API keys come from environment variables only — never logged,
  never stored in events or audit records.

## Trust boundaries

- Input validation at every boundary: pydantic contracts on API bodies,
  `Region`/line geometry bounds, checklist id uniqueness, zone name
  uniqueness.
- Provider responses are schema-validated before becoming events; malformed
  structured output is a retryable failure, not a crash.
- Prompt content travels in job payloads only; error messages are truncated
  before storage (`detail[:200]`).

## Home Assistant integration

- The integration delegates core-first to Vision Core and falls back to
  the legacy path on any exception — a core failure cannot break existing
  automations.
- Configured API keys stay in HA's config entry storage; the bridge never
  writes them to logs or events.

## Reporting

Open an issue on this repository. Do not include live tokens or private
camera footage in reports.
