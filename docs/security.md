# Security & privacy

Defaults that hold for every deployment (blueprint §10).

## Authentication & authorization

- Single bearer token (`VISION_API_TOKEN`) gates every route except the
  probe-safe health endpoint; no token → the API **refuses to start**.
- Failed auth is not just rejected, it is **audited** (`auth.rejected`
  with reason) — rejections are queryable via `GET /api/v1/audit`.
- Rejection logs carry the sanitized reason only (`missing header` /
  `invalid token`) — raw `Authorization` headers and bearer tokens are
  never written to logs (regression-tested).
- Submissions are audited too (`job.submit` with job id).

## Rate limiting & abuse

- Fixed-window limiter per client IP with `429 + Retry-After`; health
  probes exempt so monitoring never causes self-inflicted outages.
- In-memory per process (single-node local deployment); Redis variant is
  the platform-scale path.

## Privacy defaults

- **No face recognition** anywhere in the pipeline — identity
  recognition remains a separately governed, opt-in capability
  requiring explicit legal/privacy review (blueprint §5.4).
- **License-plate reading is explicit opt-in only**: the
  `llmvision.plate_analyzer` service runs only when called (never in a
  default pipeline), sends the frame to the configured analysis
  provider (local or cloud, per operator choice) and stores results in
  a local SQLite table under the data directory.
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
