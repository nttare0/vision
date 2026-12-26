# Changelog

All notable changes to LLM Vision are documented here. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- API: events now expose their structured `detections` (bbox, label,
  confidence, frame_id, track_id) on `GET /api/v1/events/{event_id}` and
  the event list, and detection jobs publish per-label `count.<label>`
  metrics.
- Deployment: optional `detect` Docker target (vision-detect +
  ONNX Runtime + SciPy) used by the compose worker, with a read-only
  model mount and `VISION_DETECTION_*` configuration; the API image
  stays lean. The configured model is opened and shape-checked at
  startup, `/api/v1/health` reports the detector status, and CI builds
  the vision-detect wheel/sdist.
- Home Assistant packaging: HACS installs now ship Vision Core inside
  the integration (`vendor/`, synced from `packages/` by
  `scripts/sync_vendor.py`), so a clean install runs core-first with a
  documented fallback to legacy-only mode; the manifest declares the
  dependencies HA does not ship (pydantic, numpy — pillow comes with
  Home Assistant itself) while ONNX runtimes stay out, and CI installs
  the exact artifact into a clean Home Assistant environment to prove
  it.
- Video path: `POST /api/v1/media` accepts video clips (magic-byte
  sniffing, FFmpeg validation, duration/stream/size caps) and
  `task=detect` jobs sample them with bounded FFmpeg (1 fps, first 64
  frames, ≤1280 px) through one tracker session per clip — detections
  gain `ts` (seconds from clip start) and per-frame ids. A reconnecting
  RTSP source adapter and sequential `SourceSession` ship alongside a
  new `python -m vision_api rtsp` role that prints timestamped,
  tracked detections as JSON lines; Docker images now include FFmpeg,
  and `VISION_MEDIA_MAX_DURATION_SECONDS` caps upload duration.
- Detection quality tooling: `vision_detect.metrics` (per-class
  AP50/mAP50–95, precision/recall, MOTA, IDF1, ID switches) and the
  `python -m vision_detect.evaluate` CLI produce repeatable benchmark
  reports pinning model sha256, dataset tree hash, hardware/software
  environment, accuracy, tracking, latency, CPU time, peak RSS and
  end-to-end seconds (optional `--min-map50` gate). A hand-labelled
  5-image validation set with two synthetic tracking sequences
  (`datasets/labelled-v1`, regenerable via
  `scripts/build_labelled_set.py`) and `docs/models/` model cards
  document acquisition-by-checksum without bundling weights.
- Lint: repository-wide `ruff check` (config in `ruff.toml`) wired
  into CI as a `Lint (ruff)` step; all pre-existing findings fixed
  (unused imports/variables, ambiguous `l` names, `type() ==` /
  `!= False` comparisons, duplicate dict keys in the benchmark
  visualizer — effective colors unchanged).
- CI coverage now measures every platform package plus the Home
  Assistant component and enforces published per-package thresholds
  (`scripts/check_coverage.py`, table in README_TESTING.md); the run
  summary shows coverage vs threshold per package.
- Plate privacy lifecycle: `plate_history_enabled` (opt-in, default
  off) and `plate_retention_days` (default 30, `0` = keep forever) in
  Settings → Privacy; `PlateStore` gains `purge_before()` /
  `delete_one()` / `clear_all()` with a startup + daily scheduled
  purge; three explicit services — `plate_delete`, `plate_clear`,
  `plate_export` — for individual removal, full wipe (works even while
  history is disabled) and JSON export. Tests cover expiry, deletion,
  restart recovery and zero retention while disabled.
- **Integrations (V-18)**: webhook fan-out — `VISION_WEBHOOK_URL`
  accepts a comma-separated list and every destination keeps its own
  outbox row, retry schedule and dead-letter status; HMAC-SHA256
  signing — `VISION_WEBHOOK_SECRET` (or per-destination
  `VISION_WEBHOOK_SECRETS`) adds `X-Vision-Timestamp` and
  `X-Vision-Signature: sha256=…` over the exact bytes sent, verified
  against the raw body by receivers (Python/Node snippets in
  `docs/integrations.md`); and a live push path —
  `GET /api/v1/events/stream` streams newly persisted events as
  Server-Sent Events with `source_id`/`event_type`/`min_severity`
  filters, bounded per-subscriber queues (drop-oldest, never
  backpressure the camera path) and `: heartbeat` keep-alives;
  `VISION_EVENT_STREAM=0` disables it. New `docs/integrations.md`
  maps every connection surface (HA services/calendar, REST, signed
  webhooks, SSE, edge sync) with recipes for n8n/Node-RED, an MQTT
  bridge via an HA automation, and the topology limits.

- **HA bus outlet (V-19)**: every timeline write now fires
  `llmvision_event` on the Home Assistant event bus with `action` =
  `created` / `updated` / `deleted` and the event's `uid`, title,
  description, start/end, camera, category, label and key-frame
  basename (no paths). Automations filter with
  `event_data: {action: created, camera_name: …}` instead of polling
  the calendar or REST; deletions publish a snapshot taken before the
  row is removed, and only durable inserts are announced
  (`_insert_event` now reports success). Documented with an MQTT
  bridge example in `docs/integrations.md`.

### Changed

- **Detector decoding (V-20)**: `nms(..., class_agnostic=True)`,
  `decode_yolo(..., class_agnostic_nms=True)` and
  `OnnxDetector(..., nms_class_agnostic=True)` — plus
  `evaluate --nms {per-class,agnostic}` — collapse cross-class
  duplicates from multi-label heads. Measured on the pinned
  checkpoint: detections 274 → 226, precision 0.168 → 0.204, recall
  unchanged, mAP50 0.519 → 0.527. Default stays per-class (YOLO
  convention); the bundled `tiny-trained` model card recommends
  agnostic.
- **Operating-point sweep**: `evaluate --sweep` re-decodes at every
  confidence threshold in 0.50…0.95 and reports precision/recall/F1
  per point, tagging the max-F1 point and writing
  `operating_points` + `recommended` into `--report` JSON. At conf
  0.85 the model reaches P 0.681 / R 0.464 (F1 0.552) versus
  P 0.204 / R 0.667 at 0.70 — the report now states a
  precision/recall budget instead of a single precision number.
  `docs/evaluation.md` carries both tables and the refreshed HOTA
  numbers (the report is no longer HOTA-free).
- **Prometheus exposition (V-22)**: `GET /metrics` serves
  `text/plain; version=0.0.4` — build info, per-component health,
  analysis-job queue depth, webhook outbox pending/delivered/dead,
  SSE subscribers/published/dropped, cameras by state, detector
  configured, and a bounded `vision_http_requests_total{method,status}`
  counter. Bearer auth (Prometheus `bearer_token_file`), no new
  dependency, fixed-enum labels only (ids never become labels) and a
  failing store drops its family instead of breaking the scrape.
  `VISION_METRICS=0` disables the route; documented in
  `docs/operations.md` with a scrape-config example and the alert
  recipes.
- **Trainer augmentation (V-21, experiment)**:
  `train_labelled_detector.py --augment` adds random flip + crop,
  including crops that contain no objects (a supervised "stay quiet"
  signal), with box clipping/dropping and 9 geometry tests. Measured
  against the pinned model it improves mAP50 (0.527 → 0.580) and recall
  (0.667 → 0.754) but reduces precision at the pinned thresholds
  (0.204 → 0.128 at conf 0.70) and HOTA — recorded as a negative result
  in `docs/evaluation.md`, not adopted as the default, and the pinned
  weights/report are unchanged.
- **`VISION_DETECTION_NMS`** (`per-class` \| `agnostic`) wires the
  recommended decode into the API/worker detector, defaulting to
  `per-class`; an unknown value fails at startup instead of silently
  decoding the wrong way.
- **`--dataset` accepts the dataset directory**: `evaluate` resolves
  `datasets/labelled-v2` to its `annotations.json` and anchors image
  paths there, so every documented reproduce command actually runs (it
  previously failed with "dataset image missing: datasets/images/…").
- The Mistral provider is now selectable in the config flow. Its
  step, provider class, endpoint and default model shipped earlier
  but stayed behind a stale "enable in 1.8.0" TODO after 1.8.0
  released; both registrations are now live and the provider-step
  form test covers it.
- **Plate history is now opt-in.** `plate_analyzer` still reads plates,
  but nothing is written to the local registry until *Plate history*
  is enabled in Settings → Privacy (default off, previous behaviour
  stored every reading). Existing rows stay visible only while enabled
  and can always be removed with the new `plate_clear` service.

### Fixed

- Documentation now matches the code: `docs/security.md` describes the
  reader/writer/admin token registry (with tenant isolation, OIDC,
  per-token quotas and distributed identity explicitly deferred),
  `docs/api.md`/`docs/operations.md` no longer imply a Redis-backed
  rate limiter ships, ADR-002's README row and consequences reflect the
  shipped role registry, and the vision-api module docstring no longer
  lists RBAC as deferred.
- Detection: `unletterbox_cxcywh` treated model-space box *centers*
  as top-left corners, shifting every real-model box by half its size;
  boxes now convert center→corner per the `BoundingBox` contract.
- Detection metrics: operating-point TP/FP/FN counts were overwritten
  per image instead of accumulated, zeroing precision/recall for any
  class not present in the last image.
- Test suite: one test drives the worker CLI with `asyncio.run()`,
  which cleared the session's current event loop and made the Home
  Assistant test plugin fail every later test with "There is no current
  event loop in thread 'MainThread'" (red CI since #44). The suite now
  restores the loop after each test.

## [1.8.0] - 2026-12-16

First release of the rewritten platform: the original Home Assistant
integration now runs on a vendor-neutral, framework-free core with a
headless API, local detection path and scoped API auth.

### Added — platform (`packages/`)

- **`vision-contracts`** — typed, transport-agnostic contracts (events,
  detections, jobs, audit, media) shared by every package.
- **`vision-core`** — provider router (OpenAI, Anthropic, mock, …),
  analysis worker (idempotent jobs, retries, dead-letter, crash
  recovery), SQLite stores (WAL + additive migrations), local media
  storage, timeline/event repository.
- **`vision-api`** — FastAPI surface: bearer auth with **RBAC v1**
  (`reader`/`writer`/`admin` scoped tokens), fixed-window rate limiting,
  jobs + events + audit routes, **authenticated media upload/fetch**
  (decode-validated, SHA-256 deduplicated, quota-enforced), health,
  `python -m vision_api serve|worker` composition root.
- **`vision-edge`** — offline-first agent with durable outbox and
  idempotent sync.
- **`vision-detect`** — **local ONNX detection path**: YOLO/DETR-layout
  models, letterbox preprocessing, class-aware NMS, **ByteTrack**
  multi-object tracking (Kalman + two-stage Hungarian), annotation
  renderer, latency benchmark CLI.
- Domain packages: `vision-traffic`, `vision-retail`, `vision-industrial`.

### Added — Home Assistant integration

- Voice conversation agent with multi-turn camera memory, follow-ups,
  rate limiting and deterministic error responses.
- **9 services** (6 original + `announce`, `plate_analyzer`,
  `get_plate_history`): proactive TTS announcements (fail-fast on TTS
  problems) and license-plate memory (opt-in, local storage).
- **Usage sensors**: service calls, errors (lifetime, restored) and
  calls today (midnight rollover).

### Security / reliability

- Rejected auth logs the **reason only** — never the credential.
- Job results retrievable via exposed `event_id`.
- Media uploads validated by decoding (not `Content-Type`), streamed
  size caps, store quotas; audit trail is admin-only.
- Opt-in **retention sweep** (`VISION_RETENTION_DAYS`): events,
  terminal jobs, audit rows, unreferenced media.

### Documentation

- `docs/` — architecture, API, event schema, security, operations,
  technical blueprint, and ADRs (`docs/adr/`).

### Changed

- Home Assistant integration delegates **core-first** to vision-core
  with legacy fallback (ADR-001); service names and fields unchanged.
- Package licenses aligned to Apache-2.0 (root license).

## [1.7.1] - previous

Original Home Assistant custom integration (single-package
`custom_components/llmvision`) — image/video/stream/data analysis
services with provider fallback, timeline and memory features.
