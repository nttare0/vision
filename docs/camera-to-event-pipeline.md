# Camera-to-event pipeline map (V-01)

Traces the camera/RTSP → frame → detection → tracking → analytics → event →
storage → API path **as built**, names the exact modules at every hop, and
lists the missing links. Line references are as of `55d6e09` (2026-12-18).
Companion to [`architecture.md`](architecture.md) (package & job view) and
[`event-schema.md`](event-schema.md) (event contract).

## 1. Four paths exist today

### Path A — Headless, request-driven (persistent)

| # | Stage | Module | Notes |
|---|---|---|---|
| 1 | Submit | `POST /api/v1/analysis-jobs` → `vision_api/app.py:559` → `AnalysisWorker.submit` (`vision_core/worker.py:273`) | Returns `202` + job id; `Idempotency-Key` header supported |
| 2 | Claim & execute | `worker_loop` (`vision_api/runtime.py:291`) → `run_once` → `_execute` (`worker.py:314`) | Periodic stale-job recovery (`recover_stale`) and retention sweeps |
| 3 | Detect | image → `_run_detection` (`worker.py:353`); video → `_run_video_detection` (`worker.py:397`) | Video: bounded FFmpeg sampling (`_sample_video_bytes`, `worker.py:463`), frames analyzed strictly sequentially, best frame annotated (`_store_annotation`, `worker.py:487`) |
| 4 | Track | `DetectionPipeline` (`vision_detect/pipeline.py:16`) + `ByteTracker` (`vision_detect/tracker.py`) | One pipeline **per video job** via `detector_factory` (`runtime.py`, used at `worker.py:417`); image jobs share a **tracker-less** base pipeline (V-02) |
| 5 | Normalize → event | `event_from_result` (`worker.py:46`) | `event_id = request_id` (replay overwrites, never duplicates); detections ride along; detector counts become `count.<label>` metrics; `asset_refs` = request media + annotated frame |
| 6 | Persist | `EventRepository` (`storage/repository.py:41`) → SQLite (`storage/sqlite.py`); jobs in `JobStore` (`repository.py:60`) | Job states `QUEUED → RUNNING → SUCCEEDED \| FAILED \| CANCELLED`, retry with dead-letter |
| 7 | Read back | `GET /api/v1/events` (`app.py:625`), `GET /api/v1/events/{id}` (`app.py:658`), `GET /api/v1/audit` (`app.py:689`) | Events queried by source/domain/time |
| 8 | Evidence | `POST /api/v1/media` (`app.py:719`) → `asset://` references | No raw bytes ever stored in events or rows |

### Path B — Home Assistant (request-driven, separate store)

| # | Stage | Module | Notes |
|---|---|---|---|
| 1 | Capture | twelve services → `media_handlers.py`: `add_images` (:531), `add_video` (:638), `add_videos` (:913), `add_streams` (:953 → `record`, :288), `add_visual_data` (:973) | Bounded FFmpeg capture of HA camera entities/URLs, keyframe selection |
| 2 | Analyze | `vision_core_bridge.py` core-first; **full legacy fallback on any core error** | LLM describe / ONNX detection |
| 3 | Create event | `timeline.py:781 create_event` → row in the **integration's own aiosqlite DB** (`timeline.py:231` ff.) → `calendar.py` calendar view | Category/label auto-resolved via LLM when not supplied |
| 4 | Decide "when" | HA automations (user-defined) | There is no in-repo rules engine — the automation decides when a result becomes an event |

### Path C — RTSP sampling (bounded, stdout only for the CLI role; registered cameras persist)

| # | Stage | Module | Notes |
|---|---|---|---|
| 1 | Start | CLI role `python -m vision_api rtsp` → `run_rtsp` (`runtime.py:335`) | Requires `VISION_DETECTION_MODEL` |
| 2 | Sample | `RTSPSource` (`vision_core/sources/rtsp.py`) spawns FFmpeg, yields `SampledFrame`s (`frames()`, :109) | Transport/reconnect options live here |
| 3 | Track session | `SourceSession` (`sources/session.py:42`) runs frames **strictly sequentially** through one bound pipeline | Tracker state is meaningful within the session; `max_frames` default **60** |
| 4 | Output | `_emit` (`runtime.py:358`) prints one JSON line per frame to **stdout**, then exits | CLI role only: **no `Event` is written, nothing is stored, no reconnect loop** — registered cameras instead go through `CameraManager`, which persists events (V-04) |

`RTSPSource` has exactly one non-test consumer in this role — plus,
since **V-03**, the `CameraManager` (`vision_core/cameras.py`), which
runs *continuous* sessions for registered cameras (`/api/v1/cameras`
registry, explicit start/stop, health = last frame / errors / counters,
outer reconnect loop). The CLI role stays one-shot by design.

Since **V-04**, `CameraManager` sessions also close the event mile:
detections from the `SourceSession` frame hook aggregate into
`_ObservationWindow` buckets (interval = `VISION_CAMERA_EVENT_INTERVAL`,
default 60 s) and each non-empty bucket flushes as one
`camera_observation` `Event` through `event_from_result` —
segment-scoped id `cam:<camera_id>:w<bucket>:s<segment>` (V-13: a
mid-window restart keeps both rows; retried segments upsert), best-frame
JPEG in `asset_refs`, `count.<label>` metrics (true totals; detection
lists capped at 200 with a `truncated` flag) — persisted
in the shared `EventRepository`, so `GET /api/v1/events?source_id=…`
returns them across API restarts.

### Path D — Edge agent (offline, syncs into Path A)

`vision_edge/agent.py:31` builds the same canonical event via
`event_from_result` (identical inputs ⇒ identical `event_id`), holds it in a
durable outbox, and syncs idempotently with `POST /api/v1/events`
(`app.py:700`, duplicate-safe).

### Flow diagram

```
Path A   client ──POST /analysis-jobs──► JobStore ──claim──► AnalysisWorker
                                                          │  DetectionPipeline (+ByteTracker)
                                                          │  event_from_result
           client ◄──GET /events── EventRepository ◄──────┘
                                       └──webhook_outbox──► delivery loop (V-16a: durable retries)

Path C   CLI ──rtsp role──► RTSPSource ──► SourceSession ──► stdout JSON lines
                                                    (one-shot — never stored)
         registered ──/api/v1/cameras──► CameraManager ──► SourceSession ──►
                                        observation events (V-03/V-04, persisted)

Path B   HA service ──► media_handlers ──► LLM/ONNX ──► automation decides
                └──► timeline.py ──► integration aiosqlite ──► calendar.py

Path D   edge agent ──outbox──► POST /api/v1/events (idempotent) ──► EventRepository
```

## 2. Contracts at each hop

```
AnalysisRequest(source_id, task, prompt, media[], domain, response_schema)
        │  worker.py:261
        ▼
Detection(label, confidence, normalized bbox, ts, frame_id, track_id?)   ← vision-contracts
        │  pipeline.detect()  /  tracker.update()
        ▼
AnalysisResult(text, data["counts"], detections[], provenance)           ← vision-contracts
        │  event_from_result()  (worker.py:46)
        ▼
Event(event_id=request_id, source_id, domain, event_type=task, summary,
      metrics=count.*, asset_refs[], detections[], provenance)           ← see event-schema.md
        │  EventRepository.add()
        ▼
SQLite row  ──►  GET /api/v1/events / GET /api/v1/events/{id}
```

Rules that already hold (keep them): deterministic `event_id`, references
never raw bytes, metrics numeric-only, sequential per-session frame
processing, LLM-free deterministic detection path.

## 3. Missing links (verified against `281a02c`)

| ID | Gap | Evidence | Blueprint |
|---|---|---|---|
| **M1** | ~~No continuous session~~ **✅ fixed (V-03 + V-04)**: `CameraManager` runs registered cameras continuously (outer restart loop around `RTSPSource`'s own reconnect budget) with health reporting, **and** since V-04 each session aggregates detections into persisted `camera_observation` events (windowed, keyframed, restart-surviving) | fixed: `vision_core/cameras.py` (session hook → `event_from_result` → `EventRepository`) | P1 / **V-03** ✓ **V-04** ✓ |
| **M2** | ~~No camera registry or lifecycle~~ **✅ fixed (V-03)**: `CameraConfig` contract + `CameraRepository` (SQLite) + `CameraManager` (start/stop/restart-on-update/health) + `/api/v1/cameras` CRUD & lifecycle routes | `vision_contracts/cameras.py`, `vision_core/cameras.py`, `vision_api/cameras.py`; tests: `test_camera_lifecycle.py` (14 cases) | **V-03** ✓ |
| **M3** | ~~No rules engine~~ **✅ fixed (V-06)**: `RuleEngine` (`vision_core/rules.py`) evaluates configured `RuleConfig`s per frame against the session's detections — `Region` zones (entry/exit) and `CountingLine` geometry (crossing direction), cooldowns, deterministic ids — persisted as canonical events; `/api/v1/rules` CRUD reloads the live engine | `vision_contracts/rules.py`, `vision_core/rules.py`, `vision_api/rules.py`; tests: `test_camera_rules.py` (19 cases) | **V-06 + V-14** ✓ |
| **M4** | ~~Tracker state leaked across image jobs~~ **✅ fixed (V-02)**: the worker's shared base pipeline is now built **without** a `ByteTracker`, so independent image jobs can never inherit track state; video jobs keep a fresh tracked pipeline per job via `detector_factory` | fixed in `build_worker_from_env` (`vision_api/runtime.py`); guarded by `test_image_base_pipeline_is_trackerless_and_factory_is_fresh` and `test_image_jobs_run_stateless_without_tracker_state` | **V-02** ✓ |
| **M5** | ~~Two disjoint event stores~~ **✅ fixed (V-10)**: one-way sync bridge — every HA timeline insert is forwarded to the headless `EventRepository` through the idempotent `POST /api/v1/events` (`uid` as `event_id`); optional `headless_url`/`headless_token` in Settings, off by default; **delivery is durable since V-16b** — each push is written to a restart-safe `sync_outbox` first, retried with backoff, resumed on HA restart, dead-lettered past the cap, and surfaced by the `llmvision.sync_status` service | `timeline.py:_insert_event` → `headless_sync.py` (`schedule_sync` → outbox) → `POST /api/v1/events` | **V-10** ✓ **V-16b** ✓ |
| **M6** | ~~No end-to-end test~~ **✅ fixed (V-05)**: `tests/test_e2e_camera_to_event.py` proves frame upload → detect job → worker → persisted event with evidence → **restart** → retrieval, through the real composition root | new e2e test (2 cases: full flow + replay-no-duplicate) | V-05 ✓ |
| **M7** | ~~Two parallel FFmpeg sampling implementations~~ **✅ fixed (V-09)**: one command builder (`image2pipe_command` + `keyframe_image2pipe_command` in `vision_core/media/ffmpeg.py`) serves clip sampling, `RTSPSource` and the HA integration's `add_video` (via the vendored copy); HA's private JPEG scanner replaced by the shared `JpegSplitter` | golden argv tests in `test_ffmpeg_commands.py` pin all three shapes; source-identity check proves no private copies remain | **V-09** ✓ |

## 4. Recommended next tickets (exact files)

- **V-02 — tracker isolation: ✅ done** — image jobs run on a tracker-less
  base pipeline; video jobs get a fresh `ByteTracker` per clip
  (`build_worker_from_env` in `vision_api/runtime.py`), with regression
  tests in `test_vision_runtime.py` and `test_vision_core_worker.py`.
- **V-05 — end-to-end proof: ✅ done** — `tests/test_e2e_camera_to_event.py`
  drives the real HTTP surface (frame upload → detect job → worker →
  persisted event with evidence → service restart → retrieval) through
  `build_app_from_env` / `build_worker_from_env`, plus a replay-must-not-
  duplicate case.
- **V-03 — camera lifecycle: ✅ done** — `CameraConfig` + SQLite
  registry, `CameraManager` sessions (start/stop, restart on config
  change, outer reconnect loop, health counters), `/api/v1/cameras`
  routes with audit; 14 lifecycle/failure/HTTP tests in
  `test_camera_lifecycle.py`. Closes M2; M1's continuous-session half.
- **V-04 — persistent camera events: ✅ done** — `_ObservationWindow`
  buckets frames from the `SourceSession` hook; each non-empty window
  flushes via `event_from_result` as a `camera_observation` event
  (segment-scoped id `cam:<id>:w<bucket>:s<segment>`, keyframe in
  `asset_refs`, partial windows flushed on stop); 6 tests in
  `test_camera_events.py` including restart-survival over HTTP. Closes
  M1 and the last mile of Path C.
- **V-13 — durable window aggregation: ✅ done** — observation event
  ids (and keyframe refs) are scoped by session segment, so
  stop/restart inside one bucket retains BOTH segments instead of the
  second overwriting the first; retries of a segment upsert the same
  row. Detection lists are capped (`MAX_WINDOW_DETECTIONS` = 200)
  while counts/summary/metrics keep true totals and a `truncated`
  metric flags sampling. Closes audit findings 03 + 06.
- **V-14 — per-track zone/line analytics: ✅ done** — rule state
  (previous centroid, zone membership) is keyed by
  `(rule_id, track_id)` when detections carry ByteTrack ids:
  concurrent objects emit independent, direction-correct entries,
  exits and crossings (each with its own cooldown key and event id
  `rule:<id>:<kind>:t<track>:w<bucket>`); stale track state expires
  after `TRACK_STATE_TTL`. Detections without track ids keep the
  original aggregate semantics — no implied identity. Closes audit
  finding 04.

- **V-06 — configurable zone/line rules: ✅ done** — `RuleConfig`
  contract (region/line pairing, safe ids, cooldown), SQLite
  `RuleRepository`, stateful `RuleEngine` in the session hook (entry /
  exit / crossing with direction from `crossing_direction`, evidence
  keyframe, per-kind cooldown, deterministic `rule:<id>:<kind>:w<b>`
  ids), `/api/v1/rules` CRUD with audit + live engine reload; 15 tests
  in `test_camera_rules.py`. Closes M3.

- **V-07 — event ack + webhook notifications: ✅ done** — `Event`
  gains `acked_at`/`acked_by` (SQLite migration, content replays
  preserve acks), `POST /api/v1/events/{id}/ack` + `?acked=` filter +
  `event.ack` audit; `WebhookNotifier` (severity-gated, bounded
  best-effort) behind a `NotifyingEventRepository` wrapper installed in
  `_build_stores`, so `VISION_WEBHOOK_URL` covers worker jobs, camera
  windows, rule events and edge ingest alike; 14 tests in
  `test_event_ack_notify.py`.
- **V-08 — camera health dashboards: ✅ done** — `GET
  /api/v1/cameras/health` fleet snapshot (`fleet_health()` in
  `vision_api/cameras.py`: totals per state, summed counters,
  `attention` = error or running-without-fresh-frames at
  `max(5 s, 3/fps)`), probe-safe `cameras` component on
  `/api/v1/health` (ids never leak), `health` reserved as a camera_id;
  10 tests in `test_camera_health.py`.
- **V-09 — FFmpeg sampling consolidation: ✅ done** — single command
  builders in `media/ffmpeg.py` (`image2pipe_command` for clip/RTSP,
  `keyframe_image2pipe_command` for HA I-frame extraction) plus the
  shared `JpegSplitter` replacing `media_handlers`' private
  `find_jpeg_frames`; golden-argv + identity tests in
  `test_ffmpeg_commands.py`. Closes M7.
- **V-10 — one-way sync bridge to headless: ✅ done** — Settings →
  Headless sync (`headless_url` + `headless_token`, off by default);
  each successful timeline insert fire-and-forget POSTs to the existing
  idempotent `POST /api/v1/events` with `uid` as `event_id` (mapping
  `build_event_payload` golden-tested + contract-validated, ~5s bounded,
  failures never touch the timeline write; `key_frame` dropped —
  HA-local media). Headless side: zero code changes. Closes M5.
  **V-16b** made the bridge loss-proof: inserts are queued in a
  restart-safe outbox on the HA side and retried until delivered or
  dead-lettered (`llmvision.sync_status` reports the state); updates
  and deletes stay HA-local by design (one-way bridge).

## 5. What not to change

- Job/event contracts and idempotency semantics (`event_id = request_id`).
- Sequential frame processing inside a session (tracker correctness).
- No new infrastructure — SQLite stays the default store; no brokers.
- The deterministic detection → event path stays LLM-free (Path A steps 3–5).


## 6. Release status

Only `v1.8.0` is tagged. Everything after it (V-02…V-17, the
durable outboxes, and this document) ships on `main` behind CI —
**tags resume only after real-deployment acceptance** (audit release
gate: Docker inference, credential redaction, event integrity,
multi-object rule tests, and one real-camera report with model
checksum, camera FPS, host hardware, latency and memory; checklist D
in the audit). See [`evaluation.md`](evaluation.md) for what the
synthetic evaluation does and does not prove. The full gate — every
checklist item with its test evidence, the CI-proven vs hardware-only
split, and the real-camera report template — is
[`release-checklist.md`](release-checklist.md).

**Downstream:** events leave the platform through the webhook (signed,
fan-out, durable outbox), the SSE stream, the REST API, the HA event
bus (`llmvision_event`) or edge sync — see
[`integrations.md`](integrations.md) for when to use which.
