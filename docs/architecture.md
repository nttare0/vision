# Architecture

How Vision is put together, as built. The full design rationale lives in
[`vision-platform-technical-blueprint.md`](vision-platform-technical-blueprint.md);
individual decision records live in [`adr/`](adr/README.md).

## Packages

| Package | Role |
|---|---|
| `vision-contracts` | Typed, transport-agnostic data contracts: `Event`, `Detection`, `Region`, `AnalysisRequest`/`AnalysisResult`, `AnalysisJob`, `AuditLog`, `Frame`/`MediaReference` |
| `vision-core` | Framework-free engine: provider protocol + adapters (OpenAI, Anthropic, mock), `ProviderRouter`, `VisionEngine`, `AnalysisWorker` (claim → retry → dead-letter → event), shared infrastructure (`CentroidTracker`, `CountingLine`, `region_mean_diff`), SQLite stores, local media storage |
| `vision-api` | FastAPI surface: auth, rate limiting, health, audit, job submission, event ingest/query; composition root (`python -m vision_api serve\|worker`) |
| `vision-edge` | Offline-first agent: durable outbox, bounded retries with backoff, idempotent sync to the API, normalized detection output |
| `vision-traffic` | Traffic domain: motion detection, sequence detector, size classes, tracking, directional counting, aggregation/validation |
| `vision-retail` | Retail domain: footfall, queue/dwell, busy periods, shelf/planogram change |
| `vision-industrial` | Industrial domain: PPE audit, restricted zones, equipment-state change, inspection checklists |
| `vision-detect` | ONNX detection path (optional): letterbox preprocessing, YOLO/DETR output decoders, class-aware NMS, ByteTrack multi-object tracking (Kalman + Hungarian), latency benchmark (`python -m vision_detect.benchmark`) |
| `custom_components/llmvision` | Home Assistant integration (legacy compatibility adapter): twelve services plus the voice conversation agent and TTS announcement path delegate core-first to Vision Core via `vision_core_bridge.py`, full legacy fallback on any core error |

## Data flow

```
                    ┌──────────────┐   submit    ┌─────────────┐
  HA / curl / SDK ─►│  vision-api  ├────────────►│  JobStore   │
                    │  (FastAPI)   │             │  (SQLite)   │
                    └──────┬───────┘             └──────▲──────┘
                           │ health/audit/events        │ claim_next / transition
                           ▼                            │
                    ┌──────────────┐             ┌──────┴──────┐
                    │ Audit +      │             │ Analysis    │──► provider (OpenAI/
                    │ Event repos  │◄────────────┤ Worker      │    Anthropic/mock)
                    └──────────────┘   events    └─────────────┘
                           ▲
        outbox sync (idempotent POST /events)
                    ┌──────┴──────┐
                    │ vision-edge │  cameras → detections → outbox → sync
                    └─────────────┘
```

- **Jobs**: `QUEUED → RUNNING → SUCCEEDED | FAILED | CANCELLED` (enforced state machine; retries re-queue up to `max_attempts`, then dead-letter with `error_category`)
- **Events**: written once, idempotent by `event_id` on ingest; queried by source/domain/time
- **HA**: service calls go core-first; any exception falls back to the legacy path unchanged
- **Camera path**: the RTSP/camera → detection → event trace, with its
  missing links, is mapped in
  [`camera-to-event-pipeline.md`](camera-to-event-pipeline.md)

## Domain modules

Each domain is a separate package that consumes shared inputs (`Detection`,
frames, `Region`) and emits standardized `domain="…"` events with
`calibrated: 0` and detector provenance. Traffic, retail and industrial
share Vision Core's tracker, counting-line and region-diff implementations —
one implementation, three consumers.

## Deployment shapes

1. **Local-only** (blueprint §9.3): `deploy/docker-compose.local.yml` — one
   image, two roles (`serve` / `worker`), shared data volume, healthcheck-gated.
2. **Home Assistant**: the custom component installs as-is (HACS or manual).
3. **Edge**: `vision-edge` runs wherever cameras are, syncs to the API.

Platform-scale extras (Redis queue, PostgreSQL, Prometheus) are deferred by
design — see the blueprint's Phase 8 notes.
