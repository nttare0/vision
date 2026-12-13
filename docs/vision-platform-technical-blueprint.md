# Multifunction AI Vision Platform
## Technical architecture and development blueprint

**Starting repository:** `https://github.com/nttare0/vision`  
**Deployment target:** Local + cloud (hybrid)  
**First engineering priority:** A reusable, domain-independent Vision Core  
**Architecture recommendation:** Modular monolith + edge runtime + background workers; split services only when scale requires it.

---

## 1. Executive decision

Evolve the current repository into a platform with three runtime layers:

1. **Vision Core** — reusable Python capabilities for media handling, model routing, analysis orchestration, object detection/tracking interfaces, event contracts and context management. It must not import Home Assistant.
2. **Edge Runtime** — runs near cameras. It connects to local camera sources, samples frames, performs low-latency computer vision, buffers jobs/events and continues operating when internet access is unavailable.
3. **Cloud Platform** — provides central authentication, organization/site/camera management, job coordination, selected remote AI analysis, event search, analytics, reporting, APIs and a web dashboard.

Industry-specific functionality is implemented as domain modules: Traffic, Home Assistant/Smart Home, Retail and Industrial. Each module consumes shared inputs and emits standardized events and metrics.

**Do not rewrite the existing integration from scratch.** Keep it working as a compatibility adapter while extracting shared capabilities behind stable interfaces.

### Core product principle

> One vision engine, multiple specialist modules, multiple deployment modes, one consistent event and data model.

The platform must support three configurations using the same codebase:

- **Local-only:** processing, storage and dashboard run on the customer's network. No cloud account is required for core operation.
- **Hybrid (default target):** cameras are processed locally; selected event metadata, permitted snapshots and analytics synchronize to the cloud. Cloud AI is optional.
- **Cloud-managed:** central management and cloud workers are available for approved sources. Do not require cameras to be directly exposed to the public internet; use an outbound edge connector or secure tunnel.

---

## 2. What exists in the current repository

The current `main` branch is a Home Assistant custom integration under `custom_components/llmvision`. The manifest identifies the integration as `llmvision`, reports version `1.7.1`, and declares Home Assistant integration metadata and Python requirements.

| Existing file/folder | Current responsibility | Decision |
|---|---|---|
| `custom_components/llmvision/providers.py` | Provider request handling and provider-specific implementations | Extract shared provider logic into Vision Core; retain compatibility imports during transition |
| `custom_components/llmvision/media_handlers.py` | Fetches camera images, records streams, extracts video frames, resizes and prepares images | Split generic media processing from Home Assistant/Frigate/RTSP input adapters |
| `custom_components/llmvision/memory.py` | Loads configured reference images and descriptions for model context | Preserve as reference-context functionality; do not describe this as model training |
| `custom_components/llmvision/timeline.py` | SQLite-backed events, filtering, retention and snapshot references | Preserve event behavior; introduce repository and media-storage interfaces |
| `custom_components/llmvision/api.py` | Authenticated Home Assistant timeline endpoints | Keep for the Home Assistant adapter; create a separate platform API |
| `custom_components/llmvision/calendar.py` | Exposes timeline events as a Home Assistant calendar entity | Keep in the Home Assistant adapter |
| `custom_components/llmvision/config_flow.py` | Configures AI providers and integration settings inside Home Assistant | Keep provider setup UI for the HA adapter; central platform configuration belongs in the new API/dashboard |
| `custom_components/llmvision/__init__.py` | Integration setup and registration of six services | Reduce to lifecycle, compatibility mapping and service delegation |
| `custom_components/llmvision/services.yaml` | Defines six public services | Preserve existing service names and input compatibility |
| `custom_components/llmvision/translations/` | HA config translations | Keep |
| `custom_components/llmvision/timeline_strings/` | Timeline language strings | Keep where HA timeline uses them |
| `blueprints/` | Reusable Home Assistant automations | Keep and add new examples only after compatibility is stable |
| `tests/` | Tests for the HA integration and its modules | Preserve; add core, platform, edge and end-to-end suites |

### Existing capabilities worth retaining

- Image, video and recorded-stream analysis.
- Frigate event clip input.
- Multiple AI provider configurations and fallback provider support.
- Structured output/JSON schema support.
- Reference-image memory/context.
- Event creation, filtering and retrieval.
- SQLite event persistence and snapshot files.
- Home Assistant services, calendar entity, API views and automation blueprints.

### Constraints to address before expanding

1. The main integration is coupled to `hass`, Home Assistant entities, its HTTP session and HA-specific storage paths. These must remain in adapters, not in the general core.
2. `providers.py` combines the provider gateway and many provider implementations in one large module. Split the implementations into separately tested adapters.
3. `media_handlers.py` combines acquisition from HA cameras/Frigate with generic image/video preparation. Split acquisition from transformation.
4. Timeline persistence is tied to a local SQLite database and HA media directory. Introduce interfaces so the HA version can continue using SQLite while the platform uses PostgreSQL and an object store.
5. The existing `Timeline` constructor schedules database initialization, migration, loading and cleanup tasks. Move lifecycle orchestration into an explicit async startup method and avoid constructing a new timeline manager for every request. This is a concurrency/lifecycle hardening item to verify with tests, not an assertion that every current installation is broken.
6. Root `README.md` currently contains only a heading, while useful project information is in `README.zh-CN.md` and `PROJECT_GUIDE.zh-CN.md`. Publish complete English documentation at the root before the platform grows.
7. The repository's testing guide describes Python 3.13, pins a Home Assistant test environment and documents existing unit/integration tests. Treat those settings as the current baseline, then update compatibility matrices intentionally as versions change.

Useful source files:

- [Repository tree](https://github.com/nttare0/vision/tree/main)
- [Integration entry point](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/__init__.py)
- [AI providers](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/providers.py)
- [Media handlers](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/media_handlers.py)
- [Timeline storage](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/timeline.py)
- [Timeline API](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/api.py)
- [Services definition](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/services.yaml)
- [Manifest](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/manifest.json)
- [Testing guide](https://github.com/nttare0/vision/blob/main/README_TESTING.md)

---

## 3. Architecture principles and boundaries

### 3.1 Vision Core must be framework-independent

`vision_core` must not import:

- `homeassistant.*`
- FastAPI request objects
- SQLAlchemy session objects
- Redis clients directly
- dashboard/frontend code
- secrets from environment variables at import time

It should receive dependencies through interfaces or constructor injection. It should accept normalized inputs and return normalized results.

Example boundary:

```python
request = VisionRequest(
    request_id="...",
    source_id="camera-123",
    domain="home",
    task="summarize_event",
    prompt="Describe the relevant activity.",
    media=[MediaReference(uri="file:///.../snapshot.jpg")],
    response_schema="home.event.v1",
)

result = await vision_engine.analyze(request)
```

The core should not know whether the image came from Home Assistant, an RTSP camera, a web upload or a traffic camera.

### 3.2 Separate classical computer vision from vision-language models

Do not use an LLM for every visual task.

- **Object detection** identifies objects in frames.
- **Object tracking** associates detections across frames and maintains temporary track IDs.
- **Domain analytics** calculates counts, line crossings, queues, directions and other measurable values.
- **Vision-language models (VLMs)** explain ambiguous scenes, summarize activities, answer questions and produce structured descriptions.
- **Text LLMs** summarize stored events and analytics or answer natural-language questions over authorized data.

Traffic counts and speed estimates must come from detections, tracking, timestamps and camera calibration—not from an LLM guessing from a screenshot.

### 3.3 Use a modular monolith first

Start with a small number of deployable processes:

- API/control-plane application.
- Background worker process.
- Edge agent process.
- Web dashboard.
- PostgreSQL, Redis and S3-compatible object storage.

Keep clear Python package boundaries. Do not introduce Kubernetes, Kafka or numerous microservices before measured scale requires them.

### 3.4 Make processing asynchronous

Video analysis can be slow and resource intensive. An API request should create a job and return a job ID, not hold an HTTP connection open until every frame is processed.

Required job states:

`queued -> running -> succeeded | failed | cancelled`

Store progress, retry count, error category, timestamps and idempotency key. Use bounded retries and a dead-letter state for repeated failures.

---

## 4. Target repository structure

Keep the existing Home Assistant folder at the repository root. HACS expects the custom integration in its established location; moving it during the first refactor risks breaking installation.

Recommended monorepo layout:

```text
vision/
├── custom_components/
│   └── llmvision/                 # Existing HACS integration; keep this path
│       ├── __init__.py            # Thin HA lifecycle + service adapter
│       ├── config_flow.py         # HA provider configuration
│       ├── services.yaml          # Backward-compatible HA service schema
│       ├── calendar.py             # HA calendar entity
│       ├── api.py                  # HA-authenticated legacy timeline API
│       ├── translations/
│       └── timeline_strings/
│
├── packages/
│   └── vision-core/               # Separately versioned Python package
│       ├── pyproject.toml
│       └── src/vision_core/
│           ├── contracts/          # Pydantic request/response/event schemas
│           ├── pipeline/            # Orchestration and task execution
│           ├── media/               # Decode, resize, sample and frame extraction
│           ├── detection/            # Detector interfaces and post-processing
│           ├── tracking/             # Tracker interfaces and track lifecycle
│           ├── providers/            # Provider protocol, router and adapters
│           ├── context/              # Reference images and context retrieval
│           ├── events/               # Canonical event model and normalization
│           └── policies/             # Model selection, privacy and action policies
│
├── services/
│   ├── platform-api/                # FastAPI application
│   ├── worker/                      # Background analysis and sync workers
│   └── edge-agent/                  # Local camera ingestion and processing
│
├── domains/
│   ├── traffic/
│   ├── home/
│   ├── retail/
│   └── industrial/
│
├── apps/
│   └── dashboard/                   # React + TypeScript web application
│
├── deploy/
│   ├── docker-compose.local.yml
│   ├── docker-compose.edge.yml
│   ├── cloud/
│   └── monitoring/
│
├── docs/
│   ├── architecture.md
│   ├── event-schema.md
│   ├── api.md
│   ├── security.md
│   ├── deployment.md
│   └── adr/                         # Architecture decision records
│
├── tests/
│   ├── core/
│   ├── api/
│   ├── edge/
│   ├── domains/
│   ├── integration/
│   └── fixtures/
│
├── blueprints/                     # Keep existing HA blueprints
├── README.md
├── README.zh-CN.md
└── CONTRIBUTING.md
```

### Packaging decision for Home Assistant

A HACS installation will not automatically copy arbitrary sibling folders such as `packages/vision-core` into Home Assistant's Python import path.

Therefore, do not make the HA adapter import `packages/vision-core` by relying on the repository checkout layout.

Preferred production approach:

1. Extract and package `vision-core` as a versioned Python distribution.
2. Publish a tested release to an appropriate Python package index.
3. Add a pinned `vision-core` version to the HA integration's `manifest.json` requirements.
4. Test installation through HACS in a clean Home Assistant environment—not only from the monorepo development checkout.
5. Pin compatible versions and avoid depending on the moving `main` branch.

During early development, install the package in editable mode for API/worker tests. Do not add the new dependency to the released HA manifest until a compatible package release exists. If publishing a package is not possible, define and test a deliberate vendoring/build step rather than silently relying on sibling imports.

---

## 5. Component specifications

### 5.1 Vision Core

Responsibilities:

- Accept normalized image/video/frame-batch references.
- Validate analysis requests.
- Select the processing pipeline and provider.
- Run detection/tracking interfaces where configured.
- Call VLMs only when semantic analysis is required.
- Validate structured model responses against schemas.
- Normalize results into event and metric contracts.
- Apply timeouts, retry policy, cost limits and privacy rules.

Suggested internal interfaces:

```python
class MediaSource(Protocol):
    async def read(self, source_id: str) -> AsyncIterator[Frame]: ...

class ObjectDetector(Protocol):
    async def detect(self, frames: list[Frame]) -> list[Detection]: ...

class ObjectTracker(Protocol):
    async def update(self, detections: list[Detection]) -> list[Track]: ...

class VisionProvider(Protocol):
    async def analyze(self, request: ProviderRequest) -> ProviderResponse: ...

class DomainModule(Protocol):
    module_id: str
    async def process(self, context: DomainContext) -> DomainResult: ...
```

Use dependency injection for HTTP transports, media storage, event repositories, clocks and model clients. Core code should be straightforward to unit-test without a running Home Assistant instance or cloud account.

### 5.2 Provider gateway

Refactor `providers.py` into:

```text
vision_core/providers/
├── protocol.py
├── router.py
├── factory.py
├── openai.py
├── azure.py
├── anthropic.py
├── google.py
├── groq.py
├── ollama.py
├── openrouter.py
├── bedrock.py
├── localai.py
├── openwebui.py
└── custom_openai.py
```

Responsibilities:

- Convert one canonical provider request into provider-specific payloads.
- Normalize provider responses and errors.
- Support capabilities such as image input, video/frame batches, structured output and reasoning options.
- Route to a configured fallback only for retryable errors.
- Enforce per-provider timeouts, rate limits and spend/usage limits.
- Never log API keys, authorization headers or raw sensitive media.

Do not assume every provider supports the same model features. Each provider adapter should expose a capabilities description and reject unsupported combinations clearly.

### 5.3 Media and camera adapters

Split current `media_handlers.py` into:

- **Source adapters:** Home Assistant camera entity, Frigate clip, RTSP/ONVIF camera, file upload and local media source.
- **Media processing:** decode, resize, format conversion, timestamp preservation, scene-change sampling, keyframe selection and frame batching.
- **Media storage:** local filesystem and object storage implementations.

A generic `Frame` should contain at least:

```json
{
  "frame_id": "uuid",
  "source_id": "camera-123",
  "captured_at": "2026-12-13T17:00:00Z",
  "sequence": 42,
  "width": 1280,
  "height": 720,
  "media_ref": "asset://..."
}
```

Do not store raw frame bytes in API/database rows. Pass references or bounded in-memory payloads within the processing worker.

### 5.4 Object detection and tracking

The detection system must be pluggable. Start with one detector implementation and a standard interface; allow CPU and GPU runtimes later.

Required capabilities:

- Person, vehicle, animal and configurable object classes.
- Confidence threshold configuration.
- Bounding boxes with normalized coordinates.
- Frame timestamps.
- Tracking IDs that are temporary within a stream/session, not identity recognition.
- Optional zone/line-crossing events.

Do not add face recognition or license-plate recognition to the default pipeline. Treat identity recognition and plate reading as separately governed, opt-in capabilities with explicit legal/privacy review and retention controls.

### 5.5 Domain module framework

A domain module owns business meaning, not camera acquisition or provider HTTP code.

Every module must declare:

- Stable module ID and version.
- Supported tasks and required input capabilities.
- Configuration schema and defaults.
- Event and metric schemas it can emit.
- Whether it requires a detector, tracker, VLM or external sensor.
- Resource limits and privacy settings.

For the first release, use an explicit Python registry. Do not download and execute arbitrary third-party plugin code dynamically.

### 5.6 Home Assistant adapter

Keep `custom_components/llmvision` as a thin integration. It should:

1. Read HA service inputs and validate them.
2. Resolve HA entities/files into normalized media references.
3. Construct a `VisionRequest`.
4. Call Vision Core.
5. Translate the normalized result back into the existing HA response format.
6. If requested, persist the event using the HA SQLite repository and signal the calendar refresh.

Preserve these services during migration:

- `llmvision.image_analyzer`
- `llmvision.video_analyzer`
- `llmvision.stream_analyzer`
- `llmvision.data_analyzer`
- `llmvision.create_event`
- `llmvision.get_events`

Existing automations must not break simply because internal code has moved.

---

## 6. Domain module blueprint

### 6.1 Universal Vision module — first build

This is the minimum generic capability layer, not a separate industry.

Tasks:

- Describe an image or a selected set of frames.
- Answer a question about media.
- Return validated structured JSON.
- Detect configured objects when a detector is enabled.
- Create normalized events.
- Attach confidence/provenance and model/version metadata.

It proves that the core works without Home Assistant or a specific domain.

### 6.2 Home Assistant / Smart Home module

Initial features:

- Camera snapshot and Frigate event analysis.
- Person, animal, vehicle and package descriptions.
- Reference-image context.
- Timeline events and query filters.
- HA notifications and automation triggers.
- Data extraction to HA sensor entities.

This module is initially the compatibility adapter for the existing product. Keep user-facing behavior stable while changing its internals.

### 6.3 Traffic module

First traffic milestone should be **vehicle detection, tracking and directional counting**, not automatic traffic-signal control.

Features in order:

1. Vehicle classification: car, motorcycle, bus, truck and other configurable classes.
2. Stable track IDs across frames.
3. Virtual counting lines and direction classification.
4. Counts grouped by time window and vehicle class.
5. Queue length and congestion indicators.
6. Camera calibration for approximate speed estimation.
7. Aggregated reports and natural-language summaries.

Traffic speed requires known scene geometry, calibrated camera parameters and reliable timestamps. Do not display a measured speed until calibration and validation pass. Otherwise label it as an estimate or omit it.

The module should primarily produce deterministic metrics. An LLM can explain trends or summarize incidents, but it must not invent the underlying counts or speeds.

### 6.4 Retail module

Potential tasks:

- Footfall counting with privacy-preserving temporary tracks.
- Queue length and dwell-time estimation.
- Busy-period analytics.
- Shelf/planogram change detection where cameras and lighting permit.

### 6.5 Industrial module

Potential tasks:

- PPE detection.
- Restricted-zone entry events.
- Visible equipment-state changes.
- Inspection checklists and audit events.

Use the platform for alerts and decision support. Do not let an AI model independently operate safety-critical machinery or bypass existing safety interlocks.

---

## 7. Canonical contracts and event model

All adapters and domain modules must exchange versioned contracts. Do not make each module invent its own event format.

### 7.1 Core entities

| Entity | Purpose | Important fields |
|---|---|---|
| Organization | Tenant/security boundary | `id`, `name`, `status` |
| Site | Physical location | `id`, `organization_id`, `name`, `timezone` |
| Zone | Logical camera area | `id`, `site_id`, `name`, `geometry` |
| Source | Camera, uploaded media or external feed | `id`, `site_id`, `source_type`, `connection_ref`, `status` |
| Device | Edge computer/agent | `id`, `site_id`, `version`, `last_seen_at`, `status` |
| AnalysisJob | Asynchronous work unit | `id`, `source_id`, `task`, `status`, `attempts`, `created_at` |
| Event | Normalized occurrence | `id`, `site_id`, `source_id`, `domain`, `event_type`, `timestamps`, `payload` |
| Detection | Object seen in a frame | `class`, `confidence`, `bbox`, `frame_id` |
| Track | Temporary object path | `track_id`, `class`, `first_seen`, `last_seen`, `trajectory_ref` |
| MetricSample | Aggregated measurement | `metric_name`, `value`, `unit`, `window_start`, `window_seconds` |
| MediaAsset | Image, frame or clip reference | `id`, `storage_uri`, `content_type`, `size`, `retention_until` |
| ProviderConfig | AI provider configuration reference | `id`, `provider_type`, `secret_ref`, `capabilities`, `policy` |
| AuditLog | Security and administrative actions | `actor_id`, `action`, `resource`, `occurred_at` |

Every tenant-owned record must carry an organization/tenant boundary either directly or through a validated parent relationship. Enforce it in the database/query layer, not only in frontend filters.

### 7.2 Normalized event example

```json
{
  "schema_version": "1.0",
  "event_id": "uuid",
  "organization_id": "org_123",
  "site_id": "site_456",
  "source_id": "camera_789",
  "domain": "traffic",
  "event_type": "vehicle_count_interval",
  "started_at": "2026-12-13T17:00:00Z",
  "ended_at": "2026-12-13T17:01:00Z",
  "severity": "info",
  "summary": "Vehicle count recorded for the northbound lane.",
  "metrics": {
    "cars": 21,
    "motorcycles": 8,
    "buses": 1,
    "trucks": 2
  },
  "assets": [],
  "provenance": {
    "pipeline_version": "0.1.0",
    "detector": "detector-name/version",
    "model_provider": null,
    "model_name": null
  }
}
```

The numbers above are illustrative only. Traffic metric records should also store measurement method, calibration status and quality flags.

### 7.3 Store detail at the right level

- Store durable events, job state, metric aggregates and references in PostgreSQL.
- Store images and video clips as files/objects in local storage or S3-compatible storage.
- Keep raw high-frequency detections/frames short-lived unless a specific feature needs them.
- Use SQLite on the edge for a local cache/outbox and initial local-only installations.
- Keep the existing HA `events.db` schema readable during the migration; do not delete or silently rewrite user history.

---

## 8. API design

Use a versioned platform API separate from Home Assistant's existing API views.

Suggested endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/sources` | Register a camera or media source |
| `GET` | `/api/v1/sources` | List sources visible to the current user |
| `POST` | `/api/v1/analysis-jobs` | Submit an analysis request; return `202 Accepted` and job ID |
| `GET` | `/api/v1/analysis-jobs/{job_id}` | Read job status/result |
| `GET` | `/api/v1/events` | Search events with time/domain/source filters |
| `GET` | `/api/v1/events/{event_id}` | Read one event |
| `GET` | `/api/v1/metrics` | Retrieve aggregated domain metrics |
| `GET` | `/api/v1/modules` | List enabled modules and capabilities |
| `POST` | `/api/v1/devices/enroll` | Enroll an edge device using a one-time credential |
| `POST` | `/api/v1/devices/heartbeat` | Report edge status and version |
| `WS` | `/api/v1/realtime` | Push authorized job/event status updates |

### Example analysis request

```http
POST /api/v1/analysis-jobs
Authorization: Bearer <token>
Idempotency-Key: <unique-key>
Content-Type: application/json
```

```json
{
  "source_id": "camera_789",
  "domain": "universal",
  "task": "describe_media",
  "prompt": "Describe the people and relevant activity.",
  "media": [{ "asset_id": "asset_123" }],
  "output_schema": "vision.description.v1",
  "processing_policy": "local_preferred"
}
```

Response:

```json
{
  "job_id": "job_123",
  "status": "queued",
  "created_at": "2026-12-13T17:00:00Z"
}
```

The tenant ID must be derived from the authenticated identity, not trusted from a caller-supplied request field. Validate every source, asset and job against the caller's authorized organization/site.

API requirements:

- OpenAPI documentation.
- Pydantic request/response validation.
- Cursor pagination for event search.
- Idempotency keys for create-job operations.
- Rate limits per user, device and source.
- Explicit timeouts and upload size/duration limits.
- Webhook signing for outbound notifications.
- Backward-compatible schema versioning.

---

## 9. Hybrid deployment design

### 9.1 Edge runtime

Runs on a mini PC, Linux server or suitable edge computer in the camera network.

Responsibilities:

- Connect to RTSP/ONVIF cameras and supported local sources.
- Read camera credentials from a protected local secret store.
- Decode and sample frames.
- Run local detector/tracker models when configured.
- Apply local zones, line-crossing rules and privacy masks.
- Create event metadata and selected snapshots.
- Store unsent events/jobs in a durable local outbox.
- Synchronize permitted data with the cloud over an outbound authenticated connection.
- Continue local processing if the cloud is unreachable.

Do not open camera RTSP ports to the public internet. The edge agent should initiate outbound TLS connections to the platform. Enroll each device with a short-lived one-time token, then issue a revocable device identity/certificate.

### 9.2 Cloud platform

Responsibilities:

- User, organization, site, role and module management.
- Camera/source metadata and edge-device management.
- Job orchestration and worker scheduling.
- Optional remote VLM calls for approved media.
- PostgreSQL metadata/event/metric storage.
- Object storage for permitted snapshots and clips.
- Event search, aggregate analytics, reports and notifications.
- Dashboard, external API and audit logging.

Cloud storage should receive only what the organization's configured data policy permits. Default hybrid behavior should synchronize metadata and selected event artifacts—not continuous raw streams.

### 9.3 Local-only deployment

Deploy API, worker, database, object storage and dashboard on the local network. Use local models if the installation requires no external AI traffic. Cloud-dependent features should be clearly marked unavailable rather than silently blocking local operation.

### 9.4 Suggested deployment technology

| Layer | Initial recommendation | Reason |
|---|---|---|
| Core/API | Python, FastAPI, Pydantic | Fits the existing Python codebase and provides typed API contracts |
| Database | PostgreSQL for platform; SQLite for edge cache and HA | Relational multi-tenant data centrally, simple local persistence at the edge |
| DB access/migrations | SQLAlchemy 2 + Alembic | Typed persistence and controlled schema evolution |
| Job queue | Redis + Dramatiq (or one selected equivalent) | Retries and asynchronous processing without a heavyweight event platform |
| Object storage | Local filesystem/MinIO locally; S3-compatible cloud storage | Keep large media out of relational tables |
| Image/video | Pillow/OpenCV/FFmpeg or GStreamer adapters | Decode, resize, sample and extract frames |
| Detection runtime | Pluggable ONNX Runtime/CPU/GPU detector adapter | Avoid binding the product to one detector vendor |
| Dashboard | React + TypeScript | Independent web interface and reusable components |
| Packaging | Docker Compose initially | Repeatable local, edge and single-node cloud deployment |
| Monitoring | Structured logs, health endpoints, Prometheus metrics | Observe queue depth, latency, failures and edge connectivity |

Do not host continuous video-processing workers as short-lived serverless functions. Use persistent containers/VMs, and provision GPU workers separately only when model workloads require them.

### 9.5 Deployment diagrams

**Hybrid:**

```text
CAMERA LAN
  Cameras / Frigate / Home Assistant
             |
             v
  EDGE AGENT (local)
  - ingest and decode
  - detect and track
  - local rules
  - SQLite outbox + local media
             |
      outbound mTLS/TLS
             |
             v
CLOUD PLATFORM
  API -> Job Queue -> Workers -> Provider Gateway
   |                         |
   +--> PostgreSQL           +--> optional VLM providers
   +--> Object Storage
   +--> Analytics / WebSocket
   +--> Dashboard
```

**Local-only:**

```text
CAMERAS -> EDGE/LOCAL API -> LOCAL WORKER
                         -> LOCAL PostgreSQL/SQLite
                         -> LOCAL MEDIA STORAGE
                         -> LOCAL DASHBOARD
```

---

## 10. Data privacy, security and operational safety

Security is a foundational platform feature, not a later polish task.

### Identity and tenant isolation

- Use OIDC/OAuth2 for human users when the platform has a web account system.
- Use separate device identity and short-lived credentials for edge agents.
- Enforce organization/site roles server-side.
- Suggested roles: Owner, Administrator, Operator, Analyst and Viewer.
- Require resource-level authorization for cameras, events, clips and metrics.
- Audit user logins, camera changes, data exports, retention changes and module configuration changes.

### Camera and media security

- Encrypt traffic with TLS; use mTLS for edge-to-cloud identity.
- Encrypt secrets at rest and never return camera passwords/API keys to the browser.
- Redact credentials and authorization headers from logs.
- Allowlist permitted camera/source networks and validate all submitted URLs to prevent SSRF.
- Block access to cloud metadata endpoints and unexpected public/private address ranges unless explicitly allowed by a trusted source policy.
- Validate MIME type, actual file signature, file size, duration, codecs and image dimensions before processing uploads.
- Restrict media paths to configured storage roots; prevent path traversal.
- Use signed, expiring URLs for external media access.
- Add configurable retention and deletion jobs for events, snapshots and clips.

### AI safety and correctness

- Treat image text, video content and model output as untrusted input.
- Validate structured responses against strict schemas and numeric bounds.
- Do not execute model-generated code, SQL, shell commands or arbitrary Home Assistant service calls.
- Require deterministic policy checks and, for consequential actions, human confirmation.
- Do not let an LLM directly control road signals, industrial safety systems or emergency infrastructure.
- Show provenance: which camera, timestamp, pipeline version, detector and AI model produced a result.
- Distinguish detection confidence from language-model certainty.

### Privacy defaults

- Process raw streams locally wherever possible.
- Upload only the minimum event data needed for the configured feature.
- Make cloud VLM transmission an explicit policy choice per site/module/source.
- Use privacy zones/masks where practical.
- Disable identity recognition by default.
- Provide configurable retention and user-visible deletion/export controls.

### Reliability

- Bounded queue sizes and back-pressure.
- Per-camera and per-provider timeouts.
- Exponential retry with jitter for transient failures.
- Dead-letter handling for persistent failures.
- Idempotent job/event writes.
- Durable edge outbox and replay after reconnection.
- Health checks for camera, edge agent, queue, database, storage and provider connections.
- Backups and restore tests for PostgreSQL and object storage.

---

## 11. What to preserve, refactor and build

### Preserve

1. Keep `custom_components/llmvision` in the repository root.
2. Keep the HACS integration domain `llmvision` and existing service names.
3. Keep the existing Home Assistant calendar entity and timeline API routes.
4. Keep provider support and current provider configuration options where feasible.
5. Keep reference-image memory behavior.
6. Keep existing snapshot and timeline history readable.
7. Keep blueprints and translations.
8. Keep current tests and CI as the baseline.

### Refactor

1. Extract provider interfaces and provider implementations from `providers.py`.
2. Remove Home Assistant imports from shared media, provider, pipeline and event-contract code.
3. Split `media_handlers.py` into source adapters and generic media processing.
4. Convert the current `Request` object into a transport-injected provider gateway.
5. Create an event repository interface; implement HA SQLite first and PostgreSQL platform storage separately.
6. Create media-storage interfaces for HA media folders, local edge disks and cloud object storage.
7. Make the HA integration delegate to Vision Core while translating old inputs/outputs.
8. Centralize asynchronous timeline/database lifecycle rather than scheduling initialization tasks in each manager constructor.
9. Move provider secrets into a secret-reference abstraction and prevent logging secrets.
10. Replace ad hoc service-call dictionaries with typed request/response contracts.

### Build new

1. Versioned `vision-core` package.
2. Provider capability registry and model router.
3. Generic source/asset/frame contracts.
4. Detection/tracking interfaces and one reference implementation.
5. Domain-module registry and configuration contracts.
6. Platform API and authentication/authorization.
7. Background job queue and workers.
8. PostgreSQL schema and Alembic migrations.
9. Object storage abstraction.
10. Edge agent with durable local queue and cloud synchronization.
11. React dashboard with overview, sources, events, metrics, module settings and audit views.
12. Universal Vision module, then Home Assistant and Traffic modules.
13. Observability, security controls, backup/restore and deployment automation.

---

## 12. Development roadmap and pull-request sequence

Do the work in small, reviewable PRs. Do not combine core extraction, database migration, UI and traffic analytics into one giant change.

### Phase 0 — Baseline and compatibility lock

**Work:**

- Create a migration branch; tag or record the current working revision.
- Run the existing unit tests and record failures before changes.
- Add contract tests for all six HA services and current timeline API responses.
- Capture representative test fixtures for image, video, Frigate and structured-output analysis.
- Document current provider support and config behavior.
- Complete the English root README.

**Acceptance:** Existing integration behavior is documented and reproducibly tested before refactoring.

### Phase 1 — Define Vision Core contracts

**Work:**

- Add `packages/vision-core` with typed contracts only.
- Define `VisionRequest`, `VisionResponse`, `Frame`, `Detection`, `Track`, `Event`, `MetricSample`, `MediaReference` and provider capability schemas.
- Define errors, timeouts, schema versions and provenance fields.
- Add pure unit tests; do not move existing HA code yet.

**Acceptance:** Core package can be imported and tested without importing Home Assistant.

### Phase 2 — Extract media and provider capabilities

**Work:**

- Split media acquisition from media transformation.
- Implement generic file-image and video-frame adapters.
- Add Home Assistant and Frigate source adapters.
- Extract provider protocol, factory, router and one provider at a time.
- Inject HTTP transport/session instead of constructing it from `hass` inside the core.
- Add provider capability checks, error normalization, redacted logs and retry rules.

**Acceptance:** Universal image analysis works through the core using a mocked provider; existing HA services still pass contract tests.

### Phase 3 — Event storage and asynchronous jobs

**Work:**

- Define event and metric repository interfaces.
- Preserve the HA SQLite implementation and migration path.
- Add platform PostgreSQL schema and Alembic migrations.
- Add local filesystem and S3-compatible media-storage adapters.
- Add job submission, status, retry and idempotency.
- Add Redis-backed worker queue.

**Acceptance:** API returns a job ID, worker completes the analysis, event is stored, and retry does not create duplicate events.

### Phase 4 — Platform API and security

**Work:**

- Create FastAPI application and versioned API routes.
- Add authentication, role checks and tenant/resource isolation.
- Add source and edge-device registration.
- Add event/metric query APIs and OpenAPI docs.
- Add rate limits, upload limits, SSRF protections, audit logs and secrets handling.

**Acceptance:** Users can only access their own organization's sources, jobs, events and assets; unauthorized requests are rejected and audited.

### Phase 5 — Edge runtime and hybrid synchronization

**Work:**

- Build camera input adapter and edge agent.
- Add local SQLite outbox and local media storage.
- Add device enrollment and outbound secure connection.
- Add synchronization checkpoints, deduplication and retry.
- Add offline mode and local health status.

**Acceptance:** Disconnect the internet, process and store events locally, reconnect, and synchronize permitted records once without duplication.

### Phase 6 — Universal module and first dashboard

**Work:**

- Add universal image/video question-answering and structured description.
- Add React dashboard: login, overview, sources, jobs, events, event detail and provider/module settings.
- Add WebSocket updates for job/event changes.
- Add provenance and model usage display.

**Acceptance:** A user can register a source, submit an image/video analysis, watch job status and inspect the stored result in the dashboard.

### Phase 7 — Reconnect Home Assistant and build Traffic MVP

**Home Assistant work:**

- Make existing six HA services delegate to Vision Core.
- Keep the timeline calendar and API behavior.
- Test clean HACS installation using the packaged core dependency.

**Traffic work:**

- Add one detector and tracker adapter.
- Add configurable counting lines and directions.
- Aggregate counts per minute and vehicle class.
- Add a simple traffic dashboard and CSV/report export.
- Add camera calibration workflow before speed estimates are enabled.

**Acceptance:** Existing HA automations still work; a controlled traffic test produces validated vehicle counts with known error reporting.

### Phase 8 — Additional domains and production hardening

Add Retail and Industrial modules after the plugin contract and operations are stable. Add deployment automation, monitoring, backups, recovery drills, capacity tests and documented upgrade paths.

---

## 13. Testing strategy

Testing must cover the core, adapters, domains, deployment modes and failure behavior. Existing tests are not a replacement for new platform tests.

### 13.1 Keep and run the existing suite

The current testing guide describes these commands:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-test.txt
pytest tests/ -m "not integration" -v
```

On Windows, activate `.venv` with `.venv\\Scripts\\activate`.

Retain the existing Home Assistant test files and CI workflow. The current integration tests that require a running HA instance should remain separate from fast unit tests.

### 13.2 New test suites

| Suite | What to test | Example acceptance condition |
|---|---|---|
| Core contracts | Pydantic validation, schema versions, timestamps, invalid media | Invalid requests are rejected consistently |
| Provider adapters | Payload construction, timeouts, errors, capabilities, fallback | Provider failures are normalized; secrets never appear in logs |
| Media processing | Invalid images, corrupt video, frame sampling, resize, timestamps | Handles malformed media without crashing worker |
| Detection/tracking | Class mapping, confidence thresholds, ID continuity | Deterministic fixture produces expected tracks within tolerance |
| Domain modules | Domain rules and result schemas | Each module only emits its declared event/metric types |
| HA compatibility | All six services, config flow, timeline, calendar, blueprints | Existing automations work without YAML changes |
| Platform API | Authentication, authorization, validation, pagination | Cross-tenant access is impossible |
| Queue/workers | Retries, cancellation, dead-letter, idempotency | Replayed job does not duplicate an event |
| Edge runtime | Offline operation, outbox, reconnect, credential rotation | Events sync once after connectivity returns |
| Storage | DB migration, asset references, deletion, backup/restore | Existing events are preserved and recoverable |
| Security | SSRF, traversal, oversized upload, secret leakage, replay | Malicious input is blocked and logged safely |
| Load/performance | Concurrent sources, queue saturation, worker restarts | Back-pressure works and no silent event loss occurs |
| Deployment | Compose startup, health checks, clean install/upgrade | Fresh environment can install and run from documented steps |

### 13.3 Traffic accuracy tests

Create a labeled test dataset with representative scenes: different camera angles, day/night, shadows, rain, occlusion, motorcycles, buses and dense traffic.

Measure separately:

- Detection precision and recall by class.
- Tracking identity stability / ID switches.
- Counting error per time window and direction.
- Queue-length error where applicable.
- Speed error only after camera calibration.
- Processing latency and dropped-frame rate.

Do not claim traffic analytics are production-ready based only on a demo video. Publish test conditions and known limitations.

### 13.4 Hybrid failure tests

Explicitly test:

1. Cloud unreachable for an extended period.
2. Edge restarts during an active job.
3. Provider API returns 429, 5xx, invalid JSON or timeout.
4. Local disk becomes full.
5. PostgreSQL becomes temporarily unavailable.
6. Redis worker crashes after claiming a job.
7. Device credential is revoked.
8. Duplicate camera events arrive.
9. User loses access to a site while viewing its event stream.

### 13.5 Coverage and CI

- Keep the existing Python 3.13 workflow as the initial baseline.
- Add CI jobs for the core package, API, edge agent and HA integration.
- Run linting, formatting, static type checks and dependency/security scanning.
- Aim for at least 80% coverage on new core/security-critical code; focus on meaningful branch and failure coverage, not a vanity overall percentage.
- Add a packaging test that installs the built `vision-core` wheel and then installs the HA integration in a clean test environment.
- Run a separate integration test against a real Home Assistant instance before releasing an HA adapter version.

---

## 14. Database and migration strategy

### Platform database

Use PostgreSQL for organizations, users, sites, sources, edge devices, jobs, event metadata, metrics, provider references and audit logs.

### Edge database

Use SQLite for the local outbox, device cache and local event queue. Keep it small, indexed and recoverable.

### Existing Home Assistant database

Do not silently replace or relocate the current `events.db`. Preserve the current HA storage path and schema compatibility. Add a tested importer/exporter if users later choose to move selected timeline history to a platform instance.

### Media assets

Move media through a storage interface. Store stable asset IDs and metadata in the database, not absolute local filesystem paths as the only identifier. Retain a compatibility mapping for old HA `key_frame` paths.

Migration tooling must include:

- Dry-run mode.
- Row and asset counts before/after.
- Duplicate detection.
- Missing-file report.
- Rollback or restore instructions.
- No deletion of original files until the user confirms the migration and backup is verified.

---

## 15. Observability and operational metrics

Every runtime should expose health and metrics without exposing camera credentials or private image data.

Track at least:

- Camera connection status and last frame timestamp.
- Frames received, sampled, dropped and processed.
- Queue depth and oldest queued job age.
- Job success/failure/retry counts.
- Processing latency by pipeline stage.
- Provider latency, error rate, token usage and estimated cost.
- Edge disk usage and outbox backlog.
- Database and object-storage health.
- Model and pipeline version attached to each result.

Use structured logs with correlation IDs: `organization_id`, `site_id`, `source_id`, `job_id`, `event_id`. Never log raw credentials or full media payloads.

---

## 16. Dashboard scope for the first usable release

Do not build a huge dashboard before the backend contracts are stable. The first dashboard should include:

1. **Overview:** runtime health, active sources, recent events and job failures.
2. **Sources:** add/edit cameras and uploads, test connectivity, assign site/zone and enable modules.
3. **Analysis jobs:** queued/running/finished/failed jobs with progress and retry action.
4. **Events:** filter by date, source, domain, event type and severity.
5. **Event detail:** summary, timestamp, snapshot/clip, detections, metrics and provenance.
6. **Modules:** enable/disable domain modules and configure supported tasks.
7. **Providers:** configure provider secrets securely, model capabilities, routing and fallback policy.
8. **Devices:** edge agent status, version, last sync, disk status and revoke action.
9. **Settings:** users, roles, privacy policy, retention and audit log.

Hide or disable module views that have not been implemented. Do not display fake analytics or simulated camera states as if they were real.

---

## 17. Definition of done for the universal-engine milestone

The first major milestone is complete only when all of the following are true:

- [ ] Vision Core imports and runs without Home Assistant installed.
- [ ] It accepts normalized image/video media references from at least two different input adapters.
- [ ] It can call at least one cloud VLM provider and one local provider adapter, with tests using mocked transports.
- [ ] It returns the same validated response contract regardless of provider.
- [ ] Provider fallback, timeouts, rate-limit errors and malformed responses are tested.
- [ ] It stores normalized events through a repository interface.
- [ ] A background job can be submitted, processed, retried and queried.
- [ ] A local-only deployment works without cloud connectivity.
- [ ] A hybrid edge installation buffers events offline and synchronizes safely after reconnection.
- [ ] Existing Home Assistant services and timeline behavior remain compatible.
- [ ] Tenant/source authorization and media security tests pass.
- [ ] The dashboard can submit an analysis and display its result.
- [ ] Documentation describes local-only and hybrid installation, upgrades, backups and troubleshooting.

---

## 18. Risks and decisions to avoid

### Do not do these things

- Do not rename the HA domain or move its custom component during the initial extraction.
- Do not let Vision Core import Home Assistant objects.
- Do not send every frame from every camera to an LLM.
- Do not use LLM guesses as authoritative traffic counts or speed measurements.
- Do not store large video blobs in PostgreSQL.
- Do not expose camera RTSP ports directly to the internet.
- Do not build microservices/Kubernetes before profiling a working modular-monolith deployment.
- Do not allow domain plugins to execute arbitrary downloaded Python code.
- Do not allow model-generated text to execute high-impact device or infrastructure actions.
- Do not delete the old SQLite database or snapshots as part of an automatic migration.

### Licensing and provenance check

The repository includes an Apache License 2.0 and a `NOTICE` file naming Valentin Fröhlich as copyright holder; the integration manifest also lists existing codeowners. Apache 2.0 generally permits modification and redistribution subject to its conditions, including preservation of applicable notices. Before branding, commercializing or redistributing a derivative platform, verify the repository's provenance and contribution rights, preserve the license/NOTICE and applicable attribution, and obtain legal review for the intended distribution model. Do not remove upstream copyright notices.

---

## 19. Immediate implementation order

The practical first sequence is:

1. Create `refactor/vision-core-foundation` from the current stable revision.
2. Add baseline contract tests for the six existing HA services.
3. Add `packages/vision-core` containing only typed contracts and pure utilities.
4. Add the framework-independent provider protocol and mocked provider tests.
5. Extract one provider adapter and prove it works from a standalone script/test.
6. Extract generic image/file processing; keep HA camera acquisition in the HA adapter.
7. Add normalized event contracts and repository interfaces.
8. Reconnect the existing HA integration through a compatibility facade.
9. Build the platform API, worker and local deployment.
10. Build edge offline buffering and hybrid synchronization.
11. Build the first dashboard and universal module.
12. Add traffic vehicle detection/tracking/counting as the first specialist domain.

**Do not begin with the traffic dashboard or a complete frontend redesign.** The highest-value first deliverable is a tested Vision Core that can receive media and return normalized results without requiring Home Assistant. Once that boundary works, every later industry becomes easier to add and test.

---

## Reference links

- [Repository](https://github.com/nttare0/vision)
- [Existing project guide](https://github.com/nttare0/vision/blob/main/PROJECT_GUIDE.zh-CN.md)
- [Current integration services](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/services.yaml)
- [Current provider gateway](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/providers.py)
- [Current media processing](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/media_handlers.py)
- [Current timeline storage](https://github.com/nttare0/vision/blob/main/custom_components/llmvision/timeline.py)
- [Current tests](https://github.com/nttare0/vision/tree/main/tests)
- [Current test guide](https://github.com/nttare0/vision/blob/main/README_TESTING.md)
- [License](https://github.com/nttare0/vision/blob/main/LICENSE)
- [Notice](https://github.com/nttare0/vision/blob/main/NOTICE)
