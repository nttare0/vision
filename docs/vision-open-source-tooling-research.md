# Vision Platform — Open-Source Tooling & Integration Blueprint

**Target:** evolve `nttare0/vision` into a headless, hybrid, multifunction AI vision platform.

**Deployment:** local edge + optional cloud coordination.

**First milestone:** a universal vision engine. No first-party dashboard is planned.

**Repository reviewed:** https://github.com/nttare0/vision  
**Research checked:** 13 December 2026.

---

## 1. Executive recommendation

Do not rewrite the project and do not copy entire external repositories into it. Reuse mature components through Python packages, container services and documented APIs. Keep your current Home Assistant integration working as an adapter.

The recommended initial stack is:

| Need | Recommended project | How Vision should use it |
|---|---|---|
| Camera events / optional NVR | [Frigate](https://github.com/blakeblackshear/frigate) | Integrate by MQTT + REST API; do not fork or embed the NVR. |
| RTSP/media routing | [MediaMTX](https://github.com/bluenviron/mediamtx) | Run as an optional edge media service; Vision reads the relayed stream. |
| Detection / tracking utilities | [Supervision](https://github.com/roboflow/supervision) | Add as a Python dependency for normalized detections, trackers, zones and line crossing. |
| Model inference | [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Use as the portable inference runtime with CPU and optional hardware execution providers. |
| General object detection models | [RF-DETR](https://github.com/roboflow/rf-detr) | Start with model variants whose code and model weights are Apache-2.0; verify each model card. |
| LLM provider abstraction | [LiteLLM](https://github.com/BerriAI/litellm) | Evaluate its SDK first; optionally run its proxy as a separate gateway later. |
| Internal jobs / event bus | [NATS Server + JetStream](https://github.com/nats-io/nats-server) | Use for cloud-side jobs and event delivery; retain a local SQLite outbox for disconnected edge nodes. |
| API | [FastAPI](https://github.com/fastapi/fastapi) | Build a headless REST/WebSocket API and publish OpenAPI. |
| Database and migrations | [SQLAlchemy](https://github.com/sqlalchemy/sqlalchemy) + [Alembic](https://github.com/sqlalchemy/alembic) | Use SQLite locally and PostgreSQL in the cloud behind one repository layer. |
| Event format | [CloudEvents](https://github.com/cloudevents/spec) + [Python SDK](https://github.com/cloudevents/sdk-python) | Use one event envelope across API, webhooks, NATS and integrations. |
| Media object storage | [SeaweedFS](https://github.com/seaweedfs/seaweedfs) or any S3-compatible storage | Hide storage behind an interface; begin with filesystem locally and S3 in cloud. |
| Identity (later) | [Keycloak](https://github.com/keycloak/keycloak) | Use OIDC/OAuth for cloud users and services; keep tenant authorization inside Vision. |
| Observability | [OpenTelemetry Python](https://github.com/open-telemetry/opentelemetry-python) + Prometheus | Expose traces and metrics for external monitoring tools; no Vision dashboard required. |

The first release does **not** need every tool in this table. The first set to integrate is FastAPI, SQLAlchemy/Alembic, LiteLLM (after a compatibility spike), ONNX Runtime, Supervision, CloudEvents and a local filesystem/S3 storage interface. Add NATS when the asynchronous worker and cloud synchronization flow is ready. MediaMTX and Frigate are optional services/adapters, not mandatory dependencies.

---

## 2. What the current repository already gives you

The current repository contains a Home Assistant custom integration under `custom_components/llmvision/`. Its useful capabilities should be preserved:

- `providers.py`: provider configuration, model selection, request creation, response parsing, provider fallback and structured responses.
- `media_handlers.py`: camera snapshot retrieval, image resizing/encoding, video frame extraction, stream recording and best-frame selection.
- `memory.py`: reference images and descriptions supplied as model context.
- `timeline.py`: event lifecycle, SQLite persistence, filtering, cleanup and retention.
- `api.py`: authenticated Home Assistant timeline HTTP endpoints.
- `calendar.py`: timeline exposed as a Home Assistant calendar entity.
- `config_flow.py`: Home Assistant provider and Settings configuration.
- `__init__.py`: service registration and orchestration for the six existing services.
- `services.yaml`: schemas for `image_analyzer`, `video_analyzer`, `stream_analyzer`, `data_analyzer`, `create_event`, and `get_events`.
- `blueprints/`: reusable Home Assistant automations.
- `tests/`: tests for API, config flow, providers, media, memory, timeline, calendar and setup.

Keep the current Home Assistant services and their input/output behaviour stable during migration. The current `README_TESTING.md` describes Python 3.13, a pytest/Home Assistant test setup and historically reports about 25% overall coverage. Treat that percentage as a documented baseline, not as a fresh test run; measure coverage again before refactoring.

### Main architectural problem

The project currently uses Home Assistant objects and services as part of its internal execution path. For example, camera acquisition relies on HA entities and the request layer receives HA state/configuration. The timeline is stored in HA's config directory and the API subclasses `HomeAssistantView`.

That means another app cannot import the engine cleanly without importing Home Assistant. The solution is to extract the reusable engine and let Home Assistant call it through a thin adapter.

---

## 3. Tool-by-tool recommendations

### 3.1 Frigate — reuse the camera/NVR/event system, do not rebuild it

**Repository:** https://github.com/blakeblackshear/frigate  
**License:** MIT (preserve copyright and license notices).  
**Use:** optional edge service for users who already have Frigate or want a mature local NVR/object-detection service.

**Take from it:**

- MQTT event lifecycle and event metadata.
- Event IDs, camera IDs, object labels, zones, snapshots and clip references.
- Its REST API for retrieving event details, snapshots and recordings.
- Its established camera/NVR responsibilities instead of implementing recording, retention and camera restreaming yourself.

**Do not take:** its full UI, NVR engine or internal detector code as a direct dependency of Vision.

**How to integrate:**

1. Add `integrations/frigate/` with a `FrigateMqttAdapter` and `FrigateApiClient`.
2. Subscribe to `frigate/events` and optionally `frigate/reviews` and `frigate/tracked_object_update`.
3. Treat `new`, `update` and `end` messages as changes to one tracked event, not as unrelated new events.
4. Use Frigate event ID as an external source ID. Enforce idempotency so a replayed MQTT message cannot create duplicate Vision events.
5. Fetch snapshots or clips from Frigate only when needed, using its API; do not copy all video to the cloud by default.
6. Convert the incoming payload into Vision's normalized event contract.

**Important:** If Frigate already detects and tracks objects for a camera, Vision should consume those observations instead of running a second detector on the same stream unless a separate analysis is explicitly requested.

Useful references:
- MQTT event payloads: https://docs.frigate.video/integrations/mqtt/
- Events API: https://docs.frigate.video/integrations/api/events-events-get/
- Snapshot behaviour: https://docs.frigate.video/configuration/snapshots/

### 3.2 MediaMTX — outsource stream routing and protocol conversion

**Repository:** https://github.com/bluenviron/mediamtx  
**License:** MIT.  
**Use:** optional edge media gateway.

MediaMTX handles protocols such as RTSP, RTMP, SRT, WebRTC, HLS and RTP; it can proxy, record, play back, authenticate and expose a control API and Prometheus metrics.

**Take from it:** the running media server, not its Go source code.

**How to integrate:**

1. Add a deployment profile such as `edge-media` to Docker Compose.
2. Register a camera source in Vision with an internal MediaMTX stream path.
3. Let the media adapter resolve the stream path; never store RTSP credentials in a public event or log.
4. Use FFmpeg/OpenCV downstream to sample or decode frames from the relayed stream.
5. Use MediaMTX's control API for stream health and its metrics endpoint for observability.
6. Keep camera passwords and upstream RTSP URLs in a secret store/config file with restricted permissions.

**Do not** write a custom RTSP server, protocol converter or browser streaming server in Vision.

### 3.3 go2rtc — optional alternative, not a second default gateway

**Repository:** https://github.com/AlexxIT/go2rtc  
**License:** MIT.  
**Use:** choose this when a deployment already uses the Home Assistant/Frigate/go2rtc ecosystem or needs its camera compatibility and low-latency streaming features.

MediaMTX and go2rtc overlap. Pick one media gateway per deployment unless there is a specific, tested reason to chain them. Frigate deployments commonly already use go2rtc, so do not add MediaMTX automatically to those installations.

### 3.4 Supervision — reuse detection/tracking/zone utilities

**Repository:** https://github.com/roboflow/supervision  
**License:** MIT.  
**Use:** Python dependency inside the vision worker/runtime.

**Take from it:**

- `Detections` as a common representation of model detections.
- Model connectors/adapters.
- ByteTrack and other tracker integrations exposed by the library.
- Line-zone and polygon-zone utilities.
- Annotators for debugging and generating optional evidence images.

**How to integrate:**

1. Create `vision_core/contracts/detections.py` and define a stable internal detection schema.
2. Add an adapter that converts `sv.Detections` into your own contract.
3. Use its trackers to assign persistent IDs across frames.
4. Use line zones for directional crossing counts and polygon zones for occupancy/restricted areas.
5. Keep the public Vision API independent of Supervision class names so you can replace the library later.

Example of the intended pattern:

```python
import supervision as sv

tracker = sv.ByteTrack()
detections = detector.detect(frame)       # model-specific adapter
tracked = tracker.update_with_detections(detections)
# A configured LineZone / PolygonZone consumes tracked detections.
```

Exact method signatures must be pinned to the installed Supervision version and covered by adapter tests. Do not let domain modules import model-specific classes directly.

### 3.5 ONNX Runtime — standard inference execution layer

**Repository:** https://github.com/microsoft/onnxruntime  
**License:** MIT.  
**Use:** default portable inference runtime for exported object-detection models.

ONNX Runtime supports a default CPU provider and optional execution providers for hardware such as NVIDIA CUDA/TensorRT and Intel OpenVINO, with support varying by platform and release.

**Take from it:** the runtime package and its session/provider API.

**How to integrate:**

1. Define a `Detector` interface with `load(model_ref)`, `detect(frame)` and `health()`.
2. Implement `OnnxDetector` in `vision_models/onnx/`.
3. Select the available execution provider at startup based on hardware and an explicit config policy.
4. Log the selected provider and fail clearly if an explicitly requested accelerator is unavailable; allow CPU fallback only when configured.
5. Store model name, version, file checksum, class map, input shape, preprocessing and license in a model manifest.
6. Keep ONNX Runtime and GPU dependencies out of the Home Assistant HACS package. Run heavyweight detection in the standalone edge worker/container.

**Hardware policy:** CPU is the universal fallback. Add OpenVINO for supported Intel devices and CUDA/TensorRT options for supported NVIDIA systems after benchmarks. Never assume the same model has identical performance across edge hardware.

References: https://onnxruntime.ai/docs/execution-providers/

### 3.6 RF-DETR — a promising general detection model family

**Repository:** https://github.com/roboflow/rf-detr  
**License:** model/code licensing varies by model family and size.  
**Use:** first model family to evaluate for general object detection and domain fine-tuning.

The project documents Apache-2.0 licensing for the `rfdetr` package and several model variants, while other `plus`/NAS variants have a separate Roboflow Platform Model License. The fact that the repository has an Apache-2.0 badge does **not** mean every model weight available from it has the same license.

**Take from it:** inference, training/export utilities and only model variants whose exact code and weights are approved for your intended use.

**How to integrate:**

1. Create a model registry rather than hardcoding a model path in a module.
2. Start with a small/base Apache-2.0 RF-DETR variant for evaluation; compare accuracy and speed on your own video samples.
3. Export supported models to ONNX where supported and run them through ONNX Runtime.
4. Preserve model-card/license metadata and weight checksums.
5. Fine-tune traffic or retail variants only after assembling a labelled dataset.

**Do not make Ultralytics YOLO the default without a licensing decision.** Ultralytics code and model licensing includes AGPL-3.0 and a separate commercial licensing path. An AGPL dependency can have source-disclosure implications for a distributed combined product. The safe engineering choice is to prefer permissively licensed models for the default commercial-friendly stack and have counsel review any third-party code/weights before distribution.

References:
- RF-DETR README and per-model license table: https://github.com/roboflow/rf-detr
- Ultralytics licensing: https://github.com/ultralytics/ultralytics

### 3.7 LiteLLM — reduce provider integration work

**Repository:** https://github.com/BerriAI/litellm  
**License:** the repository's top-level license makes content outside `litellm/enterprise/` MIT-licensed; enterprise content has a separate license. Review the exact installed distribution and components.

LiteLLM provides a unified interface to many LLM providers, with retries, fallbacks, routing and usage/cost controls. It can be used as a Python SDK or as a separate OpenAI-compatible gateway.

**Take from it:** provider protocol normalization, model routing, retry/fallback and cost/usage metadata where supported.

**How to integrate without breaking your current code:**

1. Keep your existing `Request` public interface for the first migration.
2. Introduce a `ModelGateway` interface behind it.
3. Add a `LiteLLMGateway` implementation and run parity tests for every provider/model feature you currently use: images, multi-image prompts, JSON schema output, timeouts, streaming if needed, and fallback behaviour.
4. Keep a direct provider adapter for any model/provider capability that LiteLLM does not support correctly.
5. Keep API keys in encrypted secrets, never in analysis-job payloads or logs.
6. Consider the LiteLLM Proxy only when multiple independent services need one central model gateway. Start with the SDK to reduce moving parts.

Do not remove your current provider code until parity tests prove that the new adapter covers the required features. Pin a tested release and run dependency/security scanning before exposing a gateway to untrusted networks.

References:
- Capabilities: https://docs.litellm.ai/
- Proxy: https://docs.litellm.ai/docs/simple_proxy
- License: https://github.com/BerriAI/litellm/blob/main/LICENSE

### 3.8 NATS JetStream — durable internal jobs and events

**Repository:** https://github.com/nats-io/nats-server  
**License:** Apache-2.0.  
**Use:** cloud-side event bus and analysis-job transport once the worker architecture is ready.

JetStream offers persisted streams, consumers, acknowledgements, redelivery and work-queue retention. This fits asynchronous video work and distributed consumers.

**Take from it:** deploy NATS as a service and use the Python NATS client; do not copy its server code.

**How to integrate:**

- Publish `analysis.requested`, `analysis.completed`, `event.created`, `edge.sync.received` and `webhook.delivery.requested` messages.
- Use durable consumers for analysis workers and webhook delivery.
- Acknowledge only after successful processing and durable persistence.
- Use idempotency keys because messages may be delivered again after worker restarts.
- Configure retries, max deliveries and a dead-letter/failed-message workflow.

**Hybrid edge rule:** do not make every edge camera depend on a WAN connection to NATS. Edge nodes should persist jobs/events locally (SQLite + local media files) and use a transactional outbox/sync worker to push batches over outbound HTTPS when connected. A future deployment can add NATS leaf nodes if there is a proven need.

Keep MQTT as an external adapter protocol for Frigate/Home Assistant devices. Do not make MQTT and NATS competing internal buses.

References: https://docs.nats.io/learn/jetstream/

### 3.9 FastAPI — build a headless application API

**Repository:** https://github.com/fastapi/fastapi  
**License:** MIT.  
**Use:** standalone service API, not a frontend.

**Take from it:** request routing, validation integration, async endpoints, OpenAPI generation and WebSocket support.

**How to integrate:**

1. Create `apps/api/` as a separate FastAPI application.
2. Keep business logic in core/services; route handlers should only validate, authorize, call a service and serialize a response.
3. Expose REST endpoints for sources, jobs, events, analytics and health.
4. Expose WebSockets for event/job updates.
5. Add webhook subscriptions with signed payloads and retries.
6. Publish OpenAPI and generate Python/TypeScript client SDKs when external integrators need them.

Do not create a React dashboard or admin frontend in this phase.

### 3.10 SQLAlchemy + Alembic — preserve one data model across SQLite and PostgreSQL

**Repositories:**
- https://github.com/sqlalchemy/sqlalchemy (MIT)
- https://github.com/sqlalchemy/alembic (MIT)

**Use:** database access and schema migration.

**How to integrate:**

1. Define SQLAlchemy models and repository interfaces in `vision_storage/`.
2. Use SQLite for a single edge node/offline operation.
3. Use PostgreSQL for central cloud/multi-tenant operation.
4. Use Alembic migrations for all schema changes.
5. Write a one-time importer for the existing `events.db` table into the new event schema.
6. Keep the current HA timeline database readable until migration is verified and backed up.

Avoid direct SQL access from domain modules. All writes should go through storage repositories/services.

### 3.11 CloudEvents — standardize every event sent outside a module

**Repositories:**
- https://github.com/cloudevents/spec (Apache-2.0)
- https://github.com/cloudevents/sdk-python (Apache-2.0)

Use CloudEvents as the common envelope for events regardless of whether they travel over REST, webhooks, NATS or another transport.

Example:

```json
{
  "specversion": "1.0",
  "id": "01J...unique-event-id",
  "source": "vision://edge/node-01/camera/road-east",
  "type": "io.vision.traffic.vehicle-counted.v1",
  "subject": "camera/road-east/track/vehicle-381",
  "time": "2026-12-13T17:25:00Z",
  "datacontenttype": "application/json",
  "data": {
    "domain": "traffic",
    "camera_id": "road-east",
    "track_id": "vehicle-381",
    "class": "car",
    "direction": "northbound",
    "confidence": 0.94
  }
}
```

Keep the event's business data in `data`; use the envelope fields for identity, source, type and time. Version event types deliberately.

### 3.12 SeaweedFS — optional self-hosted object storage

**Repository:** https://github.com/seaweedfs/seaweedfs  
**License:** Apache-2.0.  
**Use:** a self-hosted S3-compatible store when your cloud/on-prem deployment needs a managed media storage cluster.

Do not require SeaweedFS on day one. Create a `MediaStore` interface first:

- `LocalMediaStore` for edge/local deployments.
- `S3MediaStore` for public or private cloud object storage.
- SeaweedFS can be the S3-compatible backend for self-hosted installations.

Store video and image bytes in object storage, but keep event metadata, paths, timestamps, retention and tenant ownership in PostgreSQL/SQLite. Use short-lived signed URLs when external apps need to fetch evidence. Never expose internal object-store credentials to clients.

### 3.13 Keycloak — identity provider when multi-tenant cloud access is needed

**Repository:** https://github.com/keycloak/keycloak  
**License:** Apache-2.0.  
**Use:** optional OIDC identity provider for cloud users and service accounts.

Use OIDC/OAuth rather than writing your own password, refresh-token, MFA and federation system. Keycloak authenticates identities; Vision must still enforce tenant and resource permissions in every query and API route.

For edge nodes, use node-specific credentials or mutual TLS with revocation/rotation. Do not reuse a single master API key across installations.

This is a later cloud milestone, not a blocker for the universal core.

### 3.14 OpenTelemetry + Prometheus — operational visibility without a dashboard

**Repositories:**
- https://github.com/open-telemetry/opentelemetry-python (Apache-2.0)
- https://github.com/prometheus/client_python (Apache-2.0)

Add traces and metrics to the engine, API and workers. Expose `/metrics` so external Prometheus/Grafana or other monitoring products can consume them.

Recommended metrics include:

- `vision_frames_received_total`
- `vision_frames_dropped_total`
- `vision_inference_seconds`
- `vision_analysis_jobs_total{status=...}`
- `vision_provider_failures_total{provider=...}`
- `vision_events_created_total{domain=...}`
- `vision_edge_sync_lag_seconds`
- `vision_media_store_bytes`

Never put secrets, raw image contents, access tokens or personal identifiers into metric labels or traces.

### 3.15 CVAT + TrackEval — build and measure domain models

**Repositories:**
- [CVAT](https://github.com/cvat-ai/cvat), MIT Community edition.
- [TrackEval](https://github.com/JonathonLuiten/TrackEval), MIT.

These are development tools, not production runtime services.

Use CVAT to label representative images/videos for traffic, people, retail and industrial tasks. Export COCO/KITTI/MOT-compatible datasets. Use TrackEval to compare tracker performance using HOTA, IDF1 and MOTA/related metrics. Put labelled evaluation clips and expected outputs into a repeatable benchmark suite.

### 3.16 PaddleOCR — add only when text recognition is required

**Repository:** https://github.com/PaddlePaddle/PaddleOCR  
**License:** Apache-2.0.  
**Use:** optional OCR service for signs, labels, documents and (where legally permitted) vehicle plates.

Implement it as an `OcrEngine` adapter, not as a dependency of the universal core. Keep OCR workloads isolated because the model/runtime footprint can be large. Treat license plates and identifiable text as sensitive data: require an explicit configuration, lawful purpose, strict access, short retention and audit logs.

### 3.17 Trackflow — useful reference/benchmark, not the foundation

**Repository:** https://github.com/obendidi/trackflow  
**License:** Apache-2.0; individual model weights can have different licenses.  
**Use:** compare tracker/model options and inspect how a modern local video tracking tool exports trajectories and line-crossing results.

It provides multiple trackers, ONNX/CUDA/TensorRT run modes, line counting and exports such as Parquet/JSONL/CSV. It is a valuable reference and a candidate for a controlled pilot, but do not merge its CLI, inspector or full runtime into Vision. Its Python/Rust packaging, model licenses and deployment footprint should be assessed independently first.

---

## 4. Target architecture — headless and hybrid

```text
CAMERAS / FILES / FRIGATE / HOME ASSISTANT / EXTERNAL APPS
                          |
          Source adapters + authentication
                          |
               MEDIA / INPUT PIPELINE
     MediaMTX (optional) -> FFmpeg -> frame sampler
                          |
                    VISION CORE
       Normalized media + analysis context + policy
                          |
        +-----------------+-------------------+
        |                 |                   |
   LLM gateway      CV inference          Domain rules
   LiteLLM           ONNX Runtime          Traffic / Home /
   or direct          RF-DETR              Retail / Industrial
                      Supervision
        |                 |                   |
        +-----------------+-------------------+
                          |
                NORMALIZED RESULTS
              Detections / Tracks / Events
                          |
              STORAGE + EVENT OUTBOX
      SQLite/local files OR PostgreSQL/S3 store
                          |
             +------------+-------------+
             |                          |
       EDGE SYNC AGENT              CLOUD WORKERS
       HTTPS + retry                NATS JetStream
             |                          |
             +------------+-------------+
                          |
                  HEADLESS API
       REST / WebSocket / Webhooks / MQTT adapter
                          |
    Home Assistant / Grafana / Traffic systems / Custom apps
```

### Edge runtime

Run close to the cameras. It should:

- Pull from local RTSP/ONVIF sources or receive Frigate events.
- Route streams through MediaMTX only when needed.
- Run lightweight object detection/tracking locally when configured.
- Run local Ollama/other providers when selected, or securely call cloud providers.
- Save event metadata to SQLite and images/clips to local media storage.
- Continue working during internet outages.
- Push an outbox of metadata/evidence to the cloud when connectivity returns.

### Cloud runtime

Run only the services that need central coordination:

- FastAPI.
- PostgreSQL.
- NATS JetStream.
- Analysis and webhook workers.
- S3-compatible object store (SeaweedFS for self-hosting, or an external S3 provider).
- Optional LiteLLM gateway and Keycloak.
- OpenTelemetry collector/Prometheus metrics export.

The cloud should not need direct inbound access to private camera networks. Prefer outbound edge sync, signed upload requests and metadata exchange.

### No dashboard requirement

Do not create a React/Next.js/Vue dashboard, user-facing control panel or embedded analytics UI in this phase. Expose clean APIs, OpenAPI documentation, WebSockets, webhooks, MQTT messages and metrics so other dashboards and applications can consume Vision.

---

## 5. Repository structure to build toward

Keep the Home Assistant custom component in its existing HACS location. Extract reusable functionality into small installable packages. A possible monorepo layout:

```text
vision/
├── packages/
│   ├── vision-contracts/          # Pydantic models, event types, API schemas
│   ├── vision-core/               # Pipeline orchestration, interfaces, policy
│   ├── vision-models/              # ONNX runtime + model adapters (optional extras)
│   ├── vision-storage/             # SQLAlchemy repos + media store interface
│   └── vision-integrations/        # Frigate, MQTT, MediaMTX, HA adapters
│
├── apps/
│   ├── api/                        # FastAPI, REST, WebSockets, webhooks
│   ├── edge-agent/                 # Local runtime, SQLite outbox and sync worker
│   └── worker/                     # NATS consumers for cloud jobs
│
├── modules/
│   ├── universal/                  # Image/video/stream Q&A and JSON extraction
│   ├── home-assistant/             # Existing HA behaviour and compatibility
│   ├── traffic/                    # Vehicle/road analytics
│   ├── retail/                     # Footfall, queues and occupancy
│   └── industrial/                 # Safety/equipment inspection
│
├── custom_components/
│   └── llmvision/                  # Thin HACS adapter; keep existing services
│
├── deployments/
│   ├── edge/                       # Edge Docker Compose and config examples
│   └── cloud/                      # Cloud Docker Compose / deployment examples
│
├── tests/
│   ├── contracts/
│   ├── core/
│   ├── models/
│   ├── integrations/
│   ├── edge/
│   └── end_to_end/
│
├── docs/
│   ├── architecture/
│   ├── api/
│   ├── integrations/
│   ├── model-licenses/
│   └── migration/
│
├── pyproject.toml
├── uv.lock or equivalent lockfile
└── README.md
```

Do not create every directory immediately. Add each package when its first working implementation is ready.

### Packaging rule

The Home Assistant integration should depend on a small, versioned `vision-core` package (published as a wheel/PyPI package or otherwise pinned reproducibly). Do **not** make the HACS integration install huge CUDA, PyTorch, ONNX GPU or industrial OCR dependencies. Keep the heavy inference runtime in a separate edge worker/container. Confirm the target Home Assistant Python version and the chosen package's support matrix before publishing a release.

---

## 6. Core contracts to define before extracting code

The engine must speak its own language, not Home Assistant's language or one vendor's model API.

### Core interfaces

```python
from typing import Protocol, Any

class MediaSource(Protocol):
    async def describe(self) -> dict[str, Any]: ...
    async def get_frames(self, request: dict[str, Any]) -> list[Any]: ...

class Detector(Protocol):
    async def detect(self, frame: Any) -> list[dict[str, Any]]: ...

class ModelGateway(Protocol):
    async def analyze(self, request: dict[str, Any]) -> dict[str, Any]: ...

class DomainModule(Protocol):
    domain: str
    async def process(self, context: dict[str, Any]) -> dict[str, Any]: ...

class MediaStore(Protocol):
    async def put(self, key: str, content: bytes, content_type: str) -> str: ...
    async def get(self, key: str) -> bytes: ...
    async def delete(self, key: str) -> None: ...
```

These are illustrative interfaces; implement strongly typed Pydantic contracts and avoid using loose dictionaries internally once the contract is stable.

### Canonical objects

- `Source`: camera, file, Frigate instance, Home Assistant entity, sensor or external integration.
- `AnalysisJob`: task, source, domain, requested model/policy, status, timestamps, retry count and tenant/node ownership.
- `Frame`: immutable frame reference, source timestamp, capture timestamp, dimensions and media URI.
- `Detection`: class, confidence, bounding box/mask/keypoints and frame reference.
- `Track`: stable ID, class, first/last seen, observations, trajectory and zones.
- `Event`: normalized occurrence with source, type, time range, labels, summary, evidence references and external source ID.
- `Metric`: typed measurable value with unit, time bucket, source and dimensions.
- `ModelManifest`: model ID/version, checksum, runtime, input dimensions, labels, preprocessing, license and source.

Every event, job, media asset and metric must include tenant/organization ownership for cloud mode and node/source ownership for local mode. Do not infer authorization from a camera ID supplied by a client.

---

## 7. API surface — integrations instead of a built-in dashboard

Start with a small versioned API. Suggested endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/analyses` | Submit an image/video/frame analysis job. |
| `GET /api/v1/jobs/{job_id}` | Read job status/result. |
| `GET /api/v1/events` | Search events by domain, source, label and time range. |
| `GET /api/v1/events/{event_id}` | Read one event and evidence references. |
| `GET /api/v1/sources` | List authorized camera/media/sensor sources. |
| `GET /api/v1/analytics/traffic` | Read aggregated traffic metrics. |
| `POST /api/v1/edge/sync` | Receive an authenticated batch from an edge node. |
| `WS /api/v1/stream/events` | Deliver live event/job updates. |
| `POST /api/v1/webhooks` | Register external event destinations. |
| `GET /health/live` | Process liveness. |
| `GET /health/ready` | Dependency readiness. |
| `GET /metrics` | Prometheus metrics. |

For integrations, document:

- Authentication method and scopes.
- Request/response schemas.
- Pagination, filtering and rate limits.
- Idempotency keys.
- Error codes and retry rules.
- Event type versions.
- Webhook signing and replay protection.

### Webhook safety

Sign each delivery with HMAC, include a timestamp and stable event ID, retry with exponential backoff, and provide a delivery log/failed state. Validate webhook destinations to prevent SSRF: disallow loopback, link-local and private-network targets by default unless an administrator explicitly allowlists an internal integration. Never allow untrusted users to point the server at arbitrary internal URLs.

---

## 8. Domain module design

### Universal module — first

This is the cross-domain base, not a new industry-specific feature. Preserve these current behaviours:

- Analyze a still image or camera snapshot.
- Analyze uploaded/local video by sampling frames.
- Analyze a short live stream window.
- Return text or schema-validated JSON.
- Optional context/reference images.
- Optional event persistence.
- Retrieve/search event history.

Add generic source IDs, job IDs, media references, standardized errors and API responses. Do not make the core depend on camera entity IDs.

### Home Assistant module

- Retain the current six service names and configuration behaviour.
- Use HA's camera/media APIs through an adapter.
- Translate HA service calls to core analysis requests.
- Translate normalized results back into HA service responses, sensors, calendar/timeline updates and automations.
- Maintain the existing HACS installation path and translation files.

### Traffic module

Use the general detector/tracker pipeline, not an LLM prompt for numerical counting.

1. Detect vehicles with a selected model.
2. Normalize detections into the internal schema.
3. Track vehicles across frames using Supervision's tracker adapters.
4. Use virtual line zones for directional counts and polygon zones for occupancy.
5. Calculate flow, queue length, dwell time and density from tracks.
6. Estimate speed only after per-camera geometric calibration (known real-world distances or a homography). Pixel displacement by itself is not km/h.
7. Generate event/metric records and let an LLM summarize them in plain language if required.

Start with vehicle classes, directional counts and occupancy. Add calibrated speed, lane classification and license-plate OCR only after accuracy and legal/privacy requirements are established.

### Retail module

Reuse people detection, tracking and zones for footfall, queue length, occupancy and busy-period trends. Avoid facial identification by default.

### Industrial module

Use model-specific detection/classification/segmentation, configurable safety zones and rules. Alerts about PPE or equipment condition need validated domain-specific datasets and human review for consequential decisions.

---

## 9. Hybrid deployment and synchronization

### Local-first behaviour

- Camera streams remain on the local network.
- Local AI and detection can run without cloud connectivity.
- Event metadata and evidence are stored locally.
- A SQLite outbox records events waiting to sync.
- The sync agent uploads batches over outbound TLS connections.
- The cloud accepts a batch only after validating the node identity and deduplicates by stable event ID.
- Edge nodes retain data according to local retention settings even after successful sync.

### Cloud behaviour

- Receives edge events and optional selected media.
- Stores metadata in PostgreSQL and blobs in S3-compatible storage.
- Publishes jobs/events to NATS JetStream.
- Workers process heavy cloud tasks and webhook deliveries.
- Third-party dashboards consume the REST API, WebSockets, MQTT or webhooks.

### Privacy default

Default to processing raw streams locally. Upload event metadata and selected snapshots only when the deployment policy allows it. Clip upload should be an explicit policy, not the default. Add retention, deletion, access logs and per-source privacy zones before production use.

---

## 10. What to preserve, refactor, add and retire

| Existing file | Action | Concrete migration |
|---|---|---|
| `providers.py` | Refactor | Move provider-specific code behind `ModelGateway`; pilot LiteLLM; retain fallbacks for unsupported capabilities. |
| `media_handlers.py` | Refactor | Split HA camera acquisition from generic image/video frame processing; move generic transforms into core. |
| `memory.py` | Refactor | Rename concept to reusable `ReferenceContext`; separate image loading from provider-specific serialization. |
| `timeline.py` | Refactor | Extract generic event repository/service; retain HA calendar translation. |
| `api.py` | Preserve for HA, add new API | Keep HA timeline endpoints; create standalone FastAPI endpoints separately. |
| `calendar.py` | Preserve | Keep as HA adapter only. |
| `config_flow.py` | Preserve | Keep HA provider configuration; do not reuse HA forms as global platform configuration. |
| `__init__.py` | Thin adapter | Service registration and conversion only; move orchestration to core. |
| `services.yaml` | Preserve | Keep service names and required fields for backwards compatibility. |
| `blueprints/` | Preserve | Continue publishing HA automation blueprints. |
| `tests/` | Expand | Keep all existing tests and add core/adapter/edge/cloud contract tests. |
| `translator.py` | Review | Keep if still used by timeline/domain classification; otherwise isolate or retire after a usage audit. |

Do not delete the current SQLite database or snapshots during the migration. Back up and migrate them, verify record counts and file references, then keep the old data untouched until rollback is no longer needed.

---

## 11. Implementation order — one PR at a time

### Phase 0 — baseline and protection

- Create a migration branch; tag the current working version.
- Run existing tests and record failures/coverage.
- Add a compatibility test for each of the six HA services.
- Add a database backup/export test for `events.db` and snapshots.
- Add a software bill of materials (SBOM) and license inventory.

**Exit gate:** existing tests pass or known failures are documented; baseline fixtures and event snapshots exist.

### Phase 1 — contracts and core extraction

- Add Pydantic contracts for Source, Frame, AnalysisJob, Detection, Track, Event and AnalysisResult.
- Extract provider-independent request validation and response normalization.
- Keep the old HA service handlers calling the new core through an adapter.
- Do not introduce ONNX, NATS or FastAPI yet.

**Exit gate:** the core package imports and runs without importing `homeassistant`; HA service tests remain green.

### Phase 2 — provider gateway

- Create `ModelGateway` interface.
- Add LiteLLM adapter behind a feature flag.
- Run provider parity tests for image messages, multiple images, JSON schema, timeouts, error handling and fallback.
- Compare normalized output against the old provider classes.
- Keep old adapters until each provider's parity is proven.

**Exit gate:** no regression in supported provider behaviour; secrets are absent from logs and response payloads.

### Phase 3 — generic media input

- Define `MediaSource` and `Frame` contracts.
- Separate local files and HA camera entities into adapters.
- Add MediaMTX as an optional deployment service and source adapter.
- Keep FFmpeg frame extraction in a dedicated module with time/size limits.
- Add Frigate MQTT/REST adapter as a separate optional integration.

**Exit gate:** file, HA camera, MediaMTX RTSP and Frigate event inputs all produce the same normalized Frame/Event contracts.

### Phase 4 — computer vision runtime

- Add ONNX Runtime as an optional edge dependency.
- Add RF-DETR model adapter and registry.
- Add Supervision conversion/tracking/zone adapter.
- Add CPU baseline and one hardware-accelerated profile.
- Store detection and track results as typed records.

**Exit gate:** reproducible benchmark clip yields stable detections/tracks and records selected model/runtime/license metadata.

### Phase 5 — storage and migrations

- Introduce SQLAlchemy models and Alembic migrations.
- Support SQLite in local/edge mode and PostgreSQL in cloud mode.
- Add `MediaStore` interface; implement filesystem first, S3 second.
- Write importer for current timeline events and snapshot paths.

**Exit gate:** event counts, timestamps, media links and retention metadata match the source database; rollback is documented.

### Phase 6 — API, events and asynchronous workers

- Add FastAPI REST/WebSocket endpoints.
- Standardize external events with CloudEvents.
- Add NATS JetStream for cloud-side jobs/events.
- Implement retries, idempotency and failed-job handling.
- Add signed webhooks and `/metrics`.

**Exit gate:** duplicate delivery does not create duplicate events; a worker restart does not lose acknowledged jobs; external consumers can use OpenAPI.

### Phase 7 — hybrid edge/cloud

- Add SQLite outbox and outbound HTTPS sync.
- Add node identity, key rotation and revocation.
- Verify offline operation and delayed synchronization.
- Add S3/SeaweedFS deployment profile for cloud media.

**Exit gate:** an edge node can disconnect, continue analyzing, reconnect and sync without losing or duplicating events.

### Phase 8 — Home Assistant compatibility release

- Switch HA services to call the extracted core.
- Keep service names, config flow, calendar and timeline compatibility.
- Publish a HACS test build and test upgrade from an existing installation.

**Exit gate:** existing automations still work and previous timeline history remains accessible.

### Phase 9 — first domain module (traffic)

- Use CVAT to label representative traffic footage.
- Build vehicle detection + ByteTrack + line counting.
- Evaluate with TrackEval and a hand-labelled count benchmark.
- Add calibration before any real-world speed claims.

**Exit gate:** published accuracy results include test footage conditions and known limitations.

---

## 12. Testing and production acceptance criteria

### Core correctness

- Core package imports without Home Assistant, FastAPI, database or GPU runtime installed.
- The same input produces the same normalized output schema across supported providers.
- JSON outputs are schema-validated; malformed output returns a controlled validation error.
- Image/video size, duration, frame count and processing-time limits are enforced.

### Media and edge

- Camera disconnect/reconnect is handled without crashing the worker.
- File, RTSP, MediaMTX and Frigate inputs have contract tests.
- Frame timestamps and source timestamps are not silently mixed.
- Offline edge processing continues and syncs later.

### Vision model quality

- Keep a labelled test set by domain and camera conditions.
- Measure precision/recall for object detection.
- Measure HOTA/IDF1/MOTA or the appropriate task metric for tracking.
- Measure count error for line-crossing tasks.
- Test low light, rain, glare, motion blur, occlusion, different camera angles and scene changes.
- Track model version and confidence threshold in every benchmark output.

### Storage and distributed processing

- SQLite and PostgreSQL repository tests.
- Alembic upgrade/downgrade tests and migration from the existing timeline DB.
- Object-store upload/download/delete and signed-URL expiry tests.
- NATS redelivery, worker crash, duplicate event and dead-letter tests.
- Webhook HMAC verification, replay protection, retry and SSRF validation tests.

### Security

- Tenant isolation on every API query and object-store reference.
- Edge node identity and revocation.
- Secrets encrypted at rest and excluded from logs.
- API rate limits and request-size limits.
- Webhook destination allowlisting and DNS/IP checks.
- Media access authorization on every download.
- Audit events for access to sensitive evidence.

### Suggested quality gates

- New core and adapter code: at least 80% meaningful automated test coverage.
- No unreviewed critical/high dependency vulnerabilities in release builds.
- All dependencies and model weights have recorded versions and licenses.
- All database changes have migrations.
- No production release if HA compatibility or database migration tests fail.

---

## 13. Things not to build yourself (yet)

- Do not build an NVR or camera relay: use Frigate/MediaMTX/go2rtc adapters.
- Do not build object tracking algorithms from scratch: use Supervision/established trackers.
- Do not write one API client per LLM provider if LiteLLM passes compatibility testing.
- Do not build your own auth server: use OIDC/Keycloak or a trusted identity provider when cloud multi-tenancy is needed.
- Do not create a proprietary event envelope: use CloudEvents.
- Do not build your own annotation UI: use CVAT for dataset work.
- Do not build a dashboard: expose APIs, metrics and event protocols.
- Do not use an LLM for exact counts, speed or other deterministic measurements.
- Do not use raw pixel displacement as real-world vehicle speed without camera calibration.
- Do not copy a repository wholesale just because it is popular; use its API/package or extract only clearly licensed, tested components.

---

## 14. Licensing and provenance rules

Before adding any third-party code, model, dataset or container image:

1. Record repository URL, pinned release/commit, SPDX license and source date.
2. Check the license of the code **and** the separate license of model weights/datasets.
3. Preserve copyright, NOTICE and license files as required.
4. Record transitive dependencies in an SBOM.
5. Add a CI license/dependency scan.
6. Review copyleft and vendor-specific terms before commercial distribution.

High-level licensing snapshot from the reviewed project metadata/readmes:

| Project | License signal | Notes |
|---|---|---|
| Frigate | MIT | Preserve notices; brand/trademark is separate. |
| MediaMTX | MIT | Use as a service, not copied source. |
| go2rtc | MIT | Optional alternative media gateway. |
| Supervision | MIT | Suitable as a dependency; pin the version. |
| ONNX Runtime | MIT | Check accelerator/provider dependencies separately. |
| RF-DETR | Mixed by model variant | Apache-2.0 for specified variants; other model lines have separate terms. |
| LiteLLM | MIT outside enterprise path | Enterprise subtree has separate license; inspect distribution. |
| NATS Server | Apache-2.0 | Preserve notices. |
| FastAPI | MIT | Standard API framework. |
| SQLAlchemy/Alembic | MIT | Standard persistence/migration stack. |
| CloudEvents Python SDK | Apache-2.0 | Or implement the small envelope contract without taking SDK dependency. |
| SeaweedFS | Apache-2.0 | Optional service, not a mandatory local dependency. |
| Keycloak | Apache-2.0 | External identity service. |
| OpenTelemetry Python | Apache-2.0 | Instrumentation library. |
| CVAT Community | MIT | Review included assets/dependencies separately. |
| TrackEval | MIT | Evaluation only. |
| PaddleOCR | Apache-2.0 | Review specific model/dataset terms and privacy use. |
| Trackflow | Apache-2.0 repository | Individual model weights/packages may have other licenses. |

This is an engineering screening, not a legal opinion. Recheck the actual pinned release's license before distribution.

---

## 15. Recommended first implementation sprint

Keep the first sprint deliberately small. Do not attempt to integrate every repository at once.

1. Add `vision-contracts` with Source, AnalysisRequest, AnalysisResult, Event and MediaReference.
2. Extract the current provider-independent orchestration into `vision-core` while retaining current HA service handlers.
3. Add a `ModelGateway` interface and a LiteLLM proof-of-compatibility adapter behind a feature flag.
4. Separate generic frame preparation from HA camera retrieval.
5. Add Supervision as an optional vision-worker dependency and implement a single object-detection adapter.
6. Add contract and compatibility tests; do not change the timeline database yet.

**Definition of done:** the new core can analyze a local image without importing Home Assistant, returns the same normalized result shape, and the existing Home Assistant services still pass their compatibility tests.

Only after that milestone should the project introduce FastAPI, PostgreSQL, NATS, MediaMTX and cloud synchronization.

---

## 16. Repository links

- Existing project: https://github.com/nttare0/vision
- Frigate: https://github.com/blakeblackshear/frigate
- MediaMTX: https://github.com/bluenviron/mediamtx
- go2rtc: https://github.com/AlexxIT/go2rtc
- Supervision: https://github.com/roboflow/supervision
- ONNX Runtime: https://github.com/microsoft/onnxruntime
- RF-DETR: https://github.com/roboflow/rf-detr
- LiteLLM: https://github.com/BerriAI/litellm
- NATS Server: https://github.com/nats-io/nats-server
- FastAPI: https://github.com/fastapi/fastapi
- SQLAlchemy: https://github.com/sqlalchemy/sqlalchemy
- Alembic: https://github.com/sqlalchemy/alembic
- CloudEvents specification: https://github.com/cloudevents/spec
- CloudEvents Python SDK: https://github.com/cloudevents/sdk-python
- SeaweedFS: https://github.com/seaweedfs/seaweedfs
- Keycloak: https://github.com/keycloak/keycloak
- OpenTelemetry Python: https://github.com/open-telemetry/opentelemetry-python
- CVAT: https://github.com/cvat-ai/cvat
- TrackEval: https://github.com/JonathonLuiten/TrackEval
- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR
- Trackflow: https://github.com/obendidi/trackflow

