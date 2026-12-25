<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./logos/dark_logo@2x.png">
    <img alt="Vision — LLM Vision logo" src="./logos/logo@2x.png" width="512">
  </picture>
</p>

<p align="center">
  <b>Multifunction vision platform.</b><br>
  Analyze cameras, video clips, live streams and sensor data with AI vision models — from Home Assistant to a headless API and edge agent.
</p>

<p align="center">
  <a href="https://github.com/nttare0/vision/actions/workflows/tests.yaml"><img src="https://github.com/nttare0/vision/actions/workflows/tests.yaml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/nttare0/vision/actions/workflows/validate.yaml"><img src="https://github.com/nttare0/vision/actions/workflows/validate.yaml/badge.svg" alt="Validate"></a>
  <img alt="Version" src="https://img.shields.io/badge/version-1.8.0-blue">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-green.svg"></a>
</p>

---

## About

**Vision** (LLM Vision) is a multifunction vision platform that sends images, video frames, live stream snapshots and sensor data to large language / vision-language models and returns descriptions, answers and structured JSON. It ships as a Home Assistant custom integration, a headless API with an analysis worker, an offline edge agent, and domain modules for traffic, retail and industrial analytics — so your automations and applications can react to *what is actually happening*.

It is the engine behind use cases like:

- 📷 "Describe what the camera sees" notifications
- 🎥 Summaries of motion clips and recorded events
- ❓ Natural-language questions about sensor/entity data
- 📅 A timeline of analyzed events, exposed as a calendar

## Features

- **Twelve services** — image, video, stream and data analysis; timeline event create/query; proactive TTS announcements; license-plate reading and history with explicit delete/clear/export
- **Many providers** — OpenAI, Azure OpenAI, Anthropic, Google Gemini, Groq, Mistral, Ollama, LocalAI, AWS Bedrock and custom OpenAI-compatible endpoints, with fallback provider support
- **Reference context** — supply reference images and descriptions so the model keeps context across calls
- **Timeline & calendar** — store events with snapshots, query them, and view them as a Home Assistant calendar
- **Structured output** — request schema-validated JSON from capable models
- **Fully UI-configured** — no YAML required (config flow)
- **Platform packages** — headless API and analysis worker, an offline edge agent, and traffic, retail and industrial analysis modules on one event schema, with LLM-assisted shelf and equipment audits; bounded FFmpeg video sampling and RTSP frame streaming with per-source tracking

## Installation

### HACS (recommended)

1. HACS → Integrations → ⋮ → **Custom repositories**
2. Repository: `https://github.com/nttare0/vision`, category **Integration**
3. Install **LLM Vision**, restart Home Assistant

### Manual

Copy `custom_components/llmvision/` into your Home Assistant `config/custom_components/` directory and restart.

### Install modes

The integration carries its own copy of Vision Core
(`custom_components/llmvision/vendor/`), so a normal HACS or manual
install always runs **core-first** — no extra packages to install. If a
separately installed `vision-core` is present it takes precedence, and
only when neither copy can be imported does the integration log a
warning and fall back to **legacy-only** mode (every service keeps
working through the original provider stack). The active mode is
reported in the Home Assistant log at startup.

## Services

| Service | Purpose |
|---|---|
| `llmvision.image_analyzer` | Analyze an image or camera snapshot |
| `llmvision.video_analyzer` | Analyze a video file (frame sampling) |
| `llmvision.stream_analyzer` | Analyze a live stream window |
| `llmvision.data_analyzer` | Answer questions about sensor / entity data |
| `llmvision.create_event` | Write an event into the timeline |
| `llmvision.get_events` | Read timeline events back |
| `llmvision.announce` | Analyze a camera and speak the result via TTS |
| `llmvision.plate_analyzer` | Read a license plate from a camera and remember it |
| `llmvision.get_plate_history` | List remembered license plates |
| `llmvision.plate_delete` | Remove one remembered plate |
| `llmvision.plate_clear` | Wipe the whole plate registry (works while history is disabled) |
| `llmvision.plate_export` | Export all remembered plates as JSON |

Full input schemas: [`custom_components/llmvision/services.yaml`](custom_components/llmvision/services.yaml).

## Quick example

```yaml
service: llmvision.image_analyzer
data:
  provider: openai
  model: gpt-4o-mini
  message: "Describe what this person is doing."
  image_entity: camera.front_door
```

## Configuration

Add the integration via **Settings → Devices & Services → Add Integration → LLM Vision**, choose your provider, and enter your API key. Each provider supports its own default model, temperature and related options; a fallback provider can be configured for outages.

## Compatibility

| Component | Supported |
|---|---|
| Home Assistant | 2024.3 and 2025.11 (both exercised by the test suite) |
| Python | 3.11, plus 3.13 in CI |
| Install | HACS custom repository or manual copy |
| Headless platform | API v1 (`vision-api`), see [API docs](docs/api.md) |
| Providers | List above; local (Ollama/LocalAI/Open WebUI) and cloud |

## Development & testing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-test.txt
pytest tests/ -v
```

See [`README_TESTING.md`](README_TESTING.md) for the full testing guide.

## Project documentation

- 📖 [中文文档 (README.zh-CN)](README.zh-CN.md)
- 🗺️ [项目导读 (PROJECT_GUIDE.zh-CN)](PROJECT_GUIDE.zh-CN.md)
- 🧪 [Testing guide](README_TESTING.md)
- 🏗️ [`docs/`](docs/) — platform technical blueprint & open-source tooling research
- ⚙️ [Operations guide](docs/operations.md) — install, run, upgrade, back up & troubleshoot
- 📘 [Architecture](docs/architecture.md) · [Event schema](docs/event-schema.md) · [Camera-to-event pipeline](docs/camera-to-event-pipeline.md) · [API](docs/api.md) · [Security](docs/security.md)
- 📊 [Model evaluation](docs/evaluation.md) — representative set, pinned checksums, per-condition metrics
- 🔌 [Integrations](docs/integrations.md) — webhooks (signed, fan-out), SSE stream, REST recipes, HA/MQTT bridges

## License & attribution

Licensed under the [Apache License 2.0](LICENSE).
