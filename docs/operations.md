# Operations guide

Install, run, upgrade, back up and troubleshoot the Vision platform
(local-only mode, blueprint §9.3). The architecture and API live in
[`vision-platform-technical-blueprint.md`](vision-platform-technical-blueprint.md).

## Install

### Docker Compose (recommended)

```bash
cp deploy/env.example .env          # set VISION_API_TOKEN at minimum
docker compose -f deploy/docker-compose.local.yml up --build
```

Service ownership (V-11): the **api** service owns registered camera
sessions (CameraManager + ONNX inference when `VISION_DETECTION_MODEL`
is set); the **worker** service only executes analysis jobs. Each
camera session has exactly one owner process — never run both roles
against the same data directory with cameras enabled.

- **api** — FastAPI on `http://localhost:8000` (OpenAPI at `/docs`)
- **worker** — analysis worker sharing the same data volume

### From source (Python ≥ 3.11)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-runtime.txt
pip install --no-deps ./packages/vision-contracts \
                      ./packages/vision-core \
                      ./packages/vision-api
export VISION_API_TOKEN=change-me
python -m vision_api serve &        # HTTP API on :8000
python -m vision_api worker         # analysis worker
python -m vision_api rtsp --url rtsp://cam/stream --max-frames 60  # RTSP sampling → JSON lines
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `VISION_API_TOKEN` | *(required for serve)* | Bearer token for every API route (acts as `admin`) |
| `VISION_API_TOKENS` | — | JSON list of `{"token","role","name"}` — scoped tokens (`reader`/`writer`/`admin`) |
| `VISION_DATA_DIR` | `./data` | SQLite databases + media (compose: `/data`) |
| `VISION_PROVIDER` | `mock` | `mock` \| `openai` \| `anthropic` |
| `VISION_API_KEY` | — | Provider key (ignored by `mock`) |
| `VISION_MODEL` | per provider | Model name override |
| `VISION_BASE_URL` | provider default | OpenAI-compatible endpoint override |
| `VISION_RATE_LIMIT` | `120` | Requests per window; `0` disables |
| `VISION_RATE_WINDOW` | `60` | Window seconds |
| `VISION_WORKER_POLL` | `0.5` | Idle worker poll interval (seconds) |
| `VISION_RETENTION_DAYS` | `0` (off) | Days to keep events, terminal jobs, audit rows and unreferenced media; the worker sweeps daily when set |
| `VISION_DETECTION_MODEL` | — | Local `.onnx` model path; unset = explicit health-only camera mode. Both Compose images include `vision-detect` (V-11); the API process runs inference for registered cameras |
| `VISION_DETECTION_LAYOUT` | `yolo` | Output head: `yolo` \| `detr` (RF-DETR) |
| `VISION_DETECTION_LABELS` | COCO-80 | Comma-separated class names in model order |
| `VISION_DETECTION_INPUT_SIZE` | from model | Override when the model's input shape is dynamic |
| `VISION_DETECTION_CONF` | `0.35` | Confidence threshold (0..1) |
| `VISION_MEDIA_MAX_DURATION_SECONDS` | `300` | Duration cap for video uploads (video also requires FFmpeg on PATH) |

**Video path (FFmpeg):** video uploads and the `rtsp` role need
`ffmpeg` and `ffprobe` on PATH — the Docker images install FFmpeg in
the base image; on bare metal install your distro's `ffmpeg` package.
`python -m vision_api rtsp --url rtsp://…` (with
`VISION_DETECTION_MODEL` set) samples a camera at 1 fps and prints one
JSON line per analyzed frame — frame index, `ts` and detections with
track ids from that source's persistent tracker session.

## Health and monitoring

```bash
curl http://localhost:8000/api/v1/health
```

- `status: ok | degraded`, per-component results (`events`, `jobs`), queue depth
- Unauthenticated on purpose — safe for probes, leaks no configuration
- Audit trail: `GET /api/v1/audit` (bearer auth, `?action=` filter)

## Backup and restore

SQLite stores expose consistent online backups (safe while running):

```python
from vision_core.storage import SqliteEventRepository
store = SqliteEventRepository("data/events.db")
store.backup_to("backups/events-2026-12-14.db")
```

- Compose users can snapshot the `vision-data` volume the same way
- Restore: `store.restore_from("backups/events-…​.db")` (atomic, rebinds the
  live connection); recovery is covered by the test suite
  (`tests/test_vision_ops.py`)

## Upgrade

1. **Back up** the data directory (above) — upgrades never skip this step
2. Pull the new version / rebuild the image
3. `docker compose -f deploy/docker-compose.local.yml up --build`
4. Verify: `GET /api/v1/health` returns `ok`, `GET /api/v1/audit` still
   readable (schema migrations run automatically on startup)

## Troubleshooting

| Symptom | Check |
|---|---|
| API exits at startup | `VISION_API_TOKEN` set? (it refuses unauthenticated starts) |
| `401 unauthorized` | Bearer token mismatch; rejections are in `/api/v1/audit` |
| `429 rate limit exceeded` | `Retry-After` header; raise `VISION_RATE_LIMIT` |
| Jobs stay `queued` | Worker running? Same `VISION_DATA_DIR`? Health shows queue depth |
| `health: degraded` | Component `detail` field; usually a locked/corrupt DB → restore from backup |
| Provider errors | Worker logs categorize them (`authentication`, `rate_limit`, …); dead-lettered jobs show `error_category` on `GET /api/v1/analysis-jobs/{id}` |

## Security notes

- Never commit `.env`; the compose file fails fast without `VISION_API_TOKEN`
- Health output contains no credentials, config or media
- Rate limiting is per client IP and in-memory (single process); no
  Redis-backed limiter ships — that remains a platform-scale option
