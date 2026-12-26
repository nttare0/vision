"""Composition root: wire the platform from environment variables.

One image, three roles (blueprint §9.3 local-only deployment):

- ``python -m vision_api serve``  → the FastAPI application (uvicorn)
- ``python -m vision_api worker`` → the analysis worker loop
- ``python -m vision_api rtsp``   → sample an RTSP stream and print
  timestamped detections as JSON lines (one line per frame, in order)

Both roles share one data directory (SQLite + media) via the same stores;
cross-process access is coordinated by SQLite's own locking and the
worker's atomic ``claim_next``.

Environment:

- ``VISION_API_TOKEN``      required for ``serve`` — no unauthenticated start
- ``VISION_DATA_DIR``       default ``./data``
- ``VISION_PROVIDER``       ``mock`` (default) | ``openai`` | ``anthropic``
- ``VISION_API_KEY``        provider key (not needed for ``mock``)
- ``VISION_MODEL``          default per provider
- ``VISION_BASE_URL``       OpenAI-compatible endpoint override
- ``VISION_RATE_LIMIT``     requests/window; empty/0 disables (default 120)
- ``VISION_RATE_WINDOW``    window seconds (default 60)
- ``VISION_TRUST_PROXY``    ``1``/``true`` → rate-limit key from the first
                            ``X-Forwarded-For`` hop (set only behind a
                            reverse proxy you control)
- ``VISION_WEBHOOK_URL``    one URL, or a comma-separated list to fan out
                            (each destination gets its own outbox row and
                            delivery state)
- ``VISION_WEBHOOK_SECRET`` HMAC-SHA256 secret for ``X-Vision-Signature``
                            (per-destination override:
                            ``VISION_WEBHOOK_SECRETS`` JSON map)
- ``VISION_EVENT_STREAM``   ``0``/``false`` disables the
                            ``/api/v1/events/stream`` SSE push path
- ``VISION_METRICS``        ``0``/``false`` disables ``GET /metrics``
                            (Prometheus exposition, bearer auth)
- ``VISION_WORKER_POLL``    idle poll seconds (default 0.5)
- ``VISION_WORKER_STALE_AFTER``  seconds before a RUNNING job is treated
                            as crashed and recovered (default 300)
- ``VISION_DETECTION_MODEL``   local ``.onnx`` file — enables the ONNX
                            detection path (requires vision-detect)
- ``VISION_DETECTION_LAYOUT``  ``yolo`` (default) | ``detr``
- ``VISION_DETECTION_LABELS``  comma-separated class names
- ``VISION_DETECTION_INPUT_SIZE``  e.g. ``320`` (from the model if unset)
- ``VISION_DETECTION_CONF``    confidence threshold (default 0.35)
- ``VISION_DETECTION_NMS``     ``per-class`` (default) | ``agnostic`` —
                            agnostic collapses cross-class duplicates from
                            multi-label heads (recommended for the bundled
                            ``tiny-trained`` model; see docs/evaluation.md)
- ``VISION_MEDIA_MAX_DURATION_SECONDS``  video upload duration cap
                            (default 300; video uploads also require
                            FFmpeg on PATH)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Mapping

from vision_core import AnalysisWorker, VisionEngine
from vision_core.providers import (
    AnthropicAdapter,
    MockProvider,
    OpenAIAdapter,
    ProviderRouter,
)
from vision_core.storage import (
    EventRepository,
    LocalMediaStorage,
    SqliteAuditRepository,
    SqliteEventRepository,
    SqliteJobStore,
)

__all__ = [
    "build_app_from_env",
    "build_worker_from_env",
    "main",
    "worker_loop",
]

logger = logging.getLogger("vision_api.runtime")

_DEFAULT_MODELS = {"mock": "mock-1", "openai": "gpt-4o-mini", "anthropic": "claude-haiku-4-5"}


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def _data_dir(env: Mapping[str, str]) -> Path:
    directory = Path(env.get("VISION_DATA_DIR", "./data"))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _build_engine(env: Mapping[str, str]) -> VisionEngine:
    provider = env.get("VISION_PROVIDER", "mock").strip().lower()
    model = env.get("VISION_MODEL") or _DEFAULT_MODELS.get(provider, "mock-1")
    adapter: MockProvider | OpenAIAdapter | AnthropicAdapter
    kwargs: dict[str, Any] = {}
    if env.get("VISION_BASE_URL"):
        kwargs["base_url"] = env["VISION_BASE_URL"]
    if provider == "mock":
        adapter = MockProvider()
    elif provider == "openai":
        adapter = OpenAIAdapter(
            api_key=env.get("VISION_API_KEY", ""),
            model=model,
            **kwargs,
        )
    elif provider == "anthropic":
        adapter = AnthropicAdapter(
            api_key=env.get("VISION_API_KEY", ""),
            model=model,
        )
    else:
        raise ValueError(
            f"unknown VISION_PROVIDER {provider!r} (expected mock|openai|anthropic)"
        )
    return VisionEngine(ProviderRouter(adapter), default_model=model)


def _webhook_urls(env: Mapping[str, str]) -> list[str]:
    """``VISION_WEBHOOK_URL`` → one or many destinations (V-18).

    Comma- (or whitespace-) separated lists fan out one POST per
    destination; each keeps its own outbox row, retries and dead-letter
    status, so a slow or dead endpoint cannot delay the others.
    """
    raw = env.get("VISION_WEBHOOK_URL") or ""
    parts = raw.replace(",", " ").split()
    urls: list[str] = []
    for part in parts:
        if part and part not in urls:
            urls.append(part)
    return urls


def _webhook_secrets(env: Mapping[str, str]) -> dict[str, str]:
    """``VISION_WEBHOOK_SECRETS`` JSON map of destination → HMAC secret.

    Lets one platform sign per receiver (rotate one integration without
    touching the others). Malformed JSON raises at startup rather than
    silently delivering unsigned — a receiver that verifies signatures
    would otherwise reject everything with no clue why.
    """
    raw = (env.get("VISION_WEBHOOK_SECRETS") or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:  # pragma: no cover - operator error
        raise ValueError(
            "VISION_WEBHOOK_SECRETS must be a JSON object mapping "
            "webhook URL to secret"
        ) from exc
    if not isinstance(parsed, dict):
        raise ValueError("VISION_WEBHOOK_SECRETS must be a JSON object")
    return {
        str(url): str(secret)
        for url, secret in parsed.items()
        if str(secret).strip()
    }


def _build_stores(env: Mapping[str, str]):
    directory = _data_dir(env)
    jobs = SqliteJobStore(directory / "jobs.db")
    events: EventRepository = SqliteEventRepository(directory / "events.db")
    # Webhook notifications (V-07): one wrapper covers every emission
    # path — worker jobs, camera windows, rule events, edge ingest —
    # because both build_worker_from_env and build_app_from_env get
    # their repositories from here. Persist-first, then bounded
    # best-effort POST; unset URL = no wrapper, zero overhead.
    webhook_urls = _webhook_urls(env)
    if webhook_urls:
        from vision_core.notify import NotifyingEventRepository, WebhookNotifier
        from vision_core.storage import SqliteWebhookOutbox

        events = NotifyingEventRepository(
            events,
            WebhookNotifier(
                webhook_urls,
                min_severity=(
                    env.get("VISION_WEBHOOK_MIN_SEVERITY") or "warning"
                ).strip(),
                timeout=float(env.get("VISION_WEBHOOK_TIMEOUT") or 5),
                # Durable outbox (V-16): retries with backoff,
                # dead-letter status and restart resume.
                outbox=SqliteWebhookOutbox(directory / "events.db"),
                # Signing (V-18): HMAC-SHA256 per destination, so a
                # receiver can prove the payload came from this platform.
                secret=(env.get("VISION_WEBHOOK_SECRET") or "").strip() or None,
                secrets=_webhook_secrets(env),
            ),
        )
    audit = SqliteAuditRepository(directory / "audit.db")
    media = LocalMediaStorage(directory / "media")
    return jobs, events, audit, media


def _nms_agnostic(env: Mapping[str, str]) -> bool:
    """``VISION_DETECTION_NMS`` → class-agnostic NMS flag (V-20).

    ``per-class`` (default) matches every YOLO export's convention.
    ``agnostic`` keeps only the best label per box, which is what a
    multi-label head (independent sigmoids, e.g. ``tiny-trained``)
    needs to avoid counting the same object once per class. A typo
    raises at startup instead of silently decoding the wrong way.
    """
    raw = (env.get("VISION_DETECTION_NMS") or "per-class").strip().lower()
    if raw in {"per-class", "per_class", "class"}:
        return False
    if raw in {"agnostic", "class-agnostic", "class_agnostic"}:
        return True
    raise ValueError(
        f"unknown VISION_DETECTION_NMS {raw!r} (expected per-class|agnostic)"
    )


def _build_detector(env: Mapping[str, str]):
    """Optional ONNX detection pipeline (None unless configured).

    ``VISION_DETECTION_MODEL`` points at a local ``.onnx`` file; the
    vision-detect package (onnxruntime + scipy) must be installed when
    it is set. Everything else has sensible defaults.
    """
    model = (env.get("VISION_DETECTION_MODEL") or "").strip()
    if not model:
        return None
    try:
        from vision_detect import ByteTracker, DetectionPipeline, OnnxDetector
    except ImportError as exc:
        raise RuntimeError(
            "VISION_DETECTION_MODEL is set but vision-detect is not installed "
            "(pip install -e packages/vision-detect)"
        ) from exc
    labels_raw = (env.get("VISION_DETECTION_LABELS") or "").strip()
    labels = [part.strip() for part in labels_raw.split(",") if part.strip()] or None
    size_raw = (env.get("VISION_DETECTION_INPUT_SIZE") or "").strip()
    detector = OnnxDetector(
        model,
        layout=(env.get("VISION_DETECTION_LAYOUT") or "yolo").strip(),
        labels=labels,
        input_size=int(size_raw) if size_raw else None,
        conf_threshold=float(env.get("VISION_DETECTION_CONF") or 0.35),
        nms_class_agnostic=_nms_agnostic(env),
    )
    pipeline = DetectionPipeline(detector, tracker=ByteTracker())
    # Startup check (roadmap step 2): open the model now and confirm the
    # input/output shape — a missing mount or bad export fails at boot
    # with a clear error instead of at the first detection job.
    summary = pipeline.verify()
    logger.info("detection model ready: %s", summary)
    return pipeline


def build_worker_from_env(env: Mapping[str, str] | None = None) -> AnalysisWorker:
    """Wire the analysis worker (shared data directory with the API)."""
    resolved = _env(env)
    jobs, events, audit, media = _build_stores(resolved)
    detector = _build_detector(resolved)
    # Video jobs get one fresh pipeline (and ByteTracker) per clip when
    # a model is configured: track ids stay session-scoped (step 4). The
    # shared base pipeline that serves image jobs is kept tracker-less so
    # independent image jobs can never inherit each other's tracker state
    # (blueprint V-02, gap M4 in docs/camera-to-event-pipeline.md).
    factory = None
    worker_detector = detector
    if detector is not None:
        from vision_detect import ByteTracker, DetectionPipeline

        def factory(detector=detector):
            return DetectionPipeline(detector.detector, tracker=ByteTracker())

        worker_detector = DetectionPipeline(detector.detector)

    return AnalysisWorker(
        engine=_build_engine(resolved),
        jobs=jobs,
        events=events,
        media=media,
        detector=worker_detector,
        detector_factory=factory,
        audit=audit,
    )


def build_app_from_env(env: Mapping[str, str] | None = None):
    """Wire the FastAPI application; refuses to start without a token."""
    from .app import create_app  # local import keeps worker-only setups light
    from .auth import parse_tokens

    resolved = _env(env)
    # VISION_API_TOKEN (single admin) + VISION_API_TOKENS (JSON roles);
    # raises when neither is configured.
    tokens = parse_tokens(resolved)
    jobs, events, audit, media = _build_stores(resolved)

    # Live event push (V-18): wrap the repository so every persisting
    # path in this process (camera windows, rule events, edge ingest,
    # analysis jobs via the worker) also feeds `/api/v1/events/stream`.
    # Persist-first order is preserved: the hub publishes only after
    # the inner repository (and the webhook outbox) accepted the event.
    stream_enabled = (
        resolved.get("VISION_EVENT_STREAM", "1").strip().lower()
        not in {"0", "false", "no", "off"}
    )
    stream_hub = None
    if stream_enabled:
        from .stream import EventStreamHub, StreamingEventRepository

        stream_hub = EventStreamHub()
        events = StreamingEventRepository(events, stream_hub)

    rate_raw = resolved.get("VISION_RATE_LIMIT", "120")
    rate_limit = int(rate_raw) if rate_raw.strip() not in ("", "0") else None
    rate_window = float(resolved.get("VISION_RATE_WINDOW", "60") or 60)
    trust_proxy = (
        resolved.get("VISION_TRUST_PROXY", "").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    media_max_bytes = int(
        resolved.get("VISION_MEDIA_MAX_BYTES") or 20 * 1024 * 1024
    )
    media_max_total_bytes = int(
        resolved.get("VISION_MEDIA_MAX_TOTAL_BYTES") or 512 * 1024 * 1024
    )
    media_max_duration_seconds = int(
        resolved.get("VISION_MEDIA_MAX_DURATION_SECONDS") or 300
    )

    # Camera registry + lifecycle (V-03). When a detection model is
    # configured, each camera session gets its OWN pipeline (fresh
    # ByteTracker) from the factory — trackers are never shared between
    # cameras. Without a model the manager runs in health-only mode.
    from vision_core.cameras import CameraManager
    from vision_core.storage import SqliteCameraRepository, SqliteRuleRepository

    cameras_repo = SqliteCameraRepository(_data_dir(resolved) / "cameras.db")
    # Rules (V-06): same database as the camera registry — a rule always
    # belongs to a camera row in this deployment.
    rule_repo = SqliteRuleRepository(_data_dir(resolved) / "cameras.db")
    detector = _build_detector(resolved)
    detect_factory = None
    if detector is not None:
        from vision_detect import ByteTracker, DetectionPipeline

        def detect_factory(detector=detector):
            return DetectionPipeline(detector.detector, tracker=ByteTracker())

    # Event emission (V-04): detections are aggregated per wall-clock
    # window into canonical events; VISION_CAMERA_EVENT_INTERVAL=0 off.
    event_interval = float(resolved.get("VISION_CAMERA_EVENT_INTERVAL") or 60)
    cameras = CameraManager(
        cameras_repo,
        detect_factory=detect_factory,
        events=events,
        media=media,
        event_interval=event_interval,
        rule_repo=rule_repo,
    )

    return create_app(
        worker=build_worker_from_env(resolved),
        jobs=jobs,
        events=events,
        tokens=tokens,
        audit=audit,
        rate_limit=rate_limit,
        rate_window=rate_window,
        trust_proxy=trust_proxy,
        media=media,
        media_max_bytes=media_max_bytes,
        media_max_total_bytes=media_max_total_bytes,
        media_max_duration_seconds=media_max_duration_seconds,
        cameras=cameras,
        stream_hub=stream_hub,
        metrics_enabled=(
            resolved.get("VISION_METRICS", "1").strip().lower()
            not in {"0", "false", "no", "off"}
        ),
    )


async def worker_loop(
    worker: AnalysisWorker,
    *,
    poll_interval: float = 0.5,
    stop: asyncio.Event | None = None,
    max_iterations: int | None = None,
    stale_after: float = 300.0,
    sweep_interval: float = 60.0,
    retention_days: int = 0,
    retention_interval: float = 24 * 3600.0,
) -> int:
    """Run jobs until stopped; returns how many were executed.

    Periodically recovers jobs a crashed worker left RUNNING: rows older
    than ``stale_after`` seconds are requeued (or dead-lettered once their
    attempts are spent). The first sweep runs on the first iteration.
    With ``retention_days > 0`` the same sweep cadence also prunes
    expired events/jobs/audit/media (at most once per
    ``retention_interval``; first due immediately).
    """
    processed = 0
    iterations = 0
    last_sweep = float("-inf")
    last_retention = float("-inf")
    while stop is None or not stop.is_set():
        if time.monotonic() - last_sweep >= sweep_interval:
            await worker.recover_stale(stale_after=stale_after)
            last_sweep = time.monotonic()
            if retention_days > 0 and (
                time.monotonic() - last_retention >= retention_interval
            ):
                await worker.run_retention(days=retention_days)
                last_retention = time.monotonic()
        job = await worker.run_once()
        if job is not None:
            processed += 1
        iterations += 1
        if max_iterations is not None and iterations >= max_iterations:
            break
        if job is None:
            await asyncio.sleep(poll_interval)
    return processed


async def run_rtsp(
    url: str,
    *,
    fps: float = 1.0,
    max_frames: int = 60,
    source_id: str = "rtsp",
    transport: str = "tcp",
) -> int:
    """Sample an RTSP stream and print timestamped detections as JSON lines.

    One line per analyzed frame, in order — each carries the frame
    index, its ``ts`` (seconds from session start) and the detections
    with track ids from this source's persistent pipeline session.
    Requires ``VISION_DETECTION_MODEL`` (the same detector env as the
    worker role). Returns the number of frames analyzed.
    """
    pipeline = _build_detector(_env(None))
    if pipeline is None:
        raise RuntimeError("rtsp role requires VISION_DETECTION_MODEL to be set")
    from vision_core.sources import RTSPSource, SourceSession

    source = RTSPSource(url, fps=fps, transport=transport)

    def _emit(frame, detections) -> None:
        print(
            json.dumps(
                {
                    "source": source_id,
                    "frame": frame.index,
                    "ts": round(frame.ts, 3),
                    "detections": [d.model_dump() for d in detections],
                }
            ),
            flush=True,
        )

    session = SourceSession(
        source_id=source_id, detect=pipeline.detect, on_frame=_emit
    )
    try:
        summary = await session.run(source.frames(), max_frames=max_frames)
    finally:
        await source.close()
    logger.info(
        "rtsp session done: %s frames, %s detections (%s)",
        summary.frames,
        summary.detections,
        summary.stopped,
    )
    return summary.frames


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vision_api")
    parser.add_argument(
        "role",
        choices=("serve", "worker", "rtsp"),
        help="HTTP API, analysis worker, or RTSP sampling",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--url", default="", help="rtsp:// URL (role=rtsp)")
    parser.add_argument(
        "--fps", type=float, default=1.0, help="sampling rate (role=rtsp)"
    )
    parser.add_argument(
        "--max-frames", type=int, default=60, help="stop after N frames (role=rtsp)"
    )
    parser.add_argument(
        "--source-id", default="rtsp", help="source identity in output (role=rtsp)"
    )
    args = parser.parse_args(argv)

    if args.role == "serve":
        import uvicorn

        uvicorn.run(build_app_from_env(), host=args.host, port=args.port)
        return

    if args.role == "rtsp":
        if not args.url:
            parser.error("--url is required for role=rtsp")
        asyncio.run(
            run_rtsp(
                args.url,
                fps=args.fps,
                max_frames=args.max_frames,
                source_id=args.source_id,
            )
        )
        return

    worker = build_worker_from_env()
    poll = float(os.environ.get("VISION_WORKER_POLL", "0.5") or 0.5)
    stale_after = float(os.environ.get("VISION_WORKER_STALE_AFTER", "300") or 300)
    retention_days = int(os.environ.get("VISION_RETENTION_DAYS", "0") or 0)
    asyncio.run(
        worker_loop(
            worker,
            poll_interval=poll,
            stale_after=stale_after,
            retention_days=retention_days,
        )
    )


if __name__ == "__main__":  # pragma: no cover
    main()
