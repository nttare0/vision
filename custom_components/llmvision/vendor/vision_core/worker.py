"""Background analysis worker: jobs in, engine run, events out.

Completes the blueprint's storage/jobs acceptance chain without any
framework: submit a job (idempotent), claim it, run the engine, persist
a normalized event, and retry transient failures with bounded attempts.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import random
import tempfile
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Protocol

from vision_contracts import (
    AnalysisJob,
    AnalysisRequest,
    AnalysisResult,
    Event,
    JobStatus,
    Provenance,
    sniff_media,
)

from .media import MediaError, decode_image
from .media.ffmpeg import FFmpegError, ffmpeg_available, sample_video
from .pipeline import VisionEngine
from .providers.errors import (
    AuthenticationError,
    InvalidResponseError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
    UnsupportedFeatureError,
)
from .providers.protocol import ContentPart
from .storage.repository import EventRepository, JobStore, MediaStorage


def event_from_result(
    request: AnalysisRequest,
    result: AnalysisResult,
    *,
    extra_asset_refs: list[str] | None = None,
) -> Event:
    """Normalize an engine result into the canonical event.

    Deterministic event id: replaying the same request overwrites the same
    row instead of duplicating the event — shared by the worker and the
    edge agent so both produce identical events for identical inputs.
    Detections (the ONNX path's output) ride along on the event;
    ``extra_asset_refs`` adds derived artifacts (e.g. the annotated frame).
    The detector's per-label ``data["counts"]`` become numeric
    ``count.<label>`` metrics, and an explicit numeric
    ``data["metrics"]`` passthrough carries producer flags (V-13
    ``truncated``); any other provider ``data`` stays out of metrics,
    which are numbers only.
    """
    return Event(
        event_id=request.request_id,
        source_id=request.source_id,
        domain=request.domain,
        event_type=request.task,
        summary=result.text or "",
        metrics=count_metrics(result.data),
        asset_refs=list(request.media) + list(extra_asset_refs or []),
        detections=list(result.detections),
        provenance=result.provenance,
    )


def count_metrics(data: dict | None) -> dict[str, float | int]:
    """Extract the detector's per-label counts as numeric metrics.

    Only ``data["counts"]`` is read (copied as ``count.<label>``), plus
    an explicit numeric ``data["metrics"]`` passthrough for producers
    that need first-class flags (V-13's window ``truncated``). Both
    keep the same guards — str keys, int/float values, no bools.
    Arbitrary provider payloads — text, nested objects — never
    enter ``Event.metrics``.
    """
    if not isinstance(data, dict):
        return {}
    metrics: dict[str, float | int] = {}
    for key, value in (data.get("metrics") or {}).items() if isinstance(data.get("metrics"), dict) else []:
        if (
            isinstance(key, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):
            metrics[key] = value
    counts = data.get("counts")
    if not isinstance(counts, dict):
        return metrics
    for label, value in counts.items():
        if (
            isinstance(label, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):
            metrics[f"count.{label}"] = value
    return metrics


logger = logging.getLogger("vision_core.worker")

# Video sampling bounds (roadmap step 4): a clip is sampled at 1 fps and
# only its first minute is ever read — a hard ceiling on worker time and
# memory regardless of upload size. All three are enforced by FFmpeg
# itself (-t / -frames:v) plus the subprocess wall-clock timeout.
VIDEO_SAMPLE_FPS = 1.0
VIDEO_MAX_FRAMES = 64
VIDEO_MAX_DURATION = 64.0  # seconds of input read
VIDEO_MAX_WIDTH = 1280
VIDEO_SAMPLE_TIMEOUT = 60.0  # wall clock for the whole ffmpeg run


def _counts_and_summary(detections: list) -> tuple[dict[str, int], str]:
    """Per-label counts + the one-line event summary (deterministic order)."""
    counts: dict[str, int] = {}
    for det in detections:
        counts[det.label] = counts.get(det.label, 0) + 1
    summary = (
        "no objects detected"
        if not counts
        else "detected: "
        + ", ".join(f"{label} ×{count}" for label, count in sorted(counts.items()))
    )
    return counts, summary


class SupportsDetection(Protocol):
    """What the worker needs from a detector — implemented by vision-detect.

    Kept structural so vision-core does not depend on vision-detect (or
    on ONNX Runtime): any object with ``detect(bytes, frame_id=…)`` and a
    ``model_name`` attribute plugs in. Detectors may additionally
    implement ``annotate(data, detections) -> bytes`` (rendered frame);
    when present the worker stores it as an extra ``asset://`` ref.
    """

    model_name: str

    def detect(self, data: bytes, *, frame_id: str) -> list: ...


def retry_delay_seconds(
    attempt: int,
    *,
    base: float = 1.0,
    cap: float = 30.0,
    jitter: float = 0.1,
    rand: Callable[[], float] = random.random,
) -> float:
    """Exponential backoff with proportional jitter (blueprint: retries).

    ``attempt`` is 1-based; the delay grows base, 2*base, 4*base ... capped
    at ``cap``, with ±``jitter`` fractional spread to avoid thundering herds.
    """
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    if not 0.0 <= jitter <= 1.0:
        raise ValueError("jitter must be within [0, 1]")
    delay = min(cap, base * (2 ** (attempt - 1)))
    spread = delay * jitter
    return max(0.0, delay - spread + 2.0 * spread * rand())


def error_category(exc: Exception) -> str:
    """Map an exception onto the stored ``error_category`` vocabulary."""
    if isinstance(exc, AuthenticationError):
        return "authentication"
    if isinstance(exc, RateLimitError):
        return "rate_limit"
    if isinstance(exc, ProviderTimeoutError):
        return "timeout"
    if isinstance(exc, ServerError):
        return "server"
    if isinstance(exc, InvalidResponseError):
        return "invalid_response"
    if isinstance(exc, UnsupportedFeatureError):
        return "unsupported"
    if isinstance(exc, (MediaError, ValueError, KeyError, TypeError)):
        return "invalid_request"
    if isinstance(exc, ProviderError):
        return "provider"
    return "internal"


class AnalysisWorker:
    """Executes queued analysis jobs against the engine and stores events."""

    def __init__(
        self,
        *,
        engine: VisionEngine,
        jobs: JobStore,
        events: EventRepository,
        media: MediaStorage | None = None,
        detector: SupportsDetection | None = None,
        detector_factory: Callable[[], SupportsDetection] | None = None,
        audit=None,
        max_attempts: int = 3,
        retry_base: float = 1.0,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if retry_base < 0:
            raise ValueError("retry_base must be >= 0")
        self._engine = engine
        self._jobs = jobs
        self._events = events
        self._media = media
        self._detector = detector
        # Video sessions get a FRESH pipeline per job when a factory is
        # provided: one DetectionPipeline/ByteTracker instance per
        # source/session (roadmap step 4) — track ids never leak across
        # clips. Image jobs keep using `detector` unchanged.
        self._detector_factory = detector_factory
        self._audit = audit
        self._max_attempts = max_attempts
        self._retry_base = retry_base

    async def run_retention(self, *, days: int, now: datetime | None = None) -> dict:
        """Prune expired events, terminal jobs, audit rows and media.

        ``days <= 0`` (the default posture) is a no-op — retention is
        opt-in via ``VISION_RETENTION_DAYS``.
        """
        if days <= 0:
            return {}
        from .retention import run_retention

        return await run_retention(
            events=self._events,
            jobs=self._jobs,
            media=self._media,
            audit=self._audit,
            days=days,
            now=now,
        )

    def detector_status(self) -> dict:
        """Local detector configuration for health/diagnostics (no I/O).

        ``enabled`` is False when the worker runs provider-only; when a
        detector is wired, ``model``/``layout``/``model_path`` describe
        it (missing attributes on structural detectors are omitted).
        """
        if self._detector is None:
            return {"enabled": False}
        status: dict = {
            "enabled": True,
            "model": getattr(self._detector, "model_name", None),
        }
        # DetectionPipeline wraps the OnnxDetector; plain detectors are
        # described directly (SupportsDetection is structural).
        inner = getattr(self._detector, "detector", None) or self._detector
        model_path = getattr(inner, "model_path", None)
        layout = getattr(inner, "layout", None)
        if model_path is not None:
            status["model_path"] = str(model_path)
        if layout is not None:
            status["layout"] = layout
        return status

    async def submit(
        self, request: AnalysisRequest, *, idempotency_key: str | None = None
    ) -> AnalysisJob:
        """Enqueue a job for the request; repeat submits return the stored job."""
        job = AnalysisJob(
            source_id=request.source_id,
            task=request.task,
            idempotency_key=idempotency_key or request.request_id,
            payload=request.model_dump(mode="json"),
        )
        return await self._jobs.submit(job)

    async def recover_stale(self, *, stale_after: float) -> int:
        """Recover jobs a crashed worker left RUNNING (crash recovery).

        ``stale_after`` is the age in seconds after which a RUNNING job is
        considered abandoned; jobs at their attempt limit are dead-lettered
        instead of requeued. Returns the number of rows recovered.
        """
        before = datetime.now(timezone.utc) - timedelta(seconds=stale_after)
        return await self._jobs.requeue_stale(
            before, max_attempts=self._max_attempts
        )

    async def run_once(self) -> AnalysisJob | None:
        """Claim and execute one job; None when the queue is empty."""
        job = await self._jobs.claim_next()
        if job is None:
            return None
        return await self._execute(job)

    async def drain(self, *, max_jobs: int = 100) -> list[AnalysisJob]:
        """Execute jobs until the queue is empty (or ``max_jobs`` reached)."""
        done: list[AnalysisJob] = []
        for _ in range(max_jobs):
            job = await self.run_once()
            if job is None:
                break
            done.append(job)
        return done

    async def _execute(self, job: AnalysisJob) -> AnalysisJob:
        try:
            if not job.payload:
                raise ValueError("job has no payload")
            request = AnalysisRequest(**job.payload)
            extra_refs: list[str] = []
            if self._detector is not None and request.task == "detect":
                # Local ONNX path (blueprint P1): no provider call at all.
                result, annotated_ref = await self._run_detection(request)
                if annotated_ref:
                    extra_refs.append(annotated_ref)
            else:
                parts = await self._load_parts(request)
                result = await self._engine.analyze(request, parts)
            event = event_from_result(request, result, extra_asset_refs=extra_refs)
            await self._events.add(event)
            # Link the job to its result so GET /jobs/{id} can point
            # clients at the retrievable event (API contract).
            job.event_id = event.event_id
            job.transition(JobStatus.SUCCEEDED)
        except Exception as exc:  # noqa: BLE001 - normalized into job state
            job.error_category = error_category(exc)
            retryable = (
                exc.retryable
                if isinstance(exc, ProviderError)
                else not isinstance(exc, (MediaError, ValueError, KeyError, TypeError))
            )
            if retryable and job.attempts < self._max_attempts:
                # Exponential backoff with jitter (blueprint: retries) —
                # the worker pauses instead of hammering a sick provider.
                delay = retry_delay_seconds(job.attempts, base=self._retry_base)
                if delay > 0:
                    await asyncio.sleep(delay)
                job.transition(JobStatus.QUEUED)  # release for retry
            else:
                job.transition(JobStatus.FAILED)  # dead-letter
        await self._jobs.update(job)
        return job

    async def _run_detection(
        self, request: AnalysisRequest
    ) -> tuple[AnalysisResult, str | None]:
        """Run the local ONNX detector over the request's first asset.

        No provider call: inference happens on this machine (blueprint P1
        detection path). Requires an ``asset://`` media reference — the
        detector consumes raw bytes, so the VLM content parts are never
        built. When the detector can render annotations, the annotated
        frame is stored too and its ``asset://`` ref is returned alongside
        the result (best-effort: annotation failures never fail the job).
        """
        if not request.media:
            raise ValueError("detection requires at least one media asset")
        uri = request.media[0]
        if not uri.startswith("asset://"):
            raise MediaError(f"unsupported media uri: {uri}")
        if self._media is None:
            raise MediaError("media storage not configured")
        if self._detector is None:
            raise MediaError("detector not configured")
        data = await self._media.get(uri)
        if sniff_media(data).kind == "video":
            return await self._run_video_detection(request, data)
        detections = await asyncio.to_thread(
            self._detector.detect, data, frame_id=request.request_id
        )
        annotated_ref = await self._store_annotation(data, detections)
        counts, summary = _counts_and_summary(detections)
        result = AnalysisResult(
            request_id=request.request_id,
            task=request.task,
            text=summary,
            data={"counts": counts},
            detections=list(detections),
            provenance=Provenance(
                pipeline_version="vision-detect/0.1.0",
                detector="onnx",
                model_provider="onnxruntime",
                model_name=self._detector.model_name,
            ),
        )
        return result, annotated_ref

    async def _run_video_detection(
        self, request: AnalysisRequest, data: bytes
    ) -> tuple[AnalysisResult, str | None]:
        """Sample a clip with FFmpeg and detect on its frames (roadmap step 4).

        Frames are analyzed strictly one after another through ONE
        pipeline instance for this job — a fresh one per job when a
        ``detector_factory`` is configured — so ByteTracker receives
        ordered frames and track ids stay stable within the clip but
        never leak across clips. Every detection carries the frame's
        ``ts`` (seconds from clip start) and a ``frame_id`` that
        references the sampled frame. The frame with the most detections
        is annotated and stored best-effort, like the image path.
        """
        if not ffmpeg_available():
            raise FFmpegError(
                "video analysis requires FFmpeg (ffmpeg and ffprobe) on PATH"
            )
        frames = await asyncio.to_thread(self._sample_video_bytes, data)
        pipeline = (
            self._detector_factory() if self._detector_factory else self._detector
        )
        if pipeline is None:
            raise ValueError("detection requires a detector")
        all_detections: list = []
        best_frame: bytes | None = None
        best_dets: list = []
        best_count = -1
        for i, frame in enumerate(frames):
            frame_id = f"{request.request_id}:f{i:04d}"
            # Sequential by design: each frame fully analyzed before the
            # next one starts — tracker state depends on this ordering.
            dets = await asyncio.to_thread(
                pipeline.detect, frame.data, frame_id=frame_id
            )
            for det in dets:
                det.ts = frame.ts
            all_detections.extend(dets)
            if len(dets) > best_count:
                best_count = len(dets)
                best_frame, best_dets = frame.data, dets
        annotated_ref = None
        if best_frame is not None and best_dets:
            annotated_ref = await self._store_annotation(best_frame, best_dets)
        counts, summary = _counts_and_summary(all_detections)
        result = AnalysisResult(
            request_id=request.request_id,
            task=request.task,
            text=summary,
            data={
                "counts": counts,
                "media_kind": "video",
                "frames_sampled": len(frames),
                "sampling_fps": VIDEO_SAMPLE_FPS,
            },
            detections=all_detections,
            provenance=Provenance(
                pipeline_version="vision-detect/0.1.0",
                detector="onnx",
                model_provider="onnxruntime",
                model_name=pipeline.model_name,
            ),
        )
        return result, annotated_ref

    @staticmethod
    def _sample_video_bytes(data: bytes) -> list:
        """Private temp file → bounded FFmpeg sampling → ordered frames.

        The clip is written to a 0600 ``mkstemp`` file (never a
        predictable path) and always deleted, even when sampling fails.
        """
        fd, path = tempfile.mkstemp(suffix=".mp4", prefix="vision-clip-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            return sample_video(
                path,
                fps=VIDEO_SAMPLE_FPS,
                max_frames=VIDEO_MAX_FRAMES,
                max_duration=VIDEO_MAX_DURATION,
                max_width=VIDEO_MAX_WIDTH,
                timeout=VIDEO_SAMPLE_TIMEOUT,
            )
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    async def _store_annotation(self, data: bytes, detections: list) -> str | None:
        """Render + store the annotated frame; None when unsupported/failed."""
        annotate = getattr(self._detector, "annotate", None)
        if annotate is None or self._media is None:
            return None
        try:
            rendered = await asyncio.to_thread(annotate, data, detections)
            ref = f"asset://annotated/{hashlib.sha256(rendered).hexdigest()}.png"
            await self._media.put(ref, rendered)
            return ref
        except Exception:  # noqa: BLE001 - decoration must not fail the job
            logger.warning("annotation failed", exc_info=True)
            return None

    async def _load_parts(self, request: AnalysisRequest) -> list[ContentPart]:
        parts: list[ContentPart] = []
        if request.prompt:
            parts.append(ContentPart.from_text(request.prompt))
        for uri in request.media:
            if not uri.startswith("asset://"):
                raise MediaError(f"unsupported media uri: {uri}")
            if self._media is None:
                raise MediaError("media storage not configured")
            raw = await self._media.get(uri)
            if sniff_media(raw).kind == "video":
                # Never pretend a clip is a still: the VLM path has no
                # frame sampler (roadmap step 4 keeps video = detect).
                raise MediaError("video media is only supported for task=detect")
            decoded = decode_image(raw)
            parts.append(
                ContentPart.from_image_b64(
                    decoded.to_b64(), mime_type=decoded.content_type
                )
            )
        return parts

