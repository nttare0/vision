"""FastAPI platform API — the versioned HTTP surface of the vision platform.

Implements the core of blueprint §8 (API design):

- ``POST /api/v1/analysis-jobs`` → ``202 Accepted`` + job ID, with optional
  ``Idempotency-Key`` header (repeat submits return the stored job)
- ``GET  /api/v1/analysis-jobs/{job_id}`` → job status/result
- ``GET  /api/v1/events`` → event search with filters and cursor pagination
- ``GET  /api/v1/events/stream`` → Server-Sent Events push (V-18)
- ``GET  /api/v1/events/{event_id}`` → single event
- ``POST /api/v1/events`` → edge sync ingest, idempotent by event ID
- ``GET  /api/v1/analysis-jobs`` → list jobs (optional status filter)
- ``POST /api/v1/media`` → upload image or video bytes → scoped ``asset://`` ref
- ``GET  /api/v1/media?uri=…`` → fetch a stored asset (auth required)
- ``GET  /api/v1/health`` → probe-safe component status and queue depth
- ``GET  /api/v1/audit`` → audit trail (rejections and submissions)
- ``/api/v1/cameras`` → registry CRUD + ``start``/``stop`` lifecycle (V-03)
- ``/api/v1/rules`` → configurable zone/line rules CRUD (V-06)

Data routes require a bearer token with a sufficient role (RBAC v1:
``reader``/``writer``/``admin``); ``/health`` (probes), ``/docs`` and
``/openapi.json`` are open. Rejected requests are audited. A fixed-window
rate limiter guards data routes (health probes exempt).

Deliberately deferred (blueprint Phase 4 remainder): tenant isolation,
OIDC / external identity, per-token quotas, metrics, and a WebSocket
transport (live push ships as SSE instead). Webhook notifications
shipped in V-07 (``VISION_WEBHOOK_URL``) and gained per-destination
fan-out plus HMAC signing in V-18 (``docs/integrations.md``).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import io
import logging
import math
import mimetypes
import os
import secrets
import shutil
import tempfile
import time
from datetime import datetime
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from vision_contracts import (
    AnalysisRequest,
    AuditLog,
    Detection,
    Event,
    JobStatus,
    Provenance,
    Severity,
    sniff_media,
)
from vision_core.media.ffmpeg import FFmpegError, probe_video
from vision_core.storage import EventFilter, EventRepository, JobStore, MediaStorageError
from vision_core.worker import AnalysisWorker

from .auth import TokenIdentity, TokenRecord, role_allows, tokens_from_config

__all__ = ["RateLimiter", "create_app"]

logger = logging.getLogger("vision_api.audit")


# --------------------------------------------------------------------------- #
# Request/response models
# --------------------------------------------------------------------------- #
class AnalysisJobCreate(BaseModel):
    """Body of ``POST /api/v1/analysis-jobs``."""

    source_id: str
    task: str
    prompt: str
    request_id: str | None = None
    domain: str = "universal"
    media: list[str] = Field(default_factory=list)  # MediaReference URIs
    response_schema: str | None = None


class JobAccepted(BaseModel):
    """``202`` response — the blueprint's example shape."""

    job_id: str
    status: JobStatus
    created_at: datetime


class JobView(BaseModel):
    job_id: str
    source_id: str
    task: str
    status: JobStatus
    attempts: int
    error_category: str | None = None
    # Set once the job succeeded: fetch the result via
    # GET /api/v1/events/{event_id}.
    event_id: str | None = None
    created_at: datetime
    updated_at: datetime


class JobPage(BaseModel):
    """One page of jobs (cursor matches the events list shape)."""

    jobs: list[JobView]
    next_cursor: str | None = None


def _job_view(job) -> JobView:
    """Map a stored job onto its wire shape."""
    return JobView(
        job_id=job.job_id,
        source_id=job.source_id,
        task=job.task,
        status=job.status,
        attempts=job.attempts,
        error_category=job.error_category,
        event_id=job.event_id,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


class EventView(BaseModel):
    """Wire shape of the canonical event (mirrors ``vision_contracts.Event``)."""

    event_id: str
    schema_version: str
    source_id: str
    domain: str
    event_type: str
    started_at: datetime
    ended_at: datetime | None = None
    severity: Severity
    summary: str = ""
    metrics: dict[str, float | int] = Field(default_factory=dict)
    asset_refs: list[str] = Field(default_factory=list)
    detections: list[Detection] = Field(default_factory=list)
    provenance: Provenance
    acked_at: datetime | None = None
    acked_by: str | None = None


class EventPage(BaseModel):
    events: list[EventView]
    next_cursor: str | None = None


class EventIngestAccepted(BaseModel):
    """Response of ``POST /api/v1/events`` — edge sync ingest."""

    event_id: str
    duplicate: bool


class MediaUploaded(BaseModel):
    """Response of ``POST /api/v1/media`` — a scoped asset reference."""

    asset_ref: str
    bytes: int
    content_type: str


# --------------------------------------------------------------------------- #
# Ops: rate limiting and health
# --------------------------------------------------------------------------- #
class RateLimiter:
    """Fixed-window per-key rate limiter (blueprint §8: rate limits).

    In-memory and single-process — the multi-process (Redis) variant is
    deferred with the platform queue. ``check`` takes an injectable clock
    so window rollover is unit-testable.
    """

    def __init__(self, limit: int, window_seconds: float) -> None:
        if limit < 1 or window_seconds <= 0:
            raise ValueError("limit must be >= 1 and window_seconds > 0")
        self._limit = limit
        self._window = window_seconds
        self._hits: dict[str, tuple[float, int]] = {}

    def check(self, key: str, *, now: float | None = None) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        moment = time.monotonic() if now is None else now
        window_start, count = self._hits.get(key, (moment, 0))
        if moment - window_start >= self._window:
            window_start, count = moment, 0
        if count >= self._limit:
            self._hits[key] = (window_start, count)
            return False, self._window - (moment - window_start)
        self._hits[key] = (window_start, count + 1)
        return True, 0.0


class ComponentHealth(BaseModel):
    status: str  # ok | error
    detail: str | None = None


class HealthResponse(BaseModel):
    """Probe-safe: status, component health and queue depth only — no config,
    credentials or media (blueprint L1018)."""

    status: str  # ok | degraded
    components: dict[str, ComponentHealth]
    queue: dict[str, int] = Field(default_factory=dict)
    # Live-stream counters (V-18): attached subscribers, published and
    # dropped frames. Counters only — nothing identifying a consumer.
    stream: dict[str, int] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Cursor helpers — opaque offset tokens (keyset paging arrives with PostgreSQL)
# --------------------------------------------------------------------------- #
def _encode_cursor(offset: int) -> str:
    raw = f"offset:{offset}".encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str | None) -> int:
    if cursor is None:
        return 0
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        kind, _, value = base64.urlsafe_b64decode(padded).decode().partition(":")
        if kind != "offset":
            raise ValueError(kind)
        offset = int(value)
        if offset < 0:
            raise ValueError(offset)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="invalid cursor"
        ) from exc
    return offset


# --------------------------------------------------------------------------- #
# Authentication (bearer token) with audit logging
# --------------------------------------------------------------------------- #
def _auth_dependency(records: list[TokenRecord], audit):
    """Build the bearer dependency over a registry of scoped tokens.

    Constant-time comparison per configured token; a valid token with an
    insufficient role gets ``403`` (audited with the token's *name* and
    the reason ``forbidden``), everything else the classic ``401``.
    """

    async def require_bearer(
        request: Request,
        authorization: Annotated[str | None, Header()] = None,
    ) -> TokenIdentity:
        matched: TokenRecord | None = None
        reason = "missing header"
        if authorization:
            scheme, _, credential = authorization.partition(" ")
            reason = "invalid token"
            if scheme.lower() == "bearer" and credential:
                # Compare against every token (constant-time each) so a
                # valid credential is recognized without a lookup oracle.
                for record in records:
                    if secrets.compare_digest(credential, record.token):
                        matched = record
                        break
        if matched is None:
            # Audit trail for rejected requests (blueprint Phase 4 acceptance).
            # Log only the sanitized reason — never the raw header: it
            # contains the presented credential (see docs/security.md).
            logger.warning("api.auth.rejected: %s", reason)
            if audit is not None:
                await audit.append(
                    AuditLog(
                        actor_id="api-token",
                        action="auth.rejected",
                        resource=request.url.path,
                        detail={"reason": reason},
                    )
                )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not role_allows(
            matched.role, method=request.method, path=request.url.path
        ):
            reason = "forbidden"
            logger.warning(
                "api.auth.rejected: %s (role=%s)", reason, matched.name
            )
            if audit is not None:
                await audit.append(
                    AuditLog(
                        actor_id=matched.name,
                        action="auth.rejected",
                        resource=request.url.path,
                        detail={"reason": reason, "role": matched.role},
                    )
                )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="forbidden",
            )
        return TokenIdentity(name=matched.name, role=matched.role)

    return require_bearer


# --------------------------------------------------------------------------- #
# Media upload (blueprint P1: authenticated ingestion)
# --------------------------------------------------------------------------- #
_ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "BMP", "GIF"}


def _decode_image_format(data: bytes) -> str:
    """Fully decode the image and return its real format.

    Never trust the Content-Type header: the bytes decide. Non-image or
    truncated payloads raise ``ValueError`` (→ 400); decodable images in
    a disallowed format raise with an ``unsupported`` message (→ 415).
    PIL's decompression-bomb guard also applies, so huge-dimension
    payloads are rejected even when they fit the byte cap.
    """
    try:
        with Image.open(io.BytesIO(data)) as img:
            image_format = (img.format or "").upper()
            img.load()
    except Exception as exc:  # noqa: BLE001 - PIL raises many error types
        raise ValueError("not a decodable image") from exc
    if image_format not in _ALLOWED_IMAGE_FORMATS:
        raise ValueError(f"unsupported image format: {image_format or 'unknown'}")
    return image_format


def _probe_video_upload(
    data: bytes, suffix: str | None, max_duration: float
) -> None:
    """Validate an uploaded clip in a private temp file (roadmap step 4).

    The bytes go to a 0600 ``mkstemp`` file, ffprobe confirms a readable
    container with a real video stream, the duration cap is enforced,
    and the file is always deleted — never a predictable path, never a
    leftover. Raises ``ValueError`` with a message the endpoint maps to
    400 (corrupt), 415 (no video stream) or 413 (too long).
    """
    fd, path = tempfile.mkstemp(suffix=f".{suffix or 'mp4'}", prefix="vision-upload-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        try:
            info = probe_video(path)
        except FFmpegError as exc:
            raise ValueError(str(exc)) from exc
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if not info.has_video_stream:
        raise ValueError("video has no video stream")
    if info.duration and info.duration > max_duration:
        raise ValueError(
            f"video duration {info.duration:.1f}s exceeds limit {max_duration:g}s"
        )


# --------------------------------------------------------------------------- #
# Application factory — storage, worker and token are injected
# --------------------------------------------------------------------------- #
def create_app(
    *,
    worker: AnalysisWorker,
    jobs: JobStore,
    events: EventRepository,
    api_token: str | None = None,
    tokens: list[TokenRecord] | None = None,
    audit=None,
    rate_limit: int | None = None,
    rate_window: float = 60.0,
    trust_proxy: bool = False,
    media=None,
    media_max_bytes: int = 20 * 1024 * 1024,
    media_max_total_bytes: int = 512 * 1024 * 1024,
    media_max_duration_seconds: int = 300,
    cameras=None,
    stream_hub=None,
    metrics_enabled: bool = True,
) -> FastAPI:
    """Build the FastAPI application around injected platform components.

    Authentication is a token registry (RBAC v1): ``api_token`` becomes a
    single admin token, ``tokens`` adds scoped ones (``reader``/``writer``/
    ``admin``); at least one is required — the API refuses to start
    unauthenticated. ``audit`` (an ``AuditRepository``) records rejections
    and submissions; ``rate_limit`` enables a fixed-window limiter per
    client (health probes exempt). ``trust_proxy`` keys the limiter on
    the first ``X-Forwarded-For`` hop instead of the socket peer — enable
    only when a reverse proxy you control adds that header. ``media`` (a
    ``MediaStorage``) enables ``POST /api/v1/media``; uploads are capped
    at ``media_max_bytes`` each, ``media_max_total_bytes`` per store and
    ``media_max_duration_seconds`` per video clip (video uploads also
    require FFmpeg on PATH).
    """
    records = tokens_from_config(api_token, tokens)
    auth = _auth_dependency(records, audit)

    # Webhook outbox loop (V-16): started on startup so pending rows
    # from a previous process resume delivery immediately.
    notifier = getattr(events, "notifier", None)

    lifespan = None
    if cameras is not None or notifier is not None:

        @contextlib.asynccontextmanager
        async def lifespan(_app):
            # Desired-state recovery (V-15): resume configured cameras
            # in the background; shutdown cancels the restore first.
            if cameras is not None:
                cameras.schedule_restore()
            if notifier is not None:
                notifier.start()
            yield
            if cameras is not None:
                await cameras.stop_all()
            if notifier is not None:
                await notifier.aclose()

    app = FastAPI(
        title="Vision Platform API",
        version="1.0.0",
        description="Versioned HTTP API for analysis jobs and events.",
        lifespan=lifespan,
    )
    # Exposed for introspection/tests: which object owns camera sessions
    # in this process (V-11 — the API process is the single owner).
    app.state.cameras = cameras
    # Webhook outbox delivery loop owner (V-16): tests that skip the
    # lifespan must await notifier.aclose() to stop it.
    app.state.webhook_notifier = notifier
    # Live event push (V-18): the hub sits between the repository and
    # ``GET /api/v1/events/stream``; None = push path not configured.
    app.state.event_stream = stream_hub

    if notifier is not None and notifier.outbox is not None:
        from vision_core.cameras import redact_url

        @app.get("/api/v1/webhook-outbox", tags=["ops"])
        async def webhook_outbox_status(
            _identity: TokenIdentity = Depends(auth),
        ) -> dict:
            """Webhook delivery status + dead-letter failures (V-16)."""
            outbox = notifier.outbox
            stats = await outbox.stats()
            dead = await outbox.list_dead(limit=50)
            return {
                **stats,
                "dead_letters": [
                    {
                        "event_id": row["event_id"],
                        "attempts": row["attempts"],
                        "last_status": row["last_status"],
                        "next_attempt_at": row["next_attempt_at"],
                        "destination": redact_url(row["destination"]),
                    }
                    for row in dead
                ],
            }

    if cameras is not None:
        from .cameras import register_camera_routes  # local: worker-only setups stay light

        register_camera_routes(app, manager=cameras, audit=audit, auth=auth)
        if cameras.rule_repo is not None:
            from .rules import register_rule_routes

            register_rule_routes(
                app,
                repo=cameras.rule_repo,
                manager=cameras,
                audit=audit,
                auth=auth,
            )

    if rate_limit is not None:
        limiter = RateLimiter(rate_limit, rate_window)

        @app.middleware("http")
        async def _rate_limit(request: Request, call_next):
            if request.url.path == "/api/v1/health":
                return await call_next(request)  # probes never throttled
            key = request.client.host if request.client else "unknown"
            if trust_proxy:
                forwarded = request.headers.get("x-forwarded-for")
                if forwarded:
                    key = forwarded.split(",")[0].strip() or key
            allowed, retry_after = limiter.check(key)
            if not allowed:
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "rate limit exceeded"},
                    headers={
                        "Retry-After": str(max(1, math.ceil(retry_after)))
                    },
                )
            return await call_next(request)

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        """Liveness/readiness probe: component status and queue depth only."""
        components: dict[str, ComponentHealth] = {}
        queue: dict[str, int] = {}
        try:
            await events.list(EventFilter(limit=1))
            components["events"] = ComponentHealth(status="ok")
        except Exception as exc:  # noqa: BLE001 - health must survive any failure
            components["events"] = ComponentHealth(
                status="error", detail=str(exc)[:200]
            )
        try:
            if jobs is None:
                raise RuntimeError("job store not configured")
            queue["queued"] = await jobs.count(JobStatus.QUEUED)
            queue["running"] = await jobs.count(JobStatus.RUNNING)
            components["jobs"] = ComponentHealth(status="ok")
        except Exception as exc:  # noqa: BLE001
            components["jobs"] = ComponentHealth(
                status="error", detail=str(exc)[:200]
            )
        try:
            # Local ONNX detector config (no I/O, no secrets): enabled
            # state + model name so probes can see how the worker runs.
            status_info = worker.detector_status()
            if status_info.get("enabled"):
                detail = f"enabled model={status_info.get('model')}"
                if status_info.get("layout"):
                    detail += f" layout={status_info['layout']}"
            else:
                detail = "disabled"
            components["detector"] = ComponentHealth(status="ok", detail=detail)
        except Exception as exc:  # noqa: BLE001 - health must survive any failure
            components["detector"] = ComponentHealth(
                status="error", detail=str(exc)[:200]
            )
        if cameras is not None:
            try:
                # Read-path check only — ids, states and counters stay
                # on the authenticated fleet endpoint (V-08).
                await cameras.list()
                components["cameras"] = ComponentHealth(status="ok")
            except Exception as exc:  # noqa: BLE001
                components["cameras"] = ComponentHealth(
                    status="error", detail=str(exc)[:200]
                )
        overall = (
            "ok" if all(c.status == "ok" for c in components.values()) else "degraded"
        )
        return HealthResponse(
            status=overall,
            components=components,
            queue=queue,
            stream=stream_hub.stats if stream_hub is not None else {},
        )

    # Prometheus exposition (V-22): one scrape endpoint reusing the
    # counters /health and /webhook-outbox already compute. Bounded
    # labels only (method x status, fixed enums) — see metrics.py.
    request_counter = None
    if metrics_enabled:
        from fastapi.responses import PlainTextResponse

        from .metrics import CONTENT_TYPE, RequestCounter, render_metrics

        request_counter = RequestCounter()

        @app.middleware("http")
        async def _count_requests(request: Request, call_next):
            response = await call_next(request)
            try:
                request_counter.record(request.method, response.status_code)
            except Exception:  # noqa: BLE001 - never break a response
                pass
            return response

        @app.get("/metrics", tags=["ops"], include_in_schema=False)
        async def prometheus_metrics(
            _auth: None = Depends(auth),
        ) -> PlainTextResponse:
            """Scrape endpoint (bearer auth; use Prometheus bearer_token_file).

            Missing components simply produce fewer series — a scrape
            must not fail because one store is unavailable.
            """
            health: dict[str, str] = {}
            jobs_counts: dict[str, int] = {}
            outbox_stats: dict[str, int] | None = None
            stream_stats: dict[str, int] | None = None
            camera_counts: dict[str, int] | None = None
            detector_configured: bool | None = None
            try:
                for status_value in (JobStatus.QUEUED, JobStatus.RUNNING):
                    jobs_counts[status_value.value] = await jobs.count(
                        status_value
                    )
                health["jobs"] = "ok"
            except Exception:  # noqa: BLE001 - partial scrape beats none
                health["jobs"] = "error"
            if stream_hub is not None:
                stream_stats = dict(stream_hub.stats)
            if notifier is not None and notifier.outbox is not None:
                try:
                    outbox_stats = await notifier.outbox.stats()
                except Exception:  # noqa: BLE001
                    outbox_stats = None
            if cameras is not None:
                try:
                    rows = await cameras.list()
                    counts: dict[str, int] = {}
                    for row in rows:
                        state = str(
                            getattr(row, "state", None)
                            or (row.get("state") if isinstance(row, dict) else "")
                            or "unknown"
                        )
                        counts[state] = counts.get(state, 0) + 1
                    camera_counts = counts
                    health["cameras"] = "ok"
                except Exception:  # noqa: BLE001
                    health["cameras"] = "error"
            try:
                detector_configured = bool(
                    worker.detector_status().get("enabled")
                )
            except Exception:  # noqa: BLE001
                detector_configured = None
            body = render_metrics(
                version=app.version,
                health=health,
                jobs=jobs_counts or None,
                outbox=outbox_stats,
                stream=stream_stats,
                cameras=camera_counts,
                detector_configured=detector_configured,
                requests=request_counter,
            )
            return PlainTextResponse(body, media_type=CONTENT_TYPE)

    @app.post(
        "/api/v1/analysis-jobs",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=JobAccepted,
        tags=["analysis-jobs"],
    )
    async def submit_analysis_job(
        body: AnalysisJobCreate,
        idempotency_key: Annotated[
            str | None, Header(alias="Idempotency-Key")
        ] = None,
        identity: TokenIdentity = Depends(auth),
    ) -> JobAccepted:
        kwargs: dict = {
            "source_id": body.source_id,
            "task": body.task,
            "prompt": body.prompt,
            "domain": body.domain,
            "media": body.media,
            "response_schema": body.response_schema,
        }
        if body.request_id:
            kwargs["request_id"] = body.request_id
        request = AnalysisRequest(**kwargs)
        job = await worker.submit(request, idempotency_key=idempotency_key)
        if audit is not None:
            await audit.append(
                AuditLog(
                    actor_id=identity.name,
                    action="job.submit",
                    resource=job.job_id,
                    detail={"source_id": body.source_id},
                )
            )
        return JobAccepted(job_id=job.job_id, status=job.status, created_at=job.created_at)

    @app.get("/api/v1/analysis-jobs", response_model=JobPage, tags=["analysis-jobs"])
    async def list_analysis_jobs(
        status_filter: JobStatus | None = Query(None, alias="status"),
        limit: Annotated[int, Query(gt=0, le=1000)] = 50,
        cursor: str | None = None,
        _auth: None = Depends(auth),
    ) -> JobPage:
        offset = _decode_cursor(cursor)
        all_jobs = await jobs.list(status_filter)
        window = all_jobs[offset : offset + limit]
        next_cursor = (
            _encode_cursor(offset + len(window))
            if offset + len(window) < len(all_jobs)
            else None
        )
        return JobPage(
            jobs=[_job_view(job) for job in window], next_cursor=next_cursor
        )

    @app.get(
        "/api/v1/analysis-jobs/{job_id}",
        response_model=JobView,
        tags=["analysis-jobs"],
    )
    async def get_analysis_job(job_id: str, _auth: None = Depends(auth)) -> JobView:
        job = await jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return _job_view(job)

    @app.get("/api/v1/events", response_model=EventPage, tags=["events"])
    async def search_events(
        source_id: str | None = None,
        domain: str | None = None,
        event_type: str | None = None,
        severity: Severity | None = None,
        started_after: datetime | None = None,
        started_before: datetime | None = None,
        acked: bool | None = None,
        limit: Annotated[int, Query(gt=0, le=1000)] = 50,
        cursor: str | None = None,
        _auth: None = Depends(auth),
    ) -> EventPage:
        offset = _decode_cursor(cursor)
        page = await events.list(
            EventFilter(
                source_id=source_id,
                domain=domain,
                event_type=event_type,
                severity=severity.value if severity else None,
                started_after=started_after,
                started_before=started_before,
                acked=acked,
                limit=limit,
                offset=offset,
            )
        )
        next_cursor = _encode_cursor(offset + len(page)) if len(page) == limit else None
        return EventPage(
            events=[EventView.model_validate(e.model_dump()) for e in page],
            next_cursor=next_cursor,
        )

    if stream_hub is not None:
        from fastapi.responses import StreamingResponse

        from .stream import event_source

        # Declared BEFORE /events/{event_id} — FastAPI matches routes in
        # declaration order, and "stream" would otherwise be read as an ID.
        @app.get("/api/v1/events/stream", tags=["events"])
        async def stream_events(
            request: Request,
            source_id: str | None = None,
            event_type: str | None = None,
            min_severity: Severity | None = None,
            _auth: None = Depends(auth),
        ) -> StreamingResponse:
            """Push newly persisted events as Server-Sent Events (V-18).

            Live-only stream (no replay): consumers reconnect with the
            browser ``EventSource`` retry hint and backfill through
            ``GET /api/v1/events`` using the ``id:`` of the last frame
            they saw. Filters (``source_id``, ``event_type``,
            ``min_severity``) narrow the stream server-side; a stalled
            consumer drops its oldest frames instead of blocking
            emission. ``X-Accel-Buffering: no`` keeps nginx from
            buffering the stream.
            """
            generator = event_source(
                stream_hub,
                is_disconnected=request.is_disconnected,
                source_id=source_id,
                event_type=event_type,
                min_severity=min_severity.value if min_severity else None,
            )
            return StreamingResponse(
                generator,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

    @app.get("/api/v1/events/{event_id}", response_model=EventView, tags=["events"])
    async def get_event(event_id: str, _auth: None = Depends(auth)) -> EventView:
        event = await events.get(event_id)
        if event is None:
            raise HTTPException(status_code=404, detail="event not found")
        return EventView.model_validate(event.model_dump())

    @app.post("/api/v1/events/{event_id}/ack", response_model=EventView, tags=["events"])
    async def ack_event(
        event_id: str, identity: TokenIdentity = Depends(auth)
    ) -> EventView:
        """Acknowledge an event as handled (V-07).

        Idempotent: acking an already-acked event refreshes the
        actor/timestamp. The acknowledgement survives content replays
        and API restarts, and is audited as ``event.ack``.
        """
        event = await events.ack(event_id, actor=identity.name)
        if event is None:
            raise HTTPException(status_code=404, detail="event not found")
        if audit is not None:
            await audit.append(
                AuditLog(
                    actor_id=identity.name,
                    action="event.ack",
                    resource=f"event:{event_id}",
                    detail={"event_type": event.event_type},
                )
            )
        return EventView.model_validate(event.model_dump())

    @app.get("/api/v1/audit", response_model=list[AuditLog], tags=["ops"])
    async def search_audit(
        action: str | None = None,
        limit: Annotated[int, Query(gt=0, le=1000)] = 100,
        _auth: None = Depends(auth),
    ) -> list[AuditLog]:
        if audit is None:
            raise HTTPException(status_code=503, detail="audit log not configured")
        return await audit.list(action=action, limit=limit)

    @app.post(
        "/api/v1/events",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=EventIngestAccepted,
        tags=["events"],
    )
    async def ingest_event(
        body: Event, _auth: None = Depends(auth)
    ) -> EventIngestAccepted:
        """Accept events from edge sync — idempotent by ``event_id``.

        A record already stored (previous sync attempt) is reported as a
        duplicate and not stored again: re-syncing never duplicates events.
        """
        if await events.get(body.event_id) is not None:
            return EventIngestAccepted(event_id=body.event_id, duplicate=True)
        await events.add(body)
        return EventIngestAccepted(event_id=body.event_id, duplicate=False)

    @app.post(
        "/api/v1/media",
        status_code=status.HTTP_201_CREATED,
        response_model=MediaUploaded,
        tags=["media"],
    )
    async def upload_media(
        request: Request, identity: TokenIdentity = Depends(auth)
    ) -> MediaUploaded:
        """Accept image or video bytes and return a scoped ``asset://`` reference.

        The body is validated by decoding it (never by trusting the
        Content-Type header), capped while streaming, deduplicated by
        content hash and counted against the store quota. Videos are
        additionally validated with FFmpeg (real container, video
        stream, duration cap) and require FFmpeg on PATH. The returned
        reference is usable in ``media`` of ``POST /api/v1/analysis-jobs``.
        """
        if media is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="media storage is not configured",
            )
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > media_max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"upload exceeds {media_max_bytes} bytes",
                )
        data = bytes(body)
        if not data:
            raise HTTPException(status_code=400, detail="empty upload")
        image_format: str | None = None
        image_error: ValueError | None = None
        try:
            image_format = await asyncio.get_running_loop().run_in_executor(
                None, _decode_image_format, data
            )
        except ValueError as exc:
            image_error = exc
        if image_error is None:
            # Image asset: extension comes from the DECODED format.
            ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "BMP": "bmp", "GIF": "gif"}.get(
                image_format or "", (image_format or "").lower()
            )
            content_type = f"image/{(image_format or '').lower()}"
            format_label = image_format
        else:
            sniff = sniff_media(data)
            if sniff.kind != "video":
                # Not a video either → identical rejection as before.
                detail = str(image_error)
                code = (
                    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
                    if detail.startswith("unsupported image format")
                    else status.HTTP_400_BAD_REQUEST
                )
                raise HTTPException(status_code=code, detail=detail) from image_error
            # Video asset: FFmpeg must be present to validate the clip
            # (roadmap step 4) — refuse clearly instead of accepting
            # bytes nothing can ever decode.
            if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail="video upload requires FFmpeg (ffmpeg and ffprobe) on PATH",
                )
            try:
                await asyncio.get_running_loop().run_in_executor(
                    None,
                    _probe_video_upload,
                    data,
                    sniff.ext,
                    media_max_duration_seconds,
                )
            except ValueError as exc:
                detail = str(exc)
                if detail.startswith("video duration"):
                    code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
                elif detail.startswith("video has no video stream"):
                    code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
                else:
                    code = status.HTTP_400_BAD_REQUEST
                raise HTTPException(status_code=code, detail=detail) from exc
            ext = sniff.ext or "mp4"
            content_type = sniff.content_type or "video/mp4"
            format_label = sniff.content_type
        # Content-addressed: identical bytes are one asset, re-uploads
        # return the same reference and never re-count against quota.
        asset_ref = f"asset://uploads/{hashlib.sha256(data).hexdigest()}.{ext}"
        if not await media.exists(asset_ref):
            if media.usage_bytes() + len(data) > media_max_total_bytes:
                raise HTTPException(
                    status_code=507,  # Insufficient Storage
                    detail="media quota exceeded",
                )
            await media.put(asset_ref, data)
        if audit is not None:
            await audit.append(
                AuditLog(
                    actor_id=identity.name,
                    action="media.upload",
                    resource=asset_ref,
                    detail={
                        "bytes": str(len(data)),
                        "format": format_label or "unknown",
                    },
                )
            )
        return MediaUploaded(
            asset_ref=asset_ref,
            bytes=len(data),
            content_type=content_type,
        )

    @app.get("/api/v1/media", tags=["media"])
    async def get_media(
        uri: Annotated[str, Query(description="asset:// reference")],
        _auth: None = Depends(auth),
    ) -> Response:
        """Fetch a stored asset (upload or derived, e.g. annotated frame).

        Path traversal is rejected by the storage layer; only assets the
        media store already holds are served.
        """
        if media is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="media storage is not configured",
            )
        if not uri.startswith("asset://"):
            raise HTTPException(status_code=400, detail="uri must be an asset:// reference")
        try:
            data = await media.get(uri)
        except MediaStorageError:
            raise HTTPException(status_code=404, detail="asset not found") from None
        media_type = (
            mimetypes.guess_type(uri.split("?")[0])[0] or "application/octet-stream"
        )
        return Response(content=data, media_type=media_type)

    return app
