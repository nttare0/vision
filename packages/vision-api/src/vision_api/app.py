"""FastAPI platform API — the versioned HTTP surface of the vision platform.

Implements the core of blueprint §8 (API design):

- ``POST /api/v1/analysis-jobs`` → ``202 Accepted`` + job ID, with optional
  ``Idempotency-Key`` header (repeat submits return the stored job)
- ``GET  /api/v1/analysis-jobs/{job_id}`` → job status/result
- ``GET  /api/v1/events`` → event search with filters and cursor pagination
- ``GET  /api/v1/events/{event_id}`` → single event
- ``POST /api/v1/events`` → edge sync ingest, idempotent by event ID

Every route requires a bearer token; rejected requests are audited. OpenAPI
docs are served at ``/docs`` and ``/openapi.json``.

Deliberately deferred (blueprint Phase 4 remainder): tenancy/RBAC, rate
limits, source/device registration, metrics, realtime WebSocket, webhooks.
"""

from __future__ import annotations

import base64
import logging
import secrets
import uuid
from datetime import datetime
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from pydantic import BaseModel, Field

from vision_contracts import (
    AnalysisRequest,
    Event,
    JobStatus,
    Provenance,
    Severity,
)
from vision_core.storage import EventFilter, EventRepository, JobStore
from vision_core.worker import AnalysisWorker

__all__ = ["create_app"]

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
    created_at: datetime
    updated_at: datetime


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
    provenance: Provenance


class EventPage(BaseModel):
    events: list[EventView]
    next_cursor: str | None = None


class EventIngestAccepted(BaseModel):
    """Response of ``POST /api/v1/events`` — edge sync ingest."""

    event_id: str
    duplicate: bool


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
def _auth_dependency(api_token: str):
    """Build the ``Authorization: Bearer <token>`` dependency for ``api_token``."""

    def require_bearer(
        authorization: Annotated[str | None, Header()] = None,
    ) -> None:
        valid = False
        if authorization:
            scheme, _, credential = authorization.partition(" ")
            valid = (
                scheme.lower() == "bearer"
                and bool(credential)
                and secrets.compare_digest(credential, api_token)
            )
        if not valid:
            # Audit trail for rejected requests (blueprint Phase 4 acceptance).
            logger.warning("api.auth.rejected: %s", authorization or "missing header")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return require_bearer


# --------------------------------------------------------------------------- #
# Application factory — storage, worker and token are injected
# --------------------------------------------------------------------------- #
def create_app(
    *,
    worker: AnalysisWorker,
    jobs: JobStore,
    events: EventRepository,
    api_token: str,
) -> FastAPI:
    """Build the FastAPI application around injected platform components.

    ``api_token`` is required: the API refuses to start unauthenticated.
    """
    if not api_token:
        raise ValueError("api_token is required — refusing to start an unauthenticated API")

    auth = _auth_dependency(api_token)

    app = FastAPI(
        title="Vision Platform API",
        version="1.0.0",
        description="Versioned HTTP API for analysis jobs and events.",
    )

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
        _auth: None = Depends(auth),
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
        return JobAccepted(job_id=job.job_id, status=job.status, created_at=job.created_at)

    @app.get(
        "/api/v1/analysis-jobs/{job_id}",
        response_model=JobView,
        tags=["analysis-jobs"],
    )
    async def get_analysis_job(job_id: str, _auth: None = Depends(auth)) -> JobView:
        job = await jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return JobView(
            job_id=job.job_id,
            source_id=job.source_id,
            task=job.task,
            status=job.status,
            attempts=job.attempts,
            error_category=job.error_category,
            created_at=job.created_at,
            updated_at=job.updated_at,
        )

    @app.get("/api/v1/events", response_model=EventPage, tags=["events"])
    async def search_events(
        source_id: str | None = None,
        domain: str | None = None,
        event_type: str | None = None,
        severity: Severity | None = None,
        started_after: datetime | None = None,
        started_before: datetime | None = None,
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
                limit=limit,
                offset=offset,
            )
        )
        next_cursor = _encode_cursor(offset + len(page)) if len(page) == limit else None
        return EventPage(
            events=[EventView.model_validate(e.model_dump()) for e in page],
            next_cursor=next_cursor,
        )

    @app.get("/api/v1/events/{event_id}", response_model=EventView, tags=["events"])
    async def get_event(event_id: str, _auth: None = Depends(auth)) -> EventView:
        event = await events.get(event_id)
        if event is None:
            raise HTTPException(status_code=404, detail="event not found")
        return EventView.model_validate(event.model_dump())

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

    return app
