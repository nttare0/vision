"""Repository and storage interfaces (blueprint Phase: event storage).

Interfaces first: the HA adapter keeps its own SQLite schema, the
platform gets PostgreSQL later — both satisfy these protocols. Core
code depends only on the interface, never on a database engine.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from vision_contracts import (
    AnalysisJob,
    AuditLog,
    CameraConfig,
    Event,
    JobStatus,
    RuleConfig,
)


class EventFilter(BaseModel):
    """Query criteria for repository listings — all fields optional."""

    source_id: str | None = None
    domain: str | None = None
    event_type: str | None = None
    severity: str | None = None
    started_after: datetime | None = None
    started_before: datetime | None = None
    # None = any; True = only acknowledged; False = only pending (V-07).
    acked: bool | None = None
    limit: int = Field(default=100, gt=0, le=1000)
    offset: int = Field(default=0, ge=0)


@runtime_checkable
class EventRepository(Protocol):
    """Durable storage for normalized events."""

    async def add(self, event: Event) -> None: ...

    async def ack(
        self, event_id: str, *, actor: str, at: datetime | None = None
    ) -> Event | None: ...

    async def get(self, event_id: str) -> Event | None: ...

    async def list(self, filter: EventFilter | None = None) -> list[Event]: ...

    async def delete(self, event_id: str) -> bool: ...

    async def purge_started_before(self, cutoff: datetime) -> int: ...


@runtime_checkable
class JobStore(Protocol):
    """Durable asynchronous job state with idempotent submission."""

    async def submit(self, job: AnalysisJob) -> AnalysisJob: ...

    async def get(self, job_id: str) -> AnalysisJob | None: ...

    async def update(self, job: AnalysisJob) -> None: ...

    async def claim_next(self) -> AnalysisJob | None: ...

    async def requeue_stale(
        self, before: datetime, *, max_attempts: int | None = None
    ) -> int: ...

    async def list(self, status: JobStatus | str | None = None) -> list[AnalysisJob]: ...

    async def count(self, status: JobStatus | str | None = None) -> int:
        """Queue metrics for health/monitoring (blueprint: queue depth)."""
        ...


@runtime_checkable
class AuditRepository(Protocol):
    """Durable audit trail for security and administrative actions."""

    async def append(self, record: AuditLog) -> None: ...

    async def list(
        self, *, action: str | None = None, limit: int = 100
    ) -> list[AuditLog]: ...


@runtime_checkable
class CameraRepository(Protocol):
    """Registry of configured cameras (blueprint V-03)."""

    async def upsert(self, config: CameraConfig) -> None: ...

    async def get(self, camera_id: str) -> CameraConfig | None: ...

    async def list(self) -> list[CameraConfig]: ...

    async def delete(self, camera_id: str) -> bool: ...


@runtime_checkable
class RuleRepository(Protocol):
    """Configurable camera rules (blueprint V-06, gap M3)."""

    async def upsert(self, rule: RuleConfig) -> None: ...

    async def get(self, rule_id: str) -> RuleConfig | None: ...

    async def list(self, *, camera_id: str | None = None) -> list[RuleConfig]: ...

    async def delete(self, rule_id: str) -> bool: ...


@runtime_checkable
class MediaStorage(Protocol):
    """Content-addressed byte storage behind ``asset://`` URIs."""

    async def put(self, uri: str, data: bytes) -> None: ...

    async def get(self, uri: str) -> bytes: ...

    async def delete(self, uri: str) -> bool: ...

    async def exists(self, uri: str) -> bool: ...

    def usage_bytes(self) -> int:
        """Total bytes currently stored (upload quota accounting)."""
        ...
