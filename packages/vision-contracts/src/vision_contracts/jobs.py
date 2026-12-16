"""Asynchronous analysis job contracts."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, model_validator


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


_TERMINAL = {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}


class AnalysisJob(BaseModel):
    """Unit of asynchronous work."""

    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str
    task: str
    status: JobStatus = JobStatus.QUEUED
    attempts: int = Field(default=0, ge=0)
    idempotency_key: str | None = None
    error_category: str | None = None
    # Set by the worker on success: the canonical event this job produced
    # (retrievable via GET /api/v1/events/{event_id}).
    event_id: str | None = None
    payload: dict | None = None  # serialized input (e.g. AnalysisRequest) for workers
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)

    def transition(self, new_status: JobStatus) -> None:
        """Move the job through the state machine, enforcing legal transitions."""
        legal = {
            JobStatus.QUEUED: {JobStatus.RUNNING, JobStatus.CANCELLED},
            JobStatus.RUNNING: {
                JobStatus.SUCCEEDED,
                JobStatus.FAILED,
                JobStatus.CANCELLED,
                JobStatus.QUEUED,  # release back for retry
            },
            JobStatus.SUCCEEDED: set(),
            JobStatus.FAILED: set(),
            JobStatus.CANCELLED: set(),
        }
        if new_status not in legal[self.status]:
            raise ValueError(f"illegal job transition: {self.status} -> {new_status}")
        self.status = new_status
        self.updated_at = _utcnow()

    @model_validator(mode="after")
    def _terminal_is_stable(self) -> AnalysisJob:
        return self
