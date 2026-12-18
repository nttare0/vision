"""Normalized event contracts shared by all adapters and domain modules."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field

from .detections import Detection


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Severity(str, Enum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Provenance(BaseModel):
    """Which pipeline/model produced a result — shown to users, never faked."""

    pipeline_version: str
    detector: str | None = None
    model_provider: str | None = None
    model_name: str | None = None

    model_config = {"frozen": True}


class Event(BaseModel):
    """Versioned, normalized occurrence — the single event shape of the platform."""

    schema_version: str = "1.0"
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str
    domain: str
    event_type: str
    started_at: datetime = Field(default_factory=_utcnow)
    ended_at: datetime | None = None
    severity: Severity = Severity.INFO
    summary: str = ""
    metrics: dict[str, float | int] = Field(default_factory=dict)
    asset_refs: list[str] = Field(default_factory=list)
    detections: list[Detection] = Field(default_factory=list)
    provenance: Provenance
    # Human acknowledgement (V-07): who marked this event as handled,
    # and when. None = unacknowledged. Content replays (same event_id)
    # preserve the acknowledgement.
    acked_at: datetime | None = None
    acked_by: str | None = None
