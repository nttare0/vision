"""Source, analysis request and analysis result contracts."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field

from .detections import Detection
from .events import Event, Provenance


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SourceType(str, Enum):
    CAMERA = "camera"
    FILE = "file"
    STREAM = "stream"
    FRIGATE = "frigate"
    UPLOAD = "upload"
    SENSOR = "sensor"
    EXTERNAL = "external"


class Source(BaseModel):
    """Where media comes from — never a Home Assistant entity object."""

    source_id: str
    source_type: SourceType
    name: str | None = None
    connection_ref: str | None = None  # resolved by adapters; secrets never inline

    model_config = {"frozen": True}


class AnalysisRequest(BaseModel):
    """Normalized analysis request — transport-agnostic input to the engine."""

    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str
    task: str
    prompt: str
    media: list[str] = Field(default_factory=list)  # MediaReference URIs
    response_schema: str | None = None
    domain: str = "universal"
    created_at: datetime = Field(default_factory=_utcnow)


class AnalysisResult(BaseModel):
    """Normalized result — identical shape regardless of provider."""

    request_id: str
    task: str
    text: str | None = None
    data: dict | None = None
    events: list[Event] = Field(default_factory=list)
    detections: list[Detection] = Field(default_factory=list)
    provenance: Provenance
    created_at: datetime = Field(default_factory=_utcnow)
