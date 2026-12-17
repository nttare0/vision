"""Object detection and tracking contracts."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class BoundingBox(BaseModel):
    """Normalized bounding box (0..1 relative to frame dimensions)."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)

    model_config = {"frozen": True}


class Detection(BaseModel):
    """One object seen in one frame.

    ``ts`` is the sampling timestamp in seconds from the start of the
    media (video paths only; ``None`` for still images), so events can
    explain *when* inside a clip an object was seen. ``frame_id``
    references the exact sampled frame.
    """

    frame_id: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    track_id: str | None = None
    ts: float | None = None


class Track(BaseModel):
    """Temporary object identity across frames (never a real-world identity)."""

    track_id: str
    label: str
    first_seen: datetime = Field(default_factory=_utcnow)
    last_seen: datetime = Field(default_factory=_utcnow)
    observations: int = Field(default=0, ge=0)

    def observe(self, seen_at: datetime | None = None) -> None:
        self.observations += 1
        self.last_seen = seen_at or _utcnow()

    @field_validator("label")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("label must not be empty")
        return v
