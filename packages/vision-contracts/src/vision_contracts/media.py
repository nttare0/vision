"""Media references and frame contracts."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MediaReference(BaseModel):
    """Pointer to media bytes; the core never assumes a storage backend."""

    uri: str
    content_type: str | None = None

    model_config = {"frozen": True}


class Frame(BaseModel):
    """Immutable reference to one captured frame."""

    frame_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str
    captured_at: datetime = Field(default_factory=_utcnow)
    sequence: int = 0
    width: int | None = None
    height: int | None = None
    media_ref: MediaReference

    model_config = {"frozen": True}
