"""Camera registry contracts: configuration and runtime health status.

Framework-independent like every contract in this package — the manager,
storage and HTTP layers all speak these shapes.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class CameraState(str, Enum):
    """Lifecycle state of a registered camera."""

    DISABLED = "disabled"  # registered with enabled=False
    STOPPED = "stopped"  # enabled but no session is running
    STARTING = "starting"  # session task spawned, first connection pending
    RUNNING = "running"  # frames are flowing
    ERROR = "error"  # session failed; retrying or halted


class CameraConfig(BaseModel):
    """A registered camera — where it is and how to sample it."""

    camera_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=256)
    url: str
    location: str = ""
    enabled: bool = True
    # Resume this camera automatically when the platform starts
    # (V-15 — desired-state recovery). Disabled cameras never resume.
    auto_start: bool = False
    fps: float = Field(default=1.0, gt=0, le=60)
    transport: str = "tcp"

    @field_validator("camera_id")
    @classmethod
    def _safe_camera_id(cls, value: str) -> str:
        # Ids become event-id and asset-path segments — no slashes, no
        # traversal, no spaces.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
            raise ValueError(
                "camera_id must start with alphanumeric and contain only "
                "letters, digits, '.', '_' or '-'"
            )
        if value == "health":
            # GET /api/v1/cameras/health is the fleet health endpoint
            # (V-08) — a camera with this id would be unreachable.
            raise ValueError("camera_id 'health' is reserved")
        return value

    @field_validator("url")
    @classmethod
    def _url_is_rtsp(cls, value: str) -> str:
        if not value.startswith(("rtsp://", "rtsps://")):
            raise ValueError("url must be an rtsp:// or rtsps:// URL")
        return value

    @field_validator("transport")
    @classmethod
    def _transport_known(cls, value: str) -> str:
        if value not in ("tcp", "udp"):
            raise ValueError("transport must be 'tcp' or 'udp'")
        return value


class CameraStatus(BaseModel):
    """Observed runtime health for one camera (never persisted)."""

    camera_id: str
    state: CameraState
    last_frame_at: datetime | None = None
    last_error: str | None = None
    frames_processed: int = 0
    detections_total: int = 0
    restarts: int = 0
    events_emitted: int = 0
    last_event_at: datetime | None = None
    started_at: datetime | None = None
