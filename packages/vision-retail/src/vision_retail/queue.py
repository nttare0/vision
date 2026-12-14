"""Queue length and dwell-time estimation (blueprint §6.4).

Tracks inside a configured queue region are counted; dwell time is how
long each temporary track has been inside. Nothing about the person is
stored — ids are ephemeral and reset with :meth:`QueueEstimator.reset`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, Field, model_validator
from vision_contracts import Detection, Event, Provenance, Severity
from vision_core import CentroidTracker, ObjectTracker

__all__ = ["QueueEstimator", "QueueRegion", "QueueSnapshot"]


class QueueRegion(BaseModel):
    """Normalized rectangle (0..1) marking the queue area."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)

    model_config = {"frozen": True}

    @model_validator(mode="after")
    def _fits_frame(self) -> "QueueRegion":
        if self.x + self.width > 1.0 or self.y + self.height > 1.0:
            raise ValueError("queue region must fit inside the frame")
        return self

    def contains(self, point: tuple[float, float]) -> bool:
        px, py = point
        return self.x <= px <= self.x + self.width and self.y <= py <= self.y + self.height


@dataclass(frozen=True)
class QueueSnapshot:
    """Queue state at one observation."""

    queue_length: int
    avg_dwell_s: float
    dwell_s: tuple[float, ...]
    sampled_at: datetime


class QueueEstimator:
    """Estimate queue length and dwell from temporary tracks."""

    name = "queue-estimator/0.1.0"

    def __init__(
        self,
        region: QueueRegion,
        *,
        source_id: str,
        tracker: ObjectTracker | None = None,
        pipeline_version: str = "vision-retail/0.1.0",
    ) -> None:
        if not source_id:
            raise ValueError("source_id is required")
        self._region = region
        self._source_id = source_id
        self._tracker = tracker or CentroidTracker()
        self._pipeline_version = pipeline_version
        self._entered: dict[int, datetime] = {}

    @property
    def region(self) -> QueueRegion:
        return self._region

    def reset(self) -> None:
        self._entered.clear()

    async def observe(
        self, detections: list[Detection], timestamp: datetime
    ) -> QueueSnapshot:
        """Advance tracks and sample the queue."""
        tracked = await self._tracker.update(detections)
        inside = {
            obj.track_id
            for obj in tracked
            if self._region.contains(obj.centroid)
        }
        for track_id in inside:
            self._entered.setdefault(track_id, timestamp)
        for track_id in list(self._entered):
            if track_id not in inside:
                del self._entered[track_id]  # left the queue — forget it
        dwell = tuple(
            sorted(
                (timestamp - self._entered[track_id]).total_seconds()
                for track_id in inside
                if track_id in self._entered
            )
        )
        avg = sum(dwell) / len(dwell) if dwell else 0.0
        return QueueSnapshot(
            queue_length=len(inside),
            avg_dwell_s=round(avg, 3),
            dwell_s=dwell,
            sampled_at=timestamp,
        )

    def build_event(self, snapshot: QueueSnapshot) -> Event:
        """``queue_metrics`` event for one sample."""
        return Event(
            source_id=self._source_id,
            domain="retail",
            event_type="queue_metrics",
            started_at=snapshot.sampled_at,
            ended_at=snapshot.sampled_at,
            severity=Severity.INFO,
            summary=(
                f"Queue metrics recorded ({self.name}, uncalibrated): "
                f"{snapshot.queue_length} waiting, "
                f"{snapshot.avg_dwell_s}s average dwell."
            ),
            metrics={
                "queue_length": snapshot.queue_length,
                "avg_dwell_s": snapshot.avg_dwell_s,
                "calibrated": 0,
            },
            provenance=Provenance(
                pipeline_version=self._pipeline_version, detector=self.name
            ),
        )
