"""Footfall counting with privacy-preserving temporary tracks (blueprint §6.4).

People are followed by ephemeral track IDs only — no identity, no
persistence, nothing leaves the process. Entry/exit is pure geometry: a
virtual gate line and which side a track moved to.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from vision_contracts import Detection, Event, Provenance, Severity
from vision_core import CentroidTracker, CountingLine, ObjectTracker

__all__ = ["FootfallCounter", "FootfallSnapshot"]


@dataclass(frozen=True)
class FootfallSnapshot:
    """Cumulative counts at one observation."""

    entries: int
    exits: int
    net: int


class FootfallCounter:
    """Count entries and exits across a gate line.

    Convention: the line splits the scene into *outside* (negative side)
    and *inside* (positive side); pass ``inside="negative"`` when the
    camera mount makes the opposite sign true. A track must be at least
    ``min_margin`` away from the line on both sides of a crossing, so
    jitter on the line never counts.
    """

    name = "footfall-counter/0.1.0"

    def __init__(
        self,
        line: CountingLine,
        *,
        source_id: str,
        inside: str = "positive",
        min_margin: float = 0.02,
        tracker: ObjectTracker | None = None,
        pipeline_version: str = "vision-retail/0.1.0",
    ) -> None:
        if inside not in ("positive", "negative"):
            raise ValueError("inside must be 'positive' or 'negative'")
        if min_margin < 0:
            raise ValueError("min_margin must be >= 0")
        if not source_id:
            raise ValueError("source_id is required")
        self._line = line
        self._source_id = source_id
        self._inside_sign = 1.0 if inside == "positive" else -1.0
        self._min_margin = min_margin
        self._tracker = tracker or CentroidTracker()
        self._pipeline_version = pipeline_version
        self._prev_side: dict[int, float] = {}
        self._entries = 0
        self._exits = 0

    @property
    def entries(self) -> int:
        return self._entries

    @property
    def exits(self) -> int:
        return self._exits

    def snapshot(self) -> FootfallSnapshot:
        return FootfallSnapshot(
            entries=self._entries,
            exits=self._exits,
            net=self._entries - self._exits,
        )

    def reset(self) -> None:
        self._prev_side.clear()
        self._entries = 0
        self._exits = 0

    async def observe(
        self, detections: list[Detection], timestamp: datetime
    ) -> FootfallSnapshot:
        """Advance tracks with one frame's detections and update counts."""
        tracked = await self._tracker.update(detections)
        alive: set[int] = set()
        for obj in tracked:
            alive.add(obj.track_id)
            side = self._line.side(obj.centroid)
            if side == 0.0:
                continue  # exactly on the line — wait for a clear side
            previous = self._prev_side.get(obj.track_id)
            if previous is not None and previous * side < 0:
                crossed_to_inside = (side * self._inside_sign) > 0
                far_enough = (
                    abs(previous) >= self._min_margin
                    and abs(side) >= self._min_margin
                )
                if far_enough and crossed_to_inside:
                    self._entries += 1
                elif far_enough:
                    self._exits += 1
            self._prev_side[obj.track_id] = side
        for track_id in list(self._prev_side):
            if track_id not in alive:
                del self._prev_side[track_id]  # temporary tracks: forget fast
        return self.snapshot()

    def build_event(self, *, window_start: datetime, window_end: datetime) -> Event:
        """``footfall_count`` event for a window (blueprint §7.2 style)."""
        snap = self.snapshot()
        return Event(
            source_id=self._source_id,
            domain="retail",
            event_type="footfall_count",
            started_at=window_start,
            ended_at=window_end,
            severity=Severity.INFO,
            summary=(
                f"Footfall recorded ({self._tracker.name}, uncalibrated): "
                f"{snap.entries} in, {snap.exits} out."
            ),
            metrics={
                "entries": snap.entries,
                "exits": snap.exits,
                "net": snap.net,
                "calibrated": 0,
            },
            provenance=Provenance(
                pipeline_version=self._pipeline_version, detector=self.name
            ),
        )
