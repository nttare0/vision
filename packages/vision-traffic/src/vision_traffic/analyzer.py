"""Traffic analyzer: detect → track → count → aggregate (blueprint §6.3).

Produces deterministic metrics only. Speed is deliberately absent until
camera calibration exists (blueprint: do not display measured speed before
calibration and validation pass).
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel
from vision_contracts import Event, Provenance, Severity

from .aggregate import CountRecord, TrafficAggregator, TrafficReport
from .detector import Frame, ObjectDetector
from .lines import CountingLine, crossing_direction
from .tracking import ObjectTracker

__all__ = ["IntervalWindow", "TrafficAnalyzer"]

_PLURAL = {"bus": "buses"}


def _plural(label: str) -> str:
    return _PLURAL.get(label, label + "s" if not label.endswith("s") else label)


class IntervalWindow(BaseModel):
    start: datetime
    end: datetime


class TrafficAnalyzer:
    def __init__(
        self,
        *,
        detector: ObjectDetector,
        tracker: ObjectTracker,
        lines: list[CountingLine],
        source_id: str,
        aggregator: TrafficAggregator | None = None,
        pipeline_version: str = "vision-traffic/0.1.0",
    ) -> None:
        if not lines:
            raise ValueError("at least one counting line is required")
        if not source_id:
            raise ValueError("source_id is required")
        self._detector = detector
        self._tracker = tracker
        self._lines = lines
        self._source_id = source_id
        self._aggregator = aggregator or TrafficAggregator()
        self._pipeline_version = pipeline_version
        self._prev_centroids: dict[int, tuple[float, float]] = {}
        # one count per (track, line, direction) — jitter never double-counts
        self._counted: set[tuple[int, str, str]] = set()

    async def process_frame(self, frame: Frame) -> list[CountRecord]:
        """Run one frame through detect → track → crossing → aggregate."""
        detections = await self._detector.detect([frame])
        tracked = await self._tracker.update(detections)
        crossings: list[CountRecord] = []
        alive: set[int] = set()
        for obj in tracked:
            alive.add(obj.track_id)
            previous = self._prev_centroids.get(obj.track_id)
            if previous is not None:
                for line in self._lines:
                    direction = crossing_direction(line, previous, obj.centroid)
                    if direction is None:
                        continue
                    key = (obj.track_id, line.name, direction)
                    if key in self._counted:
                        continue
                    self._counted.add(key)
                    record = CountRecord(
                        timestamp=frame.timestamp,
                        line=line.name,
                        direction=direction,
                        label=obj.label,
                        track_id=obj.track_id,
                    )
                    self._aggregator.add(record)
                    crossings.append(record)
            self._prev_centroids[obj.track_id] = obj.centroid
        for track_id in list(self._prev_centroids):
            if track_id not in alive:
                del self._prev_centroids[track_id]
        return crossings

    def report(self, *, window_start: datetime, window_end: datetime) -> TrafficReport:
        return self._aggregator.report(
            window_start=window_start, window_end=window_end
        )

    def build_interval_event(
        self, window: IntervalWindow, *, detector_name: str | None = None
    ) -> Event:
        """Blueprint §7.2 ``vehicle_count_interval`` event from the window.

        Calibration status and quality are carried in metrics
        (``calibrated: 0`` until the calibration workflow lands) and the
        summary names the measurement method.
        """
        report = self.report(window_start=window.start, window_end=window.end)
        metrics: dict[str, float | int] = {
            _plural(label): count
            for label, count in report.totals_by_class.items()
        }
        metrics["calibrated"] = 0  # no camera calibration yet → no speed
        direction_bits = ", ".join(
            f"{count} {direction}"
            for direction, count in report.totals_by_direction.items()
        )
        method = detector_name or getattr(self._detector, "name", "unknown")
        summary = (
            f"Vehicle count recorded ({method}, uncalibrated)"
            + (f": {direction_bits}." if direction_bits else ": no crossings.")
        )
        return Event(
            source_id=self._source_id,
            domain="traffic",
            event_type="vehicle_count_interval",
            started_at=window.start,
            ended_at=window.end,
            severity=Severity.INFO,
            summary=summary,
            metrics=metrics,
            provenance=Provenance(
                pipeline_version=self._pipeline_version,
                detector=method,
            ),
        )
