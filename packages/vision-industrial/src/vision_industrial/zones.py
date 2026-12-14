"""Restricted-zone entry events (blueprint §6.5).

Temporary tracks (Vision Core's centroid tracker — no identity, nothing
persisted) entering a configured zone raise a WARNING entry event.
Staying inside never re-counts; leaving and re-entering does.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pydantic import model_validator
from vision_contracts import Detection, Event, Provenance, Region, Severity
from vision_core import CentroidTracker, ObjectTracker

__all__ = ["RestrictedZone", "ZoneEntry", "ZoneMonitor", "ZoneSnapshot"]


class RestrictedZone(Region):
    """A named rectangle that raises entry events when crossed into."""

    name: str

    @model_validator(mode="after")
    def _named(self) -> "RestrictedZone":
        if not self.name.strip():
            raise ValueError("zone name must be non-empty")
        return self


@dataclass(frozen=True)
class ZoneEntry:
    """One track entering one zone."""

    zone: str
    track_id: int
    at: datetime


@dataclass(frozen=True)
class ZoneSnapshot:
    """Zone state after one observation."""

    zone: str
    inside: int
    entered: tuple[ZoneEntry, ...]
    entries_total: int


class ZoneMonitor:
    """Watch several zones with one shared tracker."""

    name = "zone-monitor/0.1.0"

    def __init__(
        self,
        zones: tuple[RestrictedZone, ...],
        *,
        source_id: str,
        tracker: ObjectTracker | None = None,
        pipeline_version: str = "vision-industrial/0.1.0",
    ) -> None:
        if not zones:
            raise ValueError("at least one zone is required")
        names = [z.name for z in zones]
        if len(set(names)) != len(names):
            raise ValueError("zone names must be unique")
        if not source_id:
            raise ValueError("source_id is required")
        self._zones = zones
        self._source_id = source_id
        self._tracker = tracker or CentroidTracker()
        self._pipeline_version = pipeline_version
        self._inside: dict[str, set[int]] = {z.name: set() for z in zones}
        self._entries_total: dict[str, int] = {z.name: 0 for z in zones}

    @property
    def zones(self) -> tuple[RestrictedZone, ...]:
        return self._zones

    async def observe(
        self, detections: list[Detection], timestamp: datetime
    ) -> tuple[ZoneSnapshot, ...]:
        """Advance tracks and compute per-zone entry transitions."""
        tracked = await self._tracker.update(detections)
        snapshots: list[ZoneSnapshot] = []
        for zone in self._zones:
            current = {
                obj.track_id
                for obj in tracked
                if zone.contains(obj.centroid)
            }
            was = self._inside[zone.name]
            entered_ids = sorted(current - was)
            entries = tuple(
                ZoneEntry(zone=zone.name, track_id=tid, at=timestamp)
                for tid in entered_ids
            )
            self._entries_total[zone.name] += len(entries)
            self._inside[zone.name] = current
            snapshots.append(
                ZoneSnapshot(
                    zone=zone.name,
                    inside=len(current),
                    entered=entries,
                    entries_total=self._entries_total[zone.name],
                )
            )
        return tuple(snapshots)

    def events_for(
        self, snapshots: tuple[ZoneSnapshot, ...], *, timestamp: datetime
    ) -> list[Event]:
        """One WARNING event per zone that saw entries in this observation."""
        events: list[Event] = []
        for snap in snapshots:
            if not snap.entered:
                continue
            events.append(
                Event(
                    source_id=self._source_id,
                    domain="industrial",
                    event_type="zone_entry",
                    started_at=timestamp,
                    ended_at=timestamp,
                    severity=Severity.WARNING,
                    summary=(
                        f"Restricted-zone entry ({self.name}): "
                        f"{len(snap.entered)} entered '{snap.zone}' "
                        f"({snap.inside} inside, {snap.entries_total} total)."
                    ),
                    metrics={
                        "entries": len(snap.entered),
                        "inside": snap.inside,
                        "entries_total": snap.entries_total,
                        "calibrated": 0,
                    },
                    provenance=Provenance(
                        pipeline_version=self._pipeline_version,
                        detector=self.name,
                    ),
                )
            )
        return events
