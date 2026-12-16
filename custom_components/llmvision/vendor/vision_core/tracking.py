"""Tracker interface and the first adapter: centroid tracking (blueprint §5.4).

Shared domain infrastructure: traffic, retail and future modules all track
with this. Stable track IDs across frames with miss tolerance — the
geometry (centroid/bbox) lives on ``TrackedObject`` because crossing
detection needs it (the shared contract ``Track`` carries identity only).
Privacy note: tracks are temporary in-memory state — no identity is ever
attached or persisted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from vision_contracts import Detection

__all__ = ["CentroidTracker", "ObjectTracker", "TrackedObject"]


@dataclass(frozen=True)
class TrackedObject:
    """One tracked object in one update (geometry in normalized coords)."""

    track_id: int
    label: str
    bbox: tuple[float, float, float, float]  # x, y, w, h
    centroid: tuple[float, float]
    missed: int = 0
    observations: int = 1


@runtime_checkable
class ObjectTracker(Protocol):
    """Pluggable tracker (blueprint §5.1)."""

    name: str

    async def update(self, detections: list[Detection]) -> list[TrackedObject]: ...


def _centroid(bbox) -> tuple[float, float]:
    return (bbox.x + bbox.width / 2.0, bbox.y + bbox.height / 2.0)


class CentroidTracker:
    """Greedy nearest-centroid association with bounded miss tolerance."""

    name = "centroid-tracker/0.1.0"

    def __init__(self, *, max_distance: float = 0.1, max_missed: int = 5) -> None:
        if max_distance <= 0 or max_missed < 0:
            raise ValueError("max_distance must be > 0 and max_missed >= 0")
        self._max_distance = max_distance
        self._max_missed = max_missed
        self._next_id = 1
        # id -> {label, bbox, centroid, missed, observations}
        self._states: dict[int, dict] = {}

    async def update(self, detections: list[Detection]) -> list[TrackedObject]:
        det_centroids = [
            (d, _centroid(d.bbox)) for d in detections
        ]
        pairs: list[tuple[float, int, int]] = []  # (distance, state_id, det_idx)
        for state_id, state in self._states.items():
            for det_idx, (_, centroid) in enumerate(det_centroids):
                dist = (
                    (state["centroid"][0] - centroid[0]) ** 2
                    + (state["centroid"][1] - centroid[1]) ** 2
                ) ** 0.5
                if dist <= self._max_distance:
                    pairs.append((dist, state_id, det_idx))
        pairs.sort()

        matched_states: set[int] = set()
        matched_dets: set[int] = set()
        for _, state_id, det_idx in pairs:
            if state_id in matched_states or det_idx in matched_dets:
                continue
            matched_states.add(state_id)
            matched_dets.add(det_idx)
            detection, centroid = det_centroids[det_idx]
            state = self._states[state_id]
            state.update(
                bbox=(
                    detection.bbox.x,
                    detection.bbox.y,
                    detection.bbox.width,
                    detection.bbox.height,
                ),
                centroid=centroid,
                missed=0,
                observations=state["observations"] + 1,
            )

        for state_id in list(self._states):
            if state_id not in matched_states:
                self._states[state_id]["missed"] += 1
                if self._states[state_id]["missed"] > self._max_missed:
                    del self._states[state_id]

        for det_idx, (detection, centroid) in enumerate(det_centroids):
            if det_idx in matched_dets:
                continue
            self._states[self._next_id] = {
                "label": detection.label,
                "bbox": (
                    detection.bbox.x,
                    detection.bbox.y,
                    detection.bbox.width,
                    detection.bbox.height,
                ),
                "centroid": centroid,
                "missed": 0,
                "observations": 1,
            }
            self._next_id += 1

        return [
            TrackedObject(
                track_id=track_id,
                label=state["label"],
                bbox=state["bbox"],
                centroid=state["centroid"],
                missed=state["missed"],
                observations=state["observations"],
            )
            for track_id, state in sorted(self._states.items())
        ]

    @property
    def active_ids(self) -> set[int]:
        return set(self._states)
