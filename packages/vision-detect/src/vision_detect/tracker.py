"""ByteTrack-style multi-object tracking (Kalman + two-stage association).

Faithful to the ByteTrack paper's core idea: associate high-score
detections first, then let low-score detections rescue unmatched tracks
before creating new ones. State estimation is a constant-velocity
Kalman filter over ``[cx, cy, w, h]`` (frame-normalized coordinates),
and both association stages use Hungarian assignment (scipy).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.optimize import linear_sum_assignment

from vision_contracts import Detection

from .decoder import cxcywh_to_xyxy, iou_xyxy

HIGH_SCORE = 0.5  # ByteTrack's high/low score split
LOW_SCORE = 0.1  # below this a detection is ignored entirely


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    ACTIVE = "active"
    LOST = "lost"


@dataclass
class _Track:
    track_id: int
    state: TrackState
    label: str
    score: float
    # Kalman state: [cx, cy, w, h, vcx, vcy, vw, vh] (frame-normalized)
    x: np.ndarray
    P: np.ndarray
    hits: int = 1
    time_since_update: int = 0
    age: int = 1

    @property
    def box_xyxy(self) -> np.ndarray:
        cx, cy = float(self.x[0]), float(self.x[1])
        w, h = float(max(self.x[2], 1e-6)), float(max(self.x[3], 1e-6))
        return cxcywh_to_xyxy(cx, cy, w, h)


class _Kalman:
    """Constant-velocity Kalman filter on [cx, cy, w, h] (+ velocities)."""

    def __init__(self) -> None:
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0  # position += velocity
        self.H = np.eye(4, 8, dtype=np.float64)
        self.Q = np.diag([1e-3] * 4 + [1e-4] * 4)  # process noise
        self.R = np.diag([1e-2] * 4)  # measurement noise

    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.concatenate([z, np.zeros(4)])
        P = np.diag([1e-2] * 4 + [1e4] * 4)  # velocities unknown at first
        return x, P

    def predict(self, x: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.F @ x
        P = self.F @ P @ self.F.T + self.Q
        return x, P

    def update(
        self, x: np.ndarray, P: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        y = z - self.H @ x
        S = self.H @ P @ self.H.T + self.R
        K = P @ self.H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(8) - K @ self.H) @ P
        return x, P


def _det_box_xyxy(det: Detection) -> np.ndarray:
    b = det.bbox
    return np.array([b.x, b.y, b.x + b.width, b.y + b.height], dtype=np.float64)


def _det_cxcywh(det: Detection) -> np.ndarray:
    b = det.bbox
    return np.array(
        [b.x + b.width / 2, b.y + b.height / 2, b.width, b.height],
        dtype=np.float64,
    )


def _assign(
    track_boxes: list[np.ndarray], det_boxes: list[np.ndarray], iou_threshold: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian matching on cost = 1 - IoU; drop pairs below threshold.

    Returns (matches, unmatched_tracks, unmatched_dets).
    """
    if not track_boxes or not det_boxes:
        return [], list(range(len(track_boxes))), list(range(len(det_boxes)))
    cost = np.ones((len(track_boxes), len(det_boxes)), dtype=np.float64)
    for t, tb in enumerate(track_boxes):
        for d, db in enumerate(det_boxes):
            cost[t, d] = 1.0 - iou_xyxy(tb, db)
    rows, cols = linear_sum_assignment(cost)
    matches = [
        (int(t), int(d))
        for t, d in zip(rows, cols)
        if 1.0 - cost[t, d] >= iou_threshold
    ]
    matched_t = {t for t, _ in matches}
    matched_d = {d for _, d in matches}
    unmatched_t = [t for t in range(len(track_boxes)) if t not in matched_t]
    unmatched_d = [d for d in range(len(det_boxes)) if d not in matched_d]
    return matches, unmatched_t, unmatched_d


class ByteTracker:
    """Assign stable ``track_id``s across frames using ByteTrack logic."""

    def __init__(
        self,
        *,
        high_threshold: float = HIGH_SCORE,
        low_threshold: float = LOW_SCORE,
        iou_threshold: float = 0.3,
        max_time_lost: int = 30,
    ) -> None:
        if not 0 <= low_threshold <= high_threshold <= 1:
            raise ValueError("thresholds must satisfy 0 <= low <= high <= 1")
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.iou_threshold = iou_threshold
        self.max_time_lost = max_time_lost
        self._kalman = _Kalman()
        self._tracks: list[_Track] = []
        self._next_id = 1

    @property
    def active_tracks(self) -> int:
        return sum(1 for t in self._tracks if t.state is not TrackState.LOST)

    @property
    def tracks(self) -> list[_Track]:
        return list(self._tracks)

    def update(self, detections: list[Detection], *, frame_id: str = "") -> list[Detection]:
        """Consume one frame's detections; return them with ``track_id`` set.

        High-score detections (≥ high) may match a track or open a new
        one; low-score detections only rescue existing tracks; unmatched
        tracks age toward removal after ``max_time_lost`` frames.
        """
        high = [d for d in detections if d.confidence >= self.high_threshold]
        low = [
            d
            for d in detections
            if self.low_threshold <= d.confidence < self.high_threshold
        ]

        for track in self._tracks:
            track.x, track.P = self._kalman.predict(track.x, track.P)
            track.age += 1

        # Both stages may match any surviving track (lost ones get rescued).
        matchable = list(self._tracks)
        assigned: dict[int, _Track] = {}

        # Stage 1: high-score detections vs all tracks.
        matches, unmatched_tracks, unmatched_high = _assign(
            [t.box_xyxy for t in matchable],
            [_det_box_xyxy(d) for d in high],
            self.iou_threshold,
        )
        for ti, di in matches:
            track = matchable[ti]
            self._apply_match(track, high[di])
            assigned[id(high[di])] = track

        # Stage 2: low-score detections rescue the still-unmatched tracks.
        remaining = [matchable[t] for t in unmatched_tracks]
        matches2, unmatched_remaining, unmatched_low = _assign(
            [t.box_xyxy for t in remaining],
            [_det_box_xyxy(d) for d in low],
            self.iou_threshold,
        )
        for ti, di in matches2:
            track = remaining[ti]
            self._apply_match(track, low[di])
            assigned[id(low[di])] = track

        # Tracks matched in neither stage age; over the limit → removed.
        matched_ids = {id(t) for t in assigned.values()}
        for track in remaining:
            if id(track) in matched_ids:
                continue
            track.time_since_update += 1
            if track.time_since_update > self.max_time_lost:
                self._tracks.remove(track)
            else:
                track.state = TrackState.LOST

        # Unmatched high-score detections open new tracks.
        for di in unmatched_high:
            det = high[di]
            x, P = self._kalman.initiate(_det_cxcywh(det))
            track = _Track(
                track_id=self._next_id,
                state=TrackState.ACTIVE,
                label=det.label,
                score=det.confidence,
                x=x,
                P=P,
            )
            self._tracks.append(track)
            self._next_id += 1
            assigned[id(det)] = track

        return [
            (
                det.model_copy(update={"track_id": str(assigned[id(det)].track_id)})
                if id(det) in assigned
                else det
            )
            for det in detections
        ]

    def _apply_match(self, track: _Track, det: Detection) -> None:
        track.x, track.P = self._kalman.update(track.x, track.P, _det_cxcywh(det))
        track.state = TrackState.ACTIVE
        track.label = det.label
        track.score = det.confidence
        track.hits += 1
        track.time_since_update = 0
