"""Detector interfaces and the first adapter (blueprint §5.1, §6.3).

Counts must come from detections and tracking — never from an LLM guessing
from a screenshot (blueprint §1.3). ``MotionDetector`` is the pluggable
first implementation: frame-difference blobs with configurable size-based
classification; ``SequenceDetector`` replays scripted detections for
controlled validation runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable

import numpy as np
from vision_contracts import BoundingBox, Detection

__all__ = [
    "Frame",
    "MotionDetector",
    "ObjectDetector",
    "SequenceDetector",
    "SizeClassifier",
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Frame:
    """One camera frame: normalized-coordinate detection works on any size."""

    frame_id: str
    image: np.ndarray  # (H, W) or (H, W, 3) uint8
    timestamp: datetime = field(default_factory=_utcnow)


@runtime_checkable
class ObjectDetector(Protocol):
    """Pluggable detector (blueprint: start with one adapter, CPU/GPU later)."""

    name: str

    async def detect(self, frames: list[Frame]) -> list[Detection]: ...


class SizeClassifier:
    """Configurable size-based classes: motorcycle < car < truck < bus.

    A motion detector cannot honestly identify vehicle types; area buckets
    are an explicit, configurable MVP heuristic (documented as such).
    """

    def __init__(self, thresholds: list[tuple[float, str]] | None = None) -> None:
        # (max normalized-area, label), ascending; last label is the overflow.
        self._thresholds = thresholds or [
            (0.004, "motorcycle"),
            (0.015, "car"),
            (0.04, "truck"),
        ]
        self._overflow = "bus"
        for max_area, label in self._thresholds:
            if max_area <= 0 or not label:
                raise ValueError("thresholds need positive areas and labels")

    def __call__(self, area: float) -> str:
        for max_area, label in self._thresholds:
            if area <= max_area:
                return label
        return self._overflow


class MotionDetector:
    """Frame-difference blob detector with an adaptive background model."""

    name = "motion-detector/0.1.0"

    def __init__(
        self,
        *,
        threshold: int = 25,
        min_area: float = 0.0008,
        background_alpha: float = 0.05,
        classifier: SizeClassifier | None = None,
        confidence: float = 0.5,
    ) -> None:
        if not 0.0 < background_alpha <= 1.0:
            raise ValueError("background_alpha must be within (0, 1]")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be within [0, 1]")
        self._threshold = threshold
        self._min_area = min_area
        self._alpha = background_alpha
        self._classifier = classifier or SizeClassifier()
        self._confidence = confidence
        self._background: np.ndarray | None = None

    def _gray(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return image.mean(axis=2)
        return image.astype(np.float64)

    async def detect(self, frames: list[Frame]) -> list[Detection]:
        detections: list[Detection] = []
        for frame in frames:
            gray = self._gray(frame.image).astype(np.float64)
            if self._background is None:
                self._background = gray.copy()
                continue  # first frame only seeds the background
            mask = np.abs(gray - self._background) > self._threshold
            self._background = (
                self._alpha * gray + (1.0 - self._alpha) * self._background
            )
            height, width = mask.shape
            for x0, y0, x1, y1 in self._blobs(mask):
                area = ((x1 - x0) * (y1 - y0)) / float(height * width)
                if area < self._min_area:
                    continue
                detections.append(
                    Detection(
                        frame_id=frame.frame_id,
                        label=self._classifier(area),
                        confidence=self._confidence,
                        bbox=BoundingBox(
                            x=x0 / width,
                            y=y0 / height,
                            width=max((x1 - x0) / width, 1e-6),
                            height=max((y1 - y0) / height, 1e-6),
                        ),
                    )
                )
        return detections

    @staticmethod
    def _blobs(mask: np.ndarray) -> list[tuple[float, float, float, float]]:
        """4-connected components via BFS (frames in tests are small)."""
        height, width = mask.shape
        seen = np.zeros_like(mask, dtype=bool)
        blobs: list[tuple[float, float, float, float]] = []
        for sy in range(height):
            for sx in range(width):
                if not mask[sy, sx] or seen[sy, sx]:
                    continue
                stack = [(sy, sx)]
                seen[sy, sx] = True
                min_y = max_y = sy
                min_x = max_x = sx
                count = 0
                while stack:
                    cy, cx = stack.pop()
                    count += 1
                    min_y, max_y = min(min_y, cy), max(max_y, cy)
                    min_x, max_x = min(min_x, cx), max(max_x, cx)
                    for ny, nx in (
                        (cy - 1, cx),
                        (cy + 1, cx),
                        (cy, cx - 1),
                        (cy, cx + 1),
                    ):
                        if 0 <= ny < height and 0 <= nx < width:
                            if mask[ny, nx] and not seen[ny, nx]:
                                seen[ny, nx] = True
                                stack.append((ny, nx))
                if count > 0:
                    blobs.append((min_x, min_y, max_x + 1, max_y + 1))
        return blobs


class SequenceDetector:
    """Replays scripted per-frame detections — the controlled-traffic harness."""

    name = "sequence-detector/0.1.0"

    def __init__(self, script: dict[str, list[Detection]]) -> None:
        self._script = dict(script)

    async def detect(self, frames: list[Frame]) -> list[Detection]:
        out: list[Detection] = []
        for frame in frames:
            out.extend(self._script.get(frame.frame_id, []))
        return out
