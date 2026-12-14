"""Shelf/planogram change detection via deterministic image diffs (§6.4).

Where cameras and lighting permit, a shelf is compared against a stored
reference frame: per-region mean absolute difference (normalized 0..1).
No LLM, no learned model — the score is exactly what changed on the
shelf, which keeps the check auditable and cheap.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from PIL import Image, ImageChops, ImageStat
from pydantic import BaseModel, Field, model_validator
from vision_contracts import Event, Provenance, Severity

__all__ = ["ShelfChange", "ShelfChangeDetector", "ShelfRegion", "RegionScore"]


class ShelfRegion(BaseModel):
    """Normalized rectangle (0..1) of shelf to compare."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)

    model_config = {"frozen": True}

    @model_validator(mode="after")
    def _fits_frame(self) -> "ShelfRegion":
        if self.x + self.width > 1.0 or self.y + self.height > 1.0:
            raise ValueError("shelf region must fit inside the frame")
        return self


@dataclass(frozen=True)
class RegionScore:
    """Change score for one region (0 = identical, 1 = maximally different)."""

    region: ShelfRegion
    score: float


@dataclass(frozen=True)
class ShelfChange:
    """Outcome of one reference-vs-current comparison."""

    changed: bool
    overall: float
    regions: tuple[RegionScore, ...]


class ShelfChangeDetector:
    """Compare a shelf reference against the current frame."""

    name = "shelf-change-detector/0.1.0"

    def __init__(
        self,
        *,
        source_id: str,
        threshold: float = 0.05,
        regions: tuple[ShelfRegion, ...] = (),
        size: tuple[int, int] = (64, 64),
        pipeline_version: str = "vision-retail/0.1.0",
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be within [0, 1]")
        if size[0] < 1 or size[1] < 1:
            raise ValueError("size must be positive")
        if not source_id:
            raise ValueError("source_id is required")
        self._source_id = source_id
        self._threshold = threshold
        self._regions = regions or (ShelfRegion(x=0, y=0, width=1, height=1),)
        self._size = size
        self._pipeline_version = pipeline_version

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def regions(self) -> tuple[ShelfRegion, ...]:
        return self._regions

    def check(self, reference: Image.Image, current: Image.Image) -> ShelfChange:
        """Score the current frame against the reference."""
        ref = reference.convert("L").resize(self._size)
        cur = current.convert("L").resize(self._size)
        width, height = self._size
        scores: list[RegionScore] = []
        for region in self._regions:
            left = min(int(region.x * width), width - 1)
            upper = min(int(region.y * height), height - 1)
            right = min(max(int((region.x + region.width) * width), left + 1), width)
            lower = min(max(int((region.y + region.height) * height), upper + 1), height)
            box = (left, upper, right, lower)
            diff = ImageChops.difference(ref.crop(box), cur.crop(box))
            score = ImageStat.Stat(diff).mean[0] / 255.0
            scores.append(RegionScore(region=region, score=round(score, 6)))
        overall = max((s.score for s in scores), default=0.0)
        return ShelfChange(
            changed=overall >= self._threshold,
            overall=overall,
            regions=tuple(scores),
        )

    def build_event(
        self, change: ShelfChange, *, timestamp: datetime
    ) -> Event:
        """``shelf_change`` event for one comparison."""
        worst = max(change.regions, key=lambda s: s.score, default=None)
        return Event(
            source_id=self._source_id,
            domain="retail",
            event_type="shelf_change",
            started_at=timestamp,
            ended_at=timestamp,
            severity=Severity.WARNING if change.changed else Severity.INFO,
            summary=(
                f"Shelf change {'detected' if change.changed else 'not detected'} "
                f"({self.name}, score {change.overall:.3f} vs threshold "
                f"{self._threshold:.3f}"
                + (
                    f", worst region x={worst.region.x} y={worst.region.y})."
                    if worst is not None
                    else "."
                )
            ),
            metrics={
                "score": change.overall,
                "threshold": self._threshold,
                "changed": 1 if change.changed else 0,
                "regions_scored": len(change.regions),
                "calibrated": 0,
            },
            provenance=Provenance(
                pipeline_version=self._pipeline_version, detector=self.name
            ),
        )
