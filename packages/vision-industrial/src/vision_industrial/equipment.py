"""Visible equipment-state changes (blueprint §6.5).

Per-area comparison of the current frame against a stored reference:
a visible change in an equipment area means a possible state change
(door opened, indicator flipped, material moved). Deterministic region
diffs shared with the retail shelf check — no model in the loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from PIL import Image
from vision_contracts import Event, Provenance, Region, Severity
from vision_core import region_mean_diff

__all__ = ["AreaState", "EquipmentState", "EquipmentStateMonitor"]


@dataclass(frozen=True)
class AreaState:
    """Change score for one named equipment area."""

    area: str
    score: float
    changed: bool


@dataclass(frozen=True)
class EquipmentState:
    """Outcome of one reference-vs-current pass."""

    areas: tuple[AreaState, ...]
    changed: bool
    overall: float


class EquipmentStateMonitor:
    """Watch named equipment areas for visible changes."""

    name = "equipment-state-monitor/0.1.0"

    def __init__(
        self,
        areas: dict[str, Region],
        *,
        source_id: str,
        threshold: float = 0.05,
        size: tuple[int, int] = (64, 64),
        pipeline_version: str = "vision-industrial/0.1.0",
    ) -> None:
        if not areas:
            raise ValueError("at least one equipment area is required")
        if any(not name.strip() for name in areas):
            raise ValueError("area names must be non-empty")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be within [0, 1]")
        if not source_id:
            raise ValueError("source_id is required")
        self._areas = dict(areas)
        self._source_id = source_id
        self._threshold = threshold
        self._size = size
        self._pipeline_version = pipeline_version

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def areas(self) -> dict[str, Region]:
        return dict(self._areas)

    def check(self, reference: Image.Image, current: Image.Image) -> EquipmentState:
        states: list[AreaState] = []
        for name, region in self._areas.items():
            score = region_mean_diff(reference, current, region=region, size=self._size)
            states.append(
                AreaState(
                    area=name,
                    score=round(score, 6),
                    changed=score >= self._threshold,
                )
            )
        overall = max((s.score for s in states), default=0.0)
        return EquipmentState(
            areas=tuple(states),
            changed=any(s.changed for s in states),
            overall=overall,
        )

    def build_event(self, state: EquipmentState, *, timestamp: datetime) -> Event:
        """``equipment_state`` event — WARNING when any area changed."""
        changed_areas = [s.area for s in state.areas if s.changed]
        summary = (
            f"Equipment state recorded ({self.name}): "
            + (
                f"visible change in {', '.join(changed_areas)} "
                f"(max score {state.overall:.3f})."
                if changed_areas
                else f"no visible change ({len(state.areas)} area(s) checked)."
            )
        )
        return Event(
            source_id=self._source_id,
            domain="industrial",
            event_type="equipment_state",
            started_at=timestamp,
            ended_at=timestamp,
            severity=Severity.WARNING if state.changed else Severity.INFO,
            summary=summary,
            metrics={
                "areas_checked": len(state.areas),
                "changed_areas": len(changed_areas),
                "max_score": state.overall,
                "threshold": self._threshold,
                "calibrated": 0,
            },
            provenance=Provenance(
                pipeline_version=self._pipeline_version, detector=self.name
            ),
        )
