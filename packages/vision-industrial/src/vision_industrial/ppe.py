"""PPE compliance checks from detections (blueprint §6.5).

Deterministic presence matching: a person detection must be accompanied
by the required gear detections (e.g. hard hat, safety vest) whose
centers fall inside the person's bounding box. No model decides here —
the detector proposes, this rule engine audits.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from vision_contracts import BoundingBox, Detection, Event, Provenance, Severity

__all__ = ["PPAudit", "PPChecker", "PPViolation"]


@dataclass(frozen=True)
class PPViolation:
    """One person missing required gear."""

    person_bbox: BoundingBox
    missing: tuple[str, ...]


@dataclass(frozen=True)
class PPAudit:
    """Outcome of one PPE pass over a frame's detections."""

    persons: int
    compliant: int
    violations: tuple[PPViolation, ...]


def _center(bbox: BoundingBox) -> tuple[float, float]:
    return (bbox.x + bbox.width / 2.0, bbox.y + bbox.height / 2.0)


def _contains(outer: BoundingBox, point: tuple[float, float]) -> bool:
    px, py = point
    return (
        outer.x <= px <= outer.x + outer.width
        and outer.y <= py <= outer.y + outer.height
    )


class PPChecker:
    """Audit person detections against required PPE labels."""

    name = "ppe-checker/0.1.0"

    def __init__(
        self,
        *,
        source_id: str,
        required: tuple[str, ...],
        pipeline_version: str = "vision-industrial/0.1.0",
    ) -> None:
        if not required:
            raise ValueError("at least one required PPE label is needed")
        if any(not label.strip() for label in required):
            raise ValueError("PPE labels must be non-empty")
        if len(set(required)) != len(required):
            raise ValueError("PPE labels must be unique")
        if not source_id:
            raise ValueError("source_id is required")
        self._required = tuple(required)
        self._source_id = source_id
        self._pipeline_version = pipeline_version

    @property
    def required(self) -> tuple[str, ...]:
        return self._required

    def check(self, detections: list[Detection]) -> PPAudit:
        persons = [d for d in detections if d.label == "person"]
        gear = [d for d in detections if d.label in self._required]
        violations: list[PPViolation] = []
        compliant = 0
        for person in persons:
            found: set[str] = set()
            for item in gear:
                # gear is worn on the person: item center inside person box
                if _contains(person.bbox, _center(item.bbox)):
                    found.add(item.label)
            missing = tuple(
                label for label in self._required if label not in found
            )
            if missing:
                violations.append(
                    PPViolation(person_bbox=person.bbox, missing=missing)
                )
            else:
                compliant += 1
        return PPAudit(
            persons=len(persons),
            compliant=compliant,
            violations=tuple(violations),
        )

    def build_event(self, audit: PPAudit, *, timestamp: datetime) -> Event:
        """``ppe_compliance`` event — WARNING when anyone is non-compliant."""
        missing_bits = sorted(
            {label for v in audit.violations for label in v.missing}
        )
        summary = (
            f"PPE compliance recorded ({self.name}): "
            f"{audit.compliant}/{audit.persons} compliant"
            + (f", missing {', '.join(missing_bits)}." if missing_bits else ".")
        )
        return Event(
            source_id=self._source_id,
            domain="industrial",
            event_type="ppe_compliance",
            started_at=timestamp,
            ended_at=timestamp,
            severity=(
                Severity.WARNING if audit.violations else Severity.INFO
            ),
            summary=summary,
            metrics={
                "persons": audit.persons,
                "compliant": audit.compliant,
                "violations": len(audit.violations),
                "calibrated": 0,
            },
            provenance=Provenance(
                pipeline_version=self._pipeline_version, detector=self.name
            ),
        )
