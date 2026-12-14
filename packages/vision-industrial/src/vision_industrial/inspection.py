"""Inspection checklists and audit events (blueprint §6.5).

A checklist is fixed data; a run records each item's result and finishes
with an ``inspection_completed`` audit event (score + failures). The
record is append-once: results cannot be overwritten, so the audit trail
stays trustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from vision_contracts import Event, Provenance, Severity

__all__ = ["CheckItem", "ChecklistRun", "InspectionChecklist", "ItemResult"]


@dataclass(frozen=True)
class CheckItem:
    """One checklist item."""

    id: str
    description: str


@dataclass(frozen=True)
class ItemResult:
    """Recorded outcome for one item."""

    item_id: str
    ok: bool
    note: str = ""


class InspectionChecklist:
    """A fixed set of inspection items with unique ids."""

    def __init__(self, *, name: str, items: tuple[CheckItem, ...]) -> None:
        if not name.strip():
            raise ValueError("checklist name must be non-empty")
        if not items:
            raise ValueError("checklist needs at least one item")
        ids = [item.id for item in items]
        if any(not i.strip() for i in ids):
            raise ValueError("item ids must be non-empty")
        if len(set(ids)) != len(ids):
            raise ValueError("item ids must be unique")
        self.name = name
        self.items = items

    def item(self, item_id: str) -> CheckItem:
        for item in self.items:
            if item.id == item_id:
                return item
        raise KeyError(f"unknown checklist item: {item_id!r}")


class ChecklistRun:
    """Append-once recording of one inspection run."""

    def __init__(
        self,
        checklist: InspectionChecklist,
        *,
        source_id: str,
        started_at: datetime,
        pipeline_version: str = "vision-industrial/0.1.0",
    ) -> None:
        if not source_id:
            raise ValueError("source_id is required")
        self._checklist = checklist
        self._source_id = source_id
        self._started_at = started_at
        self._pipeline_version = pipeline_version
        self._results: dict[str, ItemResult] = {}

    @property
    def checklist(self) -> InspectionChecklist:
        return self._checklist

    @property
    def results(self) -> tuple[ItemResult, ...]:
        return tuple(
            self._results[item.id]
            for item in self._checklist.items
            if item.id in self._results
        )

    @property
    def remaining(self) -> tuple[str, ...]:
        return tuple(
            item.id
            for item in self._checklist.items
            if item.id not in self._results
        )

    def record(self, item_id: str, *, ok: bool, note: str = "") -> ItemResult:
        self._checklist.item(item_id)  # raises for unknown ids
        if item_id in self._results:
            raise ValueError(
                f"item {item_id!r} already recorded — results are append-once"
            )
        result = ItemResult(item_id=item_id, ok=ok, note=note)
        self._results[item_id] = result
        return result

    @property
    def complete(self) -> bool:
        return not self.remaining

    def build_event(self, *, completed_at: datetime) -> Event:
        """``inspection_completed`` audit event (requires all items)."""
        if not self.complete:
            raise ValueError(
                f"inspection incomplete: {len(self.remaining)} item(s) left"
            )
        results = self.results
        passed = sum(1 for r in results if r.ok)
        failed = [r.item_id for r in results if not r.ok]
        return Event(
            source_id=self._source_id,
            domain="industrial",
            event_type="inspection_completed",
            started_at=self._started_at,
            ended_at=completed_at,
            severity=Severity.WARNING if failed else Severity.INFO,
            summary=(
                f"Inspection '{self._checklist.name}' completed: "
                f"{passed}/{len(results)} passed"
                + (f" (failed: {', '.join(failed)})." if failed else ".")
            ),
            metrics={
                "items": len(results),
                "passed": passed,
                "failed": len(failed),
                "score": round(100.0 * passed / len(results), 1),
                "calibrated": 0,
            },
            provenance=Provenance(
                pipeline_version=self._pipeline_version,
                detector="inspection-checklist/0.1.0",
            ),
        )
