"""Counts grouped by time window and vehicle class (blueprint §6.3.4).

Deterministic metrics only: buckets, totals, CSV export and an
expected-vs-actual validator — the controlled test's \"known error
reporting\".
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, Field

__all__ = [
    "CountRecord",
    "TrafficAggregator",
    "TrafficReport",
    "ValidationIssue",
]


@dataclass(frozen=True)
class CountRecord:
    """One line crossing at one moment."""

    timestamp: datetime
    line: str
    direction: str
    label: str
    track_id: int


def _minute_key(timestamp: datetime) -> str:
    return timestamp.replace(second=0, microsecond=0).isoformat()


class TrafficReport(BaseModel):
    """Aggregated counts for a window: minute × line × direction × class."""

    window_start: datetime
    window_end: datetime
    rows: list[dict] = Field(default_factory=list)  # minute,line,direction,class,count
    totals_by_class: dict[str, int] = Field(default_factory=dict)
    totals_by_direction: dict[str, int] = Field(default_factory=dict)

    def count(
        self,
        *,
        label: str | None = None,
        direction: str | None = None,
        line: str | None = None,
        minute: str | None = None,
    ) -> int:
        total = 0
        for row in self.rows:
            if label is not None and row["class"] != label:
                continue
            if direction is not None and row["direction"] != direction:
                continue
            if line is not None and row["line"] != line:
                continue
            if minute is not None and row["minute"] != minute:
                continue
            total += row["count"]
        return total

    def to_csv(self) -> str:
        lines = ["minute,line,direction,class,count"]
        for row in self.rows:
            lines.append(
                f"{row['minute']},{row['line']},{row['direction']},"
                f"{row['class']},{row['count']}"
            )
        return "\n".join(lines) + "\n"

    def validate(self, expected: dict[tuple, int]) -> list[ValidationIssue]:
        """Compare against expected {(minute, line, direction, class): count}.

        Returns every mismatch — missing, unexpected and wrong counts — the
        controlled traffic test's known-error report.
        """
        actual = {
            (r["minute"], r["line"], r["direction"], r["class"]): r["count"]
            for r in self.rows
        }
        issues: list[ValidationIssue] = []
        for key, want in sorted(expected.items()):
            got = actual.get(key, 0)
            if got != want:
                issues.append(
                    ValidationIssue(
                        kind="missing" if got == 0 else "mismatch",
                        key=list(key),
                        expected=want,
                        actual=got,
                    )
                )
        for key, got in sorted(actual.items()):
            if key not in expected and got:
                issues.append(
                    ValidationIssue(
                        kind="unexpected",
                        key=list(key),
                        expected=0,
                        actual=got,
                    )
                )
        return issues


class ValidationIssue(BaseModel):
    kind: str  # missing | mismatch | unexpected
    key: list[str]
    expected: int
    actual: int


class TrafficAggregator:
    """Incrementally buckets crossing records into a windowed report."""

    def __init__(self) -> None:
        self._records: list[CountRecord] = []

    def add(self, record: CountRecord) -> None:
        self._records.append(record)

    def report(self, *, window_start: datetime, window_end: datetime) -> TrafficReport:
        buckets: dict[tuple, int] = {}
        by_class: dict[str, int] = {}
        by_direction: dict[str, int] = {}
        for record in self._records:
            if not window_start <= record.timestamp <= window_end:
                continue
            key = (
                _minute_key(record.timestamp),
                record.line,
                record.direction,
                record.label,
            )
            buckets[key] = buckets.get(key, 0) + 1
            by_class[record.label] = by_class.get(record.label, 0) + 1
            by_direction[record.direction] = (
                by_direction.get(record.direction, 0) + 1
            )
        rows = [
            {
                "minute": minute,
                "line": line,
                "direction": direction,
                "class": label,
                "count": count,
            }
            for (minute, line, direction, label), count in sorted(buckets.items())
        ]
        return TrafficReport(
            window_start=window_start,
            window_end=window_end,
            rows=rows,
            totals_by_class=dict(sorted(by_class.items())),
            totals_by_direction=dict(sorted(by_direction.items())),
        )
