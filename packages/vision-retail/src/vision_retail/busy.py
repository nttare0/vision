"""Busy-period analytics: bucket counts and flag the busy ones (§6.4).

Deterministic aggregation — no model in the loop. Buckets are floored to
a fixed grid in the sample's own timezone; with no explicit threshold a
bucket is busy when it is strictly above the mean (an average period is
never "busy").
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import fmean
from typing import Sequence

from vision_contracts import Event, Provenance, Severity

__all__ = ["BusyAnalysis", "BusyBucket", "BusyPeriodAnalyzer"]


@dataclass(frozen=True)
class BusyBucket:
    """One time bucket with its total count."""

    start: datetime
    end: datetime
    count: int


@dataclass(frozen=True)
class BusyAnalysis:
    """Result of a busy-period pass."""

    buckets: tuple[BusyBucket, ...]
    busy: tuple[BusyBucket, ...]
    peak: BusyBucket | None
    total: int


class BusyPeriodAnalyzer:
    """Aggregate (timestamp, count) samples into busy buckets."""

    name = "busy-period-analyzer/0.1.0"

    def __init__(
        self,
        *,
        source_id: str,
        bucket_minutes: int = 15,
        threshold: float | None = None,
        pipeline_version: str = "vision-retail/0.1.0",
    ) -> None:
        if bucket_minutes < 1:
            raise ValueError("bucket_minutes must be >= 1")
        if threshold is not None and threshold < 0:
            raise ValueError("threshold must be >= 0")
        if not source_id:
            raise ValueError("source_id is required")
        self._source_id = source_id
        self._bucket = timedelta(minutes=bucket_minutes)
        self._threshold = threshold
        self._pipeline_version = pipeline_version

    def _floor(self, ts: datetime) -> datetime:
        bucket_minutes = int(self._bucket.total_seconds() // 60)
        minutes = ts.hour * 60 + ts.minute
        start_minute = (minutes // bucket_minutes) * bucket_minutes
        return ts.replace(
            hour=start_minute // 60,
            minute=start_minute % 60,
            second=0,
            microsecond=0,
        )

    def analyze(self, samples: Sequence[tuple[datetime, int]]) -> BusyAnalysis:
        counts: dict[datetime, int] = {}
        for ts, count in samples:
            if count < 0:
                raise ValueError("counts must be >= 0")
            start = self._floor(ts)
            counts[start] = counts.get(start, 0) + count
        buckets = tuple(
            BusyBucket(
                start=start,
                end=start + self._bucket,
                count=counts[start],
            )
            for start in sorted(counts)
        )
        total = sum(b.count for b in buckets)
        if self._threshold is not None:
            cutoff = self._threshold
            busy = tuple(b for b in buckets if b.count >= cutoff)
        elif buckets:
            mean = fmean(b.count for b in buckets)
            busy = tuple(b for b in buckets if b.count > mean)
        else:
            busy = ()
        peak = max(buckets, key=lambda b: (b.count, -b.start.timestamp())) if buckets else None
        return BusyAnalysis(buckets=buckets, busy=busy, peak=peak, total=total)

    def build_event(self, analysis: BusyAnalysis) -> Event:
        """``busy_period`` event anchored on the peak bucket."""
        peak = analysis.peak
        if peak is None:
            raise ValueError("cannot build an event from an empty analysis")
        return Event(
            source_id=self._source_id,
            domain="retail",
            event_type="busy_period",
            started_at=peak.start,
            ended_at=peak.end,
            severity=Severity.INFO,
            summary=(
                f"Busy period recorded ({self.name}, uncalibrated): peak "
                f"{peak.count} across {len(analysis.buckets)} bucket(s), "
                f"{len(analysis.busy)} flagged busy."
            ),
            metrics={
                "peak_count": peak.count,
                "bucket_count": len(analysis.buckets),
                "busy_buckets": len(analysis.busy),
                "total": analysis.total,
                "calibrated": 0,
            },
            provenance=Provenance(
                pipeline_version=self._pipeline_version, detector=self.name
            ),
        )
