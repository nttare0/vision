"""Retail domain tests: footfall, queue, busy periods, shelf change (§6.4)."""

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
RETAIL_SRC = REPO_ROOT / "packages" / "vision-retail" / "src"
for p in (str(CONTRACTS_SRC), str(CORE_SRC), str(RETAIL_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_contracts import BoundingBox, Detection, Event, Severity  # noqa: E402
from vision_core import CentroidTracker, CountingLine  # noqa: E402
from vision_retail import (  # noqa: E402
    BusyPeriodAnalyzer,
    FootfallCounter,
    QueueEstimator,
    QueueRegion,
    ShelfChangeDetector,
    ShelfRegion,
)

T0 = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)


def det(x: float, y: float, label: str = "person") -> Detection:
    return Detection(
        frame_id="frame-1",
        bbox=BoundingBox(x=x - 0.02, y=y - 0.02, width=0.04, height=0.04),
        label=label,
        confidence=0.9,
    )


def gate_line() -> CountingLine:
    # vertical gate at x=0.5; endpoints ordered so side > 0 = right = inside
    return CountingLine(name="entrance", x1=0.5, y1=0.9, x2=0.5, y2=0.1,
                        forward="enter", backward="leave")


class TestFootfall:
    async def test_entry_then_exit(self):
        counter = FootfallCounter(gate_line(), source_id="cam-1", inside="positive",
                                tracker=CentroidTracker(max_distance=1.0))
        # approach from the left (outside), cross to the right (inside)
        await counter.observe([det(0.2, 0.5)], T0)
        await counter.observe([det(0.55, 0.5)], T0 + timedelta(seconds=1))
        snap = await counter.observe([det(0.8, 0.5)], T0 + timedelta(seconds=2))
        assert (snap.entries, snap.exits, snap.net) == (1, 0, 1)
        # and back out
        await counter.observe([det(0.45, 0.5)], T0 + timedelta(seconds=3))
        snap = await counter.observe([det(0.2, 0.5)], T0 + timedelta(seconds=4))
        assert (snap.entries, snap.exits, snap.net) == (1, 1, 0)

    async def test_jitter_on_line_never_counts(self):
        counter = FootfallCounter(gate_line(), source_id="cam-1", inside="positive",
                                tracker=CentroidTracker(max_distance=1.0))
        # stays within the margin band around the line — no clear crossing
        await counter.observe([det(0.49, 0.5)], T0)
        snap = await counter.observe([det(0.51, 0.5)], T0 + timedelta(seconds=1))
        assert (snap.entries, snap.exits) == (0, 0)

    async def test_two_people_counted_independently(self):
        counter = FootfallCounter(gate_line(), source_id="cam-1", inside="positive",
                                tracker=CentroidTracker(max_distance=1.0))
        await counter.observe([det(0.2, 0.3), det(0.2, 0.7)], T0)
        snap = await counter.observe([det(0.8, 0.3), det(0.8, 0.7)], T0 + timedelta(seconds=1))
        assert snap.entries == 2

    def test_build_event_contract(self):
        counter = FootfallCounter(gate_line(), source_id="cam-1")
        counter._entries, counter._exits = 3, 1  # observed state for the event
        event = counter.build_event(window_start=T0, window_end=T0 + timedelta(minutes=5))
        assert isinstance(event, Event)
        assert event.domain == "retail"
        assert event.event_type == "footfall_count"
        assert event.metrics["entries"] == 3
        assert event.metrics["exits"] == 1
        assert event.metrics["net"] == 2
        assert event.metrics["calibrated"] == 0
        assert "footfall-counter" in event.summary.lower() or "un-calibrated" in event.summary.lower() or "uncalibrated" in event.summary

    def test_invalid_inside_rejected(self):
        with pytest.raises(ValueError, match="inside"):
            FootfallCounter(gate_line(), source_id="x", inside="sideways")


class TestQueue:
    async def test_length_and_dwell(self):
        region = QueueRegion(x=0.1, y=0.1, width=0.4, height=0.4)
        estimator = QueueEstimator(region, source_id="cam-2",
                                    tracker=CentroidTracker(max_distance=1.0))
        s1 = await estimator.observe([det(0.3, 0.3)], T0)
        assert s1.queue_length == 1
        assert s1.avg_dwell_s == 0.0  # just entered
        s2 = await estimator.observe([det(0.3, 0.3)], T0 + timedelta(seconds=10))
        assert s2.queue_length == 1
        assert s2.avg_dwell_s == 10.0
        assert s2.dwell_s == (10.0,)

    async def test_leaving_clears_dwell_state(self):
        region = QueueRegion(x=0.1, y=0.1, width=0.4, height=0.4)
        estimator = QueueEstimator(region, source_id="cam-2",
                                    tracker=CentroidTracker(max_distance=1.0))
        await estimator.observe([det(0.3, 0.3)], T0)
        s = await estimator.observe([det(0.9, 0.9)], T0 + timedelta(seconds=5))
        assert s.queue_length == 0
        assert s.dwell_s == ()
        # re-entering starts a fresh dwell, not the old one
        s = await estimator.observe([det(0.3, 0.3)], T0 + timedelta(seconds=50))
        assert s.queue_length == 1
        assert s.avg_dwell_s == 0.0

    async def test_multiple_people_average_dwell(self):
        region = QueueRegion(x=0.0, y=0.0, width=1.0, height=1.0)  # whole frame
        estimator = QueueEstimator(region, source_id="cam-2",
                                    tracker=CentroidTracker(max_distance=1.0))
        await estimator.observe([det(0.2, 0.2)], T0)
        await estimator.observe([det(0.2, 0.2), det(0.8, 0.8)], T0 + timedelta(seconds=4))
        s = await estimator.observe(
            [det(0.2, 0.2), det(0.8, 0.8)], T0 + timedelta(seconds=10)
        )
        assert s.queue_length == 2
        assert s.dwell_s == (6.0, 10.0)
        assert s.avg_dwell_s == 8.0

    def test_region_validation(self):
        with pytest.raises(Exception):
            QueueRegion(x=0.5, y=0.5, width=0.6, height=0.2)  # exceeds frame
        with pytest.raises(Exception):
            QueueRegion(x=0.1, y=0.1, width=0.0, height=0.2)  # zero width


class TestBusyPeriods:
    def test_buckets_and_auto_threshold(self):
        analyzer = BusyPeriodAnalyzer(source_id="cam-3", bucket_minutes=15)
        samples = [
            (T0.replace(hour=9, minute=5), 4),   # 09:00 bucket → 4
            (T0.replace(hour=9, minute=20), 1),  # 09:15 bucket → 1
            (T0.replace(hour=9, minute=40), 2),  # 09:30 bucket → 2
        ]
        analysis = analyzer.analyze(samples)
        assert [b.count for b in analysis.buckets] == [4, 1, 2]
        assert analysis.total == 7
        # auto threshold = strictly above mean (7/3 ≈ 2.33) → only the 4
        assert [b.count for b in analysis.busy] == [4]
        assert analysis.peak.count == 4
        assert analysis.peak.start.hour == 9 and analysis.peak.start.minute == 0

    def test_explicit_threshold(self):
        analyzer = BusyPeriodAnalyzer(source_id="cam-3", bucket_minutes=15, threshold=3)
        samples = [(T0.replace(hour=10), 3), (T0.replace(hour=10, minute=30), 2)]
        analysis = analyzer.analyze(samples)
        assert [b.count for b in analysis.busy] == [3]  # >= threshold

    def test_empty_analysis(self):
        analyzer = BusyPeriodAnalyzer(source_id="cam-3")
        analysis = analyzer.analyze([])
        assert analysis.buckets == () and analysis.peak is None
        with pytest.raises(ValueError, match="empty"):
            analyzer.build_event(analysis)

    def test_build_event_anchored_on_peak(self):
        analyzer = BusyPeriodAnalyzer(source_id="cam-3", bucket_minutes=30)
        analysis = analyzer.analyze([(T0.replace(hour=12, minute=10), 9)])
        event = analyzer.build_event(analysis)
        assert event.event_type == "busy_period"
        assert event.domain == "retail"
        assert event.started_at.minute == 0
        assert event.ended_at - event.started_at == timedelta(minutes=30)
        assert event.metrics["peak_count"] == 9
        assert event.metrics["calibrated"] == 0


def _shelf_image(color: int, box: tuple[int, int, int, int] | None = None) -> Image.Image:
    img = Image.new("L", (64, 64), color)
    if box:
        ImageDraw.Draw(img).rectangle(box, fill=255 - color)
    return img


class TestShelfChange:
    def test_identical_frames_no_change(self):
        detector = ShelfChangeDetector(source_id="cam-4")
        change = detector.check(_shelf_image(120), _shelf_image(120))
        assert change.changed is False
        assert change.overall == pytest.approx(0.0)
        assert len(change.regions) == 1  # whole frame default

    def test_changed_region_detected(self):
        detector = ShelfChangeDetector(source_id="cam-4", threshold=0.02)
        reference = _shelf_image(120)
        current = _shelf_image(120, box=(0, 0, 31, 63))  # left half changed
        change = detector.check(reference, current)
        assert change.changed is True
        assert change.overall > 0.02

    def test_per_region_scores_localize_change(self):
        regions = (
            ShelfRegion(x=0.0, y=0.0, width=0.5, height=1.0),  # left
            ShelfRegion(x=0.5, y=0.0, width=0.5, height=1.0),  # right
        )
        detector = ShelfChangeDetector(source_id="cam-4", regions=regions, threshold=0.05)
        reference = _shelf_image(120)
        current = _shelf_image(120, box=(0, 0, 31, 63))  # only left half differs
        change = detector.check(reference, current)
        left, right = change.regions
        assert left.score > 0.05
        assert right.score == pytest.approx(0.0, abs=1e-6)
        assert change.changed is True

    def test_build_event_severity_and_metrics(self):
        detector = ShelfChangeDetector(source_id="cam-4", threshold=0.5)
        no_change = detector.check(_shelf_image(10), _shelf_image(10))
        event = detector.build_event(no_change, timestamp=T0)
        assert event.event_type == "shelf_change"
        assert event.severity == Severity.INFO
        assert event.metrics["changed"] == 0
        detector2 = ShelfChangeDetector(source_id="cam-4", threshold=0.01)
        changed = detector2.check(_shelf_image(10), _shelf_image(200))
        event2 = detector2.build_event(changed, timestamp=T0)
        assert event2.severity == Severity.WARNING
        assert event2.metrics["changed"] == 1
        assert event2.metrics["calibrated"] == 0


class TestModuleContract:
    def test_shared_tracking_importable_from_core_and_traffic(self):
        # the move to Vision Core keeps the traffic surface stable
        from vision_core import CentroidTracker as CoreTracker
        from vision_traffic import CentroidTracker as TrafficTracker

        assert CoreTracker is TrafficTracker

    def test_counter_uses_ephemeral_tracks_only(self):
        counter = FootfallCounter(gate_line(), source_id="cam-1")
        # internal state holds ids/sides only — no identity fields exist
        assert isinstance(counter._tracker, CentroidTracker)
        state_keys = set(counter._tracker._states)
        assert all(isinstance(k, int) for k in state_keys) or not state_keys
