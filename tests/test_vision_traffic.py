"""Tests for the traffic module: detection, tracking, counting, reports."""

import csv
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAFFIC_SRC = REPO_ROOT / "packages" / "vision-traffic" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(CONTRACTS_SRC), str(TRAFFIC_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_contracts import BoundingBox, Detection  # noqa: E402
from vision_traffic import (  # noqa: E402
    CentroidTracker,
    CountingLine,
    Frame,
    IntervalWindow,
    MotionDetector,
    SequenceDetector,
    SizeClassifier,
    TrafficAggregator,
    TrafficAnalyzer,
    crossing_direction,
)
from vision_traffic.aggregate import CountRecord  # noqa: E402

UTC = timezone.utc


def _ts(hour: int, minute: int, second: int) -> datetime:
    return datetime(2026, 12, 14, hour, minute, second, tzinfo=UTC)


def _frame(frame_id: str, ts: datetime) -> Frame:
    return Frame(
        frame_id=frame_id,
        image=np.zeros((48, 64), dtype=np.uint8),
        timestamp=ts,
    )


def _det(
    frame_id: str,
    x: float,
    y: float,
    *,
    label: str = "car",
    width: float = 0.04,
    height: float = 0.04,
) -> Detection:
    return Detection(
        frame_id=frame_id,
        label=label,
        confidence=1.0,
        bbox=BoundingBox(x=x, y=y, width=width, height=height),
    )


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
class TestMotionDetector:
    async def test_detects_moving_square_with_size_label(self):
        detector = MotionDetector()
        background = np.zeros((48, 64), dtype=np.uint8)
        moving = background.copy()
        moving[10:20, 30:40] = 255  # 10×10 blob = 100/3072 ≈ 0.033 → truck
        await detector.detect([_frame("f0", _ts(12, 0, 0))])
        dets = await detector.detect(
            [
                Frame(
                    frame_id="f1",
                    image=moving,
                    timestamp=_ts(12, 0, 1),
                )
            ]
        )
        assert len(dets) == 1
        det = dets[0]
        assert det.label == "truck"
        assert det.bbox.x == pytest.approx(30 / 64)
        assert det.bbox.y == pytest.approx(10 / 48)

    async def test_static_scene_detects_nothing(self):
        detector = MotionDetector()
        flat = np.full((48, 64), 40, dtype=np.uint8)
        await detector.detect(
            [Frame(frame_id="f0", image=flat, timestamp=_ts(12, 0, 0))]
        )
        dets = await detector.detect(
            [Frame(frame_id="f1", image=flat.copy(), timestamp=_ts(12, 0, 1))]
        )
        assert dets == []

    async def test_min_area_filters_noise(self):
        detector = MotionDetector(min_area=0.5)  # nothing can reach 50% of frame
        background = np.zeros((48, 64), dtype=np.uint8)
        moving = background.copy()
        moving[0:4, 0:4] = 255
        await detector.detect([_frame("f0", _ts(12, 0, 0))])
        dets = await detector.detect(
            [Frame(frame_id="f1", image=moving, timestamp=_ts(12, 0, 1))]
        )
        assert dets == []

    def test_size_classifier_thresholds(self):
        classify = SizeClassifier(
            thresholds=[(0.004, "motorcycle"), (0.015, "car"), (0.04, "truck")]
        )
        assert classify(0.002) == "motorcycle"
        assert classify(0.01) == "car"
        assert classify(0.03) == "truck"
        assert classify(0.2) == "bus"  # overflow class

    def test_size_classifier_rejects_bad_config(self):
        with pytest.raises(ValueError):
            SizeClassifier(thresholds=[(0.0, "car")])


# --------------------------------------------------------------------------- #
# Tracker
# --------------------------------------------------------------------------- #
class TestCentroidTracker:
    async def test_stable_id_across_frames(self):
        tracker = CentroidTracker()
        first = await tracker.update([_det("f0", 0.4, 0.2)])
        second = await tracker.update([_det("f1", 0.42, 0.2)])
        assert first[0].track_id == second[0].track_id
        assert second[0].observations == 2

    async def test_distant_object_gets_new_id(self):
        tracker = CentroidTracker(max_distance=0.05)
        a = await tracker.update([_det("f0", 0.1, 0.1)])
        b = await tracker.update([_det("f1", 0.5, 0.5)])
        # old track lingers as a ghost (missed) while the new object gets a new id
        assert len(b) == 2
        assert {o.track_id for o in b} - {a[0].track_id} != set()

    async def test_miss_tolerance_then_reap(self):
        tracker = CentroidTracker(max_missed=2)
        await tracker.update([_det("f0", 0.4, 0.2)])
        await tracker.update([])
        survived = await tracker.update([])
        assert len(survived) == 1
        assert survived[0].missed == 2
        await tracker.update([])  # third miss exceeds max_missed=2
        assert tracker.active_ids == set()


# --------------------------------------------------------------------------- #
# Counting lines
# --------------------------------------------------------------------------- #
class TestCountingLine:
    def test_config_validation(self):
        with pytest.raises(ValueError):
            CountingLine(name="bad", x1=0.5, y1=0.5, x2=0.5, y2=0.5)
        with pytest.raises(ValueError):
            CountingLine(
                name="bad", x1=0.1, y1=0.0, x2=0.9, y2=1.0, forward="x", backward="x"
            )

    def test_direction_by_side_transition(self):
        # vertical line x=0.5: side = 0.5 - x  (left of line = positive)
        line = CountingLine(
            name="main", x1=0.5, y1=0.0, x2=0.5, y2=1.0,
            forward="westbound", backward="eastbound",
        )
        assert line.side((0.4, 0.5)) > 0
        assert line.side((0.6, 0.5)) < 0
        # left → right (x grows) = eastbound = backward; right → left = westbound
        assert crossing_direction(line, (0.48, 0.5), (0.52, 0.5)) == "eastbound"
        assert crossing_direction(line, (0.52, 0.5), (0.48, 0.5)) == "westbound"
        # same side, no movement, or on-line jitter → no crossing
        assert crossing_direction(line, (0.40, 0.5), (0.48, 0.5)) is None
        assert crossing_direction(line, (0.52, 0.5), (0.52, 0.5)) is None
        assert crossing_direction(line, (0.50, 0.4), (0.50, 0.6)) is None


# --------------------------------------------------------------------------- #
# Aggregation, CSV, validation
# --------------------------------------------------------------------------- #
class TestAggregation:
    def _agg(self) -> TrafficAggregator:
        agg = TrafficAggregator()
        agg.add(CountRecord(_ts(12, 0, 10), "main", "eastbound", "car", 1))
        agg.add(CountRecord(_ts(12, 0, 40), "main", "eastbound", "car", 2))
        agg.add(CountRecord(_ts(12, 1, 5), "main", "westbound", "truck", 3))
        agg.add(CountRecord(_ts(13, 0, 5), "main", "eastbound", "car", 4))  # outside
        return agg

    def test_report_buckets_and_window(self):
        report = self._agg().report(
            window_start=_ts(12, 0, 0), window_end=_ts(12, 1, 59)
        )
        assert report.count(label="car") == 2
        assert report.count(label="truck") == 1
        assert report.count(direction="eastbound") == 2
        assert report.totals_by_class == {"car": 2, "truck": 1}
        assert report.totals_by_direction == {"eastbound": 2, "westbound": 1}

    def test_csv_roundtrip(self):
        report = self._agg().report(
            window_start=_ts(12, 0, 0), window_end=_ts(13, 0, 59)
        )
        rows = list(csv.DictReader(io.StringIO(report.to_csv())))
        assert len(rows) == 3
        assert {"minute", "line", "direction", "class", "count"} == set(rows[0])
        assert sum(int(r["count"]) for r in rows) == 4

    def test_validation_reports_known_errors(self):
        report = self._agg().report(
            window_start=_ts(12, 0, 0), window_end=_ts(12, 1, 59)
        )
        minute = "2026-12-14T12:00:00+00:00"
        exact = {(minute, "main", "eastbound", "car"): 2}
        assert report.validate(exact)[0].kind == "unexpected"  # truck row extra
        truck_minute = "2026-12-14T12:01:00+00:00"
        exact[(truck_minute, "main", "westbound", "truck")] = 1
        assert report.validate(exact) == []

        wrong = dict(exact)
        wrong[(minute, "main", "eastbound", "car")] = 5
        issues = report.validate(wrong)
        assert len(issues) == 1
        assert issues[0].kind == "mismatch"
        assert issues[0].expected == 5
        assert issues[0].actual == 2

        missing = {(minute, "main", "eastbound", "bus"): 1}
        issues = report.validate(missing)
        assert {i.kind for i in issues} == {"missing", "unexpected"}


# --------------------------------------------------------------------------- #
# Analyzer — the controlled traffic test (blueprint Phase 7 acceptance)
# --------------------------------------------------------------------------- #
class TestTrafficAnalyzer:
    def _controlled_setup(self) -> tuple[TrafficAnalyzer, SequenceDetector]:
        """Five vehicles eastbound, one truck westbound, across two minutes."""
        def trip(frame_ids, xs, y, *, label="car", width=0.04):
            out = {}
            for fid, x in zip(frame_ids, xs):
                out[fid] = [_det(fid, x, y, label=label, width=width)]
            return out

        script: dict[str, list[Detection]] = {}
        # minute 1: three cars + one motorcycle eastbound, one truck westbound
        for y in (0.10, 0.25, 0.40):
            for fid, dets in trip(["m1a", "m1b", "m1c"], [0.40, 0.46, 0.52], y).items():
                script.setdefault(fid, []).extend(dets)
        for fid, dets in trip(["m1a", "m1b", "m1c"], [0.40, 0.46, 0.52], 0.95, label="motorcycle").items():
            script.setdefault(fid, []).extend(dets)
        for fid, dets in trip(["m1a", "m1b", "m1c"], [0.64, 0.55, 0.46], 0.55, label="truck", width=0.06).items():
            script.setdefault(fid, []).extend(dets)
        # minute 2: one car + one motorcycle eastbound
        for fid, dets in trip(["m2a", "m2b", "m2c"], [0.40, 0.46, 0.52], 0.70).items():
            script.setdefault(fid, []).extend(dets)
        for fid, dets in trip(["m2a", "m2b", "m2c"], [0.40, 0.46, 0.52], 0.80, label="motorcycle").items():
            script.setdefault(fid, []).extend(dets)

        detector = SequenceDetector(script)
        analyzer = TrafficAnalyzer(
            detector=detector,
            tracker=CentroidTracker(max_distance=0.1, max_missed=3),
            lines=[
                CountingLine(
                    name="main",
                    x1=0.5, y1=0.0, x2=0.5, y2=1.0,
                    forward="westbound", backward="eastbound",
                )
            ],
            source_id="camera_789",
        )
        return analyzer, detector

    async def test_controlled_traffic_counts_validate_exactly(self):
        analyzer, _ = self._controlled_setup()
        timeline = [
            ("m1a", _ts(12, 0, 10)),
            ("m1b", _ts(12, 0, 30)),
            ("m1c", _ts(12, 0, 50)),
            ("m2a", _ts(12, 1, 10)),
            ("m2b", _ts(12, 1, 30)),
            ("m2c", _ts(12, 1, 50)),
        ]
        crossings = []
        for fid, ts in timeline:
            crossings.extend(await analyzer.process_frame(_frame(fid, ts)))

        # crossings happen exactly on the third frame of each trip:
        # minute 1: 3 cars + motorcycle eastbound, truck westbound (5)
        # minute 2: 1 car + motorcycle eastbound (2)
        assert len(crossings) == 7

        report = analyzer.report(
            window_start=_ts(12, 0, 0), window_end=_ts(12, 1, 59)
        )
        assert report.totals_by_class == {"car": 4, "motorcycle": 2, "truck": 1}
        assert report.totals_by_direction == {"eastbound": 6, "westbound": 1}

        expected = {
            ("2026-12-14T12:00:00+00:00", "main", "eastbound", "car"): 3,
            ("2026-12-14T12:00:00+00:00", "main", "eastbound", "motorcycle"): 1,
            ("2026-12-14T12:00:00+00:00", "main", "westbound", "truck"): 1,
            ("2026-12-14T12:01:00+00:00", "main", "eastbound", "car"): 1,
            ("2026-12-14T12:01:00+00:00", "main", "eastbound", "motorcycle"): 1,
        }
        # validated counts with zero issues; a planted error is reported
        assert report.validate(expected) == []
        broken = dict(expected)
        broken[("2026-12-14T12:00:00+00:00", "main", "eastbound", "car")] = 9
        issues = report.validate(broken)
        assert len(issues) == 1
        assert issues[0].kind == "mismatch"
        assert issues[0].actual == 3

    async def test_jitter_across_line_counts_each_direction_once(self):
        analyzer = TrafficAnalyzer(
            detector=SequenceDetector({}),
            tracker=CentroidTracker(max_distance=0.1),
            lines=[
                CountingLine(
                    name="main", x1=0.5, y1=0.0, x2=0.5, y2=1.0,
                    forward="westbound", backward="eastbound",
                )
            ],
            source_id="cam",
        )
        # east, west, east again — one count per direction for this track
        xs = [0.40, 0.46, 0.52, 0.46, 0.52]
        for i, x in enumerate(xs):
            detector = analyzer._detector  # scripted via frames below
            script = {f"f{i}": [_det(f"f{i}", x, 0.5)]}
            analyzer._detector = SequenceDetector(script)
            await analyzer.process_frame(_frame(f"f{i}", _ts(12, i, 0)))
        report = analyzer.report(window_start=_ts(12, 0, 0), window_end=_ts(12, 59, 59))
        assert report.count(direction="eastbound") == 1
        assert report.count(direction="westbound") == 1

    async def test_interval_event_matches_blueprint_example(self):
        analyzer, detector = self._controlled_setup()
        for fid, ts in [
            ("m1a", _ts(12, 0, 10)),
            ("m1b", _ts(12, 0, 30)),
            ("m1c", _ts(12, 0, 50)),
        ]:
            await analyzer.process_frame(_frame(fid, ts))
        event = analyzer.build_interval_event(
            IntervalWindow(start=_ts(12, 0, 0), end=_ts(12, 0, 59))
        )
        assert event.domain == "traffic"
        assert event.event_type == "vehicle_count_interval"
        assert event.source_id == "camera_789"
        assert event.metrics["cars"] == 3
        assert event.metrics["motorcycles"] == 1
        assert event.metrics["trucks"] == 1
        assert event.metrics["calibrated"] == 0  # no calibration → no speed
        assert event.provenance.detector == detector.name
        assert "uncalibrated" in event.summary
        assert event.started_at == _ts(12, 0, 0)
        assert event.ended_at == _ts(12, 0, 59)

    def test_analyzer_requires_lines_and_source(self):
        with pytest.raises(ValueError, match="counting line"):
            TrafficAnalyzer(
                detector=SequenceDetector({}),
                tracker=CentroidTracker(),
                lines=[],
                source_id="cam",
            )
        with pytest.raises(ValueError, match="source_id"):
            TrafficAnalyzer(
                detector=SequenceDetector({}),
                tracker=CentroidTracker(),
                lines=[
                    CountingLine(name="l", x1=0.2, y1=0.0, x2=0.8, y2=1.0)
                ],
                source_id="",
            )
