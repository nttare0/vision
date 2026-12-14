"""Industrial domain tests: PPE, zones, equipment state, inspections (§6.5)."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
INDUSTRIAL_SRC = REPO_ROOT / "packages" / "vision-industrial" / "src"
for p in (str(CONTRACTS_SRC), str(CORE_SRC), str(INDUSTRIAL_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_contracts import BoundingBox, Detection, Event, Region, Severity  # noqa: E402
from vision_core import CentroidTracker  # noqa: E402
from vision_industrial import (  # noqa: E402
    CheckItem,
    ChecklistRun,
    EquipmentStateMonitor,
    InspectionChecklist,
    PPChecker,
    RestrictedZone,
    ZoneMonitor,
)

T0 = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)


def det(x: float, y: float, label: str = "person", size: float = 0.1) -> Detection:
    return Detection(
        frame_id="frame-1",
        bbox=BoundingBox(
            x=max(0.0, x - size / 2),
            y=max(0.0, y - size / 2),
            width=size,
            height=size,
        ),
        label=label,
        confidence=0.9,
    )


def _frame(color: int, box: tuple[int, int, int, int] | None = None) -> Image.Image:
    img = Image.new("L", (64, 64), color)
    if box:
        ImageDraw.Draw(img).rectangle(box, fill=255 - color)
    return img


class TestPPE:
    def test_compliant_frame(self):
        checker = PPChecker(source_id="line-1", required=("hard_hat", "safety_vest"))
        # gear centers inside the person's box (worn, not nearby)
        audit = checker.check(
            [
                det(0.5, 0.5, "person", size=0.4),
                det(0.5, 0.35, "hard_hat", size=0.08),   # head area
                det(0.5, 0.5, "safety_vest", size=0.2),  # torso area
            ]
        )
        assert audit.persons == 1
        assert audit.compliant == 1
        assert audit.violations == ()

    def test_missing_item_is_violation(self):
        checker = PPChecker(source_id="line-1", required=("hard_hat", "safety_vest"))
        audit = checker.check(
            [
                det(0.5, 0.5, "person", size=0.4),
                det(0.5, 0.35, "hard_hat", size=0.08),
            ]
        )
        assert audit.compliant == 0
        assert len(audit.violations) == 1
        assert audit.violations[0].missing == ("safety_vest",)

    def test_gear_outside_person_does_not_count(self):
        checker = PPChecker(source_id="line-1", required=("hard_hat",))
        # hat next to the person, center outside their box
        audit = checker.check(
            [det(0.5, 0.5, "person", size=0.1), det(0.9, 0.9, "hard_hat", size=0.05)]
        )
        assert audit.violations[0].missing == ("hard_hat",)

    def test_event_severity_and_summary(self):
        checker = PPChecker(source_id="line-1", required=("hard_hat",))
        clean = checker.check([det(0.5, 0.5, "person", size=0.4),
                               det(0.5, 0.35, "hard_hat", size=0.08)])
        event = checker.build_event(clean, timestamp=T0)
        assert isinstance(event, Event)
        assert event.domain == "industrial"
        assert event.event_type == "ppe_compliance"
        assert event.severity == Severity.INFO
        assert event.metrics["calibrated"] == 0
        dirty = checker.check([det(0.5, 0.5, "person", size=0.4)])
        event2 = checker.build_event(dirty, timestamp=T0)
        assert event2.severity == Severity.WARNING
        assert "hard_hat" in event2.summary
        assert event2.metrics["violations"] == 1

    def test_config_validation(self):
        with pytest.raises(ValueError, match="required"):
            PPChecker(source_id="x", required=())
        with pytest.raises(ValueError, match="unique"):
            PPChecker(source_id="x", required=("hard_hat", "hard_hat"))


def _zone(name: str, x: float = 0.6) -> RestrictedZone:
    return RestrictedZone(name=name, x=x, y=0.0, width=0.4, height=1.0)


class TestZones:
    async def test_entry_then_stay_does_not_recount(self):
        monitor = ZoneMonitor(
            (_zone("tank-1"),),
            source_id="yard-1",
            tracker=CentroidTracker(max_distance=1.0),
        )
        # appears outside, walks in, stays
        await monitor.observe([det(0.2, 0.5)], T0)
        s2 = await monitor.observe([det(0.7, 0.5)], T0 + timedelta(seconds=5))
        assert len(s2[0].entered) == 1
        assert s2[0].inside == 1
        assert s2[0].entries_total == 1
        s3 = await monitor.observe([det(0.8, 0.5)], T0 + timedelta(seconds=10))
        assert s3[0].entered == ()  # still inside — no re-count
        assert s3[0].entries_total == 1

    async def test_leave_and_reenter_counts_again(self):
        monitor = ZoneMonitor(
            (_zone("tank-1"),),
            source_id="yard-1",
            tracker=CentroidTracker(max_distance=1.0),
        )
        await monitor.observe([det(0.2, 0.5)], T0)
        await monitor.observe([det(0.7, 0.5)], T0 + timedelta(seconds=5))  # enter
        await monitor.observe([det(0.2, 0.5)], T0 + timedelta(seconds=10))  # leave
        s = await monitor.observe([det(0.7, 0.5)], T0 + timedelta(seconds=15))  # re-enter
        assert len(s[0].entered) == 1
        assert s[0].entries_total == 2

    async def test_events_only_for_zones_with_entries(self):
        monitor = ZoneMonitor(
            (_zone("tank-1", x=0.6), _zone("vault", x=0.0)),
            source_id="yard-1",
            tracker=CentroidTracker(max_distance=1.0),
        )
        # track appears inside tank-1 (right side); vault (x < 0.4) sees nothing
        snapshots = await monitor.observe([det(0.8, 0.5)], T0)
        events = monitor.events_for(snapshots, timestamp=T0)
        assert len(events) == 1  # only tank-1 fired
        assert "tank-1" in events[0].summary
        assert events[0].severity == Severity.WARNING
        assert events[0].event_type == "zone_entry"
        # no movement → no new entries → no new events
        snapshots2 = await monitor.observe([det(0.8, 0.5)], T0 + timedelta(seconds=5))
        assert monitor.events_for(snapshots2, timestamp=T0) == []

    def test_config_validation(self):
        with pytest.raises(ValueError, match="zone"):
            ZoneMonitor((), source_id="x")
        with pytest.raises(ValueError, match="unique"):
            ZoneMonitor((_zone("a"), _zone("a")), source_id="x")
        with pytest.raises(Exception):
            RestrictedZone(name="  ", x=0.1, y=0.1, width=0.2, height=0.2)


class TestEquipment:
    def test_identical_frames_no_change(self):
        monitor = EquipmentStateMonitor(
            {"press-1": Region(x=0, y=0, width=1, height=1)},
            source_id="cell-1",
        )
        state = monitor.check(_frame(100), _frame(100))
        assert state.changed is False
        assert state.overall == pytest.approx(0.0)
        event = monitor.build_event(state, timestamp=T0)
        assert event.severity == Severity.INFO
        assert event.metrics["changed_areas"] == 0

    def test_change_in_one_area_warns(self):
        monitor = EquipmentStateMonitor(
            {
                "press-1": Region(x=0.0, y=0.0, width=0.5, height=1.0),
                "conveyor": Region(x=0.5, y=0.0, width=0.5, height=1.0),
            },
            source_id="cell-1",
            threshold=0.02,
        )
        reference = _frame(100)
        current = _frame(100, box=(0, 0, 31, 63))  # left half changed
        state = monitor.check(reference, current)
        assert state.changed is True
        press, conveyor = state.areas
        assert press.changed is True
        assert conveyor.changed is False
        event = monitor.build_event(state, timestamp=T0)
        assert event.severity == Severity.WARNING
        assert event.metrics["changed_areas"] == 1
        assert "press-1" in event.summary
        assert event.metrics["calibrated"] == 0

    def test_config_validation(self):
        with pytest.raises(ValueError, match="area"):
            EquipmentStateMonitor({}, source_id="x")
        with pytest.raises(ValueError, match="threshold"):
            EquipmentStateMonitor(
                {"a": Region(x=0, y=0, width=1, height=1)},
                source_id="x",
                threshold=1.5,
            )


def _checklist() -> InspectionChecklist:
    return InspectionChecklist(
        name="daily-line-check",
        items=(
            CheckItem(id="guards", description="Machine guards in place"),
            CheckItem(id="labels", description="Safety labels legible"),
            CheckItem(id="spill", description="No spills"),
        ),
    )


class TestInspection:
    def test_complete_run_scores_full_marks(self):
        run = ChecklistRun(_checklist(), source_id="cell-1", started_at=T0)
        assert run.remaining == ("guards", "labels", "spill")
        run.record("guards", ok=True)
        run.record("labels", ok=True, note="all clear")
        run.record("spill", ok=True)
        assert run.complete
        assert len(run.results) == 3
        event = run.build_event(completed_at=T0 + timedelta(minutes=7))
        assert event.event_type == "inspection_completed"
        assert event.domain == "industrial"
        assert event.severity == Severity.INFO
        assert event.metrics == {
            "items": 3,
            "passed": 3,
            "failed": 0,
            "score": 100.0,
            "calibrated": 0,
        }
        assert event.ended_at - event.started_at == timedelta(minutes=7)

    def test_failure_lowers_score_and_warns(self):
        run = ChecklistRun(_checklist(), source_id="cell-1", started_at=T0)
        run.record("guards", ok=True)
        run.record("labels", ok=False, note="faded")
        run.record("spill", ok=True)
        event = run.build_event(completed_at=T0 + timedelta(minutes=5))
        assert event.severity == Severity.WARNING
        assert event.metrics["failed"] == 1
        assert event.metrics["score"] == 66.7
        assert "labels" in event.summary

    def test_append_once_and_unknown_item(self):
        run = ChecklistRun(_checklist(), source_id="cell-1", started_at=T0)
        run.record("guards", ok=True)
        with pytest.raises(ValueError, match="append-once"):
            run.record("guards", ok=False)
        with pytest.raises(KeyError, match="unknown"):
            run.record("brakes", ok=True)

    def test_incomplete_cannot_build_event(self):
        run = ChecklistRun(_checklist(), source_id="cell-1", started_at=T0)
        run.record("guards", ok=True)
        with pytest.raises(ValueError, match="incomplete"):
            run.build_event(completed_at=T0)

    def test_checklist_validation(self):
        with pytest.raises(ValueError, match="at least one"):
            InspectionChecklist(name="x", items=())
        with pytest.raises(ValueError, match="unique"):
            InspectionChecklist(
                name="x",
                items=(CheckItem(id="a", description="d"), CheckItem(id="a", description="d2")),
            )
