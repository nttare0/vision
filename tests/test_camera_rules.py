"""Configurable zone/line rules (blueprint V-06, gap M3).

Proves the three layers: contract validation, engine transitions
(entry/exit/crossing with cooldowns and deterministic ids), and the
HTTP CRUD surface with audit — plus one integration case where a
running camera session (fake ffmpeg + fake detector) emits a persisted
zone_entry event.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from test_camera_events import CFG, _FakePipeline, _manager

from vision_api.runtime import build_app_from_env
from vision_contracts import (
    BoundingBox,
    CameraStatus,
    Detection,
    Provenance,
    Region,
    RuleConfig,
    RuleKind,
    RuleLine,
)
from vision_core.rules import RuleEngine
from vision_core.storage import (
    EventFilter,
    LocalMediaStorage,
    SqliteCameraRepository,
    SqliteEventRepository,
    SqliteRuleRepository,
)

TOKEN = "rule-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
WHOLE_FRAME = Region(x=0.0, y=0.0, width=1.0, height=1.0)


def _env(tmp_path) -> dict:
    return {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",
    }


def _det(
    label: str = "person",
    cx: float = 0.3,
    cy: float = 0.45,
    frame_id: str = "cam1:f0000",
    track: str | None = None,
) -> Detection:
    return Detection(
        frame_id=frame_id,
        label=label,
        confidence=0.9,
        bbox=BoundingBox(x=cx - 0.05, y=cy - 0.05, width=0.1, height=0.1),
        track_id=track,
    )


def _frame(data: bytes = b"\xff\xd8fakejpeg") -> SimpleNamespace:
    return SimpleNamespace(data=data)


def _zone_rule(**overrides) -> RuleConfig:
    base = dict(
        rule_id="r1",
        camera_id="cam1",
        name="lobby",
        kind=RuleKind.ZONE_ENTRY,
        region=WHOLE_FRAME,
        cooldown_s=60.0,
    )
    base.update(overrides)
    return RuleConfig(**base)


def _line_rule(**overrides) -> RuleConfig:
    base = dict(
        rule_id="r2",
        camera_id="cam1",
        name="gate",
        kind=RuleKind.LINE_CROSS,
        line=RuleLine(x1=0.5, y1=0.0, x2=0.5, y2=1.0, forward="in", backward="out"),
        cooldown_s=60.0,
    )
    base.update(overrides)
    return RuleConfig(**base)


def _engine(
    tmp_path,
    rules: list[RuleConfig],
    *,
    media: bool = True,
    status: CameraStatus | None = None,
) -> RuleEngine:
    tmp_path.mkdir(parents=True, exist_ok=True)
    return RuleEngine(
        camera_id="cam1",
        rules=rules,
        events=SqliteEventRepository(tmp_path / "events.db"),
        provenance=Provenance(pipeline_version="test/rules/0.1.0"),
        media=LocalMediaStorage(tmp_path / "media") if media else None,
        status=status,
    )


async def _stored(engine: RuleEngine, event_id: str):
    return await engine._events.get(event_id)  # noqa: SLF001


class TestRuleContract:
    def test_zone_rule_requires_region_and_rejects_line(self):
        with pytest.raises(ValueError, match="require a region"):
            RuleConfig(
                rule_id="r", camera_id="c", name="n", kind=RuleKind.ZONE_ENTRY
            )
        with pytest.raises(ValueError, match="must not set a line"):
            _zone_rule(line=RuleLine(x1=0.1, y1=0.0, x2=0.1, y2=1.0))

    def test_line_rule_requires_line_and_rejects_region(self):
        with pytest.raises(ValueError, match="require a line"):
            RuleConfig(rule_id="r", camera_id="c", name="n", kind=RuleKind.LINE_CROSS)
        with pytest.raises(ValueError, match="must not set a region"):
            _line_rule(region=WHOLE_FRAME)

    def test_unsafe_ids_rejected(self):
        with pytest.raises(ValueError, match="rule_id"):
            _zone_rule(rule_id="../etc")
        with pytest.raises(ValueError, match="camera_id"):
            _zone_rule(camera_id="has space")

    def test_severity_and_name_validated(self):
        with pytest.raises(ValueError, match="severity"):
            _zone_rule(severity="apocalyptic")
        with pytest.raises(ValueError, match="name"):
            _zone_rule(name="   ")

    def test_line_endpoints_and_directions_validated(self):
        with pytest.raises(ValueError, match="distinct"):
            _line_rule(
                line=RuleLine(x1=0.2, y1=0.2, x2=0.2, y2=0.2),
            )
        with pytest.raises(ValueError, match="differ"):
            _line_rule(
                line=RuleLine(x1=0.2, y1=0.0, x2=0.2, y2=1.0, forward="x", backward="x"),
            )


class TestRuleEngine:
    async def test_zone_entry_emits_persisted_warning_event(self, tmp_path):
        engine = _engine(tmp_path, [_zone_rule()])
        emitted = await engine.evaluate(_frame(), [_det()], now=T0)
        assert len(emitted) == 1
        event = emitted[0]
        assert event.event_id == "rule:r1:zone_entry:w0".replace(
            "w0", f"w{int(T0.timestamp() // 60)}"
        )
        assert event.event_id.startswith("rule:r1:zone_entry:w")
        assert event.source_id == "cam1"
        assert event.event_type == "zone_entry"
        assert event.severity.value == "warning"
        assert event.metrics["entries"] == 1
        assert event.metrics["inside"] == 1
        assert "entered zone 'lobby'" in event.summary
        assert event.detections and event.detections[0].label == "person"
        # persisted, not just returned
        stored = await _stored(engine, event.event_id)
        assert stored is not None and stored.event_id == event.event_id

    async def test_cooldown_suppresses_same_kind_not_other_kind(self, tmp_path):
        engine = _engine(tmp_path, [_zone_rule()])
        first = await engine.evaluate(_frame(), [_det()], now=T0)
        assert len(first) == 1
        # zone empties → exit is a DIFFERENT kind: own cooldown → emits
        # (need an exit rule too — add both rules here)
        engine2 = _engine(
            tmp_path / "b",
            [_zone_rule(), _zone_rule(rule_id="r9", kind=RuleKind.ZONE_EXIT)],
        )
        await engine2.evaluate(_frame(), [_det()], now=T0)
        exit_events = await engine2.evaluate(_frame(), [], now=T0 + timedelta(seconds=1))
        assert [e.event_type for e in exit_events] == ["zone_exit"]
        # re-entry within cooldown → suppressed (state still advances)
        suppressed = await engine2.evaluate(
            _frame(), [_det()], now=T0 + timedelta(seconds=2)
        )
        assert suppressed == []
        # after cooldown the next entry emits, in a later bucket
        allowed = await engine2.evaluate(
            _frame(), [], now=T0 + timedelta(seconds=61)
        )
        assert [e.event_type for e in allowed] == ["zone_exit"]
        later = await engine2.evaluate(
            _frame(), [_det()], now=T0 + timedelta(seconds=62)
        )
        assert [e.event_type for e in later] == ["zone_entry"]
        assert later[0].event_id != first[0].event_id

    async def test_line_crossing_detects_direction(self, tmp_path):
        engine = _engine(tmp_path, [_line_rule()])
        # first frame only seeds the previous position
        assert await engine.evaluate(_frame(), [_det(cx=0.7)], now=T0) == []
        # move across the line (right → left = forward "in")
        crossed = await engine.evaluate(_frame(), [_det(cx=0.3)], now=T0 + timedelta(seconds=1))
        assert len(crossed) == 1
        event = crossed[0]
        assert event.event_type == "line_cross"
        assert event.metrics["crossings"] == 1
        assert event.metrics["in"] == 1
        assert "(in)" in event.summary
        # staying on the same side never fires
        assert (
            await engine.evaluate(
                _frame(), [_det(cx=0.25)], now=T0 + timedelta(seconds=2)
            )
            == []
        )

    async def test_label_filter_and_disabled_rules(self, tmp_path):
        engine = _engine(tmp_path, [_zone_rule(label="person")])
        # only cars in the zone → nothing
        assert await engine.evaluate(_frame(), [_det(label="car")], now=T0) == []
        # person now → entry
        assert len(await engine.evaluate(_frame(), [_det()], now=T0)) == 1

        off = _engine(tmp_path / "off", [_zone_rule(enabled=False)])
        assert await off.evaluate(_frame(), [_det()], now=T0) == []

    async def test_evidence_frame_and_status_counters(self, tmp_path):
        status = CameraStatus(camera_id="cam1", state="starting")
        engine = _engine(tmp_path, [_zone_rule()], status=status)
        payload = b"\xff\xd8evidence"
        emitted = await engine.evaluate(_frame(payload), [_det()], now=T0)
        assert len(emitted) == 1
        refs = emitted[0].asset_refs
        assert refs and refs[0].startswith("asset://rules/cam1/r1/")
        stored = await _stored(engine, emitted[0].event_id)
        assert stored is not None and stored.asset_refs == refs
        # stored bytes round-trip through media storage
        media = LocalMediaStorage(tmp_path / "media")
        assert await media.get(refs[0]) == payload
        # health counters bump like camera observation events
        assert status.events_emitted == 1
        assert status.last_event_at == T0

    async def test_load_preserves_state_and_drops_removed_rules(self, tmp_path):
        engine = _engine(tmp_path, [_zone_rule()])
        await engine.evaluate(_frame(), [_det()], now=T0)  # now inside
        engine.load([])  # all rules removed
        assert await engine.evaluate(_frame(), [], now=T0 + timedelta(seconds=1)) == []
        engine.load([_zone_rule()])  # rule returns: state was dropped → inside again
        reentry = await engine.evaluate(
            _frame(), [_det()], now=T0 + timedelta(seconds=2)
        )
        # fresh state means "was outside" → entry fires (cooldown was
        # dropped with the rule too)
        assert [e.event_type for e in reentry] == ["zone_entry"]


class TestRuleRepository:
    async def test_roundtrip_and_camera_filter(self, tmp_path):
        repo = SqliteRuleRepository(tmp_path / "rules.db")
        rule = _zone_rule()
        await repo.upsert(rule)
        assert await repo.get("r1") == rule
        assert await repo.list(camera_id="cam1") == [rule]
        assert await repo.list(camera_id="other") == []
        assert await repo.list() == [rule]
        await repo.upsert(rule.model_copy(update={"name": "reception"}))
        assert (await repo.get("r1")).name == "reception"
        assert await repo.delete("r1") is True
        assert await repo.delete("r1") is False
        assert await repo.get("r1") is None


class TestRuleRoutes:
    @staticmethod
    def _client(tmp_path) -> httpx.AsyncClient:
        app = build_app_from_env(_env(tmp_path))
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    async def test_crud_over_http_with_audit(self, tmp_path):
        client = self._client(tmp_path)
        # a camera must exist first
        created_cam = await client.post(
            "/api/v1/cameras", json=CFG.model_dump(mode="json"), headers=AUTH
        )
        assert created_cam.status_code == 201, created_cam.text

        rule = _zone_rule()
        body = rule.model_dump(mode="json")

        anon = await client.get("/api/v1/rules")
        assert anon.status_code in (401, 403)

        created = await client.post("/api/v1/rules", json=body, headers=AUTH)
        assert created.status_code == 201, created.text
        assert created.json()["rule_id"] == "r1"

        dup = await client.post("/api/v1/rules", json=body, headers=AUTH)
        assert dup.status_code == 409

        orphan = await client.post(
            "/api/v1/rules",
            json=_zone_rule(rule_id="rx", camera_id="nope").model_dump(mode="json"),
            headers=AUTH,
        )
        assert orphan.status_code == 404

        listed = await client.get("/api/v1/rules", params={"camera_id": "cam1"}, headers=AUTH)
        assert listed.status_code == 200
        assert [r["rule_id"] for r in listed.json()] == ["r1"]

        got = await client.get("/api/v1/rules/r1", headers=AUTH)
        assert got.status_code == 200 and got.json()["name"] == "lobby"

        mismatch = await client.put(
            "/api/v1/rules/r1", json={**body, "rule_id": "other"}, headers=AUTH
        )
        assert mismatch.status_code == 422

        renamed = await client.put(
            "/api/v1/rules/r1",
            json={**body, "name": "reception"},
            headers=AUTH,
        )
        assert renamed.status_code == 200 and renamed.json()["name"] == "reception"

        missing = await client.get("/api/v1/rules/nope", headers=AUTH)
        assert missing.status_code == 404

        deleted = await client.delete("/api/v1/rules/r1", headers=AUTH)
        assert deleted.status_code == 204
        assert (await client.get("/api/v1/rules/r1", headers=AUTH)).status_code == 404
        assert (await client.delete("/api/v1/rules/r1", headers=AUTH)).status_code == 404

        audit = await client.get("/api/v1/audit", headers=AUTH)
        assert audit.status_code == 200
        actions = [entry["action"] for entry in audit.json()]
        assert "rule.create" in actions
        assert "rule.update" in actions
        assert "rule.delete" in actions


class TestRulesWithCamera:
    async def test_reload_rules_applies_to_live_engine(self, tmp_path):
        """Rule edits reach a running session without a restart."""
        from vision_core.cameras import CameraManager

        events = SqliteEventRepository(tmp_path / "events.db")
        rule_repo = SqliteRuleRepository(tmp_path / "rules.db")
        manager = CameraManager(
            SqliteCameraRepository(tmp_path / "cameras.db"),
            events=events,
            rule_repo=rule_repo,
        )
        await manager.register(CFG)
        # seed a live engine as _run would
        engine = _engine(tmp_path / "eng", [_zone_rule()])
        manager._engines["cam1"] = engine  # noqa: SLF001
        # stored rules changed over HTTP → reload → new rule fires
        await rule_repo.upsert(_zone_rule())
        await rule_repo.upsert(_zone_rule(rule_id="r2", kind=RuleKind.ZONE_EXIT))
        await manager.reload_rules("cam1")
        emitted = await engine.evaluate(_frame(), [_det()], now=T0)
        # r1 (entry) fires on first frame; r2 (exit) has nothing to exit yet
        assert [e.event_type for e in emitted] == ["zone_entry"]
        emptied = await engine.evaluate(_frame(), [], now=T0 + timedelta(seconds=1))
        assert [e.event_type for e in emptied] == ["zone_exit"]

    async def test_running_camera_persists_zone_entry_event(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "50")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.02")
        manager, events, _media, _log = _manager(
            tmp_path, monkeypatch, interval=0.25,
            detect_factory=_FakePipeline,
            rule_repo=SqliteRuleRepository(tmp_path / "rules.db"),
        )
        rule_repo = manager.rule_repo
        assert rule_repo is not None
        await rule_repo.upsert(_zone_rule())  # whole-frame zone
        await manager.register(CFG)
        await manager.start("cam1")

        async def _rule_event():
            found = await events.list(
                EventFilter(source_id="cam1", event_type="zone_entry")
            )
            return found

        event = None
        for _ in range(100):
            found = await _rule_event()
            if found:
                event = found[0]
                break
            await asyncio.sleep(0.05)
        assert event is not None, "zone_entry never persisted"
        assert event.event_id.startswith("rule:r1:zone_entry:w")
        assert event.metrics["entries"] >= 1

        await manager.stop_all()



class TestPerTrackAnalytics:
    """V-14 (audit finding 04): per-track zone/line state.

    Concurrent objects must produce independent, direction-correct
    transitions instead of only the first detection driving a rule.
    """

    async def test_two_tracks_cross_line_in_opposite_directions(self, tmp_path):
        engine = _engine(tmp_path, [_line_rule()])
        # seed both tracks on opposite sides of the x=0.5 line
        seed = await engine.evaluate(
            _frame(),
            [_det(cx=0.7, track="1"), _det(cx=0.3, track="2")],
            now=T0,
        )
        assert seed == []
        # same frame: track1 right->left ("in"), track2 left->right ("out")
        crossed = await engine.evaluate(
            _frame(),
            [_det(cx=0.3, track="1"), _det(cx=0.7, track="2")],
            now=T0 + timedelta(seconds=1),
        )
        assert len(crossed) == 2, "each track crossing emits its own event"
        by_track = {}
        for event in crossed:
            assert ":t" in event.event_id
            tid = event.event_id.split(":t", 1)[1].split(":w", 1)[0]
            by_track[tid] = event
        assert set(by_track) == {"1", "2"}
        first, second = by_track["1"], by_track["2"]
        # correct, independent directions
        assert first.metrics["in"] == 1 and first.metrics.get("out") is None
        assert second.metrics["out"] == 1 and second.metrics.get("in") is None
        assert "(in)" in first.summary and "(out)" in second.summary
        assert "[track 1]" in first.summary
        # distinct rows, per-track identity on the detections, both stored
        assert first.event_id != second.event_id
        assert [d.track_id for d in first.detections] == ["1"]
        assert [d.track_id for d in second.detections] == ["2"]
        assert await _stored(engine, first.event_id) is not None
        assert await _stored(engine, second.event_id) is not None

    async def test_zone_entry_and_exit_are_per_track(self, tmp_path):
        region = Region(x=0.1, y=0.1, width=0.3, height=0.3)
        engine = _engine(
            tmp_path,
            [
                _zone_rule(region=region),
                _zone_rule(rule_id="r9", kind=RuleKind.ZONE_EXIT, region=region),
            ],
        )
        # A enters alone -> one entry (tracked)
        first = await engine.evaluate(_frame(), [_det(cx=0.2, cy=0.2, track="1")], now=T0)
        assert [e.event_type for e in first] == ["zone_entry"]
        assert ":t1:" in first[0].event_id

        # B enters while A stays -> a SECOND, independent entry (old
        # aggregate semantics would swallow it)
        second = await engine.evaluate(
            _frame(),
            [_det(cx=0.2, cy=0.2, track="1"), _det(cx=0.3, cy=0.3, track="2")],
            now=T0 + timedelta(seconds=1),
        )
        assert [e.event_type for e in second] == ["zone_entry"]
        assert ":t2:" in second[0].event_id

        # A steps outside while B remains -> exit(A) only, inside=1
        third = await engine.evaluate(
            _frame(),
            [_det(cx=0.7, cy=0.7, track="1"), _det(cx=0.3, cy=0.3, track="2")],
            now=T0 + timedelta(seconds=2),
        )
        exits_t1 = [e for e in third if e.event_type == "zone_exit"]
        assert len(exits_t1) == 1
        assert ":t1:" in exits_t1[0].event_id
        assert exits_t1[0].metrics["inside"] == 1

        # B leaves too -> exit(B), zone now empty
        fourth = await engine.evaluate(
            _frame(),
            [_det(cx=0.7, cy=0.7, track="1"), _det(cx=0.8, cy=0.8, track="2")],
            now=T0 + timedelta(seconds=3),
        )
        exits_t2 = [e for e in fourth if e.event_type == "zone_exit"]
        assert len(exits_t2) == 1
        assert ":t2:" in exits_t2[0].event_id
        assert exits_t2[0].metrics["inside"] == 0

        # four distinct stored rows, one per transition
        ids = {
            e.event_id
            for batch in (first, second, third, fourth)
            for e in batch
        }
        assert len(ids) == 4

    async def test_track_state_expires(self, tmp_path):
        from vision_core.rules import TRACK_STATE_TTL

        engine = _engine(tmp_path, [_line_rule()])
        await engine.evaluate(_frame(), [_det(cx=0.7, track="1")], now=T0)
        assert ("r2", "1") in engine._prev  # noqa: SLF001
        # after the TTL the stale history is dropped...
        late = T0 + timedelta(seconds=TRACK_STATE_TTL + 1)
        await engine.evaluate(_frame(), [_det(cx=0.3, track="1")], now=late)
        # ...so a fresh position merely re-seeds: no ghost crossing from
        # a minute-old centroid, and no unbounded state growth
        assert ("r2", "1") not in engine._seen or engine._seen[("r2", "1")] == late.timestamp()  # noqa: SLF001
        # crossing with the re-seeded position needs one more frame
        crossed = await engine.evaluate(
            _frame(), [_det(cx=0.7, track="1")], now=late + timedelta(seconds=1)
        )
        # re-seeded at `late` (left side), now right side -> crossing
        assert len(crossed) == 1
        assert ":t1:" in crossed[0].event_id

    async def test_two_new_tracks_entering_same_frame_emit_separately(
        self, tmp_path
    ):
        """Per-track keys: two NEW tracks entering one region in the SAME
        frame each produce their own event (no cross-track suppression)."""
        region = Region(x=0.1, y=0.1, width=0.3, height=0.3)
        engine = _engine(tmp_path, [_zone_rule(region=region)])
        events = await engine.evaluate(
            _frame(),
            [_det(cx=0.2, cy=0.2, track="1"), _det(cx=0.25, cy=0.25, track="2")],
            now=T0,
        )
        assert [e.event_type for e in events] == ["zone_entry", "zone_entry"]
        ids = [e.event_id for e in events]
        assert len(set(ids)) == 2, "both entries must be delivered with unique ids"
        assert any(":t1:" in i for i in ids)
        assert any(":t2:" in i for i in ids)

    async def test_mixed_tracked_and_untracked_frame(self, tmp_path):
        """Tracked objects get per-track handling; id-less detections
        keep the aggregate fallback — in the same frame."""
        engine = _engine(tmp_path, [_line_rule()])
        await engine.evaluate(
            _frame(),
            [_det(cx=0.7, track="1"), _det(cx=0.7)],  # untracked seeded too
            now=T0,
        )
        crossed = await engine.evaluate(
            _frame(),
            [_det(cx=0.3, track="1"), _det(cx=0.3)],
            now=T0 + timedelta(seconds=1),
        )
        # one tracked event (id carries :t1:) + one legacy event (no :t)
        assert len(crossed) == 2
        tracked = [e for e in crossed if ":t1:" in e.event_id]
        legacy = [e for e in crossed if ":t1:" not in e.event_id]
        assert len(tracked) == 1 and len(legacy) == 1
        assert [d.track_id for d in tracked[0].detections] == ["1"]
        assert all(d.track_id is None for d in legacy[0].detections)


class TestCooldownContract:
    """cooldown_s semantics: 0 = no cooldown, sub-second rejected (P3)."""

    def test_zero_is_valid_and_means_no_cooldown(self):
        rule = _zone_rule(cooldown_s=0.0)
        assert rule.cooldown_s == 0.0

    def test_subsecond_cooldown_rejected(self):
        with pytest.raises(ValueError, match="cooldown_s"):
            _zone_rule(cooldown_s=0.5)

    def test_negative_cooldown_rejected(self):
        with pytest.raises(ValueError):
            _zone_rule(cooldown_s=-1.0)

    def test_one_second_boundary_accepted(self):
        assert _zone_rule(cooldown_s=1.0).cooldown_s == 1.0

    async def test_zero_cooldown_reemits_immediately(self, tmp_path):
        engine = _engine(tmp_path, [_zone_rule(cooldown_s=0.0)])
        first = await engine.evaluate(_frame(), [_det()], now=T0)
        assert len(first) == 1
        # leave the zone (no exit rule → no event, state advances)
        assert await engine.evaluate(_frame(), [], now=T0 + timedelta(seconds=1)) == []
        # re-enter within any cooldown window → a 60 s rule would
        # suppress this; cooldown 0 must emit again
        second = await engine.evaluate(_frame(), [_det()], now=T0 + timedelta(seconds=2))
        assert len(second) == 1
        # distinct 1 s id buckets keep the two events separately stored
        assert second[0].event_id != first[0].event_id
