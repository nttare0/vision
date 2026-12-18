"""One-way HA → headless sync (M5, V-10).

Golden-tests the timeline→Event mapping (contract-validated), the
bounded best-effort transport, config gating, and the timeline
integration: a broken sync must never break the timeline write.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock, patch

from custom_components.llmvision.headless_sync import (
    PIPELINE_VERSION,
    _PENDING,
    build_event_payload,
    schedule_sync,
    sync_event,
)
from vision_contracts import Event as ContractEvent

UTC = timezone.utc
NOW = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
END = NOW + timedelta(seconds=4)


def _payload(**overrides):
    base = dict(
        uid="0b70d7c8-1f4a-4a4e-9d0e-6b8f5f2a1c3e",
        title="Person on driveway",
        description="delivery expected",
        start=NOW,
        end=END,
        camera_name="Driveway",
        category="people",
        label="person",
    )
    base.update(overrides)
    return build_event_payload(**base)


# ==================== payload mapping ====================


class TestBuildEventPayload:
    def test_golden_mapping(self):
        """Exact canonical Event JSON — the idempotent ingest shape."""
        assert _payload() == {
            "event_id": "0b70d7c8-1f4a-4a4e-9d0e-6b8f5f2a1c3e",
            "source_id": "Driveway",
            "domain": "universal",
            "event_type": "person",
            "started_at": "2026-12-10T12:00:00+00:00",
            "ended_at": "2026-12-10T12:00:04+00:00",
            "severity": "info",
            "summary": "Person on driveway: delivery expected",
            "metrics": {},
            "asset_refs": [],
            "detections": [],
            "provenance": {"pipeline_version": PIPELINE_VERSION},
        }

    def test_payload_validates_against_contract(self):
        """The mapped dict must be ingestible by the headless Event model."""
        payload = _payload()
        event = ContractEvent(**payload)
        assert event.event_id == payload["event_id"]
        assert event.provenance.pipeline_version == PIPELINE_VERSION
        assert event.detections == []
        assert event.acked_at is None

    def test_optional_fields_fall_back(self):
        """No camera/label/description still yields a valid payload."""
        payload = _payload(
            camera_name="",
            label="",
            category="",
            description="",
            end=None,
        )
        assert payload["source_id"] == "home-assistant"
        assert payload["event_type"] == "ha_event"
        assert payload["summary"] == "Person on driveway"
        assert payload["ended_at"] is None
        ContractEvent(**payload)

    def test_event_type_prefers_label_then_category(self):
        assert _payload(label="", category="motion")["event_type"] == "motion"


# ==================== transport ====================


class _FakeResponse:
    def __init__(self, status):
        self.status = status


class _FakeSession:
    def __init__(self, status=202, error=None):
        self.status = status
        self.error = error
        self.calls = []

    async def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.error is not None:
            raise self.error
        return _FakeResponse(self.status)


class TestSyncEvent:
    async def test_posts_to_idempotent_ingest_with_bearer(self):
        session = _FakeSession(status=202)
        assert await sync_event(session, "http://headless:8080", "tok", _payload())
        url, kwargs = session.calls[0]
        assert url == "http://headless:8080/api/v1/events"
        assert kwargs["headers"] == {"Authorization": "Bearer tok"}
        assert kwargs["json"]["event_id"] == _payload()["event_id"]
        assert kwargs["timeout"] == 5.0

    async def test_trailing_slash_normalized(self):
        session = _FakeSession(status=202)
        await sync_event(session, "http://headless:8080/", "tok", _payload())
        assert session.calls[0][0] == "http://headless:8080/api/v1/events"

    async def test_non_2xx_is_false_not_raise(self):
        session = _FakeSession(status=401)
        assert await sync_event(session, "http://h", "bad", _payload()) is False

    async def test_exception_is_false_not_raise(self):
        session = _FakeSession(error=ConnectionError("refused"))
        assert await sync_event(session, "http://h", "tok", _payload()) is False


# ==================== scheduling / config gating ====================


def _timeline_event():
    return Mock(
        uid="ev-1",
        title="Motion",
        description="",
        start=NOW,
        end=END,
        camera_name="Garden",
        category="",
        label="motion",
    )


def _entry(data):
    return Mock(data=data)


class TestScheduleSync:
    async def test_no_url_is_noop(self):
        session = _FakeSession()
        with patch(
            "custom_components.llmvision.headless_sync.async_get_clientsession",
            return_value=session,
        ), patch(
            "custom_components.llmvision.headless_sync.sync_event",
            new_callable=AsyncMock,
        ) as sync_mock:
            schedule_sync(Mock(), _timeline_event(), _entry({"provider": "Settings"}))
            await asyncio.sleep(0)
            sync_mock.assert_not_awaited()
        assert not _PENDING

    async def test_configured_schedules_bounded_task(self):
        sync_mock = AsyncMock(return_value=True)
        with patch(
            "custom_components.llmvision.headless_sync.async_get_clientsession",
            return_value=_FakeSession(),
        ), patch(
            "custom_components.llmvision.headless_sync.sync_event", new=sync_mock
        ):
            schedule_sync(
                Mock(),
                _timeline_event(),
                _entry({"headless_url": "http://h:8080", "headless_token": "t"}),
            )
            assert len(_PENDING) == 1
            await asyncio.gather(*list(_PENDING))
        sync_mock.assert_awaited_once()
        args = sync_mock.call_args.args
        assert args[1] == "http://h:8080"
        assert args[2] == "t"
        assert args[3]["event_id"] == "ev-1"
        assert not _PENDING  # held ref released on done

    async def test_build_failure_never_raises(self):
        with patch(
            "custom_components.llmvision.headless_sync.build_event_payload",
            side_effect=RuntimeError("boom"),
        ):
            schedule_sync(
                Mock(),
                _timeline_event(),
                _entry({"headless_url": "http://h"}),
            )
        assert not _PENDING


# ==================== timeline integration ====================


def _build_timeline(tmp_path, entry_data, monkeypatch=None):
    from custom_components.llmvision.timeline import Event as TimelineEvent
    from custom_components.llmvision.timeline import Timeline
    import os as _os

    if monkeypatch is not None:
        real_makedirs = _os.makedirs

        def safe_makedirs(path, exist_ok=False):
            # Silently skip the hard-coded /media/llmvision path used in production.
            if str(path).startswith("/media/llmvision"):
                return
            return real_makedirs(path, exist_ok=exist_ok)

        monkeypatch.setattr(
            "custom_components.llmvision.timeline.os.makedirs", safe_makedirs
        )

    hass = Mock()
    hass.data = {}
    hass.config = Mock()
    hass.config.path = lambda *parts: str(tmp_path.joinpath(*parts))
    hass.loop = Mock()

    async def real_run_in_executor(executor, func, *args):
        return func(*args)

    async def real_async_add_executor_job(func, *args):
        return func(*args)

    hass.loop.run_in_executor = real_run_in_executor
    hass.async_add_executor_job = real_async_add_executor_job
    hass.async_create_task = lambda coro: None

    entry = Mock()
    entry.entry_id = "test-entry"
    entry.data = dict(entry_data)
    entry.options = {}

    timeline = Timeline(hass, entry)
    timeline._migrating = False
    timeline._test_event_cls = TimelineEvent
    return timeline


class TestTimelineIntegration:
    async def test_insert_schedules_sync_with_uid(self, tmp_path, monkeypatch):
        timeline = _build_timeline(
            tmp_path,
            {"provider": "Settings", "headless_url": "http://h:8080", "headless_token": "t"},
            monkeypatch,
        )
        await timeline._initialize_db()
        with patch(
            "custom_components.llmvision.timeline.schedule_sync"
        ) as sched:
            ev = timeline._test_event_cls(
                uid="uid-sync-1",
                title="Car",
                start=NOW,
                end=END,
                description="",
                key_frame="",
                camera_name="Street",
                category="vehicles",
                label="car",
            )
            await timeline._insert_event(ev)
        sched.assert_called_once_with(timeline.hass, ev, timeline._config_entry)
        # the timeline row itself landed regardless
        rows = await _read_rows(timeline._db_path)
        assert "uid-sync-1" in rows

    async def test_insert_succeeds_without_headless_config(self, tmp_path, monkeypatch):
        timeline = _build_timeline(tmp_path, {"provider": "Settings"}, monkeypatch)
        await timeline._initialize_db()
        with patch(
            "custom_components.llmvision.timeline.schedule_sync"
        ) as sched:
            ev = timeline._test_event_cls(
                uid="uid-sync-2",
                title="Cat",
                start=NOW,
                end=END,
                description="",
                key_frame="",
                camera_name="Garden",
                category="animals",
                label="cat",
            )
            await timeline._insert_event(ev)
        sched.assert_called_once()  # scheduled; gates to no-op inside
        rows = await _read_rows(timeline._db_path)
        assert "uid-sync-2" in rows

    async def test_broken_sync_never_breaks_insert(self, tmp_path, monkeypatch):
        timeline = _build_timeline(
            tmp_path, {"provider": "Settings", "headless_url": "http://h:8080"}, monkeypatch
        )
        await timeline._initialize_db()
        with patch(
            "custom_components.llmvision.timeline.schedule_sync",
            side_effect=RuntimeError("sync exploded"),
        ):
            ev = timeline._test_event_cls(
                uid="uid-sync-3",
                title="Dog",
                start=NOW,
                end=END,
                description="",
                key_frame="",
                camera_name="Garden",
                category="animals",
                label="dog",
            )
            await timeline._insert_event(ev)  # must not raise
        rows = await _read_rows(timeline._db_path)
        assert "uid-sync-3" in rows


async def _read_rows(db_path):
    import aiosqlite

    async with aiosqlite.connect(db_path) as db:
        async with db.execute("SELECT uid FROM events") as cur:
            return [r[0] for r in await cur.fetchall()]
