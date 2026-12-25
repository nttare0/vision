"""HA bus outlets for timeline events (V-19).

Every timeline write mirrors onto the bus as ``llmvision_event`` with
``action`` = created/updated/deleted, so automations react to the write
itself instead of polling the calendar or the REST API. Publishing is
best-effort: a broken listener must never fail a timeline write.
"""

from __future__ import annotations

import datetime
from unittest.mock import Mock

import pytest

from custom_components.llmvision.outlets import (
    BUS_EVENT,
    async_publish_event,
    event_payload,
)
from custom_components.llmvision.timeline import Event, Timeline
from homeassistant.util import dt as dt_util


def _event(**overrides) -> Event:
    base = {
        "uid": "uid-1",
        "title": "Person at the door",
        "start": dt_util.utcnow(),
        "end": dt_util.utcnow() + datetime.timedelta(minutes=1),
        "description": "A person walked up the drive",
        "key_frame": "/config/media/llmvision/front_door.jpg",
        "camera_name": "Front Door",
        "category": "person",
        "label": "person",
    }
    base.update(overrides)
    return Event(**base)


def _hass() -> Mock:
    hass = Mock()
    hass.bus = Mock()
    return hass


class TestPayload:
    def test_payload_is_json_safe_and_action_tagged(self):
        payload = event_payload(_event(), action="created")
        assert payload["action"] == "created"
        assert payload["uid"] == "uid-1"
        assert payload["camera_name"] == "Front Door"
        assert payload["label"] == "person"
        # Datetimes are serialized, not objects.
        assert isinstance(payload["start"], str)
        assert payload["start"].endswith("+00:00") or "T" in payload["start"]

    def test_key_frame_is_basename_only(self):
        payload = event_payload(_event(), action="created")
        assert payload["key_frame"] == "front_door.jpg"

    def test_dict_and_uid_inputs(self):
        from_dict = event_payload(
            {"uid": "u2", "title": "From dict", "key_frame": "/a/b/c.png"},
            action="updated",
        )
        assert from_dict["uid"] == "u2" and from_dict["key_frame"] == "c.png"
        from_uid = event_payload("u3", action="deleted")
        assert from_uid["uid"] == "u3" and from_uid["title"] == ""

    def test_missing_fields_degrade_to_empty(self):
        payload = event_payload(object(), action="deleted")
        assert payload["uid"] == "" and payload["start"] is None


class TestPublish:
    async def test_fires_bus_event_with_payload(self):
        hass = _hass()
        await async_publish_event(hass, _event(), action="created")
        hass.bus.async_fire.assert_called_once()
        args, _kwargs = hass.bus.async_fire.call_args
        assert args[0] == BUS_EVENT
        assert args[1]["action"] == "created"
        assert args[1]["uid"] == "uid-1"

    async def test_bus_event_name_is_namespaced(self):
        assert BUS_EVENT == "llmvision_event"

    async def test_publish_never_raises(self):
        hass = _hass()
        hass.bus.async_fire.side_effect = RuntimeError("bus on fire")
        # Must not propagate: a timeline write already succeeded.
        await async_publish_event(hass, _event(), action="created")


class TestTimelineIntegration:
    """The three writes each emit exactly one bus event."""

    @pytest.fixture()
    def timeline(self, tmp_path, monkeypatch):
        hass = Mock()
        hass.data = {}
        hass.bus = Mock()
        hass.config = Mock()
        hass.config.path = lambda *parts: str(tmp_path.joinpath(*parts))
        hass.loop = Mock()

        async def real_executor(_executor, func, *args):
            return func(*args)

        async def real_async_add_executor_job(func, *args):
            return func(*args)

        hass.loop.run_in_executor = real_executor
        hass.async_add_executor_job = real_async_add_executor_job
        hass.async_create_task = lambda coro: None

        monkeypatch.setattr(
            "custom_components.llmvision.timeline.os.makedirs",
            lambda *args, **kwargs: None,
        )
        entry = Mock()
        entry.entry_id = "entry-1"
        entry.options = {}
        entry.data = {}
        tl = Timeline(hass, entry)
        tl._migrating = False
        tl._db_path = str(tmp_path / "timeline.db")
        return tl

    async def test_create_publishes_created(self, timeline):
        now = dt_util.utcnow()
        await timeline._initialize_db()
        await timeline.create_event(
            start=now,
            end=now + datetime.timedelta(minutes=1),
            title="Delivery van",
            description="Van at gate",
            key_frame="",
            camera_name="Drive",
            label="vehicle",
        )
        calls = [
            call
            for call in timeline.hass.bus.async_fire.call_args_list
            if call.args[0] == BUS_EVENT
        ]
        assert len(calls) == 1
        payload = calls[0].args[1]
        assert payload["action"] == "created"
        assert payload["title"] == "Delivery van"
        assert payload["camera_name"] == "Drive"

    async def test_update_publishes_updated(self, timeline):
        now = dt_util.utcnow()
        await timeline._initialize_db()
        await timeline._insert_event(
            _event(
                uid="upd-1",
                title="Before",
                start=now,
                end=now + datetime.timedelta(minutes=1),
            )
        )
        timeline.hass.bus.async_fire.reset_mock()
        await timeline.update_event(
            uid="upd-1",
            start=now,
            end=now + datetime.timedelta(minutes=2),
            title="After",
            description="edited",
            key_frame="",
            camera_name="Front Door",
            label="person",
        )
        calls = [
            call
            for call in timeline.hass.bus.async_fire.call_args_list
            if call.args[0] == BUS_EVENT
        ]
        assert len(calls) == 1
        assert calls[0].args[1]["action"] == "updated"
        assert calls[0].args[1]["title"] == "After"

    async def test_delete_publishes_snapshot_before_removal(self, timeline):
        now = dt_util.utcnow()
        await timeline._initialize_db()
        await timeline._insert_event(
            _event(
                uid="del-1",
                title="Vanishing",
                start=now,
                end=now + datetime.timedelta(minutes=1),
                camera_name="Gate",
            )
        )
        timeline.hass.bus.async_fire.reset_mock()
        assert await timeline.delete_event("del-1") is True
        calls = [
            call
            for call in timeline.hass.bus.async_fire.call_args_list
            if call.args[0] == BUS_EVENT
        ]
        assert len(calls) == 1
        payload = calls[0].args[1]
        assert payload["action"] == "deleted"
        # The row is gone, but the payload still names it: listeners can
        # prune caches without a second lookup.
        assert payload["uid"] == "del-1"
        assert payload["title"] == "Vanishing"
        assert payload["camera_name"] == "Gate"

    async def test_failed_insert_does_not_publish(self, timeline):
        timeline._db_path = "/nonexistent-dir/timeline.db"
        now = dt_util.utcnow()
        await timeline.create_event(
            start=now,
            end=now,
            title="never",
            description="",
            key_frame="",
            camera_name="",
            label="person",
        )
        assert not [
            call
            for call in timeline.hass.bus.async_fire.call_args_list
            if call.args[0] == BUS_EVENT
        ]
