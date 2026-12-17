"""Tests for the usage tracker, service-call wrapping and usage sensors."""

from __future__ import annotations

from unittest.mock import AsyncMock, Mock, patch

import pytest
from homeassistant.exceptions import ServiceValidationError

from custom_components.llmvision import async_setup_entry, async_unload_entry, setup
from custom_components.llmvision.const import DOMAIN
from custom_components.llmvision.sensor import (
    UsageSensor,
    async_setup_entry as sensor_setup_entry,
)
from custom_components.llmvision.usage import UsageTracker, get_usage


def _make_hass() -> Mock:
    hass = Mock()
    hass.data = {}
    hass.config = Mock()
    hass.config.path = Mock(return_value="/tmp")
    hass.config_entries = Mock()
    hass.config_entries.async_forward_entry_setups = AsyncMock()
    hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
    hass.config_entries.async_entries = Mock(return_value=[])
    hass.services = Mock()
    hass.services.register = Mock()
    hass.http = Mock()
    return hass


def _handlers(hass) -> dict:
    out = {}
    for call in hass.services.register.call_args_list:
        _, name, handler = call.args[:3]
        out[name] = handler
    return out


class TestUsageTracker:
    def test_record_counts_calls_and_errors(self):
        tracker = UsageTracker()
        tracker.record(ok=True)
        tracker.record(ok=True)
        tracker.record(ok=False)
        assert tracker.total_calls == 3
        assert tracker.total_errors == 1
        assert tracker.value("service_calls") == 3
        assert tracker.value("service_errors") == 1

    def test_unknown_key_raises(self):
        with pytest.raises(KeyError):
            UsageTracker().value("nope")
        with pytest.raises(KeyError):
            UsageTracker().seed("nope", 1)

    def test_listeners_fire_and_unsubscribe(self, freezer):
        tracker = UsageTracker()
        seen: list[int] = []
        unsub = tracker.add_listener(lambda: seen.append(tracker.total_calls))
        tracker.record(ok=True)
        assert seen == [1]
        unsub()
        tracker.record(ok=True)
        assert seen == [1]

    def test_listener_exception_does_not_lose_counts(self):
        tracker = UsageTracker()
        tracker.add_listener(lambda: (_ for _ in ()).throw(RuntimeError("bad")))
        tracker.record(ok=True)  # must not raise
        assert tracker.total_calls == 1

    def test_midnight_rolls_the_daily_counter(self, freezer):
        import datetime as dt

        from homeassistant.util import dt as dt_util

        tracker = UsageTracker()
        tracker.record(ok=True)
        tracker.record(ok=True)
        assert tracker.today_calls == 2
        # move past midnight (HA local time)
        now = dt_util.now()
        freezer.move_to(now + dt.timedelta(days=1))
        tracker.roll_midnight()
        assert tracker.today_calls == 0
        assert tracker.total_calls == 2  # lifetime untouched
        tracker.record(ok=True)
        assert tracker.today_calls == 1

    def test_seed_never_decreases(self):
        tracker = UsageTracker()
        tracker.record(ok=True)
        tracker.seed("service_calls", 5)
        tracker.seed("service_calls", 2)
        assert tracker.total_calls == 5


class TestServiceWrapping:
    async def test_successful_call_is_counted(self, tmp_path):
        hass = _make_hass()
        assert setup(hass, {}) is True
        tracker = get_usage(hass)
        handlers = _handlers(hass)
        result = await handlers["get_plate_history"](Mock(data={}))
        assert result == {"plates": []}
        assert tracker.total_calls == 1
        assert tracker.total_errors == 0

    async def test_failing_call_is_counted_as_error(self):
        hass = _make_hass()
        assert setup(hass, {}) is True
        tracker = get_usage(hass)
        handlers = _handlers(hass)
        with pytest.raises(ServiceValidationError):
            await handlers["create_event"](Mock(data={}))
        assert tracker.total_calls == 1
        assert tracker.total_errors == 1

    def test_setup_still_registers_twelve_services(self):
        hass = _make_hass()
        setup(hass, {})
        assert hass.services.register.call_count == 12


class TestUsageSensors:
    def test_native_value_reads_tracker(self):
        tracker = UsageTracker()
        tracker.record(ok=False)
        calls = UsageSensor(tracker, key="service_calls")
        errors = UsageSensor(tracker, key="service_errors")
        today = UsageSensor(tracker, key="service_calls_today")
        assert calls.native_value == 1
        assert errors.native_value == 1
        assert today.native_value == 1
        assert calls.unique_id == "llmvision_service_calls"
        assert calls.state_class.value == "total_increasing"
        assert today.state_class.value == "measurement"

    def test_today_sensor_exposes_date_attribute(self):
        tracker = UsageTracker()
        today = UsageSensor(tracker, key="service_calls_today")
        assert today.extra_state_attributes == {}  # nothing recorded yet
        tracker.record(ok=True)
        assert today.extra_state_attributes["date"] == tracker.today_date.isoformat()

    def test_seed_adopts_restored_totals(self):
        tracker = UsageTracker()
        tracker.seed("service_calls", 41)
        tracker.seed("service_errors", 7)
        tracker.seed("service_calls", 10)  # never decreases
        assert tracker.total_calls == 41
        assert tracker.total_errors == 7

    async def test_platform_setup_adds_three_entities(self):
        hass = _make_hass()
        hass.data = {DOMAIN: {}}
        entry = Mock()
        entry.async_on_unload = Mock()
        added: list = []

        with patch(
            "custom_components.llmvision.sensor.async_track_time_change"
        ) as track_time:
            await sensor_setup_entry(hass, entry, added.extend)

        assert len(added) == 3
        assert {e.unique_id for e in added} == {
            "llmvision_service_calls",
            "llmvision_service_errors",
            "llmvision_service_calls_today",
        }
        track_time.assert_called_once()
        entry.async_on_unload.assert_called_once()

    async def test_sensor_update_handler_writes_state_until_unsubscribed(self):
        tracker_obj = UsageTracker()
        sensor = UsageSensor(tracker_obj, key="service_calls")
        sensor.async_write_ha_state = Mock()
        # what async_added_to_hass wires up
        unsub = tracker_obj.add_listener(sensor._handle_tracker_update)
        tracker_obj.record(ok=True)
        sensor.async_write_ha_state.assert_called_once()
        unsub()
        tracker_obj.record(ok=True)
        assert tracker_obj.total_calls == 2
        sensor.async_write_ha_state.assert_called_once()  # no write after unsub


class TestPlatformForwarding:
    def _provider_entry(self, entry_id: str, provider: str) -> Mock:
        entry = Mock()
        entry.entry_id = entry_id
        entry.title = provider
        entry.data = {"provider": provider, "api_key": "k"}
        return entry

    async def test_sensor_platform_forwarded_only_once(self):
        hass = _make_hass()
        hass.data = {DOMAIN: {}}
        first = self._provider_entry("e1", "OpenAI")
        second = self._provider_entry("e2", "Anthropic")

        with patch(
            "custom_components.llmvision.voice.register_voice_agent"
        ) as voice_reg:
            assert await async_setup_entry(hass, first) is True
            assert await async_setup_entry(hass, second) is True
        voice_reg.assert_called()  # both entries still expose agents

        sensor_forwards = [
            c
            for c in hass.config_entries.async_forward_entry_setups.await_args_list
            if c.args[1] == ["sensor"]
        ]
        assert len(sensor_forwards) == 1
        assert sensor_forwards[0].args[0] is first
        assert hass.data[DOMAIN]["_sensor_forwarded"] == "e1"

    async def test_unload_releases_sensor_platform_of_forwarding_entry(self):
        hass = _make_hass()
        hass.data = {DOMAIN: {"_sensor_forwarded": "e1"}}
        entry = Mock()
        entry.entry_id = "e1"
        entry.data = {"provider": "OpenAI"}

        with patch("custom_components.llmvision.voice.unregister_voice_agent"):
            assert await async_unload_entry(hass, entry) is True
        hass.config_entries.async_unload_platforms.assert_awaited_once_with(
            entry, ["sensor"]
        )
        assert "_sensor_forwarded" not in hass.data[DOMAIN]

    async def test_unload_of_other_entry_leaves_sensors_alone(self):
        hass = _make_hass()
        hass.data = {DOMAIN: {"_sensor_forwarded": "e1"}}
        entry = Mock()
        entry.entry_id = "e2"
        entry.data = {"provider": "Settings"}  # no retention → no calendar

        assert await async_unload_entry(hass, entry) is True
        hass.config_entries.async_unload_platforms.assert_not_awaited()
        assert hass.data[DOMAIN]["_sensor_forwarded"] == "e1"


class TestSensorRestore:
    def _sensor(self, key: str):
        tracker = UsageTracker()
        sensor = UsageSensor(tracker, key=key)
        sensor.hass = Mock()
        sensor.async_on_remove = Mock()
        return tracker, sensor

    async def test_added_to_hass_adopts_last_state(self):
        tracker, sensor = self._sensor("service_calls")
        last = Mock(state="41", attributes={})
        with patch.object(
            UsageSensor, "async_get_last_state", new=AsyncMock(return_value=last)
        ):
            await sensor.async_added_to_hass()
        assert tracker.total_calls == 41
        sensor.async_on_remove.assert_called_once()  # subscribed to updates

    async def test_restore_ignores_unavailable_and_junk(self):
        tracker, sensor = self._sensor("service_errors")
        for state in ("unavailable", "unknown", "abc"):
            with patch.object(
                UsageSensor,
                "async_get_last_state",
                new=AsyncMock(return_value=Mock(state=state, attributes={})),
            ):
                await sensor.async_added_to_hass()
        assert tracker.total_errors == 0

    async def test_today_restore_requires_matching_date(self):
        import datetime as dt

        from homeassistant.util import dt as dt_util

        tracker, sensor = self._sensor("service_calls_today")
        yesterday = (dt_util.now().date() - dt.timedelta(days=1)).isoformat()
        with patch.object(
            UsageSensor,
            "async_get_last_state",
            new=AsyncMock(
                return_value=Mock(state="9", attributes={"date": yesterday})
            ),
        ):
            await sensor.async_added_to_hass()
        assert tracker.today_calls == 0  # stale daily count dropped

        tracker2, sensor2 = self._sensor("service_calls_today")
        today = dt_util.now().date().isoformat()
        with patch.object(
            UsageSensor,
            "async_get_last_state",
            new=AsyncMock(return_value=Mock(state="9", attributes={"date": today})),
        ):
            await sensor2.async_added_to_hass()
        assert tracker2.today_calls == 9
