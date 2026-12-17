"""License plate memory: parsing, registry and service functions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock, patch

import pytest

from homeassistant.exceptions import ServiceValidationError

from custom_components.llmvision import plates


def _hass(tmp_path, *, history_enabled=True, retention_days=30, entries=None) -> Mock:
    """Mock hass with a Settings entry (plate history opted in by default)."""
    hass = Mock()
    hass.config.path = lambda *parts: str(tmp_path.joinpath(*parts))
    hass.data = {}
    if entries is None:
        entries = [
            Mock(
                data={
                    "provider": "Settings",
                    "plate_history_enabled": history_enabled,
                    "plate_retention_days": retention_days,
                },
                options={},
            )
        ]
    hass.config_entries.async_entries.return_value = entries
    return hass


async def _backdate(tmp_path, plate: str, iso: str) -> None:
    """Rewrite one row's last_seen (test-only time travel)."""
    import aiosqlite

    db_path = str(tmp_path.joinpath("llmvision", "plates.db"))
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            "UPDATE plate_sightings SET last_seen = ? WHERE plate = ?",
            (iso, plate),
        )
        await db.commit()


class TestNormalizePlate:
    def test_plain_plate(self):
        assert plates.normalize_plate("ABC123") == "ABC123"

    def test_case_and_separator_are_normalized(self):
        assert plates.normalize_plate("  abc-123  ") == "ABC123"

    def test_grouped_plate(self):
        assert plates.normalize_plate("LN21 ABC") == "LN21ABC"

    def test_common_prefix_is_stripped(self):
        assert plates.normalize_plate("Plate: AB12 CD") == "AB12CD"

    def test_none_and_no_plate_are_rejected(self):
        assert plates.normalize_plate("NONE") is None
        assert plates.normalize_plate("No plate visible") is None
        assert plates.normalize_plate("not readable") is None

    def test_sentences_are_rejected(self):
        assert plates.normalize_plate("The car is parked outside") is None
        assert plates.normalize_plate("") is None
        assert plates.normalize_plate(None) is None

    def test_letter_only_answers_are_rejected(self):
        # requires a digit, so words like "CARS" or "NONE" never register
        assert plates.normalize_plate("CARS") is None

    def test_too_short_is_rejected(self):
        assert plates.normalize_plate("AB1") is None


class TestPlateStore:
    async def test_first_sighting_starts_at_one_visit(self, tmp_path):
        store = plates.PlateStore(_hass(tmp_path))
        row = await store.record("ABC123", "camera.drive", "ABC123")
        assert row["visits"] == 1
        assert row["first_seen"] == row["last_seen"]
        assert row["last_camera"] == "camera.drive"

    async def test_revisit_increments_and_keeps_first_seen(self, tmp_path):
        store = plates.PlateStore(_hass(tmp_path))
        first = await store.record("ABC123", "camera.drive", "one")
        second = await store.record("ABC123", "camera.gate", "two")
        assert second["visits"] == 2
        assert second["first_seen"] == first["first_seen"]
        assert second["last_camera"] == "camera.gate"
        assert second["last_description"] == "two"

    async def test_history_lists_most_recent_first(self, tmp_path):
        store = plates.PlateStore(_hass(tmp_path))
        await store.record("AA11", "camera.a", "")
        await store.record("BB22", "camera.b", "")
        await store.record("CC33", "camera.c", "")
        history = await store.history()
        assert [row["plate"] for row in history] == ["CC33", "BB22", "AA11"]

    async def test_history_filters_by_plate_and_limits(self, tmp_path):
        store = plates.PlateStore(_hass(tmp_path))
        await store.record("AA11", "camera.a", "")
        await store.record("BB22", "camera.b", "")
        assert [r["plate"] for r in await store.history(plate="AA11")] == ["AA11"]
        assert len(await store.history(limit=1)) == 1


class TestAsyncPlateAnalyze:
    async def test_readable_plate_is_remembered(self, tmp_path):
        hass = _hass(tmp_path)
        analyze = AsyncMock(return_value="ab-1234")
        with patch(
            "custom_components.llmvision.voice.run_camera_analysis", analyze
        ):
            result = await plates.async_plate_analyze(
                hass, "entry-1", "camera.drive"
            )
        assert result["plate"] == "AB1234"
        assert result["visits"] == 1
        # the strict prompt went to the model
        assert "license plate" in analyze.await_args.args[3].lower()
        history = await plates.async_plate_history(hass)
        assert history["plates"][0]["plate"] == "AB1234"

    async def test_revisit_counts_up(self, tmp_path):
        hass = _hass(tmp_path)
        with patch(
            "custom_components.llmvision.voice.run_camera_analysis",
            AsyncMock(return_value="AB1234"),
        ):
            await plates.async_plate_analyze(hass, "entry-1", "camera.drive")
            second = await plates.async_plate_analyze(hass, "entry-1", "camera.drive")
        assert second["visits"] == 2

    async def test_unreadable_answer_records_nothing(self, tmp_path):
        hass = _hass(tmp_path)
        with patch(
            "custom_components.llmvision.voice.run_camera_analysis",
            AsyncMock(return_value="NONE"),
        ):
            result = await plates.async_plate_analyze(hass, "entry-1", "camera.drive")
        assert result == {"plate": None}
        history = await plates.async_plate_history(hass)
        assert history["plates"] == []

    async def test_missing_provider_or_camera_raises(self, tmp_path):
        hass = _hass(tmp_path)
        with pytest.raises(ServiceValidationError, match="provider"):
            await plates.async_plate_analyze(hass, None, "camera.drive")
        with pytest.raises(ServiceValidationError, match="camera"):
            await plates.async_plate_analyze(hass, "entry-1", None)

    async def test_timeline_event_when_requested(self, tmp_path):
        hass = _hass(tmp_path)
        hass.config_entries.async_entries.return_value = [
            Mock(
                data={"provider": "Settings", "plate_history_enabled": True},
                options={},
            )
        ]
        with (
            patch(
                "custom_components.llmvision.voice.run_camera_analysis",
                AsyncMock(return_value="AB1234"),
            ),
            patch("custom_components.llmvision.timeline.Timeline") as timeline_cls,
            patch("custom_components.llmvision.plates.async_dispatcher_send"),
        ):
            timeline_cls.return_value.create_event = AsyncMock()
            await plates.async_plate_analyze(
                hass, "entry-1", "camera.drive", store_in_timeline=True
            )
        timeline_cls.return_value.create_event.assert_awaited_once()
        kwargs = timeline_cls.return_value.create_event.await_args.kwargs
        assert kwargs["title"] == "License plate AB1234"
        assert kwargs["label"] == "car"
        assert kwargs["camera_name"] == "camera.drive"

    async def test_timeline_failure_still_keeps_the_plate(self, tmp_path):
        hass = _hass(tmp_path)  # Settings entry, plate history enabled
        with (
            patch(
                "custom_components.llmvision.voice.run_camera_analysis",
                AsyncMock(return_value="AB1234"),
            ),
            patch("custom_components.llmvision.timeline.Timeline") as timeline_cls,
            pytest.raises(RuntimeError, match="timeline down"),
        ):
            timeline_cls.return_value.create_event = AsyncMock(
                side_effect=RuntimeError("timeline down")
            )
            await plates.async_plate_analyze(
                hass, "entry-1", "camera.drive", store_in_timeline=True
            )
        # the sighting was recorded before the timeline error
        history = await plates.async_plate_history(hass)
        assert history["plates"][0]["plate"] == "AB1234"


class TestAsyncPlateHistory:
    async def test_empty_registry(self, tmp_path):
        result = await plates.async_plate_history(_hass(tmp_path))
        assert result == {"plates": []}

    async def test_filter_and_limit(self, tmp_path):
        hass = _hass(tmp_path)
        with patch(
            "custom_components.llmvision.voice.run_camera_analysis",
            AsyncMock(return_value="AA11"),
        ):
            await plates.async_plate_analyze(hass, "entry-1", "camera.a")
        with patch(
            "custom_components.llmvision.voice.run_camera_analysis",
            AsyncMock(return_value="BB22"),
        ):
            await plates.async_plate_analyze(hass, "entry-1", "camera.b")
        assert len((await plates.async_plate_history(hass, limit=1))["plates"]) == 1
        filtered = await plates.async_plate_history(hass, plate="aa-11")
        assert [row["plate"] for row in filtered["plates"]] == ["AA11"]
        # nonsense filters return nothing rather than everything
        assert (await plates.async_plate_history(hass, plate="!!!"))["plates"] == []


class TestPlatePrivacySettings:
    def test_defaults_without_settings_entry(self, tmp_path):
        hass = _hass(tmp_path, entries=[])
        assert plates.plate_settings(hass) == (False, 30)

    def test_data_values_honored_and_options_override(self, tmp_path):
        hass = _hass(tmp_path, history_enabled=True, retention_days=7)
        assert plates.plate_settings(hass) == (True, 7)
        entry = hass.config_entries.async_entries.return_value[0]
        entry.options["plate_retention_days"] = 14
        entry.options["plate_history_enabled"] = False
        assert plates.plate_settings(hass) == (False, 14)

    def test_invalid_retention_disables_purge_instead_of_deleting(self, tmp_path):
        hass = _hass(tmp_path, retention_days="not-a-number")
        _enabled, days = plates.plate_settings(hass)
        assert days == 0  # conservative: never delete on bad config

    def test_bool_coercion_of_string_values(self, tmp_path):
        hass = _hass(tmp_path, history_enabled="true")
        assert plates.plate_settings(hass)[0] is True
        hass = _hass(tmp_path, history_enabled="false")
        assert plates.plate_settings(hass)[0] is False


class TestPlateStoreLifecycle:
    async def test_purge_before_removes_expired_keeps_recent(self, tmp_path):
        store = plates.PlateStore(_hass(tmp_path))
        await store.record("OLD11", "camera.a", "")
        await store.record("NEW22", "camera.b", "")
        await _backdate(
            tmp_path, "OLD11", "2020-01-01T00:00:00+00:00"
        )
        removed = await store.purge_before(
            datetime.now(timezone.utc) - timedelta(days=30)
        )
        assert removed == 1
        remaining = [r["plate"] for r in await store.history()]
        assert remaining == ["NEW22"]

    async def test_delete_one(self, tmp_path):
        store = plates.PlateStore(_hass(tmp_path))
        await store.record("AB123", "camera.a", "")
        assert await store.delete_one("AB123") is True
        assert await store.delete_one("AB123") is False  # already gone
        assert await store.history() == []

    async def test_clear_all(self, tmp_path):
        store = plates.PlateStore(_hass(tmp_path))
        await store.record("AA11", "camera.a", "")
        await store.record("BB22", "camera.b", "")
        assert await store.clear_all() == 2
        assert await store.history() == []
        assert await store.clear_all() == 0

    async def test_restart_recovery(self, tmp_path):
        # Data survives a "restart": a fresh store instance sees the row.
        hass = _hass(tmp_path)
        await plates.PlateStore(hass).record("RE99", "camera.a", "")
        restarted = plates.PlateStore(hass)  # new instance, same path
        rows = await restarted.history()
        assert [r["plate"] for r in rows] == ["RE99"]


class TestPlateServiceFunctions:
    async def test_delete_service(self, tmp_path):
        hass = _hass(tmp_path)
        await plates.PlateStore(hass).record("AB123", "camera.a", "")
        result = await plates.async_plate_delete(hass, "ab-123")
        assert result == {"plate": "AB123", "deleted": True}
        with pytest.raises(ServiceValidationError, match="valid plate"):
            await plates.async_plate_delete(hass, "!!!")

    async def test_clear_service(self, tmp_path):
        hass = _hass(tmp_path)
        await plates.PlateStore(hass).record("AA11", "camera.a", "")
        assert await plates.async_plate_clear(hass) == {"deleted": 1}
        assert (await plates.async_plate_history(hass))["plates"] == []

    async def test_export_service_returns_every_row(self, tmp_path):
        hass = _hass(tmp_path)
        await plates.PlateStore(hass).record("AA11", "camera.a", "")
        await plates.PlateStore(hass).record("BB22", "camera.b", "")
        result = await plates.async_plate_export(hass)
        assert result["count"] == 2
        assert {r["plate"] for r in result["plates"]} == {"AA11", "BB22"}


class TestNoRetentionWhenDisabled:
    async def test_analyze_stores_nothing_when_history_disabled(self, tmp_path):
        hass = _hass(tmp_path, history_enabled=False)
        with patch(
            "custom_components.llmvision.voice.run_camera_analysis",
            AsyncMock(return_value="AB1234"),
        ):
            result = await plates.async_plate_analyze(
                hass, "entry-1", "camera.drive"
            )
        assert result == {"plate": "AB1234", "stored": False}
        # nothing on disk — even a fresh store after "restart"
        assert await plates.PlateStore(hass).history() == []
        assert (await plates.async_plate_history(hass))["plates"] == []

    async def test_analyze_stores_when_history_enabled(self, tmp_path):
        hass = _hass(tmp_path, history_enabled=True)
        with patch(
            "custom_components.llmvision.voice.run_camera_analysis",
            AsyncMock(return_value="AB1234"),
        ):
            result = await plates.async_plate_analyze(
                hass, "entry-1", "camera.drive"
            )
        assert result["stored"] is True
        assert result["visits"] == 1

    async def test_clear_works_while_history_disabled(self, tmp_path):
        # Legacy rows left by an earlier opt-in can still be removed.
        hass = _hass(tmp_path, history_enabled=True)
        await plates.PlateStore(hass).record("AB123", "camera.a", "")
        disabled = _hass(tmp_path, history_enabled=False)
        assert await plates.async_plate_clear(disabled) == {"deleted": 1}


class TestRetentionPurge:
    async def test_purge_removes_expired_rows(self, tmp_path):
        hass = _hass(tmp_path, retention_days=30)
        store = plates.PlateStore(hass)
        await store.record("OLD11", "camera.a", "")
        await store.record("NEW22", "camera.b", "")
        await _backdate(tmp_path, "OLD11", "2020-01-01T00:00:00+00:00")
        removed = await plates.async_purge_plate_history(hass)
        assert removed == 1
        assert [r["plate"] for r in await store.history()] == ["NEW22"]

    async def test_retention_zero_never_purges(self, tmp_path):
        # Retention disabled = explicit keep-forever choice: old rows stay.
        hass = _hass(tmp_path, retention_days=0)
        store = plates.PlateStore(hass)
        await store.record("OLD11", "camera.a", "")
        await _backdate(tmp_path, "OLD11", "2020-01-01T00:00:00+00:00")
        assert await plates.async_purge_plate_history(hass) == 0
        assert [r["plate"] for r in await store.history()] == ["OLD11"]

    async def test_setup_schedules_daily_purge_and_is_idempotent(self, tmp_path):
        hass = _hass(tmp_path)
        with patch(
            "custom_components.llmvision.plates.async_track_time_interval"
        ) as track:
            track.return_value = Mock()
            await plates.async_setup_plate_cleanup(hass)
            await plates.async_setup_plate_cleanup(hass)  # second call: no-op
        assert track.call_count == 1
        assert "_plate_cleanup" in hass.data[plates.DOMAIN]

    async def test_setup_runs_initial_purge(self, tmp_path):
        hass = _hass(tmp_path, retention_days=30)
        store = plates.PlateStore(hass)
        await store.record("OLD11", "camera.a", "")
        await _backdate(tmp_path, "OLD11", "2020-01-01T00:00:00+00:00")
        with patch(
            "custom_components.llmvision.plates.async_track_time_interval"
        ) as track:
            track.return_value = Mock()
            await plates.async_setup_plate_cleanup(hass)
        assert await store.history() == []
