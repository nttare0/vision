"""License plate memory: parsing, registry and service functions."""

from __future__ import annotations

from unittest.mock import AsyncMock, Mock, patch

import pytest

from homeassistant.exceptions import ServiceValidationError

from custom_components.llmvision import plates


def _hass(tmp_path) -> Mock:
    hass = Mock()
    hass.config.path = lambda *parts: str(tmp_path.joinpath(*parts))
    return hass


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
            Mock(data={"provider": "Settings"})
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
        hass = _hass(tmp_path)
        hass.config_entries.async_entries.return_value = []  # no Settings entry
        with (
            patch(
                "custom_components.llmvision.voice.run_camera_analysis",
                AsyncMock(return_value="AB1234"),
            ),
            pytest.raises(ServiceValidationError, match="Settings"),
        ):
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
