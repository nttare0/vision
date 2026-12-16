"""Built-in usage sensors: service calls, errors, and today's calls.

Component-wide entities (created once by the first config entry). The
tracker lives in ``hass.data``; entities subscribe to it and restore
their last state after a restart so lifetime totals survive reloads.
"""

from __future__ import annotations

from homeassistant.components.sensor import SensorEntity, SensorStateClass
from homeassistant.helpers.event import async_track_time_change
from homeassistant.helpers.restore_state import RestoreEntity

from .const import DOMAIN
from .usage import UsageTracker, get_usage

_LABELS: dict[str, tuple[str, SensorStateClass]] = {
    "service_calls": ("LLM Vision Service Calls", SensorStateClass.TOTAL_INCREASING),
    "service_errors": ("LLM Vision Service Errors", SensorStateClass.TOTAL_INCREASING),
    "service_calls_today": (
        "LLM Vision Service Calls Today",
        SensorStateClass.MEASUREMENT,
    ),
}


async def async_setup_entry(hass, entry, async_add_entities) -> None:
    """Set up the usage sensors and the midnight rollover listener."""
    tracker = get_usage(hass)
    async_add_entities(
        [
            UsageSensor(tracker, key="service_calls"),
            UsageSensor(tracker, key="service_errors"),
            UsageSensor(tracker, key="service_calls_today"),
        ]
    )

    def _on_midnight(_now) -> None:
        tracker.roll_midnight()

    unsub = async_track_time_change(
        hass, _on_midnight, hour=0, minute=0, second=1
    )
    entry.async_on_unload(unsub)


class UsageSensor(SensorEntity, RestoreEntity):
    """One counter of the component-wide :class:`UsageTracker`."""

    _attr_native_unit_of_measurement = "calls"

    def __init__(self, tracker: UsageTracker, *, key: str) -> None:
        self._tracker = tracker
        self._key = key
        name, state_class = _LABELS[key]
        self._attr_name = name
        self._attr_unique_id = f"llmvision_{key}"
        self._attr_state_class = state_class

    @property
    def native_value(self) -> int:
        return self._tracker.value(self._key)

    @property
    def extra_state_attributes(self) -> dict:
        if self._key == "service_calls_today" and self._tracker.today_date:
            return {"date": self._tracker.today_date.isoformat()}
        return {}

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        self.async_on_remove(self._tracker.add_listener(self._handle_tracker_update))
        last = await self.async_get_last_state()
        if last is None or last.state in (None, "unknown", "unavailable"):
            return
        try:
            restored = int(float(last.state))
        except (TypeError, ValueError):
            return
        if self._key == "service_calls_today":
            # Only trust a daily counter restored from TODAY; anything
            # older was already rolled over.
            saved_date = last.attributes.get("date")
            from datetime import date as _date

            from homeassistant.util import dt as dt_util

            if saved_date != dt_util.now().date().isoformat():
                return
        self._tracker.seed(self._key, restored)

    def _handle_tracker_update(self) -> None:
        self.async_write_ha_state()
