"""In-memory usage counters backing the built-in usage sensors.

Component-wide (not per config entry): every registered LLM Vision
service call is recorded once, successes and failures alike, so the
sensors show real call volume and error counts without any external
state. Counters live for the HA process lifetime and are restored from
the sensors' last states after a restart.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

from homeassistant.util import dt as dt_util

from .const import DOMAIN

TRACKER_KEY = "_usage"


class UsageTracker:
    """Counts service calls; notifies sensor entities on every change."""

    def __init__(self) -> None:
        self.total_calls = 0
        self.total_errors = 0
        self._today: date | None = None
        self.today_calls = 0
        self._listeners: list[Callable[[], None]] = []

    @property
    def today_date(self) -> date | None:
        return self._today

    def value(self, key: str) -> int:
        """Current value for a sensor key."""
        if key == "service_calls":
            return self.total_calls
        if key == "service_errors":
            return self.total_errors
        if key == "service_calls_today":
            return self.today_calls
        raise KeyError(key)

    def add_listener(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Subscribe to changes; returns an unsubscribe callable."""
        self._listeners.append(callback)

        def _unsub() -> None:
            if callback in self._listeners:
                self._listeners.remove(callback)

        return _unsub

    def record(self, *, ok: bool) -> None:
        """Record one service call (``ok=False`` also bumps the error count)."""
        self._ensure_today()
        self.total_calls += 1
        if not ok:
            self.total_errors += 1
        self.today_calls += 1
        self._notify()

    def roll_midnight(self) -> None:
        """Reset the daily counter when the date changed; notify if it did."""
        if self._ensure_today():
            self._notify()

    def seed(self, key: str, value: int) -> None:
        """Adopt a restored counter value — never decreases what we hold."""
        if key == "service_calls":
            self.total_calls = max(self.total_calls, value)
        elif key == "service_errors":
            self.total_errors = max(self.total_errors, value)
        elif key == "service_calls_today":
            if self._today is None:
                self._today = dt_util.now().date()
                self.today_calls = value
            else:
                self.today_calls = max(self.today_calls, value)
        else:
            raise KeyError(key)

    def _ensure_today(self) -> bool:
        today = dt_util.now().date()
        if today != self._today:
            self._today = today
            self.today_calls = 0
            return True
        return False

    def _notify(self) -> None:
        for callback in list(self._listeners):
            try:
                callback()
            except Exception:  # noqa: BLE001 - one bad entity must not lose counts
                pass


def get_usage(hass) -> UsageTracker:
    """Fetch (or create) the component-wide tracker in ``hass.data``."""
    bucket = hass.data.setdefault(DOMAIN, {})
    tracker = bucket.get(TRACKER_KEY)
    if tracker is None:
        tracker = UsageTracker()
        bucket[TRACKER_KEY] = tracker
    return tracker
