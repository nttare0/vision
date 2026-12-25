"""Home Assistant outlets for timeline events (V-19).

The timeline is already visible to HA through the calendar entity, but a
calendar trigger only fires on ``start`` — it cannot tell an automation
"an event was just created / edited / deleted", and it never shows the
event ``uid`` or the structured category/label.

This module mirrors every timeline write onto the HA event bus as
``llmvision_event``, so any automation, script or third-party component
can react without polling the REST API or scraping the calendar:

.. code-block:: yaml

    triggers:
      - trigger: event
        event_type: llmvision_event
        event_data:
          action: created
          camera_name: Front Door
    actions:
      - action: notify.mobile_app
        data:
          message: "{{ trigger.event.data.title }}"

Payload is JSON-safe and path-redacted: the key frame is exposed as a
basename only, never a filesystem path. Publishing is strictly
best-effort — a listener that raises must never fail a timeline write.

The bus event is also the recommended bridge to MQTT / other buses: an
automation can forward it with ``mqtt.publish`` (see
``docs/integrations.md``), which keeps the integration free of a broker
dependency.
"""

from __future__ import annotations

import logging
import os

from homeassistant.core import HomeAssistant

from .const import DOMAIN

_LOGGER = logging.getLogger(__name__)

__all__ = ["BUS_EVENT", "async_publish_event", "event_payload"]

#: HA bus event fired for every timeline write.
BUS_EVENT = f"{DOMAIN}_event"

#: ``action`` values carried in the payload.
ACTIONS = ("created", "updated", "deleted")


def _iso(value) -> str | None:
    """Datetime → ISO-8601 string; tolerate strings/None from callers."""
    if value is None:
        return None
    try:
        return value.isoformat()
    except AttributeError:
        return str(value)


def _field(event, name: str, default: str = ""):
    """Read one field from an object or a mapping (get_event returns dicts)."""
    if isinstance(event, dict):
        return event.get(name, default)
    return getattr(event, name, default)


def event_payload(event, *, action: str) -> dict:
    """Build the bus payload for one timeline event (JSON-safe).

    ``event`` may be an ``Event``, a dict (``Timeline.get_event``) or a
    bare ``uid`` string (deletion). ``key_frame`` is reduced to its
    basename: automations only need a filename, and the media directory
    is private to HA.
    """
    if isinstance(event, str):
        event = {"uid": event}
    key_frame = _field(event, "key_frame", "") or ""
    return {
        "action": action,
        "uid": _field(event, "uid", "") or "",
        "title": _field(event, "title", "") or "",
        "description": _field(event, "description", "") or "",
        "start": _iso(_field(event, "start", None)),
        "end": _iso(_field(event, "end", None)),
        "camera_name": _field(event, "camera_name", "") or "",
        "category": _field(event, "category", "") or "",
        "label": _field(event, "label", "") or "",
        "key_frame": os.path.basename(key_frame) if key_frame else "",
    }


async def async_publish_event(
    hass: HomeAssistant, event, *, action: str = "created"
) -> None:
    """Fire ``llmvision_event`` on the HA bus; never raises (V-19).

    Deletion passes the removed event (or a ``uid`` string) — listeners
    still receive ``action: deleted`` plus whatever fields exist.
    """
    if action not in ACTIONS:  # defensive: a typo must not break a write
        _LOGGER.warning("unknown timeline action %r, publishing anyway", action)
    try:
        hass.bus.async_fire(BUS_EVENT, event_payload(event, action=action))
    except Exception:  # noqa: BLE001 - a bad listener must not fail the write
        _LOGGER.warning("llmvision_event publish failed", exc_info=True)
