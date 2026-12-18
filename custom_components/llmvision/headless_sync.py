"""One-way sync of HA timeline events into the headless platform (M5, V-10).

Optional: configured in Settings → Sync (``headless_url`` +
``headless_token``); absent = feature off, zero overhead. Each timeline
insert is POSTed to the platform's idempotent ingest endpoint
(``POST /api/v1/events``) with the timeline ``uid`` as ``event_id`` —
retries and restarts can never duplicate a row, and ingested events
immediately gain acks, webhooks and dashboards on the headless side.

Delivery is bounded and best-effort: a missing or dead endpoint never
delays, fails, or duplicates timeline writes.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any

from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import CONF_HEADLESS_TOKEN, CONF_HEADLESS_URL

_LOGGER = logging.getLogger(__name__)

PIPELINE_VERSION = "llmvision-ha-sync/0.1.0"
_TIMEOUT_SECONDS = 5.0
# Held until done so fire-and-forget tasks can't be GC'd mid-flight.
_PENDING: set[asyncio.Task] = set()


def build_event_payload(
    *,
    uid: str,
    title: str,
    description: str = "",
    start: datetime,
    end: datetime | None,
    camera_name: str = "",
    category: str = "",
    label: str = "",
) -> dict[str, Any]:
    """Map one timeline row to the canonical Event JSON (golden-tested).

    ``uid`` becomes ``event_id`` — the ingest's idempotency key.
    ``key_frame`` is intentionally dropped: it references HA-local
    media the headless store cannot resolve.
    """
    summary = title if not description else f"{title}: {description}"
    return {
        "event_id": uid,
        "source_id": camera_name or "home-assistant",
        "domain": "universal",
        "event_type": label or category or "ha_event",
        "started_at": start.isoformat(),
        "ended_at": end.isoformat() if end else None,
        "severity": "info",
        "summary": summary,
        "metrics": {},
        "asset_refs": [],
        "detections": [],
        "provenance": {"pipeline_version": PIPELINE_VERSION},
    }


async def sync_event(session, url: str, token: str, payload: dict) -> bool:
    """One bounded ingest attempt; True on 2xx. Never raises."""
    endpoint = f"{url.rstrip('/')}/api/v1/events"
    try:
        response = await session.post(
            endpoint,
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
            timeout=_TIMEOUT_SECONDS,
        )
        status = response.status
    except Exception:  # noqa: BLE001 - best-effort by design
        _LOGGER.warning(
            "headless sync failed for %s", payload.get("event_id")
        )
        return False
    if not 200 <= status < 300:
        _LOGGER.warning(
            "headless sync rejected %s: HTTP %s", payload.get("event_id"), status
        )
        return False
    return True


def schedule_sync(hass, event, config_entry) -> None:
    """Fire-and-forget sync for one timeline event; never raises.

    No-op unless ``headless_url`` is configured on the Settings entry.
    """
    try:
        entry_data = config_entry.data or {}
        url = (entry_data.get(CONF_HEADLESS_URL) or "").strip()
        if not url:
            return
        token = (entry_data.get(CONF_HEADLESS_TOKEN) or "").strip()
        payload = build_event_payload(
            uid=event.uid,
            title=event.title,
            description=event.description or "",
            start=event.start,
            end=event.end,
            camera_name=event.camera_name or "",
            category=event.category or "",
            label=event.label or "",
        )
        session = async_get_clientsession(hass)
        task = asyncio.get_running_loop().create_task(
            sync_event(session, url, token, payload)
        )
    except Exception:  # noqa: BLE001 - sync prep must never break the timeline
        _LOGGER.warning("headless sync skipped", exc_info=True)
        return
    _PENDING.add(task)
    task.add_done_callback(_PENDING.discard)
