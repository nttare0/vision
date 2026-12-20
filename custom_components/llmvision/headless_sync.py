"""One-way sync of HA timeline events into the headless platform (M5, V-10).

Optional: configured in Settings → Sync (``headless_url`` +
``headless_token``); absent = feature off, zero overhead. Each timeline
insert is POSTed to the platform's idempotent ingest endpoint
(``POST /api/v1/events``) with the timeline ``uid`` as ``event_id`` —
retries and restarts can never duplicate a row, and ingested events
immediately gain acks, webhooks and dashboards on the headless side.

Delivery is bounded and best-effort: a missing or dead endpoint never
delays, fails, or duplicates timeline writes.

V-16b (audit finding 08) made the delivery path durable: every
scheduled event is written to a restart-safe outbox table before any
network attempt, and a background worker retries pending rows with
bounded exponential backoff until they succeed or are dead-lettered —
an HA restart or a temporarily unreachable headless instance must not
silently drop events.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime
from typing import Any

import aiosqlite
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


# ==================== durable outbox (V-16b) ====================

_OUTBOX_DB = "sync_outbox.db"
_POLL_INTERVAL = 1.0
_BASE_DELAY = 2.0
_MAX_DELAY = 300.0
_MAX_ATTEMPTS = 8


class SyncOutboxStore:
    """Restart-safe queue of headless sync attempts.

    One row per event id (insert-only); retries only mutate
    attempts/next_attempt_at, so replays stay idempotent against the
    headless ingest endpoint.
    """

    def __init__(self, path: str) -> None:
        self._path = path

    async def _connect(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self._path)
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sync_outbox (
                event_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                next_attempt_at REAL NOT NULL,
                last_status TEXT,
                state TEXT NOT NULL DEFAULT 'pending',
                updated_at REAL NOT NULL
            )
            """
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sync_outbox_due "
            "ON sync_outbox (state, next_attempt_at)"
        )
        await conn.commit()
        return conn

    async def enqueue(self, event_id: str, payload: dict, now: float) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                "INSERT OR IGNORE INTO sync_outbox "
                "(event_id, payload, next_attempt_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (event_id, json.dumps(payload), now, now),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def due(self, now: float, limit: int = 50) -> list[tuple]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT event_id, payload, attempts FROM sync_outbox "
                "WHERE state = 'pending' AND next_attempt_at <= ? "
                "ORDER BY next_attempt_at LIMIT ?",
                (now, limit),
            )
            return await cursor.fetchall()
        finally:
            await conn.close()

    async def mark_delivered(self, event_id: str, now: float) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                "UPDATE sync_outbox SET state = 'delivered', "
                "last_status = 'ok', updated_at = ? WHERE event_id = ?",
                (now, event_id),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def mark_retry(
        self,
        event_id: str,
        attempts: int,
        next_attempt_at: float,
        status: str,
        now: float,
    ) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                "UPDATE sync_outbox SET state = 'pending', attempts = ?, "
                "next_attempt_at = ?, last_status = ?, updated_at = ? "
                "WHERE event_id = ?",
                (attempts, next_attempt_at, status, now, event_id),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def mark_dead(
        self, event_id: str, attempts: int, status: str, now: float
    ) -> None:
        conn = await self._connect()
        try:
            await conn.execute(
                "UPDATE sync_outbox SET state = 'dead', attempts = ?, "
                "last_status = ?, updated_at = ? WHERE event_id = ?",
                (attempts, status, now, event_id),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def stats(self) -> dict:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT state, COUNT(*) FROM sync_outbox GROUP BY state"
            )
            rows = await cursor.fetchall()
            counts = {"pending": 0, "delivered": 0, "dead": 0}
            for state, count in rows:
                counts[state] = count
            return counts
        finally:
            await conn.close()

    async def dead_letters(self, limit: int = 20) -> list[dict]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT event_id, attempts, last_status, updated_at "
                "FROM sync_outbox WHERE state = 'dead' "
                "ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            )
            rows = await cursor.fetchall()
            return [
                {
                    "event_id": event_id,
                    "attempts": attempts,
                    "last_status": last_status,
                    "updated_at": updated_at,
                }
                for event_id, attempts, last_status, updated_at in rows
            ]
        finally:
            await conn.close()


# Runtime registry: one outbox + worker per (hass, headless url).
_RUNTIME: dict[tuple[int, str], dict] = {}


def _runtime_for(hass, url: str, token: str | None = None) -> dict:
    key = (id(hass), url)
    runtime = _RUNTIME.get(key)
    if runtime is None:
        directory = hass.config.path("llmvision")
        os.makedirs(directory, exist_ok=True)
        runtime = {
            "store": SyncOutboxStore(os.path.join(directory, _OUTBOX_DB)),
            "wake": asyncio.Event(),
            "worker": None,
            "session": None,
            "token": token,
        }
        _RUNTIME[key] = runtime
    elif token is not None:
        runtime["token"] = token
    return runtime


def _ensure_worker(hass, url: str) -> None:
    runtime = _runtime_for(hass, url)
    worker = runtime["worker"]
    if worker is None or worker.done():
        runtime["worker"] = asyncio.get_running_loop().create_task(
            _worker(hass, url)
        )


async def _park_for_retry(
    store: SyncOutboxStore, event_id: str, attempts: int, now: float
) -> None:
    """Backoff-retry a failed attempt, or dead-letter at the cap."""
    if attempts >= _MAX_ATTEMPTS:
        await store.mark_dead(event_id, attempts, "failed", now)
        return
    delay = min(_MAX_DELAY, _BASE_DELAY * (2 ** (attempts - 1)))
    await store.mark_retry(event_id, attempts, now + delay, "failed", now)


async def _enqueue_and_attempt(
    hass, url: str, token: str, payload: dict, event_id: str
) -> None:
    """Persist first, then make one immediate attempt (V-16b).

    The row exists before any network I/O, so a crash mid-attempt
    leaves a pending row the worker can resume. If the outbox itself
    is unavailable (degraded disk, test mocks) the attempt still runs —
    durability is best-effort, delivery never regresses to worse than
    the original fire-and-forget. The retry worker only starts when an
    attempt actually failed.
    """
    runtime = None
    try:
        runtime = _runtime_for(hass, url, token)
        await runtime["store"].enqueue(event_id, payload, time.time())
    except Exception:  # noqa: BLE001 - sync must never break the write path
        _LOGGER.warning(
            "sync outbox enqueue failed for %s", event_id, exc_info=True
        )
        runtime = None
    session = async_get_clientsession(hass)
    ok = False
    try:
        ok = await sync_event(session, url, token, payload)
    except Exception:  # noqa: BLE001 - sync_event already guards; belt+braces
        ok = False
    if runtime is None:
        return
    try:
        now = time.time()
        if ok:
            await runtime["store"].mark_delivered(event_id, now)
        else:
            await _park_for_retry(runtime["store"], event_id, 1, now)
    except Exception:  # noqa: BLE001 - emission path must not fail
        _LOGGER.warning(
            "sync outbox update failed for %s", event_id, exc_info=True
        )
    if not ok:
        runtime["token"] = token
        _ensure_worker(hass, url)
        runtime["wake"].set()


async def _worker(hass, url: str) -> None:
    """Retry pending outbox rows until cancelled (shutdown/unload)."""
    runtime = _runtime_for(hass, url)
    while True:
        try:
            rows = await runtime["store"].due(time.time())
            for event_id, payload_json, attempts in rows:
                payload = json.loads(payload_json)
                session = runtime.get("session") or async_get_clientsession(hass)
                runtime["session"] = session
                ok = False
                try:
                    ok = await sync_event(
                        session, url, runtime["token"], payload
                    )
                except Exception:  # noqa: BLE001
                    ok = False
                now = time.time()
                if ok:
                    await runtime["store"].mark_delivered(event_id, now)
                else:
                    await _park_for_retry(
                        runtime["store"], event_id, attempts + 1, now
                    )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - keep the worker alive
            _LOGGER.warning("sync outbox sweep failed", exc_info=True)
        try:
            async with asyncio.timeout(_POLL_INTERVAL):
                await runtime["wake"].wait()
            runtime["wake"].clear()
        except TimeoutError:
            pass


def schedule_sync(hass, event, config_entry) -> None:
    """Durable, bounded sync for one timeline event; never raises.

    No-op unless ``headless_url`` is configured on the Settings entry.
    The outbox row is written before the first attempt, so a crash or
    restart between schedule and delivery cannot lose the event.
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
        task = asyncio.get_running_loop().create_task(
            _enqueue_and_attempt(hass, url, token, payload, event.uid)
        )
    except Exception:  # noqa: BLE001 - sync prep must never break the timeline
        _LOGGER.warning("headless sync skipped", exc_info=True)
        return
    _PENDING.add(task)
    task.add_done_callback(_PENDING.discard)


def resume_sync(hass, url: str, token: str) -> None:
    """Start the retry worker so pending rows resume after a restart."""
    _runtime_for(hass, url, token)
    _ensure_worker(hass, url)


async def shutdown_sync(hass, url: str) -> None:
    """Stop the retry worker for this (hass, url) — test/unload hook."""
    runtime = _RUNTIME.pop((id(hass), url), None)
    if runtime and runtime["worker"] is not None:
        worker = runtime["worker"]
        if not worker.done():
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass


async def sync_status_for(hass, url: str) -> dict:
    """Delivery status for one headless destination (service surface)."""
    runtime = _runtime_for(hass, url)
    stats = await runtime["store"].stats()
    dead = await runtime["store"].dead_letters()
    return {**stats, "dead_letters": dead}
