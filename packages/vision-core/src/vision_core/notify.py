"""Webhook notifications for persisted events (blueprint V-07).

Deterministic, best-effort delivery: an event is always persisted
first, then POSTed as JSON to the configured webhook. Failures are
logged and dropped — a dead endpoint must never block or fail the
emission path (camera sessions, workers, ingest).

Delivery is bounded: at most ``max_pending`` fire-and-forget tasks are
in flight; beyond that new notifications are dropped with a warning
(no unbounded task or queue growth — blueprint guardrail).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

import httpx

from vision_contracts import Event

from .storage import EventRepository

logger = logging.getLogger("vision_core.notify")

__all__ = ["NotifyingEventRepository", "WebhookNotifier"]

_SEVERITY_ORDER = {
    "debug": 0,
    "info": 1,
    "warning": 2,
    "critical": 3,
}


class WebhookNotifier:
    """POSTs events to one webhook URL; severity-gated and bounded."""

    def __init__(
        self,
        url: str,
        *,
        min_severity: str = "warning",
        timeout: float = 5.0,
        max_pending: int = 64,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not url:
            raise ValueError("webhook url is required")
        if min_severity not in _SEVERITY_ORDER:
            raise ValueError(f"unknown severity: {min_severity}")
        self._url = url
        self._min = _SEVERITY_ORDER[min_severity]
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._max_pending = max_pending
        self._pending: set[asyncio.Task] = set()

    def should_notify(self, event: Event) -> bool:
        return _SEVERITY_ORDER.get(event.severity.value, 0) >= self._min

    def spawn(self, event: Event) -> None:
        """Fire-and-forget delivery, bounded by ``max_pending``."""
        if not self.should_notify(event):
            return
        if len(self._pending) >= self._max_pending:
            logger.warning(
                "webhook drop: %s at pending capacity (%s)",
                event.event_id,
                self._max_pending,
            )
            return
        task = asyncio.get_running_loop().create_task(self.send(event))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def send(self, event: Event) -> bool:
        """One delivery attempt; True on 2xx. Never raises."""
        try:
            response = await self._client.post(
                self._url,
                json=event.model_dump(mode="json"),
                headers={
                    "X-Vision-Event-Type": event.event_type,
                    "X-Vision-Event-Id": event.event_id,
                },
            )
        except Exception:  # noqa: BLE001 - best-effort by design
            logger.warning("webhook delivery failed for %s", event.event_id)
            return False
        if response.status_code >= 300:
            logger.warning(
                "webhook rejected %s: HTTP %s",
                event.event_id,
                response.status_code,
            )
            return False
        return True

    async def drain(self, timeout: float = 5.0) -> None:
        """Wait for in-flight deliveries (tests, orderly shutdown)."""
        if not self._pending:
            return
        await asyncio.wait(list(self._pending), timeout=timeout)

    async def aclose(self) -> None:
        await self.drain()
        await self._client.aclose()


class NotifyingEventRepository:
    """Event repository decorator: persist first, then notify.

    All reads/writes pass through to the inner repository; ``add``
    additionally spawns a bounded webhook delivery for events at or
    above the notifier's minimum severity.
    """

    def __init__(self, inner: EventRepository, notifier: WebhookNotifier) -> None:
        self._inner = inner
        self.notifier = notifier

    async def add(self, event: Event) -> None:
        await self._inner.add(event)
        self.notifier.spawn(event)

    async def ack(
        self, event_id: str, *, actor: str, at: datetime | None = None
    ) -> Event | None:
        return await self._inner.ack(event_id, actor=actor, at=at)

    async def get(self, event_id: str) -> Event | None:
        return await self._inner.get(event_id)

    async def list(self, filter=None):
        return await self._inner.list(filter)

    async def delete(self, event_id: str) -> bool:
        return await self._inner.delete(event_id)

    async def purge_started_before(self, cutoff: datetime) -> int:
        return await self._inner.purge_started_before(cutoff)
