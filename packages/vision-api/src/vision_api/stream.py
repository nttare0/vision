"""Live event push (V-18): in-process hub + Server-Sent Events.

Polling ``GET /api/v1/events`` is fine for dashboards, but integrations
(Node-RED, n8n, custom bridges, HA ``rest`` sensors) want the event the
moment it is persisted. This module adds a push path without a broker:

- ``EventStreamHub`` — a bounded, drop-oldest fan-out to in-process
  subscribers. Publishing never blocks the emission path and never
  raises: a slow consumer loses its oldest queued frame instead of
  applying backpressure to a camera window.
- ``StreamingEventRepository`` — a decorating ``EventRepository`` that
  publishes after the inner repository has stored the event, so
  subscribers only ever see durable events (persist-first, V-16 order).
- ``event_source`` — the SSE frame generator behind
  ``GET /api/v1/events/stream``: a ``ready`` frame, one
  ``text/event-stream`` frame per event, and ``: heartbeat`` comments
  so proxies keep the connection open.

The hub is process-local: two API replicas each stream their own
emissions. Cross-replica fan-out is deliberately out of scope until a
broker exists (see ``docs/integrations.md`` for the supported topologies).
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime

from vision_contracts import Event

logger = logging.getLogger("vision_api.stream")

__all__ = [
    "EventStreamHub",
    "EventStreamSubscription",
    "StreamingEventRepository",
    "event_source",
    "format_sse_event",
]

# Default per-subscriber buffer. 64 frames is ~an hour of typical
# camera-window traffic; a consumer that falls further behind is
# served the newest frames instead of stalling the emitter.
DEFAULT_QUEUE_SIZE = 64

# Comment sent when no event is available; keeps proxies from timing
# out an idle connection (SSE has no ping of its own).
DEFAULT_HEARTBEAT_S = 15.0

_SEVERITY_ORDER = {"debug": 0, "info": 1, "warning": 2, "critical": 3}


@dataclass(eq=False)  # identity semantics: subscriptions live in a set
class EventStreamSubscription:
    """One subscriber's bounded queue plus its live-match counters."""

    queue: asyncio.Queue
    dropped: int = 0
    delivered: int = 0
    filters: dict = field(default_factory=dict)

    def matches(self, event: Event) -> bool:
        """Apply the subscription's server-side filters (V-18).

        Supported: ``source_id``, ``event_type`` and ``min_severity``.
        Unknown filters are ignored — the API validates them, and a
        mis-set filter must never silently swallow every event without
        the caller noticing the (empty) stream.
        """
        source_id = self.filters.get("source_id")
        if source_id and event.source_id != source_id:
            return False
        event_type = self.filters.get("event_type")
        if event_type and event.event_type != event_type:
            return False
        minimum = self.filters.get("min_severity")
        if minimum:
            floor = _SEVERITY_ORDER.get(str(minimum), 0)
            if _SEVERITY_ORDER.get(event.severity.value, 0) < floor:
                return False
        return True


class EventStreamHub:
    """Bounded in-process broadcast of persisted events (V-18)."""

    def __init__(self, queue_size: int = DEFAULT_QUEUE_SIZE) -> None:
        if queue_size <= 0:
            raise ValueError("queue_size must be positive")
        self._queue_size = queue_size
        self._subscribers: set[EventStreamSubscription] = set()
        self._published = 0
        self._dropped = 0

    @property
    def subscribers(self) -> int:
        """How many streams are currently attached (health/diagnostics)."""
        return len(self._subscribers)

    @property
    def stats(self) -> dict:
        """Counters for ``GET /api/v1/stream-status`` style reporting."""
        return {
            "subscribers": len(self._subscribers),
            "published": self._published,
            "dropped": self._dropped,
            "queue_size": self._queue_size,
        }

    @contextlib.asynccontextmanager
    async def subscribe(
        self,
        *,
        source_id: str | None = None,
        event_type: str | None = None,
        min_severity: str | None = None,
    ) -> AsyncIterator[EventStreamSubscription]:
        """Attach a subscriber for the duration of the ``async with``."""
        subscription = EventStreamSubscription(
            queue=asyncio.Queue(maxsize=self._queue_size),
            filters={
                key: value
                for key, value in (
                    ("source_id", source_id),
                    ("event_type", event_type),
                    ("min_severity", min_severity),
                )
                if value
            },
        )
        self._subscribers.add(subscription)
        try:
            yield subscription
        finally:
            self._subscribers.discard(subscription)

    def publish(self, event: Event) -> int:
        """Offer one event to every matching subscriber; returns fan-out.

        Never blocks and never raises: a full queue drops its oldest
        frame (counted) so a stalled consumer cannot slow a camera or
        the ingest path.
        """
        self._published += 1
        fanout = 0
        for subscription in list(self._subscribers):
            try:
                if not subscription.matches(event):
                    continue
                while True:
                    try:
                        subscription.queue.put_nowait(event)
                        break
                    except asyncio.QueueFull:
                        try:
                            subscription.queue.get_nowait()
                        except asyncio.QueueEmpty:  # pragma: no cover - race
                            break
                        subscription.dropped += 1
                        self._dropped += 1
                subscription.delivered += 1
                fanout += 1
            except Exception:  # noqa: BLE001 - push must never break persist
                logger.warning("event stream publish failed", exc_info=True)
        return fanout


class StreamingEventRepository:
    """Publish persisted events to a hub, then delegate as before (V-18).

    Wraps whatever repository the runtime built (plain SQLite or the
    notifying webhook decorator) and passes every other call straight
    through, so webhook delivery and API reads are unaffected.
    """

    def __init__(self, inner, hub: EventStreamHub) -> None:
        self._inner = inner
        self.hub = hub

    async def add(self, event: Event) -> None:
        await self._inner.add(event)  # persist (and notify) first
        self.hub.publish(event)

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

    def __getattr__(self, name: str):
        # ``notifier`` and any future repository attribute stay reachable
        # through the decorator (create_app reads events.notifier).
        return getattr(self._inner, name)


def format_sse_event(event: Event) -> str:
    """Render one event as an SSE frame (``event:``/``id:``/``data:``)."""
    payload = json.dumps(
        event.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")
    )
    return f"event: event\nid: {event.event_id}\ndata: {payload}\n\n"


async def event_source(
    hub: EventStreamHub,
    *,
    is_disconnected: Callable[[], object] | None = None,
    source_id: str | None = None,
    event_type: str | None = None,
    min_severity: str | None = None,
    heartbeat: float = DEFAULT_HEARTBEAT_S,
    retry_ms: int = 3000,
) -> AsyncIterator[str]:
    """Yield SSE frames for one subscriber until the client goes away.

    Frames: a ``retry:`` hint + ``ready`` event on connect (so clients
    know the stream is live and how fast to reconnect), then one frame
    per event, with ``: heartbeat`` comments during quiet periods.
    ``is_disconnected`` is polled on every wake so a closed client
    terminates the generator promptly instead of pinning a task.
    """
    async with hub.subscribe(
        source_id=source_id, event_type=event_type, min_severity=min_severity
    ) as subscription:
        ready = json.dumps(
            {"status": "ready", "subscribers": hub.subscribers},
            separators=(",", ":"),
        )
        yield f"retry: {retry_ms}\nevent: ready\ndata: {ready}\n\n"
        while True:
            if is_disconnected is not None:
                gone = is_disconnected()
                if inspect.isawaitable(gone):
                    gone = await gone
                if gone:
                    return
            try:
                async with asyncio.timeout(heartbeat):
                    event = await subscription.queue.get()
            except TimeoutError:
                yield ": heartbeat\n\n"
                continue
            yield format_sse_event(event)
