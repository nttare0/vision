"""Webhook notifications for persisted events (V-07, durable outbox V-16).

Deterministic, persist-first delivery: an event is always persisted
first, then queued in the durable ``webhook_outbox`` table and POSTed
as JSON to the configured webhook. A dead endpoint never blocks or
fails the emission path (camera sessions, workers, ingest).

With an outbox (the API/runtime default) nothing is dropped: the
delivery loop retries transient failures with bounded exponential
backoff, parks poison messages as ``dead`` (dead-letter), and resumes
pending rows after a process restart. Without an outbox (direct
construction, tests) the legacy bounded fire-and-forget behavior is
kept: at most ``max_pending`` in-flight tasks, extras dropped with a
warning.

Integrations beyond a single receiver:

- **Fan-out** — ``url`` accepts one URL or a sequence. Each event is
  queued/delivered once per destination (the outbox primary key is
  ``(event_id, destination)``), so one endpoint being down never
  delays the others.
- **Signing** — with ``secret`` (or a per-destination ``secrets``
  map) every POST carries ``X-Vision-Timestamp`` and
  ``X-Vision-Signature: sha256=<hex>``, an HMAC-SHA256 over
  ``f"{timestamp}.".encode() + body`` where ``body`` is the exact
  bytes sent. Receivers can verify authenticity and reject replays
  outside their tolerance window; see ``docs/integrations.md``.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from collections.abc import Mapping, Sequence
from datetime import datetime

import httpx

from vision_contracts import Event

from .storage import EventRepository

logger = logging.getLogger("vision_core.notify")

__all__ = ["NotifyingEventRepository", "WebhookNotifier", "sign_body"]

# Delivered rows are kept this long for status reporting, then purged.
_DELIVERED_RETENTION_S = 24 * 3600.0

_SEVERITY_ORDER = {
    "debug": 0,
    "info": 1,
    "warning": 2,
    "critical": 3,
}


def sign_body(secret: str, timestamp: int | float, body: bytes) -> str:
    """Return ``sha256=<hex>`` for a webhook body (V-18).

    The signed message is ``f"{timestamp}.".encode() + body`` — binding
    the timestamp into the MAC stops a captured request from being
    replayed outside the receiver's tolerance window. ``body`` must be
    the exact bytes POSTed, not a re-serialization.
    """
    message = f"{int(timestamp)}.".encode() + body
    digest = hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _normalize_urls(url: str | Sequence[str]) -> tuple[str, ...]:
    """One or many destinations → deduped, order-preserving tuple."""
    candidates = [url] if isinstance(url, str) else list(url)
    urls: list[str] = []
    for candidate in candidates:
        cleaned = (candidate or "").strip()
        if not cleaned:
            continue
        if cleaned not in urls:
            urls.append(cleaned)
    if not urls:
        raise ValueError("webhook url is required")
    return tuple(urls)


def _encode_payload(payload: dict) -> bytes:
    """Compact, ASCII-preserving JSON — the bytes we both send and sign."""
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _redact(url: str) -> str:
    """URL safe for logs (no userinfo/query secrets); local import breaks
    an import cycle with the camera session module."""
    from .cameras import redact_url

    return redact_url(url)


class WebhookNotifier:
    """POSTs events to one or more webhook URLs; severity-gated, bounded."""

    def __init__(
        self,
        url: str | Sequence[str],
        *,
        min_severity: str = "warning",
        timeout: float = 5.0,
        max_pending: int = 64,
        client: httpx.AsyncClient | None = None,
        outbox=None,
        max_attempts: int = 8,
        backoff_base: float = 2.0,
        backoff_cap: float = 300.0,
        poll_interval: float = 1.0,
        batch: int = 32,
        secret: str | None = None,
        secrets: Mapping[str, str] | None = None,
    ) -> None:
        if min_severity not in _SEVERITY_ORDER:
            raise ValueError(f"unknown severity: {min_severity}")
        self._urls = _normalize_urls(url)
        # Back-compat convenience: the first destination (or the only one).
        self._url = self._urls[0]
        # Signing: one shared secret, or per-destination overrides.
        # A destination without a secret is delivered unsigned.
        self._secret = (secret or "").strip() or None
        self._secrets = {
            (destination or "").strip(): value
            for destination, value in (secrets or {}).items()
            if (value or "").strip()
        }
        self._min = _SEVERITY_ORDER[min_severity]
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._max_pending = max_pending
        self._pending: set[asyncio.Task] = set()
        # Durable outbox mode (V-16): retries, backoff, dead-letter
        # and restart resume all live in the outbox table.
        self._outbox = outbox
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        self._poll_interval = poll_interval
        self._batch = batch
        self._wake = asyncio.Event()
        self._loop_task: asyncio.Task | None = None

    @property
    def outbox(self):
        """The durable outbox this notifier writes to (None = legacy mode)."""
        return self._outbox

    @property
    def urls(self) -> tuple[str, ...]:
        """The destinations this notifier fans out to (V-18)."""
        return self._urls

    def _secret_for(self, url: str) -> str | None:
        return self._secrets.get(url) or self._secret

    def should_notify(self, event: Event) -> bool:
        return _SEVERITY_ORDER.get(event.severity.value, 0) >= self._min

    def spawn(self, event: Event) -> None:
        """Queue one delivery; bounded by ``max_pending`` (legacy) or
        made durable by the outbox (V-16)."""
        if not self.should_notify(event):
            return
        if self._outbox is None:
            if len(self._pending) >= self._max_pending:
                logger.warning(
                    "webhook drop: %s at pending capacity (%s)",
                    event.event_id,
                    self._max_pending,
                )
                return
            task: asyncio.Task = asyncio.get_running_loop().create_task(
                self.send(event)
            )
            self._pending.add(task)
            task.add_done_callback(self._pending.discard)
            return
        task = asyncio.get_running_loop().create_task(self._enqueue(event))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def _enqueue(self, event: Event) -> None:
        """Persist the delivery intent for every destination (V-16/V-18)."""
        payload = event.model_dump_json()
        try:
            for destination in self._urls:
                await self._outbox.enqueue(
                    event_id=event.event_id,
                    destination=destination,
                    payload=payload,
                    now=time.time(),
                )
        except Exception:  # noqa: BLE001 - emission path must not fail
            logger.warning(
                "webhook outbox enqueue failed for %s",
                event.event_id,
                exc_info=True,
            )
            return
        self.start()
        self._wake.set()

    def start(self) -> None:
        """Run the delivery loop (idempotent); resumes pending rows."""
        if self._outbox is None:
            return
        if self._loop_task is not None and not self._loop_task.done():
            return
        self._loop_task = asyncio.get_running_loop().create_task(
            self._deliver_loop()
        )

    async def _deliver_loop(self) -> None:
        """Sweep due outbox rows until cancelled (shutdown or aclose)."""
        while True:
            try:
                await self._sweep()
            except Exception:  # noqa: BLE001 - the loop must survive
                logger.warning("webhook outbox sweep failed", exc_info=True)
            try:
                # asyncio.timeout (not wait_for): cancelling the loop
                # must interrupt immediately — wait_for's inner task
                # can stall aclose() (same race fixed in rtsp.py).
                async with asyncio.timeout(self._poll_interval):
                    await self._wake.wait()
                self._wake.clear()
            except TimeoutError:
                pass

    async def _sweep(self) -> None:
        """Attempt every due pending row once; update its durable state."""
        rows = await self._outbox.due(time.time(), limit=self._batch)
        for row in rows:
            payload = json.loads(row["payload"])
            delivered, label, transient = await self._post(
                row["destination"],
                payload,
                event_type=str(payload.get("event_type") or ""),
                event_id=row["event_id"],
            )
            attempts = int(row["attempts"]) + 1
            if delivered:
                await self._outbox.mark_delivered(
                    row["event_id"], row["destination"], label, now=time.time()
                )
            elif transient and attempts < self._max_attempts:
                delay = min(
                    self._backoff_cap,
                    self._backoff_base * (2 ** (attempts - 1)),
                )
                await self._outbox.mark_retry(
                    row["event_id"],
                    row["destination"],
                    next_attempt_at=time.time() + delay,
                    last_status=label,
                )
            else:
                # permanent rejection (e.g. 4xx) or attempts exhausted
                await self._outbox.mark_dead(
                    row["event_id"], row["destination"], last_status=label
                )
        await self._outbox.purge_delivered(time.time() - _DELIVERED_RETENTION_S)

    async def send(self, event: Event) -> bool:
        """One delivery attempt to every destination; True when all took it.

        Never raises. Each destination is attempted independently: a
        failing endpoint does not stop delivery to the others.
        """
        payload = event.model_dump(mode="json")
        results: list[bool] = []
        for url in self._urls:
            delivered, label, _transient = await self._post(
                url,
                payload,
                event_type=event.event_type,
                event_id=event.event_id,
            )
            results.append(delivered)
            if not delivered:
                logger.warning(
                    "webhook delivery failed for %s to %s (%s)",
                    event.event_id,
                    _redact(url),
                    label,
                )
        return all(results)

    async def _post(
        self, url: str, payload: dict, *, event_type: str, event_id: str
    ) -> tuple[bool, str, bool]:
        """POST one payload; returns (delivered, status label, transient).

        2xx and 409 (receiver already has it) count as delivered;
        429/5xx/network errors are transient (retry with backoff);
        any other 4xx is a permanent rejection → dead-letter.

        The body is serialized once here and sent verbatim, so the
        ``X-Vision-Signature`` MAC covers exactly the bytes on the wire
        (V-18). Signing is skipped for destinations without a secret.
        """
        body = _encode_payload(payload)
        timestamp = int(time.time())
        headers = {
            "Content-Type": "application/json",
            "X-Vision-Event-Type": event_type,
            "X-Vision-Event-Id": event_id,
            "X-Vision-Timestamp": str(timestamp),
        }
        secret = self._secret_for(url)
        if secret:
            headers["X-Vision-Signature"] = sign_body(secret, timestamp, body)
        try:
            response = await self._client.post(
                url, content=body, headers=headers
            )
        except Exception:  # noqa: BLE001 - best-effort by design
            return False, "error", True
        code = response.status_code
        if 200 <= code < 300 or code == 409:
            return True, str(code), False
        if code == 429 or code >= 500:
            return False, str(code), True
        return False, str(code), False

    async def drain(self, timeout: float = 5.0) -> None:
        """Wait for in-flight deliveries (tests, orderly shutdown)."""
        if not self._pending:
            return
        await asyncio.wait(list(self._pending), timeout=timeout)

    async def aclose(self) -> None:
        """Orderly shutdown: stop the delivery loop, drain, close (V-16)."""
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
        self._loop_task = None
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
