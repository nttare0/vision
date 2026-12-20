"""Durable webhook outbox (audit finding 07 / V-16).

The outbox makes notification delivery recoverable: rows survive
process restarts, transient failures retry with bounded exponential
backoff, permanent rejections and exhausted attempts become
dead-letters, and delivery status is exposed over HTTP. The legacy
in-memory bounded path (no outbox) is covered by
``test_event_ack_notify.py``.
"""

from __future__ import annotations

import asyncio
import time

import httpx

from vision_api.runtime import build_app_from_env
from vision_contracts import Event, Provenance, Severity
from vision_core.notify import WebhookNotifier
from vision_core.storage import SqliteWebhookOutbox

TOKEN = "outbox-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
URL = "http://hooks.test/ingest"


def _env(tmp_path, **extra) -> dict:
    env = {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",
    }
    env.update(extra)
    return env


def _event(event_id: str = "e1", severity: str = "warning") -> Event:
    return Event(
        event_id=event_id,
        source_id="cam1",
        domain="universal",
        event_type="zone_entry",
        severity=Severity(severity),
        summary="something happened",
        provenance=Provenance(pipeline_version="test/1.0"),
    )


def _fast(notifier_kwargs: dict) -> dict:
    notifier_kwargs.setdefault("poll_interval", 0.05)
    notifier_kwargs.setdefault("backoff_base", 0.05)
    notifier_kwargs.setdefault("backoff_cap", 0.2)
    return notifier_kwargs


async def _wait_for(predicate, *, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        if predicate():
            return
        if loop.time() > deadline:
            raise AssertionError("condition not met within timeout")
        await asyncio.sleep(0.02)


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler), timeout=5.0
    )


class TestOutboxDelivery:
    async def test_spawn_queues_then_delivers(self, tmp_path):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200)

        outbox = SqliteWebhookOutbox(tmp_path / "events.db")
        client = _client(handler)
        notifier = WebhookNotifier(URL, client=client, outbox=outbox, **_fast({}))
        try:
            notifier.spawn(_event("warn-1"))
            await notifier.drain()  # enqueue finished
            await _wait_for(lambda: notifier_stats_done(outbox))
            stats = await outbox.stats()
            assert stats == {"pending": 0, "delivered": 1, "dead": 0}
            assert len(captured) == 1
            assert captured[0].headers["X-Vision-Event-Id"] == "warn-1"
            assert captured[0].headers["X-Vision-Event-Type"] == "zone_entry"
        finally:
            await notifier.aclose()
            await client.aclose()

    async def test_duplicate_enqueue_is_idempotent(self, tmp_path):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200)

        outbox = SqliteWebhookOutbox(tmp_path / "events.db")
        client = _client(handler)
        notifier = WebhookNotifier(URL, client=client, outbox=outbox, **_fast({}))
        try:
            notifier.spawn(_event("dup"))
            notifier.spawn(_event("dup"))
            await notifier.drain()
            await _wait_for(lambda: _done(outbox, "dup"))
            stats = await outbox.stats()
            assert stats["delivered"] == 1
            assert stats["pending"] == 0
            # one row → one delivery
            assert len(captured) == 1
        finally:
            await notifier.aclose()
            await client.aclose()

    async def test_outage_retries_with_backoff_then_delivers(self, tmp_path):
        up = asyncio.Event()
        calls: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(time.time())
            return httpx.Response(200) if up.is_set() else httpx.Response(503)

        outbox = SqliteWebhookOutbox(tmp_path / "events.db")
        client = _client(handler)
        notifier = WebhookNotifier(URL, client=client, outbox=outbox, **_fast({}))
        try:
            notifier.spawn(_event("flaky"))
            await notifier.drain()
            # outage: the row keeps retrying, never dropped
            await _wait_for(
                lambda: _attempts(outbox, "flaky") >= 2, timeout=5.0
            )
            row = _row(outbox, "flaky")
            assert row["state"] == "pending"
            # backoff: next attempt is scheduled in the future
            assert row["next_attempt_at"] >= calls[0] + 0.04
            # endpoint recovers → delivered
            up.set()
            await _wait_for(lambda: _state(outbox, "flaky") == "delivered")
            assert (await outbox.stats())["delivered"] == 1
        finally:
            await notifier.aclose()
            await client.aclose()

    async def test_restart_resumes_pending_rows(self, tmp_path):
        db = tmp_path / "events.db"

        # process 1: endpoint down, then the process stops
        failing = _client(lambda req: httpx.Response(500))
        first = WebhookNotifier(
            URL, client=failing, outbox=SqliteWebhookOutbox(db), **_fast({})
        )
        first.spawn(_event("survivor"))
        await first.drain()
        await _wait_for(lambda: _attempts(SqliteWebhookOutbox(db), "survivor") >= 1)
        await first.aclose()
        await failing.aclose()

        # process 2: fresh notifier over the same outbox resumes delivery
        delivered: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            delivered.append(request.headers.get("x-vision-event-id", ""))
            return httpx.Response(200)

        outbox2 = SqliteWebhookOutbox(db)
        ok = _client(handler)
        second = WebhookNotifier(URL, client=ok, outbox=outbox2, **_fast({}))
        try:
            second.start()  # what the app lifespan does on startup
            await _wait_for(lambda: _state(outbox2, "survivor") == "delivered")
            assert "survivor" in delivered
            assert (await outbox2.stats())["pending"] == 0
        finally:
            await second.aclose()
            await ok.aclose()

    async def test_exhausted_attempts_become_dead_letter(self, tmp_path):
        outbox = SqliteWebhookOutbox(tmp_path / "events.db")
        client = _client(lambda req: httpx.Response(500))
        notifier = WebhookNotifier(
            URL,
            client=client,
            outbox=outbox,
            max_attempts=2,
            **_fast({}),
        )
        try:
            notifier.spawn(_event("doomed"))
            await notifier.drain()
            await _wait_for(lambda: _state(outbox, "doomed") == "dead")
            stats = await outbox.stats()
            assert stats == {"pending": 0, "delivered": 0, "dead": 1}
            dead = await outbox.list_dead()
            assert dead[0]["event_id"] == "doomed"
            assert dead[0]["attempts"] == 2
            assert dead[0]["last_status"] == "500"
            # a dead row is never retried
            attempts_after = dead[0]["attempts"]
            await asyncio.sleep(0.15)
            dead2 = await outbox.list_dead()
            assert dead2[0]["attempts"] == attempts_after
        finally:
            await notifier.aclose()
            await client.aclose()

    async def test_permanent_4xx_dead_letters_immediately(self, tmp_path):
        outbox = SqliteWebhookOutbox(tmp_path / "events.db")
        client = _client(lambda req: httpx.Response(400))
        notifier = WebhookNotifier(URL, client=client, outbox=outbox, **_fast({}))
        try:
            notifier.spawn(_event("poison"))
            await notifier.drain()
            await _wait_for(lambda: _state(outbox, "poison") == "dead")
            dead = await outbox.list_dead()
            assert dead[0]["attempts"] == 1  # no retries for 4xx
            assert dead[0]["last_status"] == "400"
        finally:
            await notifier.aclose()
            await client.aclose()

    async def test_severity_gate_never_enqueues(self, tmp_path):
        outbox = SqliteWebhookOutbox(tmp_path / "events.db")
        client = _client(lambda req: httpx.Response(200))
        notifier = WebhookNotifier(
            URL, min_severity="warning", client=client, outbox=outbox, **_fast({})
        )
        try:
            notifier.spawn(_event("quiet", severity="info"))
            await notifier.drain()
            await asyncio.sleep(0.15)
            assert await outbox.stats() == {
                "pending": 0,
                "delivered": 0,
                "dead": 0,
            }
        finally:
            await notifier.aclose()
            await client.aclose()

    async def test_aclose_stops_delivery_loop(self, tmp_path):
        outbox = SqliteWebhookOutbox(tmp_path / "events.db")
        client = _client(lambda req: httpx.Response(200))
        notifier = WebhookNotifier(URL, client=client, outbox=outbox, **_fast({}))
        notifier.start()
        assert notifier._loop_task is not None and not notifier._loop_task.done()  # noqa: SLF001
        await notifier.aclose()
        assert notifier._loop_task is None  # noqa: SLF001
        await client.aclose()


class TestOutboxStatusRoute:
    async def test_status_endpoint_reports_stats_and_dead_letters(
        self, tmp_path
    ):
        app = build_app_from_env(
            _env(tmp_path, VISION_WEBHOOK_URL="http://user:secret@hooks.test/x")
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        try:
            # seed one dead row directly (status reporting must not
            # depend on a live delivery loop)
            outbox = SqliteWebhookOutbox(tmp_path / "data" / "events.db")
            assert await outbox.enqueue(
                event_id="dead-1",
                destination="http://user:secret@hooks.test/x",
                payload="{}",
                now=time.time(),
            )
            await outbox.mark_dead("dead-1", "http://user:secret@hooks.test/x",
                                   last_status="401")

            resp = await client.get("/api/v1/webhook-outbox", headers=AUTH)
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["pending"] == 0
            assert body["dead"] == 1
            assert len(body["dead_letters"]) == 1
            entry = body["dead_letters"][0]
            assert entry["event_id"] == "dead-1"
            assert entry["last_status"] == "401"
            # credentials never leave the API (V-12 redaction)
            assert "secret" not in resp.text
            assert "user:secret@" not in entry["destination"]

            # auth is mandatory
            anon = await client.get("/api/v1/webhook-outbox")
            assert anon.status_code in (401, 403)
        finally:
            await client.aclose()
            await app.state.webhook_notifier.aclose()


# ---------------------------------------------------------------------------
# small sync predicates over the outbox (tests only)
# ---------------------------------------------------------------------------


def _row(outbox: SqliteWebhookOutbox, event_id: str) -> dict:
    with outbox._lock:  # noqa: SLF001
        row = outbox._conn.execute(  # noqa: SLF001
            "SELECT * FROM webhook_outbox WHERE event_id = ?", (event_id,)
        ).fetchone()
    assert row is not None, f"no outbox row for {event_id}"
    return dict(row)


def _state(outbox: SqliteWebhookOutbox, event_id: str) -> str:
    return _row(outbox, event_id)["state"]


def _attempts(outbox: SqliteWebhookOutbox, event_id: str) -> int:
    return int(_row(outbox, event_id)["attempts"])


def _done(outbox: SqliteWebhookOutbox, event_id: str) -> bool:
    return _state(outbox, event_id) == "delivered"


def notifier_stats_done(outbox: SqliteWebhookOutbox) -> bool:
    return _state(outbox, "warn-1") == "delivered"
