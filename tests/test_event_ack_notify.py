"""Event acknowledgement + webhook notifications (blueprint V-07).

Three layers: ack persistence (survives replay AND restart, migrates
old databases), the bounded severity-gated webhook notifier, and the
HTTP surface (ack endpoint, acked filter, audit) — plus an end-to-end
case where an env-configured webhook receives a real ingest.
"""

from __future__ import annotations

import asyncio
import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx

from vision_api.runtime import build_app_from_env
from vision_contracts import Event, Provenance, Severity
from vision_core.notify import NotifyingEventRepository, WebhookNotifier
from vision_core.storage import (
    EventFilter,
    EventRepository,
    SqliteEventRepository,
)

TOKEN = "ack-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _env(tmp_path, **extra) -> dict:
    env = {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",
    }
    env.update(extra)
    return env


def _event(
    event_id: str = "e1",
    severity: str = "warning",
    event_type: str = "zone_entry",
) -> Event:
    return Event(
        event_id=event_id,
        source_id="cam1",
        domain="universal",
        event_type=event_type,
        severity=Severity(severity),
        summary="something happened",
        provenance=Provenance(pipeline_version="test/1.0"),
    )


class _RecordingNotifier(WebhookNotifier):
    """WebhookNotifier with a controllable in-flight gate."""

    def __init__(self, *args, gate: asyncio.Event | None = None, **kwargs):
        kwargs.setdefault("max_pending", 64)
        kwargs.setdefault("client", httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200)),
            timeout=5.0,
        ))
        super().__init__(*args, **kwargs)
        self._gate = gate
        self.sent: list[Event] = []

    async def send(self, event: Event) -> bool:
        if self._gate is not None:
            await self._gate.wait()
        self.sent.append(event)
        return True


class TestAckContract:
    def test_event_defaults_unacked(self):
        event = _event()
        assert event.acked_at is None and event.acked_by is None

    def test_event_view_mirrors_ack_fields(self):
        from vision_api.app import EventView

        acked = _event().model_copy(
            update={
                "acked_at": datetime.now(timezone.utc),
                "acked_by": "default",
            }
        )
        view = EventView.model_validate(acked.model_dump())
        assert view.acked_by == "default"
        assert view.acked_at is not None


class TestAckStorage:
    async def test_ack_sets_fields_and_unknown_is_none(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "events.db")
        await repo.add(_event())
        acked = await repo.ack("e1", actor="alice")
        assert acked is not None
        assert acked.acked_by == "alice"
        assert acked.acked_at is not None
        assert await repo.ack("missing", actor="alice") is None

    async def test_ack_filter(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "events.db")
        await repo.add(_event("e1"))
        await repo.add(_event("e2", severity="info"))
        await repo.ack("e1", actor="alice")
        pending = await repo.list(EventFilter(acked=False))
        assert [e.event_id for e in pending] == ["e2"]
        done = await repo.list(EventFilter(acked=True))
        assert [e.event_id for e in done] == ["e1"]
        everything = await repo.list(EventFilter())
        assert len(everything) == 2

    async def test_ack_survives_content_replay(self, tmp_path):
        """Re-adding the same event_id must not clear the ack."""
        repo = SqliteEventRepository(tmp_path / "events.db")
        await repo.add(_event())
        await repo.ack("e1", actor="alice")
        await repo.add(_event())  # replay with same id
        got = await repo.get("e1")
        assert got is not None and got.acked_by == "alice"

    async def test_ack_survives_restart(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "events.db")
        await repo.add(_event())
        await repo.ack("e1", actor="alice")
        reopened = SqliteEventRepository(tmp_path / "events.db")
        got = await reopened.get("e1")
        assert got is not None and got.acked_by == "alice"
        assert got.acked_at is not None

    async def test_old_database_gains_ack_columns_via_migration(self, tmp_path):
        import sqlite3

        path = tmp_path / "old.db"
        conn = sqlite3.connect(path)
        conn.execute(
            """
            CREATE TABLE events (
                event_id TEXT PRIMARY KEY,
                schema_version TEXT NOT NULL,
                source_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                event_type TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                severity TEXT NOT NULL,
                summary TEXT NOT NULL,
                metrics TEXT NOT NULL,
                asset_refs TEXT NOT NULL,
                detections TEXT NOT NULL DEFAULT '[]',
                provenance TEXT NOT NULL
            )
            """
        )
        raw = _event().model_dump(mode="json")
        conn.execute(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "e1", "1.0", "cam1", "universal", "zone_entry",
                "2026-01-01T00:00:00+00:00", None, "warning", "s",
                "{}", "[]", "[]", json.dumps(raw["provenance"]),
            ),
        )
        conn.commit()
        conn.close()

        repo = SqliteEventRepository(path)  # runs migrations
        acked = await repo.ack("e1", actor="alice")
        assert acked is not None and acked.acked_by == "alice"


class TestWebhookNotifier:
    async def test_warning_event_is_delivered(self):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200)

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), timeout=5.0
        )
        notifier = WebhookNotifier("http://hooks.test/x", client=client)
        event = _event(severity="warning")
        await notifier.send(event)
        assert len(captured) == 1
        body = json.loads(captured[0].content)
        assert body["event_id"] == "e1"
        assert body["severity"] == "warning"
        assert captured[0].headers["X-Vision-Event-Type"] == "zone_entry"
        await client.aclose()

    async def test_min_severity_gate(self):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200)

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), timeout=5.0
        )
        notifier = WebhookNotifier(
            "http://hooks.test/x", min_severity="warning", client=client
        )
        assert notifier.should_notify(_event(severity="info")) is False
        assert notifier.should_notify(_event(severity="critical")) is True
        notifier.spawn(_event("info-1", severity="info"))
        notifier.spawn(_event("warn-1", severity="warning"))
        await notifier.drain()
        assert [json.loads(r.content)["event_id"] for r in captured] == ["warn-1"]
        await client.aclose()

    async def test_delivery_failure_never_raises(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500)

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), timeout=5.0
        )
        notifier = WebhookNotifier("http://hooks.test/x", client=client)
        assert await notifier.send(_event()) is False

        def boom(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("nope")

        client2 = httpx.AsyncClient(
            transport=httpx.MockTransport(boom), timeout=5.0
        )
        notifier2 = WebhookNotifier("http://hooks.test/x", client=client2)
        assert await notifier2.send(_event()) is False
        await client.aclose()
        await client2.aclose()

    async def test_pending_is_bounded(self):
        gate = asyncio.Event()
        notifier = _RecordingNotifier(
            "http://hooks.test/x", gate=gate, max_pending=2
        )
        for i in range(5):
            notifier.spawn(_event(f"e{i}", severity="warning"))
            await asyncio.sleep(0)  # let tasks start
        assert len(notifier._pending) <= 2  # noqa: SLF001
        gate.set()
        await notifier.drain()
        assert len(notifier.sent) <= 2
        await notifier.aclose()


class TestNotifyingRepository:
    async def test_wraps_and_delegates(self, tmp_path):
        inner = SqliteEventRepository(tmp_path / "events.db")
        notifier = _RecordingNotifier("http://hooks.test/x")
        repo = NotifyingEventRepository(inner, notifier)
        assert isinstance(repo, EventRepository)

        await repo.add(_event())
        await notifier.drain()
        assert [e.event_id for e in notifier.sent] == ["e1"]
        # persistence went to the inner store
        assert await inner.get("e1") is not None
        # ack delegates through
        acked = await repo.ack("e1", actor="alice")
        assert acked is not None and acked.acked_by == "alice"
        assert (await repo.get("e1")).acked_by == "alice"
        assert await repo.list(EventFilter(acked=True)) is not None
        assert await repo.delete("e1") is True
        await notifier.aclose()


class TestAckHttp:
    @staticmethod
    def _client(tmp_path) -> httpx.AsyncClient:
        app = build_app_from_env(_env(tmp_path))
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    async def test_ack_endpoint_filter_and_audit(self, tmp_path):
        client = self._client(tmp_path)
        body = _event().model_dump(mode="json")
        ingested = await client.post("/api/v1/events", json=body, headers=AUTH)
        assert ingested.status_code == 202, ingested.text

        # unknown → 404
        missing = await client.post("/api/v1/events/nope/ack", headers=AUTH)
        assert missing.status_code == 404

        acked = await client.post("/api/v1/events/e1/ack", headers=AUTH)
        assert acked.status_code == 200, acked.text
        payload = acked.json()
        assert payload["acked_by"] == "default"  # legacy token name
        assert payload["acked_at"] is not None

        # visible on read-back and via filter
        got = await client.get("/api/v1/events/e1", headers=AUTH)
        assert got.json()["acked_by"] == "default"
        pending = await client.get(
            "/api/v1/events", params={"acked": "false"}, headers=AUTH
        )
        assert pending.json()["events"] == []
        done = await client.get(
            "/api/v1/events", params={"acked": "true"}, headers=AUTH
        )
        assert [e["event_id"] for e in done.json()["events"]] == ["e1"]

        # re-ack is idempotent (refreshes actor)
        again = await client.post("/api/v1/events/e1/ack", headers=AUTH)
        assert again.status_code == 200
        assert again.json()["acked_by"] == "default"

        audit = await client.get("/api/v1/audit", headers=AUTH)
        actions = [entry["action"] for entry in audit.json()]
        assert actions.count("event.ack") == 2

        # auth required
        anon = httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=build_app_from_env(_env(tmp_path / "anon"))
            ),
            base_url="http://test",
        )
        assert (
            await anon.post("/api/v1/events/e1/ack")
        ).status_code in (401, 403)


class _HookHandler(BaseHTTPRequestHandler):
    """Tiny capture server: appends JSON bodies to ``received``."""

    received: list[dict] = []

    def do_POST(self):  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).received.append(body)
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):  # silence test output
        pass


class TestWebhookEnvEndToEnd:
    async def test_env_configured_webhook_receives_ingest(
        self, tmp_path, socket_enabled
    ):
        server = HTTPServer(("127.0.0.1", 0), _HookHandler)
        _HookHandler.received = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/hook"
        try:
            app = build_app_from_env(_env(tmp_path, VISION_WEBHOOK_URL=url))
            client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            )
            # warning → delivered
            await client.post(
                "/api/v1/events",
                json=_event("warn-1", severity="warning").model_dump(mode="json"),
                headers=AUTH,
            )
            for _ in range(100):
                if any(b["event_id"] == "warn-1" for b in _HookHandler.received):
                    break
                await asyncio.sleep(0.05)
            ids = [b["event_id"] for b in _HookHandler.received]
            assert "warn-1" in ids, f"webhook never fired: {ids}"

            # info → gated out
            await client.post(
                "/api/v1/events",
                json=_event("info-1", severity="info").model_dump(mode="json"),
                headers=AUTH,
            )
            await asyncio.sleep(0.3)
            ids = [b["event_id"] for b in _HookHandler.received]
            assert "info-1" not in ids

            # without the env var nothing wraps the repository
            from vision_api.runtime import _build_stores

            _, events, _, _ = _build_stores(_env(tmp_path / "plain"))
            assert isinstance(events, SqliteEventRepository)
            _, notified, _, _ = _build_stores(
                _env(tmp_path / "hooked", VISION_WEBHOOK_URL=url)
            )
            assert isinstance(notified, NotifyingEventRepository)
        finally:
            # stop the outbox delivery loop the app started (no
            # lifespan under ASGITransport — V-16)
            await app.state.webhook_notifier.aclose()
            server.shutdown()
            server.server_close()
