"""Tests for the edge runtime: outbox, sync engine, agent, offline acceptance."""

import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EDGE_SRC = REPO_ROOT / "packages" / "vision-edge" / "src"
API_SRC = REPO_ROOT / "packages" / "vision-api" / "src"
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(EDGE_SRC), str(API_SRC), str(CONTRACTS_SRC), str(CORE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_api import create_app  # noqa: E402
from vision_contracts import AnalysisRequest, Event, Provenance  # noqa: E402
from vision_core import VisionEngine  # noqa: E402
from vision_core.providers import MockProvider, ProviderRouter  # noqa: E402
from vision_core.providers.protocol import ContentPart  # noqa: E402
from vision_core.storage import SqliteEventRepository  # noqa: E402
from vision_edge import (  # noqa: E402
    EdgeAgent,
    HttpPlatformClient,
    OutboxStatus,
    SqliteOutbox,
    SyncEngine,
)

TOKEN = "edge-token"


def _event(event_id: str) -> Event:
    return Event(
        event_id=event_id,
        source_id="cam_1",
        domain="universal",
        event_type="analysis.completed",
        summary=f"s {event_id}",
        provenance=Provenance(pipeline_version="edge/0.1.0"),
    )


def _outbox(tmp_path, name="outbox.db") -> SqliteOutbox:
    return SqliteOutbox(tmp_path / name)


class FakeClient:
    """In-memory platform client with controllable failures."""

    def __init__(self) -> None:
        self.pushed: list[str] = []
        self.raise_all = False
        self.fail_ids: set[str] = set()

    async def push_event(self, event: Event) -> None:
        if self.raise_all:
            raise ConnectionError("network unreachable")
        if event.event_id in self.fail_ids:
            raise RuntimeError(f"push failed for {event.event_id}")
        self.pushed.append(event.event_id)


def _engine() -> VisionEngine:
    return VisionEngine(
        ProviderRouter(MockProvider(text="all clear")), default_model="mock-1"
    )


def _request(request_id: str) -> AnalysisRequest:
    return AnalysisRequest(
        request_id=request_id,
        source_id="cam_1",
        task="describe_media",
        prompt="what is happening?",
    )


# --------------------------------------------------------------------------- #
# Outbox durability and idempotency
# --------------------------------------------------------------------------- #
class TestOutbox:
    def test_record_roundtrip_survives_restart(self, tmp_path):
        outbox = _outbox(tmp_path)
        outbox.add(_event("e-1"))
        # A fresh connection (process restart) still sees the pending record.
        reopened = _outbox(tmp_path)
        pending = reopened.pending()
        assert len(pending) == 1
        assert pending[0].event.event_id == "e-1"
        assert pending[0].status is OutboxStatus.PENDING

    def test_same_event_id_never_enqueues_twice(self, tmp_path):
        outbox = _outbox(tmp_path)
        outbox.add(_event("dup"))
        outbox.add(_event("dup"))
        assert outbox.counts() == {"pending": 1, "synced": 0, "dead": 0}

    def test_mark_synced_checkpoints_record(self, tmp_path):
        outbox = _outbox(tmp_path)
        outbox.add(_event("e-1"))
        record = outbox.pending()[0]
        outbox.mark_synced(record.record_id)
        assert outbox.pending() == []
        assert outbox.counts()["synced"] == 1

    def test_failures_dead_letter_after_max_attempts(self, tmp_path):
        outbox = _outbox(tmp_path)
        outbox.add(_event("e-1"))
        record = outbox.pending()[0]
        assert outbox.record_failure(record.record_id, max_attempts=2) is False
        assert outbox.record_failure(record.record_id, max_attempts=2) is True
        assert outbox.pending() == []
        assert outbox.counts()["dead"] == 1


# --------------------------------------------------------------------------- #
# Sync engine: checkpoints, retry, dead-letter
# --------------------------------------------------------------------------- #
class TestSyncEngine:
    def _filled(self, tmp_path, n=3) -> tuple[SqliteOutbox, FakeClient, SyncEngine]:
        outbox = _outbox(tmp_path)
        for i in range(n):
            outbox.add(_event(f"e-{i}"))
        client = FakeClient()
        return outbox, client, SyncEngine(client, outbox)

    async def test_syncs_all_pending_records(self, tmp_path):
        outbox, client, engine = self._filled(tmp_path, 3)
        report = await engine.sync_once()
        assert report.model_dump() == {"pushed": 3, "failed": 0, "dead": 0, "pending": 0}
        assert sorted(client.pushed) == ["e-0", "e-1", "e-2"]
        assert outbox.counts()["synced"] == 3

    async def test_offline_then_reconnect_syncs_without_loss(self, tmp_path):
        outbox, client, engine = self._filled(tmp_path, 3)
        client.raise_all = True
        offline = await engine.sync_once()
        assert offline.failed == 3
        assert offline.pending == 3  # checkpoint: nothing lost, nothing synced
        assert client.pushed == []

        client.raise_all = False
        recovered = await engine.sync_once()
        assert recovered.pushed == 3
        assert recovered.pending == 0
        assert sorted(client.pushed) == ["e-0", "e-1", "e-2"]

    async def test_partial_failure_resumes_only_unpushed(self, tmp_path):
        outbox, client, engine = self._filled(tmp_path, 3)
        client.fail_ids = {"e-1"}
        first = await engine.sync_once()
        assert first.pushed == 2
        assert first.failed == 1
        assert first.pending == 1
        assert sorted(client.pushed) == ["e-0", "e-2"]  # e-1 never marked synced

        client.fail_ids = set()
        second = await engine.sync_once()
        assert second.pushed == 1
        assert second.pending == 0
        # Only the unpushed record was retried — checkpoints prevent re-sends.
        assert sorted(client.pushed) == ["e-0", "e-1", "e-2"]

    async def test_dead_letter_stops_endless_retry(self, tmp_path):
        outbox = _outbox(tmp_path)
        outbox.add(_event("e-1"))
        client = FakeClient()
        client.raise_all = True
        engine = SyncEngine(client, outbox, max_attempts=1)
        report = await engine.sync_once()
        assert report.dead == 1
        assert report.pending == 0
        # A later sync does not touch the dead record.
        followup = await engine.sync_once()
        assert followup.model_dump() == {"pushed": 0, "failed": 0, "dead": 0, "pending": 0}


# --------------------------------------------------------------------------- #
# Edge agent: local analysis → outbox
# --------------------------------------------------------------------------- #
class TestEdgeAgent:
    async def test_analyze_and_record_durably(self, tmp_path):
        outbox = _outbox(tmp_path)
        agent = EdgeAgent(engine=_engine(), outbox=outbox)
        request = _request("req-edge-1")
        event = await agent.analyze_and_record(
            request, [ContentPart.from_text("describe")]
        )
        assert event.event_id == "req-edge-1"
        assert event.summary == "all clear"
        assert event.provenance.model_provider == "mock"
        pending = outbox.pending()
        assert len(pending) == 1
        assert pending[0].event.event_id == "req-edge-1"


# --------------------------------------------------------------------------- #
# HTTP client against the real API (idempotent ingest)
# --------------------------------------------------------------------------- #
class TestHttpPlatformClient:
    async def test_push_event_is_idempotent_server_side(self, tmp_path):
        platform_events = SqliteEventRepository(tmp_path / "platform.db")
        app = create_app(
            worker=None,  # not used by ingest tests
            jobs=None,
            events=platform_events,
            api_token=TOKEN,
        )
        asgi = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        client = HttpPlatformClient("", TOKEN, client=asgi)
        try:
            await client.push_event(_event("e-sync"))
            await client.push_event(_event("e-sync"))  # re-push after lost ack
            page = await platform_events.list()
            assert [e.event_id for e in page] == ["e-sync"]
        finally:
            await asgi.aclose()


# --------------------------------------------------------------------------- #
# Blueprint Phase 5 acceptance: offline → reconnect → sync once, no duplicates
# --------------------------------------------------------------------------- #
class TestOfflineAcceptance:
    async def test_disconnect_process_reconnect_sync_once(self, tmp_path):
        # --- platform side (real API + real repository) ---
        platform_events = SqliteEventRepository(tmp_path / "platform.db")
        app = create_app(
            worker=None, jobs=None, events=platform_events, api_token=TOKEN
        )
        asgi = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

        # --- edge side ---
        outbox = _outbox(tmp_path)
        agent = EdgeAgent(engine=_engine(), outbox=outbox)
        inner = HttpPlatformClient("", TOKEN, client=asgi)
        gate = SimpleNamespace(online=True)

        class GatedClient:
            async def push_event(self, event: Event) -> None:
                if not gate.online:
                    raise ConnectionError("network unreachable")
                await inner.push_event(event)

        engine = SyncEngine(GatedClient(), outbox)
        try:
            # 1. Internet down: analyze locally, record durably.
            gate.online = False
            await agent.analyze_and_record(
                _request("req-offline-1"), [ContentPart.from_text("describe")]
            )
            assert outbox.counts()["pending"] == 1
            assert await platform_events.list() == []  # nothing at platform yet

            # 2. Sync while still offline: record stays pending (no loss).
            offline_report = await engine.sync_once()
            assert offline_report.pending == 1
            assert offline_report.pushed == 0

            # 3. Reconnect: sync drains the outbox exactly once.
            gate.online = True
            online_report = await engine.sync_once()
            assert online_report.pushed == 1
            assert online_report.pending == 0
            stored = await platform_events.list()
            assert [e.event_id for e in stored] == ["req-offline-1"]

            # 4. Extra sync runs (retries, restarts) never duplicate.
            await engine.sync_once()
            await engine.sync_once()
            stored = await platform_events.list()
            assert [e.event_id for e in stored] == ["req-offline-1"]
            assert outbox.counts() == {"pending": 0, "synced": 1, "dead": 0}
        finally:
            await asgi.aclose()
