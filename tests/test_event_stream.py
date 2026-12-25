"""Live event push: hub, persist-first publishing and SSE framing (V-18).

Polling is the fallback; this is the push path. The tests cover the
three seams a consumer depends on:

- a stalled subscriber is dropped-oldest, never backpressured into the
  emission path;
- subscribers only see events the repository actually stored;
- frames are valid ``text/event-stream`` (``retry``/``ready`` header
  frame, ``id:``/``data:`` per event, ``: heartbeat`` when idle).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (
    REPO_ROOT / "packages" / "vision-api" / "src",
    REPO_ROOT / "packages" / "vision-contracts" / "src",
    REPO_ROOT / "packages" / "vision-core" / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from vision_api.stream import (  # noqa: E402
    EventStreamHub,
    StreamingEventRepository,
    event_source,
    format_sse_event,
)
from vision_contracts import Event, Provenance, Severity  # noqa: E402
from vision_core.storage import SqliteEventRepository  # noqa: E402

TOKEN = "stream-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _event(
    event_id: str = "e1",
    *,
    source_id: str = "cam1",
    event_type: str = "zone_entry",
    severity: str = "warning",
) -> Event:
    return Event(
        event_id=event_id,
        source_id=source_id,
        domain="universal",
        event_type=event_type,
        severity=Severity(severity),
        summary="person entered the dock",
        provenance=Provenance(pipeline_version="test/1.0"),
    )


class TestHub:
    async def test_publish_reaches_every_subscriber(self):
        hub = EventStreamHub()
        async with hub.subscribe() as first, hub.subscribe() as second:
            assert hub.subscribers == 2
            assert hub.publish(_event()) == 2
            assert first.queue.get_nowait().event_id == "e1"
            assert second.queue.get_nowait().event_id == "e1"
        assert hub.subscribers == 0

    async def test_filters_are_applied_server_side(self):
        hub = EventStreamHub()
        async with hub.subscribe(source_id="cam9") as subscription:
            assert hub.publish(_event("a", source_id="cam1")) == 0
            assert hub.publish(_event("b", source_id="cam9")) == 1
            assert subscription.queue.get_nowait().event_id == "b"

        async with hub.subscribe(event_type="rule.fired") as typed:
            hub.publish(_event("c", event_type="zone_entry"))
            hub.publish(_event("d", event_type="rule.fired"))
            assert typed.queue.get_nowait().event_id == "d"

        async with hub.subscribe(min_severity="critical") as loud:
            hub.publish(_event("e", severity="warning"))
            hub.publish(_event("f", severity="critical"))
            assert loud.queue.get_nowait().event_id == "f"

    async def test_slow_subscriber_drops_oldest_not_the_newest(self):
        hub = EventStreamHub(queue_size=2)
        async with hub.subscribe() as subscription:
            for index in range(5):
                hub.publish(_event(f"e{index}"))
            queued = [subscription.queue.get_nowait().event_id for _ in range(2)]
        # Newest two survive; the emitter was never blocked.
        assert queued == ["e3", "e4"]
        assert subscription.dropped == 3
        assert hub.stats["dropped"] == 3

    async def test_publish_without_subscribers_is_a_noop(self):
        hub = EventStreamHub()
        assert hub.publish(_event()) == 0
        assert hub.stats["published"] == 1

    def test_queue_size_must_be_positive(self):
        with pytest.raises(ValueError, match="queue_size"):
            EventStreamHub(queue_size=0)


class TestStreamingRepository:
    async def test_publishes_only_after_persist(self, tmp_path):
        inner = SqliteEventRepository(tmp_path / "events.db")
        hub = EventStreamHub()
        repo = StreamingEventRepository(inner, hub)
        async with hub.subscribe() as subscription:
            await repo.add(_event("stored"))
            # Durably stored first...
            assert await inner.get("stored") is not None
            # ...then pushed to the stream.
            assert subscription.queue.get_nowait().event_id == "stored"

    async def test_does_not_publish_when_persist_fails(self):
        class Broken:
            async def add(self, event):
                raise RuntimeError("disk full")

        hub = EventStreamHub()
        repo = StreamingEventRepository(Broken(), hub)
        async with hub.subscribe() as subscription:
            with pytest.raises(RuntimeError, match="disk full"):
                await repo.add(_event())
            assert subscription.queue.empty()
            assert hub.stats["published"] == 0

    async def test_delegates_reads_and_acks(self, tmp_path):
        inner = SqliteEventRepository(tmp_path / "events.db")
        repo = StreamingEventRepository(inner, EventStreamHub())
        await repo.add(_event("ack-me"))
        assert (await repo.get("ack-me")) is not None
        acked = await repo.ack("ack-me", actor="ops")
        assert acked is not None and acked.acked_by == "ops"
        assert [e.event_id for e in await repo.list()] == ["ack-me"]
        assert await repo.delete("ack-me") is True

    def test_notifier_attribute_passes_through(self):
        class WithNotifier:
            notifier = object()

        repo = StreamingEventRepository(WithNotifier(), EventStreamHub())
        assert repo.notifier is not None
        assert getattr(repo, "notifier") is WithNotifier.notifier


class TestFrames:
    def test_event_frame_is_sse_shaped(self):
        frame = format_sse_event(_event("abc"))
        lines = frame.splitlines()
        assert lines[0] == "event: event"
        assert lines[1] == "id: abc"
        assert lines[2].startswith("data: ")
        assert json.loads(lines[2][len("data: "):])["event_id"] == "abc"
        assert frame.endswith("\n\n")

    async def test_source_starts_with_retry_and_ready(self):
        hub = EventStreamHub()
        generator = event_source(hub, heartbeat=0.01)
        try:
            first = await anext(generator)
        finally:
            await generator.aclose()
        assert "retry: 3000" in first
        assert "event: ready" in first
        payload = json.loads(
            [line for line in first.splitlines() if line.startswith("data: ")][0][6:]
        )
        assert payload["status"] == "ready"

    async def test_source_streams_events(self):
        hub = EventStreamHub()

        async def publish_soon():
            await asyncio.sleep(0.01)
            hub.publish(_event("live-1"))

        task = asyncio.create_task(publish_soon())
        generator = event_source(hub, heartbeat=5.0)
        try:
            await anext(generator)  # ready frame
            frame = await asyncio.wait_for(anext(generator), timeout=5)
        finally:
            await generator.aclose()
            await task
        assert "id: live-1" in frame
        assert '"event_id":"live-1"' in frame

    async def test_source_emits_heartbeat_comment_when_idle(self):
        hub = EventStreamHub()
        generator = event_source(hub, heartbeat=0.01)
        try:
            await anext(generator)  # ready
            frame = await asyncio.wait_for(anext(generator), timeout=5)
        finally:
            await generator.aclose()
        assert frame == ": heartbeat\n\n"

    async def test_source_stops_on_disconnect(self):
        hub = EventStreamHub()
        calls = {"n": 0}

        def disconnected() -> bool:
            calls["n"] += 1
            return calls["n"] > 1

        generator = event_source(hub, is_disconnected=disconnected, heartbeat=0.01)
        try:
            await anext(generator)  # ready frame
            # The probe starts returning True on its second call; the
            # generator notices at the top of the next iteration and
            # ends rather than waiting for another event.
            for _ in range(5):
                try:
                    frame = await asyncio.wait_for(anext(generator), timeout=5)
                except StopAsyncIteration:
                    break
                assert frame == ": heartbeat\n\n"
            else:  # pragma: no cover - generator never stopped
                pytest.fail("stream did not stop after disconnect")
        finally:
            await generator.aclose()
        assert hub.subscribers == 0

    async def test_source_accepts_async_disconnect_probe(self):
        hub = EventStreamHub()

        async def disconnected() -> bool:
            return True

        generator = event_source(hub, is_disconnected=disconnected, heartbeat=0.01)
        try:
            await anext(generator)
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(anext(generator), timeout=5)
        finally:
            await generator.aclose()


@pytest.fixture()
def stream_env(tmp_path):
    """Env-wired app + TestClient (streaming works only through the
    portal-based TestClient: httpx's ASGITransport buffers whole bodies
    and would never return on an endless stream)."""
    from fastapi.testclient import TestClient

    from vision_api.runtime import build_app_from_env

    env = {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",
    }
    app = build_app_from_env(env)
    client = TestClient(app)
    try:
        yield app, client
    finally:
        client.close()


def _read_until(lines, needle: str, *, limit: int = 200) -> str:
    """Accumulate SSE lines until ``needle`` appears (bounded, no hangs)."""
    buffer: list[str] = []
    for _ in range(limit):
        line = next(lines)
        buffer.append(line)
        if needle in line:
            return "\n".join(buffer)
    raise AssertionError(f"{needle!r} not seen in {limit} lines")


class TestEndpoint:
    def test_requires_token(self, stream_env):
        _app, client = stream_env
        response = client.get("/api/v1/events/stream")
        assert response.status_code == 401

    def test_stream_route_is_registered_before_the_id_route(self, stream_env):
        app, _client = stream_env
        paths = [getattr(route, "path", None) for route in app.routes]
        assert "/api/v1/events/stream" in paths
        # Declaration order matters: the literal path must come first or
        # FastAPI would parse "stream" as an event_id.
        assert paths.index("/api/v1/events/stream") < paths.index(
            "/api/v1/events/{event_id}"
        )

    def test_stream_pushes_persisted_events(self, stream_env):
        _app, client = stream_env
        with client.stream(
            "GET", "/api/v1/events/stream", headers=AUTH
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith(
                "text/event-stream"
            )
            assert response.headers["cache-control"] == "no-cache"
            assert response.headers["x-accel-buffering"] == "no"

            lines = response.iter_lines()
            ready = _read_until(lines, "event: ready")
            assert "retry: 3000" in ready

            posted = client.post(
                "/api/v1/events",
                json=_event("ingested-1").model_dump(mode="json"),
                headers=AUTH,
            )
            assert posted.status_code == 202
            frame = _read_until(lines, "id: ingested-1")
            assert "event: event" in frame
            data = _read_until(lines, '"source_id":"cam1"')
            assert '"event_id":"ingested-1"' in data

    def test_stream_honours_filters(self, stream_env):
        _app, client = stream_env
        with client.stream(
            "GET", "/api/v1/events/stream?source_id=cam2", headers=AUTH
        ) as response:
            lines = response.iter_lines()
            _read_until(lines, "event: ready")
            for event_id, source in (("cam1-evt", "cam1"), ("cam2-evt", "cam2")):
                client.post(
                    "/api/v1/events",
                    json=_event(event_id, source_id=source).model_dump(
                        mode="json"
                    ),
                    headers=AUTH,
                )
            frame = _read_until(lines, '"event_id":"cam2-evt"')
        assert "cam1-evt" not in frame
        assert "cam2-evt" in frame

    def test_ingest_publishes_without_subscribers(self, stream_env):
        app, client = stream_env
        hub = app.state.event_stream
        assert hub is not None and hub.subscribers == 0
        before = hub.stats["published"]
        posted = client.post(
            "/api/v1/events",
            json=_event("quiet-1").model_dump(mode="json"),
            headers=AUTH,
        )
        assert posted.status_code == 202
        assert hub.stats["published"] == before + 1

    def test_health_reports_stream_counters(self, stream_env):
        app, client = stream_env
        body = client.get("/api/v1/health").json()
        assert body["stream"]["subscribers"] == 0
        assert body["stream"]["queue_size"] > 0
        assert body["stream"]["published"] == 0
        # Counters only: no destinations, tokens or payloads.
        assert set(body["stream"]) == {
            "subscribers", "published", "dropped", "queue_size"
        }

    def test_stream_can_be_disabled(self, tmp_path):
        from vision_api.runtime import build_app_from_env

        app = build_app_from_env(
            {
                "VISION_API_TOKEN": TOKEN,
                "VISION_DATA_DIR": str(tmp_path / "data"),
                "VISION_PROVIDER": "mock",
                "VISION_RATE_LIMIT": "0",
                "VISION_EVENT_STREAM": "0",
            }
        )
        assert app.state.event_stream is None
        from fastapi.testclient import TestClient

        client = TestClient(app)
        try:
            assert client.get("/api/v1/health").json()["stream"] == {}
        finally:
            client.close()
        assert "/api/v1/events/stream" not in {
            getattr(route, "path", None) for route in app.routes
        }
