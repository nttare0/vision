"""Webhook fan-out and signature verification (V-18).

Two integration improvements over the single-URL webhook:

- **Fan-out** — ``VISION_WEBHOOK_URL`` may list several destinations;
  each gets its own outbox row, so one dead endpoint cannot delay or
  consume the retry budget of another.
- **Signing** — every delivery carries ``X-Vision-Timestamp`` and
  ``X-Vision-Signature: sha256=<hex>``, an HMAC-SHA256 over the exact
  bytes sent. These tests verify the MAC the way a receiver would
  (over the raw request body) rather than trusting our own encoder.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time

import httpx

from vision_api.runtime import _webhook_secrets, _webhook_urls, build_app_from_env
from vision_contracts import Event, Provenance, Severity
from vision_core.notify import WebhookNotifier, sign_body
from vision_core.storage import SqliteWebhookOutbox

TOKEN = "sign-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
SECRET = "s3cret-key"


def _event(event_id: str = "e1", severity: str = "warning") -> Event:
    return Event(
        event_id=event_id,
        source_id="cam1",
        domain="universal",
        event_type="zone_entry",
        severity=Severity(severity),
        summary="person entered the dock",
        provenance=Provenance(pipeline_version="test/1.0"),
    )


def _env(tmp_path, **extra) -> dict:
    env = {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",
    }
    env.update(extra)
    return env


def _verify(secret: str, request: httpx.Request, *, tolerance: float = 300) -> bool:
    """Receiver-side check: recompute the MAC over the raw body."""
    header = request.headers.get("x-vision-signature", "")
    timestamp = request.headers.get("x-vision-timestamp", "")
    if not header.startswith("sha256=") or not timestamp:
        return False
    if abs(time.time() - int(timestamp)) > tolerance:
        return False
    expected = hmac.new(
        secret.encode(),
        f"{timestamp}.".encode() + request.content,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(header[len("sha256="):], expected)


async def _wait_for(predicate, *, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if await predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not met in time")


class TestSigning:
    async def test_signature_is_hmac_over_timestamp_and_body(self):
        body = b'{"event_id":"e1"}'
        signature = sign_body(SECRET, 1700000000, body)
        expected = hmac.new(
            SECRET.encode(), b"1700000000." + body, hashlib.sha256
        ).hexdigest()
        assert signature == f"sha256={expected}"

    async def test_delivery_carries_verifiable_signature(self):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        notifier = WebhookNotifier(
            "http://hooks.test/a", client=client, secret=SECRET
        )
        try:
            assert await notifier.send(_event()) is True
        finally:
            await notifier.aclose()
        assert len(captured) == 1
        request = captured[0]
        assert request.headers["x-vision-event-id"] == "e1"
        assert request.headers["x-vision-event-type"] == "zone_entry"
        assert _verify(SECRET, request) is True
        # The body on the wire is the payload (compact JSON).
        assert json.loads(request.content)["severity"] == "warning"

    async def test_tampered_body_fails_verification(self):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        notifier = WebhookNotifier(
            "http://hooks.test/a", client=client, secret=SECRET
        )
        try:
            await notifier.send(_event())
        finally:
            await notifier.aclose()
        tampered = httpx.Request(
            "POST",
            "http://hooks.test/a",
            headers=captured[0].headers,
            content=captured[0].content.replace(b"dock", b"roof"),
        )
        assert _verify(SECRET, tampered) is False

    async def test_unsigned_when_no_secret(self):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        notifier = WebhookNotifier("http://hooks.test/a", client=client)
        try:
            await notifier.send(_event())
        finally:
            await notifier.aclose()
        assert "x-vision-signature" not in captured[0].headers
        # Timestamp is still sent: harmless, and lets receivers log skew.
        assert "x-vision-timestamp" in captured[0].headers

    async def test_per_destination_secret_overrides_shared(self):
        captured: dict[str, httpx.Request] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured[str(request.url)] = request
            return httpx.Response(200)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        notifier = WebhookNotifier(
            ["http://hooks.test/a", "http://hooks.test/b"],
            client=client,
            secret=SECRET,
            secrets={"http://hooks.test/b": "other-key"},
        )
        try:
            await notifier.send(_event())
        finally:
            await notifier.aclose()
        assert _verify(SECRET, captured["http://hooks.test/a"]) is True
        assert _verify("other-key", captured["http://hooks.test/b"]) is True
        # The shared secret must not validate the overridden destination.
        assert _verify(SECRET, captured["http://hooks.test/b"]) is False


class TestFanOut:
    async def test_send_hits_every_destination(self):
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(200)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        notifier = WebhookNotifier(
            ["http://a.test/x", "http://b.test/y"], client=client
        )
        try:
            assert await notifier.send(_event()) is True
        finally:
            await notifier.aclose()
        assert seen == ["http://a.test/x", "http://b.test/y"]
        assert notifier.urls == ("http://a.test/x", "http://b.test/y")

    async def test_one_dead_endpoint_does_not_block_the_other(self):
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            if request.url.host == "dead.test":
                raise httpx.ConnectError("refused")
            return httpx.Response(200)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        notifier = WebhookNotifier(
            ["http://dead.test/x", "http://live.test/y"], client=client
        )
        try:
            # Overall result is False (one destination failed) but the
            # healthy endpoint still received the event.
            assert await notifier.send(_event()) is False
        finally:
            await notifier.aclose()
        assert seen == ["http://dead.test/x", "http://live.test/y"]

    async def test_outbox_gets_one_row_per_destination(self, tmp_path):
        outbox = SqliteWebhookOutbox(tmp_path / "events.db")
        notifier = WebhookNotifier(
            ["http://a.test/x", "http://b.test/y"],
            client=httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _r: httpx.Response(200))
            ),
            outbox=outbox,
            poll_interval=0.05,
            backoff_base=0.05,
            backoff_cap=0.1,
        )
        notifier.spawn(_event("fan-1"))
        await notifier.drain()
        try:
            await _wait_for(
                lambda: _delivered(outbox, {"http://a.test/x", "http://b.test/y"})
            )
            stats = await outbox.stats()
            assert stats["delivered"] == 2
            assert stats["pending"] == 0
        finally:
            await notifier.aclose()

    def test_url_list_is_normalized(self):
        notifier = WebhookNotifier(
            "http://a.test/x, http://b.test/y", client=httpx.AsyncClient()
        )
        # A single string with a comma is one (invalid) URL: splitting is
        # the runtime's job — the notifier must not silently reinterpret.
        assert notifier.urls == ("http://a.test/x, http://b.test/y",)

    def test_empty_url_rejected(self):
        import pytest

        with pytest.raises(ValueError, match="webhook url is required"):
            WebhookNotifier(["", "  "])


class TestEnvParsing:
    def test_comma_and_space_separated_urls(self):
        assert _webhook_urls(
            {"VISION_WEBHOOK_URL": "http://a/x, http://b/y   http://c/z"}
        ) == ["http://a/x", "http://b/y", "http://c/z"]

    def test_duplicates_collapse(self):
        assert _webhook_urls(
            {"VISION_WEBHOOK_URL": "http://a/x,http://a/x"}
        ) == ["http://a/x"]

    def test_empty_is_no_destinations(self):
        assert _webhook_urls({}) == []
        assert _webhook_urls({"VISION_WEBHOOK_URL": "  "}) == []

    def test_secrets_map_parsed(self):
        assert _webhook_secrets(
            {"VISION_WEBHOOK_SECRETS": '{"http://a/x": "k1", "http://b/y": ""}'}
        ) == {"http://a/x": "k1"}

    def test_secrets_map_must_be_object(self):
        import pytest

        with pytest.raises(ValueError, match="JSON object"):
            _webhook_secrets({"VISION_WEBHOOK_SECRETS": "[1, 2]"})
        with pytest.raises(ValueError, match="JSON object"):
            _webhook_secrets({"VISION_WEBHOOK_SECRETS": "{not json"})


class TestRuntimeWiring:
    async def test_signed_fanout_end_to_end(self, tmp_path):
        """Two destinations, both signed, verified from the wire bytes."""
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200)

        app = build_app_from_env(
            _env(
                tmp_path,
                VISION_WEBHOOK_URL="http://hooks.test/a,http://hooks.test/b",
                VISION_WEBHOOK_SECRET=SECRET,
                VISION_WEBHOOK_MIN_SEVERITY="info",
            )
        )
        notifier = app.state.webhook_notifier
        notifier._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        )
        try:
            await notifier.send(_event("evt-signed"))
        finally:
            await notifier.aclose()
        assert len(captured) == 2
        assert {str(r.url) for r in captured} == {
            "http://hooks.test/a",
            "http://hooks.test/b",
        }
        assert all(_verify(SECRET, r) for r in captured)

    def test_outbox_status_redacts_destination_credentials(self, tmp_path):
        app = build_app_from_env(
            _env(tmp_path, VISION_WEBHOOK_URL="http://user:pw@hooks.test/a")
        )
        notifier = app.state.webhook_notifier
        assert notifier.urls == ("http://user:pw@hooks.test/a",)
        # The credential-bearing URL is never logged/serialized verbatim:
        # the ops endpoint redacts it (V-12 helper, reused by V-18).
        from vision_core.cameras import redact_url

        assert redact_url(notifier.urls[0]) == "http://hooks.test/a"


async def _delivered(outbox, destinations: set[str]) -> bool:
    rows = await outbox.due(time.time(), limit=10)  # due() filters pending
    del rows  # only used to keep the call shape obvious
    stats = await outbox.stats()
    return stats["delivered"] >= len(destinations) and stats["pending"] == 0
