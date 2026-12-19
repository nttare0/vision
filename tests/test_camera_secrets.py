"""Camera credential protection (audit Finding 02 / V-12).

Proves that RTSP ``user:password@`` credentials (and signed query
strings) never reach an API response, the audit trail, health output,
or ``last_error`` — and that reader tokens cannot mutate cameras.
"""

from __future__ import annotations

import asyncio

import httpx

from fake_ffmpeg import install_fake_ffmpeg

from vision_api.runtime import build_app_from_env
from vision_contracts import CameraConfig, CameraState
from vision_core import cameras as cameras_mod
from vision_core.cameras import CameraManager, redact_message, redact_url
from vision_core.storage import SqliteCameraRepository

SECRET_URL = "rtsp://admin:s3cr3t-pw@192.168.1.50:554/ch1/main"
REDACTED = "rtsp://192.168.1.50:554/ch1/main"
TOKEN = "admin-token"
READER_TOKEN = "reader-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
READER_AUTH = {"Authorization": f"Bearer {READER_TOKEN}"}

CFG = CameraConfig(camera_id="cam1", name="Driveway", url=SECRET_URL, fps=2.0)


def _env(tmp_path) -> dict:
    return {
        "VISION_API_TOKEN": TOKEN,
        "VISION_API_TOKENS": (
            '[{"token": "reader-token", "name": "reader1", "role": "reader"}]'
        ),
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",
    }


def _client(tmp_path) -> httpx.AsyncClient:
    app = build_app_from_env(_env(tmp_path))
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


class TestRedactUrl:
    def test_strips_userinfo(self):
        assert redact_url(SECRET_URL) == REDACTED

    def test_no_secrets_passthrough(self):
        assert redact_url(REDACTED) == REDACTED

    def test_drops_query_and_fragment(self):
        assert (
            redact_url("rtsp://host:554/stream?token=abc#x")
            == "rtsp://host:554/stream"
        )

    def test_unparseable_input_never_passes_through(self):
        assert redact_url("rtsp://[broken") == "<redacted>"

    def test_plain_host_untouched(self):
        assert redact_url("10.0.0.5") == "10.0.0.5"


class TestRedactMessage:
    def test_embedded_url_is_replaced(self):
        msg = f"Connection refused while opening {SECRET_URL}"
        out = redact_message(msg, SECRET_URL)
        assert "s3cr3t-pw" not in out
        assert REDACTED in out

    def test_message_without_url_unchanged(self):
        assert redact_message("ffmpeg exited rc=1", SECRET_URL) == (
            "ffmpeg exited rc=1"
        )


class TestCameraResponsesNeverLeakSecrets:
    async def test_list_detail_health_and_audit_are_clean(self, tmp_path):
        client = _client(tmp_path)
        created = await client.post(
            "/api/v1/cameras", json=CFG.model_dump(), headers=AUTH
        )
        assert created.status_code == 201, created.text

        for path in (
            "/api/v1/cameras",
            "/api/v1/cameras/cam1",
            "/api/v1/cameras/health",
            "/api/v1/health",
            "/api/v1/audit",
        ):
            r = await client.get(path, headers=AUTH)
            assert r.status_code == 200, (path, r.text)
            assert "s3cr3t-pw" not in r.text, path
            assert "admin@" not in r.text, path

        # the URL is still useful — just credential-free
        detail = await client.get("/api/v1/cameras/cam1", headers=AUTH)
        assert detail.json()["url"] == REDACTED

        # update keeps the guarantee too
        upd = await client.put(
            "/api/v1/cameras/cam1",
            json=CFG.model_copy(update={"name": "Side"}).model_dump(),
            headers=AUTH,
        )
        assert upd.status_code == 200, upd.text
        assert "s3cr3t-pw" not in upd.text
        await client.aclose()

    async def test_fleet_health_last_error_is_clean(self, tmp_path):
        client = _client(tmp_path)
        await client.post("/api/v1/cameras", json=CFG.model_dump(), headers=AUTH)
        # simulate the run-loop error path: raw error text embedding the
        # secret URL, passed through the same helper the loop uses
        manager = client._transport.app.state.cameras  # type: ignore[attr-defined]
        _, status = await manager.get("cam1")
        status.last_error = redact_message(
            f"connect failed: {SECRET_URL}", SECRET_URL
        )
        status.state = CameraState.ERROR
        r = await client.get("/api/v1/cameras/health", headers=AUTH)
        assert r.status_code == 200
        body = r.json()
        assert body["attention"], "error camera must be listed"
        assert "s3cr3t-pw" not in r.text
        await client.aclose()


class TestReaderRole:
    async def test_reader_can_read_but_not_mutate(self, tmp_path):
        client = _client(tmp_path)
        await client.post("/api/v1/cameras", json=CFG.model_dump(), headers=AUTH)

        listed = await client.get("/api/v1/cameras", headers=READER_AUTH)
        assert listed.status_code == 200
        assert "s3cr3t-pw" not in listed.text

        for method, path, body in (
            ("POST", "/api/v1/cameras", CFG.model_dump()),
            ("PUT", "/api/v1/cameras/cam1", CFG.model_dump()),
            ("DELETE", "/api/v1/cameras/cam1", None),
            ("POST", "/api/v1/cameras/cam1/start", None),
            ("POST", "/api/v1/cameras/cam1/stop", None),
        ):
            r = await client.request(method, path, json=body, headers=READER_AUTH)
            assert r.status_code == 403, (method, path, r.status_code)
        await client.aclose()


class TestLastErrorRedaction:
    async def test_run_loop_error_never_stores_raw_url(self, tmp_path, monkeypatch):
        """An exception echoing the source URL lands redacted in last_error."""
        install_fake_ffmpeg(tmp_path, monkeypatch)
        repo = SqliteCameraRepository(tmp_path / "cameras.db")
        manager = CameraManager(
            repo,
            reconnect_delay=0.05,
            source_kwargs={"reconnect_delay": 0.05, "max_reconnects": 1},
        )

        class ExplodingSource:
            def __init__(self, url, **kwargs):
                self._url = url

            async def frames(self):
                raise OSError(f"cannot connect to {self._url}")
                yield b""  # pragma: no cover - makes this an async gen

            async def close(self):
                return None

        monkeypatch.setattr(cameras_mod, "RTSPSource", ExplodingSource)
        await manager.register(CFG)
        try:
            await manager.start("cam1")

            async def _error_status():
                found = await manager.get("cam1")
                if found is None:
                    return None
                _, st = found
                return st if st.last_error is not None else None

            loop = asyncio.get_running_loop()
            deadline = loop.time() + 5.0
            st = await _error_status()
            while st is None:
                assert loop.time() < deadline, "camera never entered error state"
                await asyncio.sleep(0.02)
                st = await _error_status()

            assert st.state is CameraState.ERROR
            assert "s3cr3t-pw" not in (st.last_error or "")
            assert REDACTED in (st.last_error or "")
        finally:
            await manager.stop_all()
