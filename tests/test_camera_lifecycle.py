"""Camera registry + lifecycle integration tests (blueprint V-03).

The fake ffmpeg on PATH stands in for real cameras: start → frames flow
→ health updates → stop terminates the subprocess. Failure mode proves
the outer reconnect loop; HTTP tests cover the registry surface, auth
rejection and the audit trail. No real camera, network or model needed.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from fake_ffmpeg import ffmpeg_invocations, install_fake_ffmpeg

from vision_api.runtime import build_app_from_env
from vision_contracts import CameraConfig, CameraState
from vision_core.cameras import CameraDisabled, CameraManager, CameraNotFound
from vision_core.storage import SqliteCameraRepository

URL = "rtsp://camera.example/stream1"
TOKEN = "cam-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}

CFG = CameraConfig(camera_id="cam1", name="Front door", url=URL, fps=2.0)


def _env(tmp_path) -> dict:
    return {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",
    }


def _manager(tmp_path, monkeypatch, **kwargs) -> tuple[CameraManager, object]:
    log = install_fake_ffmpeg(tmp_path, monkeypatch)
    repo = SqliteCameraRepository(tmp_path / "cameras.db")
    kwargs.setdefault("reconnect_delay", 0.05)
    kwargs.setdefault(
        "source_kwargs",
        {
            "reconnect_delay": 0.05,
            "max_reconnects": 1,
            "startup_timeout": 5.0,
            "idle_timeout": 5.0,
        },
    )
    return CameraManager(repo, **kwargs), log


async def _wait_for(predicate, *, timeout: float = 5.0) -> None:
    """Poll a sync predicate (typically over manager internals) until true."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        if predicate():
            return
        if loop.time() > deadline:
            raise AssertionError("condition not met within timeout")
        await asyncio.sleep(0.02)


class _FakePipeline:
    """Stands in for vision_detect's DetectionPipeline (no model needed)."""

    def __init__(self, per_frame: int = 1) -> None:
        self.calls = 0
        self.per_frame = per_frame

    def detect(self, data: bytes, *, frame_id: str) -> list:
        self.calls += 1
        # the session stamps det.ts on every detection — accept that
        return [SimpleNamespace() for _ in range(self.per_frame)]


class TestCameraRegistry:
    async def test_register_get_list_remove(self, tmp_path, monkeypatch):
        manager, _ = _manager(tmp_path, monkeypatch)
        st = await manager.register(CFG)
        assert st.state is CameraState.STOPPED

        found = await manager.get("cam1")
        assert found is not None
        config, status = found
        assert config.name == "Front door"
        assert status.state is CameraState.STOPPED

        listed = await manager.list()
        assert [c.camera_id for c, _ in listed] == ["cam1"]

        assert await manager.remove("cam1") is True
        assert await manager.get("cam1") is None
        assert await manager.remove("cam1") is False

    async def test_disabled_camera_reports_disabled(self, tmp_path, monkeypatch):
        manager, _ = _manager(tmp_path, monkeypatch)
        st = await manager.register(CFG.model_copy(update={"enabled": False}))
        assert st.state is CameraState.DISABLED
        with pytest.raises(CameraDisabled):
            await manager.start("cam1")

    async def test_unknown_camera_raises(self, tmp_path, monkeypatch):
        manager, _ = _manager(tmp_path, monkeypatch)
        with pytest.raises(CameraNotFound):
            await manager.start("nope")
        with pytest.raises(CameraNotFound):
            await manager.stop("nope")

    async def test_contract_rejects_non_rtsp_url(self):
        with pytest.raises(ValueError, match="rtsp://"):
            CameraConfig(camera_id="x", name="n", url="http://camera/stream")


class TestCameraLifecycle:
    async def test_start_flows_frames_then_stop(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "5")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
        manager, log = _manager(tmp_path, monkeypatch)
        await manager.register(CFG)

        st = await manager.start("cam1")
        assert st.state is CameraState.STARTING
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 3  # noqa: SLF001
        )
        st = await manager.status("cam1")
        assert st is not None
        assert st.state is CameraState.RUNNING  # first frame flipped it
        assert st.last_frame_at is not None
        assert st.detections_total == 0  # health-only mode: no model

        st = await manager.stop("cam1")
        assert st.state is CameraState.STOPPED
        # idempotent
        st2 = await manager.stop("cam1")
        assert st2.state is CameraState.STOPPED
        assert not manager._is_running("cam1")  # noqa: SLF001

        invocations = ffmpeg_invocations(log)
        assert invocations and all(URL in argv for argv in invocations)

    async def test_detect_factory_gives_each_session_a_fresh_pipeline(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "3")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
        created: list[_FakePipeline] = []

        def factory() -> _FakePipeline:
            pipe = _FakePipeline(per_frame=2)
            created.append(pipe)
            return pipe

        manager, _ = _manager(tmp_path, monkeypatch, detect_factory=factory)
        await manager.register(CFG)

        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 2  # noqa: SLF001
        )
        await manager.stop("cam1")

        await manager.start("cam1")  # second session → fresh pipeline
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 2  # noqa: SLF001
        )
        await manager.stop("cam1")

        assert len(created) == 2, "one pipeline per session, never shared"
        assert created[0] is not created[1]
        # detections from the factory pipeline were counted per frame
        assert manager._status["cam1"].detections_total >= 4  # noqa: SLF001

    async def test_failure_marks_error_and_restarts(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_MODE", "fail")  # every spawn dies
        manager, _ = _manager(tmp_path, monkeypatch)
        await manager.register(CFG)
        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].restarts >= 2  # noqa: SLF001
        )
        # catch it while parked in the ERROR backoff
        await _wait_for(
            lambda: manager._status["cam1"].state is CameraState.ERROR  # noqa: SLF001
        )
        failed = await manager.status("cam1")
        assert failed is not None
        assert failed.last_error
        assert failed.restarts >= 2

        st = await manager.stop("cam1")
        assert st.state is CameraState.STOPPED

    async def test_update_while_running_restarts_with_new_url(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "3")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
        manager, log = _manager(tmp_path, monkeypatch)
        await manager.register(CFG)
        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 1  # noqa: SLF001
        )

        new_url = "rtsp://camera.example/rear"
        await manager.register(CFG.model_copy(update={"url": new_url}))
        await _wait_for(
            lambda: any(
                new_url in " ".join(argv) for argv in ffmpeg_invocations(log)
            )
            and manager._status["cam1"].frames_processed >= 1  # noqa: SLF001
        )
        st = await manager.stop("cam1")
        assert st.state is CameraState.STOPPED

    async def test_disable_while_running_stops_session(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "3")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
        manager, _ = _manager(tmp_path, monkeypatch)
        await manager.register(CFG)
        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 1  # noqa: SLF001
        )

        st = await manager.register(CFG.model_copy(update={"enabled": False}))
        assert st.state is CameraState.DISABLED
        await _wait_for(lambda: not manager._is_running("cam1"))  # noqa: SLF001

    async def test_remove_while_running_stops_session(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "3")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
        manager, _ = _manager(tmp_path, monkeypatch)
        await manager.register(CFG)
        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 1  # noqa: SLF001
        )

        assert await manager.remove("cam1") is True
        await _wait_for(lambda: not manager._is_running("cam1"))  # noqa: SLF001
        assert await manager.get("cam1") is None

    async def test_stop_all_shuts_every_session(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "50")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
        manager, _ = _manager(tmp_path, monkeypatch)
        second = CFG.model_copy(update={"camera_id": "cam2", "url": URL + "2"})
        await manager.register(CFG)
        await manager.register(second)
        await manager.start("cam1")
        await manager.start("cam2")
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 1  # noqa: SLF001
            and manager._status["cam2"].frames_processed >= 1  # noqa: SLF001
        )

        await manager.stop_all()
        assert not manager._is_running("cam1")  # noqa: SLF001
        assert not manager._is_running("cam2")  # noqa: SLF001
        assert manager._status["cam1"].state is CameraState.STOPPED  # noqa: SLF001
        assert manager._status["cam2"].state is CameraState.STOPPED  # noqa: SLF001


class TestCameraRoutes:
    @staticmethod
    def _client(tmp_path) -> httpx.AsyncClient:
        app = build_app_from_env(_env(tmp_path))
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    async def test_crud_and_lifecycle_over_http(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "5")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
        install_fake_ffmpeg(tmp_path, monkeypatch)
        client = self._client(tmp_path)
        body = CFG.model_dump()

        # auth is mandatory
        anon = await client.get("/api/v1/cameras")
        assert anon.status_code in (401, 403)

        created = await client.post("/api/v1/cameras", json=body, headers=AUTH)
        assert created.status_code == 201, created.text
        assert created.json()["state"] == "stopped"

        dup = await client.post("/api/v1/cameras", json=body, headers=AUTH)
        assert dup.status_code == 409

        listed = await client.get("/api/v1/cameras", headers=AUTH)
        assert listed.status_code == 200
        assert [c["camera_id"] for c in listed.json()] == ["cam1"]

        got = await client.get("/api/v1/cameras/cam1", headers=AUTH)
        assert got.status_code == 200
        assert got.json()["name"] == "Front door"

        mismatch = await client.put(
            "/api/v1/cameras/cam1",
            json={**body, "camera_id": "other"},
            headers=AUTH,
        )
        assert mismatch.status_code == 422

        updated = await client.put(
            "/api/v1/cameras/cam1",
            json={**body, "fps": 5.0},
            headers=AUTH,
        )
        assert updated.status_code == 200
        assert updated.json()["fps"] == 5.0

        # lifecycle: start → frames flow → stop
        started = await client.post("/api/v1/cameras/cam1/start", headers=AUTH)
        assert started.status_code == 200, started.text
        deadline = asyncio.get_running_loop().time() + 5.0
        view = started.json()
        while view["state"] != "running" or view["frames_processed"] < 1:
            assert asyncio.get_running_loop().time() < deadline, view
            await asyncio.sleep(0.02)
            r = await client.get("/api/v1/cameras/cam1", headers=AUTH)
            view = r.json()
        assert view["last_frame_at"] is not None

        stopped = await client.post("/api/v1/cameras/cam1/stop", headers=AUTH)
        assert stopped.status_code == 200
        assert stopped.json()["state"] == "stopped"

        deleted = await client.delete("/api/v1/cameras/cam1", headers=AUTH)
        assert deleted.status_code == 204
        assert (
            await client.get("/api/v1/cameras/cam1", headers=AUTH)
        ).status_code == 404
        assert (
            await client.delete("/api/v1/cameras/cam1", headers=AUTH)
        ).status_code == 404
        assert (
            await client.post("/api/v1/cameras/nope/start", headers=AUTH)
        ).status_code == 404
        await client.aclose()

    async def test_start_disabled_camera_is_409(self, tmp_path, monkeypatch):
        install_fake_ffmpeg(tmp_path, monkeypatch)
        client = self._client(tmp_path)
        disabled = CFG.model_dump() | {"enabled": False}
        assert (
            await client.post("/api/v1/cameras", json=disabled, headers=AUTH)
        ).status_code == 201
        resp = await client.post("/api/v1/cameras/cam1/start", headers=AUTH)
        assert resp.status_code == 409
        assert resp.json()["detail"] == "camera is disabled"
        await client.aclose()

    async def test_audit_trail_records_camera_actions(self, tmp_path, monkeypatch):
        install_fake_ffmpeg(tmp_path, monkeypatch)
        client = self._client(tmp_path)
        assert (
            await client.post("/api/v1/cameras", json=CFG.model_dump(), headers=AUTH)
        ).status_code == 201
        await client.post("/api/v1/cameras/cam1/start", headers=AUTH)
        await client.post("/api/v1/cameras/cam1/stop", headers=AUTH)
        await client.delete("/api/v1/cameras/cam1", headers=AUTH)

        audit = await client.get("/api/v1/audit", headers=AUTH)
        assert audit.status_code == 200
        actions = {r["action"] for r in audit.json()}
        assert {"camera.create", "camera.start", "camera.stop", "camera.delete"} <= actions
        await client.aclose()
