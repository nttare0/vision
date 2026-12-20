"""Camera desired-state recovery after restart (audit finding 05 / V-15).

A fresh manager (or a restarted app) resumes exactly the cameras
configured with ``auto_start`` — staggered, idempotent, never
disabling-disabled cameras — and failed restores surface through the
existing retry/health reporting. No real camera or network needed.
"""

from __future__ import annotations

import asyncio

import httpx

from fake_ffmpeg import install_fake_ffmpeg

from vision_api.runtime import build_app_from_env
from vision_contracts import CameraConfig, CameraState
from vision_core.cameras import CameraManager
from vision_core.storage import SqliteCameraRepository

URL = "rtsp://camera.example/stream1"
TOKEN = "cam-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _cfg(camera_id: str, **kw) -> CameraConfig:
    base: dict = dict(camera_id=camera_id, name=camera_id, url=URL, fps=2.0)
    base.update(kw)
    return CameraConfig(**base)


def _env(tmp_path) -> dict:
    return {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",
    }


def _manager(tmp_path, **kwargs) -> CameraManager:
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
    kwargs.setdefault("restore_stagger_s", 0.0)
    return CameraManager(SqliteCameraRepository(tmp_path / "cameras.db"), **kwargs)


def _stable_stream(monkeypatch) -> None:
    """Frames keep flowing until stop — an ending stream would make the
    session reconnect instead of staying stably RUNNING."""
    monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "6")
    monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
    monkeypatch.setenv("FAKE_FFMPEG_LINGER", "1")


async def _wait_for(predicate, *, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        if predicate():
            return
        if loop.time() > deadline:
            raise AssertionError("condition not met within timeout")
        await asyncio.sleep(0.02)


class TestAutoStartRestore:
    async def test_restart_resumes_only_auto_start_cameras(
        self, tmp_path, monkeypatch
    ):
        """Start multiple cameras, 'restart', only auto-start resumes."""
        _stable_stream(monkeypatch)
        install_fake_ffmpeg(tmp_path, monkeypatch)
        # first process: auto camera + manually started camera both run
        first = _manager(tmp_path)
        await first.register(_cfg("auto1", auto_start=True))
        await first.register(_cfg("manual1"))
        await first.register(_cfg("off1", auto_start=True, enabled=False))
        await first.start("auto1")
        await first.start("manual1")
        await _wait_for(
            lambda: first._status["auto1"].state is CameraState.RUNNING  # noqa: SLF001
            and first._status["manual1"].state is CameraState.RUNNING  # noqa: SLF001
        )
        await first.stop_all()  # application shutdown

        # second process over the same registry
        second = _manager(tmp_path)
        try:
            started = await second.restore_auto_started()
            assert started == ["auto1"], "only configured cameras resume"
            await _wait_for(
                lambda: second._status["auto1"].state is CameraState.RUNNING  # noqa: SLF001
            )
            # the manually started camera has no auto_start flag → stays down
            assert "manual1" not in second._desired  # noqa: SLF001
            manual = second._status.get("manual1")  # noqa: SLF001
            assert manual is None or manual.state is not CameraState.RUNNING
            # disabled cameras are never resumed, flag or not
            off = second._status.get("off1")  # noqa: SLF001
            assert off is None or off.state is not CameraState.RUNNING
            assert "off1" not in second._desired  # noqa: SLF001
            # idempotent: nothing left to restore
            assert await second.restore_auto_started() == []
        finally:
            await second.stop_all()

    async def test_restore_is_gradual(self, tmp_path, monkeypatch):
        _stable_stream(monkeypatch)
        install_fake_ffmpeg(tmp_path, monkeypatch)
        manager = _manager(tmp_path, restore_stagger_s=0.05)
        try:
            for i in range(3):
                await manager.register(_cfg(f"cam{i}", auto_start=True))
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            started = await manager.restore_auto_started()
            elapsed = loop.time() - t0
            assert started == ["cam0", "cam1", "cam2"]
            # two staggers of 50ms between three spawns
            assert elapsed >= 0.1, f"restore was not paced: {elapsed:.3f}s"
            await _wait_for(
                lambda: all(
                    manager._status[f"cam{i}"].state is CameraState.RUNNING  # noqa: SLF001
                    for i in range(3)
                )
            )
        finally:
            await manager.stop_all()

    async def test_failed_auto_start_camera_surfaces_in_health(
        self, tmp_path, monkeypatch
    ):
        install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv("FAKE_FFMPEG_MODE", "fail")
        manager = _manager(tmp_path)
        try:
            await manager.register(_cfg("bad", auto_start=True))
            started = await manager.restore_auto_started()
            assert started == ["bad"]
            # the retry loop engages: restart counted + error surfaced
            await _wait_for(
                lambda: manager._status["bad"].restarts >= 1  # noqa: SLF001
                and manager._status["bad"].last_error is not None  # noqa: SLF001
            )
            st = manager._status["bad"]  # noqa: SLF001
            assert st.state in (CameraState.ERROR, CameraState.STARTING)
            # fleet health flags it for a human (V-08 surface)
            from vision_api.cameras import fleet_health

            loop = asyncio.get_running_loop()
            deadline = loop.time() + 5.0
            while True:
                snap = fleet_health(await manager.list())
                if any(
                    a.camera_id == "bad" and a.reason == "error"
                    for a in snap.attention
                ):
                    break
                assert loop.time() < deadline, "error never reached fleet health"
                await asyncio.sleep(0.02)
        finally:
            await manager.stop_all()

    async def test_lifespan_schedules_restore(self, tmp_path, monkeypatch):
        """The app lifespan resumes auto-start cameras on startup."""
        _stable_stream(monkeypatch)
        install_fake_ffmpeg(tmp_path, monkeypatch)
        (tmp_path / "data").mkdir(exist_ok=True)
        repo = SqliteCameraRepository(tmp_path / "data" / "cameras.db")
        await repo.upsert(_cfg("auto1", auto_start=True))
        await repo.upsert(_cfg("manual1"))

        app = build_app_from_env(_env(tmp_path))
        async with app.router.lifespan_context(app):
            manager = app.state.cameras
            await _wait_for(
                lambda: manager._status.get("auto1") is not None  # noqa: SLF001
                and manager._status["auto1"].state is CameraState.RUNNING  # noqa: SLF001
            )
            assert "manual1" not in manager._desired  # noqa: SLF001
        # lifespan shutdown stopped everything
        assert manager._status["auto1"].state is not CameraState.RUNNING  # noqa: SLF001

    async def test_auto_start_exposed_over_http(self, tmp_path, monkeypatch):
        _stable_stream(monkeypatch)
        install_fake_ffmpeg(tmp_path, monkeypatch)
        app = build_app_from_env(_env(tmp_path))
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        body = _cfg("cam1", auto_start=True).model_dump()
        created = await client.post("/api/v1/cameras", json=body, headers=AUTH)
        assert created.status_code == 201, created.text
        assert created.json()["auto_start"] is True

        listed = await client.get("/api/v1/cameras", headers=AUTH)
        assert listed.json()[0]["auto_start"] is True

        health = await client.get("/api/v1/cameras/health", headers=AUTH)
        assert health.status_code == 200
        totals = health.json()["totals"]
        assert totals["auto_start"] == 1
        assert totals["total"] == 1
        await client.aclose()
