"""Camera fleet health dashboards (blueprint V-08).

The aggregation function is unit-tested against crafted statuses
(totals, counters, error/stale attention, reserved id); the HTTP layer
is tested through the real env-built app: auth, empty and running
fleets, and the probe-safe extension of /api/v1/health.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest

from fake_ffmpeg import install_fake_ffmpeg

from vision_api.cameras import fleet_health
from vision_api.runtime import build_app_from_env
from vision_contracts import CameraConfig, CameraState, CameraStatus
from vision_api.app import HealthResponse  # noqa: F401 - import guard

TOKEN = "health-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
URL = "rtsp://camera.example/stream1"
NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _env(tmp_path) -> dict:
    return {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",
    }


def _cfg(camera_id: str, **overrides) -> CameraConfig:
    base = dict(camera_id=camera_id, name=camera_id, url=URL, fps=1.0)
    base.update(overrides)
    return CameraConfig(**base)


def _status(
    camera_id: str,
    state: CameraState,
    *,
    last_frame_at: datetime | None = None,
    last_error: str | None = None,
    frames: int = 0,
    detections: int = 0,
    restarts: int = 0,
    events: int = 0,
) -> CameraStatus:
    return CameraStatus(
        camera_id=camera_id,
        state=state,
        last_frame_at=last_frame_at,
        last_error=last_error,
        frames_processed=frames,
        detections_total=detections,
        restarts=restarts,
        events_emitted=events,
    )


class TestFleetHealth:
    def test_empty_registry(self):
        snap = fleet_health([], now=NOW)
        assert snap.totals["total"] == 0
        assert snap.attention == []
        assert snap.counters["frames_processed"] == 0
        assert snap.generated_at == NOW

    def test_totals_and_counters_sum(self):
        entries = [
            (_cfg("a"), _status("a", CameraState.RUNNING, last_frame_at=NOW, frames=10, detections=4, events=2)),
            (_cfg("b"), _status("b", CameraState.STOPPED, frames=3, restarts=1)),
            (_cfg("c"), _status("c", CameraState.DISABLED)),
            (_cfg("d"), _status("d", CameraState.STARTING)),
        ]
        snap = fleet_health(entries, now=NOW)
        assert snap.totals == {
            "total": 4,
            "disabled": 1,
            "stopped": 1,
            "starting": 1,
            "running": 1,
            "error": 0,
            "auto_start": 0,  # none of these cameras is auto-start (V-15)
        }
        assert snap.counters == {
            "frames_processed": 13,
            "detections_total": 4,
            "restarts": 1,
            "events_emitted": 2,
        }
        assert snap.attention == []  # fresh running, no errors

    def test_error_state_flagged_with_detail(self):
        entries = [
            (
                _cfg("bad"),
                _status(
                    "bad",
                    CameraState.ERROR,
                    last_error="rtsp source failed",
                    restarts=3,
                ),
            ),
        ]
        snap = fleet_health(entries, now=NOW)
        assert len(snap.attention) == 1
        a = snap.attention[0]
        assert a.camera_id == "bad"
        assert a.reason == "error"
        assert a.state == "error"
        assert a.last_error == "rtsp source failed"

    def test_running_camera_stale_without_recent_frame(self):
        stale = NOW - timedelta(seconds=60)  # fps=1 → budget max(5, 3) = 5s
        entries = [
            (_cfg("fresh"), _status("fresh", CameraState.RUNNING, last_frame_at=NOW)),
            (_cfg("stale"), _status("stale", CameraState.RUNNING, last_frame_at=stale)),
            (_cfg("never"), _status("never", CameraState.RUNNING, last_frame_at=None)),
        ]
        snap = fleet_health(entries, now=NOW)
        flagged = {a.camera_id: a.reason for a in snap.attention}
        assert flagged == {"stale": "stale-frame", "never": "stale-frame"}
        assert "fresh" not in flagged

    def test_starting_and_stopped_are_not_attention(self):
        entries = [
            (_cfg("s"), _status("s", CameraState.STARTING, last_frame_at=None)),
            (_cfg("p"), _status("p", CameraState.STOPPED, last_frame_at=None)),
            (_cfg("d"), _status("d", CameraState.DISABLED, last_frame_at=None)),
        ]
        assert fleet_health(entries, now=NOW).attention == []

    def test_attention_sorted_deterministically(self):
        entries = [
            (_cfg("zeta"), _status("zeta", CameraState.ERROR)),
            (_cfg("alpha"), _status("alpha", CameraState.ERROR)),
            (_cfg("mid"), _status("mid", CameraState.ERROR)),
        ]
        snap = fleet_health(entries, now=NOW)
        assert [a.camera_id for a in snap.attention] == ["alpha", "mid", "zeta"]

    def test_reserved_health_camera_id(self):
        with pytest.raises(ValueError, match="reserved"):
            CameraConfig(camera_id="health", name="x", url=URL)


class TestFleetHealthHttp:
    @staticmethod
    def _client(tmp_path) -> httpx.AsyncClient:
        app = build_app_from_env(_env(tmp_path))
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    async def test_auth_required_and_empty_fleet(self, tmp_path):
        client = self._client(tmp_path)
        anon = await client.get("/api/v1/cameras/health")
        assert anon.status_code in (401, 403)

        snap = await client.get("/api/v1/cameras/health", headers=AUTH)
        assert snap.status_code == 200, snap.text
        body = snap.json()
        assert body["totals"]["total"] == 0
        assert body["attention"] == []

    async def test_registered_and_running_fleet_over_http(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "50")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.02")
        install_fake_ffmpeg(tmp_path, monkeypatch)
        client = self._client(tmp_path)

        for camera_id in ("cam1", "cam2"):
            created = await client.post(
                "/api/v1/cameras",
                json=CameraConfig(
                    camera_id=camera_id, name=camera_id, url=URL, fps=2.0
                ).model_dump(mode="json"),
                headers=AUTH,
            )
            assert created.status_code == 201, created.text

        started = await client.post("/api/v1/cameras/cam1/start", headers=AUTH)
        assert started.status_code == 200, started.text

        # poll until the session is running with fresh frames
        body = None
        for _ in range(100):
            snap = await client.get("/api/v1/cameras/health", headers=AUTH)
            assert snap.status_code == 200
            body = snap.json()
            if body["totals"]["running"] >= 1 and body["counters"]["frames_processed"] >= 3:
                break
            import asyncio

            await asyncio.sleep(0.05)
        assert body is not None
        assert body["totals"]["total"] == 2
        assert body["totals"]["running"] >= 1
        assert body["totals"]["stopped"] >= 1
        assert body["counters"]["frames_processed"] >= 3
        # healthy fleet → nothing needs attention (fresh frames)
        assert body["attention"] == []
        # no config/secrets in the payload
        assert "rtsp://" not in snap.text

        stopped = await client.post("/api/v1/cameras/cam1/stop", headers=AUTH)
        assert stopped.status_code == 200

    async def test_probe_stays_probe_safe(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "50")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.02")
        install_fake_ffmpeg(tmp_path, monkeypatch)
        client = self._client(tmp_path)
        created = await client.post(
            "/api/v1/cameras",
            json=CameraConfig(
                camera_id="cam1", name="Front door", url=URL, fps=2.0
            ).model_dump(mode="json"),
            headers=AUTH,
        )
        assert created.status_code == 201

        # unauthenticated probe
        probe = await client.get("/api/v1/health")
        assert probe.status_code == 200
        payload = probe.json()
        assert "cameras" in payload["components"]
        assert payload["components"]["cameras"]["status"] == "ok"
        # ids/urls never leak into the public probe
        assert "cam1" not in probe.text
        assert "rtsp://" not in probe.text
