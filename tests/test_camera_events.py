"""V-04: camera sessions persist events (blueprint Phase 1 finisher).

Proves the last mile of Path C: detections from a running camera
session aggregate into time-window events with deterministic ids and
keyframe evidence, retrievable over HTTP — and they survive a service
restart. Fake ffmpeg stands in for the camera; a fake pipeline (or the
committed toy ONNX model) stands in for the detector.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from fake_ffmpeg import install_fake_ffmpeg

from vision_api.runtime import build_app_from_env
from vision_contracts import (
    BoundingBox,
    CameraConfig,
    CameraState,
    CameraStatus,
    Detection,
    Provenance,
)
from vision_core import cameras as cameras_mod
from vision_core.cameras import MAX_WINDOW_DETECTIONS, CameraManager, _ObservationWindow
from vision_core.storage import (
    LocalMediaStorage,
    SqliteCameraRepository,
    SqliteEventRepository,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DETECT_SRC = str(REPO_ROOT / "packages" / "vision-detect" / "src")
if DETECT_SRC not in sys.path:
    sys.path.insert(0, DETECT_SRC)

URL = "rtsp://camera.example/stream1"
TOKEN = "cam-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
CFG = CameraConfig(camera_id="cam1", name="Front door", url=URL, fps=2.0)


def _env(tmp_path, **extra) -> dict:
    env = {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",
    }
    env.update(extra)
    return env


def _manager(tmp_path, monkeypatch, *, interval: float, **kwargs):
    """Manager with event + media sinks and the fake camera on PATH."""
    log = install_fake_ffmpeg(tmp_path, monkeypatch)
    events = SqliteEventRepository(tmp_path / "events.db")
    media = LocalMediaStorage(tmp_path / "media")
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
    manager = CameraManager(
        SqliteCameraRepository(tmp_path / "cameras.db"),
        events=events,
        media=media,
        event_interval=interval,
        **kwargs,
    )
    return manager, events, media, log


class _FakePipeline:
    def __init__(self, per_frame: int = 2) -> None:
        self.per_frame = per_frame
        self.model_name = "fake"

    def detect(self, data: bytes, *, frame_id: str) -> list[Detection]:
        return [
            Detection(
                frame_id=frame_id,
                label="person",
                confidence=0.9,
                bbox=BoundingBox(x=0.1 + 0.05 * i, y=0.1, width=0.4, height=0.7),
                ts=float(i) / 10,
            )
            for i in range(self.per_frame)
        ]


async def _wait_for(predicate, *, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        if predicate():
            return
        if loop.time() > deadline:
            raise AssertionError("condition not met within timeout")
        await asyncio.sleep(0.02)


class TestCameraEvents:
    async def test_window_rollover_emits_events_with_evidence(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "30")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.05")  # ~1.5s of frames
        manager, events, media, _ = _manager(
            tmp_path,
            monkeypatch,
            interval=0.25,
            detect_factory=_FakePipeline,
        )
        await manager.register(CFG)
        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].events_emitted >= 2  # noqa: SLF001
        )
        await manager.stop("cam1")

        stored = await events.list()
        assert len(stored) >= 2
        for event in stored:
            assert event.source_id == "cam1"
            assert event.event_type == "camera_observation"
            assert event.event_id.startswith("cam:cam1:w")
            assert event.detections, "detections ride on the event"
            assert event.summary.startswith("detected:")
            assert any(k.startswith("count.") for k in event.metrics)
            keyframes = [
                r for r in event.asset_refs if r.startswith("asset://cameras/cam1/")
            ]
            assert keyframes, "keyframe evidence must be attached"
            blob = await media.get(keyframes[0])
            assert blob.startswith(b"\xff\xd8"), "keyframe is a real JPEG"

        st = await manager.status("cam1")
        assert st is not None
        assert st.events_emitted == len(stored)
        assert st.last_event_at is not None

    async def test_stop_flushes_partial_window(self, tmp_path, monkeypatch):
        # linger after the last frame: an ending stream would reconnect
        # and flush a second window row
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "4")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
        monkeypatch.setenv("FAKE_FFMPEG_LINGER", "1")
        manager, events, _, _ = _manager(
            tmp_path,
            monkeypatch,
            interval=3600.0,  # one giant window — only a stop can flush it
            detect_factory=_FakePipeline,
        )
        await manager.register(CFG)
        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 2  # noqa: SLF001
        )
        await manager.stop("cam1")

        stored = await events.list()
        assert len(stored) == 1, "stopping must not drop the pending window"
        assert stored[0].event_id.startswith("cam:cam1:w")

    async def test_health_only_mode_emits_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "20")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.02")
        manager, events, _, _ = _manager(
            tmp_path, monkeypatch, interval=0.2  # no detect_factory
        )
        await manager.register(CFG)
        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 6  # noqa: SLF001
        )
        await manager.stop("cam1")
        assert await events.list() == []
        st = await manager.status("cam1")
        assert st is not None and st.events_emitted == 0

    async def test_empty_detection_windows_emit_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "20")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.02")

        class _Blind(_FakePipeline):
            def detect(self, data: bytes, *, frame_id: str) -> list:
                return []

        manager, events, _, _ = _manager(
            tmp_path, monkeypatch, interval=0.2, detect_factory=_Blind
        )
        await manager.register(CFG)
        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 6  # noqa: SLF001
        )
        await manager.stop("cam1")
        assert await events.list() == [], "no detections → no event noise"

    async def test_event_survives_restart_over_http(self, tmp_path, monkeypatch):
        """Blueprint DoD: camera input → event → restart → still readable."""
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "40")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.03")
        install_fake_ffmpeg(tmp_path, monkeypatch)
        env = _env(
            tmp_path,
            VISION_DETECTION_MODEL=str(
                REPO_ROOT / "tests" / "fixtures" / "toy_yolo.onnx"
            ),
            VISION_DETECTION_LABELS="person,car,dog",
            VISION_CAMERA_EVENT_INTERVAL="0.2",
        )

        app1 = build_app_from_env(env)
        client1 = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://test"
        )
        assert (
            await client1.post("/api/v1/cameras", json=CFG.model_dump(), headers=AUTH)
        ).status_code == 201
        assert (
            await client1.post("/api/v1/cameras/cam1/start", headers=AUTH)
        ).status_code == 200

        # wait until at least one window event has been emitted
        deadline = asyncio.get_running_loop().time() + 10.0
        view = {}
        while view.get("events_emitted", 0) < 1:
            assert asyncio.get_running_loop().time() < deadline, view
            await asyncio.sleep(0.05)
            r = await client1.get("/api/v1/cameras/cam1", headers=AUTH)
            view = r.json()
        assert (
            await client1.post("/api/v1/cameras/cam1/stop", headers=AUTH)
        ).status_code == 200

        events1 = await client1.get(
            "/api/v1/events", params={"source_id": "cam1"}, headers=AUTH
        )
        assert events1.status_code == 200
        page1 = events1.json()["events"]
        assert page1, "camera window events must be queryable over HTTP"
        assert all(e["event_type"] == "camera_observation" for e in page1)
        assert all(e["detections"] for e in page1)
        keyframe_refs = [
            r
            for e in page1
            for r in e["asset_refs"]
            if r.startswith("asset://cameras/cam1/")
        ]
        assert keyframe_refs
        evidence1 = await client1.get(
            "/api/v1/media", params={"uri": keyframe_refs[0]}, headers=AUTH
        )
        assert evidence1.status_code == 200 and evidence1.content
        await client1.aclose()

        # -- restart: brand-new app over the same data directory ----------
        app2 = build_app_from_env(env)
        client2 = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://test"
        )
        events2 = await client2.get(
            "/api/v1/events", params={"source_id": "cam1"}, headers=AUTH
        )
        assert events2.status_code == 200
        page2 = events2.json()["events"]
        assert {e["event_id"] for e in page2} == {e["event_id"] for e in page1}
        evidence2 = await client2.get(
            "/api/v1/media", params={"uri": keyframe_refs[0]}, headers=AUTH
        )
        assert evidence2.status_code == 200
        assert evidence2.content == evidence1.content
        await client2.aclose()

    def test_contract_rejects_unsafe_camera_id(self):
        with pytest.raises(ValueError, match="camera_id"):
            CameraConfig(
                camera_id="../etc", name="bad", url="rtsp://x/stream"
            )
        with pytest.raises(ValueError, match="camera_id"):
            CameraConfig(camera_id="has space", name="bad", url="rtsp://x/stream")


class TestSegmentDurability:
    """V-13 (audit findings 03 + 06): segments survive, samples bound."""

    async def test_restart_in_same_bucket_keeps_both_segments(
        self, tmp_path, monkeypatch
    ):
        """Stop + restart inside one bucket: two rows, neither lost.

        The bucket clock is frozen so both sessions share it — without
        segment scoping the second flush would upsert over the first.
        """
        # the stream must not END mid-test: EOF would reconnect (an
        # unintended third session/segment — V-13 surfaces it as an
        # extra row) and stall stop() in stream wind-down
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "6")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
        monkeypatch.setenv("FAKE_FFMPEG_LINGER", "1")
        manager, events, media, _ = _manager(
            tmp_path,
            monkeypatch,
            interval=3600.0,  # one bucket for the whole test
            detect_factory=_FakePipeline,
        )
        # frozen wall clock → identical bucket for both sessions
        monkeypatch.setattr(cameras_mod.time, "time", lambda: 1_700_000_000.0)

        await manager.register(CFG)
        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed >= 2  # noqa: SLF001
        )
        await manager.stop("cam1")
        after_first = manager._status["cam1"].frames_processed  # noqa: SLF001

        await manager.start("cam1")
        await _wait_for(
            lambda: manager._status["cam1"].frames_processed  # noqa: SLF001
            >= after_first + 2
        )
        await manager.stop("cam1")

        stored = await events.list()
        assert len(stored) == 2, "both segments must be retained"
        ids = {e.event_id for e in stored}
        assert len(ids) == 2, "segments get distinct event ids"
        assert all(i.startswith("cam:cam1:w") for i in ids)
        # same bucket — only the segment component differs
        buckets = {i.split(":w")[1].split(":s")[0] for i in ids}
        assert len(buckets) == 1
        for event in stored:
            assert event.detections, "no segment may be overwritten to empty"
            assert event.summary.startswith("detected:")

        # keyframe evidence is segment-scoped: two refs, both real JPEGs
        refs = [
            r
            for e in stored
            for r in e.asset_refs
            if r.startswith("asset://cameras/cam1/")
        ]
        assert len(refs) == 2 and len(set(refs)) == 2
        for ref in refs:
            blob = await media.get(ref)
            assert blob.startswith(b"\xff\xd8")

    async def test_detection_sample_bounded_totals_preserved(self, tmp_path):
        """The detections list caps at MAX_WINDOW_DETECTIONS while
        counts, summary and count.* metrics keep the true totals."""
        events = SqliteEventRepository(tmp_path / "events.db")
        window = _ObservationWindow(
            camera_id="cam1",
            interval=3600.0,
            events=events,
            media=None,
            provenance=Provenance(pipeline_version="test/0.0.0"),
            status=CameraStatus(camera_id="cam1", state=CameraState.STOPPED),
            segment="seg-unit",
        )
        frame = SimpleNamespace(data=b"\xff\xd8fake")
        per_batch = 10
        batches = (MAX_WINDOW_DETECTIONS // per_batch) + 40  # way over cap
        for _ in range(batches):
            dets = [
                Detection(
                    frame_id="cam1:f0",
                    label="person",
                    confidence=0.9,
                    bbox=BoundingBox(x=0.1, y=0.1, width=0.4, height=0.7),
                    ts=0.0,
                )
                for _ in range(per_batch)
            ]
            await window.observe(frame, dets)
        await window.flush()

        stored = await events.list()
        assert len(stored) == 1
        event = stored[0]
        total = batches * per_batch
        assert len(event.detections) == MAX_WINDOW_DETECTIONS
        assert event.metrics["count.person"] == total  # exact totals
        assert event.metrics["truncated"] == 1
        assert f"person ×{total}" in event.summary  # summary uses totals

    async def test_double_flush_is_idempotent(self, tmp_path):
        """A retried flush of the same segment upserts, never duplicates."""
        events = SqliteEventRepository(tmp_path / "events.db")
        window = _ObservationWindow(
            camera_id="cam1",
            interval=3600.0,
            events=events,
            media=None,
            provenance=Provenance(pipeline_version="test/0.0.0"),
            status=CameraStatus(camera_id="cam1", state=CameraState.STOPPED),
            segment="seg-retry",
        )
        frame = SimpleNamespace(data=b"\xff\xd8fake")
        await window.observe(
            frame,
            [
                Detection(
                    frame_id="cam1:f0",
                    label="car",
                    confidence=0.9,
                    bbox=BoundingBox(x=0.1, y=0.1, width=0.4, height=0.7),
                    ts=0.0,
                )
            ],
        )
        await window.flush()
        await window.flush()  # retry of an already-flushed window
        stored = await events.list()
        assert len(stored) == 1
        assert stored[0].event_id.startswith("cam:cam1:w")
        assert ":sseg-retry" in stored[0].event_id
