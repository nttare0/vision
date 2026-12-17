"""RTSP source adapter + sequential source session (roadmap step 4).

The fake ffmpeg on PATH stands in for a camera: it emits pre-generated
JPEG frames (optionally failing or stalling first), so reconnects,
timeouts, ordering and tracker stability are all deterministic. The
session tests prove the acceptance criteria: one pipeline per source,
strictly ordered frames, timestamps attached, track ids that survive
across frames.
"""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import pytest
from PIL import Image

from fake_ffmpeg import ffmpeg_invocations, install_fake_ffmpeg, jpeg_bytes
from vision_contracts import BoundingBox, Detection
from vision_core.media.ffmpeg import FFmpegError, SampledFrame
from vision_core.sources import RTSPSource, SessionSummary, SourceSession

URL = "rtsp://camera.example/stream1"


async def _collect(source: RTSPSource, *, limit: int) -> list[SampledFrame]:
    frames: list[SampledFrame] = []
    async for frame in source.frames():
        frames.append(frame)
        if len(frames) >= limit:
            break
    await source.close()
    return frames


class TestRTSPSource:
    def test_requires_rtsp_scheme(self):
        with pytest.raises(ValueError, match="rtsp://"):
            RTSPSource("http://camera/stream")
        with pytest.raises(ValueError, match="fps"):
            RTSPSource(URL, fps=0)
        with pytest.raises(ValueError, match="transport"):
            RTSPSource(URL, transport="quic")

    async def test_yields_ordered_frames(self, tmp_path, monkeypatch):
        log = install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "4")
        source = RTSPSource(URL, fps=2.0, startup_timeout=5.0, idle_timeout=5.0)
        frames = await _collect(source, limit=4)
        assert [f.index for f in frames] == [0, 1, 2, 3]
        assert [f.ts for f in frames] == [0.0, 0.5, 1.0, 1.5]
        (argv,) = ffmpeg_invocations(log)
        assert URL in argv
        assert argv[argv.index("-rtsp_transport") + 1] == "tcp"

    async def test_reconnects_and_continues_indexing(self, tmp_path, monkeypatch):
        log = install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv("FAKE_FFMPEG_FAIL_FIRST", "1")  # first spawn dies
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "3")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.02")
        source = RTSPSource(
            URL, reconnect_delay=0.01, startup_timeout=5.0, idle_timeout=5.0
        )
        frames = await _collect(source, limit=3)
        assert len(ffmpeg_invocations(log)) >= 2  # it really reconnected
        assert [f.index for f in frames] == [0, 1, 2]  # identity never restarts

    async def test_exhausted_reconnects_raise(self, tmp_path, monkeypatch):
        install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv("FAKE_FFMPEG_MODE", "fail")
        source = RTSPSource(URL, max_reconnects=2, reconnect_delay=0.01)
        with pytest.raises(FFmpegError, match="failed after 2 reconnects"):
            async for _ in source.frames():
                pass

    async def test_stalled_stream_times_out_and_stops(self, tmp_path, monkeypatch):
        install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv("FAKE_FFMPEG_SLEEP", "30")  # no frames ever
        source = RTSPSource(
            URL,
            max_reconnects=1,
            reconnect_delay=0.01,
            startup_timeout=0.3,
            idle_timeout=0.3,
        )
        with pytest.raises(FFmpegError, match="failed after 1 reconnects"):
            async for _ in source.frames():
                pass

    async def test_close_stops_a_live_stream(self, tmp_path, monkeypatch):
        install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "1000")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.05")
        source = RTSPSource(URL, startup_timeout=5.0, idle_timeout=5.0)
        got = []
        async for frame in source.frames():
            got.append(frame)
            if len(got) == 2:
                await source.close()
        assert len(got) == 2  # stream ended promptly after close


class TestSourceSession:
    @staticmethod
    def _frame(i: int, data: bytes = b"jpeg") -> SampledFrame:
        return SampledFrame(index=i, ts=float(i), data=data)

    async def test_processes_frames_strictly_sequentially(self):
        active = 0
        max_active = 0

        def detect(data: bytes, *, frame_id: str) -> list[Detection]:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            import time

            time.sleep(0.01)  # give a concurrent session a chance to overlap
            active -= 1
            return []

        async def frames():
            for i in range(5):
                yield self._frame(i)

        session = SourceSession(source_id="cam", detect=detect)
        summary = await session.run(frames())
        assert summary.frames == 5
        assert max_active == 1  # never two frames at once

    async def test_stamps_timestamps_and_calls_on_frame_in_order(self):
        persisted: list[tuple[int, float, str]] = []
        ids: list[str] = []

        def detect(data: bytes, *, frame_id: str) -> list[Detection]:
            ids.append(frame_id)
            return []

        async def frames():
            for i in range(3):
                yield self._frame(i)

        session = SourceSession(
            source_id="gate1",
            detect=detect,
            on_frame=lambda f, d: persisted.append((f.index, f.ts, "seen")),
        )
        summary = await session.run(frames())
        assert summary.frame_ids == ["gate1:f0000", "gate1:f0001", "gate1:f0002"]
        assert ids == summary.frame_ids
        assert [(p[0], p[1]) for p in persisted] == [(0, 0.0), (1, 1.0), (2, 2.0)]

    async def test_attaches_ts_to_detections(self):
        det = Detection(
            frame_id="x",
            label="person",
            confidence=0.9,
            bbox=BoundingBox(x=0.1, y=0.1, width=0.2, height=0.2),
        )

        def detect(data: bytes, *, frame_id: str) -> list[Detection]:
            return [det]

        async def frames():
            yield self._frame(0)
            yield self._frame(1)

        session = SourceSession(source_id="s", detect=detect)
        await session.run(frames())
        assert det.ts == 1.0  # last frame's timestamp

    async def test_max_frames_stops_and_closes_iterator(self):
        closed = False

        async def frames():
            nonlocal closed
            try:
                i = 0
                while True:
                    yield self._frame(i)
                    i += 1
            finally:
                closed = True

        session = SourceSession(source_id="s", detect=lambda d, frame_id: [])
        summary = await session.run(frames(), max_frames=3)
        assert summary.frames == 3
        assert summary.stopped == "max_frames"
        await asyncio.sleep(0)  # let the finally run
        assert closed

    async def test_detect_errors_close_iterator_and_propagate(self):
        closed = False

        async def frames():
            nonlocal closed
            try:
                yield self._frame(0)
                yield self._frame(1)
            finally:
                closed = True

        def detect(data: bytes, *, frame_id: str) -> list[Detection]:
            raise RuntimeError("model exploded")

        session = SourceSession(source_id="s", detect=detect)
        with pytest.raises(RuntimeError, match="model exploded"):
            await session.run(frames())
        assert closed

    def test_requires_source_id(self):
        with pytest.raises(ValueError, match="source_id"):
            SourceSession(source_id="", detect=lambda d, frame_id: [])


def _toy_pipeline():
    try:
        import onnxruntime  # noqa: F401
        import scipy  # noqa: F401
        from vision_detect import ByteTracker, DetectionPipeline, OnnxDetector
    except ImportError:
        pytest.skip("vision-detect dependencies not installed")
    return DetectionPipeline(
        OnnxDetector(
            Path(__file__).parent / "fixtures" / "toy_yolo.onnx",
            labels=["person", "car", "dog"],
        ),
        tracker=ByteTracker(),
    )


class TestRTSPE2E:
    """Acceptance: an RTSP test stream yields temporally ordered detections
    with track ids that survive across frames (roadmap step 4)."""

    async def test_ordered_tracked_detections_from_rtsp(self, tmp_path, monkeypatch):
        pipeline = _toy_pipeline()
        # Identical frames (a static scene): the toy model detects the
        # same objects every time, so ByteTracker must keep ONE id.
        install_fake_ffmpeg(tmp_path, monkeypatch, jpeg=jpeg_bytes())
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "4")
        monkeypatch.setenv("FAKE_FFMPEG_FRAME_DELAY", "0.01")
        source = RTSPSource(URL, fps=1.0, startup_timeout=5.0, idle_timeout=5.0)

        seen: list[tuple[str, float, list[Detection]]] = []

        def on_frame(frame: SampledFrame, detections: list[Detection]) -> None:
            seen.append((f"{frame.index}", frame.ts, detections))

        session = SourceSession(
            source_id="cam1", detect=pipeline.detect, on_frame=on_frame
        )
        summary = await session.run(source.frames(), max_frames=4)
        await source.close()

        assert summary.frames == 4
        assert summary.detections > 0
        # Ordered: frame indices and timestamps strictly increase.
        assert [int(s[0]) for s in seen] == [0, 1, 2, 3]
        assert [s[1] for s in seen] == sorted(s[1] for s in seen)
        # Timestamps attached to every detection.
        assert all(det.ts == s[1] for s in seen for det in s[2])
        # Track ids survive across frames (static scene → same objects).
        first_ids = [det.track_id for det in seen[0][2]]
        assert all(det.track_id is not None for det in seen[0][2])
        for _, _, dets in seen[1:]:
            assert [det.track_id for det in dets] == first_ids
        # Frame ids are namespaced by source and ordered.
        assert summary.frame_ids == [f"cam1:f{i:04d}" for i in range(4)]
