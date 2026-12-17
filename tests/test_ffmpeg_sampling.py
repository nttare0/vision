"""Bounded FFmpeg sampling: limits, corrupt input, probes (roadmap step 4).

Uses PATH-shadowing fake ffmpeg/ffprobe for deterministic coverage of
argument plumbing and error paths; the real-FFmpeg tests are skipped
where FFmpeg is absent and run on CI runners, where it is installed.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import pytest

from fake_ffmpeg import ffmpeg_invocations, install_fake_ffmpeg, jpeg_bytes
from vision_core.media.ffmpeg import (
    FFmpegError,
    JpegSplitter,
    VideoInfo,
    probe_video,
    sample_video,
    scale_filter,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_REAL_FFMPEG = shutil.which("ffmpeg") is not None and (
    shutil.which("ffprobe") is not None
)


class TestJpegSplitter:
    def test_splits_concatenated_frames(self):
        blob = jpeg_bytes() * 3
        frames = JpegSplitter().feed(blob)
        assert len(frames) == 3
        assert all(f.startswith(b"\xff\xd8") and f.endswith(b"\xff\xd9") for f in frames)

    def test_handles_chunk_boundaries(self):
        blob = jpeg_bytes() * 2
        splitter = JpegSplitter()
        got = []
        for i in range(0, len(blob), 7):
            got += splitter.feed(blob[i : i + 7])
        assert len(got) == 2

    def test_handles_straddled_start_marker(self):
        blob = jpeg_bytes()
        splitter = JpegSplitter()
        got = splitter.feed(blob[:1])  # lone 0xFF
        got += splitter.feed(blob[1:])
        assert got == [blob]

    def test_drops_garbage_between_frames(self):
        frames = JpegSplitter().feed(b"noise" + jpeg_bytes() + b"junk" + jpeg_bytes())
        assert len(frames) == 2

    def test_chunking_is_invariant_property(self):
        """Any chunk partition of the same bytes yields identical frames.

        Property test (backlog): 25 seeded random chunkings plus a
        byte-at-a-time feed must all reproduce the one-shot result.
        Garbage segments deliberately contain no 0xFF byte, so they can
        never form a marker and the expected output is unambiguous.
        """
        import random

        frame = jpeg_bytes()
        noise_a = bytes(range(1, 60))  # no 0xFF → never a marker
        noise_b = bytes(range(60, 90))
        blob = noise_a + frame * 3 + noise_b + frame
        expected = JpegSplitter().feed(blob)
        assert len(expected) == 4

        for seed in range(25):
            rng = random.Random(seed)
            splitter = JpegSplitter()
            got: list[bytes] = []
            i = 0
            while i < len(blob):
                n = rng.randint(1, 23)
                got += splitter.feed(blob[i : i + n])
                i += n
            assert got == expected, f"random chunking diverged (seed={seed})"

        splitter = JpegSplitter()
        got = []
        for b in blob:
            got += splitter.feed(bytes([b]))
        assert got == expected, "byte-at-a-time feed diverged"

    def test_feed_consumes_buffer_completely(self):
        s = JpegSplitter()
        assert s.feed(b"") == []
        frame = jpeg_bytes()
        assert s.feed(frame + frame) == [frame, frame]  # two in one feed
        assert s.feed(b"") == []  # buffer drained, nothing pending


class TestSampleVideo:
    def test_passes_resource_caps_to_ffmpeg(self, tmp_path, monkeypatch):
        log = install_fake_ffmpeg(tmp_path, monkeypatch)
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        frames = sample_video(
            str(clip), fps=2.0, max_frames=3, max_duration=5.0, max_width=640
        )
        assert len(frames) == 3  # fake emits 3, cap is 3
        # Resource caps appear on the ffmpeg command line:
        (argv,) = ffmpeg_invocations(log)
        assert argv[argv.index("-t") + 1] == "5"  # input read cap
        assert argv[argv.index("-frames:v") + 1] == "3"
        vf = argv[argv.index("-vf") + 1]
        assert vf.startswith("fps=2,")
        assert "640" in vf

    def test_frames_are_ordered_with_timestamps(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "4")
        install_fake_ffmpeg(tmp_path, monkeypatch)
        clip = tmp_path / "c.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        frames = sample_video(str(clip), fps=1.0, max_frames=8)
        assert [f.index for f in frames] == [0, 1, 2, 3]
        assert [f.ts for f in frames] == [0.0, 1.0, 2.0, 3.0]
        assert all(f.data.startswith(b"\xff\xd8") for f in frames)

    def test_max_frames_caps_output(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "50")
        install_fake_ffmpeg(tmp_path, monkeypatch)
        clip = tmp_path / "c.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        frames = sample_video(str(clip), fps=1.0, max_frames=4)
        assert len(frames) <= 4

    def test_corrupt_video_raises(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_MODE", "fail")
        install_fake_ffmpeg(tmp_path, monkeypatch)
        clip = tmp_path / "bad.mp4"
        clip.write_bytes(b"not a video at all, just bytes")
        with pytest.raises(FFmpegError, match="video decode failed"):
            sample_video(str(clip))

    def test_no_decodable_frames_raises(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "0")
        install_fake_ffmpeg(tmp_path, monkeypatch)
        clip = tmp_path / "empty.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        with pytest.raises(FFmpegError, match="no decodable frames"):
            sample_video(str(clip))

    def test_wall_clock_timeout_kills_run(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_FFMPEG_SLEEP", "5")
        install_fake_ffmpeg(tmp_path, monkeypatch)
        clip = tmp_path / "slow.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        started = time.monotonic()
        with pytest.raises(FFmpegError, match="timed out"):
            sample_video(str(clip), timeout=0.5)
        assert time.monotonic() - started < 4.0

    def test_missing_ffmpeg_fails_clearly(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))  # no ffmpeg anywhere
        clip = tmp_path / "c.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        with pytest.raises(FFmpegError, match="ffmpeg is required"):
            sample_video(str(clip))

    def test_rejects_bad_parameters(self, tmp_path):
        with pytest.raises(ValueError, match="fps"):
            sample_video("x.mp4", fps=0)
        with pytest.raises(ValueError, match="max_frames"):
            sample_video("x.mp4", max_frames=0)


class TestProbeVideo:
    def _clip(self, tmp_path: Path) -> str:
        clip = tmp_path / "p.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        return str(clip)

    def test_probe_reports_duration_and_stream(self, tmp_path, monkeypatch):
        install_fake_ffmpeg(tmp_path, monkeypatch)
        info = probe_video(self._clip(tmp_path))
        assert isinstance(info, VideoInfo)
        assert info.duration == 5.0
        assert info.has_video_stream is True

    def test_probe_detects_missing_video_stream(self, tmp_path, monkeypatch):
        install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv(
            "FAKE_FFPROBE_JSON",
            '{"format": {"duration": "2.0"}, "streams": [{"codec_type": "audio"}]}',
        )
        info = probe_video(self._clip(tmp_path))
        assert info.has_video_stream is False

    def test_probe_corrupt_file_raises(self, tmp_path, monkeypatch):
        install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv("FAKE_FFPROBE_MODE", "fail")
        with pytest.raises(FFmpegError, match="unreadable video"):
            probe_video(self._clip(tmp_path))

    def test_probe_without_ffmpeg_fails_clearly(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))
        with pytest.raises(FFmpegError, match="ffprobe is required"):
            probe_video(self._clip(tmp_path))


def test_scale_filter_only_downscales():
    f = scale_filter(1280)
    assert "if(gt" in f and "1280" in f and f.endswith(":-2")


@pytest.mark.skipif(not HAS_REAL_FFMPEG, reason="FFmpeg not installed")
class TestRealFFmpeg:
    """Runs on CI runners (ffmpeg preinstalled); skipped in bare sandboxes."""

    @staticmethod
    def _make_clip(path: Path, *, size: str = "2000x500", duration: int = 3) -> None:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-v", "error",
                "-f", "lavfi",
                "-i", f"testsrc=duration={duration}:size={size}:rate=10",
                "-pix_fmt", "yuv420p",
                str(path),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )

    def test_samples_and_downscales_real_clip(self, tmp_path):
        clip = tmp_path / "wide.mp4"
        self._make_clip(clip)
        frames = sample_video(
            str(clip), fps=1.0, max_frames=10, max_duration=10.0, max_width=1280
        )
        assert 1 <= len(frames) <= 10
        assert [f.ts for f in frames] == sorted(f.ts for f in frames)
        from PIL import Image
        import io

        for f in frames:
            with Image.open(io.BytesIO(f.data)) as img:
                assert img.width <= 1280

    def test_corrupt_real_video_raises(self, tmp_path):
        clip = tmp_path / "garbage.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + bytes(200) * 10)
        with pytest.raises(FFmpegError):
            sample_video(str(clip), timeout=15.0)

    def test_probe_real_clip(self, tmp_path):
        clip = tmp_path / "real.mp4"
        self._make_clip(clip, duration=3)
        info = probe_video(str(clip))
        assert info.has_video_stream is True
        assert 2.0 <= info.duration <= 4.0
