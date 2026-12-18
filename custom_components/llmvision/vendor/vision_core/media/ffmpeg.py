"""Bounded FFmpeg sampling for video assets (roadmap step 4).

External-binary boundary: FFmpeg/ffprobe are invoked as subprocesses —
no codec bindings, no Python video dependencies. Everything here is
deliberately bounded: input read duration, frame count, output
resolution and wall-clock timeouts, so a hostile or corrupt clip can
never hang or exhaust a worker.

Frame output uses ``-f image2pipe -vcodec mjpeg`` and the resulting
JPEG byte stream is split incrementally (``JpegSplitter``), which the
RTSP source adapter reuses for live streams.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass

from .image import MediaError


class FFmpegError(MediaError):
    """FFmpeg/ffprobe failed, is missing, or the media is unreadable.

    Subclasses ``MediaError`` so the worker treats video problems as
    non-retryable job failures with a clear message.
    """


def ffmpeg_available() -> bool:
    """True when both ffmpeg and ffprobe are on PATH."""
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@dataclass(frozen=True)
class SampledFrame:
    """One sampled frame: JPEG bytes, clip-relative index and timestamp."""

    index: int
    ts: float  # seconds from media start (index / fps)
    data: bytes


@dataclass(frozen=True)
class VideoInfo:
    """What ffprobe reports about a clip."""

    duration: float  # seconds; 0.0 when unknown (e.g. streams)
    has_video_stream: bool


class JpegSplitter:
    """Incremental splitter for concatenated JPEG bytes (image2pipe).

    JPEG entropy data byte-stuffs ``FF`` as ``FF 00`` and ``FF D8`` can
    only appear as a real start-of-image marker, so a plain scan for
    ``FF D8 … FF D9`` pairs is safe and cheap.
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> list[bytes]:
        """Consume a chunk and return every complete JPEG it completes."""
        self._buf.extend(chunk)
        frames: list[bytes] = []
        while True:
            start = self._buf.find(b"\xff\xd8")
            if start < 0:
                # Keep a trailing 0xFF: the SOI marker may straddle chunks.
                if self._buf and self._buf[-1] == 0xFF:
                    del self._buf[:-1]
                else:
                    self._buf.clear()
                break
            if start:
                del self._buf[:start]
            end = self._buf.find(b"\xff\xd9", 2)
            if end < 0:
                break  # need more data
            frames.append(bytes(self._buf[: end + 2]))
            del self._buf[: end + 2]
        return frames


def probe_video(path: str, *, timeout: float = 10.0) -> VideoInfo:
    """Probe duration and video-stream presence via ffprobe.

    Raises ``FFmpegError`` when ffprobe is missing, times out, or the
    file is not a readable container (the corrupt-video case).
    """
    if shutil.which("ffprobe") is None:
        raise FFmpegError("ffprobe is required for video validation (install FFmpeg)")
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError("ffprobe timed out") from exc
    if proc.returncode != 0:
        raise FFmpegError("unreadable video")
    try:
        payload = json.loads(proc.stdout or b"{}")
    except ValueError as exc:
        raise FFmpegError("unreadable video") from exc
    streams = payload.get("streams") or []
    has_video = any(s.get("codec_type") == "video" for s in streams)
    raw_duration = (payload.get("format") or {}).get("duration")
    try:
        duration = float(raw_duration) if raw_duration is not None else 0.0
    except (TypeError, ValueError):
        duration = 0.0  # unknown (live streams) — caller decides policy
    return VideoInfo(duration=duration, has_video_stream=has_video)


def image2pipe_command(
    source: str,
    *,
    vf: str,
    input_options: Sequence[str] = (),
    max_frames: int | None = None,
    max_duration: float | None = None,
    quality: int = 4,
) -> list[str]:
    """The single JPEG-pipe sampling command (gap M7).

    One builder for clip sampling (``sample_video``) and the RTSP
    source adapter: shared head, optional input-side ``-t`` read cap,
    caller input options (e.g. ``-rtsp_transport``), ``-i``, the
    filter chain, and the image2pipe tail. Both callers must produce
    byte-identical argv shapes through this function so the two paths
    can never drift apart.
    """
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error"]
    if max_duration is not None:
        cmd += ["-t", f"{max_duration:g}"]
    cmd += list(input_options)
    cmd += ["-i", str(source)]
    cmd += ["-vf", vf]
    if max_frames is not None:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-q:v", str(quality), "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"]
    return cmd


def keyframe_image2pipe_command(
    source: str,
    *,
    vf: str = "select=eq(pict_type\\,I)",
    hwaccel: bool = False,
    quality: int = 5,
) -> list[str]:
    """I-frame keyframe extraction command for the HA integration (M7).

    The vendored copy of this module is the Home Assistant side's
    single source of truth too: ``media_handlers.add_video`` builds
    its command here instead of a private duplicate.
    """
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if hwaccel:
        cmd += ["-hwaccel", "auto"]
    cmd += ["-an", "-sn", "-dn", "-i", str(source)]
    cmd += ["-vf", vf, "-vsync", "0", "-q:v", str(quality)]
    cmd += ["-f", "image2pipe", "-vcodec", "mjpeg", "-"]
    return cmd


def scale_filter(max_width: int) -> str:
    # Downscale only when wider than the cap; -2 keeps the aspect ratio
    # with an even height (required by most encoders). Shared with the
    # RTSP source adapter so live and clip sampling cap identically.
    return f"scale=if(gt(iw\\,{max_width})\\,{max_width}\\,iw):-2"


def sample_video(
    path: str,
    *,
    fps: float = 1.0,
    max_frames: int = 64,
    max_duration: float = 64.0,
    max_width: int = 1280,
    timeout: float = 60.0,
) -> list[SampledFrame]:
    """Sample a clip into ordered JPEG frames at a bounded rate.

    Caps (all mandatory): at most ``max_frames`` frames, at most
    ``max_duration`` seconds of input read, output never wider than
    ``max_width`` pixels, and the whole decode killed after ``timeout``
    seconds. Timestamps are ``index / fps`` — deterministic, ordered and
    good enough to explain when inside a clip an object appeared.

    Raises ``FFmpegError`` on missing FFmpeg, timeouts, corrupt input
    (non-zero exit) or output with no decodable frames.
    """
    if fps <= 0:
        raise ValueError("fps must be > 0")
    if max_frames < 1:
        raise ValueError("max_frames must be >= 1")
    if not ffmpeg_available():
        raise FFmpegError("ffmpeg is required for video sampling (install FFmpeg)")
    vf = f"fps={fps:g},{scale_filter(max_width)}"
    cmd = image2pipe_command(
        str(path),
        vf=vf,
        max_frames=max_frames,
        max_duration=max_duration,  # input-side read cap
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError("video sampling timed out") from exc
    if proc.returncode != 0:
        raise FFmpegError("video decode failed")
    splitter = JpegSplitter()
    jpegs = splitter.feed(proc.stdout)
    if not jpegs:
        raise FFmpegError("video produced no decodable frames")
    return [
        SampledFrame(index=i, ts=i / fps, data=jpeg)
        for i, jpeg in enumerate(jpegs[:max_frames])
    ]
