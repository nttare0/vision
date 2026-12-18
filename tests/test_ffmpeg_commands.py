"""Single-source FFmpeg command builders (blueprint V-09, gap M7).

Golden argv tests pin the exact command lines so clip sampling, the
RTSP source and the Home Assistant keyframe extractor — all three now
built by ``vision_core.media.ffmpeg`` — can never drift apart. A
source-identity check proves the HA integration really uses the shared
builders instead of a private copy.
"""

from __future__ import annotations

import inspect

from vision_core.media.ffmpeg import (
    image2pipe_command,
    keyframe_image2pipe_command,
    sample_video,
)
from vision_core.sources.rtsp import RTSPSource

URL = "rtsp://camera.example/stream1"


class TestImage2pipeCommand:
    def test_clip_sampling_argv_is_golden(self):
        """sample_video's command line, byte-for-byte."""
        cmd = image2pipe_command(
            "/tmp/clip.mp4",
            vf="fps=2,scale=if(gt(iw\\,1280)\\,1280\\,iw):-2",
            max_frames=64,
            max_duration=64.0,
        )
        assert cmd == [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v", "error",
            "-t", "64",
            "-i", "/tmp/clip.mp4",
            "-vf", "fps=2,scale=if(gt(iw\\,1280)\\,1280\\,iw):-2",
            "-frames:v", "64",
            "-q:v", "4",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "pipe:1",
        ]

    def test_rtsp_argv_is_golden(self):
        """RTSPSource._command(), byte-for-byte."""
        source = RTSPSource(URL, fps=2.0, transport="udp", max_width=640)
        cmd = source._command()  # noqa: SLF001 - pinning the contract
        vf = "fps=2,scale=if(gt(iw\\,640)\\,640\\,iw):-2"
        assert cmd == [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v", "error",
            "-rtsp_transport", "udp",
            "-i", URL,
            "-vf", vf,
            "-q:v", "4",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "pipe:1",
        ]

    def test_optional_caps_are_omitted_by_default(self):
        cmd = image2pipe_command("/x.mp4", vf="fps=1")
        assert "-t" not in cmd and "-frames:v" not in cmd


class TestKeyframeCommand:
    def test_http_input_argv_is_golden(self):
        """The HA integration's http(s)-served clip command, byte-for-byte."""
        assert keyframe_image2pipe_command("/tmp/dl.mp4") == [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-an",
            "-sn",
            "-dn",
            "-i", "/tmp/dl.mp4",
            "-vf", "select=eq(pict_type\\,I)",
            "-vsync",
            "0",
            "-q:v",
            "5",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-",
        ]

    def test_local_file_argv_enables_hwaccel(self):
        cmd = keyframe_image2pipe_command("/media/clip.mp4", hwaccel=True)
        assert cmd[:6] == [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "auto"
        ]
        assert cmd[cmd.index("-i") + 1] == "/media/clip.mp4"
        assert cmd[-1] == "-"


class TestLivePathsUseTheBuilders:
    def test_sample_video_emits_the_golden_command(self, tmp_path, monkeypatch):
        from fake_ffmpeg import ffmpeg_invocations, install_fake_ffmpeg

        install_fake_ffmpeg(tmp_path, monkeypatch)
        clip = tmp_path / "c.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        sample_video(str(clip), fps=1.0, max_frames=4, max_duration=9.0)
        (argv,) = ffmpeg_invocations(tmp_path / "ffmpeg-argv.log")
        # the fake logs argv[1:] — no program name
        assert argv == image2pipe_command(
            str(clip),
            vf="fps=1,scale=if(gt(iw\\,1280)\\,1280\\,iw):-2",
            max_frames=4,
            max_duration=9.0,
        )[1:]

    def test_ha_integration_imports_the_shared_builders(self):
        """No private copies: media_handlers binds the very same functions."""
        from custom_components.llmvision import media_handlers
        from vision_core.media import ffmpeg as core_ffmpeg

        assert (
            media_handlers.keyframe_image2pipe_command
            is core_ffmpeg.keyframe_image2pipe_command
        )
        assert media_handlers.JpegSplitter is core_ffmpeg.JpegSplitter
        # the old private JPEG scanner is gone
        assert "find_jpeg_frames" not in inspect.getsource(media_handlers)
        assert "ffmpeg_tail" not in inspect.getsource(media_handlers)


class TestJpegSplitterEquivalence:
    def test_splitter_matches_naive_scan_across_chunk_boundaries(self):
        """The consolidated splitter behaves like the HA scanner it replaced."""
        from vision_core.media.ffmpeg import JpegSplitter

        frames = [b"\xff\xd8" + bytes([i]) * 20 + b"\xff\xd9" for i in range(3)]
        stream = b"".join(frames)

        # feed one byte at a time — worst-case chunking
        splitter = JpegSplitter()
        out: list[bytes] = []
        for i in range(len(stream)):
            out.extend(splitter.feed(stream[i : i + 1]))
        assert out == frames

        # naive reference scan (the old find_jpeg_frames semantics)
        reference, start = [], 0
        while True:
            soi = stream.find(b"\xff\xd8", start)
            eoi = stream.find(b"\xff\xd9", soi) if soi != -1 else -1
            if soi == -1 or eoi == -1:
                break
            reference.append(stream[soi : eoi + 2])
            start = eoi + 2
        assert reference == frames
