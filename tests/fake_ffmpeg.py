"""Deterministic fake ffmpeg/ffprobe executables for tests.

Real FFmpeg is not required (and not present in every dev sandbox): the
helpers install PATH-shadowing fakes that log their argv and emit a
pre-generated JPEG stream, so argument plumbing, limits, reconnects and
error paths are all testable. Tests that need REAL decoding use
``shutil.which`` guards and run where FFmpeg exists (CI runners).
"""

from __future__ import annotations

import io
import json
import os
import stat
import textwrap
from pathlib import Path

import pytest
from PIL import Image


def jpeg_bytes(size: tuple[int, int] = (640, 480), color=(10, 20, 30)) -> bytes:
    """The worker toy-detector fixture image as JPEG."""
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


_FFMPEG_SRC = r"""
import json, os, sys, time
from pathlib import Path

log = os.environ.get("FAKE_FFMPEG_LOG")
invocation = 0
if log:
    with open(log, "a") as fh:
        fh.write(json.dumps(sys.argv[1:]) + "\n")
    invocation = sum(1 for _ in open(log))

mode = os.environ.get("FAKE_FFMPEG_MODE", "emit")
sleep = float(os.environ.get("FAKE_FFMPEG_SLEEP", "0"))
if sleep:
    time.sleep(sleep)

fail_first = int(os.environ.get("FAKE_FFMPEG_FAIL_FIRST", "0"))
if mode == "fail" or invocation <= fail_first:
    sys.stderr.write("fake ffmpeg failure\n")
    sys.exit(int(os.environ.get("FAKE_FFMPEG_EXIT", "1")))

n = int(os.environ.get("FAKE_FFMPEG_FRAMES", "3"))
jpeg_path = os.environ.get("FAKE_FFMPEG_JPEG")
if jpeg_path:
    payload = Path(jpeg_path).read_bytes()
else:
    import io as _io
    from PIL import Image
    buf = _io.BytesIO()
    Image.new("RGB", (640, 480), (10, 20, 30)).save(buf, format="JPEG")
    payload = buf.getvalue()
for _ in range(n):
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()
    delay = float(os.environ.get("FAKE_FFMPEG_FRAME_DELAY", "0"))
    if delay:
        time.sleep(delay)
if os.environ.get("FAKE_FFMPEG_LINGER"):
    # Stay alive after the last frame until SIGTERM: an EOF here would
    # trigger the reconnect path (an extra session/segment) and makes
    # stop() wait for stream wind-down.
    while True:
        time.sleep(0.25)
sys.exit(0)
"""

_FFPROBE_SRC = r"""
import json, os, sys

log = os.environ.get("FAKE_FFPROBE_LOG")
if log:
    with open(log, "a") as fh:
        fh.write(json.dumps(sys.argv[1:]) + "\n")
if os.environ.get("FAKE_FFPROBE_MODE", "ok") == "fail":
    sys.stderr.write("fake ffprobe failure\n")
    sys.exit(1)
default = {
    "format": {"duration": "5.0"},
    "streams": [{"codec_type": "video", "codec_name": "h264"}],
}
payload = json.loads(os.environ.get("FAKE_FFPROBE_JSON", json.dumps(default)))
json.dump(payload, sys.stdout)
"""


def _write_exe(path: Path, source: str) -> Path:
    path.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(source))
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def install_fake_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    jpeg: bytes | None = None,
    replace_path: bool = False,
) -> Path:
    """Put fake ffmpeg+ffprobe first on PATH; return the argv log path.

    ``replace_path`` sets PATH to the fake bin dir ONLY (the
    ffmpeg-absent scenario); otherwise fakes shadow any real FFmpeg so
    behavior is identical locally and in CI.
    """
    bindir = tmp_path / "fakebin"
    bindir.mkdir(exist_ok=True)
    _write_exe(bindir / "ffmpeg", _FFMPEG_SRC)
    _write_exe(bindir / "ffprobe", _FFPROBE_SRC)
    jpeg_path = tmp_path / "frame.jpg"
    if jpeg is None:
        jpeg = jpeg_bytes()
    jpeg_path.write_bytes(jpeg)
    log = tmp_path / "ffmpeg-argv.log"
    monkeypatch.setenv("FAKE_FFMPEG_LOG", str(log))
    monkeypatch.setenv("FAKE_FFMPEG_JPEG", str(jpeg_path))
    monkeypatch.setenv("FAKE_FFPROBE_LOG", str(tmp_path / "ffprobe-argv.log"))
    if replace_path:
        monkeypatch.setenv("PATH", str(bindir))
    else:
        monkeypatch.setenv(
            "PATH", str(bindir) + os.pathsep + os.environ.get("PATH", "")
        )
    return log


def ffmpeg_invocations(log: Path) -> list[list[str]]:
    """Parsed argv lists from the fake ffmpeg log (one JSON line each)."""
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line]
