"""RTSP source adapter: FFmpeg subprocess in, ordered frames out.

Transport only — no detection, no tracking, no event logic. The adapter
reads ``rtsp://`` over FFmpeg (TCP by default, which survives networks
that drop UDP), emits JPEG frames at the requested rate, and reconnects
with a bounded number of attempts when the stream dies. Callers consume
``frames()`` and close the source when done; the analysis side lives in
``sources.session``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

from ..media.ffmpeg import (
    FFmpegError,
    JpegSplitter,
    SampledFrame,
    image2pipe_command,
    scale_filter,
)

logger = logging.getLogger(__name__)


class RTSPSource:
    """A reconnecting RTSP → JPEG-frame stream.

    Frame indices (and therefore ``frame_id``s and timestamps) keep
    increasing across reconnects so a session's identity never restarts
    mid-run. ``startup_timeout`` bounds the wait for the first frame of
    a connection; ``idle_timeout`` bounds a stalled stream before it is
    treated as dead and reconnected.
    """

    def __init__(
        self,
        url: str,
        *,
        fps: float = 1.0,
        transport: str = "tcp",
        max_width: int = 1280,
        reconnect_delay: float = 2.0,
        max_reconnects: int = 5,
        startup_timeout: float = 15.0,
        idle_timeout: float = 30.0,
    ) -> None:
        if not url.startswith(("rtsp://", "rtsps://")):
            raise ValueError("url must be an rtsp:// or rtsps:// URL")
        if fps <= 0:
            raise ValueError("fps must be > 0")
        if transport not in ("tcp", "udp"):
            raise ValueError("transport must be 'tcp' or 'udp'")
        self._url = url
        self._fps = fps
        self._transport = transport
        self._max_width = max_width
        self._reconnect_delay = reconnect_delay
        self._max_reconnects = max_reconnects
        self._startup_timeout = startup_timeout
        self._idle_timeout = idle_timeout
        self._proc: asyncio.subprocess.Process | None = None
        self._closed = False

    @property
    def fps(self) -> float:
        return self._fps

    def _command(self) -> list[str]:
        vf = f"fps={self._fps:g},{scale_filter(self._max_width)}"
        return image2pipe_command(
            self._url,
            vf=vf,
            input_options=("-rtsp_transport", self._transport),
        )

    async def _spawn(self) -> asyncio.subprocess.Process:
        try:
            return await asyncio.create_subprocess_exec(
                *self._command(),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise FFmpegError(
                "ffmpeg is required for RTSP sources (install FFmpeg)"
            ) from exc

    @staticmethod
    async def _terminate(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()

    async def close(self) -> None:
        """Stop the stream and terminate the FFmpeg subprocess."""
        self._closed = True
        proc, self._proc = self._proc, None
        if proc is not None:
            await self._terminate(proc)

    async def frames(self) -> AsyncIterator[SampledFrame]:
        """Yield ordered frames until closed or reconnects are exhausted.

        Any interruption (EOF, exit, startup stall, idle stall) counts as
        one failure; after ``max_reconnects`` reconnections the stream
        raises ``FFmpegError`` instead of retrying forever.
        """
        index = 0
        failures = 0
        while not self._closed:
            proc = await self._spawn()
            self._proc = proc
            if proc.stdout is None:  # spawn always requests PIPE
                raise FFmpegError("ffmpeg stdout unavailable")
            splitter = JpegSplitter()
            got_frame = False
            try:
                while not self._closed:
                    timeout = self._idle_timeout if got_frame else self._startup_timeout
                    try:
                        # asyncio.timeout (not wait_for): cancelling the
                        # session must interrupt this read immediately —
                        # wait_for's inner read task can race the cancel
                        # and stall stop() for the full timeout budget.
                        async with asyncio.timeout(timeout):
                            chunk = await proc.stdout.read(65536)
                    except TimeoutError:
                        break  # stalled stream → treated as a failure below
                    if not chunk:
                        break  # EOF / process exit
                    for jpeg in splitter.feed(chunk):
                        got_frame = True
                        yield SampledFrame(
                            index=index, ts=index / self._fps, data=jpeg
                        )
                        index += 1
            except (GeneratorExit, asyncio.CancelledError):
                await self._terminate(proc)
                if self._proc is proc:
                    self._proc = None
                raise
            # Connection wound down: closed by caller, EOF, or a stall.
            await self._terminate(proc)
            if self._proc is proc:
                self._proc = None
            if self._closed:
                return
            failures += 1
            if failures > self._max_reconnects:
                raise FFmpegError(
                    f"rtsp source failed after {self._max_reconnects} reconnects"
                )
            logger.warning(
                "rtsp stream interrupted (rc=%s), reconnecting %s/%s",
                proc.returncode,
                failures,
                self._max_reconnects,
            )
            await asyncio.sleep(self._reconnect_delay)
