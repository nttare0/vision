"""Sequential per-source detection session (roadmap step 4).

One session = one source = ONE detection pipeline instance (owned by
the caller), so ByteTracker receives frames strictly in order and track
ids stay stable for the whole session. The session stamps each
detection with the frame's timestamp and routes every frame through the
``on_frame`` hook, which is where callers persist frame references and
timestamps.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

from vision_contracts import Detection

from ..media.ffmpeg import SampledFrame

logger = logging.getLogger(__name__)

DetectFn = Callable[..., list[Detection]]  # detect(data, frame_id=...) — sync or async
OnFrameFn = Callable[
    [SampledFrame, list[Detection]], Awaitable[None] | None
]


@dataclass
class SessionSummary:
    """What a session processed — deterministic counts for tests and logs."""

    source_id: str
    frames: int = 0
    detections: int = 0
    stopped: str = "ended"  # "ended" (stream over) | "max_frames"
    frame_ids: list[str] = field(default_factory=list)


class SourceSession:
    """Feed frames from one source through one pipeline, strictly sequentially.

    ``detect`` is the caller's pipeline method (e.g.
    ``DetectionPipeline.detect``), bound to a pipeline instance that
    lives for this session. Frames are never processed concurrently:
    each frame's detection completes before the next frame starts, which
    is what keeps tracker state meaningful.
    """

    def __init__(
        self,
        *,
        source_id: str,
        detect: DetectFn,
        on_frame: OnFrameFn | None = None,
        frame_id_prefix: str | None = None,
    ) -> None:
        if not source_id:
            raise ValueError("source_id must not be empty")
        self._source_id = source_id
        self._detect = detect
        self._on_frame = on_frame
        self._prefix = frame_id_prefix or source_id

    async def run(
        self,
        frames: AsyncIterator[SampledFrame],
        *,
        max_frames: int | None = None,
    ) -> SessionSummary:
        """Process frames until the stream ends or ``max_frames`` is reached.

        Always closes the frame iterator, including on errors, so the
        caller's transport (e.g. an RTSP subprocess) never leaks.
        """
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be >= 1")
        summary = SessionSummary(source_id=self._source_id)
        try:
            while True:
                if max_frames is not None and summary.frames >= max_frames:
                    summary.stopped = "max_frames"
                    break
                try:
                    frame = await frames.__anext__()
                except StopAsyncIteration:
                    summary.stopped = "ended"
                    break
                frame_id = f"{self._prefix}:f{summary.frames:04d}"
                # Strictly sequential: one frame fully analyzed before
                # the next — ByteTracker depends on this ordering.
                if inspect.iscoroutinefunction(self._detect):
                    detections = await self._detect(frame.data, frame_id=frame_id)
                else:
                    detections = await asyncio.to_thread(
                        self._detect, frame.data, frame_id=frame_id
                    )
                for det in detections:
                    det.ts = frame.ts
                summary.frames += 1
                summary.detections += len(detections)
                summary.frame_ids.append(frame_id)
                if self._on_frame is not None:
                    outcome = self._on_frame(frame, detections)
                    if inspect.isawaitable(outcome):
                        await outcome
        finally:
            aclose = getattr(frames, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:  # noqa: BLE001 - closing must not mask the real error
                    logger.debug("frame iterator close failed", exc_info=True)
        return summary
