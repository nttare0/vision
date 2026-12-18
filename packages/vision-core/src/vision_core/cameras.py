"""Camera lifecycle manager: registry, sessions and health (blueprint V-03).

One asyncio task per running camera wraps ``RTSPSource`` (bounded
FFmpeg sampling with its own reconnect budget) in a ``SourceSession``
(strictly sequential frames — ByteTracker depends on that ordering).
The manager adds the outer loop the source cannot provide itself:

* **registry** — persisted configuration behind ``CameraRepository``
* **lifecycle** — explicit ``start`` / ``stop``, idempotent, plus a
  restart when a running camera's configuration changes
* **reconnect** — a failed session (reconnects exhausted, ffmpeg gone,
  stream ended) is retried after a delay while the camera is desired
* **health** — ``CameraStatus``: state, last frame, errors, counters
* **isolation** — ``detect_factory`` builds a *fresh* pipeline (and
  therefore a fresh tracker) per camera session, never shared state
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Protocol

from vision_contracts import CameraConfig, CameraState, CameraStatus

from .sources import RTSPSource, SourceSession
from .storage import CameraRepository

logger = logging.getLogger(__name__)

DetectFn = Callable[..., list]


class SupportsDetection(Protocol):
    """What ``detect_factory`` must return — a pipeline with ``detect``.

    ``vision_detect.DetectionPipeline`` satisfies it structurally; the
    factory exists so every camera session gets its own instance (and
    therefore its own tracker).
    """

    def detect(self, data: bytes, *, frame_id: str) -> list: ...


DetectFactory = Callable[[], SupportsDetection]


class CameraNotFound(Exception):
    """No camera is registered under the given id."""

    def __init__(self, camera_id: str) -> None:
        super().__init__(f"camera not found: {camera_id}")
        self.camera_id = camera_id


class CameraDisabled(Exception):
    """The camera exists but is registered as disabled."""

    def __init__(self, camera_id: str) -> None:
        super().__init__(f"camera is disabled: {camera_id}")
        self.camera_id = camera_id


def _no_detect(data: bytes, *, frame_id: str) -> list:
    """Health-only mode: frames are counted, nothing is inferred."""
    return []


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CameraManager:
    """Runs and observes sessions for the registered cameras."""

    def __init__(
        self,
        repo: CameraRepository,
        *,
        detect_factory: DetectFactory | None = None,
        reconnect_delay: float = 2.0,
        source_kwargs: dict | None = None,
    ) -> None:
        self._repo = repo
        self._detect_factory = detect_factory
        self._reconnect_delay = reconnect_delay
        self._source_kwargs = source_kwargs or {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._status: dict[str, CameraStatus] = {}
        self._desired: set[str] = set()

    # ------------------------------------------------------------------ #
    # Registry
    # ------------------------------------------------------------------ #
    async def register(self, config: CameraConfig) -> CameraStatus:
        """Create or update a camera.

        A running camera is restarted when its configuration changes
        (new url/fps/transport take effect immediately) and stopped when
        it is disabled. Registering never starts a stopped camera —
        lifecycle stays explicit.
        """
        existing = await self._repo.get(config.camera_id)
        was_running = self._is_running(config.camera_id)
        await self._repo.upsert(config)
        if was_running and (existing != config or not config.enabled):
            await self._stop_task(config.camera_id)
            if config.enabled and existing != config:
                return await self.start(config.camera_id)
        return await self._require_status(config.camera_id)

    async def remove(self, camera_id: str) -> bool:
        """Stop any session and drop the registry row."""
        await self._stop_task(camera_id)
        self._status.pop(camera_id, None)
        return await self._repo.delete(camera_id)

    async def get(self, camera_id: str) -> tuple[CameraConfig, CameraStatus] | None:
        config = await self._repo.get(camera_id)
        if config is None:
            return None
        return config, await self._require_status(camera_id)

    async def list(self) -> list[tuple[CameraConfig, CameraStatus]]:
        configs = await self._repo.list()
        return [(c, await self._require_status(c.camera_id)) for c in configs]

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    async def start(self, camera_id: str) -> CameraStatus:
        """Spawn the session task (idempotent when already running)."""
        config = await self._repo.get(camera_id)
        if config is None:
            raise CameraNotFound(camera_id)
        if not config.enabled:
            raise CameraDisabled(camera_id)
        if self._is_running(camera_id):
            return self._status[camera_id]
        st = CameraStatus(camera_id=camera_id, state=CameraState.STARTING)
        self._status[camera_id] = st
        self._desired.add(camera_id)
        self._tasks[camera_id] = asyncio.create_task(self._run(camera_id, st))
        return st

    async def stop(self, camera_id: str) -> CameraStatus:
        """Cancel the session task (idempotent)."""
        config = await self._repo.get(camera_id)
        if config is None:
            raise CameraNotFound(camera_id)
        await self._stop_task(camera_id)
        st = self._status.get(camera_id)
        if st is not None:
            st.state = (
                CameraState.DISABLED if not config.enabled else CameraState.STOPPED
            )
        return await self._require_status(camera_id)

    async def stop_all(self) -> None:
        """Shut every session down — app lifespan / process exit."""
        self._desired.clear()
        tasks = [t for t in self._tasks.values() if not t.done()]
        self._tasks.clear()
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001 - shutdown is best-effort
                logger.debug("camera task ended with error", exc_info=True)
        for st in self._status.values():
            if st.state in (
                CameraState.STARTING,
                CameraState.RUNNING,
                CameraState.ERROR,
            ):
                st.state = CameraState.STOPPED

    # ------------------------------------------------------------------ #
    # Health
    # ------------------------------------------------------------------ #
    async def status(self, camera_id: str) -> CameraStatus | None:
        found = await self.get(camera_id)
        return found[1] if found is not None else None

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _is_running(self, camera_id: str) -> bool:
        task = self._tasks.get(camera_id)
        return task is not None and not task.done()

    async def _stop_task(self, camera_id: str) -> None:
        self._desired.discard(camera_id)
        task = self._tasks.pop(camera_id, None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001 - the run task logs its own failures
                logger.debug("camera task ended with error", exc_info=True)

    async def _require_status(self, camera_id: str) -> CameraStatus:
        config = await self._repo.get(camera_id)
        if config is None:
            raise CameraNotFound(camera_id)
        if not config.enabled:
            return CameraStatus(camera_id=camera_id, state=CameraState.DISABLED)
        st = self._status.get(camera_id)
        if st is None:
            st = CameraStatus(camera_id=camera_id, state=CameraState.STOPPED)
            self._status[camera_id] = st
        return st

    def _on_frame(self, st: CameraStatus):
        def hook(frame, detections) -> None:
            if st.state is CameraState.STARTING:
                st.state = CameraState.RUNNING  # first frame = alive
            st.last_frame_at = _utcnow()
            st.frames_processed += 1
            st.detections_total += len(detections)

        return hook

    async def _run(self, camera_id: str, st: CameraStatus) -> None:
        try:
            while True:
                if camera_id not in self._desired:
                    st.state = CameraState.STOPPED
                    return
                config = await self._repo.get(camera_id)
                if config is None:
                    st.state = CameraState.STOPPED
                    return
                if not config.enabled:
                    st.state = CameraState.DISABLED
                    return
                st.state = CameraState.STARTING
                st.started_at = _utcnow()
                st.last_error = None
                source = RTSPSource(
                    config.url,
                    fps=config.fps,
                    transport=config.transport,
                    **self._source_kwargs,
                )
                detect = (
                    self._detect_factory().detect
                    if self._detect_factory is not None
                    else _no_detect
                )
                session = SourceSession(
                    source_id=camera_id, detect=detect, on_frame=self._on_frame(st)
                )
                error: str | None = None
                try:
                    await session.run(source.frames())
                    error = "stream ended unexpectedly"
                except asyncio.CancelledError:
                    st.state = CameraState.STOPPED
                    raise
                except Exception as exc:  # noqa: BLE001 - becomes health state
                    error = str(exc) or type(exc).__name__
                finally:
                    await source.close()
                if camera_id not in self._desired:
                    st.state = CameraState.STOPPED
                    return
                st.state = CameraState.ERROR
                st.last_error = error
                st.restarts += 1
                logger.warning(
                    "camera %s session failed (%s) — restart %s in %.1fs",
                    camera_id,
                    error,
                    st.restarts,
                    self._reconnect_delay,
                )
                await asyncio.sleep(self._reconnect_delay)
        finally:
            if st.state in (CameraState.STARTING, CameraState.RUNNING):
                st.state = CameraState.STOPPED
            self._tasks.pop(camera_id, None)
            self._desired.discard(camera_id)
