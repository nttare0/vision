"""Camera lifecycle manager: registry, sessions, health and events (V-03/V-04).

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
* **events** — detections are aggregated into time windows and emitted
  as canonical ``Event``s (deterministic id per camera+window, keyframe
  evidence in ``asset_refs``), persisted behind ``EventRepository``
"""

from __future__ import annotations

import builtins

import asyncio
import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

from vision_contracts import (
    AnalysisRequest,
    AnalysisResult,
    CameraConfig,
    CameraState,
    CameraStatus,
    Provenance,
)

from .sources import RTSPSource, SourceSession
from .rules import RuleEngine
from .storage import CameraRepository, EventRepository, MediaStorage, RuleRepository
from .worker import SupportsDetection, event_from_result

logger = logging.getLogger(__name__)

DetectFn = Callable[..., list]
DetectFactory = Callable[[], SupportsDetection]

_EVENT_TASK = "camera_observation"

# V-13: bounded sample of detections per window event. Per-label
# counts and metrics always include EVERY detection; only the
# detections list riding on the event is capped.
MAX_WINDOW_DETECTIONS = 200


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


def redact_url(url: str) -> str:
    """Strip connection secrets from a camera URL (V-12).

    Removes userinfo (``user:password@``) and any query/fragment —
    query strings on camera URLs are commonly signed tokens. Input
    that cannot be parsed is replaced outright so nothing unknown
    can leak; a URL with no secrets is returned unchanged.
    """
    try:
        parts = urlsplit(url)
        netloc = parts.netloc
        if "@" in netloc:
            netloc = netloc.rsplit("@", 1)[1]
        if netloc != parts.netloc or parts.query or parts.fragment:
            return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
        return url
    except Exception:  # noqa: BLE001 - never surface unparseable input
        return "<redacted>"


def redact_message(message: str, url: str) -> str:
    """Replace every occurrence of ``url`` in ``message`` with its
    redacted form (V-12) — subprocess/OSError text can echo the
    source URL verbatim."""
    if not url or url not in message:
        return message
    return message.replace(url, redact_url(url))


def _record_frame(st: CameraStatus, detections) -> None:
    """Health bookkeeping for every observed frame (V-03)."""
    if st.state is CameraState.STARTING:
        st.state = CameraState.RUNNING  # first frame = alive
    st.last_frame_at = _utcnow()
    st.frames_processed += 1
    st.detections_total += len(detections)


class _ObservationWindow:
    """Accumulates one wall-clock bucket of detections into one event.

    The event id is scoped to ``(bucket, session segment)`` —
    ``cam:{camera_id}:w{bucket}:s{segment}`` (V-13): a camera stopped
    and restarted inside the same bucket flushes two independent rows
    instead of the second overwriting the first, while a retry of the
    same segment upserts the same row (idempotent). The ``detections``
    list is a bounded sample (``MAX_WINDOW_DETECTIONS``); per-label
    counts, the summary and ``count.*`` metrics always reflect every
    detection, and a numeric ``truncated`` metric flags sampling.
    Empty windows emit nothing.
    """

    def __init__(
        self,
        *,
        camera_id: str,
        interval: float,
        events: EventRepository,
        media: MediaStorage | None,
        provenance: Provenance,
        status: CameraStatus,
        segment: str,
    ) -> None:
        self._camera_id = camera_id
        self._interval = interval
        self._events = events
        self._media = media
        self._provenance = provenance
        self._status = status
        self._segment = segment
        self._bucket: int | None = None
        self._detections: list = []
        self._counts: dict[str, int] = {}
        self._total = 0
        self._best_frame: bytes | None = None
        self._best_count = -1

    def _reset(self) -> None:
        self._bucket = None
        self._detections = []
        self._counts = {}
        self._total = 0
        self._best_frame = None
        self._best_count = -1

    async def observe(self, frame, detections) -> None:
        _record_frame(self._status, detections)
        bucket = int(time.time() // self._interval)
        if self._bucket is None:
            self._bucket = bucket
        elif bucket != self._bucket:
            await self.flush()
            self._bucket = bucket
        if detections:
            # totals first (never capped), then the bounded sample
            self._total += len(detections)
            for det in detections:
                self._counts[det.label] = self._counts.get(det.label, 0) + 1
            room = MAX_WINDOW_DETECTIONS - len(self._detections)
            if room > 0:
                self._detections.extend(detections[:room])
            if len(detections) > self._best_count:
                self._best_count = len(detections)
                self._best_frame = frame.data

    async def flush(self) -> None:
        """Emit the pending window; a no-detection window is dropped."""
        if self._bucket is None or not self._detections or self._events is None:
            self._reset()
            return
        bucket = self._bucket
        counts = dict(self._counts)  # true totals — never the sample
        summary = "detected: " + ", ".join(
            f"{label} ×{count}" for label, count in sorted(counts.items())
        )
        event_id = f"cam:{self._camera_id}:w{bucket}:s{self._segment}"
        extra_refs: list[str] = []
        if self._media is not None and self._best_frame is not None:
            # segment-scoped: a second session in the same bucket must
            # not overwrite the first session's evidence (V-13)
            ref = f"asset://cameras/{self._camera_id}/{bucket}-{self._segment}.jpg"
            try:
                await self._media.put(ref, self._best_frame)
                extra_refs.append(ref)
            except Exception:  # noqa: BLE001 - evidence is best-effort
                logger.warning("camera %s: keyframe store failed", self._camera_id)
        request = AnalysisRequest(
            request_id=event_id,
            source_id=self._camera_id,
            task=_EVENT_TASK,
            prompt="",
            media=[],
        )
        result = AnalysisResult(
            request_id=event_id,
            task=_EVENT_TASK,
            text=summary,
            data={
                "counts": counts,
                "metrics": {
                    "truncated": int(self._total > len(self._detections))
                },
            },
            detections=list(self._detections),
            provenance=self._provenance,
        )
        event = event_from_result(
            request, result, extra_asset_refs=extra_refs or None
        )
        await self._events.add(event)
        self._status.events_emitted += 1
        self._status.last_event_at = _utcnow()
        self._reset()


class CameraManager:
    """Runs and observes sessions for the registered cameras."""

    def __init__(
        self,
        repo: CameraRepository,
        *,
        detect_factory: DetectFactory | None = None,
        events: EventRepository | None = None,
        media: MediaStorage | None = None,
        event_interval: float = 60.0,
        reconnect_delay: float = 2.0,
        source_kwargs: dict | None = None,
        rule_repo: RuleRepository | None = None,
        restore_stagger_s: float = 0.5,
    ) -> None:
        self._repo = repo
        self._detect_factory = detect_factory
        self._events = events
        self._media = media
        # Rules (V-06): evaluated per frame when a rule repo and an
        # events repo are present; ``None`` disables the feature.
        self._rule_repo = rule_repo
        self._engines: dict[str, RuleEngine] = {}
        # ``events`` repo + positive interval enable emission; ``0``
        # (or a missing repo) turns the feature off entirely.
        self._event_interval = event_interval if events is not None else 0.0
        self._reconnect_delay = reconnect_delay
        self._source_kwargs = source_kwargs or {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._status: dict[str, CameraStatus] = {}
        self._desired: set[str] = set()
        # Desired-state recovery (V-15): background restore of
        # auto-start cameras, paced so a large fleet cannot cause a
        # reconnect storm.
        self._restore_stagger = restore_stagger_s
        self._restore_task: asyncio.Task | None = None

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
    # Rules (V-06)
    # ------------------------------------------------------------------ #

    @property
    def supports_rules(self) -> bool:
        """Whether this manager was built with a rule repository."""
        return self._rule_repo is not None

    @property
    def rule_repo(self) -> RuleRepository | None:
        """The rule repository this manager was built with, if any."""
        return self._rule_repo

    async def reload_rules(self, camera_id: str) -> None:
        """Apply the stored rule set to a running session, if any.

        Called by the rules API after every mutation so edits take
        effect immediately — no camera restart needed. A session that
        starts later loads the stored rules itself.
        """
        engine = self._engines.get(camera_id)
        if engine is None or self._rule_repo is None:
            return
        engine.load(await self._rule_repo.list(camera_id=camera_id))

    async def _build_engine(
        self, camera_id: str, provenance: Provenance, st: CameraStatus
    ) -> RuleEngine | None:
        """Create the per-session rule engine, if any rules exist."""
        if self._rule_repo is None or self._events is None:
            return None
        try:
            rules = await self._rule_repo.list(camera_id=camera_id)
        except Exception:  # noqa: BLE001 - rules are an optional layer
            logger.warning("camera %s: rule load failed", camera_id, exc_info=True)
            return None
        if not rules:
            return None
        engine = RuleEngine(
            camera_id=camera_id,
            rules=rules,
            events=self._events,
            provenance=provenance,
            media=self._media,
            status=st,
        )
        self._engines[camera_id] = engine
        return engine

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def schedule_restore(self) -> asyncio.Task:
        """Start ``restore_auto_started`` in the background (V-15).

        Called once from the app lifespan on startup; idempotent while
        a restore is still in flight. ``stop_all`` cancels it so a
        shutdown mid-restore stays orderly.
        """
        if self._restore_task is not None and not self._restore_task.done():
            return self._restore_task
        self._restore_task = asyncio.create_task(self.restore_auto_started())
        return self._restore_task

    async def restore_auto_started(self) -> builtins.list[str]:
        """Resume enabled ``auto_start`` cameras after a restart (V-15).

        Cameras are started one at a time with a stagger between
        spawns (``restore_stagger_s``) to avoid a reconnect storm; a
        row that fails to start is logged and skipped so one bad
        camera cannot abort the fleet restore. Returns the ids started
        by this call — already-running cameras are left alone, so a
        second call is a no-op.
        """
        configs = await self._repo.list()
        targets = [c for c in configs if c.enabled and c.auto_start]
        started: list[str] = []
        for index, config in enumerate(targets):
            if self._is_running(config.camera_id):
                continue
            try:
                await self.start(config.camera_id)
                started.append(config.camera_id)
            except Exception:  # noqa: BLE001 - one bad row must not abort the fleet
                logger.warning(
                    "auto-start restore failed for camera %s",
                    config.camera_id,
                    exc_info=True,
                )
            if self._restore_stagger > 0 and index < len(targets) - 1:
                await asyncio.sleep(self._restore_stagger)
        return started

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
        if self._restore_task is not None and not self._restore_task.done():
            self._restore_task.cancel()
            try:
                await self._restore_task
            except asyncio.CancelledError:
                pass
        self._restore_task = None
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
                # Fresh pipeline (and tracker) per session — never shared.
                pipeline = (
                    self._detect_factory()
                    if self._detect_factory is not None
                    else None
                )
                detect = pipeline.detect if pipeline is not None else _no_detect
                provenance = Provenance(
                    pipeline_version="vision-core/cameras/0.1.0",
                    detector="onnx" if pipeline is not None else None,
                    model_provider="onnxruntime" if pipeline is not None else None,
                    model_name=getattr(pipeline, "model_name", None),
                )
                window = (
                    _ObservationWindow(
                        camera_id=camera_id,
                        interval=self._event_interval,
                        events=self._events,
                        media=self._media,
                        provenance=provenance,
                        status=st,
                        # session identity: microsecond epoch of the
                        # session start (V-13 segment scoping)
                        segment=str(
                            int(
                                (st.started_at or _utcnow()).timestamp()
                                * 1_000_000
                            )
                        ),
                    )
                    if self._events is not None and self._event_interval > 0
                    else None
                )
                engine = await self._build_engine(camera_id, provenance, st)

                async def on_frame(
                    frame,
                    detections,
                    _window=window,
                    _engine=engine,
                    _st=st,
                ) -> None:
                    if _window is not None:
                        await _window.observe(frame, detections)
                    else:
                        _record_frame(_st, detections)
                    if _engine is not None:
                        await _engine.evaluate(frame, detections)

                session = SourceSession(
                    source_id=camera_id,
                    detect=detect,
                    on_frame=on_frame,
                )
                error: str | None = None
                try:
                    await session.run(source.frames())
                    error = "stream ended unexpectedly"
                except asyncio.CancelledError:
                    st.state = CameraState.STOPPED
                    raise
                except Exception as exc:  # noqa: BLE001 - becomes health state
                    # never let a URL-echoing error reach health/logs (V-12)
                    error = redact_message(
                        str(exc) or type(exc).__name__, config.url
                    )
                finally:
                    await source.close()
                    if window is not None:
                        # Persist the pending (possibly partial) window —
                        # stopping a camera must not drop its evidence.
                        try:
                            await window.flush()
                        except asyncio.CancelledError:
                            pass
                        except Exception:  # noqa: BLE001 - health, not crash
                            logger.warning(
                                "camera %s: final window flush failed",
                                camera_id,
                                exc_info=True,
                            )
                    self._engines.pop(camera_id, None)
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
