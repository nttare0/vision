"""Tests for the analysis worker: submit, claim, execute, persist, retry."""

import io
import sys
from datetime import timedelta, timezone
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(CONTRACTS_SRC), str(CORE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_contracts import (  # noqa: E402
    AnalysisRequest,
    AnalysisResult,
    JobStatus,
    Provenance,
)
from vision_core import AnalysisWorker, VisionEngine  # noqa: E402
from vision_core.providers import (  # noqa: E402
    AuthenticationError,
    MockProvider,
    ProviderRouter,
    ServerError,
)
from vision_core.storage import (  # noqa: E402
    LocalMediaStorage,
    SqliteEventRepository,
    SqliteJobStore,
)
from vision_core.worker import (  # noqa: E402
    error_category,
    event_from_result,
    retry_delay_seconds,
)

UTC = timezone.utc


def _png_bytes(color=(255, 0, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (20, 10), color).save(buf, format="PNG")
    return buf.getvalue()


def _request(**overrides) -> AnalysisRequest:
    base = dict(
        source_id="camera-front",
        task="describe_media",
        prompt="What is happening?",
        media=[],
    )
    base.update(overrides)
    return AnalysisRequest(**base)


def _worker(tmp_path, mock: MockProvider, **kwargs) -> AnalysisWorker:
    engine = VisionEngine(ProviderRouter(mock), default_model="mock-model")
    return AnalysisWorker(
        engine=engine,
        jobs=SqliteJobStore(tmp_path / "jobs.db"),
        events=SqliteEventRepository(tmp_path / "events.db"),
        **kwargs,
    )


class TestSubmit:
    async def test_submit_stores_payload(self, tmp_path):
        worker = _worker(tmp_path, MockProvider())
        request = _request(media=["asset://frames/a.png"])
        job = await worker.submit(request)
        assert job.status is JobStatus.QUEUED
        assert job.idempotency_key == request.request_id
        assert job.payload["prompt"] == "What is happening?"
        assert job.payload["media"] == ["asset://frames/a.png"]
        assert job.payload["source_id"] == "camera-front"

    async def test_submit_idempotent(self, tmp_path):
        worker = _worker(tmp_path, MockProvider())
        request = _request()
        first = await worker.submit(request, idempotency_key="api-key-1")
        second = await worker.submit(request, idempotency_key="api-key-1")
        assert second.job_id == first.job_id
        assert len(await worker._jobs.list()) == 1


class TestExecution:
    async def test_run_once_success_chain(self, tmp_path):
        mock = MockProvider(text="a red car in the driveway")
        worker = _worker(tmp_path, mock)
        request = _request()
        job = await worker.submit(request)

        done = await worker.run_once()
        assert done is not None
        assert done.job_id == job.job_id
        assert done.status is JobStatus.SUCCEEDED
        assert done.attempts == 1
        assert done.error_category is None
        # the job links to the event it produced (API result contract)
        assert done.event_id == request.request_id
        assert len(mock.calls) == 1

        event = await worker._events.get(request.request_id)
        assert event is not None
        assert event.summary == "a red car in the driveway"
        assert event.source_id == "camera-front"
        assert event.event_type == "describe_media"
        assert event.event_id == request.request_id
        assert event.provenance.model_provider == "mock"
        assert event.provenance.model_name == "mock-model"

    async def test_run_once_empty_queue(self, tmp_path):
        worker = _worker(tmp_path, MockProvider())
        assert await worker.run_once() is None

    async def test_media_loaded_into_parts(self, tmp_path):
        storage = LocalMediaStorage(tmp_path / "media")
        uri = LocalMediaStorage.new_uri()
        await storage.put(uri, _png_bytes())
        mock = MockProvider()
        worker = _worker(tmp_path, mock, media=storage)
        await worker.submit(_request(media=[uri]))
        await worker.run_once()

        parts = mock.calls[0].parts
        assert [p.type for p in parts] == ["text", "image"]
        assert parts[0].text == "What is happening?"
        assert parts[1].mime_type == "image/png"

    async def test_drain_processes_all_jobs(self, tmp_path):
        mock = MockProvider()
        worker = _worker(tmp_path, mock)
        await worker.submit(_request())
        await worker.submit(_request())
        done = await worker.drain()
        assert len(done) == 2
        assert all(j.status is JobStatus.SUCCEEDED for j in done)
        assert await worker.run_once() is None


class TestRetryPolicy:
    async def test_retryable_error_requeues_until_dead_letter(self, tmp_path):
        mock = MockProvider(error=ServerError("provider exploded", provider="mock"))
        worker = _worker(tmp_path, mock, max_attempts=3)
        await worker.submit(_request())

        first = await worker.run_once()
        assert first.status is JobStatus.QUEUED
        assert first.attempts == 1
        assert first.error_category == "server"

        second = await worker.run_once()
        assert second.status is JobStatus.QUEUED
        assert second.attempts == 2

        third = await worker.run_once()
        assert third.status is JobStatus.FAILED  # dead-letter after max attempts
        assert third.attempts == 3
        assert third.error_category == "server"
        assert await worker.run_once() is None  # nothing claimable

    async def test_non_retryable_error_fails_immediately(self, tmp_path):
        mock = MockProvider(
            error=AuthenticationError("bad key", provider="mock")
        )
        worker = _worker(tmp_path, mock, max_attempts=5)
        await worker.submit(_request())
        done = await worker.run_once()
        assert done.status is JobStatus.FAILED
        assert done.attempts == 1
        assert done.error_category == "authentication"
        assert len(mock.calls) == 1  # never retried

    async def test_invalid_media_fails_without_retry(self, tmp_path):
        storage = LocalMediaStorage(tmp_path / "media")
        uri = LocalMediaStorage.new_uri()
        await storage.put(uri, b"definitely not an image")
        worker = _worker(tmp_path, MockProvider(), media=storage)
        await worker.submit(_request(media=[uri]))
        done = await worker.run_once()
        assert done.status is JobStatus.FAILED
        assert done.error_category == "invalid_request"
        assert done.attempts == 1

    async def test_missing_media_storage_fails_cleanly(self, tmp_path):
        worker = _worker(tmp_path, MockProvider())  # no media configured
        await worker.submit(_request(media=["asset://frames/x.png"]))
        done = await worker.run_once()
        assert done.status is JobStatus.FAILED
        assert done.error_category == "invalid_request"

    async def test_unexpected_error_is_retried_then_dead_lettered(self, tmp_path):
        def boom(_request):
            raise RuntimeError("clock skew")

        mock = MockProvider(on_call=boom)
        worker = _worker(tmp_path, mock, max_attempts=2)
        await worker.submit(_request())
        first = await worker.run_once()
        assert first.status is JobStatus.QUEUED  # router normalized it to retryable
        final = await worker.run_once()
        assert final.status is JobStatus.FAILED
        assert final.error_category == "server"


class TestIdempotencyAndRecovery:
    async def test_replay_does_not_duplicate_job_or_event(self, tmp_path):
        mock = MockProvider(text="person at door")
        worker = _worker(tmp_path, mock)
        request = _request()
        await worker.submit(request, idempotency_key="webhook-42")
        await worker.run_once()

        # Replay the same submission: same terminal job, queue stays empty.
        replayed = await worker.submit(request, idempotency_key="webhook-42")
        assert replayed.status is JobStatus.SUCCEEDED
        assert await worker.run_once() is None

        # Re-persisting the same event overwrites rather than duplicates.
        original = await worker._events.get(request.request_id)
        await worker._events.add(original)
        assert len(await worker._events.list()) == 1
        assert len(mock.calls) == 1  # engine ran exactly once

    async def test_requeue_stale_recovers_crashed_claim(self, tmp_path):
        worker = _worker(tmp_path, MockProvider())
        await worker.submit(_request())
        claimed = await worker._jobs.claim_next()
        assert claimed.status is JobStatus.RUNNING

        import datetime as dt

        future = dt.datetime.now(UTC) + timedelta(seconds=30)
        assert await worker._jobs.requeue_stale(future) == 1
        recovered = await worker._jobs.get(claimed.job_id)
        assert recovered.status is JobStatus.QUEUED
        assert recovered.attempts == 1  # attempt already counted

        # And the job still completes normally afterwards.
        done = await worker.run_once()
        assert done.status is JobStatus.SUCCEEDED
        assert done.attempts == 2

    async def test_event_id_is_deterministic_per_request(self, tmp_path):
        _worker(tmp_path, MockProvider())  # side effects only
        request = _request()
        result = AnalysisResult(
            request_id=request.request_id,
            task=request.task,
            text="x",
            provenance=Provenance(pipeline_version="vision-core/0.1.0"),
        )
        first = event_from_result(request, result)
        second = event_from_result(request, result)
        assert first.event_id == request.request_id
        assert second.event_id == first.event_id


class TestRetryDelay:
    def test_exponential_growth_and_cap(self):
        assert retry_delay_seconds(1, base=1.0, jitter=0.0) == 1.0
        assert retry_delay_seconds(2, base=1.0, jitter=0.0) == 2.0
        assert retry_delay_seconds(3, base=1.0, jitter=0.0) == 4.0
        assert retry_delay_seconds(10, base=1.0, cap=30.0, jitter=0.0) == 30.0

    def test_jitter_bounds(self):
        low = retry_delay_seconds(3, jitter=0.5, rand=lambda: 0.0)
        high = retry_delay_seconds(3, jitter=0.5, rand=lambda: 1.0)
        assert low == pytest.approx(2.0)   # 4 * 0.5
        assert high == pytest.approx(6.0)  # 4 * 1.5

    def test_validation(self):
        with pytest.raises(ValueError):
            retry_delay_seconds(0)
        with pytest.raises(ValueError):
            retry_delay_seconds(1, jitter=2.0)


class TestErrorCategory:
    def test_vocabulary(self):
        assert error_category(ServerError("x")) == "server"
        assert error_category(AuthenticationError("x")) == "authentication"
        assert error_category(RuntimeError("x")) == "internal"
        assert error_category(ValueError("x")) == "invalid_request"


class TestCrashRecoveryAndBackoff:
    async def test_recover_stale_dead_letters_exhausted_jobs(self, tmp_path):

        from vision_contracts import AnalysisJob

        store = SqliteJobStore(tmp_path / "jobs.db")
        events = SqliteEventRepository(tmp_path / "events.db")
        engine = VisionEngine(ProviderRouter(MockProvider()), default_model="m")
        worker = AnalysisWorker(
            engine=engine, jobs=store, events=events, max_attempts=3
        )
        tired = AnalysisJob(source_id="s", task="t", attempts=2)
        fresh = AnalysisJob(source_id="s", task="t")
        await store.submit(tired)
        await store.submit(fresh)
        while await store.claim_next() is not None:
            pass  # both RUNNING: attempts now 3 (exhausted) and 1

        recovered = await worker.recover_stale(stale_after=-60.0)
        assert recovered == 2
        tired_now = await store.get(tired.job_id)
        fresh_now = await store.get(fresh.job_id)
        assert tired_now.status is JobStatus.FAILED
        assert tired_now.error_category == "crashed"
        assert fresh_now.status is JobStatus.QUEUED  # will run again

    async def test_retryable_failure_waits_before_requeue(
        self, tmp_path, monkeypatch
    ):
        from types import SimpleNamespace

        import vision_core.worker as worker_module

        sleeps: list[float] = []

        async def _fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        # Replace only the worker module's asyncio reference — the backoff
        # sleep must run before the job returns to the queue.
        monkeypatch.setattr(worker_module, "asyncio", SimpleNamespace(sleep=_fake_sleep))

        mock = MockProvider(error=ServerError("provider down", provider="mock"))
        worker = _worker(tmp_path, mock, max_attempts=2)
        await worker.submit(_request())
        first = await worker.run_once()
        assert first.status is JobStatus.QUEUED
        assert len(sleeps) == 1
        assert 0.9 <= sleeps[0] <= 1.1  # attempt 1: base 1.0 ±10% jitter


# --------------------------------------------------------------------------- #
# ONNX detection path (vision-detect): local inference, no provider call
# --------------------------------------------------------------------------- #
class TestDetectPath:
    def _pipeline(self, *, tracked: bool = True):
        try:
            import onnxruntime  # noqa: F401
            import scipy  # noqa: F401
            from vision_detect import ByteTracker, DetectionPipeline, OnnxDetector
        except ImportError:
            pytest.skip("vision-detect dependencies not installed")
        return DetectionPipeline(
            OnnxDetector(
                REPO_ROOT / "tests" / "fixtures" / "toy_yolo.onnx",
                labels=["person", "car", "dog"],
            ),
            tracker=ByteTracker() if tracked else None,
        )

    async def test_detect_task_runs_locally_without_provider(self, tmp_path):
        from unittest.mock import AsyncMock


        media = LocalMediaStorage(tmp_path / "media")
        await media.put("asset://frames/f.png", _png_bytes())
        events = SqliteEventRepository(tmp_path / "events.db")
        engine = VisionEngine(
            ProviderRouter(MockProvider(text="should not run")), default_model="mock"
        )
        engine.analyze = AsyncMock(side_effect=AssertionError("VLM must not run"))
        worker = AnalysisWorker(
            engine=engine,
            jobs=SqliteJobStore(tmp_path / "jobs.db"),
            events=events,
            media=media,
            detector=self._pipeline(),
        )
        request = _request(task="detect", media=["asset://frames/f.png"], prompt="")
        submitted = await worker.submit(request)
        assert submitted is not None
        job = await worker.run_once()
        assert job is not None
        assert job.status is JobStatus.SUCCEEDED
        assert job.event_id is not None
        event = await events.get(job.event_id)
        assert event is not None
        assert event.event_type == "detect"
        assert event.summary.startswith("detected:")
        assert len(event.detections) == 4
        assert all(d.frame_id == request.request_id for d in event.detections)
        assert all(d.track_id is not None for d in event.detections)
        assert event.provenance.model_provider == "onnxruntime"
        assert event.provenance.detector == "onnx"
        # counts ride in metrics-ready data
        counts = event.summary
        assert "person ×1" in counts and "car ×2" in counts and "dog ×1" in counts
        engine.analyze.assert_not_awaited()
        # annotated frame stored alongside the original
        assert len(event.asset_refs) == 2
        annotated_ref = event.asset_refs[1]
        assert annotated_ref.startswith("asset://annotated/")
        rendered = await media.get(annotated_ref)
        import io as _io

        assert Image.open(_io.BytesIO(rendered)).size == (20, 10)

    async def test_image_jobs_run_stateless_without_tracker_state(self, tmp_path):
        """V-02 (gap M4): independent image jobs share no tracker state.

        The shipped wiring gives the worker a tracker-less base pipeline;
        a track id on a single-frame job could only ever be state inherited
        from an earlier job, so it must never appear.
        """
        from unittest.mock import AsyncMock

        media = LocalMediaStorage(tmp_path / "media")
        await media.put("asset://frames/f.png", _png_bytes())
        events = SqliteEventRepository(tmp_path / "events.db")
        engine = VisionEngine(
            ProviderRouter(MockProvider(text="should not run")), default_model="mock"
        )
        engine.analyze = AsyncMock(side_effect=AssertionError("VLM must not run"))
        worker = AnalysisWorker(
            engine=engine,
            jobs=SqliteJobStore(tmp_path / "jobs.db"),
            events=events,
            media=media,
            detector=self._pipeline(tracked=False),
        )
        for _ in range(2):  # two sequential jobs through the same worker
            await worker.submit(
                _request(task="detect", media=["asset://frames/f.png"], prompt="")
            )
            job = await worker.run_once()
            assert job is not None
            assert job.status is JobStatus.SUCCEEDED
            event = await events.get(job.event_id)
            assert event is not None
            assert event.detections
            assert all(d.track_id is None for d in event.detections)
        engine.analyze.assert_not_awaited()

    async def test_detect_without_detector_falls_back_to_vlm(self, tmp_path):
        events = SqliteEventRepository(tmp_path / "events.db")
        worker = AnalysisWorker(
            engine=VisionEngine(
                ProviderRouter(MockProvider(text="a person waving")),
                default_model="mock",
            ),
            jobs=SqliteJobStore(tmp_path / "jobs.db"),
            events=events,
            # no detector → the provider path handles any task, as before
        )
        await worker.submit(_request(task="detect", media=[], prompt="detect please"))
        job = await worker.run_once()
        assert job is not None
        assert job.status is JobStatus.SUCCEEDED
        event = await events.get(job.event_id)
        assert event is not None
        assert event.summary == "a person waving"
        assert event.detections == []

    async def test_detect_without_media_fails_cleanly(self, tmp_path):
        events = SqliteEventRepository(tmp_path / "events.db")
        worker = AnalysisWorker(
            engine=VisionEngine(
                ProviderRouter(MockProvider(text="x")), default_model="mock"
            ),
            jobs=SqliteJobStore(tmp_path / "jobs.db"),
            events=events,
            media=LocalMediaStorage(tmp_path / "media"),
            detector=self._pipeline(),
        )
        await worker.submit(_request(task="detect", media=[], prompt=""))
        job = await worker.run_once()
        assert job is not None
        assert job.status is JobStatus.FAILED
        # ValueError → invalid_request, no retry burn for a malformed request
        assert job.error_category == "invalid_request"

    def test_event_from_result_carries_detections(self):
        from vision_contracts import BoundingBox, Detection

        det = Detection(
            frame_id="r1",
            label="person",
            confidence=0.9,
            bbox=BoundingBox(x=0.1, y=0.1, width=0.2, height=0.2),
        )
        result = AnalysisResult(
            request_id="r1",
            task="detect",
            text="detected: person ×1",
            detections=[det],
            provenance=Provenance(
                pipeline_version="vision-detect/0.1.0",
                detector="onnx",
                model_provider="onnxruntime",
                model_name="toy_yolo.onnx",
            ),
        )
        event = event_from_result(_request(task="detect", media=["asset://x"]), result)
        assert event.detections == [det]
        assert event.asset_refs == ["asset://x"]

    def test_event_from_result_maps_counts_to_metrics(self):
        result = AnalysisResult(
            request_id="r1",
            task="detect",
            text="detected: person ×2, car ×1",
            data={"counts": {"person": 2, "car": 1}},
            provenance=Provenance(pipeline_version="vision-detect/0.1.0"),
        )
        event = event_from_result(_request(task="detect", media=["asset://x"]), result)
        assert event.metrics == {"count.person": 2, "count.car": 1}

    def test_event_from_result_keeps_non_numeric_data_out_of_metrics(self):
        result = AnalysisResult(
            request_id="r1",
            task="detect",
            data={
                "counts": {"dog": 1, "flagged": True, "label": "high"},
                "note": "provider prose",
                "scores": {"a": 0.5},
            },
            provenance=Provenance(pipeline_version="vision-detect/0.1.0"),
        )
        event = event_from_result(_request(task="detect"), result)
        # only str→number count entries survive; bools, strings and
        # nested provider payloads stay out of metrics
        assert event.metrics == {"count.dog": 1}

    def test_event_from_result_without_counts_has_empty_metrics(self):
        no_data = AnalysisResult(
            request_id="r1",
            task="describe_media",
            provenance=Provenance(pipeline_version="test/1.0"),
        )
        empty = AnalysisResult(
            request_id="r1",
            task="detect",
            data={"counts": {}},
            provenance=Provenance(pipeline_version="vision-detect/0.1.0"),
        )
        assert event_from_result(_request(), no_data).metrics == {}
        assert event_from_result(_request(task="detect"), empty).metrics == {}


def test_error_category_maps_every_exception_class():
    from vision_core.media import MediaError
    from vision_core.providers.errors import (
        AuthenticationError,
        InvalidResponseError,
        ProviderError,
        ProviderTimeoutError,
        RateLimitError,
        ServerError,
        UnsupportedFeatureError,
    )

    cases = [
        (AuthenticationError("x"), "authentication"),
        (RateLimitError("x"), "rate_limit"),
        (ProviderTimeoutError("x"), "timeout"),
        (ServerError("x"), "server"),
        (InvalidResponseError("x"), "invalid_response"),
        (UnsupportedFeatureError("x"), "unsupported"),
        (MediaError("x"), "invalid_request"),
        (ValueError("x"), "invalid_request"),
        (KeyError("k"), "invalid_request"),
        (TypeError("t"), "invalid_request"),
        (ProviderError("x"), "provider"),
        (RuntimeError("x"), "internal"),
    ]
    for exc, expected in cases:
        assert error_category(exc) == expected, type(exc).__name__


def _mp4_bytes() -> bytes:
    """Minimal ISO-BMFF magic — enough for sniff_media; content is fake."""
    return b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64


class TestVideoDetectPath:
    """Video jobs: bounded FFmpeg sampling, ordered frames, session state
    (roadmap step 4). Uses the fake ffmpeg from tests/fake_ffmpeg.py."""

    def _pipeline(self):
        try:
            import onnxruntime  # noqa: F401
            import scipy  # noqa: F401
            from vision_detect import ByteTracker, DetectionPipeline, OnnxDetector
        except ImportError:
            pytest.skip("vision-detect dependencies not installed")
        return DetectionPipeline(
            OnnxDetector(
                REPO_ROOT / "tests" / "fixtures" / "toy_yolo.onnx",
                labels=["person", "car", "dog"],
            ),
            tracker=ByteTracker(),
        )

    def _video_worker(self, tmp_path, *, with_factory: bool = True):
        from unittest.mock import AsyncMock

        engine = VisionEngine(
            ProviderRouter(MockProvider(text="should not run")), default_model="mock"
        )
        engine.analyze = AsyncMock(side_effect=AssertionError("VLM must not run"))
        events = SqliteEventRepository(tmp_path / "events.db")
        media = LocalMediaStorage(tmp_path / "media")
        worker = AnalysisWorker(
            engine=engine,
            jobs=SqliteJobStore(tmp_path / "jobs.db"),
            events=events,
            media=media,
            detector=self._pipeline(),
            detector_factory=(lambda: self._pipeline()) if with_factory else None,
        )
        return worker, events, media, engine

    async def _submit_and_run(self, worker, media, ref: str, task: str = "detect"):
        await media.put(ref, _mp4_bytes())
        await worker.submit(_request(task=task, media=[ref], prompt=""))
        return await worker.run_once()

    async def test_video_job_orders_frames_timestamps_and_tracks(
        self, tmp_path, monkeypatch
    ):
        from fake_ffmpeg import install_fake_ffmpeg, jpeg_bytes

        install_fake_ffmpeg(
            tmp_path, monkeypatch, jpeg=jpeg_bytes((640, 480), (10, 20, 30))
        )
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "3")
        worker, events, media, engine = self._video_worker(tmp_path)
        job = await self._submit_and_run(worker, media, "asset://uploads/clip.mp4")
        assert job is not None and job.status is JobStatus.SUCCEEDED
        event = await events.get(job.event_id)
        assert event is not None
        assert event.detections, "toy model must detect on the fixture frames"
        # Frame ids: namespaced per request, one group per sampled frame.
        rid = job.payload and job.payload.get("request_id")
        frame_ids = {d.frame_id for d in event.detections}
        assert frame_ids == {f"{rid}:f{i:04d}" for i in range(3)}
        # Timestamps: seconds from clip start, one value per frame group.
        ts_by_frame = {}
        for d in event.detections:
            ts_by_frame.setdefault(d.frame_id, set()).add(d.ts)
        assert ts_by_frame == {
            f"{rid}:f0000": {0.0},
            f"{rid}:f0001": {1.0},
            f"{rid}:f0002": {2.0},
        }
        # Track ids survive across frames (static scene → same objects).
        by_frame = {
            fid: [d.track_id for d in event.detections if d.frame_id == fid]
            for fid in frame_ids
        }
        first = by_frame[f"{rid}:f0000"]
        assert all(t is not None for t in first)
        for fid, ids in by_frame.items():
            assert ids == first, fid
        # Sampling metadata rides in result data.
        assert event.summary.startswith("detected:")
        engine.analyze.assert_not_awaited()
        # Annotated frame (the frame with most detections) stored too.
        annotated = [r for r in event.asset_refs if r.startswith("asset://annotated/")]
        assert len(annotated) == 1

    async def test_video_job_gets_a_fresh_tracker_per_job(self, tmp_path, monkeypatch):
        from fake_ffmpeg import install_fake_ffmpeg, jpeg_bytes

        install_fake_ffmpeg(
            tmp_path, monkeypatch, jpeg=jpeg_bytes((640, 480), (10, 20, 30))
        )
        monkeypatch.setenv("FAKE_FFMPEG_FRAMES", "3")
        worker, events, media, _ = self._video_worker(tmp_path, with_factory=True)
        first = await self._submit_and_run(worker, media, "asset://uploads/a.mp4")
        second = await self._submit_and_run(worker, media, "asset://uploads/b.mp4")
        assert first is not None and first.status is JobStatus.SUCCEEDED
        assert second is not None and second.status is JobStatus.SUCCEEDED
        ev1 = await events.get(first.event_id)
        ev2 = await events.get(second.event_id)
        ids1 = {d.track_id for d in ev1.detections}
        ids2 = {d.track_id for d in ev2.detections}
        # A fresh session-scoped tracker restarts numbering: without the
        # factory the shared tracker would continue past job one's ids.
        assert min(int(i) for i in ids1 if i) == 1
        assert min(int(i) for i in ids2 if i) == 1

    async def test_video_job_without_ffmpeg_fails_without_retry(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("PATH", str(tmp_path))  # no ffmpeg anywhere
        worker, _, media, _ = self._video_worker(tmp_path)
        job = await self._submit_and_run(worker, media, "asset://uploads/clip.mp4")
        assert job is not None
        assert job.status is JobStatus.FAILED
        assert job.error_category == "invalid_request"  # FFmpegError ⊂ MediaError
        assert job.attempts == 1  # not retryable — no backoff loop

    async def test_vlm_path_rejects_video_asset(self, tmp_path):
        worker, _, media, engine = self._video_worker(tmp_path)
        await media.put("asset://uploads/clip.mp4", _mp4_bytes())
        await worker.submit(
            _request(task="describe_media", media=["asset://uploads/clip.mp4"])
        )
        job = await worker.run_once()
        assert job is not None
        assert job.status is JobStatus.FAILED
        assert job.error_category == "invalid_request"
        engine.analyze.assert_not_awaited()
