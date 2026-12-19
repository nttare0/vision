"""Tests for the composition root: env wiring, worker loop, deploy artifacts."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
API_SRC = REPO_ROOT / "packages" / "vision-api" / "src"
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
DETECT_SRC = REPO_ROOT / "packages" / "vision-detect" / "src"
for p in (str(API_SRC), str(CONTRACTS_SRC), str(CORE_SRC), str(DETECT_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_api.runtime import (  # noqa: E402
    build_app_from_env,
    build_worker_from_env,
    worker_loop,
)
from vision_contracts import AnalysisJob, JobStatus  # noqa: E402
from vision_core import AnalysisWorker  # noqa: E402
from vision_core.storage import LocalMediaStorage  # noqa: E402

TOKEN = "runtime-token"


def _env(tmp_path, **overrides) -> dict:
    env = {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",  # disabled unless a test opts in
    }
    env.update(overrides)
    return env


class TestBuildAppFromEnv:
    def test_requires_token(self, tmp_path):
        with pytest.raises(ValueError, match="VISION_API_TOKEN"):
            build_app_from_env({"VISION_DATA_DIR": str(tmp_path)})

    def test_wires_full_stack(self, tmp_path):
        app = build_app_from_env(_env(tmp_path))
        paths = {getattr(r, "path", None) for r in app.routes}
        assert "/api/v1/health" in paths
        assert "/api/v1/analysis-jobs" in paths
        assert "/api/v1/audit" in paths
        # data directory materialized with all three stores + media root
        data = tmp_path / "data"
        assert (data / "jobs.db").exists()
        assert (data / "events.db").exists()
        assert (data / "audit.db").exists()
        assert (data / "media").is_dir()

    def test_unknown_provider_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="VISION_PROVIDER"):
            build_app_from_env(_env(tmp_path, VISION_PROVIDER="nope"))

    @pytest.mark.parametrize("provider", ["mock", "openai", "anthropic"])
    def test_provider_selection(self, tmp_path, provider):
        overrides = {"VISION_PROVIDER": provider}
        if provider != "mock":
            overrides["VISION_API_KEY"] = "test-key"
        app = build_app_from_env(_env(tmp_path, **overrides))
        _ = app.state  # app built; provider validated during construction
        assert app.title == "Vision Platform API"

    def test_rate_limit_env_enables_limiter(self, tmp_path):
        app = build_app_from_env(_env(tmp_path, VISION_RATE_LIMIT="5"))
        # middleware registered → user middleware stack non-empty
        assert app.user_middleware


class TestBuildWorkerFromEnv:
    def test_builds_worker_with_media_storage(self, tmp_path):
        worker = build_worker_from_env(_env(tmp_path))
        assert isinstance(worker, AnalysisWorker)
        assert isinstance(worker._media, LocalMediaStorage)

    def test_worker_uses_shared_data_dir(self, tmp_path):
        env = _env(tmp_path)
        build_app_from_env(env)  # creates stores
        worker = build_worker_from_env(env)  # same directory — no conflict
        assert worker is not None

    def test_image_base_pipeline_is_trackerless_and_factory_is_fresh(
        self, tmp_path, monkeypatch
    ):
        """V-02 (gap M4): image jobs share a tracker-less base pipeline.

        The shared base that serves image jobs must carry no ByteTracker
        (nothing to inherit across independent jobs), while the video
        factory yields a fresh tracked pipeline on every call.
        """
        from types import SimpleNamespace

        from vision_api import runtime

        fake = SimpleNamespace(detector=object(), model_name="toy")
        monkeypatch.setattr(runtime, "_build_detector", lambda env: fake)
        worker = build_worker_from_env(_env(tmp_path))
        # Shared base (image path): stateless by construction.
        assert worker._detector.tracker is None
        # Video factory: fresh tracker per call, never shared.
        first = worker._detector_factory()
        second = worker._detector_factory()
        assert first.tracker is not None
        assert second.tracker is not None
        assert first.tracker is not second.tracker


class TestWorkerLoop:
    async def test_processes_queued_jobs_then_stops(self, tmp_path):
        worker = build_worker_from_env(_env(tmp_path))
        for i in range(2):
            await worker._jobs.submit(
                AnalysisJob(source_id="s", task="t", payload={
                    "request_id": f"r{i}",
                    "source_id": "s",
                    "task": "t",
                    "prompt": "p",
                })
            )
        processed = await worker_loop(worker, max_iterations=5, poll_interval=0.01)
        assert processed == 2
        assert await worker._jobs.count(JobStatus.QUEUED) == 0  # all executed
        assert await worker._jobs.count(JobStatus.SUCCEEDED) == 2
        assert len(await worker._events.list()) == 2

    async def test_stop_event_halts_loop(self, tmp_path):
        import asyncio

        worker = build_worker_from_env(_env(tmp_path))
        stop = asyncio.Event()
        stop.set()
        processed = await worker_loop(worker, stop=stop, poll_interval=0.01)
        assert processed == 0

    async def test_idle_iterations_do_not_block(self, tmp_path):
        worker = build_worker_from_env(_env(tmp_path))
        processed = await worker_loop(
            worker, max_iterations=3, poll_interval=0.001
        )
        assert processed == 0  # nothing queued, loop still terminates


class TestDeployArtifacts:
    def test_compose_file_parses_with_both_roles(self):
        import yaml

        with open(REPO_ROOT / "deploy" / "docker-compose.local.yml") as fh:
            compose = yaml.safe_load(fh)
        services = compose["services"]
        assert {"api", "worker"} <= set(services)
        # both roles share the data volume and mount the read-only model
        # directory for the detection profile (V-11: API cameras infer too)
        for role in ("api", "worker"):
            assert services[role]["volumes"][0] == "vision-data:/data"
            assert any("/models" in v for v in services[role]["volumes"])
        assert services["api"]["ports"]
        assert "healthcheck" in services["api"]
        assert compose["volumes"]

    def test_compose_fails_fast_without_token(self):
        import yaml

        with open(REPO_ROOT / "deploy" / "docker-compose.local.yml") as fh:
            text = fh.read()
        assert "${VISION_API_TOKEN:?" in text  # required-variable guard
        yaml.safe_load(text)  # still valid YAML

    def test_dockerfile_runs_the_serve_role(self):
        dockerfile = (REPO_ROOT / "deploy" / "Dockerfile").read_text()
        assert 'CMD ["python", "-m", "vision_api", "serve"]' in dockerfile
        assert "VISION_DATA_DIR=/data" in dockerfile
        assert "--no-deps" in dockerfile  # local packages are not on PyPI

    def test_runtime_requirements_have_no_local_packages(self):
        requirements = (REPO_ROOT / "requirements-runtime.txt").read_text()
        for published in ("pydantic", "fastapi", "uvicorn", "httpx", "pillow", "numpy"):
            assert published in requirements
        for local in ("vision-contracts", "vision-core", "vision-api"):
            assert local not in requirements.split("# Local packages")[0]

    def test_operations_doc_covers_checklist(self):
        doc = (REPO_ROOT / "docs" / "operations.md").read_text().lower()
        for section in ("install", "upgrade", "backup", "troubleshoot", "health"):
            assert section in doc

    def test_dockerfile_defines_optional_detection_target(self):
        dockerfile = (REPO_ROOT / "deploy" / "Dockerfile").read_text()
        assert "AS runtime" in dockerfile
        assert "FROM runtime AS detect" in dockerfile
        assert "--target detect" in dockerfile  # usage is documented
        assert "./packages/vision-detect" in dockerfile
        # the default (last) stage is the api image, built ON the
        # detection profile so the API process can run camera inference
        assert "FROM detect AS api" in dockerfile
        assert dockerfile.rstrip().splitlines()[-1].startswith("CMD")

    def test_compose_worker_uses_detection_profile(self):
        import yaml

        with open(REPO_ROOT / "deploy" / "docker-compose.local.yml") as fh:
            compose = yaml.safe_load(fh)
        api = compose["services"]["api"]
        worker = compose["services"]["worker"]
        assert api["build"]["target"] == "api"
        assert worker["build"]["target"] == "detect"
        for var in (
            "VISION_DETECTION_MODEL",
            "VISION_DETECTION_LAYOUT",
            "VISION_DETECTION_LABELS",
            "VISION_DETECTION_INPUT_SIZE",
            "VISION_DETECTION_CONF",
        ):
            assert var in worker["environment"]
        assert any("/models" in v for v in worker["volumes"])

    def test_compose_api_uses_detection_profile(self):
        """V-11: the API service gets the detection env + model mount.

        CameraManager lives in the API process; without this wiring the
        documented stack runs cameras in health-only mode.
        """
        import yaml

        with open(REPO_ROOT / "deploy" / "docker-compose.local.yml") as fh:
            compose = yaml.safe_load(fh)
        api = compose["services"]["api"]
        assert api["build"]["target"] == "api"
        for var in (
            "VISION_DETECTION_MODEL",
            "VISION_DETECTION_LAYOUT",
            "VISION_DETECTION_LABELS",
            "VISION_DETECTION_INPUT_SIZE",
            "VISION_DETECTION_CONF",
        ):
            assert var in api["environment"]
        assert any("/models" in v for v in api["volumes"])

    def test_env_example_documents_detection(self):
        env = (REPO_ROOT / "deploy" / "env.example").read_text()
        for var in (
            "VISION_MODELS_DIR",
            "VISION_DETECTION_MODEL",
            "VISION_DETECTION_LAYOUT",
            "VISION_DETECTION_LABELS",
            "VISION_DETECTION_INPUT_SIZE",
            "VISION_DETECTION_CONF",
        ):
            assert var in env


class TestDetectorStartupCheck:
    """Roadmap step 2: a configured model is opened and checked at boot."""

    _MODEL = REPO_ROOT / "tests" / "fixtures" / "toy_yolo.onnx"

    def test_missing_model_fails_fast(self, tmp_path):
        pytest.importorskip("onnxruntime")
        with pytest.raises(FileNotFoundError, match="ONNX model not found"):
            build_worker_from_env(
                _env(tmp_path, VISION_DETECTION_MODEL=str(tmp_path / "nope.onnx"))
            )

    def test_corrupt_model_fails_with_clear_error(self, tmp_path):
        pytest.importorskip("onnxruntime")
        junk = tmp_path / "broken.onnx"
        junk.write_bytes(b"this is not an onnx graph")
        with pytest.raises(RuntimeError, match="cannot be opened"):
            build_worker_from_env(
                _env(tmp_path, VISION_DETECTION_MODEL=str(junk))
            )

    def test_valid_model_is_verified_and_reported(self, tmp_path):
        pytest.importorskip("onnxruntime")
        worker = build_worker_from_env(
            _env(
                tmp_path,
                VISION_DETECTION_MODEL=str(self._MODEL),
                VISION_DETECTION_LAYOUT="yolo",
                VISION_DETECTION_LABELS="person,car,dog",
            )
        )
        status = worker.detector_status()
        assert status["enabled"] is True
        assert status["model"] == "toy_yolo.onnx"
        assert status["layout"] == "yolo"
        assert status["model_path"] == str(self._MODEL)

    def test_detector_disabled_without_env(self, tmp_path):
        worker = build_worker_from_env(_env(tmp_path))
        assert worker.detector_status() == {"enabled": False}

    def test_app_process_wires_camera_detector(self, tmp_path):
        """V-11: the API process hands its detector to CameraManager.

        With a model configured the manager must get a working factory
        (registered cameras infer); without one it must stay in explicit
        health-only mode (factory None).
        """
        pytest.importorskip("onnxruntime")
        app = build_app_from_env(
            _env(
                tmp_path,
                VISION_DETECTION_MODEL=str(self._MODEL),
                VISION_DETECTION_LAYOUT="yolo",
                VISION_DETECTION_LABELS="person,car,dog",
            )
        )
        manager = app.state.cameras
        assert manager is not None
        assert manager._detect_factory is not None
        # factory yields a tracked pipeline per camera session
        pipeline = manager._detect_factory()
        assert pipeline.tracker is not None

        lean = build_app_from_env(_env(tmp_path / "lean"))
        assert lean.state.cameras is not None
        assert lean.state.cameras._detect_factory is None  # health-only

    async def test_health_reports_detector_component(self, tmp_path):
        import httpx

        pytest.importorskip("onnxruntime")
        app = build_app_from_env(
            _env(tmp_path, VISION_DETECTION_MODEL=str(self._MODEL))
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        try:
            r = await client.get("/api/v1/health")
            assert r.status_code == 200
            detector = r.json()["components"]["detector"]
            assert detector["status"] == "ok"
            assert "toy_yolo.onnx" in detector["detail"]
        finally:
            await client.aclose()


class TestStaleSweep:
    async def test_loop_recovers_stale_running_job(self, tmp_path):
        from vision_contracts import AnalysisRequest

        worker = build_worker_from_env(_env(tmp_path))
        await worker.submit(
            AnalysisRequest(
                source_id="cam", task="describe_media", prompt="what is this?"
            )
        )
        claimed = await worker._jobs.claim_next()
        assert claimed is not None
        assert claimed.status is JobStatus.RUNNING

        # stale_after=0 → the first-iteration sweep treats the RUNNING row
        # as abandoned, requeues it, and the same iteration executes it.
        processed = await worker_loop(
            worker, max_iterations=1, poll_interval=0.001, stale_after=0.0
        )
        assert processed == 1
        assert len(await worker._jobs.list(JobStatus.SUCCEEDED)) == 1
        assert len(await worker._jobs.list(JobStatus.RUNNING)) == 0
