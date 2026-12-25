"""Hardening tests: health probes, audit trail, backup/restore, rate limits."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
API_SRC = REPO_ROOT / "packages" / "vision-api" / "src"
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(API_SRC), str(CONTRACTS_SRC), str(CORE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_api import create_app  # noqa: E402
from vision_api.app import RateLimiter  # noqa: E402
from vision_contracts import AnalysisJob, AuditLog, JobStatus  # noqa: E402
from vision_core import AnalysisWorker, VisionEngine  # noqa: E402
from vision_core.providers import MockProvider, ProviderRouter  # noqa: E402
from vision_core.storage import (  # noqa: E402
    SqliteAuditRepository,
    SqliteEventRepository,
    SqliteJobStore,
)

TOKEN = "ops-token"


class BrokenEvents:
    """Events repository whose reads always fail (for degraded health)."""

    async def list(self, filter=None):
        raise RuntimeError("database is locked")


def _build(tmp_path, *, audit=None, events=None, **app_kwargs):
    engine = VisionEngine(
        ProviderRouter(MockProvider(text="ok")), default_model="mock-1"
    )
    jobs = SqliteJobStore(tmp_path / "jobs.db")
    if events is None:
        events = SqliteEventRepository(tmp_path / "events.db")
    worker = AnalysisWorker(engine=engine, jobs=jobs, events=events)
    app = create_app(
        worker=worker,
        jobs=jobs,
        events=events,
        api_token=TOKEN,
        audit=audit,
        **app_kwargs,
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    return SimpleNamespace(client=client, jobs=jobs, events=events, audit=audit)


JOB_BODY = {"source_id": "cam", "task": "describe_media", "prompt": "p"}


# --------------------------------------------------------------------------- #
# Health (blueprint: health checks, probe-safe output)
# --------------------------------------------------------------------------- #
class TestHealth:
    async def test_health_ok_without_auth(self, tmp_path):
        env = _build(tmp_path)
        r = await env.client.get("/api/v1/health")  # no token — probes
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["components"]["events"]["status"] == "ok"
        assert data["components"]["jobs"]["status"] == "ok"
        assert data["queue"] == {"queued": 0, "running": 0}

    async def test_health_reports_queue_depth(self, tmp_path):
        env = _build(tmp_path)
        r = await env.client.post(
            "/api/v1/analysis-jobs", json=JOB_BODY, headers={"Authorization": f"Bearer {TOKEN}"}
        )
        assert r.status_code == 202
        health = await env.client.get("/api/v1/health")
        assert health.json()["queue"]["queued"] == 1

    async def test_health_degraded_when_component_fails(self, tmp_path):
        env = _build(tmp_path, events=BrokenEvents())
        r = await env.client.get("/api/v1/health")
        data = r.json()
        assert data["status"] == "degraded"
        assert data["components"]["events"]["status"] == "error"
        assert "database is locked" in data["components"]["events"]["detail"]
        assert data["components"]["jobs"]["status"] == "ok"

    async def test_health_never_leaks_secrets(self, tmp_path):
        env = _build(tmp_path)
        r = await env.client.get("/api/v1/health")
        text = r.text.lower()
        assert TOKEN.lower() not in text
        assert "api_key" not in text
        assert "authorization" not in text

    async def test_health_reports_detector_status(self, tmp_path):
        env = _build(tmp_path)
        r = await env.client.get("/api/v1/health")
        detector = r.json()["components"]["detector"]
        assert detector["status"] == "ok"
        assert detector["detail"] == "disabled"  # no VISION_DETECTION_MODEL


# --------------------------------------------------------------------------- #
# Audit trail (blueprint: rejected and audited)
# --------------------------------------------------------------------------- #
class TestAudit:
    async def test_rejected_auth_is_audited(self, tmp_path):
        audit = SqliteAuditRepository(tmp_path / "audit.db")
        env = _build(tmp_path, audit=audit)
        r = await env.client.get("/api/v1/events")
        assert r.status_code == 401
        records = await audit.list()
        assert len(records) == 1
        assert records[0].action == "auth.rejected"
        assert records[0].resource == "/api/v1/events"
        assert records[0].detail == {"reason": "missing header"}

    async def test_wrong_token_audited_with_reason(self, tmp_path):
        audit = SqliteAuditRepository(tmp_path / "audit.db")
        env = _build(tmp_path, audit=audit)
        await env.client.get(
            "/api/v1/events", headers={"Authorization": "Bearer nope"}
        )
        records = await audit.list(action="auth.rejected")
        assert records[0].detail == {"reason": "invalid token"}

    async def test_submissions_are_audited(self, tmp_path):
        audit = SqliteAuditRepository(tmp_path / "audit.db")
        env = _build(tmp_path, audit=audit)
        r = await env.client.post(
            "/api/v1/analysis-jobs",
            json=JOB_BODY,
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        job_id = r.json()["job_id"]
        records = await audit.list(action="job.submit")
        assert len(records) == 1
        assert records[0].resource == job_id
        # legacy single token authenticates as the "default" identity
        assert records[0].actor_id == "default"

    async def test_audit_endpoint_lists_and_filters(self, tmp_path):
        audit = SqliteAuditRepository(tmp_path / "audit.db")
        env = _build(tmp_path, audit=audit)
        headers = {"Authorization": f"Bearer {TOKEN}"}
        await env.client.get("/api/v1/events")  # rejected (no auth)
        await env.client.post("/api/v1/analysis-jobs", json=JOB_BODY, headers=headers)

        all_records = await env.client.get("/api/v1/audit", headers=headers)
        assert all_records.status_code == 200
        assert len(all_records.json()) == 2

        filtered = await env.client.get(
            "/api/v1/audit", params={"action": "job.submit"}, headers=headers
        )
        assert [r["action"] for r in filtered.json()] == ["job.submit"]

    async def test_audit_endpoint_requires_auth(self, tmp_path):
        env = _build(tmp_path, audit=SqliteAuditRepository(tmp_path / "a.db"))
        r = await env.client.get("/api/v1/audit")
        assert r.status_code == 401

    async def test_audit_unconfigured_returns_503(self, tmp_path):
        env = _build(tmp_path)  # no audit wired
        r = await env.client.get(
            "/api/v1/audit", headers={"Authorization": f"Bearer {TOKEN}"}
        )
        assert r.status_code == 503

    def test_audit_log_contract(self):
        record = AuditLog(actor_id="u1", action="x.y", resource="r1")
        assert record.audit_id
        assert record.occurred_at is not None
        with pytest.raises(ValidationError):
            AuditLog(actor_id="", action="x.y", resource="r1")


# --------------------------------------------------------------------------- #
# Backup and restore (blueprint: backups and restore tests)
# --------------------------------------------------------------------------- #
class TestBackupRestore:
    async def test_event_backup_restore_roundtrip(self, tmp_path):
        path = tmp_path / "events.db"
        store = SqliteEventRepository(path)
        from vision_contracts import Event, Provenance

        def event(event_id):
            return Event(
                event_id=event_id,
                source_id="s",
                domain="universal",
                event_type="t",
                provenance=Provenance(pipeline_version="t"),
            )

        await store.add(event("e1"))
        await store.add(event("e2"))
        backup = store.backup_to(tmp_path / "backup.db")

        await store.add(event("e3"))
        assert len(await store.list()) == 3

        store.restore_from(backup)
        assert len(await store.list()) == 2
        assert {e.event_id for e in await store.list()} == {"e1", "e2"}

        # A fresh process opening the same file sees the restored state.
        reopened = SqliteEventRepository(path)
        assert len(await reopened.list()) == 2

    async def test_recovery_after_file_corruption(self, tmp_path):
        path = tmp_path / "events.db"
        store = SqliteEventRepository(path)
        from vision_contracts import Event, Provenance

        await store.add(
            Event(
                event_id="keep-me",
                source_id="s",
                domain="universal",
                event_type="t",
                provenance=Provenance(pipeline_version="t"),
            )
        )
        backup = store.backup_to(tmp_path / "backup.db")

        # Simulate disk corruption of the live database file.
        path.write_bytes(b"this is not a sqlite database at all")
        store.restore_from(backup)

        restored = await store.list()
        assert [e.event_id for e in restored] == ["keep-me"]
        # And the file itself is healthy again for future opens.
        fresh = SqliteEventRepository(path)
        assert [e.event_id for e in await fresh.list()] == ["keep-me"]

    async def test_job_store_backup_restore(self, tmp_path):
        path = tmp_path / "jobs.db"
        store = SqliteJobStore(path)
        await store.submit(AnalysisJob(source_id="s", task="t"))
        backup = store.backup_to(tmp_path / "jobs-backup.db")
        await store.submit(AnalysisJob(source_id="s", task="t2"))
        assert await store.count() == 2

        store.restore_from(backup)
        assert await store.count() == 1

    async def test_memory_database_restore(self, tmp_path):
        store = SqliteEventRepository(":memory:")
        from vision_contracts import Event, Provenance

        await store.add(
            Event(
                event_id="m1",
                source_id="s",
                domain="universal",
                event_type="t",
                provenance=Provenance(pipeline_version="t"),
            )
        )
        backup = store.backup_to(tmp_path / "mem-backup.db")
        await store.add(
            Event(
                event_id="m2",
                source_id="s",
                domain="universal",
                event_type="t",
                provenance=Provenance(pipeline_version="t"),
            )
        )
        store.restore_from(backup)
        assert [e.event_id for e in await store.list()] == ["m1"]


# --------------------------------------------------------------------------- #
# Rate limits (blueprint §8: rate limits per caller)
# --------------------------------------------------------------------------- #
class TestRateLimit:
    async def test_limit_returns_429_with_retry_after(self, tmp_path):
        env = _build(tmp_path, rate_limit=3, rate_window=60.0)
        for _ in range(3):
            r = await env.client.get("/openapi.json")
            assert r.status_code == 200
        blocked = await env.client.get("/openapi.json")
        assert blocked.status_code == 429
        assert blocked.json() == {"detail": "rate limit exceeded"}
        assert int(blocked.headers["Retry-After"]) in (59, 60)

    async def test_health_probe_exempt_from_limit(self, tmp_path):
        env = _build(tmp_path, rate_limit=1, rate_window=60.0)
        first = await env.client.get("/openapi.json")
        assert first.status_code == 200
        blocked = await env.client.get("/openapi.json")
        assert blocked.status_code == 429
        health = await env.client.get("/api/v1/health")
        assert health.status_code == 200  # probes never throttled

    async def test_disabled_by_default(self, tmp_path):
        env = _build(tmp_path)
        for _ in range(5):
            r = await env.client.get("/openapi.json")
            assert r.status_code == 200

    def test_window_rollover_with_injected_clock(self):
        limiter = RateLimiter(2, 60.0)
        assert limiter.check("k", now=0.0) == (True, 0.0)
        assert limiter.check("k", now=1.0) == (True, 0.0)
        allowed, retry_after = limiter.check("k", now=2.0)
        assert allowed is False
        assert retry_after == pytest.approx(58.0)
        assert limiter.check("k", now=60.0)[0] is True  # window rolled over

    def test_separate_keys_have_separate_windows(self):
        limiter = RateLimiter(1, 60.0)
        assert limiter.check("a", now=0.0)[0] is True
        assert limiter.check("b", now=0.0)[0] is True
        assert limiter.check("a", now=0.5)[0] is False

    def test_invalid_configuration_rejected(self):
        with pytest.raises(ValueError):
            RateLimiter(0, 60.0)
        with pytest.raises(ValueError):
            RateLimiter(1, 0.0)


# --------------------------------------------------------------------------- #
# Queue metrics (JobStore.count)
# --------------------------------------------------------------------------- #
class TestJobCount:
    async def test_count_by_status(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        job = await store.submit(AnalysisJob(source_id="s", task="t"))
        assert await store.count() == 1
        assert await store.count(JobStatus.QUEUED) == 1
        assert await store.count(JobStatus.SUCCEEDED) == 0
        job.transition(JobStatus.RUNNING)
        job.transition(JobStatus.SUCCEEDED)
        await store.update(job)
        assert await store.count(JobStatus.QUEUED) == 0
        assert await store.count(JobStatus.SUCCEEDED) == 1


# --------------------------------------------------------------------------- #
# Composition root: env wiring (detector on/off) + CLI entry points
# --------------------------------------------------------------------------- #
class TestRuntimeWiring:
    ENV = {
        "VISION_API_TOKEN": "t",
        "VISION_PROVIDER": "mock",
    }

    def _env(self, tmp_path, **extra):
        env = dict(self.ENV)
        env["VISION_DATA_DIR"] = str(tmp_path / "data")
        env.update(extra)
        return env

    def test_worker_without_detection_model_has_no_detector(self, tmp_path):
        from vision_api.runtime import build_worker_from_env

        worker = build_worker_from_env(self._env(tmp_path))
        assert worker._detector is None

    def test_worker_with_detection_model_wires_pipeline(self, tmp_path):
        from vision_api.runtime import build_worker_from_env

        model = Path(REPO_ROOT) / "tests" / "fixtures" / "toy_yolo.onnx"
        worker = build_worker_from_env(
            self._env(
                tmp_path,
                VISION_DETECTION_MODEL=str(model),
                VISION_DETECTION_LAYOUT="yolo",
                VISION_DETECTION_LABELS="person,car,dog",
                VISION_DETECTION_INPUT_SIZE="320",
                VISION_DETECTION_CONF="0.4",
            )
        )
        assert worker._detector is not None
        inner = worker._detector.detector
        assert inner.layout == "yolo"
        assert inner.labels == ["person", "car", "dog"]
        assert inner._input_size == 320
        assert inner.conf_threshold == 0.4
        assert worker._detector.model_name == "toy_yolo.onnx"

    def test_detection_nms_mode_defaults_to_per_class(self, tmp_path):
        from vision_api.runtime import build_worker_from_env

        model = Path(REPO_ROOT) / "tests" / "fixtures" / "toy_yolo.onnx"
        worker = build_worker_from_env(
            self._env(tmp_path, VISION_DETECTION_MODEL=str(model))
        )
        assert worker._detector.detector.nms_class_agnostic is False

    def test_detection_nms_mode_agnostic_reaches_the_detector(self, tmp_path):
        from vision_api.runtime import build_worker_from_env

        model = Path(REPO_ROOT) / "tests" / "fixtures" / "toy_yolo.onnx"
        worker = build_worker_from_env(
            self._env(
                tmp_path,
                VISION_DETECTION_MODEL=str(model),
                VISION_DETECTION_NMS="agnostic",
            )
        )
        assert worker._detector.detector.nms_class_agnostic is True

    def test_detection_nms_mode_typo_fails_at_startup(self, tmp_path):
        from vision_api.runtime import build_worker_from_env

        model = Path(REPO_ROOT) / "tests" / "fixtures" / "toy_yolo.onnx"
        with pytest.raises(ValueError, match="VISION_DETECTION_NMS"):
            build_worker_from_env(
                self._env(
                    tmp_path,
                    VISION_DETECTION_MODEL=str(model),
                    VISION_DETECTION_NMS="agnostik",
                )
            )

    def test_detection_model_without_package_fails_clearly(self, tmp_path, monkeypatch):
        import sys

        from vision_api.runtime import build_worker_from_env

        monkeypatch.setitem(sys.modules, "vision_detect", None)
        with pytest.raises(RuntimeError, match="vision-detect"):
            build_worker_from_env(
                self._env(tmp_path, VISION_DETECTION_MODEL="/anywhere/m.onnx")
            )

    def test_serve_cli_runs_uvicorn(self, monkeypatch, tmp_path):
        from vision_api import runtime

        captured = {}

        class FakeUvicorn:
            @staticmethod
            def run(app, host, port):  # noqa: ANN001
                captured.update(host=host, port=port)

        monkeypatch.setitem(sys.modules, "uvicorn", FakeUvicorn)
        monkeypatch.setenv("VISION_API_TOKEN", "cli-token")
        monkeypatch.setenv("VISION_PROVIDER", "mock")
        monkeypatch.setenv("VISION_DATA_DIR", str(tmp_path / "data"))
        runtime.main(["serve", "--port", "8123"])
        assert captured == {"host": "0.0.0.0", "port": 8123}

    def test_worker_cli_reads_poll_and_stale_env(self, monkeypatch, tmp_path):
        from vision_api import runtime

        ran = {}

        async def fake_loop(worker, *, poll_interval, stale_after, **kwargs):
            ran.update(poll=poll_interval, stale=stale_after)
            return 0

        monkeypatch.setattr(runtime, "worker_loop", fake_loop)
        monkeypatch.setenv("VISION_API_TOKEN", "cli-token")
        monkeypatch.setenv("VISION_PROVIDER", "mock")
        monkeypatch.setenv("VISION_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setenv("VISION_WORKER_POLL", "1.5")
        monkeypatch.setenv("VISION_WORKER_STALE_AFTER", "60")
        runtime.main(["worker"])
        assert ran == {"poll": 1.5, "stale": 60.0}

    def test_worker_cli_keeps_a_current_event_loop(self):
        """Regression: the worker CLI above must not clear the loop.

        ``runtime.main(["worker"])`` runs its coroutine with
        ``asyncio.run()``, whose Runner teardown calls
        ``set_event_loop(None)``. The ``preserve_event_loop`` fixture in
        tests/conftest.py has to restore the loop at the end of that
        test; if it ever stops doing so, the Home Assistant plugin's
        ``enable_event_loop_debug`` fixture fails every test that runs
        after this file (the CI event-loop failure fixed in milestone A).
        """
        assert asyncio.get_event_loop() is not None
