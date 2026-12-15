"""Capacity tests (blueprint Phase 8): the platform under load.

Marked ``integration`` — excluded from CI (``-m "not integration"``).
Run locally with:

    pytest tests/test_vision_capacity.py -v
"""

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
API_SRC = REPO_ROOT / "packages" / "vision-api" / "src"
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(API_SRC), str(CONTRACTS_SRC), str(CORE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_api import create_app  # noqa: E402
from vision_contracts import Event, JobStatus, Provenance  # noqa: E402
from vision_core import AnalysisWorker, VisionEngine  # noqa: E402
from vision_core.providers import MockProvider, ProviderRouter  # noqa: E402
from vision_core.storage import (  # noqa: E402
    SqliteAuditRepository,
    SqliteEventRepository,
    SqliteJobStore,
)

pytestmark = pytest.mark.integration

TOKEN = "capacity-token"
STORM = 50

JOB_BODY = {
    "source_id": "cam_capacity",
    "task": "describe_media",
    "prompt": "Describe the scene.",
}


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


def _build(tmp_path, *, rate_limit: int | None = None) -> SimpleNamespace:
    engine = VisionEngine(
        ProviderRouter(MockProvider(text="ok")), default_model="mock-1"
    )
    jobs = SqliteJobStore(tmp_path / "jobs.db")
    events = SqliteEventRepository(tmp_path / "events.db")
    audit = SqliteAuditRepository(tmp_path / "audit.db")
    worker = AnalysisWorker(engine=engine, jobs=jobs, events=events)
    app = create_app(
        worker=worker,
        jobs=jobs,
        events=events,
        api_token=TOKEN,
        audit=audit,
        rate_limit=rate_limit,
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    return SimpleNamespace(
        client=client, jobs=jobs, events=events, audit=audit, worker=worker
    )


async def test_concurrent_submit_storm_drains_cleanly(tmp_path):
    """50 parallel submits → all accepted, executed, audited; queue empty."""
    env = _build(tmp_path)  # default limiter (120/min) — storm fits
    started = time.monotonic()
    responses = await asyncio.gather(
        *(
            env.client.post(
                "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth()
            )
            for _ in range(STORM)
        )
    )
    submitted = time.monotonic()
    assert all(r.status_code == 202 for r in responses), [
        r.status_code for r in responses if r.status_code != 202
    ]
    job_ids = {r.json()["job_id"] for r in responses}
    assert len(job_ids) == STORM  # no accidental idempotent collapse

    done = await env.worker.drain(max_jobs=STORM + 10)
    drained = time.monotonic()
    assert len(done) == STORM
    assert await env.jobs.count(JobStatus.SUCCEEDED) == STORM
    assert await env.jobs.count(JobStatus.QUEUED) == 0

    stored = await env.events.list()
    assert len(stored) == STORM
    submits = await env.audit.list(action="job.submit", limit=1000)
    assert len(submits) == STORM

    health = await env.client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["queue"] == {"queued": 0, "running": 0}

    print(
        f"\ncapacity: {STORM} submits in {submitted - started:.2f}s, "
        f"drained in {drained - submitted:.2f}s"
    )
    await env.client.aclose()


async def test_idempotency_key_under_concurrency(tmp_path):
    """The same Idempotency-Key fired 10× in parallel creates one job."""
    env = _build(tmp_path)
    responses = await asyncio.gather(
        *(
            env.client.post(
                "/api/v1/analysis-jobs",
                json=JOB_BODY,
                headers={**_auth(), "Idempotency-Key": "storm-key"},
            )
            for _ in range(10)
        )
    )
    assert all(r.status_code == 202 for r in responses)
    assert len({r.json()["job_id"] for r in responses}) == 1
    assert await env.jobs.count() == 1

    done = await env.worker.drain(max_jobs=10)
    assert len(done) == 1
    assert await env.jobs.count(JobStatus.SUCCEEDED) == 1
    await env.client.aclose()


async def test_event_ingest_storm_is_idempotent(tmp_path):
    """The same event_id posted 10× in parallel stores exactly one event."""
    env = _build(tmp_path)
    body = Event(
        event_id="storm-event",
        source_id="cam_capacity",
        domain="universal",
        event_type="analysis.completed",
        summary="storm",
        provenance=Provenance(pipeline_version="capacity/1.0"),
    ).model_dump(mode="json")
    responses = await asyncio.gather(
        *(
            env.client.post("/api/v1/events", json=body, headers=_auth())
            for _ in range(10)
        )
    )
    assert all(r.status_code == 202 for r in responses)
    stored = await env.events.list()
    assert len(stored) == 1
    assert stored[0].event_id == "storm-event"
    await env.client.aclose()


async def test_rate_limiter_holds_under_storm(tmp_path):
    """With a limit of 5, a 10-request burst gets exactly 5 through."""
    env = _build(tmp_path, rate_limit=5)
    responses = await asyncio.gather(
        *(
            env.client.post(
                "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth()
            )
            for _ in range(10)
        )
    )
    codes = sorted(r.status_code for r in responses)
    assert codes == [202] * 5 + [429] * 5, codes
    for r in responses:
        if r.status_code == 429:
            assert r.headers.get("Retry-After")
    assert await env.jobs.count() == 5  # rejected requests created nothing
    await env.client.aclose()
