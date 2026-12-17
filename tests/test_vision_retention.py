"""Tests for age-based retention: events, jobs, audit, media files."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock


REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
API_SRC = REPO_ROOT / "packages" / "vision-api" / "src"
for p in (str(CONTRACTS_SRC), str(CORE_SRC), str(API_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_contracts import (  # noqa: E402
    AnalysisJob,
    AuditLog,
    Event,
    JobStatus,
    Provenance,
    Severity,
)
from vision_core.retention import run_retention  # noqa: E402
from vision_core.storage import (  # noqa: E402
    LocalMediaStorage,
    SqliteAuditRepository,
    SqliteEventRepository,
    SqliteJobStore,
)

UTC = timezone.utc
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
OLD = NOW - timedelta(days=40)


def _event(event_id: str, *, started_at: datetime, asset_refs=None) -> Event:
    return Event(
        event_id=event_id,
        source_id="cam",
        domain="universal",
        event_type="describe_media",
        started_at=started_at,
        severity=Severity.INFO,
        summary="s",
        asset_refs=asset_refs or [],
        provenance=Provenance(pipeline_version="t/1"),
    )


async def _seed(tmp_path):
    events = SqliteEventRepository(tmp_path / "events.db")
    await events.add(_event("old", started_at=OLD))
    await events.add(
        _event("new", started_at=NOW, asset_refs=["asset://uploads/keep.png"])
    )

    jobs = SqliteJobStore(tmp_path / "jobs.db")
    old_done = await jobs.submit(
        AnalysisJob(source_id="cam", task="describe_media", updated_at=OLD)
    )
    old_done.transition(JobStatus.RUNNING)
    old_done.transition(JobStatus.SUCCEEDED)
    old_done.updated_at = OLD
    await jobs.update(old_done)

    old_running = await jobs.submit(
        AnalysisJob(source_id="cam", task="describe_media", updated_at=OLD)
    )
    old_running.transition(JobStatus.RUNNING)
    old_running.updated_at = OLD
    await jobs.update(old_running)

    audit = SqliteAuditRepository(tmp_path / "audit.db")
    await audit.append(
        AuditLog(
            actor_id="t",
            action="job.submit",
            resource="old",
            occurred_at=OLD,
        )
    )
    await audit.append(
        AuditLog(actor_id="t", action="job.submit", resource="new", occurred_at=NOW)
    )

    media = LocalMediaStorage(tmp_path / "media")
    for name, mtime in (
        ("orphan-old.bin", OLD),
        ("keep.png", OLD),  # referenced by the surviving event
        ("fresh.bin", NOW),
    ):
        uri = f"asset://uploads/{name}"
        await media.put(uri, b"bytes")
        path = Path(media.root) / "uploads" / name
        ts = mtime.timestamp()
        os.utime(path, (ts, ts))

    return events, jobs, audit, media


class TestRunRetention:
    async def test_disabled_days_is_a_noop(self, tmp_path):
        events, jobs, audit, media = await _seed(tmp_path)
        counts = await run_retention(
            events=events, jobs=jobs, audit=audit, media=media, days=0, now=NOW
        )
        assert counts == {}
        assert len(await events.list()) == 2  # nothing deleted
        assert len(await jobs.list()) == 2

    async def test_prunes_old_keeps_new_and_referenced(self, tmp_path):
        events, jobs, audit, media = await _seed(tmp_path)
        counts = await run_retention(
            events=events, jobs=jobs, audit=audit, media=media, days=30, now=NOW
        )
        assert counts == {"events": 1, "jobs": 1, "audit": 1, "media": 1}

        remaining_events = await events.list()
        assert [e.event_id for e in remaining_events] == ["new"]

        remaining_jobs = await jobs.list()
        assert len(remaining_jobs) == 1
        assert remaining_jobs[0].status is JobStatus.RUNNING  # in-flight kept

        remaining_audit = await audit.list()
        assert [a.resource for a in remaining_audit] == ["new"]

        root = Path(media.root) / "uploads"
        names = sorted(p.name for p in root.iterdir())
        # orphan gone; old-but-referenced and fresh survive
        assert names == ["fresh.bin", "keep.png"]

    async def test_media_not_configured_skips_file_scan(self, tmp_path):
        events, jobs, audit, _ = await _seed(tmp_path)
        counts = await run_retention(
            events=events, jobs=jobs, audit=audit, media=None, days=30, now=NOW
        )
        assert "media" not in counts

    async def test_duck_typing_skips_stores_without_purge(self, tmp_path):
        events, jobs, audit, media = await _seed(tmp_path)

        class NoPurge:
            async def list(self, filter=None):
                return []

        counts = await run_retention(
            events=NoPurge(),
            jobs=NoPurge(),
            media=None,
            audit=None,
            days=30,
            now=NOW,
        )
        assert counts == {}  # nothing had a purge method → nothing done

    async def test_missing_media_root_is_harmless(self, tmp_path):
        events, jobs, audit, _ = await _seed(tmp_path)

        class NoRoot:
            pass

        counts = await run_retention(
            events=events, jobs=jobs, audit=audit, media=NoRoot(), days=30, now=NOW
        )
        # no root → file scan skipped (and the row prunes still happened)
        assert "media" not in counts
        assert counts["events"] == 1


class TestWorkerRetention:
    def _worker(self, tmp_path):
        from vision_core import AnalysisWorker, VisionEngine
        from vision_core.providers import MockProvider, ProviderRouter

        return AnalysisWorker(
            engine=VisionEngine(
                ProviderRouter(MockProvider(text="x")), default_model="m"
            ),
            jobs=SqliteJobStore(tmp_path / "jobs.db"),
            events=SqliteEventRepository(tmp_path / "events.db"),
            media=LocalMediaStorage(tmp_path / "media"),
            audit=SqliteAuditRepository(tmp_path / "audit.db"),
        )

    async def test_worker_retention_noop_when_disabled(self, tmp_path):
        worker = self._worker(tmp_path)
        assert await worker.run_retention(days=0) == {}
        assert await worker.run_retention(days=-1) == {}

    async def test_worker_retention_runs_sweeps(self, tmp_path):
        worker = self._worker(tmp_path)
        counts = await worker.run_retention(days=30, now=NOW)
        assert set(counts) == {"events", "jobs", "audit", "media"}

    async def test_worker_loop_schedules_retention(self):
        from vision_api.runtime import worker_loop

        worker = Mock()
        worker.recover_stale = AsyncMock()
        worker.run_retention = AsyncMock(return_value={})
        worker.run_once = AsyncMock(return_value=None)
        processed = await worker_loop(
            worker,
            poll_interval=0.01,
            max_iterations=1,
            retention_days=30,
        )
        assert processed == 0
        worker.recover_stale.assert_awaited()
        worker.run_retention.assert_awaited_once_with(days=30)

    async def test_worker_loop_skips_retention_when_disabled(self):
        from vision_api.runtime import worker_loop

        worker = Mock()
        worker.recover_stale = AsyncMock()
        worker.run_retention = AsyncMock(return_value={})
        worker.run_once = AsyncMock(return_value=None)
        await worker_loop(worker, poll_interval=0.01, max_iterations=1)
        worker.run_retention.assert_not_awaited()

    async def test_media_refs_beyond_first_event_page_are_kept(self, tmp_path):
        """EventFilter pages at 100 rows: refs on later pages must still
        count, or retention deletes media a surviving event points at."""
        events = SqliteEventRepository(tmp_path / "events.db")
        media = LocalMediaStorage(tmp_path / "media")
        uri = "asset://uploads/beyond-page.png"
        await media.put(uri, b"bytes")
        path = Path(media.root) / "uploads" / "beyond-page.png"
        ts = OLD.timestamp()
        os.utime(path, (ts, ts))

        # 150 surviving events; the ref sits on the oldest (listed last,
        # past the default 100-row page).
        for i in range(149):
            await events.add(
                _event(f"filler-{i}", started_at=NOW - timedelta(seconds=i + 1))
            )
        await events.add(
            _event(
                "deep",
                started_at=NOW - timedelta(days=10),
                asset_refs=[uri],
            )
        )

        class _NoJobs:
            async def list(self):
                return []

        counts = await run_retention(
            events=events, jobs=_NoJobs(), media=media, days=30, now=NOW
        )
        assert counts["events"] == 0  # all 150 survive the cutoff
        assert counts["media"] == 0  # ref on page 2 protected the file
        assert path.exists()
