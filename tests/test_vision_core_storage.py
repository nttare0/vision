"""Tests for the vision-core storage layer (events, jobs, media)."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(CONTRACTS_SRC), str(CORE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_contracts import AnalysisJob, Event, JobStatus, Provenance, Severity  # noqa: E402
from vision_core.storage import (  # noqa: E402
    EventFilter,
    EventRepository,
    JobStore,
    LocalMediaStorage,
    MediaStorage,
    MediaStorageError,
    SqliteEventRepository,
    SqliteJobStore,
)

UTC = timezone.utc
NOW = datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC)


def make_event(**overrides) -> Event:
    base = dict(
        source_id="camera-front",
        domain="universal",
        event_type="motion",
        started_at=NOW,
        severity=Severity.WARNING,
        summary="person detected",
        metrics={"confidence": 0.91, "count": 2},
        asset_refs=["asset://frames/abc"],
        provenance=Provenance(
            pipeline_version="vision-core/0.1.0",
            model_provider="openai",
            model_name="gpt-4o-mini",
        ),
    )
    base.update(overrides)
    return Event(**base)


def make_job(**overrides) -> AnalysisJob:
    base = dict(source_id="camera-front", task="describe_media")
    base.update(overrides)
    return AnalysisJob(**base)


class TestEventRepository:
    async def test_add_get_roundtrip(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "events.db")
        event = make_event(ended_at=NOW + timedelta(seconds=5))
        await repo.add(event)
        loaded = await repo.get(event.event_id)
        assert loaded is not None
        assert loaded.event_id == event.event_id
        assert loaded.source_id == "camera-front"
        assert loaded.severity is Severity.WARNING
        assert loaded.started_at == NOW
        assert loaded.ended_at == NOW + timedelta(seconds=5)
        assert loaded.metrics == {"confidence": 0.91, "count": 2}
        assert loaded.asset_refs == ["asset://frames/abc"]
        assert loaded.provenance.model_name == "gpt-4o-mini"
        repo.close()

    async def test_get_unknown(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "e.db")
        assert await repo.get("nope") is None
        repo.close()

    async def test_add_is_idempotent(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "e.db")
        event = make_event()
        await repo.add(event)
        await repo.add(event)  # retry must not duplicate
        assert len(await repo.list()) == 1
        repo.close()

    async def test_list_filters_and_ordering(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "e.db")
        older = make_event(
            started_at=NOW - timedelta(hours=2), event_type="package"
        )
        newer = make_event(event_type="motion")
        other = make_event(
            source_id="camera-back",
            event_type="motion",
            started_at=NOW + timedelta(seconds=1),
        )
        for e in (older, newer, other):
            await repo.add(e)

        everything = await repo.list()
        assert [e.event_id for e in everything] == [
            other.event_id,
            newer.event_id,
            older.event_id,
        ]  # started_at DESC

        front = await repo.list(EventFilter(source_id="camera-front"))
        assert {e.source_id for e in front} == {"camera-front"}
        assert len(front) == 2

        motions = await repo.list(EventFilter(event_type="motion"))
        assert len(motions) == 2

        warnings = await repo.list(EventFilter(severity="warning"))
        assert len(warnings) == 3

        window = await repo.list(
            EventFilter(
                started_after=NOW - timedelta(hours=1),
                started_before=NOW + timedelta(hours=1),
            )
        )
        assert {e.event_id for e in window} == {newer.event_id, other.event_id}

        page = await repo.list(EventFilter(limit=1, offset=1))
        assert len(page) == 1
        assert page[0].event_id == newer.event_id
        repo.close()

    async def test_delete(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "e.db")
        event = make_event()
        await repo.add(event)
        assert await repo.delete(event.event_id) is True
        assert await repo.delete(event.event_id) is False
        assert await repo.get(event.event_id) is None
        repo.close()

    async def test_purge_retention(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "e.db")
        old = make_event(started_at=NOW - timedelta(days=30))
        recent = make_event(started_at=NOW - timedelta(days=1))
        await repo.add(old)
        await repo.add(recent)
        purged = await repo.purge_started_before(NOW - timedelta(days=7))
        assert purged == 1
        remaining = await repo.list()
        assert [e.event_id for e in remaining] == [recent.event_id]
        repo.close()

    async def test_persistence_across_instances(self, tmp_path):
        path = tmp_path / "persist.db"
        first = SqliteEventRepository(path)
        event = make_event()
        await first.add(event)
        first.close()

        second = SqliteEventRepository(path)
        assert await second.get(event.event_id) is not None
        second.close()

    def test_satisfies_protocol(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "p.db")
        assert isinstance(repo, EventRepository)
        repo.close()


class TestJobStore:
    async def test_submit_get_roundtrip(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        job = make_job(idempotency_key="req-1")
        submitted = await store.submit(job)
        assert submitted.job_id == job.job_id
        loaded = await store.get(job.job_id)
        assert loaded is not None
        assert loaded.status is JobStatus.QUEUED
        assert loaded.idempotency_key == "req-1"
        store.close()

    async def test_idempotent_submit_returns_same_job(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        first = await store.submit(make_job(idempotency_key="same-key"))
        second = await store.submit(make_job(idempotency_key="same-key"))
        assert second.job_id == first.job_id
        assert len(await store.list()) == 1  # retry created no duplicate

        distinct = await store.submit(make_job(idempotency_key="other-key"))
        assert distinct.job_id != first.job_id
        assert len(await store.list()) == 2
        store.close()

    async def test_claim_next_transitions_and_counts_attempts(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        job = make_job(created_at=NOW)
        await store.submit(job)

        claimed = await store.claim_next()
        assert claimed is not None
        assert claimed.job_id == job.job_id
        assert claimed.status is JobStatus.RUNNING
        assert claimed.attempts == 1

        assert await store.claim_next() is None  # nothing else queued

        # Release back for retry, then claim again: attempt counter grows.
        claimed.transition(JobStatus.QUEUED)
        await store.update(claimed)
        reclaimed = await store.claim_next()
        assert reclaimed is not None
        assert reclaimed.attempts == 2
        store.close()

    async def test_update_persists_transitions(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        job = await store.submit(make_job())
        job.transition(JobStatus.RUNNING)
        await store.update(job)
        job.transition(JobStatus.SUCCEEDED)
        await store.update(job)

        loaded = await store.get(job.job_id)
        assert loaded.status is JobStatus.SUCCEEDED
        assert loaded.attempts == 0
        store.close()

    async def test_illegal_transition_rejected_by_contract(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        job = await store.submit(make_job())
        job.transition(JobStatus.RUNNING)
        await store.update(job)
        job.transition(JobStatus.SUCCEEDED)
        await store.update(job)
        with pytest.raises(ValueError, match="illegal job transition"):
            job.transition(JobStatus.RUNNING)
        # Store still holds the persisted terminal state untouched.
        loaded = await store.get(job.job_id)
        assert loaded.status is JobStatus.SUCCEEDED
        store.close()

    async def test_update_unknown_job_raises(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        with pytest.raises(KeyError):
            await store.update(make_job())
        store.close()

    async def test_event_id_roundtrips_through_update(self, tmp_path):
        """The worker links a succeeded job to its result event."""
        store = SqliteJobStore(tmp_path / "jobs.db")
        job = await store.submit(make_job())
        job.event_id = "evt-123"
        await store.update(job)
        loaded = await store.get(job.job_id)
        assert loaded is not None
        assert loaded.event_id == "evt-123"
        # and jobs that never succeeded keep the null link
        fresh = await store.submit(make_job(idempotency_key="other"))
        assert fresh.event_id is None
        store.close()

    async def test_list_by_status(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        a = await store.submit(make_job())
        b = await store.submit(make_job())
        b.transition(JobStatus.RUNNING)
        await store.update(b)

        queued = await store.list(JobStatus.QUEUED)
        running = await store.list("running")
        assert [j.job_id for j in queued] == [a.job_id]
        assert [j.job_id for j in running] == [b.job_id]
        assert len(await store.list()) == 2
        store.close()

    async def test_claim_order_is_fifo(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        first = make_job(created_at=NOW)
        second = make_job(created_at=NOW + timedelta(seconds=1))
        await store.submit(first)
        await store.submit(second)
        assert (await store.claim_next()).job_id == first.job_id
        assert (await store.claim_next()).job_id == second.job_id
        store.close()

    def test_satisfies_protocol(self, tmp_path):
        store = SqliteJobStore(tmp_path / "p.db")
        assert isinstance(store, JobStore)
        store.close()


class TestLocalMediaStorage:
    async def test_put_get_roundtrip(self, tmp_path):
        storage = LocalMediaStorage(tmp_path / "media")
        uri = LocalMediaStorage.new_uri()
        await storage.put(uri, b"\xff\xd8jpegbytes")
        assert await storage.get(uri) == b"\xff\xd8jpegbytes"
        assert await storage.exists(uri) is True
        repo_ok = isinstance(storage, MediaStorage)
        assert repo_ok
        assert await storage.delete(uri) is True
        assert await storage.exists(uri) is False
        assert await storage.delete(uri) is False

    async def test_get_missing_asset(self, tmp_path):
        storage = LocalMediaStorage(tmp_path / "media")
        with pytest.raises(MediaStorageError, match="not found"):
            await storage.get(LocalMediaStorage.new_uri())

    async def test_traversal_rejected(self, tmp_path):
        storage = LocalMediaStorage(tmp_path / "media")
        for bad in (
            "asset://../escape.txt",
            "asset://frames/../../escape.txt",
            "asset:///etc/passwd",
            "file:///etc/passwd",
            "",
        ):
            with pytest.raises(MediaStorageError):
                await storage.put(bad, b"x")
            with pytest.raises(MediaStorageError):
                await storage.get(bad)

    async def test_nested_paths_created(self, tmp_path):
        storage = LocalMediaStorage(tmp_path / "media")
        uri = "asset://camera-1/2026/12/frame.jpg"
        await storage.put(uri, b"data")
        assert await storage.get(uri) == b"data"
        assert (tmp_path / "media" / "camera-1" / "2026" / "12" / "frame.jpg").is_file()


class TestDeploymentHardening:
    """WAL mode, cross-process idempotency race, dead-letter recovery."""

    def test_file_store_uses_wal_mode(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        try:
            mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode == "wal"
        finally:
            store.close()

    async def test_submit_returns_stored_job_when_race_is_lost(
        self, tmp_path, monkeypatch
    ):
        store = SqliteJobStore(tmp_path / "jobs.db")
        first = AnalysisJob(source_id="s", task="t", idempotency_key="race-1")
        await store.submit(first)

        # Simulate losing a cross-process race: the pre-check SELECT misses
        # the committed row, so INSERT fires the idempotency UNIQUE index.
        state = {"missed": False}

        class _Miss:
            def fetchone(self):
                return None

        class _Proxy:
            def __init__(self, conn):
                self._conn = conn

            def execute(self, sql, *args):
                if not state["missed"] and "WHERE idempotency_key" in sql:
                    state["missed"] = True
                    return _Miss()
                return self._conn.execute(sql, *args)

            def __enter__(self):
                return self._conn.__enter__()

            def __exit__(self, *exc):
                return self._conn.__exit__(*exc)

            def __getattr__(self, name):
                return getattr(self._conn, name)

        monkeypatch.setattr(store, "_conn", _Proxy(store._conn))
        second = AnalysisJob(source_id="s", task="t", idempotency_key="race-1")
        stored = await store.submit(second)
        assert state["missed"] is True  # the INSERT path really ran
        assert stored.job_id == first.job_id
        assert await store.count() == 1

    async def test_requeue_stale_dead_letters_exhausted_jobs(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        tired = AnalysisJob(source_id="s", task="t", attempts=2)
        fresh = AnalysisJob(source_id="s", task="t")
        await store.submit(tired)
        await store.submit(fresh)
        while await store.claim_next() is not None:
            pass  # both jobs are now RUNNING (attempts 3 and 1)

        future = datetime.now(UTC) + timedelta(seconds=60)
        recovered = await store.requeue_stale(future, max_attempts=3)
        assert recovered == 2
        tired_now = await store.get(tired.job_id)
        fresh_now = await store.get(fresh.job_id)
        assert tired_now.status is JobStatus.FAILED
        assert tired_now.error_category == "crashed"
        assert fresh_now.status is JobStatus.QUEUED

    async def test_restore_rebinds_wal_connection(self, tmp_path):
        store = SqliteJobStore(tmp_path / "jobs.db")
        await store.submit(AnalysisJob(source_id="s", task="keep"))
        backup = store.backup_to(tmp_path / "backup.db")
        await store.submit(AnalysisJob(source_id="s", task="later"))
        assert await store.count() == 2

        store.restore_from(backup)
        jobs = await store.list()
        assert [j.task for j in jobs] == ["keep"]
        mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == "wal"  # rebind re-applies the deployment pragmas
        await store.submit(AnalysisJob(source_id="s", task="after-restore"))
        assert await store.count() == 2


class TestStorageEdges:
    async def test_event_list_filters_by_domain(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "events.db")
        await repo.add(make_event(event_id="d1", domain="traffic"))
        await repo.add(make_event(event_id="d2", domain="retail"))
        traffic = await repo.list(EventFilter(domain="traffic"))
        assert [e.event_id for e in traffic] == ["d1"]

    async def test_naive_datetimes_are_stored_as_utc(self, tmp_path):
        repo = SqliteEventRepository(tmp_path / "events.db")
        naive = make_event(
            event_id="naive", started_at=datetime(2026, 6, 1, 8, 30, 0)
        )
        await repo.add(naive)
        stored = await repo.get("naive")
        assert stored is not None
        assert stored.started_at.tzinfo is not None
        assert stored.started_at.utcoffset() == timedelta(0)

    def test_job_store_context_manager_closes_and_reopens(self, tmp_path):
        path = tmp_path / "jobs.db"
        with SqliteJobStore(path) as store:
            assert store._conn is not None
        # a fresh store on the same file still works after close()
        fresh = SqliteJobStore(path)
        assert fresh._conn is not None
        fresh.close()
