"""SQLite implementations of the event repository and job store.

Standard-library ``sqlite3`` only — no SQLAlchemy (the core stays
framework- and ORM-free). Async methods wrap microsecond-scale sync
operations; the platform's PostgreSQL implementation will be natively
async behind the same protocols.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from vision_contracts import (
    AnalysisJob,
    AuditLog,
    CameraConfig,
    Event,
    JobStatus,
    RuleConfig,
    Severity,
)

from .repository import EventFilter

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    schema_version TEXT NOT NULL,
    source_id TEXT NOT NULL,
    domain TEXT NOT NULL,
    event_type TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    severity TEXT NOT NULL,
    summary TEXT NOT NULL,
    metrics TEXT NOT NULL,
    asset_refs TEXT NOT NULL,
    detections TEXT NOT NULL DEFAULT '[]',
    provenance TEXT NOT NULL,
    acked_at TEXT,
    acked_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_started ON events (started_at);
CREATE INDEX IF NOT EXISTS idx_events_source ON events (source_id);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    task TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    idempotency_key TEXT UNIQUE,
    error_category TEXT,
    event_id TEXT,
    payload TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs (status);
CREATE TABLE IF NOT EXISTS audit_log (
    audit_id TEXT PRIMARY KEY,
    actor_id TEXT NOT NULL,
    action TEXT NOT NULL,
    resource TEXT NOT NULL,
    detail TEXT,
    occurred_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_occurred ON audit_log (occurred_at);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_log (action);
CREATE TABLE IF NOT EXISTS cameras (
    camera_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    location TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    auto_start INTEGER NOT NULL DEFAULT 0,
    fps REAL NOT NULL DEFAULT 1.0,
    transport TEXT NOT NULL DEFAULT 'tcp'
);
CREATE TABLE IF NOT EXISTS rules (
    rule_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rules_camera ON rules (camera_id);
CREATE TABLE IF NOT EXISTS webhook_outbox (
    event_id TEXT NOT NULL,
    destination TEXT NOT NULL,
    payload TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL,
    last_status TEXT,
    state TEXT NOT NULL DEFAULT 'pending',
    delivered_at REAL,
    PRIMARY KEY (event_id, destination)
);
CREATE INDEX IF NOT EXISTS idx_webhook_outbox_due
    ON webhook_outbox (state, next_attempt_at);
"""

_MIGRATIONS = (
    # Databases created before job payloads existed.
    "ALTER TABLE jobs ADD COLUMN payload TEXT",
    # Databases created before jobs linked their resulting event.
    "ALTER TABLE jobs ADD COLUMN event_id TEXT",
    # Databases created before events carried ONNX detections.
    "ALTER TABLE events ADD COLUMN detections TEXT NOT NULL DEFAULT '[]'",
    # Databases created before events were acknowledgeable (V-07).
    "ALTER TABLE events ADD COLUMN acked_at TEXT",
    "ALTER TABLE events ADD COLUMN acked_by TEXT",
    # Databases created before cameras carried an auto-start policy (V-15).
    "ALTER TABLE cameras ADD COLUMN auto_start INTEGER NOT NULL DEFAULT 0",
)


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _parse_dt(value: str | None) -> datetime | None:
    if value is None:
        return None
    return datetime.fromisoformat(value)


def _parse_dt_required(value: str | None) -> datetime:
    """Parse a NOT NULL timeline column; corrupt rows fail loudly."""
    parsed = _parse_dt(value)
    if parsed is None:
        raise ValueError(f"expected non-null datetime column, got {value!r}")
    return parsed


class _SqliteBase:
    """Shared connection handling: one connection, lock-guarded."""

    def _connect(self) -> sqlite3.Connection:
        """Open the database with the pragmas this deployment relies on.

        WAL lets the API process and the worker process write without
        taking turns; ``synchronous=NORMAL`` is the safe WAL pairing.
        """
        conn = sqlite3.connect(self._path, check_same_thread=False, timeout=5.0)
        conn.row_factory = sqlite3.Row
        if self._path != ":memory:":
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._path = str(path)
        self._lock = threading.RLock()
        self._conn = self._connect()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)
            for migration in _MIGRATIONS:
                try:
                    self._conn.execute(migration)
                except sqlite3.OperationalError:
                    pass  # column already present

    def backup_to(self, path: str | Path) -> Path:
        """Consistent online backup via sqlite3's backup API (safe while running)."""
        target = Path(path)
        destination = sqlite3.connect(str(target))
        try:
            with self._lock:
                self._conn.backup(destination)
        finally:
            destination.close()
        return target

    def restore_from(self, path: str | Path) -> None:
        """Recovery: replace this database's content from a backup file.

        File-backed stores rewrite the file atomically and rebind the live
        connection; ``:memory:`` databases deserialize the image in place.
        """
        data = Path(path).read_bytes()
        with self._lock:
            if self._path == ":memory:":
                self._conn.deserialize(data)
                self._conn.commit()
                return
            import os  # local: keeps the module's import surface tight

            temporary = Path(self._path + ".restore-tmp")
            temporary.write_bytes(data)
            os.replace(temporary, self._path)
            # Sidecar WAL files belong to the replaced database — drop them
            # or SQLite would replay a stale log against the new file.
            for suffix in ("-wal", "-shm"):
                try:
                    os.unlink(self._path + suffix)
                except FileNotFoundError:
                    pass
            self._conn.close()
            self._conn = self._connect()
            return

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "_SqliteBase":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class SqliteEventRepository(_SqliteBase):
    """Event repository backed by a local SQLite database or memory."""

    async def add(self, event: Event) -> None:
        # Idempotent: re-adding the same event_id replaces instead of failing,
        # so a retried write never duplicates an event.
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO events (
                    event_id, schema_version, source_id, domain, event_type,
                    started_at, ended_at, severity, summary, metrics,
                    asset_refs, detections, provenance, acked_at, acked_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    schema_version = excluded.schema_version,
                    source_id = excluded.source_id,
                    domain = excluded.domain,
                    event_type = excluded.event_type,
                    started_at = excluded.started_at,
                    ended_at = excluded.ended_at,
                    severity = excluded.severity,
                    summary = excluded.summary,
                    metrics = excluded.metrics,
                    asset_refs = excluded.asset_refs,
                    detections = excluded.detections,
                    provenance = excluded.provenance
                    -- acked_at/acked_by intentionally NOT updated: a
                    -- content replay must never clear a human ack (V-07)
                """,
                (
                    event.event_id,
                    event.schema_version,
                    event.source_id,
                    event.domain,
                    event.event_type,
                    _iso(event.started_at),
                    _iso(event.ended_at) if event.ended_at else None,
                    event.severity.value,
                    event.summary,
                    json.dumps(event.metrics),
                    json.dumps(event.asset_refs),
                    json.dumps(
                        [d.model_dump(mode="json") for d in event.detections]
                    ),
                    event.provenance.model_dump_json(),
                    _iso(event.acked_at) if event.acked_at else None,
                    event.acked_by,
                ),
            )

    async def ack(
        self, event_id: str, *, actor: str, at: datetime | None = None
    ) -> Event | None:
        """Mark an event as acknowledged; None when it does not exist."""
        when = _iso(at or datetime.now(timezone.utc))
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE events SET acked_at = ?, acked_by = ? "
                "WHERE event_id = ?",
                (when, actor, event_id),
            )
            if cursor.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
        return self._to_event(row) if row else None

    async def get(self, event_id: str) -> Event | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
        return self._to_event(row) if row else None

    async def list(self, filter: EventFilter | None = None) -> list[Event]:
        f = filter or EventFilter()
        clauses: list[str] = []
        params: list[object] = []
        if f.source_id is not None:
            clauses.append("source_id = ?")
            params.append(f.source_id)
        if f.domain is not None:
            clauses.append("domain = ?")
            params.append(f.domain)
        if f.event_type is not None:
            clauses.append("event_type = ?")
            params.append(f.event_type)
        if f.severity is not None:
            clauses.append("severity = ?")
            params.append(f.severity)
        if f.started_after is not None:
            clauses.append("started_at >= ?")
            params.append(_iso(f.started_after))
        if f.started_before is not None:
            clauses.append("started_at < ?")
            params.append(_iso(f.started_before))
        if f.acked is True:
            clauses.append("acked_at IS NOT NULL")
        elif f.acked is False:
            clauses.append("acked_at IS NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([f.limit, f.offset])
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM events {where} "  # noqa: S608 - clauses are static
                "ORDER BY started_at DESC, event_id LIMIT ? OFFSET ?",
                params,
            ).fetchall()
        return [self._to_event(row) for row in rows]

    async def delete(self, event_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM events WHERE event_id = ?", (event_id,)
            )
        return cursor.rowcount > 0

    async def purge_started_before(self, cutoff: datetime) -> int:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM events WHERE started_at < ?", (_iso(cutoff),)
            )
        return cursor.rowcount

    @staticmethod
    def _to_event(row: sqlite3.Row) -> Event:
        return Event(
            schema_version=row["schema_version"],
            event_id=row["event_id"],
            source_id=row["source_id"],
            domain=row["domain"],
            event_type=row["event_type"],
            started_at=_parse_dt_required(row["started_at"]),
            ended_at=_parse_dt(row["ended_at"]),
            severity=Severity(row["severity"]),
            summary=row["summary"],
            metrics=json.loads(row["metrics"]),
            asset_refs=json.loads(row["asset_refs"]),
            detections=json.loads(row["detections"] or "[]"),
            provenance=json.loads(row["provenance"]),
            acked_at=_parse_dt(row["acked_at"]),
            acked_by=row["acked_by"],
        )


class SqliteJobStore(_SqliteBase):
    """Job store with idempotent submission and atomic claiming."""

    async def submit(self, job: AnalysisJob) -> AnalysisJob:
        """Persist a job; an existing idempotency key returns the stored job.

        This is what makes worker retries safe: submitting the same logical
        work twice never creates a second job row.
        """
        with self._lock, self._conn:
            if job.idempotency_key:
                row = self._conn.execute(
                    "SELECT * FROM jobs WHERE idempotency_key = ?",
                    (job.idempotency_key,),
                ).fetchone()
                if row:
                    return self._to_job(row)
            try:
                self._conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, source_id, task, status, attempts,
                        idempotency_key, error_category, event_id, payload,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job.job_id,
                        job.source_id,
                        job.task,
                        job.status.value,
                        job.attempts,
                        job.idempotency_key,
                        job.error_category,
                        job.event_id,
                        json.dumps(job.payload) if job.payload is not None else None,
                        _iso(job.created_at),
                        _iso(job.updated_at),
                    ),
                )
            except sqlite3.IntegrityError:
                # Another process won the race between our SELECT and INSERT
                # (the idempotency_key UNIQUE index fired) — return its job.
                if not job.idempotency_key:
                    raise
                row = self._conn.execute(
                    "SELECT * FROM jobs WHERE idempotency_key = ?",
                    (job.idempotency_key,),
                ).fetchone()
                if row is None:
                    raise
                return self._to_job(row)
        return job

    async def get(self, job_id: str) -> AnalysisJob | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._to_job(row) if row else None

    async def update(self, job: AnalysisJob) -> None:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                UPDATE jobs SET status = ?, attempts = ?, error_category = ?,
                    event_id = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (
                    job.status.value,
                    job.attempts,
                    job.error_category,
                    job.event_id,
                    _iso(job.updated_at),
                    job.job_id,
                ),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"unknown job: {job.job_id}")

    async def claim_next(self) -> AnalysisJob | None:
        """Atomically move the oldest queued job to running and count the attempt."""
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE status = ? ORDER BY created_at, job_id "
                "LIMIT 1",
                (JobStatus.QUEUED.value,),
            ).fetchone()
            if row is None:
                self._conn.execute("ROLLBACK")
                return None
            now = _iso(datetime.now(timezone.utc))
            self._conn.execute(
                """
                UPDATE jobs
                SET status = ?, attempts = attempts + 1, updated_at = ?
                WHERE job_id = ? AND status = ?
                """,
                (
                    JobStatus.RUNNING.value,
                    now,
                    row["job_id"],
                    JobStatus.QUEUED.value,
                ),
            )
            claimed = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (row["job_id"],)
            ).fetchone()
            self._conn.execute("COMMIT")
        return self._to_job(claimed)

    async def requeue_stale(
        self, before: datetime, *, max_attempts: int | None = None
    ) -> int:
        """Release running jobs untouched since ``before`` (crash recovery).

        Returns the number of rows recovered. When ``max_attempts`` is
        given, stale jobs that already used their last attempt are
        dead-lettered to FAILED instead of requeued, so a crash-looping
        job cannot spin forever.
        """
        with self._lock, self._conn:
            recovered = 0
            if max_attempts is not None:
                dead = self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, error_category = ?, updated_at = ?
                    WHERE status = ? AND updated_at < ? AND attempts >= ?
                    """,
                    (
                        JobStatus.FAILED.value,
                        "crashed",
                        _iso(datetime.now(timezone.utc)),
                        JobStatus.RUNNING.value,
                        _iso(before),
                        max_attempts,
                    ),
                )
                recovered += dead.rowcount
            cursor = self._conn.execute(
                """
                UPDATE jobs
                SET status = ?, updated_at = ?
                WHERE status = ? AND updated_at < ?
                """,
                (
                    JobStatus.QUEUED.value,
                    _iso(datetime.now(timezone.utc)),
                    JobStatus.RUNNING.value,
                    _iso(before),
                ),
            )
            recovered += cursor.rowcount
        return recovered

    async def list(self, status: JobStatus | str | None = None) -> list[AnalysisJob]:
        with self._lock:
            if status is None:
                rows = self._conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at, job_id"
                ).fetchall()
            else:
                value = status.value if isinstance(status, JobStatus) else status
                rows = self._conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY created_at, job_id",
                    (value,),
                ).fetchall()
        return [self._to_job(row) for row in rows]

    async def count(self, status: JobStatus | str | None = None) -> int:
        with self._lock:
            if status is None:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM jobs").fetchone()
            else:
                value = status.value if isinstance(status, JobStatus) else status
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM jobs WHERE status = ?", (value,)
                ).fetchone()
        return int(row["n"])

    async def purge_terminal_before(self, cutoff: datetime) -> int:
        """Delete SUCCEEDED/FAILED/CANCELLED jobs older than cutoff.

        RUNNING/QUEUED rows are never touched — retention must not eat
        in-flight or retryable work.
        """
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM jobs WHERE status IN (?, ?, ?) AND updated_at < ?",
                (
                    JobStatus.SUCCEEDED.value,
                    JobStatus.FAILED.value,
                    JobStatus.CANCELLED.value,
                    _iso(cutoff),
                ),
            )
        return cursor.rowcount

    @staticmethod
    def _to_job(row: sqlite3.Row) -> AnalysisJob:
        payload = row["payload"]
        return AnalysisJob(
            job_id=row["job_id"],
            source_id=row["source_id"],
            task=row["task"],
            status=JobStatus(row["status"]),
            attempts=row["attempts"],
            idempotency_key=row["idempotency_key"],
            error_category=row["error_category"],
            event_id=row["event_id"],
            payload=json.loads(payload) if payload else None,
            created_at=_parse_dt_required(row["created_at"]),
            updated_at=_parse_dt_required(row["updated_at"]),
        )


class SqliteAuditRepository(_SqliteBase):
    """Audit trail backed by SQLite (blueprint: AuditLog records)."""

    async def append(self, record: AuditLog) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO audit_log "
                "(audit_id, actor_id, action, resource, detail, occurred_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record.audit_id,
                    record.actor_id,
                    record.action,
                    record.resource,
                    json.dumps(record.detail) if record.detail is not None else None,
                    _iso(record.occurred_at),
                ),
            )

    async def purge_before(self, cutoff: datetime) -> int:
        """Delete audit records older than cutoff (retention sweep)."""
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM audit_log WHERE occurred_at < ?", (_iso(cutoff),)
            )
        return cursor.rowcount

    async def list(
        self, *, action: str | None = None, limit: int = 100
    ) -> list[AuditLog]:
        with self._lock:
            if action is None:
                rows = self._conn.execute(
                    "SELECT * FROM audit_log ORDER BY occurred_at DESC, audit_id "
                    "LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM audit_log WHERE action = ? "
                    "ORDER BY occurred_at DESC, audit_id LIMIT ?",
                    (action, limit),
                ).fetchall()
        return [self._to_audit(row) for row in rows]

    @staticmethod
    def _to_audit(row: sqlite3.Row) -> AuditLog:
        detail = row["detail"]
        return AuditLog(
            audit_id=row["audit_id"],
            actor_id=row["actor_id"],
            action=row["action"],
            resource=row["resource"],
            detail=json.loads(detail) if detail else None,
            occurred_at=_parse_dt_required(row["occurred_at"]),
        )


class SqliteWebhookOutbox(_SqliteBase):
    """Durable webhook delivery queue (V-16, audit finding 07).

    Rows survive process restarts: ``pending`` rows are retried by the
    notifier's delivery loop with bounded exponential backoff until
    they are ``delivered`` or parked as ``dead`` (dead-letter). The
    payload snapshot rides in the row, so delivery never depends on
    the original event still existing.
    """

    async def enqueue(
        self, *, event_id: str, destination: str, payload: str, now: float
    ) -> bool:
        """Queue one delivery; False when it was already queued (idempotent)."""
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT OR IGNORE INTO webhook_outbox "
                "(event_id, destination, payload, attempts, next_attempt_at, "
                " state) VALUES (?, ?, ?, 0, ?, 'pending')",
                (event_id, destination, payload, now),
            )
            return cursor.rowcount > 0

    async def due(self, now: float, limit: int = 32) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT event_id, destination, payload, attempts, "
                " next_attempt_at, last_status, state "
                "FROM webhook_outbox "
                "WHERE state = 'pending' AND next_attempt_at <= ? "
                "ORDER BY next_attempt_at, event_id LIMIT ?",
                (now, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    async def mark_delivered(
        self, event_id: str, destination: str, status: str, *, now: float
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE webhook_outbox SET state = 'delivered', "
                "attempts = attempts + 1, last_status = ?, delivered_at = ? "
                "WHERE event_id = ? AND destination = ?",
                (status, now, event_id, destination),
            )

    async def mark_retry(
        self,
        event_id: str,
        destination: str,
        *,
        next_attempt_at: float,
        last_status: str,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE webhook_outbox SET attempts = attempts + 1, "
                "next_attempt_at = ?, last_status = ? "
                "WHERE event_id = ? AND destination = ?",
                (next_attempt_at, last_status, event_id, destination),
            )

    async def mark_dead(
        self, event_id: str, destination: str, *, last_status: str
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE webhook_outbox SET state = 'dead', "
                "attempts = attempts + 1, last_status = ? "
                "WHERE event_id = ? AND destination = ?",
                (last_status, event_id, destination),
            )

    async def stats(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT state, COUNT(*) AS n FROM webhook_outbox GROUP BY state"
            ).fetchall()
        counts = {"pending": 0, "delivered": 0, "dead": 0}
        for row in rows:
            counts[row["state"]] = row["n"]
        return counts

    async def list_dead(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT event_id, destination, attempts, last_status, "
                "next_attempt_at FROM webhook_outbox "
                "WHERE state = 'dead' ORDER BY event_id LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    async def purge_delivered(self, older_than: float) -> int:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM webhook_outbox "
                "WHERE state = 'delivered' AND delivered_at IS NOT NULL "
                "AND delivered_at < ?",
                (older_than,),
            )
            return cursor.rowcount


class SqliteCameraRepository(_SqliteBase):
    """Camera registry backed by SQLite (blueprint V-03).

    Rows are replaced wholesale on ``upsert`` — a camera's configuration
    is one immutable snapshot, not a set of independently mutated fields.
    """

    async def upsert(self, config: CameraConfig) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO cameras "
                "(camera_id, name, url, location, enabled, auto_start, fps, transport) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(camera_id) DO UPDATE SET "
                "name = excluded.name, url = excluded.url, "
                "location = excluded.location, enabled = excluded.enabled, "
                "auto_start = excluded.auto_start, "
                "fps = excluded.fps, transport = excluded.transport",
                (
                    config.camera_id,
                    config.name,
                    config.url,
                    config.location,
                    1 if config.enabled else 0,
                    1 if config.auto_start else 0,
                    config.fps,
                    config.transport,
                ),
            )

    async def get(self, camera_id: str) -> CameraConfig | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM cameras WHERE camera_id = ?", (camera_id,)
            ).fetchone()
        return self._to_camera(row) if row is not None else None

    async def list(self) -> list[CameraConfig]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM cameras ORDER BY camera_id"
            ).fetchall()
        return [self._to_camera(row) for row in rows]

    async def delete(self, camera_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM cameras WHERE camera_id = ?", (camera_id,)
            )
        return cursor.rowcount > 0

    @staticmethod
    def _to_camera(row: sqlite3.Row) -> CameraConfig:
        return CameraConfig(
            camera_id=row["camera_id"],
            name=row["name"],
            url=row["url"],
            location=row["location"],
            enabled=bool(row["enabled"]),
            auto_start=bool(row["auto_start"]),
            fps=row["fps"],
            transport=row["transport"],
        )


class SqliteRuleRepository(_SqliteBase):
    """Configurable camera rules backed by SQLite (blueprint V-06).

    The full ``RuleConfig`` rides in ``payload`` (JSON) — a rule row is
    replaced wholesale on ``upsert``, matching the camera registry.
    """

    async def upsert(self, rule: RuleConfig) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO rules (rule_id, camera_id, name, kind, enabled, payload) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(rule_id) DO UPDATE SET "
                "camera_id = excluded.camera_id, name = excluded.name, "
                "kind = excluded.kind, enabled = excluded.enabled, "
                "payload = excluded.payload",
                (
                    rule.rule_id,
                    rule.camera_id,
                    rule.name,
                    rule.kind.value,
                    1 if rule.enabled else 0,
                    rule.model_dump_json(),
                ),
            )

    async def get(self, rule_id: str) -> RuleConfig | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM rules WHERE rule_id = ?", (rule_id,)
            ).fetchone()
        return RuleConfig.model_validate_json(row["payload"]) if row else None

    async def list(self, *, camera_id: str | None = None) -> list[RuleConfig]:
        with self._lock:
            if camera_id is None:
                rows = self._conn.execute(
                    "SELECT payload FROM rules ORDER BY rule_id"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload FROM rules WHERE camera_id = ? ORDER BY rule_id",
                    (camera_id,),
                ).fetchall()
        return [RuleConfig.model_validate_json(r["payload"]) for r in rows]

    async def delete(self, rule_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM rules WHERE rule_id = ?", (rule_id,)
            )
        return cursor.rowcount > 0
