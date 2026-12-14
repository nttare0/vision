"""Durable local outbox for events pending synchronization (blueprint §9.1).

The edge keeps working while disconnected: results land here immediately and
survive restarts. Sync status per record IS the checkpoint — an interrupted
sync resumes exactly where it stopped, and ``event_id`` uniqueness makes
re-adding or re-pushing idempotent.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field
from vision_contracts import Event

__all__ = ["OutboxRecord", "OutboxStatus", "SqliteOutbox"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class OutboxStatus(str, Enum):
    PENDING = "pending"
    SYNCED = "synced"
    DEAD = "dead"


class OutboxRecord(BaseModel):
    record_id: str
    event_id: str
    event: Event
    status: OutboxStatus = OutboxStatus.PENDING
    attempts: int = Field(default=0, ge=0)
    created_at: datetime
    updated_at: datetime


class SqliteOutbox:
    """SQLite-backed outbox — stdlib only, embedded-device friendly."""

    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outbox (
                    record_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL UNIQUE,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_outbox_status ON outbox(status)"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    # -- writes ----------------------------------------------------------- #
    def add(self, event: Event) -> OutboxRecord:
        """Enqueue an event; the same ``event_id`` never creates a second record."""
        now = _utcnow().isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO outbox "
                "(record_id, event_id, payload, status, attempts, created_at, updated_at) "
                "VALUES (?, ?, ?, 'pending', 0, ?, ?)",
                (str(uuid.uuid4()), event.event_id, event.model_dump_json(), now, now),
            )
            row = conn.execute(
                "SELECT * FROM outbox WHERE event_id = ?", (event.event_id,)
            ).fetchone()
        return self._to_record(row)

    def mark_synced(self, record_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE outbox SET status = 'synced', updated_at = ? WHERE record_id = ?",
                (_utcnow().isoformat(), record_id),
            )

    def record_failure(self, record_id: str, *, max_attempts: int = 5) -> bool:
        """Count a failed push; dead-letter once ``max_attempts`` is reached.

        Returns True when the record was dead-lettered by this failure.
        """
        now = _utcnow().isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE outbox SET attempts = attempts + 1, updated_at = ? "
                "WHERE record_id = ?",
                (now, record_id),
            )
            row = conn.execute(
                "SELECT attempts FROM outbox WHERE record_id = ?", (record_id,)
            ).fetchone()
            if row is not None and row["attempts"] >= max_attempts:
                conn.execute(
                    "UPDATE outbox SET status = 'dead', updated_at = ? WHERE record_id = ?",
                    (now, record_id),
                )
                return True
        return False

    # -- reads ------------------------------------------------------------ #
    def pending(self, *, limit: int = 100) -> list[OutboxRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM outbox WHERE status = 'pending' "
                "ORDER BY created_at, record_id LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._to_record(row) for row in rows]

    def counts(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM outbox GROUP BY status"
            ).fetchall()
        counts = {status.value: 0 for status in OutboxStatus}
        counts.update({row["status"]: row["n"] for row in rows})
        return counts

    @staticmethod
    def _to_record(row: sqlite3.Row) -> OutboxRecord:
        return OutboxRecord(
            record_id=row["record_id"],
            event_id=row["event_id"],
            event=Event.model_validate_json(row["payload"]),
            status=row["status"],
            attempts=row["attempts"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
