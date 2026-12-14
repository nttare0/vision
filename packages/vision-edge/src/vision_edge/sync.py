"""Synchronization engine: drain the outbox to the platform.

Checkpoint = per-record outbox status. An interrupted sync leaves unpushed
records pending, so the next run resumes exactly where it stopped. Because
the platform's ingest is idempotent by ``event_id``, re-pushing a record
whose acknowledgement was lost can never duplicate the event.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .client import PlatformClient
from .outbox import SqliteOutbox

__all__ = ["SyncEngine", "SyncReport"]


class SyncReport(BaseModel):
    """Outcome of one ``sync_once`` run."""

    pushed: int = 0
    failed: int = 0
    dead: int = 0
    pending: int = 0  # remaining after the run


class SyncEngine:
    def __init__(
        self,
        client: PlatformClient,
        outbox: SqliteOutbox,
        *,
        batch_size: int = 50,
        max_attempts: int = 5,
    ) -> None:
        self._client = client
        self._outbox = outbox
        self._batch_size = batch_size
        self._max_attempts = max_attempts

    async def sync_once(self) -> SyncReport:
        """Push one batch of pending records; safe to call repeatedly."""
        report = SyncReport()
        for record in self._outbox.pending(limit=self._batch_size):
            try:
                await self._client.push_event(record.event)
            except Exception:  # noqa: BLE001 - any transport failure = retry later
                report.failed += 1
                if self._outbox.record_failure(
                    record.record_id, max_attempts=self._max_attempts
                ):
                    report.dead += 1
                continue
            self._outbox.mark_synced(record.record_id)
            report.pushed += 1
        report.pending = self._outbox.counts()["pending"]
        return report
