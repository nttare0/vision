"""Age-based retention: events, terminal jobs, audit rows, media files.

Opt-in (``days <= 0`` is a no-op): implements the blueprint's
short-retention posture for the headless platform. Media files are only
deleted when they are BOTH older than the cutoff and no longer
referenced by any surviving event or job payload — derived assets
(annotated frames) follow the same rule via their event's ``asset_refs``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from .storage import EventFilter


async def run_retention(
    *,
    events,
    jobs,
    media=None,
    audit=None,
    days: int,
    now: datetime | None = None,
) -> dict[str, int]:
    """Prune rows/files older than ``days``; returns counts per store.

    Stores are duck-typed: anything missing the matching ``purge_*``
    method (or a media ``root``) is simply skipped, so test doubles and
    future backends plug in without ceremony.
    """
    if days <= 0:
        return {}
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    counts: dict[str, int] = {}

    if hasattr(events, "purge_started_before"):
        counts["events"] = await events.purge_started_before(cutoff)
    if hasattr(jobs, "purge_terminal_before"):
        counts["jobs"] = await jobs.purge_terminal_before(cutoff)
    if audit is not None and hasattr(audit, "purge_before"):
        counts["audit"] = await audit.purge_before(cutoff)
    if media is not None and hasattr(media, "root"):
        referenced = await _referenced_assets(events, jobs)
        counts["media"] = _prune_media_files(Path(media.root), cutoff, referenced)
    return counts


async def _referenced_assets(events, jobs) -> set[str]:
    """Every ``asset://`` uri still pointed at by a surviving record."""
    refs: set[str] = set()
    # EventFilter caps a page (default 100, max 1000): page through every
    # surviving event — a missed ref means deleting media a row still points at.
    offset = 0
    while True:
        page = await events.list(EventFilter(limit=1000, offset=offset))
        for event in page:
            refs.update(event.asset_refs)
        if len(page) < 1000:
            break
        offset += 1000
    for job in await jobs.list():
        payload = job.payload or {}
        for uri in payload.get("media", []):
            if isinstance(uri, str):
                refs.add(uri)
    return refs


def _prune_media_files(root: Path, cutoff: datetime, referenced: set[str]) -> int:
    """Delete files under ``root`` older than ``cutoff`` and unreferenced."""
    if not root.is_dir():
        return 0
    cutoff_ts = cutoff.timestamp()
    removed = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            if path.stat().st_mtime >= cutoff_ts:
                continue
        except OSError:
            continue
        uri = "asset://" + path.relative_to(root).as_posix()
        if uri in referenced:
            continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            continue  # raced with a concurrent writer — next sweep gets it
    return removed
