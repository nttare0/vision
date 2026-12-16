"""License plate memory: read plates from camera images and remember them.

v1 reads plates with the vision LLM (no dedicated ALPR engine): a strict
prompt demands a plate-only answer, a strict parser accepts only replies
that are plate-shaped, and every accepted plate is upserted into a small
SQLite registry with first/last seen timestamps and visit counts.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone

import aiosqlite

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers.dispatcher import async_dispatcher_send

from .const import CONF_PROVIDER, DOMAIN, SIGNAL_TIMELINE_UPDATED

_LOGGER = logging.getLogger(__name__)

# The model must answer with the plate alone; anything else is rejected.
_PLATE_PROMPT = (
    "Read the license plate of the vehicle in this camera image. "
    "Respond with ONLY the plate characters (uppercase, no words, no "
    "explanation), or NONE if no plate is clearly readable."
)
_NONE_MARKERS = (
    "NONE",
    "NO PLATE",
    "NOT VISIBLE",
    "NOT READABLE",
    "ILLEGIBLE",
    "CANNOT",
    "UNABLE",
    "NO READABLE",
    "NO VEHICLE",
)
# Whole-response shape: either 4-10 contiguous alphanumerics or two
# groups of 2-5 joined by one space/dash, and at least one digit (real
# plates virtually always have one) — sentences and rambling answers
# never match.
_PLATE_RE = re.compile(
    r"(?=[A-Z0-9 -]*\d)(?:[A-Z0-9]{4,10}|[A-Z0-9]{2,5}[ -][A-Z0-9]{2,5})"
)
_LEAD_PREFIX_RE = re.compile(r"^(?:PLATE|LICENSE PLATE|TAG|REGO)\s*[:\-]?\s+")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS plate_sightings (
    plate TEXT PRIMARY KEY,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    visits INTEGER NOT NULL DEFAULT 1,
    last_camera TEXT,
    last_description TEXT
)
"""


def normalize_plate(raw: object) -> str | None:
    """Return the plate as a compact uppercase string, or None.

    Accepts only plate-shaped replies: "abc-123" -> "ABC123",
    "Plate: LN21 ABC" -> "LN21ABC". Sentences, "NONE", and answers
    without a digit are rejected so the registry never stores garbage.
    """
    text = str(raw or "").strip().strip("\"'`.,;:!?").strip().upper()
    if not text:
        return None
    text = _LEAD_PREFIX_RE.sub("", text)
    if any(marker in text for marker in _NONE_MARKERS):
        return None
    if not _PLATE_RE.fullmatch(text):
        return None
    return re.sub(r"[ -]", "", text)


class PlateStore:
    """SQLite registry of every plate the integration has seen."""

    def __init__(self, hass: HomeAssistant) -> None:
        self._db_path = os.path.join(hass.config.path("llmvision"), "plates.db")
        os.makedirs(os.path.dirname(self._db_path), exist_ok=True)

    async def record(self, plate: str, camera: str, description: str) -> dict:
        """Upsert one sighting and return the updated row."""
        now = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = sqlite3.Row
            await db.execute(_SCHEMA)
            await db.execute(
                """
                INSERT INTO plate_sightings
                    (plate, first_seen, last_seen, visits, last_camera,
                     last_description)
                VALUES (?, ?, ?, 1, ?, ?)
                ON CONFLICT(plate) DO UPDATE SET
                    last_seen = excluded.last_seen,
                    visits = plate_sightings.visits + 1,
                    last_camera = excluded.last_camera,
                    last_description = excluded.last_description
                """,
                (plate, now, now, camera, str(description)[:200]),
            )
            await db.commit()
            async with db.execute(
                "SELECT * FROM plate_sightings WHERE plate = ?", (plate,)
            ) as cur:
                row = await cur.fetchone()
        return dict(row)

    async def history(self, plate: str | None = None, limit: int = 50) -> list[dict]:
        """Known plates, most recently seen first."""
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = sqlite3.Row
            await db.execute(_SCHEMA)
            if plate:
                cur = await db.execute(
                    "SELECT * FROM plate_sightings WHERE plate = ?"
                    " ORDER BY last_seen DESC",
                    (plate,),
                )
            else:
                cur = await db.execute(
                    "SELECT * FROM plate_sightings ORDER BY last_seen DESC LIMIT ?",
                    (limit,),
                )
            rows = await cur.fetchall()
        return [dict(row) for row in rows]


async def _record_timeline_event(
    hass: HomeAssistant, plate: str, camera: str, answer: str
) -> None:
    """Store the sighting as a timeline event (needs the Settings entry)."""
    from .timeline import Timeline  # local import: avoids a load-order cycle

    settings = next(
        (
            entry
            for entry in hass.config_entries.async_entries(DOMAIN)
            if entry.data.get(CONF_PROVIDER) == "Settings"
        ),
        None,
    )
    if settings is None:
        raise ServiceValidationError(
            "Config entry not found. Please create the 'Settings' config entry first."
        )
    start = datetime.now(timezone.utc)
    timeline = Timeline(hass, settings)
    await timeline.create_event(
        start=start,
        end=start + timedelta(minutes=1),
        title=f"License plate {plate}",
        description=answer,
        key_frame="",
        camera_name=camera,
        label="car",
    )
    async_dispatcher_send(hass, SIGNAL_TIMELINE_UPDATED)


async def async_plate_analyze(
    hass: HomeAssistant,
    entry_id: str | None,
    camera: str | None,
    model: str | None = None,
    store_in_timeline: bool = False,
) -> dict:
    """Read a license plate from a camera and remember it."""
    if not entry_id:
        raise ServiceValidationError(
            "A provider configuration is required to read plates."
        )
    if not camera:
        raise ServiceValidationError("A camera entity is required to read plates.")
    from .voice import run_camera_analysis  # local import: avoids a load-order cycle

    answer = await run_camera_analysis(
        hass, entry_id, camera, _PLATE_PROMPT, model=model
    )
    plate = normalize_plate(answer)
    if not plate:
        return {"plate": None}
    row = await PlateStore(hass).record(plate, camera, answer or "")
    if store_in_timeline:
        await _record_timeline_event(hass, plate, camera, answer or "")
    return {
        "plate": plate,
        "first_seen": row["first_seen"],
        "last_seen": row["last_seen"],
        "visits": row["visits"],
    }


async def async_plate_history(
    hass: HomeAssistant, plate: str | None = None, limit: int = 50
) -> dict:
    """Return remembered plates, most recently seen first."""
    store = PlateStore(hass)
    if plate:
        normalized = normalize_plate(plate)
        if not normalized:
            return {"plates": []}
        rows = await store.history(plate=normalized)
    else:
        try:
            capped = max(1, min(int(limit), 500))
        except (TypeError, ValueError):
            capped = 50
        rows = await store.history(limit=capped)
    return {"plates": rows}
