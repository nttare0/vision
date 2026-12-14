"""Edge agent: run analyses locally and record results to the outbox.

Offline-first (blueprint §9.1): the engine runs on the edge, the normalized
event is written to the durable outbox immediately, and ``SyncEngine``
delivers it when connectivity returns. Normalization is shared with the
platform worker via ``event_from_result`` — identical inputs produce
identical events on both sides.
"""

from __future__ import annotations

from vision_contracts import AnalysisRequest, Event
from vision_core import VisionEngine, event_from_result
from vision_core.providers.protocol import ContentPart

from .outbox import SqliteOutbox

__all__ = ["EdgeAgent"]


class EdgeAgent:
    def __init__(self, engine: VisionEngine, outbox: SqliteOutbox) -> None:
        self._engine = engine
        self._outbox = outbox

    async def analyze_and_record(
        self, request: AnalysisRequest, parts: list[ContentPart]
    ) -> Event:
        """Analyze locally, then durably record the event for later sync."""
        result = await self._engine.analyze(request, parts)
        event = event_from_result(request, result)
        self._outbox.add(event)
        return event
