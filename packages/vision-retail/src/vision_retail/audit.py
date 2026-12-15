"""LLM-assisted shelf audits: semantic detail on top of the pixel diff (§6.4).

The deterministic detector decides *that* something changed; the vision
model (via Vision Engine) explains *what* changed — semantic analysis is
called only when it is actually required (blueprint §5.3). Images travel
as bounded in-memory payloads, never through the database.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import datetime

from PIL import Image
from vision_contracts import AnalysisRequest, Event, Provenance, Severity
from vision_core import VisionEngine
from vision_core.media import decode_image
from vision_core.providers.protocol import ContentPart

from .planogram import ShelfChange

__all__ = ["ShelfAuditor", "ShelfAudit"]


@dataclass(frozen=True)
class ShelfAudit:
    """Outcome of one semantic shelf audit."""

    text: str
    change: ShelfChange
    model_provider: str | None
    model_name: str | None
    provenance: Provenance


def _image_part(image: Image.Image) -> ContentPart:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    decoded = decode_image(buffer.getvalue())
    return ContentPart.from_image_b64(decoded.to_b64(), mime_type=decoded.content_type)


class ShelfAuditor:
    """Ask the vision model what changed, given the detector's findings."""

    name = "shelf-auditor/0.1.0"

    def __init__(
        self,
        engine: VisionEngine,
        *,
        source_id: str,
        pipeline_version: str = "vision-retail/0.1.0",
    ) -> None:
        if not source_id:
            raise ValueError("source_id is required")
        self._engine = engine
        self._source_id = source_id
        self._pipeline_version = pipeline_version

    def _prompt(self, change: ShelfChange, context: str) -> str:
        regions = ", ".join(
            f"x={s.region.x} y={s.region.y} score={s.score:.3f}"
            for s in change.regions
        )
        prompt = (
            "You are auditing a retail shelf. The first image is the reference "
            "photo, the second is the current photo. The automated check "
            f"found score={change.overall:.3f} changed={change.changed} "
            f"for region(s): {regions}. Describe what visibly changed on the "
            "shelf (products moved, missing, added, labels, stock level) in "
            "one or two sentences. If nothing changed, say so."
        )
        if context:
            prompt += f" Context: {context}"
        return prompt

    async def audit(
        self,
        change: ShelfChange,
        reference: Image.Image,
        current: Image.Image,
        *,
        context: str = "",
    ) -> ShelfAudit:
        request = AnalysisRequest(
            source_id=self._source_id,
            task="shelf_audit",
            prompt=self._prompt(change, context),
        )
        parts = [
            ContentPart.from_text(request.prompt),
            _image_part(reference),
            _image_part(current),
        ]
        result = await self._engine.analyze(request, parts)
        return ShelfAudit(
            text=result.text or "",
            change=change,
            model_provider=result.provenance.model_provider,
            model_name=result.provenance.model_name,
            provenance=result.provenance,
        )

    def build_event(self, audit: ShelfAudit, *, timestamp: datetime) -> Event:
        """``shelf_audit`` event carrying the model's description."""
        return Event(
            source_id=self._source_id,
            domain="retail",
            event_type="shelf_audit",
            started_at=timestamp,
            ended_at=timestamp,
            severity=Severity.WARNING if audit.change.changed else Severity.INFO,
            summary=(audit.text or "Shelf audit completed.")[:500],
            metrics={
                "score": audit.change.overall,
                "changed": 1 if audit.change.changed else 0,
                "calibrated": 0,
            },
            provenance=Provenance(
                pipeline_version=self._pipeline_version,
                detector=self.name,
                model_provider=audit.model_provider,
                model_name=audit.model_name,
            ),
        )
