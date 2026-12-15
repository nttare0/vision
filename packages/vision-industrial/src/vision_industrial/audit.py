"""LLM-assisted equipment audits: semantic detail on top of the pixel diff.

The deterministic monitor detects *that* an equipment area visibly
changed; the vision model (via Vision Engine) explains *what* changed —
semantic analysis only when required (blueprint §5.3). Alerts and
decision support only; this never operates machinery (§6.5).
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

from .equipment import EquipmentState

__all__ = ["EquipmentAuditor", "EquipmentAudit"]


@dataclass(frozen=True)
class EquipmentAudit:
    """Outcome of one semantic equipment audit."""

    text: str
    state: EquipmentState
    model_provider: str | None
    model_name: str | None
    provenance: Provenance


def _image_part(image: Image.Image) -> ContentPart:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    decoded = decode_image(buffer.getvalue())
    return ContentPart.from_image_b64(decoded.to_b64(), mime_type=decoded.content_type)


class EquipmentAuditor:
    """Ask the vision model what changed in the watched equipment areas."""

    name = "equipment-auditor/0.1.0"

    def __init__(
        self,
        engine: VisionEngine,
        *,
        source_id: str,
        pipeline_version: str = "vision-industrial/0.1.0",
    ) -> None:
        if not source_id:
            raise ValueError("source_id is required")
        self._engine = engine
        self._source_id = source_id
        self._pipeline_version = pipeline_version

    def _prompt(self, state: EquipmentState, context: str) -> str:
        areas = ", ".join(
            f"{s.area} score={s.score:.3f} changed={s.changed}"
            for s in state.areas
        )
        prompt = (
            "You are auditing industrial equipment. The first image is the "
            "reference photo, the second is the current photo. The automated "
            f"check found max_score={state.overall:.3f} changed={state.changed} "
            f"for area(s): {areas}. Describe the visible state change (doors, "
            "indicators, gauges, material levels, PPE left behind) in one or "
            "two sentences. If nothing changed, say so. This is for alerts "
            "and decision support only."
        )
        if context:
            prompt += f" Context: {context}"
        return prompt

    async def audit(
        self,
        state: EquipmentState,
        reference: Image.Image,
        current: Image.Image,
        *,
        context: str = "",
    ) -> EquipmentAudit:
        request = AnalysisRequest(
            source_id=self._source_id,
            task="equipment_audit",
            prompt=self._prompt(state, context),
        )
        parts = [
            ContentPart.from_text(request.prompt),
            _image_part(reference),
            _image_part(current),
        ]
        result = await self._engine.analyze(request, parts)
        return EquipmentAudit(
            text=result.text or "",
            state=state,
            model_provider=result.provenance.model_provider,
            model_name=result.provenance.model_name,
            provenance=result.provenance,
        )

    def build_event(self, audit: EquipmentAudit, *, timestamp: datetime) -> Event:
        """``equipment_audit`` event carrying the model's description."""
        return Event(
            source_id=self._source_id,
            domain="industrial",
            event_type="equipment_audit",
            started_at=timestamp,
            ended_at=timestamp,
            severity=Severity.WARNING if audit.state.changed else Severity.INFO,
            summary=(audit.text or "Equipment audit completed.")[:500],
            metrics={
                "max_score": audit.state.overall,
                "changed_areas": sum(1 for s in audit.state.areas if s.changed),
                "calibrated": 0,
            },
            provenance=Provenance(
                pipeline_version=self._pipeline_version,
                detector=self.name,
                model_provider=audit.model_provider,
                model_name=audit.model_name,
            ),
        )
