"""Semantic audit tests: VLM-assisted shelf and equipment audits."""

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
RETAIL_SRC = REPO_ROOT / "packages" / "vision-retail" / "src"
INDUSTRIAL_SRC = REPO_ROOT / "packages" / "vision-industrial" / "src"
for p in (str(CONTRACTS_SRC), str(CORE_SRC), str(RETAIL_SRC), str(INDUSTRIAL_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_contracts import Region, Severity  # noqa: E402
from vision_core import ProviderRouter, VisionEngine  # noqa: E402
from vision_core.providers import MockProvider  # noqa: E402
from vision_industrial import (  # noqa: E402
    AreaState,
    EquipmentAuditor,
    EquipmentState,
)
from vision_retail import (  # noqa: E402
    RegionScore,
    ShelfAuditor,
    ShelfChange,
    ShelfRegion,
)

T0 = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
MOCK_TEXT = "Shelf stock is lower on the top row; two products moved left."


def make_engine(text: str = MOCK_TEXT):
    mock = MockProvider(text=text)
    engine = VisionEngine(ProviderRouter(mock), default_model="mock-model")
    return engine, mock


def shelf_image(color: int = 120) -> Image.Image:
    return Image.new("L", (64, 64), color)


def shelf_change(*, changed: bool) -> ShelfChange:
    region = ShelfRegion(x=0, y=0, width=1, height=1)
    score = 0.42 if changed else 0.0
    return ShelfChange(
        changed=changed,
        overall=score,
        regions=(RegionScore(region=region, score=score),),
    )


def equipment_state(*, changed: bool) -> EquipmentState:
    score = 0.31 if changed else 0.0
    return EquipmentState(
        areas=(AreaState(area="press-1", score=score, changed=changed),),
        changed=changed,
        overall=score,
    )


class TestShelfAudit:
    async def test_returns_model_text_and_records_task(self):
        engine, mock = make_engine()
        auditor = ShelfAuditor(engine, source_id="cam-4")
        audit = await auditor.audit(
            shelf_change(changed=True), shelf_image(), shelf_image(90)
        )
        assert audit.text == MOCK_TEXT
        assert audit.model_name == "mock-model"
        assert audit.model_provider == "mock"
        assert mock.calls[0].metadata["task"] == "shelf_audit"
        assert mock.calls[0].metadata["source_id"] == "cam-4"

    async def test_parts_are_text_then_two_png_images(self):
        engine, mock = make_engine()
        auditor = ShelfAuditor(engine, source_id="cam-4")
        await auditor.audit(shelf_change(changed=True), shelf_image(), shelf_image(90))
        parts = mock.calls[0].parts
        assert len(parts) == 3
        assert parts[0].type == "text"
        assert "reference" in parts[0].text
        assert "score=0.420" in parts[0].text
        assert "changed=True" in parts[0].text
        for part in parts[1:]:
            assert part.type == "image"
            assert part.mime_type == "image/png"
            assert part.data_b64

    async def test_context_included_only_when_given(self):
        engine, mock = make_engine()
        auditor = ShelfAuditor(engine, source_id="cam-4")
        await auditor.audit(
            shelf_change(changed=True), shelf_image(), shelf_image(), context="aisle 3 restock"
        )
        assert "Context: aisle 3 restock" in mock.calls[0].parts[0].text
        await auditor.audit(shelf_change(changed=True), shelf_image(), shelf_image())
        assert "Context:" not in mock.calls[1].parts[0].text

    async def test_event_carries_text_metrics_and_severity(self):
        engine, _ = make_engine()
        auditor = ShelfAuditor(engine, source_id="cam-4")
        change = shelf_change(changed=True)
        audit = await auditor.audit(change, shelf_image(), shelf_image(90))
        event = auditor.build_event(audit, timestamp=T0)
        assert event.domain == "retail"
        assert event.event_type == "shelf_audit"
        assert event.severity == Severity.WARNING
        assert event.summary == MOCK_TEXT
        assert event.metrics == {"score": 0.42, "changed": 1, "calibrated": 0}
        assert event.provenance.detector == "shelf-auditor/0.1.0"
        assert event.provenance.model_name == "mock-model"

    async def test_unchanged_shelf_is_info(self):
        engine, _ = make_engine()
        auditor = ShelfAuditor(engine, source_id="cam-4")
        audit = await auditor.audit(
            shelf_change(changed=False), shelf_image(), shelf_image()
        )
        event = auditor.build_event(audit, timestamp=T0)
        assert event.severity == Severity.INFO
        assert event.metrics["changed"] == 0

    def test_source_id_required(self):
        engine, _ = make_engine()
        with pytest.raises(ValueError, match="source_id"):
            ShelfAuditor(engine, source_id="")


class TestEquipmentAudit:
    async def test_audit_and_event(self):
        engine, mock = make_engine(text="Press door is now open.")
        auditor = EquipmentAuditor(engine, source_id="cell-1")
        state = equipment_state(changed=True)
        audit = await auditor.audit(state, shelf_image(), shelf_image(60))
        assert audit.text == "Press door is now open."
        assert mock.calls[0].metadata["task"] == "equipment_audit"
        parts = mock.calls[0].parts
        assert len(parts) == 3
        assert "press-1 score=0.310" in parts[0].text
        assert "decision support only" in parts[0].text
        event = auditor.build_event(audit, timestamp=T0)
        assert event.domain == "industrial"
        assert event.event_type == "equipment_audit"
        assert event.severity == Severity.WARNING
        assert event.metrics == {"max_score": 0.31, "changed_areas": 1, "calibrated": 0}
        assert event.provenance.detector == "equipment-auditor/0.1.0"

    async def test_unchanged_equipment_is_info(self):
        engine, _ = make_engine()
        auditor = EquipmentAuditor(engine, source_id="cell-1")
        audit = await auditor.audit(
            equipment_state(changed=False), shelf_image(), shelf_image()
        )
        event = auditor.build_event(audit, timestamp=T0)
        assert event.severity == Severity.INFO
        assert event.metrics["changed_areas"] == 0

    def test_source_id_required(self):
        engine, _ = make_engine()
        with pytest.raises(ValueError, match="source_id"):
            EquipmentAuditor(engine, source_id="")
