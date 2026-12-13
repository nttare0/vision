"""Tests for the framework-independent vision-contracts package (Phase 1)."""

import ast
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
sys.path.insert(0, str(CONTRACTS_SRC))

import vision_contracts as vc  # noqa: E402
from vision_contracts import (  # noqa: E402
    AnalysisJob,
    AnalysisRequest,
    AnalysisResult,
    BoundingBox,
    Detection,
    Event,
    Frame,
    JobStatus,
    MediaReference,
    Provenance,
    Source,
    SourceType,
    Track,
)

PROV = Provenance(pipeline_version="0.1.0")


class TestPackageSurface:
    def test_versioned_package_exports(self):
        assert vc.__version__ == "0.1.0"
        for name in vc.__all__:
            assert hasattr(vc, name)


class TestMediaContracts:
    def test_frame_defaults(self):
        ref = MediaReference(uri="file:///tmp/frame.jpg", content_type="image/jpeg")
        frame = Frame(source_id="camera-1", media_ref=ref)
        assert frame.frame_id
        assert frame.captured_at.tzinfo is not None
        assert frame.media_ref.uri == "file:///tmp/frame.jpg"

    def test_frame_is_immutable(self):
        frame = Frame(source_id="c", media_ref=MediaReference(uri="asset://x"))
        with pytest.raises(Exception):
            frame.source_id = "other"


class TestJobContracts:
    def test_initial_status_is_queued(self):
        job = AnalysisJob(source_id="camera-1", task="describe_media")
        assert job.status == JobStatus.QUEUED
        assert job.attempts == 0

    def test_legal_transitions(self):
        job = AnalysisJob(source_id="c", task="t")
        job.transition(JobStatus.RUNNING)
        job.transition(JobStatus.SUCCEEDED)
        assert job.status == JobStatus.SUCCEEDED

    def test_terminal_states_are_final(self):
        job = AnalysisJob(source_id="c", task="t")
        job.transition(JobStatus.RUNNING)
        job.transition(JobStatus.FAILED)
        with pytest.raises(ValueError):
            job.transition(JobStatus.RUNNING)

    def test_illegal_skip_transition_rejected(self):
        job = AnalysisJob(source_id="c", task="t")
        with pytest.raises(ValueError):
            job.transition(JobStatus.SUCCEEDED)

    def test_attempts_never_negative(self):
        with pytest.raises(Exception):
            AnalysisJob(source_id="c", task="t", attempts=-1)


class TestDetectionContracts:
    def test_normalized_bbox(self):
        box = BoundingBox(x=0.1, y=0.2, width=0.3, height=0.4)
        det = Detection(frame_id="f1", label="car", confidence=0.94, bbox=box)
        assert det.confidence == 0.94

    def test_bbox_out_of_range_rejected(self):
        with pytest.raises(Exception):
            BoundingBox(x=1.5, y=0.1, width=0.2, height=0.2)

    def test_confidence_bounds(self):
        box = BoundingBox(x=0.1, y=0.1, width=0.2, height=0.2)
        with pytest.raises(Exception):
            Detection(frame_id="f", label="x", confidence=1.5, bbox=box)

    def test_track_observe_increments(self):
        track = Track(track_id="t1", label="person")
        before = track.observations
        track.observe(datetime.now(timezone.utc))
        assert track.observations == before + 1


class TestEventContracts:
    def _event(self) -> Event:
        return Event(source_id="cam-1", domain="home", event_type="motion", provenance=PROV)

    def test_event_defaults(self):
        ev = self._event()
        assert ev.schema_version == "1.0"
        assert ev.severity.value == "info"
        assert ev.event_id

    def test_event_json_round_trip(self):
        ev = self._event()
        restored = Event.model_validate_json(ev.model_dump_json())
        assert restored.event_id == ev.event_id
        assert restored.provenance.pipeline_version == "0.1.0"


class TestAnalysisContracts:
    def test_request_defaults_to_universal_domain(self):
        req = AnalysisRequest(source_id="s", task="describe_media", prompt="what is this?")
        assert req.domain == "universal"
        assert req.request_id

    def test_source_types(self):
        src = Source(source_id="front-door", source_type=SourceType.CAMERA)
        assert src.source_type == SourceType.CAMERA

    def test_result_shape(self):
        res = AnalysisResult(
            request_id="r1",
            task="describe_media",
            text="a person at the door",
            provenance=PROV,
        )
        assert res.events == []
        assert res.detections == []


class TestImportIsolation:
    def test_no_framework_imports_in_package_source(self):
        """Enforce the Phase 1 boundary: contracts stay framework-free."""
        banned = ("homeassistant", "fastapi", "redis", "sqlalchemy", "flask")
        for py in CONTRACTS_SRC.rglob("*.py"):
            tree = ast.parse(py.read_text(), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    for bad in banned:
                        assert not name.startswith(bad), f"{py} imports {name}"
