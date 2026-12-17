"""Tests for the vision-api FastAPI application (blueprint §8)."""

import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
API_SRC = REPO_ROOT / "packages" / "vision-api" / "src"
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(API_SRC), str(CONTRACTS_SRC), str(CORE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_api import create_app  # noqa: E402
from vision_contracts import (  # noqa: E402
    BoundingBox,
    Detection,
    Event,
    JobStatus,
    Provenance,
)
from vision_core import AnalysisWorker, VisionEngine  # noqa: E402
from vision_core.providers import MockProvider, ProviderRouter  # noqa: E402
from vision_core.storage import (  # noqa: E402
    LocalMediaStorage,
    SqliteAuditRepository,
    SqliteEventRepository,
    SqliteJobStore,
)

UTC = timezone.utc
TOKEN = "test-token"

JOB_BODY = {
    "source_id": "cam_789",
    "task": "describe_media",
    "prompt": "Describe the people and relevant activity.",
}


def _auth(token: str = TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _make_event(
    event_id: str,
    *,
    source_id: str = "cam_789",
    minutes_past: int = 0,
) -> Event:
    return Event(
        event_id=event_id,
        source_id=source_id,
        domain="universal",
        event_type="analysis.completed",
        started_at=datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
        - timedelta(minutes=minutes_past),
        summary=f"summary {event_id}",
        provenance=Provenance(pipeline_version="test/1.0"),
    )


@pytest.fixture()
def env(tmp_path) -> SimpleNamespace:
    engine = VisionEngine(
        ProviderRouter(MockProvider(text="all clear")), default_model="mock-1"
    )
    jobs = SqliteJobStore(tmp_path / "jobs.db")
    events = SqliteEventRepository(tmp_path / "events.db")
    media = LocalMediaStorage(tmp_path / "media")
    worker = AnalysisWorker(engine=engine, jobs=jobs, events=events, media=media)
    app = create_app(
        worker=worker, jobs=jobs, events=events, api_token=TOKEN, media=media
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    return SimpleNamespace(
        client=client, jobs=jobs, events=events, worker=worker, media=media
    )


# --------------------------------------------------------------------------- #
# Authentication
# --------------------------------------------------------------------------- #
class TestAuth:
    async def test_missing_token_rejected(self, env):
        r = await env.client.get("/api/v1/events")
        assert r.status_code == 401
        assert r.json() == {"detail": "unauthorized"}
        assert r.headers.get("www-authenticate") == "Bearer"

    async def test_wrong_token_rejected_and_audited(self, env, caplog):
        with caplog.at_level(logging.WARNING, logger="vision_api.audit"):
            r = await env.client.post(
                "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth("wrong")
            )
        assert r.status_code == 401
        assert any(
            "api.auth.rejected" in rec.getMessage() for rec in caplog.records
        )

    async def test_malformed_authorization_rejected(self, env):
        for header in ("Token abc", "Bearer", "Bearer with spaces", ""):
            r = await env.client.get(
                "/api/v1/events", headers={"Authorization": header}
            )
            assert r.status_code == 401, header

    async def test_rejected_auth_never_logs_the_credential(self, env, caplog):
        """Regression: rejection logs carry the reason, never the header."""
        presented = "super-secret-wrong-token"
        with caplog.at_level(logging.WARNING):
            r = await env.client.get(
                "/api/v1/events",
                headers={"Authorization": f"Bearer {presented}"},
            )
        assert r.status_code == 401
        assert any(
            "api.auth.rejected" in rec.getMessage() for rec in caplog.records
        )
        # the presented credential and the raw header must be absent
        assert presented not in caplog.text
        assert f"Bearer {presented}" not in caplog.text

    async def test_lowercase_scheme_accepted(self, env):
        r = await env.client.get(
            "/api/v1/events", headers={"authorization": f"bearer {TOKEN}"}
        )
        assert r.status_code == 200

    def test_factory_refuses_empty_token(self, tmp_path):
        engine = VisionEngine(
            ProviderRouter(MockProvider(text="ok")), default_model="m"
        )
        with pytest.raises(ValueError, match="api_token"):
            create_app(
                worker=AnalysisWorker(
                    engine=engine,
                    jobs=SqliteJobStore(tmp_path / "j.db"),
                    events=SqliteEventRepository(tmp_path / "e.db"),
                ),
                jobs=SqliteJobStore(tmp_path / "j2.db"),
                events=SqliteEventRepository(tmp_path / "e2.db"),
                api_token="",
            )


# --------------------------------------------------------------------------- #
# POST /api/v1/analysis-jobs
# --------------------------------------------------------------------------- #
class TestSubmitJob:
    async def test_returns_202_with_job_id(self, env):
        r = await env.client.post(
            "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth()
        )
        assert r.status_code == 202
        data = r.json()
        assert data["status"] == "queued"
        assert data["job_id"]
        assert data["created_at"]
        stored = await env.jobs.get(data["job_id"])
        assert stored is not None
        assert stored.source_id == "cam_789"
        assert stored.payload is not None  # replayable input persisted

    async def test_validation_error_is_422(self, env):
        r = await env.client.post(
            "/api/v1/analysis-jobs", json={"source_id": "s"}, headers=_auth()
        )
        assert r.status_code == 422

    async def test_idempotency_key_returns_same_job(self, env):
        headers = {**_auth(), "Idempotency-Key": "order-42"}
        first = await env.client.post(
            "/api/v1/analysis-jobs", json=JOB_BODY, headers=headers
        )
        second = await env.client.post(
            "/api/v1/analysis-jobs", json=JOB_BODY, headers=headers
        )
        assert first.status_code == second.status_code == 202
        assert first.json()["job_id"] == second.json()["job_id"]

        # Without a key each submit is a new job (fresh request id).
        a = await env.client.post(
            "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth()
        )
        b = await env.client.post(
            "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth()
        )
        assert a.json()["job_id"] != b.json()["job_id"]

    async def test_client_supplied_request_id_is_honoured(self, env):
        body = {**JOB_BODY, "request_id": "req-fixed-1"}
        r1 = await env.client.post(
            "/api/v1/analysis-jobs", json=body, headers=_auth()
        )
        r2 = await env.client.post(
            "/api/v1/analysis-jobs", json=body, headers=_auth()
        )
        # Same request id → same default idempotency key → same job.
        assert r1.json()["job_id"] == r2.json()["job_id"]


# --------------------------------------------------------------------------- #
# GET /api/v1/analysis-jobs/{job_id}
# --------------------------------------------------------------------------- #
class TestGetJob:
    async def test_unknown_job_is_404(self, env):
        r = await env.client.get(
            "/api/v1/analysis-jobs/nope", headers=_auth()
        )
        assert r.status_code == 404

    async def test_returns_queued_job(self, env):
        submitted = await env.client.post(
            "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth()
        )
        job_id = submitted.json()["job_id"]
        r = await env.client.get(
            f"/api/v1/analysis-jobs/{job_id}", headers=_auth()
        )
        assert r.status_code == 200
        data = r.json()
        assert data["job_id"] == job_id
        assert data["status"] == "queued"
        assert data["attempts"] == 0
        assert data["error_category"] is None

    async def test_end_to_end_chain(self, env):
        """API returns a job ID, worker completes it, event is stored."""
        submitted = await env.client.post(
            "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth()
        )
        job_id = submitted.json()["job_id"]

        finished = await env.worker.run_once()
        assert finished is not None
        assert finished.job_id == job_id

        r = await env.client.get(
            f"/api/v1/analysis-jobs/{job_id}", headers=_auth()
        )
        assert r.status_code == 200
        assert r.json()["status"] == "succeeded"
        # the job exposes its result: fetch the event it produced
        event_id = r.json()["event_id"]
        assert event_id
        event_r = await env.client.get(
            f"/api/v1/events/{event_id}", headers=_auth()
        )
        assert event_r.status_code == 200
        assert event_r.json()["summary"] == "all clear"

        listed = await env.client.get("/api/v1/events", headers=_auth())
        assert listed.status_code == 200
        page = listed.json()
        assert len(page["events"]) == 1
        assert page["events"][0]["source_id"] == "cam_789"
        assert page["events"][0]["provenance"]["pipeline_version"]

        detail = await env.client.get(
            f"/api/v1/events/{page['events'][0]['event_id']}", headers=_auth()
        )
        assert detail.status_code == 200
        assert detail.json()["event_id"] == page["events"][0]["event_id"]


# --------------------------------------------------------------------------- #
# GET /api/v1/events — filters and cursor pagination
# --------------------------------------------------------------------------- #
class TestSearchEvents:
    async def test_filters_by_source(self, env):
        await env.events.add(_make_event("e-1", source_id="cam_a"))
        await env.events.add(_make_event("e-2", source_id="cam_b"))
        r = await env.client.get(
            "/api/v1/events",
            params={"source_id": "cam_a"},
            headers=_auth(),
        )
        assert r.status_code == 200
        page = r.json()
        assert [e["event_id"] for e in page["events"]] == ["e-1"]
        assert page["next_cursor"] is None

    async def test_cursor_pagination(self, env):
        for i in range(3):
            await env.events.add(_make_event(f"e-{i}", minutes_past=i))

        first = await env.client.get(
            "/api/v1/events", params={"limit": 2}, headers=_auth()
        )
        assert first.status_code == 200
        page1 = first.json()
        assert len(page1["events"]) == 2
        assert page1["next_cursor"]

        second = await env.client.get(
            "/api/v1/events",
            params={"limit": 2, "cursor": page1["next_cursor"]},
            headers=_auth(),
        )
        page2 = second.json()
        assert len(page2["events"]) == 1
        assert page2["next_cursor"] is None
        ids = [e["event_id"] for e in page1["events"]] + [
            e["event_id"] for e in page2["events"]
        ]
        assert ids == ["e-0", "e-1", "e-2"]  # newest first, no overlap

    async def test_invalid_cursor_is_400(self, env):
        r = await env.client.get(
            "/api/v1/events", params={"cursor": "!!!"}, headers=_auth()
        )
        assert r.status_code == 400

    async def test_unknown_event_is_404(self, env):
        r = await env.client.get(
            "/api/v1/events/does-not-exist", headers=_auth()
        )
        assert r.status_code == 404


# --------------------------------------------------------------------------- #
# GET /api/v1/events — structured detections on the event view (roadmap step 1)
# --------------------------------------------------------------------------- #
class TestEventDetections:
    async def test_detection_event_returns_every_contract_field(self, env):
        det = Detection(
            frame_id="f-9",
            label="person",
            confidence=0.88,
            bbox=BoundingBox(x=0.25, y=0.5, width=0.2, height=0.25),
            track_id="t-3",
            ts=1.25,
        )
        await env.events.add(
            Event(
                event_id="e-det",
                source_id="cam_789",
                domain="universal",
                event_type="detect",
                summary="detected: person ×1",
                metrics={"count.person": 1},
                detections=[det],
                provenance=Provenance(
                    pipeline_version="vision-detect/0.1.0",
                    detector="onnx",
                    model_name="toy_yolo.onnx",
                ),
            )
        )
        r = await env.client.get("/api/v1/events/e-det", headers=_auth())
        assert r.status_code == 200
        body = r.json()
        assert body["detections"] == [
            {
                "frame_id": "f-9",
                "label": "person",
                "confidence": 0.88,
                "bbox": {"x": 0.25, "y": 0.5, "width": 0.2, "height": 0.25},
                "track_id": "t-3",
                "ts": 1.25,
            }
        ]
        assert body["metrics"]["count.person"] == 1

    async def test_event_without_detections_returns_empty_list(self, env):
        await env.events.add(_make_event("e-none"))
        r = await env.client.get("/api/v1/events/e-none", headers=_auth())
        assert r.status_code == 200
        assert r.json()["detections"] == []

    async def test_event_list_includes_detections(self, env):
        det = Detection(
            frame_id="f-1",
            label="car",
            confidence=0.6,
            bbox=BoundingBox(x=0.1, y=0.1, width=0.4, height=0.4),
        )
        await env.events.add(
            Event(
                event_id="e-list",
                source_id="cam_789",
                domain="universal",
                event_type="detect",
                detections=[det],
                provenance=Provenance(pipeline_version="vision-detect/0.1.0"),
            )
        )
        r = await env.client.get("/api/v1/events", headers=_auth())
        assert r.status_code == 200
        page = r.json()
        assert [d["label"] for d in page["events"][0]["detections"]] == ["car"]


# --------------------------------------------------------------------------- #
# POST /api/v1/events — edge sync ingest (idempotent by event_id)
# --------------------------------------------------------------------------- #
def _event_payload(event_id: str = "evt-1", source_id: str = "cam_789") -> dict:
    return Event(
        event_id=event_id,
        source_id=source_id,
        domain="universal",
        event_type="analysis.completed",
        summary="ingested",
        provenance=Provenance(pipeline_version="edge/0.1.0"),
    ).model_dump(mode="json")


class TestEventIngest:
    async def test_ingest_returns_202_and_stores(self, env):
        r = await env.client.post(
            "/api/v1/events", json=_event_payload(), headers=_auth()
        )
        assert r.status_code == 202
        assert r.json() == {"event_id": "evt-1", "duplicate": False}
        listed = await env.client.get("/api/v1/events", headers=_auth())
        assert [e["event_id"] for e in listed.json()["events"]] == ["evt-1"]

    async def test_reingest_is_flagged_not_duplicated(self, env):
        first = await env.client.post(
            "/api/v1/events", json=_event_payload(), headers=_auth()
        )
        second = await env.client.post(
            "/api/v1/events", json=_event_payload(), headers=_auth()
        )
        assert first.json()["duplicate"] is False
        assert second.json() == {"event_id": "evt-1", "duplicate": True}
        listed = await env.client.get("/api/v1/events", headers=_auth())
        assert len(listed.json()["events"]) == 1

    async def test_ingest_requires_auth(self, env):
        r = await env.client.post("/api/v1/events", json=_event_payload())
        assert r.status_code == 401

    async def test_ingest_validation_error_is_422(self, env):
        payload = _event_payload()
        payload.pop("provenance")  # required by the event contract
        r = await env.client.post("/api/v1/events", json=payload, headers=_auth())
        assert r.status_code == 422


# --------------------------------------------------------------------------- #
# OpenAPI
# --------------------------------------------------------------------------- #
class TestOpenAPI:
    async def test_schema_exposes_versioned_routes(self, env):
        r = await env.client.get("/openapi.json")
        assert r.status_code == 200
        paths = r.json()["paths"]
        assert "/api/v1/analysis-jobs" in paths
        assert "/api/v1/analysis-jobs/{job_id}" in paths
        assert "/api/v1/events" in paths
        assert "/api/v1/events/{event_id}" in paths


# --------------------------------------------------------------------------- #
# Jobs list endpoint and trusted-proxy rate limiting
# --------------------------------------------------------------------------- #
class TestJobsList:
    async def test_list_returns_jobs_and_filters_by_status(self, env):
        for i in range(2):
            r = await env.client.post(
                "/api/v1/analysis-jobs",
                json={"source_id": f"cam-{i}", "task": "describe", "prompt": "p"},
                headers=_auth(),
            )
            assert r.status_code == 202
        r = await env.client.get("/api/v1/analysis-jobs", headers=_auth())
        assert r.status_code == 200
        body = r.json()
        assert len(body["jobs"]) == 2
        assert body["next_cursor"] is None
        assert {j["source_id"] for j in body["jobs"]} == {"cam-0", "cam-1"}

        r = await env.client.get(
            "/api/v1/analysis-jobs?status=queued", headers=_auth()
        )
        assert len(r.json()["jobs"]) == 2
        r = await env.client.get(
            "/api/v1/analysis-jobs?status=succeeded", headers=_auth()
        )
        assert r.json()["jobs"] == []

    async def test_list_requires_auth(self, env):
        r = await env.client.get("/api/v1/analysis-jobs")
        assert r.status_code == 401


class TestTrustedProxyRateLimit:
    async def test_forwarded_for_splits_buckets_when_trusted(self, env):
        app = create_app(
            worker=env.worker,
            jobs=env.jobs,
            events=env.events,
            api_token=TOKEN,
            rate_limit=1,
            rate_window=60,
            trust_proxy=True,
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        body = {"source_id": "cam", "task": "describe", "prompt": "p"}
        try:
            first = await client.post(
                "/api/v1/analysis-jobs",
                json=body,
                headers={**_auth(), "X-Forwarded-For": "203.0.113.7"},
            )
            other = await client.post(
                "/api/v1/analysis-jobs",
                json=body,
                headers={**_auth(), "X-Forwarded-For": "203.0.113.9"},
            )
            # separate forwarded clients → separate buckets
            assert first.status_code == 202
            assert other.status_code == 202
            again = await client.post(
                "/api/v1/analysis-jobs",
                json=body,
                headers={**_auth(), "X-Forwarded-For": "203.0.113.7"},
            )
            assert again.status_code == 429
            assert "Retry-After" in again.headers
        finally:
            await client.aclose()


# --------------------------------------------------------------------------- #
# Media upload (P1): authenticated ingestion → scoped asset:// references
# --------------------------------------------------------------------------- #
def _png_bytes(color: str = "red") -> bytes:
    import io as _io

    from PIL import Image as _Image

    buf = _io.BytesIO()
    _Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


class TestMediaUpload:
    async def test_upload_requires_auth(self, env):
        r = await env.client.post("/api/v1/media", content=b"x")
        assert r.status_code == 401

    async def test_valid_png_returns_scoped_asset_ref(self, env):
        data = _png_bytes()
        r = await env.client.post(
            "/api/v1/media",
            content=data,
            headers={**_auth(), "Content-Type": "image/png"},
        )
        assert r.status_code == 201
        body = r.json()
        assert body["asset_ref"].startswith("asset://uploads/")
        assert body["bytes"] == len(data)
        assert body["content_type"] == "image/png"
        assert await env.media.get(body["asset_ref"]) == data

    # -------- video uploads (roadmap step 4) -------- #
    @staticmethod
    def _mp4() -> bytes:
        """Minimal ISO-BMFF magic — enough for sniff_media; content is fake."""
        return b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64

    async def test_video_upload_validated_and_stored(self, env, tmp_path, monkeypatch):
        from fake_ffmpeg import install_fake_ffmpeg

        install_fake_ffmpeg(tmp_path, monkeypatch)
        data = self._mp4()
        r = await env.client.post(
            "/api/v1/media",
            content=data,
            headers={**_auth(), "Content-Type": "video/mp4"},
        )
        assert r.status_code == 201
        body = r.json()
        assert body["asset_ref"].endswith(".mp4")
        assert body["content_type"] == "video/mp4"
        assert await env.media.get(body["asset_ref"]) == data

    async def test_video_upload_requires_ffmpeg(self, env, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))  # no ffmpeg anywhere
        r = await env.client.post(
            "/api/v1/media", content=self._mp4(), headers=_auth()
        )
        assert r.status_code == 415
        assert "FFmpeg" in r.json()["detail"]

    async def test_video_duration_cap_rejects_long_clips(
        self, env, tmp_path, monkeypatch
    ):
        from fake_ffmpeg import install_fake_ffmpeg

        install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv(
            "FAKE_FFPROBE_JSON",
            '{"format": {"duration": "30.0"}, '
            '"streams": [{"codec_type": "video", "codec_name": "h264"}]}',
        )
        app = create_app(
            worker=env.worker,
            jobs=env.jobs,
            events=env.events,
            api_token=TOKEN,
            media=env.media,
            media_max_duration_seconds=10,
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        r = await client.post(
            "/api/v1/media", content=self._mp4(), headers=_auth()
        )
        assert r.status_code == 413
        assert "duration" in r.json()["detail"]
        await client.aclose()

    async def test_corrupt_video_rejected(self, env, tmp_path, monkeypatch):
        from fake_ffmpeg import install_fake_ffmpeg

        install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv("FAKE_FFPROBE_MODE", "fail")
        r = await env.client.post(
            "/api/v1/media", content=self._mp4(), headers=_auth()
        )
        assert r.status_code == 400
        assert "unreadable video" in r.json()["detail"]

    async def test_video_without_video_stream_rejected(
        self, env, tmp_path, monkeypatch
    ):
        from fake_ffmpeg import install_fake_ffmpeg

        install_fake_ffmpeg(tmp_path, monkeypatch)
        monkeypatch.setenv(
            "FAKE_FFPROBE_JSON",
            '{"format": {"duration": "2.0"}, "streams": [{"codec_type": "audio"}]}',
        )
        r = await env.client.post(
            "/api/v1/media", content=self._mp4(), headers=_auth()
        )
        assert r.status_code == 415
        assert "no video stream" in r.json()["detail"]

    async def test_upload_feeds_a_job_end_to_end(self, env):
        up = await env.client.post(
            "/api/v1/media", content=_png_bytes(), headers=_auth()
        )
        assert up.status_code == 201
        ref = up.json()["asset_ref"]
        submitted = await env.client.post(
            "/api/v1/analysis-jobs",
            json={**JOB_BODY, "media": [ref]},
            headers=_auth(),
        )
        assert submitted.status_code == 202
        done = await env.worker.run_once()
        assert done is not None
        assert done.status is JobStatus.SUCCEEDED
        event = await env.events.get(done.event_id)
        assert event is not None
        assert event.asset_refs == [ref]

    async def test_oversized_upload_rejected_while_streaming(self, env):
        app = create_app(
            worker=env.worker,
            jobs=env.jobs,
            events=env.events,
            api_token=TOKEN,
            media=env.media,
            media_max_bytes=32,
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        try:
            r = await client.post(
                "/api/v1/media", content=_png_bytes(), headers=_auth()
            )
            assert r.status_code == 413
        finally:
            await client.aclose()

    async def test_non_image_payload_rejected(self, env):
        r = await env.client.post(
            "/api/v1/media", content=b"definitely not an image", headers=_auth()
        )
        assert r.status_code == 400
        assert "decodable" in r.json()["detail"]

    async def test_truncated_png_rejected(self, env):
        png = _png_bytes()
        r = await env.client.post(
            "/api/v1/media", content=png[: len(png) // 2], headers=_auth()
        )
        assert r.status_code == 400

    async def test_decodable_but_unsupported_format_rejected(self, env):
        import io as _io

        from PIL import Image as _Image

        buf = _io.BytesIO()
        _Image.new("RGB", (8, 8)).save(buf, format="TIFF")
        r = await env.client.post(
            "/api/v1/media", content=buf.getvalue(), headers=_auth()
        )
        assert r.status_code == 415

    async def test_duplicate_uploads_share_one_asset(self, env):
        data = _png_bytes("green")
        first = await env.client.post(
            "/api/v1/media", content=data, headers=_auth()
        )
        second = await env.client.post(
            "/api/v1/media", content=data, headers=_auth()
        )
        assert first.status_code == 201
        assert second.status_code == 201
        assert first.json()["asset_ref"] == second.json()["asset_ref"]

    async def test_quota_exhaustion_rejected(self, env):
        first, second = _png_bytes("red"), _png_bytes("blue")
        # Quota fits exactly one of the two distinct images.
        app = create_app(
            worker=env.worker,
            jobs=env.jobs,
            events=env.events,
            api_token=TOKEN,
            media=env.media,
            media_max_total_bytes=len(first) + 10,
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        try:
            ok = await client.post(
                "/api/v1/media", content=first, headers=_auth()
            )
            assert ok.status_code == 201
            full = await client.post(
                "/api/v1/media", content=second, headers=_auth()
            )
            assert full.status_code == 507
            # Re-uploading the already-stored bytes is free (deduplicated).
            again = await client.post(
                "/api/v1/media", content=first, headers=_auth()
            )
            assert again.status_code == 201
        finally:
            await client.aclose()

    async def test_upload_without_media_storage_is_503(self, env):
        app = create_app(
            worker=env.worker,
            jobs=env.jobs,
            events=env.events,
            api_token=TOKEN,
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        try:
            r = await client.post(
                "/api/v1/media", content=_png_bytes(), headers=_auth()
            )
            assert r.status_code == 503
        finally:
            await client.aclose()


# --------------------------------------------------------------------------- #
# Detect job end to end: upload → task=detect → event with detections/metrics
# --------------------------------------------------------------------------- #
class _FakeDetector:
    """Deterministic detector for API integration tests (SupportsDetection)."""

    model_name = "fake.onnx"

    def __init__(self, detections: list[Detection]) -> None:
        self._detections = list(detections)

    def detect(self, data: bytes, *, frame_id: str) -> list[Detection]:
        # real detectors stamp the frame they were asked to read
        return [
            d.model_copy(update={"frame_id": frame_id}) for d in self._detections
        ]

    def annotate(self, data: bytes, detections: list[Detection]) -> bytes:
        return _png_bytes(color="green")


def _detect_env(tmp_path, detector: _FakeDetector) -> SimpleNamespace:
    """Like ``env`` but with the worker wired to a local detector."""
    engine = VisionEngine(
        ProviderRouter(MockProvider(text="unused")), default_model="mock-1"
    )
    jobs = SqliteJobStore(tmp_path / "jobs.db")
    events = SqliteEventRepository(tmp_path / "events.db")
    media = LocalMediaStorage(tmp_path / "media")
    worker = AnalysisWorker(
        engine=engine, jobs=jobs, events=events, media=media, detector=detector
    )
    app = create_app(
        worker=worker, jobs=jobs, events=events, api_token=TOKEN, media=media
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    return SimpleNamespace(client=client, worker=worker, media=media, events=events)


class TestDetectJobEndToEnd:
    async def _run_detect_job(self, env) -> tuple:
        """Upload a PNG, run a detect job, return (event body, asset ref, job)."""
        up = await env.client.post(
            "/api/v1/media", content=_png_bytes(), headers=_auth()
        )
        assert up.status_code == 201
        ref = up.json()["asset_ref"]
        submitted = await env.client.post(
            "/api/v1/analysis-jobs",
            json={
                "source_id": "cam_detect",
                "task": "detect",
                "prompt": "",
                "media": [ref],
            },
            headers=_auth(),
        )
        assert submitted.status_code == 202
        done = await env.worker.run_once()
        assert done is not None
        assert done.status is JobStatus.SUCCEEDED
        job_r = await env.client.get(
            f"/api/v1/analysis-jobs/{done.job_id}", headers=_auth()
        )
        assert job_r.status_code == 200
        event_id = job_r.json()["event_id"]
        assert event_id
        event_r = await env.client.get(
            f"/api/v1/events/{event_id}", headers=_auth()
        )
        assert event_r.status_code == 200
        return event_r.json(), ref, done

    async def test_detect_job_returns_detections_counts_and_annotation(
        self, tmp_path
    ):
        person = Detection(
            frame_id="placeholder",
            label="person",
            confidence=0.91,
            bbox=BoundingBox(x=0.1, y=0.1, width=0.2, height=0.3),
            track_id="t1",
        )
        car = Detection(
            frame_id="placeholder",
            label="car",
            confidence=0.77,
            bbox=BoundingBox(x=0.5, y=0.4, width=0.3, height=0.2),
        )
        env = _detect_env(tmp_path, _FakeDetector([person, car]))
        body, ref, done = await self._run_detect_job(env)

        # structured detections survive the full HTTP round trip
        assert [
            (d["label"], d["confidence"], d["track_id"]) for d in body["detections"]
        ] == [("person", 0.91, "t1"), ("car", 0.77, None)]
        assert body["detections"][0]["bbox"] == {
            "x": 0.1,
            "y": 0.1,
            "width": 0.2,
            "height": 0.3,
        }
        assert body["detections"][0]["frame_id"] == done.payload["request_id"]

        # per-label counts are numeric metrics on the event
        assert body["metrics"]["count.person"] == 1
        assert body["metrics"]["count.car"] == 1

        # provenance names the detector that produced the result
        assert body["provenance"]["detector"] == "onnx"
        assert body["provenance"]["model_name"] == "fake.onnx"

        # assets: the uploaded source image and the annotated frame
        assert ref in body["asset_refs"]
        annotated = [
            a for a in body["asset_refs"] if a.startswith("asset://annotated/")
        ]
        assert len(annotated) == 1
        assert await env.media.get(annotated[0]) == _png_bytes(color="green")

    async def test_detect_job_with_zero_detections(self, tmp_path):
        env = _detect_env(tmp_path, _FakeDetector([]))
        body, ref, _done = await self._run_detect_job(env)
        assert body["detections"] == []
        assert body["summary"] == "no objects detected"
        assert body["metrics"] == {}
        assert ref in body["asset_refs"]
        # an empty detector still produced an annotated frame (best-effort
        # annotation of the untouched image)
        assert any(
            a.startswith("asset://annotated/") for a in body["asset_refs"]
        )


# --------------------------------------------------------------------------- #
# Media fetch (asset retrieval: uploads + derived annotated frames)
# --------------------------------------------------------------------------- #
class TestMediaFetch:
    async def test_roundtrip_upload_then_fetch(self, env):
        data = _png_bytes()
        up = await env.client.post(
            "/api/v1/media", content=data, headers=_auth()
        )
        assert up.status_code == 201
        ref = up.json()["asset_ref"]
        got = await env.client.get(
            "/api/v1/media", params={"uri": ref}, headers=_auth()
        )
        assert got.status_code == 200
        assert got.content == data
        assert got.headers["content-type"].startswith("image/png")

    async def test_fetch_requires_auth(self, env):
        r = await env.client.get(
            "/api/v1/media", params={"uri": "asset://uploads/x"}
        )
        assert r.status_code == 401

    async def test_non_asset_uri_rejected(self, env):
        r = await env.client.get(
            "/api/v1/media", params={"uri": "/etc/passwd"}, headers=_auth()
        )
        assert r.status_code == 400

    async def test_missing_asset_is_404(self, env):
        r = await env.client.get(
            "/api/v1/media",
            params={"uri": "asset://uploads/does-not-exist"},
            headers=_auth(),
        )
        assert r.status_code == 404

    async def test_fetch_without_storage_is_503(self):
        app = create_app(
            worker=AnalysisWorker(
                engine=VisionEngine(
                    ProviderRouter(MockProvider(text="x")), default_model="m"
                ),
                jobs=SqliteJobStore(":memory:"),
                events=SqliteEventRepository(":memory:"),
            ),
            jobs=SqliteJobStore(":memory:"),
            events=SqliteEventRepository(":memory:"),
            api_token=TOKEN,
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        try:
            r = await client.get(
                "/api/v1/media", params={"uri": "asset://uploads/x"}, headers=_auth()
            )
            assert r.status_code == 503
        finally:
            await client.aclose()


# --------------------------------------------------------------------------- #
# RBAC v1: multi-token roles (reader / writer / admin)
# --------------------------------------------------------------------------- #
from vision_api.auth import (  # noqa: E402
    TokenRecord,
    parse_tokens,
    role_allows,
    tokens_from_config,
)


class TestParseTokens:
    def test_legacy_single_token_is_admin(self):
        records = parse_tokens({"VISION_API_TOKEN": "legacy-secret"})
        assert records == [
            TokenRecord(token="legacy-secret", name="default", role="admin")
        ]

    def test_json_list_defines_scoped_tokens(self):
        records = parse_tokens(
            {
                "VISION_API_TOKEN": "root",
                "VISION_API_TOKENS": (
                    '[{"token": "r1", "role": "reader", "name": "ci"},'
                    ' {"token": "w1", "role": "writer"}]'
                ),
            }
        )
        assert [r.name for r in records] == ["default", "ci", "token-1"]
        assert [r.role for r in records] == ["admin", "reader", "writer"]

    def test_no_tokens_refuses_to_start(self):
        with pytest.raises(ValueError, match="refusing to start"):
            parse_tokens({})

    def test_unknown_role_rejected(self):
        with pytest.raises(ValueError, match="role 'root'"):
            parse_tokens(
                {"VISION_API_TOKENS": '[{"token": "x", "role": "root"}]'}
            )

    def test_malformed_json_rejected(self):
        with pytest.raises(ValueError, match="JSON list"):
            parse_tokens({"VISION_API_TOKENS": "not-json"})

    def test_duplicate_token_rejected(self):
        with pytest.raises(ValueError, match="duplicate"):
            parse_tokens(
                {
                    "VISION_API_TOKEN": "same",
                    "VISION_API_TOKENS": '[{"token": "same", "role": "reader"}]',
                }
            )

    def test_missing_token_field_rejected(self):
        with pytest.raises(ValueError, match="non-empty 'token'"):
            parse_tokens({"VISION_API_TOKENS": '[{"role": "reader"}]'})

    def test_tokens_from_config_merges_and_requires_one(self):
        merged = tokens_from_config(
            "legacy", [TokenRecord(token="t", name="r", role="reader")]
        )
        assert [r.name for r in merged] == ["default", "r"]
        with pytest.raises(ValueError, match="refusing to start"):
            tokens_from_config(None, None)


class TestRoleModel:
    def test_method_ladder(self):
        assert role_allows("reader", method="GET", path="/api/v1/events")
        assert not role_allows("reader", method="POST", path="/api/v1/events")
        assert role_allows("writer", method="POST", path="/api/v1/analysis-jobs")
        assert not role_allows("writer", method="DELETE", path="/api/v1/events")
        assert role_allows("admin", method="POST", path="/api/v1/events")

    def test_audit_is_admin_only(self):
        assert not role_allows("writer", method="GET", path="/api/v1/audit")
        assert role_allows("admin", method="GET", path="/api/v1/audit")

    def test_unknown_role_denied(self):
        assert not role_allows("root", method="GET", path="/api/v1/events")


class TestRoleEnforcement:
    def _app(self, tmp_path, tokens, audit=None):
        engine = VisionEngine(
            ProviderRouter(MockProvider(text="all clear")), default_model="mock"
        )
        jobs = SqliteJobStore(tmp_path / "jobs.db")
        events = SqliteEventRepository(tmp_path / "events.db")
        media = LocalMediaStorage(tmp_path / "media")
        worker = AnalysisWorker(engine=engine, jobs=jobs, events=events, media=media)
        app = create_app(
            worker=worker,
            jobs=jobs,
            events=events,
            tokens=tokens,
            audit=audit,
            media=media,
        )
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    async def test_reader_reads_but_cannot_write(self, tmp_path):
        client = self._app(
            tmp_path, [TokenRecord(token="r1", name="ci-reader", role="reader")]
        )
        try:
            got = await client.get(
                "/api/v1/events", headers=_auth("r1")
            )
            assert got.status_code == 200
            posted = await client.post(
                "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth("r1")
            )
            assert posted.status_code == 403
            assert posted.json() == {"detail": "forbidden"}
            uploaded = await client.post(
                "/api/v1/media", content=b"x", headers=_auth("r1")
            )
            assert uploaded.status_code == 403
        finally:
            await client.aclose()

    async def test_writer_submits_but_cannot_read_audit(self, tmp_path):
        client = self._app(
            tmp_path, [TokenRecord(token="w1", name="ci", role="writer")]
        )
        try:
            posted = await client.post(
                "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth("w1")
            )
            assert posted.status_code == 202
            events = await client.get("/api/v1/events", headers=_auth("w1"))
            assert events.status_code == 200
            audit = await client.get("/api/v1/audit", headers=_auth("w1"))
            assert audit.status_code == 403
        finally:
            await client.aclose()

    async def test_admin_reads_audit(self, tmp_path):
        audit = SqliteAuditRepository(tmp_path / "audit.db")
        client = self._app(
            tmp_path, [TokenRecord(token="a1", name="root", role="admin")], audit=audit
        )
        try:
            got = await client.get("/api/v1/audit", headers=_auth("a1"))
            assert got.status_code == 200
        finally:
            await client.aclose()

    async def test_forbidden_is_audited_with_identity(self, tmp_path):
        audit = SqliteAuditRepository(tmp_path / "audit.db")
        client = self._app(
            tmp_path,
            [TokenRecord(token="r1", name="ci-reader", role="reader")],
            audit=audit,
        )
        try:
            posted = await client.post(
                "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth("r1")
            )
            assert posted.status_code == 403
        finally:
            await client.aclose()
        records = await audit.list(action="auth.rejected")
        assert len(records) == 1
        assert records[0].actor_id == "ci-reader"
        assert records[0].detail == {"reason": "forbidden", "role": "reader"}

    async def test_legacy_api_token_still_works_as_admin(self, tmp_path):
        # the env-fixture app (single VISION_API_TOKEN) already proves this;
        # explicit here for the merged-config path
        client = self._app(
            tmp_path,
            tokens_from_config("legacy-admin", None),
        )
        try:
            posted = await client.post(
                "/api/v1/analysis-jobs", json=JOB_BODY, headers=_auth("legacy-admin")
            )
            assert posted.status_code == 202
        finally:
            await client.aclose()
