"""V-05: end-to-end camera-to-event proof (blueprint Phase 1).

Drives the real HTTP surface the way a camera proxy would, through the
real composition root (``build_app_from_env`` / ``build_worker_from_env``):

    frame upload → detect job → worker → persistent event with evidence
    → service restart → event and evidence still retrievable

No real camera, network or provider: the detector is the committed toy
YOLO fixture and the provider is mock. The clip/stream sampling paths are
covered component-level by ``TestVideoDetectPath`` and
``test_ffmpeg_sampling``; this test proves the full request → storage →
restart → retrieval flow.
"""

import io
import sys
from pathlib import Path

import httpx
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
API_SRC = REPO_ROOT / "packages" / "vision-api" / "src"
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
DETECT_SRC = REPO_ROOT / "packages" / "vision-detect" / "src"
for p in (str(API_SRC), str(CONTRACTS_SRC), str(CORE_SRC), str(DETECT_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_api.runtime import (  # noqa: E402
    build_app_from_env,
    build_worker_from_env,
)

TOKEN = "e2e-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _env(tmp_path) -> dict:
    return {
        "VISION_API_TOKEN": TOKEN,
        "VISION_DATA_DIR": str(tmp_path / "data"),
        "VISION_PROVIDER": "mock",
        "VISION_RATE_LIMIT": "0",  # disabled — not under test here
        "VISION_DETECTION_MODEL": str(
            REPO_ROOT / "tests" / "fixtures" / "toy_yolo.onnx"
        ),
        "VISION_DETECTION_LABELS": "person,car,dog",
    }


def _frame_png() -> bytes:
    """A camera still; the toy detector fires on this fixture frame."""
    buf = io.BytesIO()
    Image.new("RGB", (20, 10), (255, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


def _client(env) -> httpx.AsyncClient:
    """One client == one service process (restart = a brand-new client)."""
    app = build_app_from_env(env)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


async def _drain_worker(env) -> None:
    """Run queued jobs to completion — the `serve` role's loop, driven by hand."""
    worker = build_worker_from_env(env)
    while await worker.run_once() is not None:
        pass


class TestCameraToEventEndToEnd:
    async def test_frame_to_event_survives_restart(self, tmp_path):
        env = _env(tmp_path)

        # -- process 1: ingest a camera frame and analyze it ---------------
        client = _client(env)
        up = await client.post(
            "/api/v1/media",
            content=_frame_png(),
            headers={**AUTH, "content-type": "image/png"},
        )
        assert up.status_code == 201, up.text
        asset_ref = up.json()["asset_ref"]
        assert asset_ref.startswith("asset://")

        submitted = await client.post(
            "/api/v1/analysis-jobs",
            json={
                "source_id": "camera-e2e",
                "task": "detect",
                "prompt": "",
                "media": [asset_ref],
            },
            headers=AUTH,
        )
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["job_id"]

        await _drain_worker(env)

        job = await client.get(f"/api/v1/analysis-jobs/{job_id}", headers=AUTH)
        assert job.status_code == 200, job.text
        job_body = job.json()
        assert job_body["status"] == "succeeded", job_body
        event_id = job_body["event_id"]
        assert event_id

        event1 = await client.get(f"/api/v1/events/{event_id}", headers=AUTH)
        assert event1.status_code == 200, event1.text
        body1 = event1.json()
        assert body1["source_id"] == "camera-e2e"
        assert body1["event_type"] == "detect"
        assert body1["detections"], "toy detector must emit detections"
        assert asset_ref in body1["asset_refs"]
        annotated = [
            r for r in body1["asset_refs"] if r.startswith("asset://annotated/")
        ]
        assert annotated, "derived evidence (annotated frame) must be stored"

        evidence = await client.get(
            "/api/v1/media", params={"uri": annotated[0]}, headers=AUTH
        )
        assert evidence.status_code == 200
        assert evidence.content
        await client.aclose()

        # -- restart: a brand-new process over the same data directory ------
        client2 = _client(env)

        job2 = await client2.get(f"/api/v1/analysis-jobs/{job_id}", headers=AUTH)
        assert job2.status_code == 200
        assert job2.json()["event_id"] == event_id
        assert job2.json()["status"] == "succeeded"

        event2 = await client2.get(f"/api/v1/events/{event_id}", headers=AUTH)
        assert event2.status_code == 200, event2.text
        body2 = event2.json()
        assert body2["summary"] == body1["summary"]
        assert body2["detections"] == body1["detections"]
        assert body2["asset_refs"] == body1["asset_refs"]
        assert body2["metrics"] == body1["metrics"]

        evidence2 = await client2.get(
            "/api/v1/media", params={"uri": annotated[0]}, headers=AUTH
        )
        assert evidence2.status_code == 200
        assert evidence2.content == evidence.content

        original = await client2.get(
            "/api/v1/media", params={"uri": asset_ref}, headers=AUTH
        )
        assert original.status_code == 200
        assert original.content == _frame_png()

        listing = await client2.get("/api/v1/events", headers=AUTH)
        assert listing.status_code == 200
        assert event_id in {e["event_id"] for e in listing.json()["events"]}
        await client2.aclose()

    async def test_restarted_worker_does_not_duplicate_events(self, tmp_path):
        """Deterministic event_id: re-running the same request overwrites,
        it never duplicates (worker + restart safety)."""
        env = _env(tmp_path)
        client = _client(env)
        up = await client.post(
            "/api/v1/media",
            content=_frame_png(),
            headers={**AUTH, "content-type": "image/png"},
        )
        assert up.status_code == 201
        body = {
            "source_id": "camera-e2e",
            "task": "detect",
            "prompt": "",
            "media": [up.json()["asset_ref"]],
        }
        first = await client.post(
            "/api/v1/analysis-jobs",
            json={**body, "request_id": "e2e-fixed-request"},
            headers=AUTH,
        )
        assert first.status_code == 202
        await _drain_worker(env)

        # same request again (new job, same pinned request/event id)
        second = await client.post(
            "/api/v1/analysis-jobs",
            json={**body, "request_id": "e2e-fixed-request"},
            headers=AUTH,
        )
        assert second.status_code == 202
        await _drain_worker(env)

        listing = await client.get("/api/v1/events", headers=AUTH)
        assert listing.status_code == 200
        events = listing.json()["events"]
        detect_events = [e for e in events if e["event_type"] == "detect"]
        assert len(detect_events) == 1, "replay must overwrite, not duplicate"
        await client.aclose()
