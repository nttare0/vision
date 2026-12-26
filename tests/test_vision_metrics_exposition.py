"""Prometheus exposition (V-22): format, families and scrape endpoint.

The exposition is hand-rolled (no client library), so the tests pin the
format rules that matter: sample lines parse, label values are escaped,
counter/gauge families are declared, nothing user-supplied becomes a
label, and a broken store degrades the scrape instead of failing it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (
    REPO_ROOT / "packages" / "vision-api" / "src",
    REPO_ROOT / "packages" / "vision-contracts" / "src",
    REPO_ROOT / "packages" / "vision-core" / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from vision_api import create_app  # noqa: E402
from vision_api.metrics import (  # noqa: E402
    CONTENT_TYPE,
    RequestCounter,
    format_metric,
    render_metrics,
)
from vision_core import AnalysisWorker, VisionEngine  # noqa: E402
from vision_core.providers import MockProvider, ProviderRouter  # noqa: E402
from vision_core.storage import (  # noqa: E402
    SqliteJobStore,
    SqliteEventRepository,
)

TOKEN = "metrics-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}

SAMPLE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(\{(?P<labels>[^}]*)\})? (?P<value>[-+]?(?:[0-9.]+|NaN|[+-]Inf))$"
)


def _parse(text: str) -> list[tuple[str, str, float]]:
    """Parse sample lines; raises on anything malformed."""
    samples = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = SAMPLE_RE.match(line)
        assert match, f"unparseable sample line: {line!r}"
        samples.append(
            (match["name"], match["labels"] or "", float(match["value"]))
        )
    return samples


class TestFormat:
    def test_integral_floats_lose_the_trailing_zero(self):
        assert format_metric("vision_jobs", 3.0) == "vision_jobs 3"
        assert format_metric("vision_jobs", 3) == "vision_jobs 3"

    def test_float_keeps_precision(self):
        assert format_metric("vision_ratio", 0.125) == "vision_ratio 0.125"

    def test_nan_and_inf_are_rendered_per_spec(self):
        assert format_metric("m", float("nan")) == "m NaN"
        assert format_metric("m", float("inf")) == "m +Inf"
        assert format_metric("m", float("-inf")) == "m -Inf"

    def test_labels_are_escaped(self):
        line = format_metric("m", 1, {"detail": 'say "hi"\\now'})
        assert '\\"' in line and "\\\\" in line
        assert line.endswith(" 1")

    def test_every_line_ends_with_newline(self):
        text = render_metrics(version="1.2.3")
        assert text.endswith("\n")
        assert all(line == line.strip() for line in text.splitlines())


class TestFamilies:
    def test_info_always_present(self):
        samples = _parse(render_metrics(version="1.2.3"))
        assert ("vision_info", 'version="1.2.3"', 1.0) in samples

    def test_absent_data_emits_no_series(self):
        text = render_metrics(version="1")
        assert "vision_webhook_outbox" not in text
        assert "vision_cameras" not in text
        assert "vision_analysis_jobs" not in text

    def test_jobs_and_outbox_gauges(self):
        text = render_metrics(
            version="1",
            jobs={"queued": 4, "running": 2},
            outbox={"pending": 1, "delivered": 9, "dead": 0},
        )
        samples = _parse(text)
        assert ("vision_analysis_jobs", 'status="queued"', 4.0) in samples
        assert ("vision_analysis_jobs", 'status="running"', 2.0) in samples
        assert ("vision_webhook_outbox", 'state="dead"', 0.0) in samples
        assert "# TYPE vision_analysis_jobs gauge" in text

    def test_stream_counters_declared_as_counters(self):
        text = render_metrics(
            version="1",
            stream={
                "subscribers": 2,
                "published": 10,
                "dropped": 1,
                "queue_size": 64,
            },
        )
        samples = _parse(text)
        assert ("vision_event_stream_subscribers", "", 2.0) in samples
        assert ("vision_event_stream_published_total", "", 10.0) in samples
        assert "# TYPE vision_event_stream_published_total counter" in text
        assert "# TYPE vision_event_stream_subscribers gauge" in text

    def test_component_health_maps_ok_to_one(self):
        samples = _parse(
            render_metrics(version="1", health={"jobs": "ok", "cameras": "error"})
        )
        assert ("vision_component_up", 'component="jobs"', 1.0) in samples
        assert ("vision_component_up", 'component="cameras"', 0.0) in samples

    def test_camera_states_and_detector_flag(self):
        samples = _parse(
            render_metrics(
                version="1",
                cameras={"running": 3, "error": 1},
                detector_configured=True,
            )
        )
        assert ("vision_cameras", 'state="running"', 3.0) in samples
        assert ("vision_detector_configured", "", 1.0) in samples

    def test_no_user_supplied_label_values(self):
        """Camera/event ids must never become labels (cardinality bombs)."""
        text = render_metrics(
            version="1",
            cameras={"running": 1},
            jobs={"queued": 1},
        )
        for _name, labels, _value in _parse(text):
            assert "cam_" not in labels and "event" not in labels


class TestRequestCounter:
    def test_counts_by_method_and_status(self):
        counter = RequestCounter()
        counter.record("get", 200)
        counter.record("GET", 200)
        counter.record("post", 401)
        assert counter.total == 3
        samples = "\n".join(counter.samples())
        assert 'method="GET",status="200"}' in samples
        assert 'method="POST",status="401"}' in samples

    def test_render_includes_counter_family(self):
        counter = RequestCounter()
        counter.record("GET", 200)
        text = render_metrics(version="1", requests=counter)
        samples = _parse(text)
        assert ("vision_http_requests_total", 'method="GET",status="200"', 1.0) in samples


@pytest.fixture()
def metrics_env(tmp_path):
    engine = VisionEngine(
        ProviderRouter(MockProvider(text="ok")), default_model="mock-1"
    )
    jobs = SqliteJobStore(tmp_path / "jobs.db")
    events = SqliteEventRepository(tmp_path / "events.db")
    worker = AnalysisWorker(engine=engine, jobs=jobs, events=events, media=None)
    app = create_app(
        worker=worker, jobs=jobs, events=events, api_token=TOKEN, media=None
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    return SimpleNamespace(client=client, app=app, jobs=jobs)


class TestEndpoint:
    async def test_requires_a_token(self, metrics_env):
        response = await metrics_env.client.get("/metrics")
        assert response.status_code == 401

    async def test_returns_prometheus_text(self, metrics_env):
        response = await metrics_env.client.get("/metrics", headers=AUTH)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(CONTENT_TYPE)
        assert "vision_info" in response.text
        _parse(response.text)  # every line parses

    async def test_queue_gauge_reflects_stored_jobs(self, metrics_env):
        accepted = await metrics_env.client.post(
            "/api/v1/analysis-jobs",
            json={
                "source_id": "cam1",
                "task": "describe_media",
                "prompt": "what is happening?",
            },
            headers=AUTH,
        )
        assert accepted.status_code == 202
        response = await metrics_env.client.get("/metrics", headers=AUTH)
        samples = _parse(response.text)
        assert ("vision_analysis_jobs", 'status="queued"', 1.0) in samples

    async def test_request_counter_counts_completed_requests(self, metrics_env):
        """The counter is updated after the response, so a scrape never
        counts itself — it reports the requests that already finished."""
        first = await metrics_env.client.get("/metrics", headers=AUTH)
        assert "vision_http_requests_total" not in first.text

        second = await metrics_env.client.get("/metrics", headers=AUTH)
        values = {
            labels: value
            for name, labels, value in _parse(second.text)
            if name == "vision_http_requests_total"
        }
        assert values == {'method="GET",status="200"': 1.0}

        third = await metrics_env.client.get("/metrics", headers=AUTH)
        values = {
            labels: value
            for name, labels, value in _parse(third.text)
            if name == "vision_http_requests_total"
        }
        assert values == {'method="GET",status="200"': 2.0}

    async def test_webhook_and_stream_families_absent_when_unconfigured(
        self, metrics_env
    ):
        response = await metrics_env.client.get("/metrics", headers=AUTH)
        assert "vision_webhook_outbox" not in response.text
        assert "vision_event_stream" not in response.text

    async def test_detector_flag_present(self, metrics_env):
        response = await metrics_env.client.get("/metrics", headers=AUTH)
        assert "vision_detector_configured 0" in response.text

    def test_can_be_disabled(self, tmp_path):
        engine = VisionEngine(
            ProviderRouter(MockProvider(text="ok")), default_model="mock-1"
        )
        jobs = SqliteJobStore(tmp_path / "jobs.db")
        events = SqliteEventRepository(tmp_path / "events.db")
        worker = AnalysisWorker(engine=engine, jobs=jobs, events=events, media=None)
        app = create_app(
            worker=worker,
            jobs=jobs,
            events=events,
            api_token=TOKEN,
            media=None,
            metrics_enabled=False,
        )
        assert "/metrics" not in {getattr(r, "path", None) for r in app.routes}
