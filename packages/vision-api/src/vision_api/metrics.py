"""Prometheus exposition for the vision platform (V-22).

The blueprint deferred "metrics" to a later phase; the platform already
computes everything a scrape needs for health/queue/backlog reporting,
so this module renders it in the Prometheus text format
(``text/plain; version=0.0.4``) instead of inventing a second payload
shape. Grafana/Prometheus/VictoriaMetrics can then scrape the same
counters ``/api/v1/health`` and ``/api/v1/webhook-outbox`` report.

Design rules:

- **No new dependency.** The format is a few lines of text; a client
  library would add weight to an image that must stay small.
- **Bounded cardinality.** Label values come from fixed enums (job
  status, outbox state, camera state, HTTP status, method). Nothing
  user-supplied (camera ids, event ids, URLs) becomes a label — that is
  how metrics endpoints turn into memory leaks.
- **Counters stay in-process.** ``vision_http_requests_total`` counts
  what this process served since start (restarts reset it); the gauge
  families are read from the stores at scrape time.
- **Failures degrade, never 500.** A store that is down yields no
  samples for that family, and the rest of the scrape still succeeds —
  a scrape endpoint that errors is worse than one that is incomplete.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

__all__ = [
    "CONTENT_TYPE",
    "RequestCounter",
    "format_metric",
    "render_metrics",
]

#: Prometheus text exposition content type (version pinned by the spec).
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

_STATUS_LABELS = {
    "ok": 1.0,
    "error": 0.0,
}


def _escape(value: str) -> str:
    """Escape a label value per the exposition format."""
    return value.replace("\\", r"\\").replace("\n", r"\n").replace('"', r"\"")


def _labels(items: Mapping[str, str] | None) -> str:
    if not items:
        return ""
    body = ",".join(f'{key}="{_escape(str(val))}"' for key, val in items.items())
    return f"{{{body}}}"


def format_metric(
    name: str, value: float | int, labels: Mapping[str, str] | None = None
) -> str:
    """One sample line: ``name{labels} value``.

    ``NaN``/``inf`` are rendered the way Prometheus expects them, and
    integral floats lose the trailing ``.0`` so the output stays
    readable and stable for tests.
    """
    if isinstance(value, float):
        if math.isnan(value):
            text = "NaN"
        elif math.isinf(value):
            text = "+Inf" if value > 0 else "-Inf"
        elif value.is_integer():
            text = str(int(value))
        else:
            text = repr(value)
    else:
        text = str(value)
    return f"{name}{_labels(labels)} {text}"


def _family(
    name: str, kind: str, help_text: str, samples: Iterable[str]
) -> list[str]:
    lines = [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"]
    lines.extend(samples)
    return lines


class RequestCounter:
    """In-process ``vision_http_requests_total`` by method and status.

    Only two dimensions, both bounded: HTTP methods and status codes.
    Paths are deliberately excluded — they would explode cardinality
    (event ids, camera ids) and are already visible in the audit log.
    """

    def __init__(self) -> None:
        self._counts: dict[tuple[str, str], int] = {}
        self._started = 0

    def record(self, method: str, status_code: int) -> None:
        key = (method.upper(), str(status_code))
        self._counts[key] = self._counts.get(key, 0) + 1
        self._started += 1

    @property
    def total(self) -> int:
        return self._started

    def samples(self) -> list[str]:
        return [
            format_metric(
                "vision_http_requests_total",
                count,
                {"method": method, "status": status},
            )
            for (method, status), count in sorted(self._counts.items())
        ]


def render_metrics(
    *,
    version: str = "0.0.0",
    health: Mapping[str, str] | None = None,
    jobs: Mapping[str, int] | None = None,
    outbox: Mapping[str, int] | None = None,
    stream: Mapping[str, int] | None = None,
    cameras: Mapping[str, int] | None = None,
    detector_configured: bool | None = None,
    requests: RequestCounter | None = None,
    extra: Iterable[str] = (),
) -> str:
    """Render every available family as Prometheus text (V-22).

    Each argument is optional: a family is emitted only when its data
    was collected, so a deployment without cameras or without webhooks
    simply has fewer series instead of zeros that look like failures.
    """
    lines: list[str] = []
    lines += _family("vision_info", "gauge", "Build information.", [
        format_metric("vision_info", 1, {"version": version})
    ])
    if health is not None:
        samples = [
            format_metric(
                "vision_component_up",
                _STATUS_LABELS.get(status, 0.0),
                {"component": component},
            )
            for component, status in sorted(health.items())
        ]
        lines += _family(
            "vision_component_up",
            "gauge",
            "1 when the component reported ok at scrape time, else 0.",
            samples,
        )
    if jobs is not None:
        lines += _family(
            "vision_analysis_jobs",
            "gauge",
            "Analysis jobs by status.",
            [
                format_metric("vision_analysis_jobs", count, {"status": status})
                for status, count in sorted(jobs.items())
            ],
        )
    if outbox is not None:
        lines += _family(
            "vision_webhook_outbox",
            "gauge",
            "Durable webhook outbox rows by state.",
            [
                format_metric("vision_webhook_outbox", count, {"state": state})
                for state, count in sorted(outbox.items())
            ],
        )
    if stream is not None:
        gauges = {
            "subscribers": ("vision_event_stream_subscribers", "gauge"),
            "queue_size": ("vision_event_stream_queue_size", "gauge"),
            "published": ("vision_event_stream_published_total", "counter"),
            "dropped": ("vision_event_stream_dropped_total", "counter"),
        }
        for key, (name, kind) in gauges.items():
            if key not in stream:
                continue
            help_text = {
                "subscribers": "Attached /api/v1/events/stream consumers.",
                "queue_size": "Per-subscriber frame buffer.",
                "published": "Events offered to the live stream.",
                "dropped": "Frames shed because a consumer fell behind.",
            }[key]
            lines += _family(
                name, kind, help_text, [format_metric(name, stream[key])]
            )
    if cameras is not None:
        lines += _family(
            "vision_cameras",
            "gauge",
            "Registered cameras by runtime state.",
            [
                format_metric("vision_cameras", count, {"state": state})
                for state, count in sorted(cameras.items())
            ],
        )
    if detector_configured is not None:
        lines += _family(
            "vision_detector_configured",
            "gauge",
            "1 when a local ONNX detection model is configured.",
            [format_metric("vision_detector_configured", int(detector_configured))],
        )
    if requests is not None and requests.total:
        # An empty counter family would still print HELP/TYPE; omit it
        # entirely until the process has actually served a request.
        lines += _family(
            "vision_http_requests_total",
            "counter",
            "HTTP requests served by this process, by method and status.",
            requests.samples(),
        )
    lines.extend(extra)
    return "\n".join(lines) + "\n"
