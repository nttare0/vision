# Event schema

The canonical unit of observation. Every domain emits the same contract;
storage, API and dashboards consume only this shape.

## Contract (`vision_contracts.Event`, schema_version `1.0`)

| Field | Type | Notes |
|---|---|---|
| `event_id` | str (uuid) | Identity; ingest is idempotent on it |
| `source_id` | str | Camera / sensor / logical origin |
| `domain` | str | `universal` \| `traffic` \| `retail` \| `industrial` \| … |
| `event_type` | str | See catalog below |
| `started_at` / `ended_at` | datetime (UTC) | Window the event covers; `ended_at` may be null |
| `severity` | `debug` \| `info` \| `warning` \| `critical` | Violations/intrusions are `warning` |
| `summary` | str | One human sentence, names the method used |
| `metrics` | dict[str, float\|int] | Counts and scores only — never free text |
| `asset_refs` | list[str] | Media references (`asset://…`), never raw bytes |
| `detections` | list[object] | ONNX-path results: `label`, `confidence`, normalized `bbox`, optional `track_id` (empty for VLM tasks) |
| `provenance` | object | `pipeline_version`, optional `detector`, `model_provider`, `model_name` |
| `acked_at` / `acked_by` | datetime (UTC) / str \| null | Human acknowledgement (V-07); null = pending. Preserved across content replays and restarts |

Rules:

- **No raw frame bytes** in events or database rows — references only.
- **`calibrated: 0`** appears in metrics until camera calibration exists;
  uncalibrated measurements must say so in `summary`.
- Timestamps are timezone-aware; bucket keys use the sample's own timezone.
- **Acknowledgement is identity-level, not content-level**: re-emitting
  the same `event_id` (camera-window replay, edge re-sync) updates
  content but never clears `acked_at`/`acked_by`.
- **Notifications** (V-07): with `VISION_WEBHOOK_URL` set, events at
  or above the configured minimum severity are POSTed (full event
  JSON) after persistence — bounded, best-effort, never on the
  deterministic critical path.

## Event catalog

| Domain | `event_type` | Key metrics | Emitted by |
|---|---|---|---|
| any | *the task name* (the request's `task`) | per task | `AnalysisWorker` on job completion — `event_id` = the request id (one event per request, retries don't duplicate), `summary` = model output text, `asset_refs` = the request's media |
| any | `camera_observation` | `count.<label>` per window, `truncated` | `CameraManager` (V-04/V-13) — one event per time window **per session segment**; `event_id` = `cam:<camera_id>:w<epoch_bucket>:s<session_segment>` (restarts inside a bucket keep both rows; retried segments upsert); detections capped at 200 while counts stay exact; best-frame JPEG keyframe in `asset_refs` |
| `traffic` | `vehicle_count_interval` | per-class counts, per-direction counts, `calibrated` | `TrafficAnalyzer` |
| `retail` | `footfall_count` | `entries`, `exits`, `net` | `FootfallCounter` |
| `retail` | `queue_metrics` | `queue_length`, `avg_dwell_s` | `QueueEstimator` |
| `retail` | `busy_period` | `peak_count`, `busy_buckets`, `total` | `BusyPeriodAnalyzer` |
| `retail` | `shelf_change` | `score`, `threshold`, `changed` | `ShelfChangeDetector` |
| `retail` | `shelf_audit` | `score`, `changed` | `ShelfAuditor` (VLM description of what changed) |
| `industrial` | `ppe_compliance` | `persons`, `compliant`, `violations` | `PPChecker` |
| `industrial` | `zone_entry` | `entries`, `inside`, `entries_total` | `ZoneMonitor`, or a user `RuleEngine` rule (V-06) |
| `industrial` | `zone_exit` | `exits`, `inside` | `RuleEngine` (V-06/V-14) — per tracked object leaving the zone (untracked fallback: the zone becoming empty); id carries `:t<track>` when tracked |
| `any` | `line_cross` | `crossings`, plus one key per direction name | `RuleEngine` (V-06/V-14) — direction from line geometry, never an LLM; evaluated per tracked object (id carries `:t<track>`), aggregate fallback without track ids |
| `industrial` | `equipment_state` | `areas_checked`, `changed_areas`, `max_score` | `EquipmentStateMonitor` |
| `industrial` | `equipment_audit` | `max_score`, `changed_areas` | `EquipmentAuditor` (VLM description of what changed) |
| `industrial` | `inspection_completed` | `items`, `passed`, `failed`, `score` | `ChecklistRun` |

## Example

```json
{
  "event_id": "3f6a1c9e-8f2e-4a7a-9c3d-1b2e3d4f5a6b",
  "source_id": "camera.driveway",
  "domain": "traffic",
  "event_type": "vehicle_count_interval",
  "started_at": "2026-12-14T12:00:00+00:00",
  "ended_at": "2026-12-14T12:05:00+00:00",
  "severity": "info",
  "summary": "Vehicle count recorded (motion-detector/0.1.0, uncalibrated): 4 cars, 2 motorcycles.",
  "metrics": {"cars": 4, "motorcycles": 2, "calibrated": 0},
  "asset_refs": ["asset://camera.driveway/2026-12-14T120458Z.jpg"],
  "provenance": {"pipeline_version": "vision-traffic/0.1.0", "detector": "motion-detector/0.1.0"}
}
```

Validation: domain tests assert every emitted event against the contract
(`tests/test_vision_traffic.py`, `test_vision_retail.py`,
`test_vision_industrial.py`, `test_vision_worker.py`).
