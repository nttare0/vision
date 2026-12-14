# vision-traffic

Traffic domain module (blueprint §6.3): **vehicle detection, tracking and
directional counting** — the first traffic milestone, producing deterministic
metrics only (never LLM-invented counts).

- **`ObjectDetector` protocol** + `MotionDetector` (frame-difference blobs
  with configurable size-based classification) and `SequenceDetector`
  (scripted detections for controlled validation runs)
- **`CentroidTracker`** — stable track IDs across frames with miss tolerance
- **`CountingLine`** — virtual lines with configurable direction names;
  crossing direction derived from geometry (normalized coordinates)
- **`TrafficAggregator`** — counts grouped per minute, line, direction and
  vehicle class; CSV export and expected-vs-actual validation issues
- **`TrafficAnalyzer`** — detect → track → count → aggregate, and
  `vehicle_count_interval` events matching the blueprint's event example

Deliberately deferred: queue/congestion indicators, camera calibration and
speed estimation (blueprint: no speed display until calibration passes),
LLM summaries, dashboards.
