# ADR-004: Local ONNX detection as an opt-in alternative to the VLM

- **Status**: accepted
- **Date**: 2026-12

## Context

Sending every frame to a vision-language model for object detection is
costly and unnecessary when a small local model can do it; the review
called for ONNX Runtime, vendor-neutral contracts and ByteTrack MOT.

## Decision

`vision-detect` (optional package) loads any local `.onnx` model
selected by output layout (`yolo` or `detr`), returns the shared
`Detection` contract and tracks objects with ByteTrack logic. The worker
routes `task=detect` to it **only** when `VISION_DETECTION_MODEL` is
set; otherwise the VLM path is untouched. Results ride on
`Event.detections` with `provenance.detector = "onnx"`.

## Consequences

- Zero provider cost/latency for detect jobs when configured; fully
  offline-capable (Ollama/LocalAI setups can stay local end-to-end).
- Model weights are the operator's responsibility — the repo ships only
  <1 KB toy fixtures for tests; accuracy/benchmarking runs against the
  real checkpoint via `python -m vision_detect.benchmark`.
- Adding a third output layout means a new decoder in
  `vision_detect.decoder`, not a contract change.
