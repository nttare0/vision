# Toy fixtures — plumbing tests only

`tests/fixtures/toy_yolo.onnx` and `tests/fixtures/toy_detr.onnx` are
tiny synthetic networks (a few hundred parameters, generated in-repo)
that emit a **fixed** set of boxes regardless of input pixels:

- `toy_yolo.onnx` — input `float32[1,3,32,32]`; output `float32[1,7,4]`
  (rows-first YOLO-like: class-agnostic cxcywh + 3 class scores) with
  **normalized** boxes; labels via `labels=["person","car","dog"]`.
- `toy_detr.onnx` — DETR-style `scores`/`labels`/`boxes` outputs.

They exist so unit tests exercise letterbox → decode → NMS →
`BoundingBox` conversion, tracking, metrics, and the evaluation CLI
**without shipping any real weights** (licensing + repo size).

## Rules

1. **Never cite toy results as accuracy.** They pass deterministic
   hand-computed assertions (`tests/test_vision_detect.py`,
   `tests/test_vision_metrics.py`, `tests/test_vision_evaluate.py`) —
   that proves code correctness, not model quality.
2. Real-model tests skip automatically when `models/tiny-trained.onnx`
   is absent (CI has no weights by design; the card explains how to
   train them).
3. Any change to fixture geometry must update the hand-computed
   expectations in the same PR — do not "fix" tests to match output
   without re-deriving the numbers.
