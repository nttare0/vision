# Model card — YOLOv8n (ONNX, COCO-80)

## Identity

| Field | Value |
|-------|-------|
| Architecture | YOLOv8n, 640×640, single output (`output0`) |
| File | `models/yolov8n.onnx` (**not committed** — gitignored) |
| Size | 12,821,996 bytes |
| sha256 | `505648ada344cd9f3f31e51d49c489c070819bc96cc758258a8fd51488e00579` |
| Weights license | **AGPL-3.0** (Ultralytics YOLOv8) — reason the file is not bundled |
| Acquisition package license | MIT (`node-red-contrib-yolov8` npm package that transports the file) |

## Acquisition (no bundling)

```bash
curl -sL https://registry.npmjs.org/node-red-contrib-yolov8/-/node-red-contrib-yolov8-0.1.0.tgz \
  | tar xz package/lib/model/yolov8n.onnx --strip-components=3
mkdir -p models && mv yolov8n.onnx models/
echo "505648ada344cd9f3f31e51d49c489c070819bc96cc758258a8fd51488e00579  models/yolov8n.onnx" | sha256sum -c -
```

Verify at evaluation time instead with `--verify-sha256` (the CLI
fails on mismatch). Redistribution of the weights themselves is
subject to Ultralytics' AGPL-3.0 — this repository deliberately does
not redistribute them.

## Interface

- **Input** `images`: `float32[1,3,640,640]`, RGB, 0..1, aspect-preserving
  letterbox with gray-114 padding (`vision_detect.preprocess.letterbox`).
- **Output** `output0`: `float32[1,84,8400]` = 4 box values
  (**center-x, center-y, width, height in input-space pixels**) + 80
  class scores. The decoder detects pixel-space vs normalized boxes
  and divides by the input size (`decode_yolo(..., input_size=…)`).
- **Class map**: `vision_detect.labels.COCO_LABELS` (80 classes,
  official COCO order).
- **Boxes out**: top-left normalized `xywh` per `vision_contracts.BoundingBox`
  (`unletterbox_cxcywh` converts centers → corners and undoes letterbox).
- **Postprocess**: score ≥ `conf_threshold` (default 0.35), IoU-NMS
  0.45 (`vision_detect.decoder`).

## Measured results

Report: [`eval-yolov8n-labelled-v1.json`](eval-yolov8n-labelled-v1.json)
(dataset `labelled-v1`, tree `8ab56a351630…`; hardware/environment
pinned inside the JSON).

| Metric | Value |
|--------|-------|
| mAP50 | **0.7500** |
| mAP50–95 | **0.6062** |
| Precision @0.35 | **1.0000** |
| Recall @0.35 | **0.8000** |
| Per-class AP50 | cat 1.0 · cup 1.0 · person 1.0 (2 imgs) · **horse 0.0** |
| Tracking (horse-motion, synthetic translation) | IDF1 0.0 · MOTA 0.0 · IDSW 0 |
| Tracking (astronaut-occlusion, synthetic occluder) | IDF1 0.4444 · MOTA −0.6667 · IDSW 0 |
| Latency (CPU, 30 iters) | mean 76.75 ms · p95 97.70 ms (13.0 fps) · 76.73 ms CPU/detect |
| Peak RSS | 211.8 MiB (process, includes runtime) |
| End-to-end (5 imgs + 2 seqs + metrics + bench) | see `end_to_end_seconds` in report |

Environment for that run is inside the report (`environment` block:
Python, platform, CPU model, core count, ONNX Runtime version).

## Honest limitations

- **Horse = 0.0 AP50.** The dataset's horse is a black silhouette on
  white; best score at conf 0.01 is 0.151 — far below the 0.35
  operating point. Real failure, kept in the set deliberately.
- **Occlusion duplicates.** On synthetic occlusion frames the model
  emits duplicate `person` boxes → MOTA −0.667 (counting metric
  punishes FP), IDF1 0.444.
- **Dataset = 5 hand-labelled images + 2 synthetic sequences.**
  Single annotator, no IoU-agreement study, no crowded crossings, no
  real night footage, no camera-motion sequences (see
  `datasets/labelled-v1/SOURCES.md`). Suitable for regression smoke
  tests, **not** for production-readiness claims.
- Latency is single-image CPU in this sandbox's environment — your
  numbers will differ; re-run the report on your hardware.
