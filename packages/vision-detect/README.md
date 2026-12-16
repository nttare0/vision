# vision-detect

Local object detection for the vision platform: any exported ONNX
detection model, decoded to the shared `vision_contracts.Detection`
shape, with optional ByteTrack multi-object tracking. Inference runs on
this machine via ONNX Runtime — nothing here talks to a cloud provider.

## Install

```bash
pip install ./packages/vision-contracts   # local sibling, not on PyPI
pip install ./packages/vision-detect
```

Dependencies (numpy, scipy, onnxruntime, pillow) come from the package
metadata; `vision_contracts` must be installed from this repository
first (the Docker `detect` target and the test suite do this for you).
The package is not on PyPI yet.

## Usage

```python
from vision_detect import ByteTracker, DetectionPipeline, OnnxDetector

detector = OnnxDetector(
    "models/yolo.onnx",
    layout="yolo",                     # or "detr"
    labels=["person", "car"],          # None → COCO classes
    input_size=320,                    # None → read from the model
    conf_threshold=0.35,
)
pipeline = DetectionPipeline(detector, tracker=ByteTracker())
detections = pipeline.detect(png_bytes, frame_id="frame-1")
# [Detection(frame_id=..., label=..., confidence=..., bbox=..., track_id=...)]
annotated = pipeline.annotate(png_bytes, detections)  # boxes + labels PNG
```

`detector.verify()` opens the model eagerly and returns a summary
(`model`, `layout`, `input_size`, `outputs`) or raises — the platform
runs it at startup so a bad model fails fast instead of at the first job.

## Model formats

| `layout` | Output head | Notes |
| --- | --- | --- |
| `yolo` | raw `[1, 4+nc, N]` scores | class-aware NMS applied here |
| `detr` | set prediction (`scores`, `labels`, `boxes` by name) | no NMS |

Models are plain `.onnx` files (YOLOv8/v11 exports, RF-DETR, …). No
weights are bundled with this repository — acquire them yourself and
check the model's license. The input must be a fixed-size image tensor
(`[1, 3, H, W]`); dynamic-shape exports need `input_size` passed
explicitly.

## Platform configuration

The API/worker reads these environment variables (see `deploy/env.example`):

- `VISION_DETECTION_MODEL` — path to the `.onnx` file (enables the local path)
- `VISION_DETECTION_LAYOUT` — `yolo` (default) | `detr`
- `VISION_DETECTION_LABELS` — comma-separated class names
- `VISION_DETECTION_INPUT_SIZE` — e.g. `320`
- `VISION_DETECTION_CONF` — confidence threshold (default `0.35`)

## Benchmark

Latency benchmark (synthetic frame by default, `--image` for a real one;
labels are required for non-COCO models):

```bash
python -m vision_detect.benchmark --model models/yolo.onnx --labels person,car
python -m vision_detect.benchmark --model models/yolo.onnx --image frame.png --iterations 50
```

Latency only — accuracy (precision/recall/mAP, tracking IDF1) needs a
labelled dataset and is not claimed by this tool.

## License

Apache-2.0 (same as the repository). Model weights have their own
licenses — audit them separately.
