# Model files, cards, and evaluation reports

This directory documents every detector used or referenced by
`vision_detect`, how to acquire it, and what measured (not claimed)
numbers exist for it.

| File | What |
|------|------|
| [`yolov8n.md`](yolov8n.md) | Model card for the real YOLOv8n ONNX (provenance, checksum, shapes, class map, measured results, limitations) |
| [`toy-fixtures.md`](toy-fixtures.md) | The tiny synthetic ONNX fixtures used by unit tests — plumbing only, **never** accuracy evidence |
| [`eval-yolov8n-labelled-v1.json`](eval-yolov8n-labelled-v1.json) | Machine-readable benchmark report: model sha256, dataset tree hash, hardware/software environment, accuracy, tracking, latency/CPU/RSS |

## Standing rules

1. **Weights are never bundled.** Each card gives an acquisition
   command plus a sha256 to verify with `--verify-sha256`. CI and the
   default image ship without weights; tests that need a real model
   skip when it is absent.
2. **Every number cites its report.** Accuracy/latency claims must
   come from a committed `eval-*.json` (model + dataset + environment
   pinned inside). Toy-fixture tests prove code paths, not accuracy.
3. **Reproduce an report:**

   ```bash
   # 1. acquire weights (see the model card) into models/
   python scripts/build_labelled_set.py            # materialize dataset
   PYTHONPATH=packages/vision-detect/src python -m vision_detect.evaluate \
       --model models/yolov8n.onnx \
       --dataset datasets/labelled-v1/annotations.json \
       --verify-sha256 <sha256-from-card> \
       --report /tmp/repro.json --benchmark-iterations 30
   ```

   Dataset images are regenerable (`build_labelled_set.py --check`
   proves no drift); the annotations and SOURCES.md are committed.
