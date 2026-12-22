# Model files, cards, and evaluation reports

This directory documents the detector `vision_detect` runs, how to
(regenerably) obtain it, and where the measured numbers live.

| File | What |
|------|------|
| [`tiny-trained.md`](tiny-trained.md) | Model card for the pinned production detector `models/tiny-trained.onnx` (provenance, sha256, interface, train/verify commands) |
| [`toy-fixtures.md`](toy-fixtures.md) | The tiny synthetic ONNX fixtures used by unit tests — plumbing only, **never** accuracy evidence |

Accuracy numbers are **not** stored here: they live in
[`../evaluation.md`](../evaluation.md) (human-readable, pinned) and
[`../evaluation-report.json`](../evaluation-report.json) (machine-readable).

> Historical note: an earlier card for YOLOv8n (AGPL, never bundled)
> and its v1-set report were removed — the weights are not acquirable
> on the allowed hosts and the model was never the pinned production
> detector. Everything they claimed is superseded by the files above.

## Standing rules

1. **Weights are never bundled.** The card gives the training command
   plus a sha256 to verify with `--verify-sha256`. CI and the default
   image ship without weights; tests that need the real model skip
   when it is absent.
2. **Every number cites its report.** Accuracy/latency claims must
   come from a committed `eval`/report JSON (model + dataset +
   environment pinned inside). Toy-fixture tests prove code paths,
   not accuracy.
3. **Reproduce a report:**

   ```bash
   # 1. train the weights (see the model card) into models/
   python scripts/build_labelled_set_v2.py --check
   PYTHONPATH=packages/vision-detect/src python -m vision_detect.evaluate \
       --model models/tiny-trained.onnx \
       --dataset datasets/labelled-v2 \
       --labels person,cat,horse,cup \
       --conf 0.7 --split eval \
       --verify-sha256 <sha256-from-card> \
       --report /tmp/report.json
   ```
