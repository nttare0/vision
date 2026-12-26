# Model card — tiny-trained (ONNX, 4-class, 320×320)

## Identity

| Field | Value |
|-------|-------|
| Architecture | TinyDetector (stride-8, 40×40 grid), 320×320, decode inside the graph (`DecodedWrapper`) |
| File | `models/tiny-trained.onnx` (**not committed** — gitignored; regenerate with the trainer) |
| Size | 859 KB |
| sha256 | `c7d30427d96dbd410f669c19bfed4dc491d520fc3ccb6f85862a1ad568b837ec` |
| Classes | `person`, `cat`, `horse`, `cup` — **order matters**, pass `--labels person,cat,horse,cup` to the eval CLI |
| Production interface | `OnnxDetector(layout="yolo", …)` — the same path `scripts/train_labelled_detector.py::validate_onnx` exercises |
| Decode | **class-agnostic NMS** — `nms_class_agnostic=True`, or `VISION_DETECTION_NMS=agnostic` in the API/worker; the head is multi-label, per-class NMS leaves cross-class duplicates (see `../evaluation.md` § NMS mode) |
| Operating point | conf **0.70** for recall-first (P 0.204 / R 0.667); conf **0.85** for max F1 (P 0.681 / R 0.464). Both measured — see the sweep table in `../evaluation.md` |
| License | Apache-2.0 (repository license); training data are synthetic renders (`../../datasets/labelled-v2/SOURCES.md`) |

## Acquisition (train — weights are never bundled)

```bash
# probe first (~40 s CPU), then the canonical run (~470 s CPU):
python scripts/train_labelled_detector.py --iters 80 --seed 7
python scripts/train_labelled_detector.py --iters 500 --seed 7   # → models/tiny-trained.{onnx,pt}

# the sha must match the pin in ../evaluation.md (or refresh pins together):
echo "c7d30427d96dbd410f669c19bfed4dc491d520fc3ccb6f85862a1ad568b837ec  models/tiny-trained.onnx" | sha256sum -c -
```

`--augment` (random flip + crop, including object-free crops) exists as
an opt-in alternative: it trades precision for recall and does **not**
beat this model at the pinned operating points — the measurements and
the conclusion are in `../evaluation.md` § Experiment.

Training needs the torch stack (see `../evaluation.md` environment
pins). A different environment yields a different sha — when that
happens, refresh `../evaluation.md` and `../evaluation-report.json`
**together** (release checklist §2.4).

## Evaluation

All accuracy/latency claims live in [`../evaluation.md`](../evaluation.md)
and [`../evaluation-report.json`](../evaluation-report.json) — model
sha, dataset tree hash, and environment are pinned inside. Reproduce:

```bash
python scripts/build_labelled_set_v2.py --check
PYTHONPATH=packages/vision-detect/src python -m vision_detect.evaluate \
    --model models/tiny-trained.onnx \
    --dataset datasets/labelled-v2 \
    --labels person,cat,horse,cup \
    --conf 0.7 --split eval --nms agnostic --sweep \
    --verify-sha256 c7d30427d96dbd410f669c19bfed4dc491d520fc3ccb6f85862a1ad568b837ec
```

Never cite this card itself for accuracy — cite the report.

## Limitations

Synthetic-only data, no real cameras; per-class/per-condition
breakdown and the full limitation list are in `../evaluation.md`.
Remaining false positives are background responses, not duplicates —
the confidence threshold is the current lever (the sweep table shows
the exact trade-off); training a sharper background class is the next
model-side improvement.
