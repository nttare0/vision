# Model evaluation — representative set, reproducible report (V-17)

**Verdict:** the platform now has a *representative*, fully
reproducible evaluation — 84 condition-varied images with exact
ground truth, a held-out split, pinned model/dataset checksums, and
per-condition metrics — so **no production claim rests on the
five-image smoke set** (`datasets/labelled-v1`). The numbers below
are a from-scratch baseline on synthetic scenes, *not* a production
accuracy claim; real-camera acceptance stays a release-gate item
(audit checklist D).

Raw machine-readable report: [`evaluation-report.json`](evaluation-report.json).

## Environment (pinned)

| Item | Value |
|---|---|
| Python | 3.11.2 |
| Platform | Linux 6.1.158 (glibc 2.36), x86_64 |
| CPU | Intel Xeon @ 2.60 GHz, 2 cores |
| onnxruntime | 1.32.0 |
| torch (training only) | 1.13.1+cu117 (CPU) |
| numpy | 1.26.4 |

## Model (pinned)

| Item | Value |
|---|---|
| File | `models/tiny-trained.onnx` (859 KB, opset 16, input `[1,3,320,320]`) |
| **sha256** | `c7d30427d96dbd410f669c19bfed4dc491d520fc3ccb6f85862a1ad568b837ec` |
| Architecture | 4-stage stride-8 conv backbone (48→96 ch, SiLU) + 1×1 head → decoded `[1, 4+nc, 1600]` (normalised cxcywh + per-class scores) |
| Classes | `person, cat, horse, cup` (dataset order) |
| Training | 500 iters × batch 6, Adam lr 1e-3 cosine, seed 7, focal BCE (γ=2, pos weight 10) + L1 box loss, 60 train scenes × 6 conditions |
| Epochs/wall | ~470 s CPU |

No pretrained weights were used: the sandbox cannot fetch any
(public weights live on hosts outside the network policy — GitHub
release assets and LFS objects are unreachable), so the baseline is
trained from scratch on the training split by
`scripts/train_labelled_detector.py`.

## Dataset (pinned)

| Item | Value |
|---|---|
| Set | `datasets/labelled-v2` — 84 images (14 scenes × 6 conditions) + 3 sequences × 6 frames |
| Ground truth | 235 boxes, exact by construction (paste geometry), 4 classes |
| Conditions | `day`, `night`, `blur`, `occlusion`, `crowd`, `scale` (paired layouts: day/night/blur/occlusion share one layout per scene) |
| Split | scenes 0–9 → train (60 images); scenes 10–13 → **eval (24 images, scored here)** |
| **tree sha256** | `69f852cd4dce7711…` (full value in the JSON report) |
| Provenance & limits | [`datasets/labelled-v2/SOURCES.md`](../datasets/labelled-v2/SOURCES.md) |

## Detection results (eval split, conf = 0.70, IoU 0.5 / 0.5:0.95)

**Overall:** mAP50 **0.519** · mAP50–95 **0.296** · precision
**0.168** · recall **0.667** · 24 images, 69 GT instances.

### Per class

| Class | AP50 | AP50–95 | Precision | Recall | Support |
|---|---|---|---|---|---|
| person | 0.644 | 0.396 | 0.254 | 0.750 | 24 |
| horse | 0.612 | 0.364 | 0.154 | 0.667 | 12 |
| cup | 0.588 | 0.285 | 0.269 | 0.700 | 20 |
| cat | 0.229 | 0.138 | 0.061 | 0.462 | 13 |

*(full metrics incl. tp/fp in the JSON report)*

### Per condition — the degradation curve this set exists to expose

| Condition | mAP50 | Precision | Recall | Reading |
|---|---|---|---|---|
| day | **0.833** | 0.164 | 1.000 | baseline |
| blur | **0.833** | 0.205 | 1.000 | mild Gaussian blur is free |
| crowd | 0.532 | 0.233 | 0.560 | multi-object scenes cost recall |
| night | 0.488 | 0.188 | 0.667 | −35 % vs day (brightness ×0.32) |
| occlusion | 0.347 | 0.104 | 0.556 | −58 % vs day (40–70 % occluder) |
| scale | 0.292 | 0.086 | 0.375 | tiny + huge objects hardest |

## Tracking (eval sequences, IDF1 / MOTA / IDSW)

| Sequence | IDF1 | MOTA | ID switches |
|---|---|---|---|
| crowd-motion (3 tracks) | 0.448 | −1.00 | 1 |
| night-motion (1 track) | 0.313 | −2.67 | 0 |
| occlusion-grow (1 track) | 0.121 | −8.67 | 0 |

**MOTA is strongly negative by design of the measurement:** MOTA
penalises every false positive linearly, and this from-scratch
baseline emits many confident background detections (precision
0.168). IDF1 stays positive — identities are mostly right when
objects are detected. ID switches ≤ 1 show the ByteTracker layer
itself is stable; the accuracy ceiling is the detector, not the
tracker.

**HOTA** (Luiten et al., IJCV 2021) is computed by
`vision_detect.metrics.evaluate_tracking` as the mean over
α ∈ {0.05 … 0.95} of √(DetA·AssA), with per-match association
Jaccard and LocA as the mean IoU of α-matches. It is printed by the
eval CLI and written to `--report` JSON as `hota`, `hota_det_a`,
`hota_ass_a`, `hota_loca` (hand-computed cases in
`tests/test_vision_metrics.py::TestHOTA`). The pinned report above
predates the field and picks it up on the next reproduce run — no
real-sequence HOTA number is claimed yet.

## Performance (30 iterations, warm)

| Metric | Value |
|---|---|
| Latency mean / p95 | **14.6 ms / 16.9 ms** per frame |
| Throughput | **68.3 FPS** |
| CPU time per detect | 16.5 ms |
| Peak RSS | 145.5 MiB (whole process, incl. Python) |

## What this report does NOT claim

- **No real-camera numbers.** No RTSP source, real night footage,
  lens noise, motion blur or rolling shutter is represented — the
  release gate (audit checklist D) still requires one real-camera
  report with model checksum, camera FPS, host hardware, latency and
  memory before any tag.
- **No production accuracy claim.** The baseline is trained from
  scratch on synthetic pastes with four classes; absolute mAP here
  bounds *pipeline* behaviour, not field accuracy. Precision at the
  operating point (0.168) is deliberately reported unvarnished —
  calibrating the detector for precision is future work.
- **HOTA is implemented but not yet in the pinned report** (see the
  tracking section): the formula is tested against hand-computed
  cases, but no real-sequence HOTA number is claimed until the next
  reproduce run refreshes `evaluation-report.json`.
- **`labelled-v1` (five images) is not used for any number above**;
  it remains a smoke set for harness regression only.
- Dataset GT is exact-by-construction (paste geometry) — no
  annotator disagreement is modelled.

## Reproduce (fully deterministic)

```bash
# 1. rebuild the dataset (gitignored images; --check verifies drift)
python scripts/build_labelled_set_v2.py --check

# 2. retrain (seed 7 → same weights → same sha256 as pinned above)
python scripts/train_labelled_detector.py --iters 500 --seed 7 \
    --out models/tiny-trained.onnx

# 3. evaluate through the production detector path
python -m vision_detect.evaluate \
    --model models/tiny-trained.onnx \
    --dataset datasets/labelled-v2/annotations.json \
    --labels person,cat,horse,cup \
    --split eval --conf 0.7 \
    --verify-sha256 c7d30427d96dbd410f669c19bfed4dc491d520fc3ccb6f85862a1ad568b837ec \
    --report docs/evaluation-report.json
```

`--verify-sha256` fails the run if the model file differs from the
pinned checksum; `--min-map50` turns the run into a CI-style gate
(exit 3 below threshold). Harness unit tests:
`tests/test_vision_evaluate.py`, `tests/test_build_labelled_set_v2.py`.
