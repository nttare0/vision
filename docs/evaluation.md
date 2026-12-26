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
| Decode | class-agnostic NMS, conf 0.70 (reference) · 0.85 (max F1) |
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

**Overall:** mAP50 **0.527** · mAP50–95 **0.301** · precision
**0.204** · recall **0.667** · 24 images, 69 GT instances.

Measured with **class-agnostic NMS** (V-20) at the reference
threshold; against the previous per-class decode the same checkpoint
gives mAP50 0.519 / precision 0.168 at identical recall — the fix is
worth +21 % precision for free. See
[NMS mode and operating point](#nms-mode-and-operating-point-v-20).

### Per class

| Class | AP50 | AP50–95 | Precision | Recall | Support |
|---|---|---|---|---|---|
| person | 0.647 | 0.398 | 0.310 | 0.750 | 24 |
| horse | 0.620 | 0.369 | 0.182 | 0.667 | 12 |
| cup | 0.592 | 0.287 | 0.350 | 0.700 | 20 |
| cat | 0.249 | 0.150 | 0.071 | 0.462 | 13 |

*(full metrics incl. tp/fp in the JSON report)*

### Per condition — the degradation curve this set exists to expose

| Condition | mAP50 | Precision | Recall | Reading |
|---|---|---|---|---|
| day | **0.875** | 0.214 | 1.000 | baseline |
| blur | **0.875** | 0.243 | 1.000 | mild Gaussian blur is free |
| crowd | 0.533 | 0.286 | 0.560 | multi-object scenes cost recall |
| night | 0.488 | 0.207 | 0.667 | −44 % vs day (brightness ×0.32) |
| occlusion | 0.389 | 0.135 | 0.556 | −56 % vs day (40–70 % occluder) |
| scale | 0.292 | 0.094 | 0.375 | tiny + huge objects hardest |

## NMS mode and operating point (V-20)

Two decode-side levers were measured on the pinned checkpoint; both
are properties of *how* the model is read, not of its weights, so
they apply without retraining.

**1. Class-agnostic NMS.** The trained head scores each class with an
independent sigmoid, so one object can come back once per plausible
class. Per-class NMS cannot remove those copies (different labels live
in different suppression groups). `nms(..., class_agnostic=True)` — or
`decode_yolo(..., class_agnostic_nms=True)`, `OnnxDetector(...,
nms_class_agnostic=True)`, `evaluate --nms agnostic` — collapses them
to the best label per box:

| Decode | Detections | TP | Duplicates | Spurious | Precision | Recall | mAP50 |
|---|---|---|---|---|---|---|---|
| per-class (previous) | 274 | 47 | 11 | 216 | 0.168 | 0.667 | 0.519 |
| **agnostic** | 226 | 47 | 6 | 173 | **0.204** | 0.667 | **0.527** |

Recall is unchanged (no true positive is lost) — the mode is the
default recommendation for *this* multi-label model. It stays opt-in
because single-label YOLO exports expect per-class NMS and two
different labels may legitimately share a box (person on a bike).

**2. Operating point.** The remaining false positives are background
responses, not duplicates: 173 of 226 detections have IoU < 0.5 with
any ground-truth box. They are mostly low-confidence, so the
confidence threshold is the lever. `evaluate --sweep` re-runs the
evaluation at each threshold (decode *and* NMS at that threshold) and
tags the max-F1 point:

| conf | Precision | Recall | F1 | mAP50 |
|---|---|---|---|---|
| 0.50 | 0.059 | 0.710 | 0.108 | 0.533 |
| 0.60 | 0.098 | 0.681 | 0.171 | 0.530 |
| 0.70 (reference) | 0.204 | 0.667 | 0.312 | 0.527 |
| 0.75 | 0.300 | 0.652 | 0.411 | 0.524 |
| 0.80 | 0.443 | 0.565 | 0.497 | 0.485 |
| **0.85 (max F1)** | **0.681** | 0.464 | **0.552** | 0.432 |
| 0.90 | 0.957 | 0.319 | 0.478 | 0.313 |
| 0.95 | 1.000 | 0.043 | 0.083 | 0.054 |

Read it as a budget, not a single number: a deployment that can
tolerate ~54 % missed objects gets **P 0.68** at conf 0.85; a
recall-first deployment (`alerts must not be missed`) keeps conf 0.70
and accepts P 0.20. The report JSON carries the whole table under
`operating_points` plus `recommended`, so the choice is reproducible
rather than folklore. The reference accuracy rows above stay pinned at
conf 0.70 for comparability with earlier revisions.

Both choices are deployable without code changes:

```bash
VISION_DETECTION_NMS=agnostic     # the recommended decode for this model
VISION_DETECTION_CONF=0.85        # max-F1 operating point (0.35 default)
```

The runtime defaults (`per-class`, `0.35`) stay conservative because
they must fit arbitrary user models; a deployment pinning
`tiny-trained` should set both.

## Tracking (eval sequences, IDF1 / MOTA / IDSW)

| Sequence | IDF1 | MOTA | IDSW | HOTA | DetA | AssA |
|---|---|---|---|---|---|---|
| crowd-motion (3 tracks) | 0.484 | −0.72 | 1 | 0.414 | 0.267 | 0.654 |
| night-motion (1 track) | 0.267 | −2.67 | 0 | 0.313 | 0.157 | 0.625 |
| occlusion-grow (1 track) | 0.121 | −8.67 | 0 | 0.142 | 0.044 | 0.456 |

**MOTA is strongly negative by design of the measurement:** MOTA
penalises every false positive linearly, and this from-scratch
baseline emits many confident background detections (precision
0.204). IDF1 stays positive — identities are mostly right when
objects are detected; HOTA's association term (AssA 0.63–0.65) says
the same thing while its detection term (DetA 0.04–0.27) carries the
detector's miss rate. ID switches ≤ 1 show the ByteTracker layer
itself is stable; the accuracy ceiling is the detector, not the
tracker.

**HOTA** (Luiten et al., IJCV 2021) is computed by
`vision_detect.metrics.evaluate_tracking` as the mean over
α ∈ {0.05 … 0.95} of √(DetA·AssA), with per-match association
Jaccard and LocA as the mean IoU of α-matches. It is printed by the
eval CLI and written to `--report` JSON as `hota`, `hota_det_a`,
`hota_ass_a`, `hota_loca` (hand-computed cases in
`tests/test_vision_metrics.py::TestHOTA`). The tracking table above *is*
the pinned report — HOTA is measured on the same three eval
sequences, not estimated.

## Performance (30 iterations, warm)

| Metric | Value |
|---|---|
| Latency mean / p95 | **12.2 ms / 14.1 ms** per frame |
| Throughput | **81.7 FPS** |
| CPU time per detect | 15.3 ms |
| Peak RSS | 144.4 MiB (whole process, incl. Python) |

Latency is measured with class-agnostic NMS (the recommended decode)
on the same 2-core Xeon host as the earlier pinned run — the 14.6 ms
figure in the previous revision was per-class NMS on a noisier host
sample; both are inside the same order of magnitude and neither is a
hardware guarantee.

## Experiment — crop/flip augmentation (V-21, not adopted)

The false positives above are background responses, so the obvious
next hypothesis was "show the model more background": the trainer gained
an opt-in `--augment` mode that randomly flips and crops each training
image (60–100 % of the frame). Crops that cut every object away become
pure-negative samples, which is the signal that should teach
suppression. Measured on the same eval split, same decode (agnostic
NMS), same sweep:

| Metric | Pinned model | `--augment` |
|---|---|---|
| mAP50 | 0.527 | **0.580** |
| mAP50–95 | 0.301 | 0.302 |
| Recall @ conf 0.70 | 0.667 | **0.754** |
| Precision @ conf 0.70 | **0.204** | 0.128 |
| Precision @ conf 0.85 | **0.681** | 0.433 |
| Best F1 (its own best conf) | 0.552 @ 0.85 | **0.620 @ 0.90** |
| HOTA (crowd / night / occlusion) | **0.415 / 0.313 / 0.142** | 0.321 / 0.242 / 0.157 |

**Verdict: not adopted as the pinned model.** The augmentation does what
it was designed to do — better ranking (mAP50 +10 %) and +9 points of
recall — but it also makes the model chattier: more low-confidence
background detections survive at moderate thresholds, so precision at
0.70/0.85 falls and tracking HOTA degrades, even though the max-F1 point
improves (0.620 vs 0.552).

What that tells us is more useful than the number: the false-positive
problem is **capacity/data limited**, not "the model never saw empty
frames". The shrunk detector has to represent both object appearance and
background texture in the same 48→96 channel stack; teaching it more
background does not create the capacity to separate them. A real fix
needs either more capacity, more/real training data, or a two-stage
proposal + classifier design — all of which are out of scope for a
sandbox with no external weights.

`--augment` stays available (and tested) for anyone retraining with
more data, and the pinned sha/report above are unchanged: this is a
recorded negative result, not a silent default change.

## What this report does NOT claim

- **No real-camera numbers.** No RTSP source, real night footage,
  lens noise, motion blur or rolling shutter is represented — the
  release gate (audit checklist D) still requires one real-camera
  report with model checksum, camera FPS, host hardware, latency and
  memory before any tag.
- **No production accuracy claim.** The baseline is trained from
  scratch on synthetic pastes with four classes; absolute mAP here
  bounds *pipeline* behaviour, not field accuracy. Precision at the
  reference point is 0.204 and reaches 0.68 only at max-F1
  (recall 0.46) — the honest framing is a precision/recall budget,
  not a single "precision" number. Retraining for sharper background
  rejection is future work (the remaining false positives are model
  responses, not harness artefacts).
- **NMS mode changes the numbers.** Everything above is class-agnostic
  NMS at conf 0.70; the per-class rows are kept in
  [the NMS table](#nms-mode-and-operating-point-v-20) so the
  comparison survives future edits.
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
