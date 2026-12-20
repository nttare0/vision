# labelled-v2 — representative evaluation set (V-17)

v1 (`../labelled-v1`) is a five-photo smoke set. **No production
claim rests on it**: v2 renders deterministic *composited* scenes
where ground truth is exact by construction, across six conditions
and a held-out split.

## What it contains

- **84 images** — 14 scenes × 6 conditions
  (`day`, `night`, `blur`, `occlusion`, `crowd`, `scale`), 640×640
- **Paired layouts**: `day`/`night`/`blur`/`occlusion` for a scene
  share one object layout, so condition deltas measure the transform,
  not a different scene. `crowd` (5–8 objects) and `scale` (tiny +
  huge objects) get their own layouts.
- **214+ ground-truth boxes** — the paste rectangle *is* the box, so
  labels are exact (no annotator IoU error)
- **3 tracking sequences × 6 frames** — `crowd-motion` (3 tracks),
  `night-motion` (darkened, 1 track), `occlusion-grow` (growing
  occluder, fixed box)
- **Splits**: scenes 0–9 → `train` (60 images), scenes 10–13 →
  `eval` (24 images). Evaluation runs on `eval` only.

## Sources

Subject crops come from the same scikit-image sample photos as v1
(BSD-3-Clause package; see `../labelled-v1/SOURCES.md` for
provenance): astronaut → `person`, chelsea → `cat`, horse →
`horse`, coffee → `cup`. Backgrounds are procedural (gradient +
blobs + noise) or heavily blurred sample photos. Transforms
(brightness, blur, occluders) are pure numpy/PIL.

## Reproduce

```bash
python scripts/build_labelled_set_v2.py          # rebuild images + JSON
python scripts/build_labelled_set_v2.py --check  # verify no drift
```

Images and sequences are gitignored; the builder, `annotations.json`
and this file are committed. `render_image(scene, condition)` is
imported by `scripts/train_labelled_detector.py` so training and
evaluation share one scene definition.

## Limitations (v2)

- **Synthetic**: pasted rectangular photo-cuts, not real camera
  footage — no motion blur, rolling shutter, lens noise, or real
  night lighting. Model performance here bounds *pipeline* behaviour,
  not production accuracy.
- **Four classes** limited by available sample subjects
  (`person, cat, horse, cup`) — no vehicles, no rare classes.
- **Exact-by-construction GT** means no annotator disagreement is
  modelled; occlusion keeps the full box (recall must survive it).
- The **model evaluated on this set is trained from scratch on the
  train scenes** (see `docs/evaluation.md` for weights, checksums and
  the honest numbers). Real-camera acceptance remains a release-gate
  item (audit checklist D).
