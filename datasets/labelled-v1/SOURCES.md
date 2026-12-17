# labelled-v1 — image sources

All five base photos are sample images bundled with **scikit-image**
(BSD-3-Clause), pulled at build time by `scripts/build_labelled_set.py`
(`skimage.data`). They are public-domain / package-included samples:

| id        | skimage function    | subject                     |
|-----------|---------------------|-----------------------------|
| astronaut | `data.astronaut()`  | Eileen Collins (NASA photo) |
| camera    | `data.camera()`     | photographer with camera    |
| chelsea   | `data.chelsea()`    | close-up cat face           |
| coffee    | `data.coffee()`     | espresso cup on saucer      |
| horse     | `data.horse()`      | horse silhouette            |

The tracking sequences are **synthetic transforms** of the same photos
(see the builder): `horse-motion` translates the silhouette 8 px per
frame, `astronaut-occlusion` paints a growing gray occluder over the
torso while the ground-truth box stays fixed.

Ground-truth boxes in `annotations.json` were drawn by hand from the
rendered images (±2–3 % expected). Regenerate everything with:

```bash
python scripts/build_labelled_set.py          # rebuild images + JSON
python scripts/build_labelled_set.py --check  # verify no drift
```

Images and sequence frames are gitignored (regenerable); only this
file, the builder, and `annotations.json` are committed.

**Limitations (v1):** 5 images, 2 synthetic sequences — no crowded
scenes, no real night footage, no camera-motion sequences yet; boxes
are single-annotator estimates without IoU agreement scoring. The set
is a smoke-test validation set, not a benchmark suite.
