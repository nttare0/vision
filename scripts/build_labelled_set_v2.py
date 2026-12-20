#!/usr/bin/env python3
"""Build the representative labelled validation set v2 (roadmap V-17).

v1 (five sample photos) is a smoke set — this builder exists so no
production claim rests on it. v2 renders deterministic *composited*
scenes where ground truth is exact by construction: subject crops
from the scikit-image sample photos are pasted onto procedural or
photo-derived backgrounds at known boxes, then transformed per
condition (daylight, night, blur, occlusion, crowd, scale) without
ever moving the boxes the model must still find.

    python scripts/build_labelled_set_v2.py           # (re)build
    python scripts/build_labelled_set_v2.py --check   # verify determinism

Images and sequences are gitignored (regenerable); annotations.json,
SOURCES.md and this script are committed. The same ``render_image``
function feeds ``scripts/train_labelled_detector.py`` so training and
evaluation share one scene definition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "labelled-v2"
IMAGES = DATASET / "images"
SEQUENCES = DATASET / "sequences"
ANNOTATIONS = DATASET / "annotations.json"

BASE_SEED = 20261210
CANVAS = 640
CONDITIONS = ("day", "night", "blur", "occlusion", "crowd", "scale")
# Scenes 0..9 train, 10..13 are held out for evaluation (see SOURCES.md).
TRAIN_SCENES = tuple(range(10))
EVAL_SCENES = tuple(range(10, 14))
N_SCENES = len(TRAIN_SCENES) + len(EVAL_SCENES)  # scenes 0..13

# Label order is the model's class order — training and evaluation
# must both import CLASSES from here.
CLASSES = ("person", "cat", "horse", "cup")

# Subject crops (normalised xywh inside the source photo). The paste
# rectangle *is* the ground truth box, so crop precision only affects
# how well the subject fills its box, never the label geometry.
SUBJECT_SOURCES: dict[str, dict] = {
    "person": {"source": "astronaut", "xywh": [0.05, 0.0, 0.78, 1.0]},
    "cat": {"source": "chelsea", "xywh": [0.04, 0.04, 0.96, 0.96]},
    "horse": {"source": "horse", "xywh": [0.0, 0.0, 1.0, 1.0]},
    "cup": {"source": "coffee", "xywh": [0.24, 0.0, 0.74, 0.82]},
}


def _sources() -> dict[str, Image.Image]:
    from skimage import data

    def rgb(arr) -> Image.Image:
        img = Image.fromarray(arr)
        return img if img.mode == "RGB" else img.convert("RGB")

    return {
        "astronaut": rgb(data.astronaut()),
        "camera": rgb(data.camera()),
        "chelsea": rgb(data.chelsea()),
        "coffee": rgb(data.coffee()),
        "horse": rgb(data.horse()),
    }


def _crop(img: Image.Image, xywh: tuple[float, float, float, float]) -> Image.Image:
    w, h = img.size
    x, y, bw, bh = xywh
    return img.crop((int(x * w), int(y * h), int((x + bw) * w), int((y + bh) * h)))


def _procedural_background(rng: np.random.Generator, size: int = CANVAS) -> Image.Image:
    """Smooth gradient + blobby noise — a cheap 'different camera' look."""
    small = 16
    base = rng.uniform(40, 210, size=(small, small, 3))
    gradient = np.array(
        Image.fromarray(base.astype(np.uint8)).resize((size, size), Image.BICUBIC),
        dtype=np.float32,
    )
    # soft blobs
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    for _ in range(6):
        cx, cy = rng.uniform(0, 1, size=2)
        radius = rng.uniform(0.1, 0.4)
        color = rng.uniform(0, 255, size=3)
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius**2)))
        gradient = gradient * (1 - 0.5 * blob[..., None]) + color * 0.5 * blob[..., None]
    noise = rng.normal(0, 6, size=gradient.shape)
    return Image.fromarray(np.clip(gradient + noise, 0, 255).astype(np.uint8))


def _photo_background(rng: np.random.Generator, sources: dict[str, Image.Image]) -> Image.Image:
    """A heavily blurred sample photo as scene backdrop."""
    name = ("camera", "astronaut", "horse", "coffee")[int(rng.integers(0, 4))]
    img = sources[name].resize((CANVAS, CANVAS), Image.BICUBIC)
    return img.filter(ImageFilter.GaussianBlur(radius=18))


def _scene_rng(scene: int) -> np.random.Generator:
    return np.random.default_rng(BASE_SEED + scene * 1009)


def _paste_subjects(
    rng: np.random.Generator,
    bg: Image.Image,
    subjects: list[tuple[str, float, float, float]],
) -> tuple[Image.Image, list[dict]]:
    """Paste (label, cx, cy, scale) crops; return image + exact GT boxes."""
    out = bg.copy()
    boxes: list[dict] = []
    for label, cx, cy, scale in subjects:
        spec = SUBJECT_SOURCES[label]
        src = _crop(_SOURCES_CACHE[spec["source"]], tuple(spec["xywh"]))
        w = int(scale * CANVAS)
        h = max(8, int(w * src.size[1] / src.size[0]))
        patch = src.resize((w, h), Image.BICUBIC)
        # clamp inside the canvas so GT boxes are always valid 0..1
        w = min(w, CANVAS)
        h = min(h, CANVAS)
        x0 = int(np.clip(cx * CANVAS - w / 2, 0, CANVAS - w))
        y0 = int(np.clip(cy * CANVAS - h / 2, 0, CANVAS - h))
        out.paste(patch, (x0, y0))
        boxes.append(
            {
                "xywh": [
                    round(x0 / CANVAS, 6),
                    round(y0 / CANVAS, 6),
                    round(w / CANVAS, 6),
                    round(h / CANVAS, 6),
                ],
                "label": label,
            }
        )
    return out, boxes


def _random_layout(rng: np.random.Generator, condition: str) -> list[tuple[str, float, float, float]]:
    if condition == "crowd":
        n = int(rng.integers(5, 9))
        labels = list(CLASSES)
        return [
            (
                labels[int(rng.integers(0, len(labels)))],
                float(rng.uniform(0.1, 0.9)),
                float(rng.uniform(0.1, 0.9)),
                float(rng.uniform(0.10, 0.28)),
            )
            for _ in range(n)
        ]
    n = int(rng.integers(1, 4))
    out = []
    for _ in range(n):
        label = CLASSES[int(rng.integers(0, len(CLASSES)))]
        if condition == "scale":
            scale = float(rng.choice([rng.uniform(0.07, 0.12), rng.uniform(0.45, 0.65)]))
        else:
            scale = float(rng.uniform(0.15, 0.42))
        out.append(
            (
                label,
                float(rng.uniform(0.15, 0.85)),
                float(rng.uniform(0.15, 0.85)),
                scale,
            )
        )
    return out


def _apply_condition(img: Image.Image, condition: str, rng: np.random.Generator) -> Image.Image:
    if condition == "day":
        return img
    if condition == "night":
        arr = np.asarray(img, dtype=np.float32) * 0.32
        arr[..., 2] *= 1.15  # cool cast
        arr += rng.normal(0, 4, size=arr.shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if condition == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.5))
    # 'occlusion' is painted in render_image where the GT box is known.
    return img


# Scene definitions are pure functions of (scene, condition) so the
# trainer and the builder render identical images.
_SOURCES_CACHE: dict[str, Image.Image] = {}


def render_image(scene: int, condition: str) -> tuple[Image.Image, list[dict]]:
    """Render one labelled image → (image, boxes). Deterministic."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    if not 0 <= scene < N_SCENES:
        raise ValueError(f"scene {scene} outside 0..{N_SCENES - 1}")
    if not _SOURCES_CACHE:
        _SOURCES_CACHE.update(_sources())
    rng = _scene_rng(scene)
    bg = _photo_background(rng, _SOURCES_CACHE) if scene % 2 else _procedural_background(rng)
    # crowd scenes keep the layout fixed across conditions so the six
    # variants are comparable; other conditions re-roll per condition.
    # Paired conditions: day/night/blur/occlusion share one layout per
    # scene so only the transform differs; 'scale' and 'crowd' get their
    # own layout rules. zlib.crc32 (not hash()) — hash() is salted per
    # process and would break --check determinism.
    group = condition if condition in ("scale", "crowd") else "base"
    cond_id = zlib.crc32(group.encode()) % 97
    layout_rng = _scene_rng(scene * 7 + cond_id)
    layout = _random_layout(layout_rng, condition)
    img, boxes = _paste_subjects(rng, bg, layout)
    img = _apply_condition(img, condition, rng)
    if condition == "occlusion" and boxes:
        from PIL import ImageDraw

        x, y, w, h = boxes[0]["xywh"]
        draw = ImageDraw.Draw(img)
        x0, y0 = int(x * CANVAS), int(y * CANVAS)
        x1, y1 = int((x + w) * CANVAS), int((y + h) * CANVAS)
        ow = max(8, int((x1 - x0) * 0.45))
        oh = max(8, int((y1 - y0) * 0.7))
        ox = x0 + int(rng.uniform(0, max(1, (x1 - x0) - ow)))
        oy = y0 + int(rng.uniform(0, max(1, (y1 - y0) - oh)))
        draw.rectangle([ox, oy, ox + ow, oy + oh], fill=(120, 120, 120))
    return img, boxes


def _render_sequence(name: str) -> list[dict]:
    """Motion / occlusion sequences with stable track ids."""
    frames: list[dict] = []
    if name == "crowd-motion":
        rng = _scene_rng(77)
        bg = _procedural_background(rng)
        movers = [
            ("person", 0.25, 0.5, 0.22),
            ("cat", 0.6, 0.35, 0.18),
            ("horse", 0.5, 0.7, 0.3),
        ]
        for i in range(6):
            shifted = [
                (lbl, cx + 0.03 * i, cy, scale) for lbl, cx, cy, scale in movers
            ]
            img, boxes = _paste_subjects(rng, bg, shifted)
            for bi, box in enumerate(boxes):
                box["track"] = f"m{bi + 1}"
            frames.append((img, boxes))
    elif name == "night-motion":
        rng = _scene_rng(78)
        if not _SOURCES_CACHE:
            _SOURCES_CACHE.update(_sources())
        bg = _photo_background(rng, _SOURCES_CACHE)
        for i in range(6):
            img, boxes = _paste_subjects(
                rng, bg, [("person", 0.3 + 0.08 * i, 0.5, 0.3)]
            )
            img = _apply_condition(img, "night", rng)
            boxes[0]["track"] = "n1"
            frames.append((img, boxes))
    elif name == "occlusion-grow":
        rng = _scene_rng(79)
        bg = _procedural_background(rng)
        from PIL import ImageDraw

        for i in range(6):
            img, boxes = _paste_subjects(rng, bg, [("person", 0.5, 0.5, 0.45)])
            boxes[0]["track"] = "o1"
            if i:
                x, y, w, h = boxes[0]["xywh"]
                draw = ImageDraw.Draw(img)
                x0, y0 = int(x * CANVAS), int(y * CANVAS)
                x1, y1 = int((x + w) * CANVAS), int((y + h) * CANVAS)
                frac = 0.15 * i
                draw.rectangle(
                    [x0, y0, x0 + int((x1 - x0) * frac), y1],
                    fill=(120, 120, 120),
                )
            frames.append((img, boxes))
    else:
        raise ValueError(f"unknown sequence {name!r}")
    return frames


SEQUENCE_NAMES = ("crowd-motion", "night-motion", "occlusion-grow")


def _write_png(path: Path, img: Image.Image) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict[str, str]:
    hashes: dict[str, str] = {}
    images = []
    for scene in range(N_SCENES):
        for condition in CONDITIONS:
            img, boxes = render_image(scene, condition)
            rel = f"images/scene{scene:02d}_{condition}.png"
            hashes[rel] = _write_png(IMAGES / f"scene{scene:02d}_{condition}.png", img)
            images.append(
                {
                    "id": f"scene{scene:02d}_{condition}",
                    "file": rel,
                    "condition": condition,
                    "split": "train" if scene in TRAIN_SCENES else "eval",
                    "boxes": boxes,
                }
            )

    sequences = []
    for name in SEQUENCE_NAMES:
        frames_out = []
        for i, (img, boxes) in enumerate(_render_sequence(name)):
            rel = f"sequences/{name}_{i}.png"
            hashes[rel] = _write_png(SEQUENCES / f"{name}_{i}.png", img)
            frames_out.append({"file": rel, "boxes": boxes})
        sequences.append({"id": name, "frames": frames_out})

    data = {
        "name": "labelled-v2",
        "images": images,
        "sequences": sequences,
        "classes": list(CLASSES),
        "notes": (
            "Deterministic composited scenes: subject crops from "
            "scikit-image samples pasted at exact boxes, transformed "
            "per condition (day/night/blur/occlusion/crowd/scale). "
            "Scenes 10-13 are held out from training. See SOURCES.md."
        ),
    }
    ANNOTATIONS.parent.mkdir(parents=True, exist_ok=True)
    ANNOTATIONS.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    hashes["annotations.json"] = hashlib.sha256(ANNOTATIONS.read_bytes()).hexdigest()
    return hashes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="rebuild and verify on-disk files match (drift → exit 1)",
    )
    args = parser.parse_args(argv)
    expected = build()
    if args.check:
        drift = [
            rel
            for rel, digest in expected.items()
            if not (DATASET / rel).is_file()
            or hashlib.sha256((DATASET / rel).read_bytes()).hexdigest() != digest
        ]
        if drift:
            print(f"DRIFT: {drift}", file=sys.stderr)
            return 1
        print(f"ok: {len(expected)} files match regeneration")
        return 0
    print(f"built {len(expected)} files under {DATASET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
