#!/usr/bin/env python3
"""Build the labelled validation set v1 (roadmap step 5).

Sources are bundled ``scikit-image`` sample images (BSD-3 licensed
package; the individual photos are public-domain / package-included
samples — see datasets/labelled-v1/SOURCES.md). The script
materializes RGB PNGs plus two synthetic tracking sequences and writes
``annotations.json`` with hand-drawn boxes (normalised xywh). Images
are regenerable and gitignored; only the script and annotations are
committed.

    python scripts/build_labelled_set.py            # (re)build
    python scripts/build_labelled_set.py --check    # verify determinism
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "labelled-v1"
IMAGES = DATASET / "images"
SEQUENCES = DATASET / "sequences"
ANNOTATIONS = DATASET / "annotations.json"

# Hand-drawn boxes (normalised xywh, top-left origin), drawn from the
# five source photos by inspection — see SOURCES.md for provenance.
IMAGE_BOXES: dict[str, list[dict]] = {
    "astronaut": [{"xywh": [0.05, 0.03, 0.68, 0.97], "label": "person"}],
    "camera": [{"xywh": [0.02, 0.13, 0.63, 0.87], "label": "person"}],
    "chelsea": [{"xywh": [0.02, 0.0, 0.96, 0.98], "label": "cat"}],
    "coffee": [{"xywh": [0.30, 0.05, 0.37, 0.67], "label": "cup"}],
    "horse": [{"xywh": [0.02, 0.03, 0.93, 0.94], "label": "horse"}],
}


def _sources() -> dict[str, object]:
    from skimage import data

    return {
        "astronaut": data.astronaut(),
        "camera": data.camera(),
        "chelsea": data.chelsea(),
        "coffee": data.coffee(),
        "horse": data.horse(),
    }


def _to_rgb(arr: np.ndarray) -> Image.Image:
    img = Image.fromarray(arr)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _translate(img: Image.Image, dx: int, dy: int, fill) -> Image.Image:
    """Translate content by (dx, dy) px, filling exposed edges."""
    canvas = Image.new("RGB", img.size, fill)
    canvas.paste(img, (dx, dy))
    return canvas


def _paint_rect(img: Image.Image, box_px: tuple[int, int, int, int], color) -> Image.Image:
    out = img.copy()
    from PIL import ImageDraw

    ImageDraw.Draw(out).rectangle(box_px, fill=color)
    return out


def _write_png(path: Path, img: Image.Image) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    sources = _sources()
    hashes: dict[str, str] = {}
    for name, arr in sources.items():
        hashes[f"images/{name}.png"] = _write_png(IMAGES / f"{name}.png", _to_rgb(arr))

    # Sequence 1 — camera motion: the horse silhouette slides right by
    # 8 px per frame (white fill matches the source background); GT
    # boxes translate with the content.
    horse = _to_rgb(sources["horse"])
    hw, hh = horse.size  # 400 × 328
    base_x, base_y, bw, bh = 0.02, 0.03, 0.93, 0.94
    motion_frames = []
    for i, dx in enumerate((0, 8, 16)):
        frame = _translate(horse, dx, 0, fill=(255, 255, 255))
        rel = f"sequences/horse_motion_{i}.png"
        hashes[rel] = _write_png(SEQUENCES / f"horse_motion_{i}.png", frame)
        motion_frames.append(
            {
                "file": rel,
                "boxes": [
                    {
                        "xywh": [round((base_x * hw + dx) / hw, 6), base_y, bw, bh],
                        "label": "horse",
                        "track": "h1",
                    }
                ],
            }
        )

    # Sequence 2 — occlusion: an occluder grows over the astronaut's
    # torso; the GT person box stays the full visible-through object.
    astro = _to_rgb(sources["astronaut"])
    aw, ah = astro.size  # 512 × 512
    occ_boxes = [
        None,  # clean frame
        (int(0.10 * aw), int(0.55 * ah), int(0.65 * aw), ah),
        (0, int(0.35 * ah), int(0.72 * aw), ah),
    ]
    occ_frames = []
    person = IMAGE_BOXES["astronaut"][0]
    for i, rect in enumerate(occ_boxes):
        frame = astro if rect is None else _paint_rect(astro, rect, (128, 128, 128))
        rel = f"sequences/astronaut_occlusion_{i}.png"
        hashes[rel] = _write_png(SEQUENCES / f"astronaut_occlusion_{i}.png", frame)
        occ_frames.append(
            {
                "file": rel,
                "boxes": [
                    {
                        "xywh": person["xywh"],
                        "label": "person",
                        "track": "p1",
                    }
                ],
            }
        )

    data = {
        "name": "labelled-v1",
        "images": [
            {"id": name, "file": f"images/{name}.png", "boxes": boxes}
            for name, boxes in IMAGE_BOXES.items()
        ],
        "sequences": [
            {"id": "horse-motion", "frames": motion_frames},
            {"id": "astronaut-occlusion", "frames": occ_frames},
        ],
        "notes": (
            "Hand-drawn boxes on scikit-image sample photos; sequences "
            "are synthetic translations/occluders of the same photos. "
            "See scripts/build_labelled_set.py and SOURCES.md."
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
        help="rebuild into memory and verify on-disk files match (drift → exit 1)",
    )
    args = parser.parse_args(argv)
    if args.check:
        expected = build()  # rebuild writes fresh files
        drift = [k for k, v in expected.items() if not _hash_existing(k, v)]
        if drift:
            print(f"DRIFT: {drift}", file=sys.stderr)
            return 1
        print(f"ok: {len(expected)} files match regeneration")
        return 0
    hashes = build()
    print(f"built {len(hashes)} files under {DATASET.relative_to(ROOT)}")
    return 0


def _hash_existing(rel: str, expected: str) -> bool:
    path = DATASET / rel
    if not path.is_file():
        return False
    return hashlib.sha256(path.read_bytes()).hexdigest() == expected


if __name__ == "__main__":
    raise SystemExit(main())
