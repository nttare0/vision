#!/usr/bin/env python3
"""Train a small YOLO-layout detector on labelled-v2 scenes (V-17).

The repo ships no pretrained weights (network policy + licensing), so
the representative evaluation trains a compact detector from scratch
on the *train* scenes of ``datasets/labelled-v2`` and evaluates the
exported ONNX on the held-out *eval* scenes through the exact
production path (``OnnxDetector`` → decoder → metrics).

    python scripts/train_labelled_detector.py --iters 500
    python scripts/train_labelled_detector.py --iters 500 \
        --out models/tiny-trained.onnx

Output contract matches ``vision_detect.decode_yolo``: a fixed
``[1, 4+nc, G*G]`` tensor of **normalised** cxcywh boxes + per-class
scores. Everything is seeded; the report in docs/evaluation.md pins
the resulting sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_labelled_set_v2 as builder  # noqa: E402

INPUT_SIZE = 320
GRID = 40  # stride 8 at 320 px


class TinyDetector(nn.Module):
    """3-stage stride-8 backbone + 1×1 head → [B, 4+nc, G*G]."""

    def __init__(self, n_classes: int, width: int = 48) -> None:
        super().__init__()
        self.n_classes = n_classes
        w = width
        self.backbone = nn.Sequential(
            nn.Conv2d(3, w, 3, stride=2, padding=1),
            nn.BatchNorm2d(w),
            nn.SiLU(inplace=True),
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(w * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(w * 2, w * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(w * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(w * 2, w * 2, 3, padding=1),
            nn.BatchNorm2d(w * 2),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Conv2d(w * 2, 4 + n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        out = self.head(feat)  # [B, 4+nc, G, G]
        return out.flatten(-2)  # [B, 4+nc, G*G]


def decode(raw: torch.Tensor) -> torch.Tensor:
    """Cell logits → normalised cxcywh + class probs, [B, 4+nc, N]."""
    b, c, n = raw.shape
    g = GRID
    assert n == g * g
    boxes = raw[:, :4]
    cls = raw[:, 4:]
    col = torch.arange(g, device=raw.device).repeat(g)
    row = torch.arange(g, device=raw.device).repeat_interleave(g)
    cx = (torch.sigmoid(boxes[:, 0]) + col) / g
    cy = (torch.sigmoid(boxes[:, 1]) + row) / g
    w = torch.sigmoid(boxes[:, 2])
    h = torch.sigmoid(boxes[:, 3])
    out = torch.stack([cx, cy, w, h], dim=1)
    return torch.cat([out, torch.sigmoid(cls)], dim=1)


def assign_targets(boxes: list[dict], n_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """→ (box_targets [4,N], cls_targets [nc,N]) for one image."""
    box_t = torch.zeros(4, GRID * GRID)
    cls_t = torch.zeros(n_classes, GRID * GRID)
    best_area: dict[int, float] = {}
    for b in boxes:
        x, y, w, h = b["xywh"]
        cx, cy = x + w / 2, y + h / 2
        col = min(GRID - 1, max(0, int(cx * GRID)))
        row = min(GRID - 1, max(0, int(cy * GRID)))
        idx = row * GRID + col
        area = w * h
        if idx in best_area and best_area[idx] >= area:
            continue  # one object per cell: keep the larger
        best_area[idx] = area
        box_t[:, idx] = torch.tensor([cx, cy, w, h])
        cls_t[:, idx] = 0.0
        cls_t[builder.CLASSES.index(b["label"]), idx] = 1.0
    return box_t, cls_t


def _augment(
    tensor: torch.Tensor, boxes: list[dict], rng: np.random.Generator
) -> tuple[torch.Tensor, list[dict]]:
    """Random flip + crop for one training image (V-21).

    Two effects matter for the false-positive problem measured in
    docs/evaluation.md:

    - a crop of 60–100 % keeps objects at different scales and
      positions, so the head cannot rely on absolute geometry;
    - a crop can contain **no objects at all**. Those samples carry a
      supervised "stay quiet" signal (all cells negative), which is
      exactly what the model was missing: its errors were background
      responses, not duplicate boxes.

    Boxes are clipped to the crop and dropped when their visible area
    collapses. The crop is resampled back to ``INPUT_SIZE`` so the
    model always sees the same tensor shape.
    """
    if rng.random() < 0.5 and boxes:
        tensor = torch.flip(tensor, dims=[2])  # width axis
        flipped = []
        for box in boxes:
            x, y, w, h = box["xywh"]
            flipped.append({"xywh": [1.0 - x - w, y, w, h], "label": box["label"]})
        boxes = flipped
    if rng.random() < 0.8:
        scale = float(rng.uniform(0.6, 1.0))
        x0 = float(rng.uniform(0.0, 1.0 - scale))
        y0 = float(rng.uniform(0.0, 1.0 - scale))
        x1p = int(round((x0 + scale) * INPUT_SIZE))
        y1p = int(round((y0 + scale) * INPUT_SIZE))
        x0p = int(round(x0 * INPUT_SIZE))
        y0p = int(round(y0 * INPUT_SIZE))
        cropped = tensor[:, y0p:y1p, x0p:x1p]
        tensor = F.interpolate(
            cropped.unsqueeze(0),
            size=(INPUT_SIZE, INPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        kept = []
        for box in boxes:
            x, y, w, h = box["xywh"]
            nx = (x - x0) / scale
            ny = (y - y0) / scale
            nw = w / scale
            nh = h / scale
            left = max(0.0, nx)
            top = max(0.0, ny)
            right = min(1.0, nx + nw)
            bottom = min(1.0, ny + nh)
            if right - left <= 0.01 or bottom - top <= 0.01:
                continue  # object (almost) cropped away
            kept.append(
                {
                    "xywh": [left, top, right - left, bottom - top],
                    "label": box["label"],
                }
            )
        boxes = kept
    return tensor, boxes


def render_tensor(scene: int, condition: str) -> tuple[torch.Tensor, list[dict]]:
    img, boxes = builder.render_image(scene, condition)
    arr = np.asarray(
        img.resize((INPUT_SIZE, INPUT_SIZE), ImageResampling.BILINEAR),
        dtype=np.float32,
    )
    tensor = torch.from_numpy(arr / 255.0).permute(2, 0, 1)
    return tensor, boxes


try:
    from PIL import Image as _PILImage

    ImageResampling = _PILImage.Resampling
except AttributeError:  # Pillow < 9.1
    from PIL import Image as _PILImage  # noqa: F401

    ImageResampling = _PILImage.BILINEAR


# Positive cells are ~0.2 % of the grid (3 of 1600): unweighted BCE
# collapses to all-background (first full run scored mAP 0 with a
# vanishing loss). Focal loss (gamma=2) then suppresses the confident
# background FPs plain BCE leaves behind, with a moderate positive
# weight so positives still carry their share of the cls term.
POS_CLS_WEIGHT = 10.0
FOCAL_GAMMA = 2.0


def _focal_bce(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy(pred, target, reduction="none")
    p_t = pred * target + (1.0 - pred) * (1.0 - target)
    return (bce * (1.0 - p_t) ** FOCAL_GAMMA).mean()


def loss_fn(raw: torch.Tensor, batch_boxes: list[list[dict]]) -> torch.Tensor:
    decoded = decode(raw)
    box_loss = raw.new_zeros(())
    pos_loss = raw.new_zeros(())
    neg_loss = raw.new_zeros(())
    for i, boxes in enumerate(batch_boxes):
        box_t, cls_t = assign_targets(boxes, len(builder.CLASSES))
        pos = cls_t.sum(dim=0) > 0
        if pos.any():
            box_loss = box_loss + F.l1_loss(decoded[i, :4, pos], box_t[:, pos])
            pos_loss = pos_loss + _focal_bce(
                decoded[i, 4:][:, pos], cls_t[:, pos]
            )
        neg = ~pos
        if neg.any():
            neg_loss = neg_loss + _focal_bce(
                decoded[i, 4:][:, neg], cls_t[:, neg]
            )
    n = max(1, len(batch_boxes))
    return (
        5.0 * box_loss / n
        + POS_CLS_WEIGHT * pos_loss / n
        + neg_loss / n
    )


def train(
    iters: int,
    lr: float,
    seed: int,
    batch_size: int,
    *,
    augment: bool = False,
) -> TinyDetector:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TinyDetector(len(builder.CLASSES))
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
    conditions = list(builder.CONDITIONS)
    start = time.perf_counter()
    for it in range(iters):
        scenes = rng.integers(0, len(builder.TRAIN_SCENES), size=batch_size)
        conds = [conditions[int(rng.integers(0, len(conditions)))] for _ in range(batch_size)]
        batch_img = []
        batch_boxes = []
        for sc, cd in zip(scenes, conds):
            tensor, boxes = render_tensor(int(builder.TRAIN_SCENES[int(sc)]), cd)
            if augment:
                tensor, boxes = _augment(tensor, boxes, rng)
            batch_img.append(tensor)
            batch_boxes.append(boxes)
        x = torch.stack(batch_img)
        raw = model(x)
        loss = loss_fn(raw, batch_boxes)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % 50 == 0 or it == 0:
            elapsed = time.perf_counter() - start
            print(
                f"iter {it + 1:4d}/{iters}  loss {loss.item():.4f}  "
                f"({elapsed:.1f}s)",
                flush=True,
            )
    model.eval()
    return model


class DecodedWrapper(nn.Module):
    """Export surface: raw head → decode() → production-ready tensor.

    ``decode`` must live INSIDE the exported graph — OnnxDetector's
    decoder expects normalised boxes + class probabilities, not raw
    logits (first export shipped raw and scored mAP 0).
    """

    def __init__(self, model: TinyDetector) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return decode(self.model(x))


def export_onnx(model: TinyDetector, out: Path) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    torch.onnx.export(
        DecodedWrapper(model),
        dummy,
        str(out),
        input_names=["images"],
        output_names=["predictions"],
        opset_version=16,  # torch 1.13 max safe opset
    )
    return hashlib.sha256(out.read_bytes()).hexdigest()


def validate_onnx(onnx_path: Path, seed: int) -> dict:
    """End-to-end check through the production detector + metrics."""
    sys.path.insert(0, str(ROOT / "packages" / "vision-contracts" / "src"))
    sys.path.insert(0, str(ROOT / "packages" / "vision-detect" / "src"))
    from vision_detect import OnnxDetector
    from vision_detect.metrics import evaluate_detection

    detector = OnnxDetector(
        onnx_path,
        layout="yolo",
        labels=list(builder.CLASSES),
        conf_threshold=0.25,
    )
    detector.verify()
    results = []
    for scene in builder.EVAL_SCENES:
        for condition in builder.CONDITIONS:
            img, boxes = builder.render_image(scene, condition)
            preds = [
                (
                    (d.bbox.x, d.bbox.y, d.bbox.width, d.bbox.height),
                    d.label,
                    d.confidence,
                )
                for d in detector.detect(img, frame_id=f"s{scene}_{condition}")
            ]
            gts = [
                (
                    (b["xywh"][0], b["xywh"][1], b["xywh"][2], b["xywh"][3]),
                    b["label"],
                )
                for b in boxes
            ]
            results.append((preds, gts))
    return evaluate_detection(results).as_dict()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument(
        "--augment",
        action="store_true",
        help=(
            "random flip + crop (crops can be object-free, which teaches "
            "background suppression). Off by default so the pinned "
            "reproduction stays byte-identical; a run with this flag is a "
            "different model and needs its own sha pin."
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "models" / "tiny-trained.onnx"
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="export only (no end-to-end metrics printout)",
    )
    parser.add_argument(
        "--from-checkpoint",
        action="store_true",
        help="load --out's .pt instead of training (export-only re-run)",
    )
    args = parser.parse_args(argv)

    print(
        f"training TinyDetector on labelled-v2 train scenes "
        f"{builder.TRAIN_SCENES} ({args.iters} iters, seed {args.seed})",
        flush=True,
    )
    if args.from_checkpoint:
        ckpt = args.out.with_suffix(".pt")
        model = TinyDetector(len(builder.CLASSES))
        model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
        model.eval()
        print(f"loaded checkpoint: {ckpt}")
    else:
        model = train(
            args.iters,
            args.lr,
            args.seed,
            args.batch_size,
            augment=args.augment,
        )
        ckpt = args.out.with_suffix(".pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    print(f"checkpoint: {ckpt}")
    sha = export_onnx(model, args.out)
    print(f"exported: {args.out}  sha256={sha}")
    if not args.skip_validate:
        acc = validate_onnx(args.out, args.seed)
        print(
            f"eval-split end-to-end: mAP50={acc['map50']:.4f} "
            f"mAP={acc['map']:.4f} P={acc['precision']:.4f} "
            f"R={acc['recall']:.4f}"
        )
        for label, m in acc["per_class"].items():
            print(f"  {label:8s} AP50={m['ap50']:.4f} support={m['support']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
