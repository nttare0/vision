"""Letterbox preprocessing and its inverse (boxes back to frame space)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

PAD_FILL = 114.0  # YOLO/RF-DETR convention


@dataclass(frozen=True)
class LetterboxMeta:
    """Everything needed to map model-space boxes back to the frame."""

    orig_width: int
    orig_height: int
    input_size: int
    scale: float
    pad_x: float
    pad_y: float


def letterbox(image: Image.Image, input_size: int) -> tuple[np.ndarray, LetterboxMeta]:
    """Aspect-preserving resize + gray pad → CHW float32 ``[1,3,S,S]`` in 0..1."""
    orig_w, orig_h = image.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("image has zero dimension")
    scale = min(input_size / orig_w, input_size / orig_h)
    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    pad_x = (input_size - new_w) // 2
    pad_y = (input_size - new_h) // 2
    canvas = np.full((input_size, input_size, 3), PAD_FILL, dtype=np.float32)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = arr
    chw = canvas.transpose(2, 0, 1)[None] / 255.0
    return chw, LetterboxMeta(
        orig_width=orig_w,
        orig_height=orig_h,
        input_size=input_size,
        scale=scale,
        pad_x=float(pad_x),
        pad_y=float(pad_y),
    )


def unletterbox_cxcywh(
    cx: float, cy: float, w: float, h: float, meta: LetterboxMeta
) -> tuple[float, float, float, float]:
    """Model input-space normalized cxcywh → frame-space normalized xywh.

    Output is top-left ``x, y`` plus ``width, height``, all relative to
    the ORIGINAL frame (the contract's ``BoundingBox`` shape), clamped
    into the valid range.
    """
    size = meta.input_size
    # input pixels → undo pad → undo scale → original pixels
    w_px = (w * size) / meta.scale
    h_px = (h * size) / meta.scale
    # cx/cy are CENTERS: convert to the top-left corner the
    # BoundingBox contract uses (annotate draws x2 = x + width).
    x_px = (cx * size - meta.pad_x) / meta.scale - w_px / 2.0
    y_px = (cy * size - meta.pad_y) / meta.scale - h_px / 2.0
    # normalize against the original frame
    x = x_px / meta.orig_width
    y = y_px / meta.orig_height
    bw = w_px / meta.orig_width
    bh = h_px / meta.orig_height
    # clamp into [0, 1] while keeping the box non-degenerate
    x = float(min(max(x, 0.0), 1.0 - 1e-6))
    y = float(min(max(y, 0.0), 1.0 - 1e-6))
    bw = float(min(max(bw, 1e-6), 1.0 - x))
    bh = float(min(max(bh, 1e-6), 1.0 - y))
    return x, y, bw, bh
