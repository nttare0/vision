"""Output decoders: YOLO-style and DETR-style heads → raw detections.

Both layouts emit boxes as cxcywh normalized to the model input (the
letterboxed frame); the caller converts to frame space.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RawDetection:
    """One detection in model input space (cxcywh, normalized 0..1)."""

    cx: float
    cy: float
    width: float
    height: float
    label_index: int
    confidence: float


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union of two ``[x1, y1, x2, y2]`` boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def cxcywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> np.ndarray:
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float64)


def _greedy_nms(
    group: list[RawDetection], iou_threshold: float
) -> list[RawDetection]:
    """Greedy suppression inside one group (sorted by score, then pruned)."""
    kept: list[RawDetection] = []
    group = sorted(group, key=lambda d: d.confidence, reverse=True)
    while group:
        best = group.pop(0)
        kept.append(best)
        best_box = cxcywh_to_xyxy(best.cx, best.cy, best.width, best.height)
        group = [
            d
            for d in group
            if iou_xyxy(best_box, cxcywh_to_xyxy(d.cx, d.cy, d.width, d.height))
            < iou_threshold
        ]
    return kept


def nms(
    detections: list[RawDetection],
    iou_threshold: float,
    *,
    class_agnostic: bool = False,
) -> list[RawDetection]:
    """Greedy NMS over box overlap.

    ``class_agnostic=False`` (default) suppresses overlaps **within a
    class**, the convention every YOLO export assumes: two different
    labels may legitimately share a box (a person on a bike).

    ``class_agnostic=True`` suppresses across labels and keeps only the
    highest-scoring label per cluster. That is the right mode for
    multi-label heads (independent sigmoids per class, like this
    repo's trained ``tiny-trained`` model): such heads emit the same
    object once per plausible class, and per-class NMS cannot remove
    those duplicates because they live in different groups — they show
    up as false positives and crush micro precision.
    """
    if class_agnostic:
        groups: list[list[RawDetection]] = [list(detections)]
    else:
        by_label: dict[int, list[RawDetection]] = {}
        for det in detections:
            by_label.setdefault(det.label_index, []).append(det)
        groups = list(by_label.values())
    kept: list[RawDetection] = []
    for group in groups:
        kept.extend(_greedy_nms(group, iou_threshold))
    kept.sort(key=lambda d: d.confidence, reverse=True)
    return kept


def decode_yolo(
    prediction: np.ndarray,
    *,
    conf_threshold: float,
    iou_threshold: float,
    class_names: list[str] | None = None,
    input_size: int | None = None,
    class_agnostic_nms: bool = False,
) -> list[RawDetection]:
    """Decode ``[1, 4+nc, N]`` (or ``[4+nc, N]``) YOLO-style output.

    Box units: standard YOLO exports (v5/v8) emit input-space **pixel**
    coordinates; normalized exports emit ``0..1``. The two are told
    apart per tensor (normalized values never exceed 1) and pixel boxes
    are divided by ``input_size`` so ``RawDetection`` is always
    normalized input space — what ``unletterbox_cxcywh`` expects.
    """
    arr = np.asarray(prediction, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] < 5:
        raise ValueError(f"unexpected YOLO output shape: {prediction.shape}")
    num_classes = arr.shape[0] - 4
    if class_names is not None and len(class_names) != num_classes:
        raise ValueError(
            f"model has {num_classes} classes but {len(class_names)} labels given"
        )
    boxes = arr[0:4].T  # (N, 4) cx cy w h
    if boxes.size and float(np.abs(boxes).max()) > 1.5:
        if input_size is None:
            raise ValueError(
                "pixel-space YOLO boxes require input_size to normalize"
            )
        boxes = boxes / float(input_size)
    class_scores = arr[4:].T  # (N, nc)
    best_idx = class_scores.argmax(axis=1)
    best_score = class_scores.max(axis=1)
    keep = best_score >= conf_threshold
    raw = [
        RawDetection(
            cx=float(boxes[i, 0]),
            cy=float(boxes[i, 1]),
            width=float(boxes[i, 2]),
            height=float(boxes[i, 3]),
            label_index=int(best_idx[i]),
            confidence=float(best_score[i]),
        )
        for i in np.nonzero(keep)[0]
    ]
    return nms(raw, iou_threshold, class_agnostic=class_agnostic_nms)


def decode_detr(
    scores: np.ndarray,
    labels: np.ndarray,
    boxes: np.ndarray,
    *,
    conf_threshold: float,
) -> list[RawDetection]:
    """Decode DETR/RF-DETR outputs (set prediction — no NMS needed)."""
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if not (len(scores) == len(labels) == len(boxes)):
        raise ValueError("detr outputs have mismatched lengths")
    out: list[RawDetection] = []
    for score, label, box in zip(scores, labels, boxes):
        if float(score) < conf_threshold:
            continue
        out.append(
            RawDetection(
                cx=float(box[0]),
                cy=float(box[1]),
                width=float(box[2]),
                height=float(box[3]),
                label_index=int(label),
                confidence=float(score),
            )
        )
    out.sort(key=lambda d: d.confidence, reverse=True)
    return out
