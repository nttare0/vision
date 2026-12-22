"""Accuracy metrics for labelled evaluation (roadmap step 5).

Metric math only — no model loading, no claims about any particular
model. Boxes are ``(x, y, w, h)`` with the top-left origin; callers
choose the unit (normalized or pixels) as long as predictions and
ground truth agree.

Detection: per-class average precision (all-point interpolation, VOC
style) at IoU 0.5 and averaged over IoU 0.50:0.95, plus operating-point
precision/recall. Tracking: ID switches, MOTA, IDF1 (Hungarian ID
matching via scipy) and HOTA (Luiten et al., IJCV 2021 — DetA/AssA/LocA
averaged over IoU thresholds) over frame-aligned sequences.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

Box = tuple[float, float, float, float]  # x, y, w, h
Pred = tuple[Box, str, float]  # box, label, confidence
Truth = tuple[Box, str]  # box, label
TrackEntry = tuple[Box, str, str]  # box, label, track_id

IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))  # 0.50..0.95


def iou_xywh(a: Box, b: Box) -> float:
    """Intersection-over-union of two ``(x, y, w, h)`` boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_boxes(
    predictions: list[Pred], targets: list[Truth], iou_threshold: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy confidence-ordered matching → (pairs, unmatched_pred, unmatched_gt).

    A prediction matches the highest-IoU still-unmatched ground truth of
    the same label at ``IoU >= iou_threshold``. One-to-one: each target
    is consumed at most once.
    """
    order = sorted(range(len(predictions)), key=lambda i: -predictions[i][2])
    used_gt: set[int] = set()
    pairs: list[tuple[int, int]] = []
    unmatched_pred: list[int] = []
    for pi in order:
        _box, label, _conf = predictions[pi]
        best_iou, best_gt = 0.0, -1
        for gi, (gbox, glabel) in enumerate(targets):
            if gi in used_gt or glabel != label:
                continue
            score = iou_xywh(predictions[pi][0], gbox)
            if score > best_iou:
                best_iou, best_gt = score, gi
        if best_gt >= 0 and best_iou >= iou_threshold:
            used_gt.add(best_gt)
            pairs.append((pi, best_gt))
        else:
            unmatched_pred.append(pi)
    unmatched_gt = [gi for gi in range(len(targets)) if gi not in used_gt]
    return pairs, unmatched_pred, unmatched_gt


def _average_precision(recalls: list[float], precisions: list[float]) -> float:
    """All-point AP: precision envelope, integrated over recall."""
    if not recalls:
        return 0.0
    mrec = [0.0] + list(recalls) + [1.0]
    mpre = [0.0] + list(precisions) + [0.0]
    for i in range(len(mpre) - 2, -1, -1):  # monotone envelope from the right
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(len(mrec) - 1):
        if mrec[i + 1] > mrec[i]:
            ap += (mrec[i + 1] - mrec[i]) * mpre[i + 1]
    return float(ap)


@dataclass
class ClassMetrics:
    label: str
    ap50: float = 0.0
    ap: float = 0.0  # mean over IoU 0.50:0.95
    precision: float = 0.0  # operating point @ IoU 0.50
    recall: float = 0.0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    support: int = 0  # ground-truth instances


@dataclass
class DetectionReport:
    map50: float = 0.0
    map: float = 0.0
    precision: float = 0.0  # micro-averaged @ IoU 0.50
    recall: float = 0.0
    images: int = 0
    per_class: dict[str, ClassMetrics] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "map50": round(self.map50, 6),
            "map": round(self.map, 6),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "images": self.images,
            "per_class": {
                label: {
                    "ap50": round(m.ap50, 6),
                    "ap": round(m.ap, 6),
                    "precision": round(m.precision, 6),
                    "recall": round(m.recall, 6),
                    "tp": m.tp,
                    "fp": m.fp,
                    "fn": m.fn,
                    "support": m.support,
                }
                for label, m in sorted(self.per_class.items())
            },
        }


def evaluate_detection(
    results: list[tuple[list[Pred], list[Truth]]],
    *,
    iou_thresholds: tuple[float, ...] = IOU_THRESHOLDS,
) -> DetectionReport:
    """Evaluate per-image (predictions, ground truth) pairs → mAP report.

    ``results`` is one entry per image. Classes present in no ground
    truth are excluded from mAP (they can only add false positives).
    """
    if not results:
        raise ValueError("results must not be empty")
    if 0.5 not in iou_thresholds:
        raise ValueError("iou_thresholds must include 0.5 (operating point)")
    labels = sorted({label for _preds, gts in results for _b, label in gts})
    if not labels:
        raise ValueError("no ground-truth boxes to evaluate against")
    report = DetectionReport(images=len(results))

    # Per class: gather matched/unmatched counts per threshold for AP,
    # plus operating-point (0.50) counts for precision/recall.
    for label in labels:
        # (confidence, is_tp) records across images, per threshold
        per_thr_records: dict[float, list[tuple[float, bool]]] = {
            t: [] for t in iou_thresholds
        }
        tp50 = fp50 = fn50 = 0
        support = 0
        for preds, gts in results:
            cls_preds = [p for p in preds if p[1] == label]
            cls_gts = [g for g in gts if g[1] == label]
            support += len(cls_gts)
            for thr in iou_thresholds:
                pairs, un_pred, un_gt = match_boxes(cls_preds, cls_gts, thr)
                for pi, _gi in pairs:
                    per_thr_records[thr].append((cls_preds[pi][2], True))
                for pi in un_pred:
                    per_thr_records[thr].append((cls_preds[pi][2], False))
                if thr == 0.5:
                    # accumulate ACROSS images — later images without
                    # this class must not zero the operating point
                    tp50 += len(pairs)
                    fp50 += len(un_pred)
                    fn50 += len(un_gt)
        if support == 0:
            continue  # class never appears in GT → excluded from mAP
        aps: list[float] = []
        for thr in iou_thresholds:
            records = sorted(per_thr_records[thr], key=lambda r: -r[0])
            total_gt = sum(
                1 for _p, gts in results for _b, lbl in gts if lbl == label
            )
            tp = 0
            fp = 0
            recalls: list[float] = []
            precisions: list[float] = []
            for _conf, is_tp in records:
                if is_tp:
                    tp += 1
                else:
                    fp += 1
                recalls.append(tp / total_gt if total_gt else 0.0)
                precisions.append(tp / (tp + fp) if (tp + fp) else 0.0)
            aps.append(_average_precision(recalls, precisions))
        m = ClassMetrics(
            label=label,
            ap50=aps[iou_thresholds.index(0.5)],
            ap=float(np.mean(aps)) if aps else 0.0,
            precision=(tp50 / (tp50 + fp50)) if (tp50 + fp50) else 0.0,
            recall=(tp50 / support) if support else 0.0,
            tp=tp50,
            fp=fp50,
            fn=fn50,
            support=support,
        )
        report.per_class[label] = m

    if report.per_class:
        report.map50 = float(np.mean([m.ap50 for m in report.per_class.values()]))
        report.map = float(np.mean([m.ap for m in report.per_class.values()]))
        tp = sum(m.tp for m in report.per_class.values())
        fp = sum(m.fp for m in report.per_class.values())
        fn = sum(m.fn for m in report.per_class.values())
        report.precision = tp / (tp + fp) if (tp + fp) else 0.0
        report.recall = tp / (tp + fn) if (tp + fn) else 0.0
    return report


# --------------------------------------------------------------------------- #
# Tracking
# --------------------------------------------------------------------------- #

@dataclass
class TrackingReport:
    idf1: float = 0.0
    mota: float = 0.0
    id_switches: int = 0
    tp: int = 0  # frame-level matched pairs @ IoU threshold
    fp: int = 0
    fn: int = 0
    idtp: float = 0.0  # IoU-weighted ID measures (see evaluate_tracking)
    idfp: float = 0.0
    idfn: float = 0.0
    frames: int = 0
    gt_tracks: int = 0
    # HOTA (alpha-means; see evaluate_tracking)
    hota: float = 0.0
    hota_det_a: float = 0.0
    hota_ass_a: float = 0.0
    hota_loca: float = 0.0

    def as_dict(self) -> dict:
        return {
            "idf1": round(self.idf1, 6),
            "mota": round(self.mota, 6),
            "id_switches": self.id_switches,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "idtp": self.idtp,
            "idfp": self.idfp,
            "idfn": self.idfn,
            "frames": self.frames,
            "gt_tracks": self.gt_tracks,
            "hota": round(self.hota, 6),
            "hota_det_a": round(self.hota_det_a, 6),
            "hota_ass_a": round(self.hota_ass_a, 6),
            "hota_loca": round(self.hota_loca, 6),
        }


def evaluate_tracking(
    gt_frames: list[list[TrackEntry]],
    pred_frames: list[list[TrackEntry]],
    *,
    iou_threshold: float = 0.5,
    alpha_step: float = 0.05,
) -> TrackingReport:
    """Frame-aligned tracking metrics: ID switches, MOTA, IDF1, HOTA.

    ``gt_frames[i]`` / ``pred_frames[i]`` list ``(box, label, track_id)``
    for frame ``i``. MOTA follows the standard
    ``1 - (FN + FP + IDSW) / GT``; IDF1 uses optimal (Hungarian)
    ground-truth↔prediction ID pairing over per-pair match counts
    (detection-count ID measures — zero-overlap FPs cost IDFP).

    HOTA (Luiten et al., IJCV 2021): for each alpha in
    ``alpha_step, 2*alpha_step, …`` the boxes are re-matched at
    ``IoU >= alpha`` and ``sqrt(DetA * AssA)`` is averaged over the
    alphas. Per-match association is the correspondence Jaccard
    ``C / (|gt track| + |pred track| - C)``. ``hota_det_a``,
    ``hota_ass_a`` and ``hota_loca`` (mean IoU of alpha-matches) are
    the corresponding alpha-means.
    """
    if len(gt_frames) != len(pred_frames):
        raise ValueError("gt and predictions must have the same frame count")
    if not gt_frames:
        raise ValueError("sequences must not be empty")
    report = TrackingReport(frames=len(gt_frames))
    gt_ids = {e[2] for frame in gt_frames for e in frame}
    report.gt_tracks = len(gt_ids)

    id_to_gt_index = {tid: i for i, tid in enumerate(sorted(gt_ids))}
    pred_ids = sorted({e[2] for frame in pred_frames for e in frame})
    id_to_pred_index = {tid: i for i, tid in enumerate(pred_ids)}
    # Frame-level match counts per (gt_id, pred_id) for IDF1 association
    pair_matches = np.zeros(
        (len(id_to_gt_index), len(id_to_pred_index)), dtype=np.int32
    )

    last_match: dict[str, str] = {}  # gt_id → pred_id from the previous frame
    for gt_frame, pred_frame in zip(gt_frames, pred_frames):
        pairs, un_pred, un_gt = match_boxes(
            [(b, lbl, 1.0) for b, lbl, _t in pred_frame],
            [(b, lbl) for b, lbl, _t in gt_frame],
            iou_threshold,
        )
        report.tp += len(pairs)
        report.fp += len(un_pred)
        report.fn += len(un_gt)
        matched_gt_ids: dict[str, str] = {}
        for pi, gi in pairs:
            _pb, _pl, ptid = pred_frame[pi]
            _gb, _gl, gtid = gt_frame[gi]
            pair_matches[id_to_gt_index[gtid], id_to_pred_index[ptid]] += 1
            if gtid in last_match and last_match[gtid] != ptid:
                report.id_switches += 1
            matched_gt_ids[gtid] = ptid
        last_match = matched_gt_ids  # unmatched GTs drop out (re-entry counts)

    # IDF1 (Ristani et al.): optimal one-to-one ID assignment maximising
    # the NUMBER of frame-level matches per (gt_id, pred_id) pair —
    # detection counts, so zero-overlap false positives still cost IDFP.
    if pair_matches.size:
        gt_idx, pred_idx = linear_sum_assignment(-pair_matches)
        idtp = float(
            sum(
                pair_matches[g, p]
                for g, p in zip(gt_idx, pred_idx)
                if pair_matches[g, p] > 0
            )
        )
    else:
        idtp = 0.0
    gt_dets = float(sum(len(f) for f in gt_frames))
    pred_dets = float(sum(len(f) for f in pred_frames))
    report.idtp = idtp
    report.idfn = max(gt_dets - idtp, 0.0)
    report.idfp = max(pred_dets - idtp, 0.0)
    denom = 2 * idtp + report.idfp + report.idfn
    report.idf1 = (2 * idtp / denom) if denom else 0.0

    gt_total = report.tp + report.fn
    report.mota = (
        1.0 - (report.fn + report.fp + report.id_switches) / gt_total
        if gt_total
        else 0.0
    )

    # HOTA: re-match at every alpha in (0, 1) with step alpha_step,
    # then average sqrt(DetA * AssA) (plus DetA/AssA/LocA means).
    alphas = [
        round(alpha_step * i, 2) for i in range(1, round(1.0 / alpha_step))
    ]
    gt_sizes: dict[str, int] = {}
    pred_sizes: dict[str, int] = {}
    for frame in gt_frames:
        for _b, _l, tid in frame:
            gt_sizes[tid] = gt_sizes.get(tid, 0) + 1
    for frame in pred_frames:
        for _b, _l, tid in frame:
            pred_sizes[tid] = pred_sizes.get(tid, 0) + 1

    det_means: list[float] = []
    ass_means: list[float] = []
    hota_means: list[float] = []
    loca_means: list[float] = []
    for alpha in alphas:
        tp_a = fp_a = fn_a = 0
        pair_counts: dict[tuple[str, str], int] = {}
        iou_sum = 0.0
        for gt_frame, pred_frame in zip(gt_frames, pred_frames):
            pairs, un_pred, un_gt = match_boxes(
                [(b, lbl, 1.0) for b, lbl, _t in pred_frame],
                [(b, lbl) for b, lbl, _t in gt_frame],
                alpha,
            )
            tp_a += len(pairs)
            fp_a += len(un_pred)
            fn_a += len(un_gt)
            for pi, gi in pairs:
                pbox, _pl, ptid = pred_frame[pi]
                gbox, _gl, gtid = gt_frame[gi]
                key = (gtid, ptid)
                pair_counts[key] = pair_counts.get(key, 0) + 1
                iou_sum += iou_xywh(pbox, gbox)
        det_a = tp_a / (tp_a + fp_a + fn_a) if (tp_a + fp_a + fn_a) else 0.0
        if tp_a:
            ass_a = 0.0
            for (gtid, ptid), count in pair_counts.items():
                union = gt_sizes[gtid] + pred_sizes[ptid] - count
                ass_a += (count / union if union else 0.0) * count
            ass_a /= tp_a
            loca = iou_sum / tp_a
        else:
            ass_a = 0.0
            loca = 0.0
        det_means.append(det_a)
        ass_means.append(ass_a)
        hota_means.append(math.sqrt(det_a * ass_a))
        loca_means.append(loca)

    if hota_means:
        report.hota = sum(hota_means) / len(hota_means)
        report.hota_det_a = sum(det_means) / len(det_means)
        report.hota_ass_a = sum(ass_means) / len(ass_means)
        report.hota_loca = sum(loca_means) / len(loca_means)
    return report
