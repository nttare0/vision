"""Accuracy metrics: hand-computed precision/recall/mAP and tracking cases.

Every expected number below is worked out by hand from the metric
definitions — these tests prove the math, not any model's accuracy.
"""

from __future__ import annotations

import pytest

from vision_detect.metrics import (
    evaluate_detection,
    evaluate_tracking,
    iou_xywh,
    match_boxes,
)


class TestIou:
    def test_disjoint_is_zero(self):
        assert iou_xywh((0, 0, 1, 1), (2, 2, 1, 1)) == 0.0

    def test_identical_is_one(self):
        assert iou_xywh((0.1, 0.2, 0.3, 0.4), (0.1, 0.2, 0.3, 0.4)) == pytest.approx(1)

    def test_hand_computed_overlap(self):
        # 2×2 at origin vs 2×2 at (1,1): intersection 1, union 7
        assert iou_xywh((0, 0, 2, 2), (1, 1, 2, 2)) == pytest.approx(1 / 7)

    def test_zero_area_union(self):
        assert iou_xywh((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


class TestMatchBoxes:
    def test_perfect_match(self):
        preds = [((0, 0, 1, 1), "person", 0.9)]
        gts = [((0, 0, 1, 1), "person")]
        pairs, up, ug = match_boxes(preds, gts, 0.5)
        assert pairs == [(0, 0)] and up == [] and ug == []

    def test_label_mismatch_never_matches(self):
        preds = [((0, 0, 1, 1), "person", 0.9)]
        gts = [((0, 0, 1, 1), "car")]
        pairs, up, ug = match_boxes(preds, gts, 0.5)
        assert pairs == [] and up == [0] and ug == [0]

    def test_iou_below_threshold_is_unmatched(self):
        preds = [((0, 0, 1, 1), "person", 0.9)]
        gts = [((0.9, 0.9, 1, 1), "person")]  # IoU ≈ 0.005
        pairs, up, ug = match_boxes(preds, gts, 0.5)
        assert pairs == [] and len(up) == 1 and len(ug) == 1

    def test_one_to_one_consumption(self):
        # Two identical preds compete for one GT — only one matches.
        preds = [((0, 0, 1, 1), "person", 0.9), ((0, 0, 1, 1), "person", 0.8)]
        gts = [((0, 0, 1, 1), "person")]
        pairs, up, ug = match_boxes(preds, gts, 0.5)
        assert pairs == [(0, 0)] and up == [1] and ug == []


class TestDetectionMetrics:
    def test_perfect_predictions_score_one(self):
        results = [
            ([((0.1, 0.1, 0.2, 0.2), "person", 0.9)], [((0.1, 0.1, 0.2, 0.2), "person")])
        ]
        rep = evaluate_detection(results)
        assert rep.map50 == pytest.approx(1.0)
        assert rep.map == pytest.approx(1.0)
        assert rep.precision == pytest.approx(1.0)
        assert rep.recall == pytest.approx(1.0)
        assert rep.per_class["person"].tp == 1

    def test_hand_computed_ap_with_one_false_positive(self):
        # GT: one person. Preds: A conf .9 misses entirely, B conf .8 hits.
        # PR curve: (recall 0, prec 0) → (recall 1, prec .5) ⇒ AP = .5
        results = [
            (
                [((9, 9, 1, 1), "person", 0.9), ((0, 0, 1, 1), "person", 0.8)],
                [((0, 0, 1, 1), "person")],
            )
        ]
        rep = evaluate_detection(results)
        m = rep.per_class["person"]
        assert m.ap50 == pytest.approx(0.5)
        assert m.precision == pytest.approx(0.5)  # 1 tp / (1 tp + 1 fp)
        assert m.recall == pytest.approx(1.0)
        assert (m.tp, m.fp, m.fn) == (1, 1, 0)

    def test_hand_computed_ap_with_missed_target(self):
        # GT: two persons, one matched → recall .5 at precision 1 ⇒ AP = .5
        results = [
            (
                [((0, 0, 1, 1), "person", 0.9)],
                [((0, 0, 1, 1), "person"), ((5, 5, 1, 1), "person")],
            )
        ]
        rep = evaluate_detection(results)
        m = rep.per_class["person"]
        assert m.ap50 == pytest.approx(0.5)
        assert m.recall == pytest.approx(0.5)
        assert (m.tp, m.fp, m.fn) == (1, 0, 1)

    def test_map_averages_classes_and_excludes_unlabelled(self):
        # person AP = 1.0, car AP = 1.0 (its FP trails both TP and full
        # recall — standard VOC AP is unaffected by trailing FPs, they
        # show up in operating-point precision instead) → mAP50 = 1.0.
        # "bird" appears only in predictions → excluded from mAP.
        results = [
            (
                [
                    ((0, 0, 1, 1), "person", 0.9),
                    ((0, 0, 1, 1), "car", 0.9),
                    ((7, 7, 1, 1), "car", 0.8),  # trailing FP for car
                    ((3, 3, 1, 1), "bird", 0.9),  # no GT bird anywhere
                ],
                [((0, 0, 1, 1), "person"), ((0, 0, 1, 1), "car")],
            )
        ]
        rep = evaluate_detection(results)
        assert rep.per_class["person"].ap50 == pytest.approx(1.0)
        assert rep.per_class["car"].ap50 == pytest.approx(1.0)
        assert rep.per_class["car"].precision == pytest.approx(0.5)  # FP counts here
        assert "bird" not in rep.per_class
        assert rep.map50 == pytest.approx(1.0)

    def test_iou_sensitivity_around_threshold(self):
        # Shifted box: IoU = (1×1)/(2×2+2×2-1) = 1/7 < 0.5 → miss
        results = [
            ([((1, 1, 2, 2), "person", 0.9)], [((0, 0, 2, 2), "person")])
        ]
        rep = evaluate_detection(results)
        assert rep.per_class["person"].fn == 1
        assert rep.map50 == pytest.approx(0.0)

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="empty"):
            evaluate_detection([])
        with pytest.raises(ValueError, match="0.5"):
            evaluate_detection(
                [([((0, 0, 1, 1), "p", 0.9)], [((0, 0, 1, 1), "p")])],
                iou_thresholds=(0.6, 0.7),
            )
        with pytest.raises(ValueError, match="ground-truth"):
            evaluate_detection([([((0, 0, 1, 1), "p", 0.9)], [])])

    def test_report_serializes(self):
        results = [
            ([((0, 0, 1, 1), "person", 0.9)], [((0, 0, 1, 1), "person")])
        ]
        d = evaluate_detection(results).as_dict()
        assert d["map50"] == 1.0
        assert d["per_class"]["person"]["support"] == 1
        assert set(d) == {"map50", "map", "precision", "recall", "images", "per_class"}

    def test_operating_point_accumulates_across_images(self):
        # Regression: later images without a class used to OVERWRITE the
        # per-image operating-point counts (zeroing them) instead of
        # accumulating — person must survive the dog-only image.
        results = [
            ([((0, 0, 1, 1), "person", 0.9)], [((0, 0, 1, 1), "person")]),
            ([((0, 0, 1, 1), "dog", 0.9)], [((0, 0, 1, 1), "dog")]),
        ]
        rep = evaluate_detection(results)
        person = rep.per_class["person"]
        assert (person.tp, person.fp, person.fn) == (1, 0, 0)
        assert person.precision == pytest.approx(1.0)
        assert person.recall == pytest.approx(1.0)
        assert rep.map50 == pytest.approx(1.0)


class TestTrackingMetrics:
    @staticmethod
    def _entry(box, label, tid):
        return (box, label, tid)

    def test_perfect_tracking_scores_one(self):
        frames_gt = [
            [self._entry((0, 0, 1, 1), "person", "g1")],
            [self._entry((1, 0, 1, 1), "person", "g1")],
            [self._entry((2, 0, 1, 1), "person", "g1")],
        ]
        frames_pred = [
            [self._entry((0, 0, 1, 1), "person", "p1")],
            [self._entry((1, 0, 1, 1), "person", "p1")],
            [self._entry((2, 0, 1, 1), "person", "p1")],
        ]
        rep = evaluate_tracking(frames_gt, frames_pred)
        assert rep.id_switches == 0
        assert rep.mota == pytest.approx(1.0)
        assert rep.idf1 == pytest.approx(1.0)
        assert (rep.tp, rep.fp, rep.fn) == (3, 0, 0)
        assert rep.gt_tracks == 1 and rep.frames == 3

    def test_hand_computed_id_switch(self):
        # g1 matched by p1 in frame 0, then by p2 in frame 1 → 1 IDSW.
        # MOTA = 1 - (0 + 0 + 1)/2 = 0.5.
        # IDF1: Hungarian keeps g1↔one pred (mass 1), other mass unmatched
        # → IDTP 1, IDFN 1, IDFP 1 → 2·1/(2+1+1) = 0.5.
        frames_gt = [
            [self._entry((0, 0, 1, 1), "person", "g1")],
            [self._entry((5, 5, 1, 1), "person", "g1")],
        ]
        frames_pred = [
            [self._entry((0, 0, 1, 1), "person", "p1")],
            [self._entry((5, 5, 1, 1), "person", "p2")],
        ]
        rep = evaluate_tracking(frames_gt, frames_pred)
        assert rep.id_switches == 1
        assert rep.mota == pytest.approx(0.5)
        assert rep.idf1 == pytest.approx(0.5)
        assert (rep.tp, rep.fp, rep.fn) == (2, 0, 0)

    def test_false_positive_drops_mota_to_zero(self):
        frames_gt = [[self._entry((0, 0, 1, 1), "person", "g1")]]
        frames_pred = [
            [
                self._entry((0, 0, 1, 1), "person", "p1"),
                self._entry((9, 9, 1, 1), "person", "p2"),
            ]
        ]
        rep = evaluate_tracking(frames_gt, frames_pred)
        assert (rep.tp, rep.fp, rep.fn) == (1, 1, 0)
        assert rep.mota == pytest.approx(0.0)  # 1 - (0+1+0)/1

    def test_missed_frame_counts_fn(self):
        frames_gt = [
            [self._entry((0, 0, 1, 1), "person", "g1")],
            [self._entry((1, 0, 1, 1), "person", "g1")],
        ]
        frames_pred = [[self._entry((0, 0, 1, 1), "person", "p1")], []]
        rep = evaluate_tracking(frames_gt, frames_pred)
        assert (rep.tp, rep.fp, rep.fn) == (1, 0, 1)
        assert rep.mota == pytest.approx(0.5)  # 1 - (1+0+0)/2

    def test_label_aware_matching(self):
        frames_gt = [[self._entry((0, 0, 1, 1), "person", "g1")]]
        frames_pred = [[self._entry((0, 0, 1, 1), "car", "p1")]]
        rep = evaluate_tracking(frames_gt, frames_pred)
        assert (rep.tp, rep.fp, rep.fn) == (0, 1, 1)
        assert rep.mota == pytest.approx(-1.0)  # 1 - (1+1+0)/1

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="same frame count"):
            evaluate_tracking([[]], [])
        with pytest.raises(ValueError, match="not be empty"):
            evaluate_tracking([], [])

    def test_report_serializes(self):
        frames = [[self._entry((0, 0, 1, 1), "person", "g1")]]
        d = evaluate_tracking(frames, frames).as_dict()
        assert d["idf1"] == 1.0 and d["mota"] == 1.0
        assert d["hota"] == 1.0 and d["hota_loca"] == 1.0
        assert set(d) == {
            "idf1", "mota", "id_switches", "tp", "fp", "fn",
            "idtp", "idfp", "idfn", "frames", "gt_tracks",
            "hota", "hota_det_a", "hota_ass_a", "hota_loca",
        }


class TestHOTA:
    """HOTA (Luiten et al., IJCV 2021) — hand-computed cases.

    Alpha grid = 0.05..0.95 step 0.05 (19 thresholds). Each case is
    built so every threshold behaves identically, or so an exact
    binary-representable IoU falls on a known side of the grid.
    """

    ALPHAS = 19

    @staticmethod
    def _e(box, label, tid):
        return (box, label, tid)

    def test_perfect_tracking_is_one(self):
        gt = [[self._e((0.25, 0.25, 0.5, 0.5), "person", "g1")]]
        pred = [[self._e((0.25, 0.25, 0.5, 0.5), "person", "p1")]]
        rep = evaluate_tracking(gt, pred)
        assert rep.hota == pytest.approx(1.0)
        assert rep.hota_det_a == pytest.approx(1.0)
        assert rep.hota_ass_a == pytest.approx(1.0)
        assert rep.hota_loca == pytest.approx(1.0)

    def test_id_switch_every_frame_costs_association(self):
        # gt one track over 2 frames; preds use a fresh id each frame:
        # DetA = 1 (both detected), AssA = C/(|T|+|P|-C) = 1/(2+1-1)
        # = 0.5 for both matches → HOTA = sqrt(1 * 0.5).
        box = (0.25, 0.25, 0.5, 0.5)
        gt = [
            [self._e(box, "person", "g1")],
            [self._e(box, "person", "g1")],
        ]
        pred = [
            [self._e(box, "person", "pA")],
            [self._e(box, "person", "pB")],
        ]
        rep = evaluate_tracking(gt, pred)
        assert rep.hota_det_a == pytest.approx(1.0)
        assert rep.hota_ass_a == pytest.approx(0.5)
        assert rep.hota == pytest.approx(0.5**0.5)
        assert rep.hota_loca == pytest.approx(1.0)

    def test_missing_prediction_frame(self):
        # f1 has no prediction: DetA = 1/(1+0+1) = 0.5; the single
        # match has |T| = 2 (the gt track has two dets), |P| = 1,
        # C = 1 → AssA = 1/2 → HOTA = sqrt(0.5 * 0.5) = 0.5.
        box = (0.25, 0.25, 0.5, 0.5)
        gt = [
            [self._e(box, "person", "g1")],
            [self._e(box, "person", "g1")],
        ]
        pred = [[self._e(box, "person", "p1")], []]
        rep = evaluate_tracking(gt, pred)
        assert rep.hota_det_a == pytest.approx(0.5)
        assert rep.hota_ass_a == pytest.approx(0.5)
        assert rep.hota == pytest.approx(0.5)

    def test_alpha_grid_splits_on_exact_iou(self):
        # gt (0.25,0.25,0.5,0.5) vs pred (0.25,0.25,0.25,0.5):
        # intersection 0.125, union 0.25 → IoU exactly 0.5 (all
        # operands binary-exact). match_boxes uses IoU >= alpha, so
        # the match survives alphas 0.05..0.50 (10 of 19) and dies at
        # 0.55..0.95 (9): DetA = AssA = 10/19, LocA = 5/19.
        gt = [[self._e((0.25, 0.25, 0.5, 0.5), "person", "g1")]]
        pred = [[self._e((0.25, 0.25, 0.25, 0.5), "person", "p1")]]
        rep = evaluate_tracking(gt, pred)
        assert rep.hota == pytest.approx(10 / self.ALPHAS)
        assert rep.hota_det_a == pytest.approx(10 / self.ALPHAS)
        assert rep.hota_ass_a == pytest.approx(10 / self.ALPHAS)
        assert rep.hota_loca == pytest.approx(5 / self.ALPHAS)
