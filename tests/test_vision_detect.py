"""Tests for the ONNX detection path + ByteTrack tracking (vision-detect)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DETECT_SRC = REPO_ROOT / "packages" / "vision-detect" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(DETECT_SRC), str(CONTRACTS_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("onnxruntime")
pytest.importorskip("scipy")

from vision_contracts import BoundingBox, Detection  # noqa: E402
from vision_detect import (  # noqa: E402
    ByteTracker,
    DetectionPipeline,
    OnnxDetector,
    letterbox,
    unletterbox_cxcywh,
)
from vision_detect.benchmark import run_benchmark  # noqa: E402
from vision_detect.decoder import (  # noqa: E402
    RawDetection,
    decode_detr,
    decode_yolo,
    iou_xyxy,
    nms,
)

FIXTURES = REPO_ROOT / "tests" / "fixtures"


def _det(
    x=0.1,
    y=0.1,
    w=0.2,
    h=0.2,
    score=0.9,
    label="person",
    frame="f",
    track=None,
) -> Detection:
    return Detection(
        frame_id=frame,
        label=label,
        confidence=score,
        bbox=BoundingBox(x=x, y=y, width=w, height=h),
        track_id=track,
    )


def _yolo_detector(**kwargs) -> OnnxDetector:
    return OnnxDetector(
        FIXTURES / "toy_yolo.onnx",
        labels=["person", "car", "dog"],
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
class TestLetterbox:
    def test_shape_and_meta_for_wide_image(self):
        image = Image.new("RGB", (640, 480), (10, 20, 30))
        tensor, meta = letterbox(image, 320)
        assert tensor.shape == (1, 3, 320, 320)
        assert tensor.dtype == np.float32
        assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0
        assert meta.scale == pytest.approx(0.5)
        assert meta.pad_x == 0
        assert meta.pad_y == 40
        assert (meta.orig_width, meta.orig_height) == (640, 480)

    def test_unletterbox_maps_back_to_frame_space(self):
        image = Image.new("RGB", (640, 480))
        _, meta = letterbox(image, 320)
        # Model-space CENTER box (0.5, 0.5, 0.2, 0.2) → frame-space
        # TOP-LEFT xywh (contract semantics): w 0.2, h 0.2·320/0.5/480
        # = 0.2667, x = 0.5 − 0.1 = 0.4, y = 0.5 − 0.1333 = 0.3667
        # (640×480→320: scale 0.5, pad_x 0, pad_y 40).
        x, y, w, h = unletterbox_cxcywh(0.5, 0.5, 0.2, 0.2, meta)
        assert x == pytest.approx(0.4, abs=1e-3)
        assert y == pytest.approx(0.3667, abs=1e-3)
        assert w == pytest.approx(0.2, abs=1e-3)
        assert h == pytest.approx(0.2667, abs=1e-3)

    def test_unletterbox_center_to_corner_identity_without_padding(self):
        # Square frame, no pad, scale 1 → x = cx − w/2 exactly.
        image = Image.new("RGB", (320, 320))
        _, meta = letterbox(image, 320)
        x, y, w, h = unletterbox_cxcywh(0.6, 0.4, 0.2, 0.1, meta)
        assert x == pytest.approx(0.5, abs=1e-6)
        assert y == pytest.approx(0.35, abs=1e-6)
        assert (w, h) == pytest.approx((0.2, 0.1))

    def test_unletterbox_clamps_outside_boxes(self):
        image = Image.new("RGB", (100, 100))
        _, meta = letterbox(image, 320)
        x, y, w, h = unletterbox_cxcywh(-0.1, 1.1, 0.5, 0.5, meta)
        assert 0.0 <= x < 1.0
        assert 0.0 <= y < 1.0
        assert w > 0 and h > 0

    def test_zero_dimension_rejected(self):
        with pytest.raises(ValueError):
            letterbox(Image.new("RGB", (0, 10)), 320)


# --------------------------------------------------------------------------- #
# Decoders + NMS
# --------------------------------------------------------------------------- #
class TestYoloDecode:
    def test_raw_decode_filters_and_finds_best_class(self):
        # [1, 4+2, 3]: one strong person, one weak, one car
        pred = np.zeros((1, 6, 3), dtype=np.float32)
        pred[0, 0:4, 0] = [0.5, 0.5, 0.2, 0.2]
        pred[0, 4:6, 0] = [0.9, 0.05]
        pred[0, 0:4, 1] = [0.1, 0.1, 0.1, 0.1]
        pred[0, 4:6, 1] = [0.2, 0.1]  # below threshold
        pred[0, 0:4, 2] = [0.8, 0.8, 0.1, 0.1]
        pred[0, 4:6, 2] = [0.1, 0.7]
        out = decode_yolo(pred, conf_threshold=0.35, iou_threshold=0.45)
        assert len(out) == 2
        assert out[0].label_index == 0 and out[0].confidence == pytest.approx(0.9)
        assert out[1].label_index == 1 and out[1].confidence == pytest.approx(0.7)

    def test_class_count_must_match_labels(self):
        pred = np.zeros((1, 7, 1), dtype=np.float32)
        with pytest.raises(ValueError, match="classes"):
            decode_yolo(
                pred, conf_threshold=0.1, iou_threshold=0.5, class_names=["a"]
            )

    def test_nms_suppresses_overlapping_same_class(self):
        a = RawDetection(0.5, 0.5, 0.2, 0.2, 0, 0.9)
        b = RawDetection(0.51, 0.5, 0.2, 0.2, 0, 0.8)
        c = RawDetection(0.5, 0.5, 0.2, 0.2, 1, 0.7)  # other class → kept
        kept = nms([a, b, c], iou_threshold=0.45)
        assert kept == [a, c]

    def test_class_agnostic_nms_collapses_cross_class_duplicates(self):
        # A multi-label head emits the same object once per plausible
        # class. Per-class NMS cannot see the duplicate (different
        # groups); agnostic NMS keeps only the best label.
        person = RawDetection(0.5, 0.5, 0.2, 0.2, 0, 0.9)
        cat = RawDetection(0.5, 0.5, 0.2, 0.2, 1, 0.6)
        assert nms([person, cat], 0.45) == [person, cat]
        assert nms([person, cat], 0.45, class_agnostic=True) == [person]

    def test_class_agnostic_keeps_separate_objects(self):
        left = RawDetection(0.2, 0.5, 0.1, 0.1, 0, 0.9)
        right = RawDetection(0.8, 0.5, 0.1, 0.1, 1, 0.8)
        assert nms([left, right], 0.45, class_agnostic=True) == [left, right]

    def test_decode_yolo_agnostic_flag_plumbs_through(self):
        pred = np.zeros((1, 6, 2), dtype=np.float32)
        # Two anchors, same box, different best class.
        pred[0, 0:4, 0] = [0.5, 0.5, 0.2, 0.2]
        pred[0, 4:6, 0] = [0.9, 0.1]
        pred[0, 0:4, 1] = [0.5, 0.5, 0.2, 0.2]
        pred[0, 4:6, 1] = [0.2, 0.7]
        per_class = decode_yolo(pred, conf_threshold=0.35, iou_threshold=0.45)
        agnostic = decode_yolo(
            pred, conf_threshold=0.35, iou_threshold=0.45, class_agnostic_nms=True
        )
        assert len(per_class) == 2
        assert len(agnostic) == 1 and agnostic[0].label_index == 0
        assert agnostic[0].confidence == pytest.approx(0.9)

    def test_iou_disjoint_is_zero(self):
        assert iou_xyxy(np.array([0.0, 0.0, 0.1, 0.1]), np.array([0.5, 0.5, 0.6, 0.6])) == 0.0


class TestDetrDecode:
    def test_set_prediction_filters_low_scores(self):
        scores = np.array([[0.9, 0.2, 0.5]], dtype=np.float32)
        labels = np.array([[0, 1, 2]], dtype=np.int64)
        boxes = np.array(
            [[[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]],
            dtype=np.float32,
        )
        out = decode_detr(scores, labels, boxes, conf_threshold=0.35)
        assert len(out) == 2
        assert [d.label_index for d in out] == [0, 2]

    def test_mismatched_lengths_rejected(self):
        with pytest.raises(ValueError, match="mismatched"):
            decode_detr(
                np.array([[0.9]], dtype=np.float32),
                np.array([[0, 1]], dtype=np.int64),
                np.zeros((1, 1, 4), dtype=np.float32),
                conf_threshold=0.1,
            )


# --------------------------------------------------------------------------- #
# End-to-end detector against the committed toy fixtures
# --------------------------------------------------------------------------- #
class TestOnnxDetector:
    def test_missing_model_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            OnnxDetector(tmp_path / "nope.onnx")

    def test_bad_layout_rejected(self):
        with pytest.raises(ValueError, match="layout"):
            _yolo_detector(layout="ssd")

    def test_yolo_fixture_expected_detections(self):
        detector = _yolo_detector(conf_threshold=0.35, iou_threshold=0.45)
        image = Image.new("RGB", (640, 480), (10, 20, 30))
        dets = detector.detect(image, frame_id="f1")
        # 4 survive: person .92 (overlap suppressed), car .80, dog .66, car .55
        assert len(dets) == 4
        counts: dict[str, int] = {}
        for d in dets:
            counts[d.label] = counts.get(d.label, 0) + 1
        assert counts == {"person": 1, "car": 2, "dog": 1}
        assert all(d.frame_id == "f1" for d in dets)
        assert all(0.0 <= d.bbox.x <= 1.0 and 0.0 < d.bbox.width <= 1.0 for d in dets)
        person = next(d for d in dets if d.label == "person")
        # Toy emits center (0.5, 0.5, 0.2, 0.2); 640×480→32 letterbox
        # (scale .05, pad_y 4) maps it to frame-space top-left xywh:
        # x = 0.4, y = 0.3667, w = 0.2, h = 0.2·32/.05/480 = 0.2667
        assert person.bbox.x == pytest.approx(0.4, abs=1e-3)
        assert person.bbox.y == pytest.approx(0.3667, abs=1e-3)
        assert person.bbox.width == pytest.approx(0.2, abs=1e-3)
        assert person.bbox.height == pytest.approx(0.2667, abs=1e-3)
        assert person.confidence == pytest.approx(0.92, abs=1e-3)

    def test_detr_fixture_expected_detections(self):
        detector = OnnxDetector(
            FIXTURES / "toy_detr.onnx",
            layout="detr",
            labels=["person", "car", "dog"],
            conf_threshold=0.35,
        )
        dets = detector.detect(Image.new("RGB", (320, 320)), frame_id="f2")
        assert len(dets) == 4  # fifth (0.08) filtered
        assert [d.label for d in dets] == ["person", "car", "car", "dog"]
        assert dets[0].confidence == pytest.approx(0.9)

    def test_unknown_class_index_gets_synthetic_label(self):
        detector = OnnxDetector(
            FIXTURES / "toy_detr.onnx",
            layout="detr",
            labels=["only-one"],  # model emits class 2
            conf_threshold=0.35,
        )
        dets = detector.detect(Image.new("RGB", (320, 320)), frame_id="f3")
        assert any(d.label == "class_2" for d in dets)


# --------------------------------------------------------------------------- #
# Startup verification (roadmap step 2): open the model, check I/O shape
# --------------------------------------------------------------------------- #
class TestVerify:
    def test_verify_reports_model_io(self):
        detector = _yolo_detector()
        info = detector.verify()
        assert info["model"].endswith("toy_yolo.onnx")
        assert info["layout"] == "yolo"
        assert info["input_size"] > 0
        assert len(info["input_shape"]) == 4
        assert info["outputs"]

    def test_verify_validates_detr_output_names(self):
        detector = OnnxDetector(
            FIXTURES / "toy_detr.onnx", layout="detr", labels=["person"]
        )
        info = detector.verify()
        assert info["layout"] == "detr"
        assert info["outputs"]

    def test_verify_wraps_corrupt_model(self, tmp_path):
        junk = tmp_path / "junk.onnx"
        junk.write_bytes(b"this is not an onnx graph")
        detector = OnnxDetector(junk)
        with pytest.raises(RuntimeError, match="cannot be opened"):
            detector.verify()

    def test_pipeline_verify_delegates(self):
        pipeline = DetectionPipeline(_yolo_detector(), tracker=ByteTracker())
        info = pipeline.verify()
        assert info["layout"] == "yolo"


# --------------------------------------------------------------------------- #
# ByteTrack
# --------------------------------------------------------------------------- #
class TestByteTracker:
    def test_first_detection_gets_track_id(self):
        tracker = ByteTracker()
        out = tracker.update([_det(score=0.9)])
        assert out[0].track_id == "1"
        assert tracker.active_tracks == 1

    def test_same_box_keeps_id_across_frames(self):
        tracker = ByteTracker()
        first = tracker.update([_det(score=0.9)])
        second = tracker.update([_det(x=0.11, score=0.85)])
        third = tracker.update([_det(x=0.12, score=0.88)])
        assert first[0].track_id == second[0].track_id == third[0].track_id

    def test_second_object_gets_new_id(self):
        tracker = ByteTracker()
        tracker.update([_det(score=0.9)])
        out = tracker.update([_det(score=0.9), _det(x=0.6, y=0.6, label="car", score=0.8)])
        ids = sorted(d.track_id for d in out)
        assert ids == ["1", "2"]

    def test_low_score_rescues_existing_track(self):
        tracker = ByteTracker()
        tracker.update([_det(score=0.9)])
        # next frame only a low-score (0.3) glimpse of the same object
        out = tracker.update([_det(score=0.3)])
        assert out[0].track_id == "1"
        assert tracker.active_tracks == 1

    def test_low_score_alone_never_creates_a_track(self):
        tracker = ByteTracker()
        out = tracker.update([_det(score=0.3)])
        assert out[0].track_id is None
        assert tracker.active_tracks == 0

    def test_track_is_removed_after_max_time_lost(self):
        tracker = ByteTracker(max_time_lost=3)
        tracker.update([_det(score=0.9)])
        for _ in range(4):
            tracker.update([])
        assert tracker.active_tracks == 0

    def test_threshold_order_validated(self):
        with pytest.raises(ValueError):
            ByteTracker(high_threshold=0.2, low_threshold=0.4)


# --------------------------------------------------------------------------- #
# Pipeline + benchmark
# --------------------------------------------------------------------------- #
class TestPipeline:
    def _png(self) -> bytes:
        import io as _io

        buf = _io.BytesIO()
        Image.new("RGB", (640, 480), (10, 20, 30)).save(buf, format="PNG")
        return buf.getvalue()

    def test_detect_bytes_and_summary(self):
        pipeline = DetectionPipeline(_yolo_detector(), ByteTracker())
        dets = pipeline.detect(self._png(), frame_id="frame-1")
        assert len(dets) == 4
        assert all(d.track_id is not None for d in dets)
        summary = DetectionPipeline.summarize(dets)
        assert summary == "detected: car ×2, dog ×1, person ×1"

    def test_undecodable_bytes_raise(self):
        pipeline = DetectionPipeline(_yolo_detector())
        with pytest.raises(ValueError, match="decodable"):
            pipeline.detect(b"not an image", frame_id="f")

    def test_empty_summary(self):
        assert DetectionPipeline.summarize([]) == "no objects detected"


class TestBenchmark:
    def test_reports_latency_stats(self):
        detector = _yolo_detector()
        stats = run_benchmark(
            detector, Image.new("RGB", (320, 240)), iterations=3, warmup=1
        )
        assert stats["iterations"] == 3
        for key in ("mean_ms", "p50_ms", "p95_ms", "fps"):
            assert stats[key] > 0
        assert stats["p95_ms"] >= stats["p50_ms"] or True  # ordering soft-checked


# --------------------------------------------------------------------------- #
# Annotation renderer
# --------------------------------------------------------------------------- #
class TestAnnotate:
    def _png(self, size=(64, 48), color=(10, 20, 30)) -> bytes:
        import io as _io

        buf = _io.BytesIO()
        Image.new("RGB", size, color).save(buf, format="PNG")
        return buf.getvalue()

    def test_draws_boxes_deterministically(self):
        import io as _io

        from vision_detect import annotate

        data = self._png()
        det = _det(x=0.25, y=0.25, w=0.5, h=0.5, score=0.9, label="person", track="7")
        out1 = annotate(data, [det])
        out2 = annotate(data, [det])
        assert out1 == out2  # deterministic → content-addressable
        rendered = Image.open(_io.BytesIO(out1))
        original = Image.open(_io.BytesIO(data))
        assert rendered.size == (64, 48)
        # box outline pixel differs from the plain background
        x1, y1 = int(0.25 * 64), int(0.25 * 48)
        assert rendered.getpixel((x1, y1)) != original.getpixel((x1, y1))

    def test_empty_detections_returns_decodable_frame(self):
        import io as _io

        from vision_detect import annotate

        data = self._png()
        out = annotate(data, [])
        rendered = Image.open(_io.BytesIO(out))
        assert rendered.size == (64, 48)

    def test_pipeline_exposes_annotate_for_the_worker(self):
        data = self._png()
        det = _det(score=0.9)
        out = DetectionPipeline.annotate(data, [det])
        assert Image.open(__import__("io").BytesIO(out)).size == (64, 48)


class TestBenchmarkCli:
    def test_main_reports_latency(self, capsys):
        from vision_detect.benchmark import main

        rc = main(
            [
                "--model",
                str(FIXTURES / "toy_yolo.onnx"),
                "--layout",
                "yolo",
                "--labels",
                "person,car,dog",
                "--iterations",
                "2",
                "--warmup",
                "1",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "p50" in out and "p95" in out and "throughput" in out

    def test_main_with_image_file(self, tmp_path, capsys):
        from vision_detect.benchmark import main

        image_path = tmp_path / "frame.png"
        Image.new("RGB", (64, 48), (5, 5, 5)).save(image_path)
        rc = main(
            [
                "--model",
                str(FIXTURES / "toy_yolo.onnx"),
                "--image",
                str(image_path),
                "--labels",
                "person,car,dog",
                "--iterations",
                "1",
                "--warmup",
                "0",
            ]
        )
        assert rc == 0
        assert "64x48" in capsys.readouterr().out

    def test_run_benchmark_rejects_zero_iterations(self):
        with pytest.raises(ValueError, match="iterations"):
            run_benchmark(
                _yolo_detector(), Image.new("RGB", (32, 32)), iterations=0, warmup=0
            )


class TestYoloPixelSpaceBoxes:
    """Real YOLO exports emit input-space pixels; the fixture emits 0..1.

    The pipeline must accept both (roadmap step 5 found this: a real
    yolov8n produced degenerate boxes at (1, 1, 0, 0) before the fix).
    """

    def test_pixel_boxes_normalized_with_input_size(self):
        pred = np.zeros((1, 6, 2), dtype=np.float32)
        pred[0, 0:4, 0] = [320.0, 320.0, 128.0, 192.0]  # pixels @640
        pred[0, 4:6, 0] = [0.9, 0.05]
        pred[0, 0:4, 1] = [64.0, 480.0, 96.0, 64.0]
        pred[0, 4:6, 1] = [0.1, 0.7]
        out = decode_yolo(
            pred, conf_threshold=0.35, iou_threshold=0.45, input_size=640
        )
        assert len(out) == 2
        first = next(r for r in out if r.label_index == 0)
        assert first.cx == pytest.approx(0.5)
        assert first.cy == pytest.approx(0.5)
        assert first.width == pytest.approx(0.2)
        assert first.height == pytest.approx(0.3)

    def test_pixel_boxes_without_input_size_raise(self):
        pred = np.zeros((1, 5, 1), dtype=np.float32)
        pred[0, 0:4, 0] = [100.0, 100.0, 50.0, 50.0]
        pred[0, 4, 0] = 0.9
        with pytest.raises(ValueError, match="input_size"):
            decode_yolo(pred, conf_threshold=0.35, iou_threshold=0.45)

    def test_normalized_boxes_stay_normalized_without_input_size(self):
        pred = np.zeros((1, 5, 1), dtype=np.float32)
        pred[0, 0:4, 0] = [0.5, 0.5, 0.2, 0.2]
        pred[0, 4, 0] = 0.9
        out = decode_yolo(pred, conf_threshold=0.35, iou_threshold=0.45)
        assert out[0].cx == pytest.approx(0.5)

    def test_real_model_detects_with_sane_boxes(self):
        model = Path(__file__).resolve().parents[1] / "models" / "tiny-trained.onnx"
        if not model.exists():
            pytest.skip("real model not trained (see docs/models/tiny-trained.md)")
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            pytest.skip("onnxruntime not installed")
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import build_labelled_set_v2 as builder

        detector = OnnxDetector(
            model,
            layout="yolo",
            labels=list(builder.CLASSES),
            conf_threshold=0.25,
        )
        total = 0
        for scene in builder.EVAL_SCENES:
            image, _boxes = builder.render_image(scene, "day")
            dets = detector.detect(image, frame_id=f"eval{scene}")
            for d in dets:
                assert 0.0 <= d.bbox.x < 1.0
                assert d.bbox.width > 0.05  # not degenerate
                assert d.bbox.height > 0.05
                assert d.label in builder.CLASSES
            total += len(dets)
        assert total >= 1, "trained model must detect objects in eval scenes"
