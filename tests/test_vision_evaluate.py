"""Evaluation CLI: dataset validation, checksum gate, report structure.

Uses the toy fixture for plumbing only — no accuracy claims. The
real-model test runs only when the (unbundled) weights are present.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from vision_detect.evaluate import (
    _gate,
    best_operating_point,
    evaluate,
    load_dataset,
    main,
    sweep_operating_points,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TOY = REPO_ROOT / "tests" / "fixtures" / "toy_yolo.onnx"
TOY_LABELS = ["person", "car", "dog"]  # the fixture export's class map
REAL_MODEL = REPO_ROOT / "models" / "tiny-trained.onnx"
REAL_MODEL_LABELS = ["person", "cat", "horse", "cup"]


def _png(path: Path, size=(64, 64), color=(10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def _dataset(tmp_path: Path, *, boxes, sequences=None) -> Path:
    images = []
    for i in range(len(boxes) if isinstance(boxes, list) else 1):
        name = f"images/img{i}.png"
        _png(tmp_path / name)
        images.append(
            {
                "id": f"img{i}",
                "file": name,
                "boxes": boxes[i] if isinstance(boxes[0], list) else boxes,
            }
        )
    data = {"name": "unit", "images": images}
    if sequences:
        for si, seq in enumerate(sequences):
            frames = []
            for fi, frame_boxes in enumerate(seq):
                name = f"images/seq{si}_{fi}.png"
                _png(tmp_path / name)
                frames.append({"file": name, "boxes": frame_boxes})
            data.setdefault("sequences", []).append({"id": f"seq{si}", "frames": frames})
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(data))
    return path


class TestNmsMode:
    def test_report_records_nms_mode(self, tmp_path):
        dataset = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        report = evaluate(
            TOY, dataset, labels=TOY_LABELS, nms_mode="agnostic", split="all"
        )
        assert report["model"]["nms"] == "agnostic"

    def test_default_is_per_class(self, tmp_path):
        dataset = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        report = evaluate(TOY, dataset, labels=TOY_LABELS, split="all")
        assert report["model"]["nms"] == "per-class"

    def test_unknown_mode_rejected(self, tmp_path):
        dataset = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        with pytest.raises(ValueError, match="unknown nms_mode"):
            evaluate(TOY, dataset, labels=TOY_LABELS, nms_mode="fancy", split="all")


class TestDatasetPathForms:
    def test_directory_is_accepted(self, tmp_path):
        dataset = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        by_file = evaluate(TOY, dataset, labels=TOY_LABELS, split="all")
        by_dir = evaluate(TOY, dataset.parent, labels=TOY_LABELS, split="all")
        # Image paths resolve relative to the annotations file either way.
        assert by_dir["dataset"]["path"] == by_file["dataset"]["path"]
        assert by_dir["accuracy"]["precision"] == by_file["accuracy"]["precision"]

    def test_directory_without_annotations_names_the_file(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ValueError, match="annotations.json"):
            load_dataset(empty)


class TestOperatingPoints:
    def test_best_point_maximises_f1(self):
        points = [
            {"conf": 0.5, "precision": 0.1, "recall": 0.9, "f1": 0.18},
            {"conf": 0.8, "precision": 0.6, "recall": 0.5, "f1": 0.545},
            {"conf": 0.9, "precision": 0.9, "recall": 0.3, "f1": 0.45},
        ]
        assert best_operating_point(points)["conf"] == 0.8

    def test_best_point_ties_break_to_higher_threshold(self):
        points = [
            {"conf": 0.6, "precision": 0.5, "recall": 0.5, "f1": 0.5},
            {"conf": 0.9, "precision": 0.5, "recall": 0.5, "f1": 0.5},
        ]
        assert best_operating_point(points)["conf"] == 0.9
        assert best_operating_point([]) is None

    def test_sweep_returns_one_row_per_threshold(self, tmp_path):
        dataset = _dataset(
            tmp_path,
            boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]],
        )
        points = sweep_operating_points(
            TOY,
            dataset,
            confs=[0.5, 0.9],
            labels=TOY_LABELS,
            split="all",
            benchmark_iterations=0,
        )
        assert [p["conf"] for p in points] == [0.5, 0.9]
        for point in points:
            assert {"conf", "precision", "recall", "f1", "map50", "map50_95"} <= set(point)
            assert 0.0 <= point["precision"] <= 1.0
            assert 0.0 <= point["recall"] <= 1.0

    def test_sweep_without_benchmark_marks_latency_skipped(self, tmp_path):
        dataset = _dataset(
            tmp_path,
            boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]],
        )
        report = evaluate(
            TOY, dataset, labels=TOY_LABELS, split="all", benchmark_iterations=0
        )
        assert report["latency"]["skipped"] is True
        assert report["latency"]["iterations"] == 0


class TestLoadDataset:
    def test_valid_dataset_loads_and_collects_labels(self, tmp_path):
        path = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        data = load_dataset(path)
        assert data["images"][0]["id"] == "img0"
        assert data["_labels"] == ["person"]

    def test_missing_images_rejected(self, tmp_path):
        path = tmp_path / "d.json"
        path.write_text(json.dumps({"images": []}))
        with pytest.raises(ValueError, match="non-empty"):
            load_dataset(path)

    def test_bad_box_shape_rejected(self, tmp_path):
        path = tmp_path / "d.json"
        path.write_text(
            json.dumps(
                {"images": [{"file": "x.png", "boxes": [{"xywh": [0, 0], "label": "p"}]}]}
            )
        )
        with pytest.raises(ValueError, match="xywh"):
            load_dataset(path)

    def test_unnormalized_box_rejected(self, tmp_path):
        path = tmp_path / "d.json"
        path.write_text(
            json.dumps(
                {
                    "images": [
                        {"file": "x.png", "boxes": [{"xywh": [0, 0, 640, 480], "label": "p"}]}
                    ]
                }
            )
        )
        with pytest.raises(ValueError, match="normalized"):
            load_dataset(path)

    def test_unreadable_dataset_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="cannot read"):
            load_dataset(tmp_path / "missing.json")


class TestGate:
    def test_gate_math(self):
        assert _gate(0.5, 0.4) is True
        assert _gate(0.5, 0.5) is True
        assert _gate(0.4999, 0.5) is False
        assert _gate(0.0, 0.0) is True


class TestEvaluateToy:
    def test_checksum_mismatch_raises(self, tmp_path):
        path = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        with pytest.raises(ValueError, match="checksum mismatch"):
            evaluate(TOY, path, verify_sha256="0" * 64)

    def test_checksum_match_accepted(self, tmp_path):
        import hashlib

        good = hashlib.sha256(TOY.read_bytes()).hexdigest()
        path = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        report = evaluate(TOY, path, labels=["person", "car", "dog"], verify_sha256=good, benchmark_iterations=3)
        assert report["model"]["sha256"] == good

    def test_report_structure_and_bounds(self, tmp_path):
        # GT = the toy's own person box → deterministic perfect person AP;
        # other toy classes have no GT and are excluded from mAP.
        path = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        report = evaluate(TOY, path, labels=["person", "car", "dog"], benchmark_iterations=3)
        assert report["model"]["layout"] == "yolo"
        assert report["dataset"]["images"] == 1
        assert report["dataset"]["tree_sha256"]
        acc = report["accuracy"]
        assert 0.0 <= acc["map50"] <= 1.0
        assert 0.0 <= acc["map"] <= 1.0
        assert acc["per_class"]["person"]["support"] == 1
        assert acc["per_class"]["person"]["ap50"] == pytest.approx(1.0)
        lat = report["latency"]
        for key in ("mean_ms", "p95_ms", "fps", "cpu_ms", "peak_rss_mb", "iterations"):
            assert key in lat
        env = report["environment"]
        for key in ("python", "platform", "onnxruntime", "cpu_count"):
            assert key in env
        assert report["end_to_end_seconds"] > 0
        assert report["tracking"] == []

    def test_tracking_sequence_evaluated(self, tmp_path):
        # Full toy output as GT (identical frames) → perfect tracking.
        boxes = [
            {"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person", "track": "t1"},
            {"xywh": [0.1, 0.65, 0.1, 0.1], "label": "car", "track": "t2"},
            {"xywh": [0.74, 0.14, 0.12, 0.12], "label": "dog", "track": "t3"},
            {"xywh": [0.7, 0.7, 0.1, 0.1], "label": "car", "track": "t4"},
        ]
        path = _dataset(tmp_path, boxes=[boxes], sequences=[[boxes, boxes]])
        report = evaluate(TOY, path, labels=["person", "car", "dog"], benchmark_iterations=3)
        assert len(report["tracking"]) == 1
        t = report["tracking"][0]
        assert t["frames"] == 2
        assert t["idf1"] == pytest.approx(1.0)
        assert t["mota"] == pytest.approx(1.0)
        assert t["id_switches"] == 0

    def test_unknown_dataset_label_rejected(self, tmp_path):
        path = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "zebra"}]]
        )
        with pytest.raises(ValueError, match="zebra"):
            evaluate(TOY, path, labels=["person", "car", "dog"])

    def test_missing_model_rejected(self, tmp_path):
        path = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        with pytest.raises(ValueError, match="model not found"):
            evaluate(tmp_path / "nope.onnx", path)


class TestCli:
    def test_main_writes_report_and_exits_zero(self, tmp_path, capsys):
        path = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        out = tmp_path / "report.json"
        rc = main(
            [
                "--model", str(TOY),
                "--dataset", str(path),
                "--labels", "person,car,dog",
                "--report", str(out),
                "--benchmark-iterations", "3",
            ]
        )
        assert rc == 0
        assert out.is_file()
        report = json.loads(out.read_text())
        assert report["accuracy"]["map50"] == pytest.approx(1.0)
        captured = capsys.readouterr()
        assert "mAP50" in captured.out

    def test_main_gate_failure_exits_three(self, tmp_path, capsys):
        # GT far from every toy box → mAP50 = 0 → gate 0.5 fails.
        path = _dataset(
            tmp_path, boxes=[[{"xywh": [0.0, 0.0, 0.1, 0.1], "label": "person"}]]
        )
        rc = main(
            [
                "--model", str(TOY),
                "--dataset", str(path),
                "--labels", "person,car,dog",
                "--min-map50", "0.5",
                "--benchmark-iterations", "3",
            ]
        )
        assert rc == 3
        assert "GATE FAILED" in capsys.readouterr().err

    def test_main_checksum_failure_raises(self, tmp_path):
        path = _dataset(
            tmp_path, boxes=[[{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}]]
        )
        with pytest.raises(ValueError, match="checksum mismatch"):
            main(
                [
                    "--model", str(TOY),
                    "--dataset", str(path),
                    "--verify-sha256", "ab" * 32,
                ]
            )


class TestRealModelPlumbing:
    def test_real_model_full_report(self, tmp_path):
        if not REAL_MODEL.is_file():
            pytest.skip("real model not trained (see docs/models/tiny-trained.md)")
        path = _dataset(
            tmp_path, boxes=[[{"xywh": [0.2, 0.2, 0.6, 0.6], "label": "person"}]]
        )
        report = evaluate(
            REAL_MODEL, path, labels=REAL_MODEL_LABELS, benchmark_iterations=5
        )
        acc = report["accuracy"]
        assert acc["per_class"]["person"]["support"] == 1
        assert 0.0 <= acc["map50"] <= 1.0
        assert report["latency"]["mean_ms"] > 0


class TestSplitAndConditions:
    """V-17: held-out split filtering + per-condition breakdown."""

    def _tagged_dataset(self, tmp_path: Path) -> Path:
        images = []
        for i, (split, condition) in enumerate(
            [("train", "day"), ("eval", "day"), ("eval", "night")]
        ):
            name = f"images/t{i}.png"
            _png(tmp_path / name)
            images.append(
                {
                    "id": f"t{i}",
                    "file": name,
                    "split": split,
                    "condition": condition,
                    "boxes": [{"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}],
                }
            )
        path = tmp_path / "annotations.json"
        path.write_text(json.dumps({"name": "tagged", "images": images}))
        return path

    def test_eval_split_excludes_training_images(self, tmp_path):
        path = self._tagged_dataset(tmp_path)
        report = evaluate(
            TOY, path, labels=["person", "car", "dog"], benchmark_iterations=3
        )
        acc = report["accuracy"]
        assert acc["split"] == "eval"
        # only the two eval images were scored, not the train scene
        assert acc["images_evaluated"] == 2
        assert set(acc["by_condition"]) == {"day", "night"}

    def test_split_all_includes_everything(self, tmp_path):
        path = self._tagged_dataset(tmp_path)
        report = evaluate(
            TOY,
            path,
            labels=["person", "car", "dog"],
            benchmark_iterations=3,
            split="all",
        )
        assert report["accuracy"]["images_evaluated"] == 3

    def test_missing_split_raises_clear_error(self, tmp_path):
        # eval-only dataset, no train images to score
        _png(tmp_path / "images/e0.png")
        path = tmp_path / "annotations.json"
        path.write_text(
            json.dumps(
                {
                    "name": "eval-only",
                    "images": [
                        {
                            "id": "e0",
                            "file": "images/e0.png",
                            "split": "eval",
                            "condition": "day",
                            "boxes": [
                                {"xywh": [0.4, 0.4, 0.2, 0.2], "label": "person"}
                            ],
                        }
                    ],
                }
            )
        )
        with pytest.raises(ValueError, match="split"):
            evaluate(
                TOY,
                path,
                labels=["person", "car", "dog"],
                benchmark_iterations=1,
                split="train",
            )

    def test_by_condition_entries_are_structured(self, tmp_path):
        path = self._tagged_dataset(tmp_path)
        report = evaluate(
            TOY, path, labels=["person", "car", "dog"], benchmark_iterations=3
        )
        for cond, m in report["accuracy"]["by_condition"].items():
            assert cond in {"day", "night"}
            assert 0.0 <= m["map50"] <= 1.0
            assert "precision" in m and "recall" in m
