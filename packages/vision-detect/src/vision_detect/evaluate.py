"""Repeatable accuracy + latency evaluation on a labelled dataset (step 5).

    python -m vision_detect.evaluate --model models/tiny-trained.onnx \
        --labels person,cat,horse,cup \
        --dataset datasets/labelled-v2 \
        [--verify-sha256 <hex>] [--report report.json] [--min-map50 0.0]

Produces a benchmark report with model/version/hardware/dataset
identity (sha256), detection accuracy (per-class precision, recall,
AP50, mAP, mAP50-95), tracking metrics for annotated sequences (ID
switches, MOTA, IDF1, HOTA) and latency/CPU/peak-RSS. Nothing here claims a
model is production-ready — the numbers describe exactly the dataset
that was fed in.

Dataset JSON (boxes are normalized ``xywh``, top-left origin)::

    {
      "name": "labelled-v1",
      "images": [
        {"id": "astro", "file": "images/astro.png",
         "boxes": [{"xywh": [0.3, 0.4, 0.2, 0.3], "label": "person"}]}
      ],
      "sequences": [
        {"id": "shift", "frames": [
          {"file": "images/seq/00.png",
           "boxes": [{"xywh": [...], "label": "person", "track": "t1"}]}
        ]}
      ]
    }
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

from PIL import Image

from .benchmark import run_benchmark
from .detector import OnnxDetector
from .labels import COCO_LABELS
from .metrics import evaluate_detection, evaluate_tracking
from .tracker import ByteTracker


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(path: Path) -> dict:
    """Load + validate the labelled dataset JSON (clear errors only).

    ``path`` may be the dataset **directory** (``datasets/labelled-v2``)
    or the annotations file itself — every documented reproduce command
    passes the directory, so resolving it here keeps those commands
    working instead of failing on a directory read (V-20).
    """
    path = Path(path)
    if path.is_dir():
        path = path / "annotations.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read dataset {path}: {exc}") from exc
    if not isinstance(data.get("images"), list) or not data["images"]:
        raise ValueError("dataset must contain a non-empty 'images' list")
    known_labels: set[str] = set()
    for i, entry in enumerate(data["images"]):
        if not entry.get("file") or not isinstance(entry.get("boxes"), list):
            raise ValueError(f"images[{i}] needs 'file' and 'boxes'")
        for j, box in enumerate(entry["boxes"]):
            xywh = box.get("xywh")
            if (
                not isinstance(xywh, list)
                or len(xywh) != 4
                or not box.get("label")
            ):
                raise ValueError(f"images[{i}].boxes[{j}] needs xywh[4] + label")
            if any(not (0.0 <= float(v) <= 1.0) for v in xywh):
                raise ValueError(
                    f"images[{i}].boxes[{j}] must be normalized 0..1"
                )
            known_labels.add(box["label"])
    for s in data.get("sequences", []):
        for fi, frame in enumerate(s.get("frames", [])):
            if not frame.get("file"):
                raise ValueError(f"sequence frame {fi} needs 'file'")
            for box in frame.get("boxes", []):
                known_labels.add(box.get("label", ""))
    data["_labels"] = sorted(known_labels)
    data["_path"] = str(path)
    return data


def _gate(map50: float, minimum: float) -> bool:
    """True when the report meets the ``--min-map50`` gate."""
    return map50 >= minimum


def _environment() -> dict:
    import onnxruntime

    try:  # best-effort CPU model name
        cpu = ""
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": cpu,
        "cpu_count": os.cpu_count(),
        "onnxruntime": onnxruntime.__version__,
    }


def evaluate(
    model: Path,
    dataset_path: Path,
    *,
    layout: str = "yolo",
    labels: list[str] | None = None,
    conf: float = 0.35,
    verify_sha256: str | None = None,
    benchmark_iterations: int = 30,
    split: str | None = "eval",
    nms_mode: str = "per-class",
) -> dict:
    """Run the full evaluation → report dict (see module docstring)."""
    if not model.is_file():
        raise ValueError(f"model not found: {model}")
    # Accept a dataset directory everywhere a file is accepted: image
    # paths inside the JSON are relative to the annotations file, so
    # resolve once here instead of making callers remember (V-20).
    dataset_path = Path(dataset_path)
    if dataset_path.is_dir():
        dataset_path = dataset_path / "annotations.json"
    model_sha = _sha256(model)
    if verify_sha256 and model_sha != verify_sha256.lower():
        raise ValueError(
            f"model checksum mismatch: expected {verify_sha256}, got {model_sha}"
        )
    dataset = load_dataset(dataset_path)
    label_names = labels if labels is not None else list(COCO_LABELS)
    unknown = [lbl for lbl in dataset["_labels"] if lbl and lbl not in label_names]
    if unknown:
        raise ValueError(
            f"dataset labels not in model class map: {unknown} "
            "(pass --labels in model class order)"
        )

    if nms_mode not in ("per-class", "agnostic"):
        raise ValueError(f"unknown nms_mode: {nms_mode!r}")
    detector = OnnxDetector(
        model,
        layout=layout,
        labels=labels,
        conf_threshold=conf,
        nms_class_agnostic=nms_mode == "agnostic",
    )
    verify = detector.verify()

    # Split-aware evaluation (V-17): datasets that tag images with
    # "split" are evaluated on the held-out split only — training
    # scenes must not inflate the report. Datasets without splits
    # (labelled-v1) evaluate every image, as before.
    entries = [
        e
        for e in dataset["images"]
        if split in ("all", None) or e.get("split", split) == split
    ]
    if not entries:
        raise ValueError(
            f"no images match split {split!r} (dataset has "
            f"{sorted({e.get('split') for e in dataset['images']})})"
        )

    root = dataset_path.parent
    e2e_started = time.perf_counter()
    results = []
    conditions: list[str] = []
    image_hashes: list[str] = []
    first_image: Image.Image | None = None
    for entry in entries:
        conditions.append(str(entry.get("condition", "all")))
        img_path = root / entry["file"]
        if not img_path.is_file():
            raise ValueError(f"dataset image missing: {img_path}")
        image_hashes.append(_sha256(img_path))
        image = Image.open(img_path).convert("RGB")
        if first_image is None:
            first_image = image
        preds = [
            ((d.bbox.x, d.bbox.y, d.bbox.width, d.bbox.height), d.label, d.confidence)
            for d in detector.detect(image, frame_id=str(entry["id"]))
        ]
        gts = [
            (
                (
                    float(b["xywh"][0]),
                    float(b["xywh"][1]),
                    float(b["xywh"][2]),
                    float(b["xywh"][3]),
                ),
                b["label"],
            )
            for b in entry["boxes"]
        ]
        results.append((preds, gts))
    detection = evaluate_detection(results)

    # Per-condition breakdown (V-17): daylight/night/blur/occlusion/
    # crowd/scale slices so degradation is visible instead of averaged
    # away.
    by_condition: dict[str, dict] = {}
    for cond in sorted(set(conditions)):
        subset = [r for r, c in zip(results, conditions) if c == cond]
        by_condition[cond] = evaluate_detection(subset).as_dict()

    tracking_reports = []
    for seq in dataset.get("sequences", []):
        gt_frames = []
        pred_frames = []
        tracker = ByteTracker()
        for frame in seq["frames"]:
            img_path = root / frame["file"]
            if not img_path.is_file():
                raise ValueError(f"sequence image missing: {img_path}")
            image_hashes.append(_sha256(img_path))
            image = Image.open(img_path).convert("RGB")
            dets = tracker.update(
                detector.detect(image, frame_id=f"{seq['id']}"),
                frame_id=frame["file"],
            )
            pred_frames.append(
                [
                    (
                        (d.bbox.x, d.bbox.y, d.bbox.width, d.bbox.height),
                        d.label,
                        d.track_id or f"untracked-{frame['file']}-{i}",
                    )
                    for i, d in enumerate(dets)
                ]
            )
            gt_frames.append(
                [
                    (
                        (
                            float(b["xywh"][0]),
                            float(b["xywh"][1]),
                            float(b["xywh"][2]),
                            float(b["xywh"][3]),
                        ),
                        b["label"],
                        str(b.get("track", f"gt-{i}")),
                    )
                    for i, b in enumerate(frame.get("boxes", []))
                ]
            )
        tracking_reports.append(
            {"id": seq.get("id", "?"), **evaluate_tracking(gt_frames, pred_frames).as_dict()}
        )

    if benchmark_iterations >= 1:
        latency = run_benchmark(
            detector,
            first_image or Image.new("RGB", (640, 480)),
            iterations=benchmark_iterations,
            warmup=3,
        )
    else:
        # Used by sweep_operating_points: accuracy only, no timing noise.
        latency = {
            "iterations": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "fps": 0.0,
            "cpu_ms": 0.0,
            "peak_rss_mb": None,
            "skipped": True,
        }
    e2e_seconds = time.perf_counter() - e2e_started
    dataset_tree_sha = hashlib.sha256(
        (dataset_path.read_bytes() + "".join(sorted(image_hashes)).encode())
    ).hexdigest()
    detection_out = detection.as_dict()
    detection_out["by_condition"] = by_condition
    detection_out["images_evaluated"] = len(entries)
    detection_out["split"] = split if split else "all"
    return {
        "model": {
            "path": str(model),
            "sha256": model_sha,
            "layout": layout,
            "conf_threshold": conf,
            "nms": nms_mode,
            "verify": verify,
        },
        "dataset": {
            "path": str(dataset_path),
            "name": dataset.get("name", dataset_path.stem),
            "tree_sha256": dataset_tree_sha,
            "images": len(dataset["images"]),
            "sequences": len(dataset.get("sequences", [])),
            "labels": dataset["_labels"],
        },
        "environment": _environment(),
        "latency": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in latency.items()},
        "end_to_end_seconds": round(e2e_seconds, 3),
        "accuracy": detection_out,
        "tracking": tracking_reports,
    }


def sweep_operating_points(
    model: Path,
    dataset_path: Path,
    *,
    confs: list[float] | None = None,
    layout: str = "yolo",
    labels: list[str] | None = None,
    nms_mode: str = "per-class",
    split: str | None = "eval",
    benchmark_iterations: int = 0,
    verify_sha256: str | None = None,
) -> list[dict]:
    """Score micro precision/recall across confidence thresholds (V-20).

    A confidence threshold is an *operating point*, not a property of
    the model: on a small detector the useful question is "how much
    precision do I buy per point of recall". This re-runs the normal
    evaluation at each threshold (decode + NMS happen at that
    threshold, so the numbers match what a deployment would actually
    see) and returns one row per point, sorted by threshold, each
    tagged with ``f1``.

    ``benchmark_iterations=0`` skips the latency loop — a sweep is
    about accuracy and re-benchmarking every point wastes wall time.
    """
    grid = confs if confs is not None else [
        round(0.05 * i, 2) for i in range(10, 20)  # 0.50 .. 0.95
    ]
    points: list[dict] = []
    for conf in grid:
        report = evaluate(
            model,
            dataset_path,
            layout=layout,
            labels=labels,
            conf=conf,
            verify_sha256=verify_sha256,
            benchmark_iterations=benchmark_iterations,
            split=split,
            nms_mode=nms_mode,
        )
        acc = report["accuracy"]
        precision = float(acc["precision"])
        recall = float(acc["recall"])
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        points.append(
            {
                "conf": conf,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "map50": acc["map50"],
                "map50_95": acc["map"],
            }
        )
    return points


def best_operating_point(points: list[dict]) -> dict | None:
    """The row with the highest F1 (ties → higher threshold)."""
    if not points:
        return None
    return max(points, key=lambda p: (p["f1"], p["conf"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate an ONNX detector on a labelled dataset"
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--layout", default="yolo", choices=["yolo", "detr"])
    parser.add_argument(
        "--labels",
        default=None,
        help="comma-separated class names in model order (default COCO-80)",
    )
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument(
        "--verify-sha256",
        default=None,
        help="fail when the model file hash differs (pin it in the model card)",
    )
    parser.add_argument("--report", type=Path, default=None, help="write JSON report here")
    parser.add_argument(
        "--split",
        default="eval",
        choices=["eval", "train", "all"],
        help="which labelled split to evaluate (datasets without splits: all)",
    )
    parser.add_argument(
        "--nms",
        dest="nms_mode",
        default="per-class",
        choices=["per-class", "agnostic"],
        help=(
            "NMS mode: per-class (YOLO convention, default) or agnostic "
            "(collapse cross-class duplicates — right for multi-label "
            "heads such as the bundled tiny-trained model)"
        ),
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help=(
            "also sweep confidence thresholds and report precision/recall/F1 "
            "per operating point (adds ~2 s per point)"
        ),
    )
    parser.add_argument(
        "--sweep-step",
        type=float,
        default=0.05,
        help="threshold step for --sweep over 0.50..0.95 (default 0.05)",
    )
    parser.add_argument("--benchmark-iterations", type=int, default=30)
    parser.add_argument(
        "--min-map50",
        type=float,
        default=0.0,
        help="exit 3 when mAP50 is below this gate (0 disables)",
    )
    args = parser.parse_args(argv)
    labels = (
        [p.strip() for p in args.labels.split(",") if p.strip()]
        if args.labels
        else None
    )
    report = evaluate(
        args.model,
        args.dataset,
        layout=args.layout,
        labels=labels,
        conf=args.conf,
        verify_sha256=args.verify_sha256,
        nms_mode=args.nms_mode,
        benchmark_iterations=args.benchmark_iterations,
        split=args.split,
    )
    points: list[dict] = []
    if args.sweep:
        step = args.sweep_step if args.sweep_step > 0 else 0.05
        grid = [round(0.5 + step * i, 4) for i in range(int(round(0.45 / step)) + 1)]
        grid = [c for c in grid if 0.5 <= c <= 0.95]
        print(f"sweeping {len(grid)} operating points ({grid[0]:.2f}..{grid[-1]:.2f})…")
        points = sweep_operating_points(
            args.model,
            args.dataset,
            confs=grid,
            layout=args.layout,
            labels=labels,
            nms_mode=args.nms_mode,
            split=args.split,
            benchmark_iterations=0,
            verify_sha256=args.verify_sha256,
        )
        report["operating_points"] = points
        report["recommended"] = best_operating_point(points)

    acc = report["accuracy"]
    print(f"model:      {report['model']['path']}")
    print(f"sha256:     {report['model']['sha256']}")
    print(f"dataset:    {report['dataset']['name']} "
          f"({report['dataset']['images']} images, tree {report['dataset']['tree_sha256'][:12]}…)")
    print(f"mAP50:      {acc['map50']:.4f}   mAP50-95: {acc['map']:.4f}")
    print(f"precision:  {acc['precision']:.4f}   recall:   {acc['recall']:.4f}")
    for label, m in acc["per_class"].items():
        print(f"  {label:12s} AP50={m['ap50']:.4f} P={m['precision']:.4f} "
              f"R={m['recall']:.4f} support={m['support']}")
    for cond, m in acc.get("by_condition", {}).items():
        print(f"  [{cond:10s}] mAP50={m['map50']:.4f} P={m['precision']:.4f} "
              f"R={m['recall']:.4f} n={m.get('support', '?')}")
    for t in report["tracking"]:
        print(f"tracking[{t['id']}]: IDF1={t['idf1']:.4f} MOTA={t['mota']:.4f} "
              f"IDSW={t['id_switches']} HOTA={t['hota']:.4f} "
              f"(DetA={t['hota_det_a']:.4f} AssA={t['hota_ass_a']:.4f})")
    if points:
        print("operating points (precision/recall trade-off by conf):")
        best = best_operating_point(points) or {}
        for point in points:
            marker = "*" if point is best else " "
            print(f" {marker} conf {point['conf']:.2f}  P={point['precision']:.4f} "
                  f"R={point['recall']:.4f} F1={point['f1']:.4f} "
                  f"mAP50={point['map50']:.4f}")
        if best:
            print(f"recommended: conf {best['conf']:.2f} "
                  f"(max F1 {best['f1']:.4f})")
    lat = report["latency"]
    print(f"latency:    mean {lat['mean_ms']:.2f} ms  p95 {lat['p95_ms']:.2f} ms  "
          f"({lat['fps']:.1f} fps), cpu {lat['cpu_ms']:.2f} ms/detect, "
          f"peak RSS {lat.get('peak_rss_mb')} MiB")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(f"report:     {args.report}")
    if not _gate(acc["map50"], args.min_map50):
        print(
            f"GATE FAILED: mAP50 {acc['map50']:.4f} < required {args.min_map50}",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
