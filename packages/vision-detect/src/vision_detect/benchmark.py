"""Latency benchmark for the ONNX detection path.

Run against a real model::

    python -m vision_detect.benchmark --model /models/rf_detr.onnx \\
        --layout detr --iterations 50 [--image frame.jpg] [--size 640]
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
from PIL import Image

from .detector import OnnxDetector


def _peak_rss_mb() -> float | None:
    """Process peak resident set size in MiB (None where unsupported)."""
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes.
    import sys

    return rss / 1024.0 if sys.platform != "darwin" else rss / (1024.0 * 1024.0)


def run_benchmark(
    detector: OnnxDetector,
    image: Image.Image,
    *,
    iterations: int = 50,
    warmup: int = 5,
) -> dict[str, float | None]:
    """Time ``iterations`` detections after ``warmup`` runs → latency stats.

    Wall-clock latency (ms) plus CPU time per detection and the process
    peak RSS — the end-to-end resource picture roadmap step 5 asks for.
    """
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    for _ in range(warmup):
        detector.detect(image, frame_id="warmup")
    samples: list[float] = []
    cpu_start = time.process_time()
    for i in range(iterations):
        started = time.perf_counter()
        detector.detect(image, frame_id=f"bench-{i}")
        samples.append((time.perf_counter() - started) * 1000.0)
    cpu_total_ms = (time.process_time() - cpu_start) * 1000.0
    samples.sort()
    return {
        "iterations": float(iterations),
        "mean_ms": statistics.fmean(samples),
        "p50_ms": statistics.median(samples),
        "p95_ms": samples[min(len(samples) - 1, int(len(samples) * 0.95))],
        "min_ms": samples[0],
        "max_ms": samples[-1],
        "fps": 1000.0 / statistics.fmean(samples),
        "cpu_ms": cpu_total_ms / iterations,
        "peak_rss_mb": _peak_rss_mb(),
    }


def _synthetic_image(width: int = 1280, height: int = 720) -> Image.Image:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark the ONNX detection path")
    parser.add_argument("--model", required=True, help="path to the .onnx model")
    parser.add_argument("--layout", default="yolo", choices=["yolo", "detr"])
    parser.add_argument("--size", type=int, default=None, help="input size (default: from model)")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument(
        "--labels",
        default=None,
        help="comma-separated class names in model order (default: COCO-80)",
    )
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--image", default=None, help="frame to run (default: synthetic)")
    args = parser.parse_args(argv)

    labels = (
        [part.strip() for part in args.labels.split(",") if part.strip()]
        if args.labels
        else None
    )
    detector = OnnxDetector(
        args.model,
        layout=args.layout,
        labels=labels,
        input_size=args.size,
        conf_threshold=args.conf,
    )
    image = Image.open(args.image).convert("RGB") if args.image else _synthetic_image()
    stats = run_benchmark(
        detector, image, iterations=args.iterations, warmup=args.warmup
    )
    print(f"model:        {detector.model_name} ({detector.layout})")
    print(f"image:        {image.size[0]}x{image.size[1]}")
    print(f"iterations:   {int(stats['iterations'] or 0)}")
    print(f"mean:         {stats['mean_ms']:.2f} ms")
    print(f"p50:          {stats['p50_ms']:.2f} ms")
    print(f"p95:          {stats['p95_ms']:.2f} ms")
    print(f"min/max:      {stats['min_ms']:.2f} / {stats['max_ms']:.2f} ms")
    print(f"throughput:   {stats['fps']:.1f} fps")
    print(f"cpu/detect:   {stats['cpu_ms']:.2f} ms")
    if stats.get("peak_rss_mb") is not None:
        print(f"peak RSS:     {stats['peak_rss_mb']:.1f} MiB")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
