"""ONNX detection path with ByteTrack multi-object tracking.

Vendor-neutral: models are plain ``.onnx`` files (RF-DETR, YOLOv8/v11
exports, …) selected by output layout, results are the shared
``vision_contracts.Detection`` shape, and nothing here talks to a
cloud provider — inference runs locally via ONNX Runtime.
"""

from .annotate import annotate
from .benchmark import run_benchmark
from .detector import OnnxDetector
from .pipeline import DetectionPipeline
from .preprocess import LetterboxMeta, letterbox, unletterbox_cxcywh
from .tracker import ByteTracker

__version__ = "0.1.0"

__all__ = [
    "ByteTracker",
    "DetectionPipeline",
    "LetterboxMeta",
    "OnnxDetector",
    "annotate",
    "letterbox",
    "run_benchmark",
    "unletterbox_cxcywh",
    "__version__",
]
