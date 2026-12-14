"""vision-traffic: detection, tracking and directional counting (blueprint §6.3)."""

__version__ = "0.1.0"

from .aggregate import (
    CountRecord,
    TrafficAggregator,
    TrafficReport,
    ValidationIssue,
)
from .analyzer import IntervalWindow, TrafficAnalyzer
from .detector import (
    Frame,
    MotionDetector,
    ObjectDetector,
    SequenceDetector,
    SizeClassifier,
)
from .lines import CountingLine, crossing_direction
from .tracking import CentroidTracker, ObjectTracker, TrackedObject

__all__ = [
    "CentroidTracker",
    "CountRecord",
    "CountingLine",
    "Frame",
    "IntervalWindow",
    "MotionDetector",
    "ObjectDetector",
    "ObjectTracker",
    "SequenceDetector",
    "SizeClassifier",
    "TrafficAggregator",
    "TrafficAnalyzer",
    "TrafficReport",
    "TrackedObject",
    "ValidationIssue",
    "__version__",
    "crossing_direction",
]
