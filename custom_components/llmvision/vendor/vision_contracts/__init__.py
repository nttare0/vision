"""Typed contracts for the Vision platform.

Framework-independent by design: this package must never import
``homeassistant`` or any web framework (enforced by tests).
"""

from .analysis import AnalysisRequest, AnalysisResult, Source, SourceType
from .audit import AuditLog
from .detections import BoundingBox, Detection, Track
from .geometry import Region
from .events import Event, Provenance, Severity
from .jobs import AnalysisJob, JobStatus
from .media import Frame, MediaReference

__version__ = "0.1.0"

__all__ = [
    "AnalysisJob",
    "AnalysisRequest",
    "AnalysisResult",
    "AuditLog",
    "BoundingBox",
    "Detection",
    "Event",
    "Frame",
    "JobStatus",
    "MediaReference",
    "Provenance",
    "Region",
    "Severity",
    "Source",
    "SourceType",
    "Track",
    "__version__",
]
