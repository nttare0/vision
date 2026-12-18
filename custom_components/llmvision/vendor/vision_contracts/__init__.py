"""Typed contracts for the Vision platform.

Framework-independent by design: this package must never import
``homeassistant`` or any web framework (enforced by tests).
"""

from .analysis import AnalysisRequest, AnalysisResult, Source, SourceType
from .cameras import CameraConfig, CameraState, CameraStatus
from .audit import AuditLog
from .detections import BoundingBox, Detection, Track
from .geometry import Region
from .rules import RuleConfig, RuleKind, RuleLine
from .events import Event, Provenance, Severity
from .jobs import AnalysisJob, JobStatus
from .media import Frame, MediaReference, MediaSniff, sniff_media

__version__ = "0.1.0"

__all__ = [
    "AnalysisJob",
    "AnalysisRequest",
    "AnalysisResult",
    "AuditLog",
    "BoundingBox",
    "CameraConfig",
    "CameraState",
    "CameraStatus",
    "Detection",
    "Event",
    "Frame",
    "JobStatus",
    "MediaReference",
    "MediaSniff",
    "Provenance",
    "Region",
    "RuleConfig",
    "RuleKind",
    "RuleLine",
    "Severity",
    "Source",
    "SourceType",
    "Track",
    "__version__",
    "sniff_media",
]
