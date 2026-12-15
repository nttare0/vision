"""vision-retail: retail domain capabilities (blueprint §6.4)."""

__version__ = "0.1.0"

from .audit import ShelfAuditor, ShelfAudit
from .busy import BusyAnalysis, BusyBucket, BusyPeriodAnalyzer
from .footfall import FootfallCounter, FootfallSnapshot
from .planogram import RegionScore, ShelfChange, ShelfChangeDetector, ShelfRegion
from .queue import QueueEstimator, QueueRegion, QueueSnapshot

__all__ = [
    "BusyAnalysis",
    "BusyBucket",
    "BusyPeriodAnalyzer",
    "FootfallCounter",
    "FootfallSnapshot",
    "ShelfAuditor",
    "ShelfAudit",
    "QueueEstimator",
    "QueueRegion",
    "QueueSnapshot",
    "RegionScore",
    "ShelfChange",
    "ShelfChangeDetector",
    "ShelfRegion",
    "__version__",
]
