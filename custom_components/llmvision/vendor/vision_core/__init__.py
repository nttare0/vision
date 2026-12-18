"""vision-core: framework-independent engine core."""

__version__ = "0.1.0"

from .cameras import CameraDisabled, CameraManager, CameraNotFound
from .imaging import region_mean_diff
from .lines import CountingLine, crossing_direction
from .notify import NotifyingEventRepository, WebhookNotifier
from .pipeline import VisionEngine
from .rules import RuleEngine
from .providers import (
    ProviderCapabilities,
    ProviderError,
    ProviderFactory,
    ProviderRequest,
    ProviderResponse,
    ProviderRouter,
    VisionProvider,
)
from .tracking import CentroidTracker, ObjectTracker, TrackedObject
from .worker import (
    AnalysisWorker,
    error_category,
    event_from_result,
    retry_delay_seconds,
)

__all__ = [
    "AnalysisWorker",
    "CameraDisabled",
    "CameraManager",
    "CameraNotFound",
    "CentroidTracker",
    "CountingLine",
    "NotifyingEventRepository",
    "ObjectTracker",
    "ProviderCapabilities",
    "ProviderError",
    "ProviderFactory",
    "ProviderRequest",
    "ProviderResponse",
    "ProviderRouter",
    "RuleEngine",
    "TrackedObject",
    "VisionEngine",
    "VisionProvider",
    "WebhookNotifier",
    "__version__",
    "crossing_direction",
    "error_category",
    "region_mean_diff",
    "event_from_result",
    "retry_delay_seconds",
]
