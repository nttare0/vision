"""vision-core: framework-independent engine core."""

__version__ = "0.1.0"

from .pipeline import VisionEngine
from .providers import (
    ProviderCapabilities,
    ProviderError,
    ProviderFactory,
    ProviderRequest,
    ProviderResponse,
    ProviderRouter,
    VisionProvider,
)
from .worker import (
    AnalysisWorker,
    error_category,
    event_from_result,
    retry_delay_seconds,
)

__all__ = [
    "AnalysisWorker",
    "ProviderCapabilities",
    "ProviderError",
    "ProviderFactory",
    "ProviderRequest",
    "ProviderResponse",
    "ProviderRouter",
    "VisionEngine",
    "VisionProvider",
    "__version__",
    "error_category",
    "event_from_result",
    "retry_delay_seconds",
]
