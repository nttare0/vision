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

__all__ = [
    "ProviderCapabilities",
    "ProviderError",
    "ProviderFactory",
    "ProviderRequest",
    "ProviderResponse",
    "ProviderRouter",
    "VisionEngine",
    "VisionProvider",
    "__version__",
]
