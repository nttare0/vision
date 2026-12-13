"""Provider layer: protocol, errors, capabilities, factory, router, mock."""

from .capabilities import ProviderCapabilities, ensure_supported
from .errors import (
    AuthenticationError,
    InvalidResponseError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
    UnsupportedFeatureError,
    redact,
)
from .factory import ProviderFactory
from .mock import MockProvider
from .protocol import (
    ContentPart,
    ProviderRequest,
    ProviderResponse,
    TokenUsage,
    VisionProvider,
)
from .router import ProviderRouter

__all__ = [
    "AuthenticationError",
    "ContentPart",
    "InvalidResponseError",
    "MockProvider",
    "ProviderCapabilities",
    "ProviderError",
    "ProviderFactory",
    "ProviderRequest",
    "ProviderResponse",
    "ProviderRouter",
    "ProviderTimeoutError",
    "RateLimitError",
    "ServerError",
    "TokenUsage",
    "UnsupportedFeatureError",
    "VisionProvider",
    "ensure_supported",
    "redact",
]
