"""Provider layer: protocol, errors, capabilities, factory, router, adapters."""

from ._http import HttpxTransport, Transport, TransportResult, map_status
from .anthropic import AnthropicAdapter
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
from .openai import OpenAIAdapter
from .protocol import (
    ContentPart,
    ProviderRequest,
    ProviderResponse,
    TokenUsage,
    VisionProvider,
)
from .router import ProviderRouter

__all__ = [
    "AnthropicAdapter",
    "AuthenticationError",
    "ContentPart",
    "HttpxTransport",
    "InvalidResponseError",
    "MockProvider",
    "OpenAIAdapter",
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
    "Transport",
    "TransportResult",
    "UnsupportedFeatureError",
    "VisionProvider",
    "ensure_supported",
    "map_status",
    "redact",
]
