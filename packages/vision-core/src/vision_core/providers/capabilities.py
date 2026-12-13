"""Provider capability declarations and request/feature negotiation."""

from __future__ import annotations

from pydantic import BaseModel

from .errors import UnsupportedFeatureError
from .protocol import ProviderRequest


class ProviderCapabilities(BaseModel):
    """What a provider implementation actually supports."""

    image_input: bool = True
    multi_image: bool = False
    json_schema: bool = False
    structured_output: bool = False
    streaming: bool = False

    model_config = {"frozen": True}


def ensure_supported(
    request: ProviderRequest, capabilities: ProviderCapabilities, provider: str
) -> None:
    """Raise UnsupportedFeatureError before any network call if impossible."""
    images = [p for p in request.parts if p.type == "image"]

    if images and not capabilities.image_input:
        raise UnsupportedFeatureError(
            f"provider '{provider}' does not support image input", provider=provider
        )
    if len(images) > 1 and not capabilities.multi_image:
        raise UnsupportedFeatureError(
            f"provider '{provider}' does not support multi-image prompts "
            f"({len(images)} images)",
            provider=provider,
        )
    if request.response_schema and not (
        capabilities.json_schema or capabilities.structured_output
    ):
        raise UnsupportedFeatureError(
            f"provider '{provider}' does not support structured output",
            provider=provider,
        )
