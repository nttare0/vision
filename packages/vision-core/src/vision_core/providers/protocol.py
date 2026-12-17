"""Provider protocol and transport-level request/response contracts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .capabilities import ProviderCapabilities

from pydantic import BaseModel, Field, model_validator


class ContentPart(BaseModel):
    """One ordered part of a multimodal prompt (text or inline image)."""

    type: Literal["text", "image"]
    text: str | None = None
    data_b64: str | None = None
    mime_type: str | None = None

    @model_validator(mode="after")
    def _payload_matches_type(self) -> ContentPart:
        if self.type == "text" and self.text is None:
            raise ValueError("text parts require a 'text' value")
        if self.type == "image" and not self.data_b64:
            raise ValueError("image parts require 'data_b64'")
        return self

    @classmethod
    def from_text(cls, text: str) -> ContentPart:
        return cls(type="text", text=text)

    @classmethod
    def from_image_b64(cls, data_b64: str, mime_type: str = "image/jpeg") -> ContentPart:
        return cls(type="image", data_b64=data_b64, mime_type=mime_type)


class ProviderRequest(BaseModel):
    """Normalized provider request — one model call, transport-agnostic."""

    model: str
    parts: list[ContentPart] = Field(min_length=1)
    system: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    response_schema: dict | None = None
    timeout_seconds: float = Field(default=60.0, gt=0)
    metadata: dict = Field(default_factory=dict)  # e.g. request_id, source_id


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ProviderResponse(BaseModel):
    """Normalized provider response — identical shape for every provider."""

    provider: str
    model: str
    text: str | None = None
    data: dict | None = None
    usage: TokenUsage | None = None
    latency_ms: float | None = None


@runtime_checkable
class VisionProvider(Protocol):
    """Anything that can turn a ProviderRequest into a ProviderResponse."""

    name: str
    capabilities: ProviderCapabilities

    async def analyze(self, request: ProviderRequest) -> ProviderResponse: ...
