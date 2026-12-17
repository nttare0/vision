"""OpenAI chat-completions adapter.

Converts the canonical ``ProviderRequest`` into an OpenAI-style
``/chat/completions`` payload and normalizes the response. A configurable
``base_url`` makes this the structural adapter for OpenAI-compatible
endpoints (OpenRouter, Groq, LocalAI, Ollama, Mistral, custom gateways).
"""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable

from . import _http
from .capabilities import ProviderCapabilities, ensure_supported
from .errors import InvalidResponseError, ServerError
from .protocol import (
    ProviderRequest,
    ProviderResponse,
    TokenUsage,
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MAX_TOKENS = 1024


def _strict_schema(schema: dict) -> dict:
    """Copy the schema and default ``additionalProperties: false`` (strict mode)."""
    out = dict(schema)
    out.setdefault("additionalProperties", False)
    return out


class OpenAIAdapter:
    """OpenAI-compatible chat-completions provider (transport-injected)."""

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        transport: _http.TransportFn | _http.Transport | None = None,
        capabilities: ProviderCapabilities | None = None,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.default_max_tokens = default_max_tokens
        post: Callable[[str, dict, dict, float], Awaitable[_http.TransportResult]]
        if transport is None:
            post = _http.HttpxTransport().post
        elif hasattr(transport, "post"):
            post = transport.post
        else:
            post = transport
        self._transport_post = post
        self.capabilities = capabilities or ProviderCapabilities(
            image_input=True,
            multi_image=True,
            json_schema=True,
            structured_output=True,
        )

    # -- request side ---------------------------------------------------

    def request_url(self) -> str:
        normalized = (self.base_url or "").rstrip("/")
        if normalized.endswith("/v1"):
            return f"{normalized}/chat/completions"
        return normalized

    def headers(self) -> dict:
        return {
            "Content-type": "application/json",
            "Authorization": "Bearer " + self.api_key,
        }

    def build_payload(self, request: ProviderRequest) -> dict:
        content: list[dict] = []
        for part in request.parts:
            if part.type == "text":
                content.append({"type": "text", "text": part.text})
            else:
                mime = part.mime_type or "image/jpeg"
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{part.data_b64}"},
                    }
                )

        messages: list[dict] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": content})

        payload: dict = {
            "model": request.model or self.model,
            "messages": messages,
            "max_completion_tokens": request.max_tokens or self.default_max_tokens,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.response_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": _strict_schema(request.response_schema),
                    "strict": True,
                },
            }
        return payload

    # -- response side --------------------------------------------------

    @staticmethod
    def parse_response(
        body: object, *, provider: str, fallback_model: str
    ) -> ProviderResponse:
        if not isinstance(body, dict):
            raise InvalidResponseError(
                "response is not a JSON object", provider=provider
            )
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise InvalidResponseError("empty_response", provider=provider)
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        if not isinstance(message, dict):
            raise InvalidResponseError("invalid_response", provider=provider)
        text = message.get("content")
        if isinstance(text, list):  # newer APIs return content blocks
            text = "".join(
                block.get("text", "")
                for block in text
                if isinstance(block, dict) and block.get("type") == "text"
            )
        if not isinstance(text, str) or text == "":
            raise InvalidResponseError("invalid_response", provider=provider)

        usage = None
        raw_usage = body.get("usage")
        if isinstance(raw_usage, dict):
            usage = TokenUsage(
                prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
                completion_tokens=int(raw_usage.get("completion_tokens") or 0),
            )
        return ProviderResponse(
            provider=provider,
            model=str(body.get("model") or fallback_model),
            text=text,
            usage=usage,
        )

    # -- provider protocol ----------------------------------------------

    async def analyze(self, request: ProviderRequest) -> ProviderResponse:
        ensure_supported(request, self.capabilities, self.name)
        payload = self.build_payload(request)
        try:
            result = await self._transport_post(
                self.request_url(),
                self.headers(),
                payload,
                request.timeout_seconds,
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise _http.raise_for_timeout(self.name) from exc
        except OSError as exc:
            raise ServerError(str(exc), provider=self.name) from exc

        error = _http.map_status(
            result.status,
            provider=self.name,
            body=result.body,
            secrets=(self.api_key,),
        )
        if error is not None:
            raise error
        return self.parse_response(
            result.body, provider=self.name, fallback_model=request.model
        )
