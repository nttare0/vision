"""Anthropic Messages API adapter.

Converts the canonical ``ProviderRequest`` into an Anthropic
``/v1/messages`` payload (top-level system, content blocks, base64 image
sources) and normalizes the response, including structured-output tool
round-trips.
"""

from __future__ import annotations

import asyncio
import json
from typing import Awaitable, Callable

from . import _http
from .capabilities import ProviderCapabilities, ensure_supported
from .errors import InvalidResponseError, ServerError
from .protocol import ProviderRequest, ProviderResponse, TokenUsage

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 1024
STRUCTURED_TOOL_NAME = "return_structured_data"


class AnthropicAdapter:
    """Anthropic messages provider (transport-injected)."""

    name = "anthropic"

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
        self.base_url = base_url.rstrip("/")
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
        return f"{self.base_url}/messages"

    def headers(self) -> dict:
        return {
            "content-type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        }

    def build_payload(self, request: ProviderRequest) -> dict:
        content: list[dict] = []
        for part in request.parts:
            if part.type == "text":
                content.append({"type": "text", "text": part.text})
            else:
                content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": part.mime_type or "image/jpeg",
                            "data": part.data_b64,
                        },
                    }
                )

        payload: dict = {
            "model": request.model or self.model,
            "max_tokens": request.max_tokens or self.default_max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        if request.system:
            payload["system"] = request.system
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.response_schema:
            payload["tools"] = [
                {
                    "name": STRUCTURED_TOOL_NAME,
                    "description": (
                        "Return the analysis results in the specified JSON format"
                    ),
                    "input_schema": request.response_schema,
                }
            ]
            payload["tool_choice"] = {
                "type": "tool",
                "name": STRUCTURED_TOOL_NAME,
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
        blocks = body.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise InvalidResponseError("invalid_response", provider=provider)

        # Structured output returns the tool input as canonical JSON text.
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                text = json.dumps(block.get("input", {}))
                break
        else:
            text = "".join(
                block.get("text", "")
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "text"
            )
        if not text:
            raise InvalidResponseError("empty_response", provider=provider)

        usage = None
        raw_usage = body.get("usage")
        if isinstance(raw_usage, dict):
            usage = TokenUsage(
                prompt_tokens=int(raw_usage.get("input_tokens") or 0),
                completion_tokens=int(raw_usage.get("output_tokens") or 0),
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
