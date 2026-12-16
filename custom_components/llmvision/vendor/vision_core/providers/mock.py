"""Scripted provider for tests and dry runs — never performs network I/O."""

from __future__ import annotations

from collections.abc import Callable

from .capabilities import ProviderCapabilities
from .protocol import ProviderRequest, ProviderResponse, TokenUsage


class MockProvider:
    """Deterministic VisionProvider: returns scripted data or raises scripted errors."""

    def __init__(
        self,
        *,
        name: str = "mock",
        text: str | None = "mock response",
        data: dict | None = None,
        error: Exception | None = None,
        capabilities: ProviderCapabilities | None = None,
        model: str = "mock-model",
        on_call: Callable[[ProviderRequest], None] | None = None,
    ) -> None:
        self.name = name
        self.capabilities = capabilities or ProviderCapabilities(
            multi_image=True, json_schema=True, structured_output=True
        )
        self._text = text
        self._data = data
        self._error = error
        self._model = model
        self._on_call = on_call
        self.calls: list[ProviderRequest] = []

    async def analyze(self, request: ProviderRequest) -> ProviderResponse:
        self.calls.append(request)
        if self._on_call is not None:
            self._on_call(request)
        if self._error is not None:
            raise self._error
        return ProviderResponse(
            provider=self.name,
            model=self._model,
            text=self._text,
            data=self._data,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
        )
