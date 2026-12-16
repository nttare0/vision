"""Fallback routing across providers with capability checks and error policy."""

from __future__ import annotations

import logging
import time

from .capabilities import ensure_supported
from .errors import ProviderError, ServerError, redact
from .protocol import ProviderRequest, ProviderResponse, VisionProvider

logger = logging.getLogger("vision_core.providers")


class ProviderRouter:
    """Sends a request to the primary provider, falling back when allowed.

    Policy:
    - Capability problems (UnsupportedFeatureError) and non-retryable errors
      (auth, invalid response) fail immediately — no fallback.
    - Retryable errors (rate limit, timeout, 5xx) trigger the fallback when
      configured; if the fallback also fails, its error propagates.
    """

    def __init__(
        self, primary: VisionProvider, fallback: VisionProvider | None = None
    ) -> None:
        if fallback is not None and fallback.name == primary.name:
            raise ValueError("fallback provider must differ from primary")
        self._primary = primary
        self._fallback = fallback

    @property
    def primary(self) -> VisionProvider:
        return self._primary

    @property
    def fallback(self) -> VisionProvider | None:
        return self._fallback

    async def analyze(self, request: ProviderRequest) -> ProviderResponse:
        try:
            return await self._invoke(self._primary, request)
        except ProviderError as exc:
            if not exc.retryable or self._fallback is None:
                logger.warning("provider call failed (no fallback): %s", exc)
                raise
            logger.warning(
                "primary provider failed (%s); trying fallback", exc
            )
            try:
                return await self._invoke(self._fallback, request)
            except ProviderError as fallback_exc:
                logger.warning("fallback provider failed: %s", fallback_exc)
                raise

    async def _invoke(
        self, provider: VisionProvider, request: ProviderRequest
    ) -> ProviderResponse:
        ensure_supported(request, provider.capabilities, provider.name)
        started = time.monotonic()
        try:
            response = await provider.analyze(request)
        except ProviderError:
            raise
        except Exception as exc:  # unexpected implementation failure
            raise ServerError(
                f"unexpected {type(exc).__name__}: {redact(str(exc))}",
                provider=provider.name,
            ) from exc
        if response.latency_ms is None:
            response.latency_ms = (time.monotonic() - started) * 1000
        return response
