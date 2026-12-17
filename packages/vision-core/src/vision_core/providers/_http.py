"""HTTP transport contract shared by provider adapters.

Dependency-injected by design (blueprint §5.1): adapters receive a
``transport`` callable, so payload/response logic is unit-testable with
no network and no cloud account. The default ``HttpxTransport`` lazy-
imports httpx so the pure logic imports without any HTTP library.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Protocol

from .errors import (
    AuthenticationError,
    InvalidResponseError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
)


@dataclass(frozen=True)
class TransportResult:
    """Raw HTTP outcome: status code plus parsed-or-raw body."""

    status: int
    body: dict | str | None = None


class Transport(Protocol):
    async def post(
        self, url: str, headers: dict, payload: dict, timeout: float
    ) -> TransportResult: ...


TransportFn = Callable[[str, dict, dict, float], Awaitable[TransportResult]]


class HttpxTransport:
    """Default transport backed by httpx (imported lazily)."""

    async def post(
        self, url: str, headers: dict, payload: dict, timeout: float
    ) -> TransportResult:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "httpx is required for the default transport; "
                "install vision-core[http] or inject a transport"
            ) from exc
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise asyncio.TimeoutError from exc
        except httpx.HTTPError as exc:
            # Connection-level failures: retryable transport problems.
            raise OSError(f"transport failure: {exc}") from exc
        try:
            body = response.json()
        except ValueError:
            body = response.text
        return TransportResult(status=response.status_code, body=body)


def _body_snippet(body: dict | str | None, limit: int = 300) -> str:
    if body is None:
        return ""
    if isinstance(body, dict):
        import json

        try:
            text = json.dumps(body)
        except (TypeError, ValueError):
            text = str(body)
    else:
        text = str(body)
    return text[:limit]


def map_status(
    status: int,
    *,
    provider: str,
    body: dict | str | None = None,
    secrets: tuple[str, ...] = (),
) -> ProviderError | None:
    """Map a non-2xx HTTP status onto the normalized error hierarchy.

    Returns ``None`` for 2xx. Retryable classification: 429 and 5xx can
    benefit from fallback/backoff; 401/403 and 4xx contract errors cannot.
    """
    if 200 <= status < 300:
        return None
    snippet = _body_snippet(body)
    message = f"HTTP {status}" + (f": {snippet}" if snippet else "")
    kwargs: dict[str, Any] = {
        "provider": provider,
        "status_code": status,
        "secrets": secrets,
    }
    if status in (401, 403):
        return AuthenticationError(message, **kwargs)
    if status == 429:
        return RateLimitError(message, **kwargs)
    if status >= 500:
        return ServerError(message, **kwargs)
    return InvalidResponseError(message, **kwargs)


def raise_for_timeout(provider: str) -> ProviderError:
    """Build the timeout error for a transport deadline."""
    return ProviderTimeoutError("request timed out", provider=provider)
