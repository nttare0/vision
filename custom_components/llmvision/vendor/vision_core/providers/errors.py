"""Normalized provider errors with retry classification and secret redaction."""

from __future__ import annotations

from typing import Iterable


def redact(message: str, secrets: Iterable[str] = ()) -> str:
    """Replace any known secret material with a placeholder."""
    out = message
    for secret in secrets:
        if secret and secret in out:
            out = out.replace(secret, "***REDACTED***")
    return out


class ProviderError(Exception):
    """Base class for all provider failures.

    ``retryable`` drives router fallback and retry policy: transient
    transport problems are retryable, authentication/contract problems are not.
    """

    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        self.provider = provider
        self.status_code = status_code
        self.message = redact(message, secrets)
        super().__init__(self.message)

    def __str__(self) -> str:  # pragma: no cover - trivial
        prefix = f"[{self.provider}] " if self.provider else ""
        code = f" (HTTP {self.status_code})" if self.status_code else ""
        return f"{prefix}{self.message}{code}"


class AuthenticationError(ProviderError):
    """Invalid credentials / permission denied — never retryable."""

    retryable = False


class RateLimitError(ProviderError):
    """Provider-side rate limiting — retryable via fallback/backoff."""

    retryable = True


class ServerError(ProviderError):
    """5xx / unexpected provider failure — retryable."""

    retryable = True


class ProviderTimeoutError(ProviderError):
    """Request exceeded its deadline — retryable."""

    retryable = True


class InvalidResponseError(ProviderError):
    """Provider replied with something unparseable — not retryable as-is."""

    retryable = False


class UnsupportedFeatureError(ProviderError):
    """Requested capability the provider does not declare — not retryable."""

    retryable = False
