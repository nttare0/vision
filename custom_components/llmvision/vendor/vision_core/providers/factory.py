"""Provider registry/factory — explicit registration, no dynamic code loading."""

from __future__ import annotations

from collections.abc import Callable

from .protocol import VisionProvider


class ProviderFactory:
    """Maps provider names to builders. Registered code only, never downloads."""

    _registry: dict[str, Callable[..., VisionProvider]] = {}

    @classmethod
    def register(cls, name: str, builder: Callable[..., VisionProvider]) -> None:
        if not name or not isinstance(name, str):
            raise ValueError("provider name must be a non-empty string")
        if name in cls._registry:
            raise ValueError(f"provider '{name}' is already registered")
        cls._registry[name] = builder

    @classmethod
    def create(cls, name: str, **config: object) -> VisionProvider:
        try:
            builder = cls._registry[name]
        except KeyError:
            known = ", ".join(sorted(cls._registry)) or "<none>"
            raise ValueError(
                f"unknown provider '{name}' (registered: {known})"
            ) from None
        provider = builder(**config)
        return provider

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._registry)

    @classmethod
    def clear(cls) -> None:
        """Test helper — drop all registrations."""
        cls._registry.clear()
