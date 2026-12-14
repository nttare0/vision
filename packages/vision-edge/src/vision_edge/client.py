"""Platform client: how the edge pushes events to the cloud API."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import httpx
from vision_contracts import Event

__all__ = ["HttpPlatformClient", "PlatformClient"]


@runtime_checkable
class PlatformClient(Protocol):
    """Outbound sync surface (blueprint §9.1: outbound authenticated connection)."""

    async def push_event(self, event: Event) -> None:
        """Push one event; raise on failure so the sync engine can retry."""
        ...


class HttpPlatformClient:
    """POSTs events to ``POST /api/v1/events`` with bearer authentication.

    Inject an ``httpx.AsyncClient`` (e.g. one backed by an ASGI transport)
    to run against an in-process app; otherwise a client is created and
    owned by this object.
    """

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout)
        self._token = token

    async def push_event(self, event: Event) -> None:
        response = await self._client.post(
            "/api/v1/events",
            json=event.model_dump(mode="json"),
            headers={"Authorization": f"Bearer {self._token}"},
        )
        response.raise_for_status()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
