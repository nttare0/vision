"""Thin analysis pipeline: contracts in, provider round-trip, contracts out.

Media loading (files, cameras, streams) is intentionally NOT here — adapters
supply already-decoded content parts, keeping the engine framework-free.
"""

from __future__ import annotations

import time

from vision_contracts import AnalysisRequest, AnalysisResult, Provenance

from . import __version__ as _core_version
from .providers.protocol import ContentPart, ProviderRequest
from .providers.router import ProviderRouter


class VisionEngine:
    """Runs normalized analysis requests through a ProviderRouter."""

    def __init__(self, router: ProviderRouter, *, default_model: str) -> None:
        self._router = router
        self._default_model = default_model

    async def analyze(
        self,
        request: AnalysisRequest,
        parts: list[ContentPart],
        *,
        model: str | None = None,
        system: str | None = None,
        response_schema: dict | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float = 60.0,
    ) -> AnalysisResult:
        """Analyze one request. ``parts`` are the loaded media + prompt content."""
        if not parts:
            raise ValueError("analysis requires at least one content part")

        provider_request = ProviderRequest(
            model=model or self._default_model,
            parts=parts,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            response_schema=response_schema,
            timeout_seconds=timeout_seconds,
            metadata={
                "request_id": request.request_id,
                "source_id": request.source_id,
                "task": request.task,
            },
        )

        started = time.monotonic()
        response = await self._router.analyze(provider_request)

        return AnalysisResult(
            request_id=request.request_id,
            task=request.task,
            text=response.text,
            data=response.data,
            provenance=Provenance(
                pipeline_version=f"vision-core/{_core_version}",
                model_provider=response.provider,
                model_name=response.model,
            ),
        )
