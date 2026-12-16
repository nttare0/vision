"""Delegate legacy service requests to Vision Core (blueprint Phase 7).

Maps the legacy provider configuration onto vision-core adapters so the six
HA services run through the platform core instead of the inline provider
stack. Providers the core does not implement (Google, Azure, AWS Bedrock) —
or a missing packaged core — raise :class:`CoreUnsupported`, which keeps
``Request.call`` on its legacy path: automations keep working while every
supported provider goes through Vision Core.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from .const import (
    CONF_API_KEY,
    CONF_CUSTOM_OPENAI_ENDPOINT,
    CONF_HTTPS,
    CONF_IP_ADDRESS,
    CONF_PORT,
    CONF_PROVIDER,
    CONF_REQUEST_TIMEOUT,
    CONF_SYSTEM_PROMPT,
    CONF_TITLE_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TITLE_PROMPT,
    DOMAIN,
)

_LOGGER = logging.getLogger(__name__)

# Install mode of this integration's Vision Core (roadmap step 3):
#   "installed" — vision-contracts/vision-core importable from the
#                 environment (source tree or separately installed);
#   "vendored"  — HACS artifact copy under custom_components/llmvision/vendor
#                 (the deterministic mode for a clean HACS install);
#   "legacy"    — neither importable: services keep working on the
#                 original provider stack (a warning is logged).
CORE_MODE = "legacy"
_CORE_IMPORT_ERROR: Exception | None = None

try:
    from vision_contracts import AnalysisRequest
    from vision_core import VisionEngine
    from vision_core.providers import AnthropicAdapter, OpenAIAdapter, ProviderRouter
    from vision_core.providers.protocol import ContentPart

    CORE_MODE = "installed"
except ImportError:
    # HACS installs only this directory — use the packaged copy.
    _vendor_dir = Path(__file__).resolve().parent / "vendor"
    if _vendor_dir.is_dir() and str(_vendor_dir) not in sys.path:
        sys.path.insert(0, str(_vendor_dir))
    try:
        from vision_contracts import AnalysisRequest
        from vision_core import VisionEngine
        from vision_core.providers import (
            AnthropicAdapter,
            OpenAIAdapter,
            ProviderRouter,
        )
        from vision_core.providers.protocol import ContentPart

        CORE_MODE = "vendored"
    except ImportError as exc:  # neither copy available
        _CORE_IMPORT_ERROR = exc

if CORE_MODE == "legacy":
    # Safe to log: ImportError messages name modules only — never
    # tokens, keys or user content (see security docs).
    _LOGGER.warning(
        "vision-core unavailable (%s) — running in legacy-only mode",
        _CORE_IMPORT_ERROR,
    )
else:
    _LOGGER.debug("vision-core loaded (%s mode)", CORE_MODE)


class CoreUnsupported(Exception):
    """Vision Core cannot serve this provider — caller keeps the legacy path."""


# --------------------------------------------------------------------------- #
# Provider mapping (legacy name → core adapter + kwargs)
# --------------------------------------------------------------------------- #
def _endpoint_base(config: dict) -> str:
    protocol = "https" if config.get(CONF_HTTPS, False) else "http"
    return f"{protocol}://{config.get(CONF_IP_ADDRESS)}:{config.get(CONF_PORT)}/v1"


def _normalize_openai_base(url: str) -> str:
    """Strip a trailing ``/chat/completions`` so the adapter can append it."""
    url = str(url).rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    return url


def map_provider(provider_name: str, config: dict) -> tuple[str, dict[str, Any]] | None:
    """Return ``(adapter, kwargs)`` for core-supported providers; None = legacy."""
    api_key = str(config.get(CONF_API_KEY) or "")

    if provider_name == "OpenAI":
        return "openai", {"api_key": api_key}
    if provider_name == "Anthropic":
        return "anthropic", {"api_key": api_key}
    if provider_name == "Groq":
        return "openai", {
            "api_key": api_key,
            "base_url": "https://api.groq.com/openai/v1",
        }
    if provider_name == "OpenRouter":
        return "openai", {
            "api_key": api_key,
            "base_url": "https://openrouter.ai/api/v1",
        }
    if provider_name == "Mistral":
        return "openai", {
            "api_key": api_key,
            "base_url": "https://api.mistral.ai/v1",
        }
    if provider_name == "Custom OpenAI":
        endpoint = config.get(CONF_CUSTOM_OPENAI_ENDPOINT)
        if not endpoint:
            return None
        return "openai", {
            "api_key": api_key,
            "base_url": _normalize_openai_base(str(endpoint)),
        }
    if provider_name in ("OpenWebUI", "Open WebUI"):
        endpoint = config.get(CONF_CUSTOM_OPENAI_ENDPOINT) or _endpoint_base(config)
        return "openai", {
            "api_key": api_key or "openwebui",
            "base_url": _normalize_openai_base(str(endpoint)),
        }
    if provider_name == "Ollama":
        return "openai", {"api_key": api_key or "ollama", "base_url": _endpoint_base(config)}
    if provider_name == "LocalAI":
        return "openai", {"api_key": api_key or "localai", "base_url": _endpoint_base(config)}

    # Google, Azure, AWS Bedrock, Settings → no core adapter (legacy path).
    return None


def supports_structured(provider_name: str, config: dict) -> bool | None:
    """True for core-mapped providers; None → caller uses the legacy value."""
    if _CORE_IMPORT_ERROR is not None:
        return None
    if map_provider(provider_name, config) is None:
        return None
    return True


# --------------------------------------------------------------------------- #
# Settings resolution (same scan the legacy providers perform)
# --------------------------------------------------------------------------- #
def resolve_settings(hass: Any) -> dict:
    domain_data = hass.data.get(DOMAIN) or {}
    for data in domain_data.values():
        if isinstance(data, dict) and data.get(CONF_PROVIDER) == "Settings":
            return data
    return {}


# --------------------------------------------------------------------------- #
# Engine / content construction
# --------------------------------------------------------------------------- #
def build_engine(
    provider_name: str, config: dict, model: str, *, transport: Any = None
) -> Any:
    if _CORE_IMPORT_ERROR is not None:
        raise CoreUnsupported(f"vision-core unavailable: {_CORE_IMPORT_ERROR}")
    mapped = map_provider(provider_name, config)
    if mapped is None:
        raise CoreUnsupported(provider_name)
    adapter_name, kwargs = mapped
    adapter_cls = OpenAIAdapter if adapter_name == "openai" else AnthropicAdapter
    adapter = adapter_cls(model=model, transport=transport, **kwargs)
    return VisionEngine(ProviderRouter(adapter), default_model=model)


def build_parts(call: Any) -> list[Any]:
    """Replicate the legacy content order: tagged images, then the message."""
    parts: list[Any] = []
    for index, (image, filename) in enumerate(
        zip(call.base64_images, call.filenames), start=1
    ):
        tag = filename if filename else f"Image {index}"
        parts.append(ContentPart.from_text(f"{tag}:"))
        parts.append(ContentPart.from_image_b64(image, mime_type="image/jpeg"))
    if call.message:
        parts.append(ContentPart.from_text(call.message))
    return parts


def _response_schema(call: Any) -> dict | None:
    if call.response_format != "json" or not call.structure:
        return None
    structure = call.structure
    if isinstance(structure, str):
        try:
            structure = json.loads(structure)
        except json.JSONDecodeError:
            return None  # legacy also skips invalid schemas silently
    return structure if isinstance(structure, dict) else None


# --------------------------------------------------------------------------- #
# Entry points used by Request.call
# --------------------------------------------------------------------------- #
async def vision_request(
    *,
    hass: Any,
    provider_name: str,
    config: dict,
    call: Any,
    model: str,
    transport: Any = None,
) -> str:
    """Run the analysis through Vision Core; raises CoreUnsupported → legacy."""
    engine = build_engine(provider_name, config, model, transport=transport)
    settings = resolve_settings(hass)
    request = AnalysisRequest(
        source_id="homeassistant",
        task="describe_media",
        prompt=call.message or "",
    )
    result = await engine.analyze(
        request,
        build_parts(call),
        system=str(settings.get(CONF_SYSTEM_PROMPT) or DEFAULT_SYSTEM_PROMPT),
        temperature=call.temperature,
        max_tokens=call.max_tokens,
        response_schema=_response_schema(call),
        timeout_seconds=float(settings.get(CONF_REQUEST_TIMEOUT, 60) or 60),
    )
    return result.text or ""


async def title_request(
    *,
    hass: Any,
    provider_name: str,
    config: dict,
    call: Any,
    model: str,
    transport: Any = None,
) -> str:
    """Generate the event title through Vision Core (text-only)."""
    engine = build_engine(provider_name, config, model, transport=transport)
    settings = resolve_settings(hass)
    request = AnalysisRequest(
        source_id="homeassistant",
        task="generate_title",
        prompt=call.message or "",
    )
    result = await engine.analyze(
        request,
        [ContentPart.from_text(call.message or "")],
        system=str(settings.get(CONF_TITLE_PROMPT) or DEFAULT_TITLE_PROMPT),
        max_tokens=min(int(getattr(call, "max_tokens", 100) or 100), 300),
    )
    return result.text or ""
