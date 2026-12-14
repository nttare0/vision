"""Tests for the Vision Core bridge (blueprint Phase 7 service delegation)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(CONTRACTS_SRC), str(CORE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from custom_components.llmvision import vision_core_bridge as bridge  # noqa: E402
from custom_components.llmvision.const import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TITLE_PROMPT,
    DOMAIN,
)
from vision_core.providers import AnthropicAdapter, OpenAIAdapter  # noqa: E402


def _hass(**settings) -> SimpleNamespace:
    domain_data = {}
    if settings:
        domain_data["settings-entry"] = {"provider": "Settings", **settings}
    return SimpleNamespace(data={DOMAIN: domain_data})


def _call(**overrides) -> SimpleNamespace:
    call = SimpleNamespace(
        message="What is happening?",
        base64_images=["ZmFrZQ=="],
        filenames=["front_door.jpg"],
        temperature=0.5,
        max_tokens=300,
        response_format="text",
        structure=None,
    )
    for key, value in overrides.items():
        setattr(call, key, value)
    return call


def make_transport(capture: dict):
    """TransportFn returning a canned OpenAI-style response; captures the call."""

    async def post(url, headers, payload, timeout):
        from vision_core.providers._http import TransportResult

        capture.update(url=url, headers=headers, payload=payload, timeout=timeout)
        return TransportResult(
            status=200,
            body={"choices": [{"message": {"content": "the answer"}}]},
        )

    return post


# --------------------------------------------------------------------------- #
# Provider mapping
# --------------------------------------------------------------------------- #
class TestMapProvider:
    @pytest.mark.parametrize(
        ("provider", "expected_base"),
        [
            ("OpenAI", None),  # adapter default
            ("Groq", "https://api.groq.com/openai/v1"),
            ("OpenRouter", "https://openrouter.ai/api/v1"),
            ("Mistral", "https://api.mistral.ai/v1"),
        ],
    )
    def test_openai_compatible_family(self, provider, expected_base):
        adapter, kwargs = bridge.map_provider(provider, {"api_key": "k"})
        assert adapter == "openai"
        assert kwargs["api_key"] == "k"
        if expected_base is None:
            assert "base_url" not in kwargs
        else:
            assert kwargs["base_url"] == expected_base

    def test_anthropic(self):
        adapter, kwargs = bridge.map_provider("Anthropic", {"api_key": "k"})
        assert adapter == "anthropic"
        assert kwargs == {"api_key": "k"}

    def test_custom_openai_strips_chat_completions_suffix(self):
        adapter, kwargs = bridge.map_provider(
            "Custom OpenAI",
            {"api_key": "k", "custom_openai_endpoint": "http://llm.local/v1/chat/completions"},
        )
        assert adapter == "openai"
        assert kwargs["base_url"] == "http://llm.local/v1"

    def test_custom_openai_without_endpoint_is_unsupported(self):
        assert bridge.map_provider("Custom OpenAI", {"api_key": "k"}) is None

    @pytest.mark.parametrize("provider", ["Ollama", "LocalAI"])
    @pytest.mark.parametrize("https", [False, True])
    def test_local_servers_build_base_url(self, provider, https):
        config = {"ip_address": "192.168.1.10", "port": 11434, "https": https}
        adapter, kwargs = bridge.map_provider(provider, config)
        assert adapter == "openai"
        scheme = "https" if https else "http"
        assert kwargs["base_url"] == f"{scheme}://192.168.1.10:11434/v1"
        assert kwargs["api_key"]  # placeholder — local servers ignore auth

    @pytest.mark.parametrize("provider", ["Google", "Azure", "AWS Bedrock", "Settings"])
    def test_unsupported_providers_return_none(self, provider):
        assert bridge.map_provider(provider, {"api_key": "k"}) is None


# --------------------------------------------------------------------------- #
# Engine construction and capability flag
# --------------------------------------------------------------------------- #
class TestBuildEngine:
    def test_builds_openai_engine_with_model(self):
        engine = bridge.build_engine("OpenAI", {"api_key": "k"}, "gpt-test")
        assert isinstance(engine._router.primary, OpenAIAdapter)
        assert engine._default_model == "gpt-test"

    def test_builds_anthropic_engine(self):
        engine = bridge.build_engine("Anthropic", {"api_key": "k"}, "claude-test")
        assert isinstance(engine._router.primary, AnthropicAdapter)

    def test_unsupported_provider_raises_core_unsupported(self):
        with pytest.raises(bridge.CoreUnsupported):
            bridge.build_engine("Google", {"api_key": "k"}, "gemini-x")

    def test_missing_packaged_core_raises_core_unsupported(self, monkeypatch):
        monkeypatch.setattr(
            bridge, "_CORE_IMPORT_ERROR", ImportError("vision-core not installed")
        )
        with pytest.raises(bridge.CoreUnsupported, match="vision-core unavailable"):
            bridge.build_engine("OpenAI", {"api_key": "k"}, "gpt-test")

    def test_supports_structured_flag(self):
        assert bridge.supports_structured("OpenAI", {"api_key": "k"}) is True
        assert bridge.supports_structured("Anthropic", {"api_key": "k"}) is True
        assert bridge.supports_structured("Google", {"api_key": "k"}) is None


# --------------------------------------------------------------------------- #
# Content construction (legacy parity)
# --------------------------------------------------------------------------- #
class TestBuildParts:
    def test_tags_images_and_appends_message(self):
        call = _call(
            base64_images=["aa", "bb"],
            filenames=["", "gate.png"],
            message="describe",
        )
        parts = bridge.build_parts(call)
        assert [p.type for p in parts] == ["text", "image", "text", "image", "text"]
        assert parts[0].text == "Image 1:"
        assert parts[2].text == "gate.png:"
        assert parts[4].text == "describe"
        assert parts[1].mime_type == "image/jpeg"

    def test_message_only_parts_when_no_images(self):
        parts = bridge.build_parts(_call(base64_images=[], filenames=[]))
        assert [p.type for p in parts] == ["text"]


# --------------------------------------------------------------------------- #
# End-to-end delegation with a fake transport
# --------------------------------------------------------------------------- #
class TestVisionRequest:
    async def test_runs_through_core_and_returns_text(self):
        capture: dict = {}
        call = _call()
        text = await bridge.vision_request(
            hass=_hass(system_prompt="CUSTOM SYS", request_timeout=30),
            provider_name="OpenAI",
            config={"api_key": "sk-test"},
            call=call,
            model="gpt-test",
            transport=make_transport(capture),
        )
        assert text == "the answer"

        payload = capture["payload"]
        assert payload["model"] == "gpt-test"
        assert payload["temperature"] == 0.5
        assert payload["max_completion_tokens"] == 300
        assert capture["timeout"] == 30.0
        assert capture["url"].endswith("/chat/completions")
        assert capture["headers"]["Authorization"] == "Bearer sk-test"

        system, user = payload["messages"][0], payload["messages"][1]
        assert system["role"] == "system"
        assert system["content"] == "CUSTOM SYS"
        content = user["content"]
        assert content[0]["text"] == "front_door.jpg:"
        assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        assert content[2]["text"] == "What is happening?"

    async def test_default_system_prompt_without_settings(self):
        capture: dict = {}
        await bridge.vision_request(
            hass=_hass(),
            provider_name="OpenAI",
            config={"api_key": "k"},
            call=_call(),
            model="m",
            transport=make_transport(capture),
        )
        assert capture["payload"]["messages"][0]["content"] == DEFAULT_SYSTEM_PROMPT

    async def test_structured_output_adds_json_schema(self):
        capture: dict = {}
        await bridge.vision_request(
            hass=_hass(),
            provider_name="OpenAI",
            config={"api_key": "k"},
            call=_call(response_format="json", structure={"type": "object"}),
            model="m",
            transport=make_transport(capture),
        )
        rf = capture["payload"]["response_format"]
        assert rf["type"] == "json_schema"
        # The adapter injects additionalProperties: false (legacy parity).
        assert rf["json_schema"]["schema"] == {
            "type": "object",
            "additionalProperties": False,
        }

    async def test_invalid_structure_is_dropped_like_legacy(self):
        capture: dict = {}
        await bridge.vision_request(
            hass=_hass(),
            provider_name="OpenAI",
            config={"api_key": "k"},
            call=_call(response_format="json", structure="{not json"),
            model="m",
            transport=make_transport(capture),
        )
        assert "response_format" not in capture["payload"]

    async def test_unsupported_provider_raises_for_legacy_fallback(self):
        with pytest.raises(bridge.CoreUnsupported):
            await bridge.vision_request(
                hass=_hass(),
                provider_name="Google",
                config={"api_key": "k"},
                call=_call(),
                model="gemini-x",
            )


class TestTitleRequest:
    async def test_title_goes_through_core_with_title_prompt(self):
        capture: dict = {}
        call = _call(message="Create a title for this text: Person at door")
        text = await bridge.title_request(
            hass=_hass(title_prompt="TITLE INSTR: "),
            provider_name="OpenAI",
            config={"api_key": "k"},
            call=call,
            model="m",
            transport=make_transport(capture),
        )
        assert text == "the answer"
        payload = capture["payload"]
        assert payload["messages"][0]["content"] == "TITLE INSTR: "
        assert payload["messages"][1]["content"][0]["text"].startswith("Create a title")
        assert payload["max_completion_tokens"] <= 300

    async def test_default_title_prompt_without_settings(self):
        capture: dict = {}
        await bridge.title_request(
            hass=_hass(),
            provider_name="OpenAI",
            config={"api_key": "k"},
            call=_call(message="x"),
            model="m",
            transport=make_transport(capture),
        )
        assert capture["payload"]["messages"][0]["content"] == DEFAULT_TITLE_PROMPT
