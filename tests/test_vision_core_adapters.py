"""Tests for vision-core provider adapters (OpenAI-compatible, Anthropic)."""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(CONTRACTS_SRC), str(CORE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vision_core.providers import (  # noqa: E402
    AnthropicAdapter,
    AuthenticationError,
    ContentPart,
    HttpxTransport,
    InvalidResponseError,
    OpenAIAdapter,
    ProviderCapabilities,
    ProviderFactory,
    ProviderRequest,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
    TransportResult,
    UnsupportedFeatureError,
    map_status,
)

API_KEY = "sk-test-secret-key"


def _request(**overrides) -> ProviderRequest:
    base = dict(
        model="gpt-test",
        parts=[
            ContentPart.from_text("describe this scene"),
            ContentPart.from_image_b64("aW1hZ2U=", mime_type="image/png"),
        ],
        system="You are a camera analyst.",
        max_tokens=512,
        temperature=0.2,
    )
    base.update(overrides)
    return ProviderRequest(**base)


class FakeTransport:
    """Records calls and returns a scripted result (or raises)."""

    def __init__(self, result: TransportResult | None = None, error: Exception | None = None):
        self.result = result or TransportResult(status=200, body={})
        self.error = error
        self.calls: list[tuple[str, dict, dict, float]] = []

    async def post(self, url, headers, payload, timeout):
        self.calls.append((url, headers, payload, timeout))
        if self.error is not None:
            raise self.error
        return self.result


class TestOpenAIPayload:
    def _payload(self, request=None):
        adapter = OpenAIAdapter(api_key=API_KEY, model="gpt-test")
        return adapter.build_payload(request or _request())

    def test_message_structure_and_parts(self):
        payload = self._payload()
        assert payload["model"] == "gpt-test"
        assert payload["max_completion_tokens"] == 512
        assert payload["temperature"] == 0.2
        assert payload["messages"][0] == {
            "role": "system",
            "content": "You are a camera analyst.",
        }
        user = payload["messages"][1]
        assert user["role"] == "user"
        types = [part["type"] for part in user["content"]]
        assert types == ["text", "image_url"]
        image = user["content"][1]["image_url"]["url"]
        assert image == "data:image/png;base64,aW1hZ2U="

    def test_optional_fields_omitted(self):
        request = _request(system=None, temperature=None, max_tokens=None)
        payload = self._payload(request)
        assert "temperature" not in payload
        assert payload["max_completion_tokens"] == 1024  # adapter default
        assert [m["role"] for m in payload["messages"]] == ["user"]

    def test_response_schema_becomes_strict_json_schema(self):
        schema = {"type": "object", "properties": {"title": {"type": "string"}}}
        payload = self._payload(_request(response_schema=schema))
        fmt = payload["response_format"]
        assert fmt["type"] == "json_schema"
        assert fmt["json_schema"]["strict"] is True
        assert fmt["json_schema"]["schema"]["additionalProperties"] is False
        assert fmt["json_schema"]["name"] == "response"

    def test_url_and_headers(self):
        adapter = OpenAIAdapter(api_key=API_KEY, model="m", base_url="https://x.ai/v1")
        assert adapter.request_url() == "https://x.ai/v1/chat/completions"
        assert adapter.headers()["Authorization"] == f"Bearer {API_KEY}"
        direct = OpenAIAdapter(
            api_key=API_KEY, model="m", base_url="http://localhost:8080/api/v1/"
        )
        assert direct.request_url() == "http://localhost:8080/api/v1/chat/completions"


class TestOpenAIParse:
    def test_content_and_usage(self):
        body = {
            "model": "gpt-4o-mini",
            "choices": [{"message": {"role": "assistant", "content": "a red car"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        }
        resp = OpenAIAdapter.parse_response(
            body, provider="openai", fallback_model="fallback"
        )
        assert resp.text == "a red car"
        assert resp.model == "gpt-4o-mini"
        assert resp.usage.prompt_tokens == 10
        assert resp.usage.completion_tokens == 4

    def test_content_block_list_joined(self):
        body = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "hello "},
                            {"type": "text", "text": "world"},
                        ]
                    }
                }
            ]
        }
        resp = OpenAIAdapter.parse_response(
            body, provider="openai", fallback_model="m"
        )
        assert resp.text == "hello world"

    def test_usage_absent(self):
        body = {"choices": [{"message": {"content": "ok"}}]}
        resp = OpenAIAdapter.parse_response(
            body, provider="openai", fallback_model="m"
        )
        assert resp.usage is None

    @pytest.mark.parametrize(
        "body",
        [
            "not a dict",
            {},
            {"choices": []},
            {"choices": [{"message": {}}]},
            {"choices": [{"message": {"content": ""}}]},
        ],
    )
    def test_invalid_bodies(self, body):
        with pytest.raises(InvalidResponseError):
            OpenAIAdapter.parse_response(body, provider="openai", fallback_model="m")


class TestOpenAIAnalyze:
    async def test_happy_path(self):
        transport = FakeTransport(
            result=TransportResult(
                status=200,
                body={
                    "model": "gpt-4o",
                    "choices": [{"message": {"content": "a person"}}],
                },
            )
        )
        adapter = OpenAIAdapter(api_key=API_KEY, model="gpt-test", transport=transport)
        resp = await adapter.analyze(_request())
        assert resp.text == "a person"
        assert resp.provider == "openai"
        url, headers, payload, timeout = transport.calls[0]
        assert url.endswith("/chat/completions")
        assert headers["Authorization"] == f"Bearer {API_KEY}"
        assert payload["model"] == "gpt-test"
        assert timeout == 60.0

    @pytest.mark.parametrize(
        "status,error_cls,retryable",
        [
            (401, AuthenticationError, False),
            (403, AuthenticationError, False),
            (429, RateLimitError, True),
            (500, ServerError, True),
            (503, ServerError, True),
            (400, InvalidResponseError, False),
        ],
    )
    async def test_status_mapping(self, status, error_cls, retryable):
        transport = FakeTransport(
            result=TransportResult(status=status, body={"error": "nope"})
        )
        adapter = OpenAIAdapter(api_key=API_KEY, model="m", transport=transport)
        with pytest.raises(error_cls) as exc:
            await adapter.analyze(_request())
        assert exc.value.retryable is retryable
        assert exc.value.status_code == status
        assert exc.value.provider == "openai"

    async def test_timeout_maps_to_retryable_timeout_error(self):
        transport = FakeTransport(error=TimeoutError())
        adapter = OpenAIAdapter(api_key=API_KEY, model="m", transport=transport)
        with pytest.raises(ProviderTimeoutError) as exc:
            await adapter.analyze(_request())
        assert exc.value.retryable is True

    async def test_connection_failure_maps_to_server_error(self):
        transport = FakeTransport(error=OSError("connection refused"))
        adapter = OpenAIAdapter(api_key=API_KEY, model="m", transport=transport)
        with pytest.raises(ServerError) as exc:
            await adapter.analyze(_request())
        assert exc.value.retryable is True

    async def test_capability_check_precedes_transport(self):
        transport = FakeTransport()
        adapter = OpenAIAdapter(
            api_key=API_KEY,
            model="m",
            transport=transport,
            capabilities=ProviderCapabilities(multi_image=False),
        )
        request = _request(
            parts=[
                ContentPart.from_text("compare"),
                ContentPart.from_image_b64("aW1hZ2U="),
                ContentPart.from_image_b64("aW1hZ2U="),
            ]
        )
        with pytest.raises(UnsupportedFeatureError):
            await adapter.analyze(request)
        assert transport.calls == []

    async def test_secret_never_in_error_message(self):
        transport = FakeTransport(
            result=TransportResult(
                status=401, body={"detail": f"bad key {API_KEY}"}
            )
        )
        adapter = OpenAIAdapter(api_key=API_KEY, model="m", transport=transport)
        with pytest.raises(AuthenticationError) as exc:
            await adapter.analyze(_request())
        assert API_KEY not in str(exc.value)
        assert "***REDACTED***" in str(exc.value)


class TestAnthropicPayload:
    def _payload(self, request=None):
        adapter = AnthropicAdapter(api_key="sk-ant-test", model="claude-test")
        return adapter.build_payload(request or _request())

    def test_message_structure_and_blocks(self):
        payload = self._payload()
        assert payload["model"] == "gpt-test"  # canonical request model wins
        assert payload["max_tokens"] == 512
        assert payload["system"] == "You are a camera analyst."
        assert payload["temperature"] == 0.2
        content = payload["messages"][0]["content"]
        assert payload["messages"][0]["role"] == "user"
        assert content[0] == {"type": "text", "text": "describe this scene"}
        image = content[1]
        assert image["type"] == "image"
        assert image["source"] == {
            "type": "base64",
            "media_type": "image/png",
            "data": "aW1hZ2U=",
        }

    def test_optional_fields_omitted(self):
        payload = self._payload(_request(system=None, temperature=None, max_tokens=None))
        assert "system" not in payload
        assert "temperature" not in payload
        assert payload["max_tokens"] == 1024

    def test_response_schema_becomes_tool(self):
        schema = {"type": "object", "properties": {"title": {"type": "string"}}}
        payload = self._payload(_request(response_schema=schema))
        assert payload["tools"][0]["name"] == "return_structured_data"
        assert payload["tools"][0]["input_schema"] == schema
        assert payload["tool_choice"] == {
            "type": "tool",
            "name": "return_structured_data",
        }

    def test_url_and_headers(self):
        adapter = AnthropicAdapter(api_key="sk-ant-test", model="m")
        assert adapter.request_url() == "https://api.anthropic.com/v1/messages"
        headers = adapter.headers()
        assert headers["x-api-key"] == "sk-ant-test"
        assert headers["anthropic-version"] == "2023-06-01"


class TestAnthropicParse:
    def test_text_blocks_joined(self):
        body = {
            "model": "claude-3-5",
            "content": [
                {"type": "text", "text": "thinking..."},
                {"type": "text", "text": "a dog"},
            ],
            "usage": {"input_tokens": 12, "output_tokens": 5},
        }
        resp = AnthropicAdapter.parse_response(
            body, provider="anthropic", fallback_model="m"
        )
        assert resp.text == "thinking...a dog"
        assert resp.usage.prompt_tokens == 12
        assert resp.usage.completion_tokens == 5

    def test_tool_use_returns_json(self):
        body = {
            "content": [
                {"type": "text", "text": "hmm"},
                {"type": "tool_use", "input": {"title": "package"}},
            ]
        }
        resp = AnthropicAdapter.parse_response(
            body, provider="anthropic", fallback_model="m"
        )
        assert json.loads(resp.text) == {"title": "package"}

    @pytest.mark.parametrize("body", ["nope", {}, {"content": []}, {"content": [{"type": "text", "text": ""}]}])
    def test_invalid_bodies(self, body):
        with pytest.raises(InvalidResponseError):
            AnthropicAdapter.parse_response(body, provider="anthropic", fallback_model="m")


class TestAnthropicAnalyze:
    async def test_happy_path(self):
        transport = FakeTransport(
            result=TransportResult(
                status=200,
                body={
                    "model": "claude-3-5-sonnet",
                    "content": [{"type": "text", "text": "a bicycle"}],
                },
            )
        )
        adapter = AnthropicAdapter(
            api_key="sk-ant-test", model="claude-test", transport=transport
        )
        resp = await adapter.analyze(_request())
        assert resp.text == "a bicycle"
        assert resp.provider == "anthropic"
        url, headers, _, _ = transport.calls[0]
        assert url == "https://api.anthropic.com/v1/messages"
        assert headers["x-api-key"] == "sk-ant-test"

    async def test_rate_limit_is_retryable(self):
        transport = FakeTransport(result=TransportResult(status=429, body="slow down"))
        adapter = AnthropicAdapter(
            api_key="sk-ant-test", model="m", transport=transport
        )
        with pytest.raises(RateLimitError) as exc:
            await adapter.analyze(_request())
        assert exc.value.retryable is True


class TestTransportContract:
    def test_map_status_success_is_none(self):
        assert map_status(200, provider="p") is None
        assert map_status(204, provider="p") is None

    def test_map_status_404_is_invalid_response(self):
        err = map_status(404, provider="p", body="missing")
        assert isinstance(err, InvalidResponseError)
        assert err.retryable is False

    def test_default_transport_is_httpx(self):
        assert isinstance(HttpxTransport(), HttpxTransport)

    async def test_factory_registers_adapters(self):
        ProviderFactory.clear()
        try:
            ProviderFactory.register(
                "openai",
                lambda **kw: OpenAIAdapter(
                    api_key=kw.get("api_key", ""),
                    model=kw.get("model", "m"),
                    transport=FakeTransport(
                        result=TransportResult(
                            status=200,
                            body={"choices": [{"message": {"content": "ok"}}]},
                        )
                    ),
                ),
            )
            provider = ProviderFactory.create("openai")
            assert isinstance(provider, OpenAIAdapter)

            resp = await provider.analyze(_request())
            assert resp.text == "ok"
            with pytest.raises(ValueError):
                ProviderFactory.create("does-not-exist")
        finally:
            ProviderFactory.clear()


class TestHttpxTransport:
    """Transport branches: body parsing, timeouts, connection failures."""

    @staticmethod
    def _fake_httpx(monkeypatch, *, response=None, raise_exc=None):
        import httpx

        class _Response:
            def __init__(self):
                self.status_code = response[0]
                self._json = response[1]
                self.text = response[2]

            def json(self):
                if isinstance(self._json, Exception):
                    raise self._json
                return self._json

        class _Client:
            def __init__(self, timeout=None):
                self.timeout = timeout

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, headers, json):
                if raise_exc is not None:
                    raise raise_exc
                return _Response()

        monkeypatch.setattr(httpx, "AsyncClient", _Client)

    async def test_json_body_is_parsed(self, monkeypatch):
        self._fake_httpx(monkeypatch, response=(200, {"ok": True}, '{"ok": true}'))
        from vision_core.providers._http import HttpxTransport

        result = await HttpxTransport().post("http://x", {}, {}, 1.0)
        assert result.status == 200
        assert result.body == {"ok": True}

    async def test_non_json_body_falls_back_to_text(self, monkeypatch):
        self._fake_httpx(
            monkeypatch, response=(200, ValueError("not json"), "plain text")
        )
        from vision_core.providers._http import HttpxTransport

        result = await HttpxTransport().post("http://x", {}, {}, 1.0)
        assert result.status == 200
        assert result.body == "plain text"

    async def test_timeout_becomes_asyncio_timeout(self, monkeypatch):
        import asyncio

        import httpx

        self._fake_httpx(monkeypatch, raise_exc=httpx.TimeoutException("slow"))
        from vision_core.providers._http import HttpxTransport

        with pytest.raises(asyncio.TimeoutError):
            await HttpxTransport().post("http://x", {}, {}, 1.0)

    async def test_connection_failure_becomes_oserror(self, monkeypatch):
        import httpx

        self._fake_httpx(monkeypatch, raise_exc=httpx.ConnectError("refused"))
        from vision_core.providers._http import HttpxTransport

        with pytest.raises(OSError, match="transport failure"):
            await HttpxTransport().post("http://x", {}, {}, 1.0)

    async def test_missing_httpx_raises_runtime_error(self, monkeypatch):
        from vision_core.providers._http import HttpxTransport

        monkeypatch.setitem(sys.modules, "httpx", None)
        with pytest.raises(RuntimeError, match="httpx is required"):
            await HttpxTransport().post("http://x", {}, {}, 1.0)

    def test_body_snippet_edges(self):
        from vision_core.providers._http import _body_snippet

        assert _body_snippet(None) == ""
        assert _body_snippet("x" * 500) == "x" * 300
        # non-JSON-serializable dict values fall back to str()
        assert _body_snippet({"a": object()}).startswith("{'a': <object")

    def test_raise_for_timeout(self):
        from vision_core.providers._http import raise_for_timeout

        assert isinstance(raise_for_timeout("openai"), ProviderTimeoutError)
