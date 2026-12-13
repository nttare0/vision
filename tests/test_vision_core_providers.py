"""Tests for the vision-core provider layer and analysis engine."""

import ast
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = REPO_ROOT / "packages" / "vision-core" / "src"
CONTRACTS_SRC = REPO_ROOT / "packages" / "vision-contracts" / "src"
for p in (str(CONTRACTS_SRC), str(CORE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import vision_core  # noqa: E402
from vision_core import VisionEngine  # noqa: E402
from vision_core.providers import (  # noqa: E402
    AuthenticationError,
    ContentPart,
    MockProvider,
    ProviderCapabilities,
    ProviderError,
    ProviderFactory,
    ProviderRequest,
    ProviderResponse,
    ProviderRouter,
    RateLimitError,
    ServerError,
    UnsupportedFeatureError,
    VisionProvider,
    ensure_supported,
    redact,
)
from vision_contracts import AnalysisRequest  # noqa: E402


def _request(**overrides) -> ProviderRequest:
    base = dict(
        model="test-model",
        parts=[ContentPart.from_text("describe this"), ContentPart.from_image_b64("aW1hZ2U=")],
    )
    base.update(overrides)
    return ProviderRequest(**base)


def _multi_image_request() -> ProviderRequest:
    return ProviderRequest(
        model="test-model",
        parts=[
            ContentPart.from_text("compare these"),
            ContentPart.from_image_b64("aW1hZ2U="),
            ContentPart.from_image_b64("aW1hZ2U="),
        ],
    )


class TestProtocol:
    def test_mock_satisfies_protocol(self):
        assert isinstance(MockProvider(), VisionProvider)

    def test_text_part_requires_text(self):
        with pytest.raises(Exception):
            ContentPart(type="text")

    def test_image_part_requires_data(self):
        with pytest.raises(Exception):
            ContentPart(type="image")

    def test_request_requires_parts(self):
        with pytest.raises(Exception):
            ProviderRequest(model="m", parts=[])


class TestCapabilities:
    def test_multi_image_rejected_when_unsupported(self):
        caps = ProviderCapabilities(multi_image=False)
        with pytest.raises(UnsupportedFeatureError):
            ensure_supported(_multi_image_request(), caps, "strict")

    def test_multi_image_allowed_when_supported(self):
        caps = ProviderCapabilities(multi_image=True)
        ensure_supported(_request(), caps, "good")

    def test_image_rejected_without_image_input(self):
        caps = ProviderCapabilities(image_input=False)
        with pytest.raises(UnsupportedFeatureError):
            ensure_supported(_request(), caps, "text-only")

    def test_structured_output_negotiation(self):
        req = _request(response_schema={"type": "object"})
        with pytest.raises(UnsupportedFeatureError):
            ensure_supported(req, ProviderCapabilities(), "plain")
        ensure_supported(
            req, ProviderCapabilities(json_schema=True), "schema-capable"
        )


class TestErrors:
    def test_retryable_classification(self):
        assert RateLimitError("x").retryable is True
        assert ServerError("x").retryable is True
        assert AuthenticationError("x").retryable is False

    def test_secret_redaction(self):
        err = ServerError(
            "auth failed for key sk-super-secret-123", secrets=("sk-super-secret-123",)
        )
        assert "sk-super-secret-123" not in str(err)
        assert "***REDACTED***" in str(err)

    def test_redact_helper(self):
        assert redact("token=abc", ("abc",)) == "token=***REDACTED***"
        assert redact("nothing here", ("abc",)) == "nothing here"


class TestFactory:
    def test_register_and_create(self):
        ProviderFactory.clear()
        ProviderFactory.register("mock", MockProvider)
        provider = ProviderFactory.create("mock", text="hi")
        assert provider.name == "mock"
        assert isinstance(provider, VisionProvider)
        ProviderFactory.clear()

    def test_unknown_provider_lists_known(self):
        ProviderFactory.clear()
        ProviderFactory.register("mock", MockProvider)
        with pytest.raises(ValueError, match="unknown provider 'nope'"):
            ProviderFactory.create("nope")
        ProviderFactory.clear()

    def test_duplicate_registration_rejected(self):
        ProviderFactory.clear()
        ProviderFactory.register("mock", MockProvider)
        with pytest.raises(ValueError):
            ProviderFactory.register("mock", MockProvider)
        ProviderFactory.clear()


class TestRouter:
    async def test_happy_path_passthrough(self):
        primary = MockProvider(name="primary", text="from primary")
        router = ProviderRouter(primary)
        resp = await router.analyze(_request())
        assert resp.text == "from primary"
        assert resp.provider == "primary"
        assert resp.latency_ms is not None  # router fills latency
        assert len(primary.calls) == 1

    async def test_retryable_error_uses_fallback(self):
        primary = MockProvider(name="primary", error=RateLimitError("slow down"))
        fallback = MockProvider(name="fallback", text="from fallback")
        router = ProviderRouter(primary, fallback)
        resp = await router.analyze(_request())
        assert resp.text == "from fallback"
        assert len(fallback.calls) == 1

    async def test_auth_error_does_not_fall_back(self):
        primary = MockProvider(name="primary", error=AuthenticationError("bad key"))
        fallback = MockProvider(name="fallback", text="unused")
        router = ProviderRouter(primary, fallback)
        with pytest.raises(AuthenticationError):
            await router.analyze(_request())
        assert fallback.calls == []

    async def test_fallback_failure_propagates(self):
        primary = MockProvider(name="primary", error=ServerError("boom"))
        fallback = MockProvider(name="fallback", error=RateLimitError("still down"))
        router = ProviderRouter(primary, fallback)
        with pytest.raises(RateLimitError):
            await router.analyze(_request())

    async def test_capability_failure_happens_before_any_call(self):
        strict = MockProvider(
            name="strict", capabilities=ProviderCapabilities(multi_image=False)
        )
        router = ProviderRouter(strict)
        with pytest.raises(UnsupportedFeatureError):
            await router.analyze(_multi_image_request())
        assert strict.calls == []

    async def test_unexpected_exception_normalized(self):
        class Exploding:
            name = "exploding"
            capabilities = ProviderCapabilities()

            async def analyze(self, request):
                raise RuntimeError("kaboom")

        router = ProviderRouter(Exploding())
        with pytest.raises(ServerError) as exc_info:
            await router.analyze(_request())
        assert exc_info.value.retryable is True

    def test_same_name_primary_fallback_rejected(self):
        with pytest.raises(ValueError):
            ProviderRouter(MockProvider(name="x"), MockProvider(name="x"))


class TestEngine:
    async def test_analysis_through_core_with_mock_provider(self):
        mock = MockProvider(name="mock", text="a person at the door")
        engine = VisionEngine(ProviderRouter(mock), default_model="mock-model")
        request = AnalysisRequest(
            source_id="camera-1", task="describe_media", prompt="who is there?"
        )
        result = await engine.analyze(
            request, [ContentPart.from_text("who is there?")]
        )
        assert result.text == "a person at the door"
        assert result.request_id == request.request_id
        assert result.provenance.model_provider == "mock"
        assert result.provenance.pipeline_version.startswith("vision-core/")

    async def test_engine_rejects_empty_parts(self):
        engine = VisionEngine(ProviderRouter(MockProvider()), default_model="m")
        request = AnalysisRequest(source_id="s", task="t", prompt="p")
        with pytest.raises(ValueError):
            await engine.analyze(request, [])

    async def test_engine_uses_fallback_provider(self):
        primary = MockProvider(name="primary", error=ServerError("down"))
        fallback = MockProvider(name="fallback", text="fallback answer")
        engine = VisionEngine(
            ProviderRouter(primary, fallback), default_model="m"
        )
        request = AnalysisRequest(source_id="s", task="t", prompt="p")
        result = await engine.analyze(request, [ContentPart.from_text("p")])
        assert result.text == "fallback answer"
        assert result.provenance.model_provider == "fallback"


class TestImportIsolation:
    def test_core_has_no_framework_imports(self):
        banned = ("homeassistant", "fastapi", "redis", "sqlalchemy", "flask")
        for py in CORE_SRC.rglob("*.py"):
            tree = ast.parse(py.read_text(), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    for bad in banned:
                        assert not name.startswith(bad), f"{py} imports {name}"

    def test_core_package_version(self):
        assert vision_core.__version__ == "0.1.0"
