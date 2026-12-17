"""HACS packaging: the integration ships its own Vision Core (roadmap step 3).

A HACS install copies only ``custom_components/llmvision`` — the
repository's ``sys.path`` injection in tests/conftest.py never exists
there. These tests prove the packaged artifact reaches Vision Core on
its own (the vendored tree), that the vendor copy cannot drift from the
real packages, and that the manifest carries the core dependencies
without pulling the heavy ONNX runtime into Home Assistant.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COMPONENT = REPO_ROOT / "custom_components" / "llmvision"
VENDOR = COMPONENT / "vendor"


class TestVendorTree:
    def test_vendor_matches_package_sources(self):
        """The copy is byte-for-byte identical to packages/ (no drift)."""
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "sync_vendor.py"),
                "--check",
            ],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr

    def test_vendor_ships_both_packages(self):
        assert (VENDOR / "vision_contracts" / "__init__.py").is_file()
        assert (VENDOR / "vision_core" / "__init__.py").is_file()

    def test_vendor_has_no_build_artifacts(self):
        assert not any(VENDOR.rglob("__pycache__"))
        assert not any(VENDOR.rglob("*.pyc"))

    def test_vendored_core_imports_without_repo_sources(self):
        """Clean-artifact import: only the integration directory counts.

        The subprocess strips every repository package path (the
        injection tests/conftest.py performs, plus any editable
        installs), imports the bridge, and requires it to load Vision
        Core from the vendored tree — then runs a real core-first
        provider path through the bridge with a fake transport.
        """
        script = r"""
import sys
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
# Drop repository package sources (test injection + editable installs);
# only the component tree and the environment remain.
sys.path = [
    p
    for p in sys.path
    if not any(
        tail in p
        for tail in (
            "vision-contracts/src",
            "vision-core/src",
            "vision-api/src",
            "vision-detect/src",
        )
    )
]

from custom_components.llmvision import vision_core_bridge as bridge

assert bridge.CORE_MODE == "vendored", bridge.CORE_MODE
import vision_core

vendor = repo / "custom_components" / "llmvision" / "vendor"
assert Path(vision_core.__file__).resolve().is_relative_to(vendor), (
    vision_core.__file__
)

# One real core-first provider path: build the engine and complete an
# analysis through the bridge with a canned transport.
import asyncio
from types import SimpleNamespace

engine = bridge.build_engine("OpenAI", {"api_key": "sk-test"}, "gpt-test")
assert engine is not None


async def post(url, headers, payload, timeout):
    from vision_core.providers._http import TransportResult

    return TransportResult(
        status=200,
        body={"choices": [{"message": {"content": "core-ok"}}]},
    )


async def main():
    call = SimpleNamespace(
        message="hi",
        base64_images=[],
        filenames=[],
        temperature=0.2,
        max_tokens=100,
        response_format="text",
        structure=None,
    )
    text = await bridge.vision_request(
        hass=SimpleNamespace(data={}),
        provider_name="OpenAI",
        config={"api_key": "sk-test"},
        call=call,
        model="gpt-test",
        transport=post,
    )
    assert text == "core-ok"


asyncio.run(main())
print("vendor-only import + core-first provider path OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", script, str(REPO_ROOT)],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            # importing vendor/ must not litter the shipped tree
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "vendor-only" in proc.stdout

    def test_bridge_reports_core_mode_in_this_environment(self):
        from custom_components.llmvision import vision_core_bridge as bridge

        # In the test/source environment the real packages import first.
        assert bridge.CORE_MODE in {"installed", "vendored"}
        assert bridge.CORE_MODE != "legacy"


class TestManifestCorePackaging:
    def _requirements(self) -> str:
        manifest = json.loads((COMPONENT / "manifest.json").read_text())
        return " ".join(manifest["requirements"])

    def test_manifest_declares_core_dependencies(self):
        """pydantic + numpy are imported at import time; HA ships neither.

        Pillow is deliberately absent: Home Assistant core ships it and
        hassfest rejects integrations that restate it.
        """
        reqs = self._requirements()
        assert "pydantic" in reqs
        assert "numpy" in reqs
        assert "pillow" not in reqs.lower()

    def test_manifest_keeps_heavy_runtime_out(self):
        """ONNX/GPU runtimes stay out of the default HACS install."""
        reqs = self._requirements()
        for heavy in ("onnxruntime", "scipy", "torch", "vision-detect"):
            assert heavy not in reqs, f"{heavy} must not be a manifest requirement"
