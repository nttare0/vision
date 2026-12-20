"""Pytest configuration and fixtures for llmvision tests."""
import asyncio
import sys
from pathlib import Path

# Make the platform packages importable before ANY test module (or the
# custom_components import chain) runs — conftest loads first, so modules
# like vision_core_bridge see a complete sys.path on their first import.
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _pkg in ("vision-contracts", "vision-core", "vision-api", "vision-edge", "vision-traffic", "vision-retail", "vision-industrial", "vision-detect"):
    _src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)

import pytest
from unittest.mock import Mock, AsyncMock
from homeassistant.config_entries import ConfigEntry


@pytest.fixture(autouse=True)
def preserve_event_loop():
    """Put the thread's current event loop back after every test.

    Some entry points drive their coroutine with ``asyncio.run()``
    (for example ``python -m vision_api worker``). ``asyncio.run``
    finishes by clearing the thread's current event loop
    (``set_event_loop(None)``), so without this fixture one such test
    leaves the whole pytest session without a loop. The Home Assistant
    test plugin then fails every later test in its autouse
    ``enable_event_loop_debug`` fixture with "There is no current event
    loop in thread 'MainThread'".
    """
    try:
        previous = asyncio.get_event_loop()
    except RuntimeError:
        previous = None
    yield
    if previous is not None:
        asyncio.set_event_loop(previous)


@pytest.fixture
def mock_hass():
    """Create a mock Home Assistant instance."""
    hass = Mock()
    hass.data = {}
    hass.config_entries = Mock()
    hass.config_entries.async_entries = Mock(return_value=[])
    hass.loop = Mock()
    hass.loop.run_in_executor = AsyncMock()
    hass.config = Mock()
    hass.config.path = Mock(return_value="/mock/path")
    return hass


@pytest.fixture
def mock_config_entry():
    """Create a mock config entry."""
    entry = Mock(spec=ConfigEntry)
    entry.entry_id = "test_entry_id"
    entry.data = {
        "provider": "Settings",
        "system_prompt": "Test system prompt",
        "title_prompt": "Test title prompt",
        "memory_strings": [],
        "memory_paths": [],
        "memory_images_encoded": [],
    }
    return entry


@pytest.fixture(autouse=True)
def _clear_fastapi_callable_caches():
    """Drop FastAPI's per-callable lru_caches after every test.

    FastAPI memoizes gen/coroutine classification keyed by
    ``_CallIdentity(call)`` with maxsize 4096. Every ``create_app()``
    in the suite creates fresh closure endpoints, so the cache roots
    each app's route graph (worker -> sqlite stores -> open
    connections) for the whole session — the suite tripped the
    1024-fd limit (Errno 24) mid-run. Clearing is semantically
    transparent (pure memoization).
    """
    yield
    try:
        from fastapi.dependencies import models as _fm
    except Exception:  # pragma: no cover - fastapi always present in CI
        return
    for name in (
        "_is_gen_callable_cached",
        "_is_async_gen_callable_cached",
        "_is_coroutine_callable_cached",
    ):
        getattr(_fm, name).cache_clear()
