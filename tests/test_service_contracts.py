"""Phase 0 contract tests for the six public Home Assistant services.

These tests lock the externally visible service surface (names, response
behaviour, YAML/icon parity) before any refactoring begins, so internal
code movement cannot silently break existing automations.
"""

from pathlib import Path
from unittest.mock import Mock

from homeassistant.core import SupportsResponse

from custom_components.llmvision import setup

DOMAIN = "llmvision"
REPO_ROOT = Path(__file__).resolve().parent.parent

# The frozen public contract — changing this list is a breaking change.
# announce and the plate services were added later (additive, the
# original six services untouched).
EXPECTED_SERVICES = frozenset(
    {
        "image_analyzer",
        "video_analyzer",
        "stream_analyzer",
        "data_analyzer",
        "create_event",
        "get_events",
        "announce",
        "plate_analyzer",
        "get_plate_history",
        "plate_delete",
        "plate_clear",
        "plate_export",
        "sync_status",
    }
)

# Services that must return a response to the caller.
EXPECTED_RESPONSE_ONLY = frozenset(
    {
        "image_analyzer",
        "video_analyzer",
        "stream_analyzer",
        "data_analyzer",
        "get_events",
        "plate_analyzer",
        "get_plate_history",
        "plate_delete",
        "plate_clear",
        "plate_export",
        "sync_status",
    }
)


def _register_services() -> dict:
    """Run integration setup against a mock hass and return registered services."""
    hass = Mock()
    assert setup(hass, {}) is True
    registered = {}
    for call in hass.services.register.call_args_list:
        domain, name = call.args[0], call.args[1]
        assert domain == DOMAIN, f"service registered under wrong domain: {domain}"
        registered[name] = call.kwargs.get("supports_response")
    return registered


def _services_yaml() -> dict:
    import yaml

    with open(REPO_ROOT / "custom_components" / "llmvision" / "services.yaml") as fh:
        return yaml.safe_load(fh)


class TestServiceRegistrationContract:
    def test_exact_six_services_registered(self):
        registered = _register_services()
        assert set(registered) == EXPECTED_SERVICES

    def test_yaml_declares_same_services(self):
        assert set(_services_yaml()) == EXPECTED_SERVICES

    def test_all_handlers_are_callable(self):
        hass = Mock()
        assert setup(hass, {}) is True
        for call in hass.services.register.call_args_list:
            handler = call.args[2]
            assert callable(handler)

    def test_supports_response_contract(self):
        registered = _register_services()
        for name in EXPECTED_SERVICES:
            if name in EXPECTED_RESPONSE_ONLY:
                assert registered[name] == SupportsResponse.ONLY, name
            else:
                assert registered[name] is None, f"{name} must not request a response"


class TestServicesYamlContract:
    def test_every_service_has_name_and_description(self):
        for name, cfg in _services_yaml().items():
            assert cfg.get("name"), f"{name} missing name"
            assert cfg.get("description"), f"{name} missing description"

    def test_fields_are_well_formed(self):
        for name, cfg in _services_yaml().items():
            for field, spec in (cfg.get("fields") or {}).items():
                assert isinstance(spec, dict), f"{name}.{field} malformed"
                assert "name" in spec, f"{name}.{field} missing name"
                assert "description" in spec, f"{name}.{field} missing description"
                assert isinstance(spec.get("required", False), bool)

    def test_required_fields_present_for_known_services(self):
        required = {
            name: {f for f, s in (cfg.get("fields") or {}).items() if s.get("required")}
            for name, cfg in _services_yaml().items()
        }
        assert "provider" in required["image_analyzer"]
        assert "provider" in required["video_analyzer"]
        assert {"image_entity", "duration"} <= required["stream_analyzer"]
        assert "sensor_entity" in required["data_analyzer"]
        assert {"title", "description"} <= required["create_event"]
        assert required["get_events"] == set()
        assert {"provider", "camera"} <= required["announce"]
        assert {"provider", "camera"} <= required["plate_analyzer"]
        assert required["get_plate_history"] == set()
        assert required["plate_delete"] == {"plate"}
        assert required["plate_clear"] == set()
        assert required["plate_export"] == set()
        assert required["sync_status"] == set()


class TestIconParity:
    def test_icons_defined_for_every_service(self):
        import json

        icons = json.loads(
            (REPO_ROOT / "custom_components" / "llmvision" / "icons.json").read_text()
        )
        assert set(icons.get("services", {})) == EXPECTED_SERVICES
