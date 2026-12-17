"""Voice mode: conversation agent, camera selection and entry wiring."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context
from homeassistant.exceptions import ServiceValidationError

import custom_components.llmvision as init_module
from custom_components.llmvision import voice as voice_module
from custom_components.llmvision.voice import (
    _ANALYSIS_FAILED,
    _ASK_CAMERA,
    _NO_CAMERA,
    _NO_SPEECH,
    _TOO_LONG,
    LLMVisionConversationAgent,
    pick_camera,
)


def _user_input(
    text: str, language: str = "en", conversation_id: str = "conv-1"
) -> ConversationInput:
    kwargs: dict = {
        "text": text,
        "context": Context(),
        "conversation_id": conversation_id,
        "device_id": None,
        "language": language,
    }
    # Newer HA releases added required fields (satellite_id, agent_id);
    # fill whatever this HA version demands so the tests run on both.
    fields = {f.name for f in dataclasses.fields(ConversationInput)}
    if "satellite_id" in fields:
        kwargs["satellite_id"] = None
    if "agent_id" in fields:
        kwargs["agent_id"] = "test-agent"
    return ConversationInput(**kwargs)


def _hass_with_cameras(*entity_ids: str) -> Mock:
    hass = Mock()
    hass.states.async_entity_ids.return_value = list(entity_ids)
    states = {}
    for entity_id in entity_ids:
        state = Mock()
        state.attributes = {
            "friendly_name": entity_id.split(".")[-1].replace("_", " ").title()
        }
        states[entity_id] = state
    hass.states.get.side_effect = states.get
    return hass


def _agent(hass) -> LLMVisionConversationAgent:
    return LLMVisionConversationAgent(hass, SimpleNamespace(entry_id="entry-1"))


class TestPickCamera:
    def test_single_camera_used_directly(self):
        hass = _hass_with_cameras("camera.front_door")
        assert pick_camera(hass, "what do you see?") == "camera.front_door"

    def test_camera_named_in_question_wins(self):
        hass = _hass_with_cameras("camera.front_door", "camera.garage")
        assert pick_camera(hass, "is anyone at the front door?") == "camera.front_door"
        assert pick_camera(hass, "is the garage open?") == "camera.garage"

    def test_ambiguous_question_returns_none(self):
        hass = _hass_with_cameras("camera.front_door", "camera.garage")
        assert pick_camera(hass, "what do you see?") is None

    def test_no_cameras_returns_none(self):
        assert pick_camera(_hass_with_cameras(), "hello") is None

    def test_domain_word_does_not_count_as_a_match(self):
        # "camera" appears in every entity id — it must not force a pick
        hass = _hass_with_cameras("camera.front_door", "camera.garage")
        assert pick_camera(hass, "the camera") is None

    def test_tied_cameras_return_none(self):
        # both names contain "door" — a tie means ambiguous, never guess
        hass = _hass_with_cameras("camera.back_door", "camera.front_door")
        assert pick_camera(hass, "is the door open?") is None

    def test_misheard_name_still_matches(self):
        # speech-to-text drops letters: "frnt dor" must still find front_door
        hass = _hass_with_cameras("camera.front_door", "camera.garage")
        assert pick_camera(hass, "is the frnt dor open?") == "camera.front_door"

    def test_fuzzy_tie_still_asks(self):
        # "dor" nearly matches "door" in both names — still ambiguous
        hass = _hass_with_cameras("camera.front_door", "camera.back_door")
        assert pick_camera(hass, "is the dor open?") is None

    def test_unrelated_words_do_not_fuzzy_match(self):
        hass = _hass_with_cameras("camera.front_door", "camera.garage")
        assert pick_camera(hass, "is the pool open?") is None


class TestConversationAgent:
    async def test_answers_with_analysis_result(self):
        agent = _agent(_hass_with_cameras("camera.front_door"))
        with patch.object(
            agent, "_analyze", AsyncMock(return_value="A red car is parked")
        ):
            result = await agent.async_process(_user_input("what do you see?"))
        assert result.response.speech["plain"]["speech"] == "A red car is parked"
        assert result.conversation_id == "conv-1"

    async def test_analysis_receives_camera_and_question(self):
        agent = _agent(_hass_with_cameras("camera.kitchen"))
        analyze = AsyncMock(return_value="an empty kitchen")
        with patch.object(agent, "_analyze", analyze):
            await agent.async_process(_user_input("describe this"))
        analyze.assert_awaited_once_with(
            "camera.kitchen", "describe this", context=""
        )

    async def test_no_camera_answers_helpfully(self):
        agent = _agent(_hass_with_cameras())
        result = await agent.async_process(_user_input("hello"))
        assert result.response.speech["plain"]["speech"] == _NO_CAMERA

    async def test_ambiguous_camera_asks_user(self):
        agent = _agent(_hass_with_cameras("camera.one", "camera.two"))
        result = await agent.async_process(_user_input("what do you see?"))
        assert result.response.speech["plain"]["speech"] == _ASK_CAMERA

    async def test_analysis_failure_still_answers(self):
        agent = _agent(_hass_with_cameras("camera.one"))
        with patch.object(
            agent, "_analyze", AsyncMock(side_effect=RuntimeError("boom"))
        ):
            result = await agent.async_process(_user_input("hello"))
        assert result.response.speech["plain"]["speech"] == _ANALYSIS_FAILED

    async def test_empty_speech_gets_its_own_reply(self):
        agent = _agent(_hass_with_cameras("camera.one"))
        result = await agent.async_process(_user_input("   "))
        assert result.response.speech["plain"]["speech"] == _NO_SPEECH

    async def test_camera_error_message_is_spoken_verbatim(self):
        from homeassistant.exceptions import ServiceValidationError

        agent = _agent(_hass_with_cameras("camera.one"))
        with patch.object(
            agent,
            "_analyze",
            AsyncMock(
                side_effect=ServiceValidationError(
                    "No cameras available - all cameras offline or unavailable"
                )
            ),
        ):
            result = await agent.async_process(_user_input("hello"))
        assert (
            result.response.speech["plain"]["speech"]
            == "No cameras available - all cameras offline or unavailable"
        )

    async def test_slow_analysis_times_out_with_friendly_message(
        self, monkeypatch
    ):
        monkeypatch.setattr(voice_module, "VOICE_TIMEOUT_SECONDS", 0.01)

        async def _slow(camera, text, context=""):
            import asyncio

            await asyncio.sleep(0.2)
            return "too late"

        agent = _agent(_hass_with_cameras("camera.one"))
        with patch.object(agent, "_analyze", _slow):
            result = await agent.async_process(_user_input("hello"))
        assert result.response.speech["plain"]["speech"] == _TOO_LONG

    def test_supported_languages_are_any(self):
        assert _agent(_hass_with_cameras()).supported_languages == ["*"]


class _FakeRequest:
    """Stands in for providers.Request: records wiring, returns a fixed answer."""

    def __init__(self, hass, message, max_tokens, temperature, record):
        self.message = message
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._record = record
        record["request_message"] = message

    async def call(self, call):
        self._record["call"] = call
        return {"response_text": "a dog on the sofa"}


class _FakeProcessor:
    """Stands in for MediaProcessor: records add_images kwargs, returns request."""

    def __init__(self, hass, request, record):
        self.request = request
        self._record = record

    async def add_images(
        self, image_entities, image_paths, target_width, include_filename, expose_images
    ):
        self._record["add"] = {
            "image_entities": image_entities,
            "image_paths": image_paths,
        }
        return self.request


class TestAnalyzePipeline:
    """The real _analyze glue: ServiceCallData → Request → add_images → call."""

    @staticmethod
    def _fakes(record):
        def make_request(hass, message, max_tokens, temperature):
            return _FakeRequest(hass, message, max_tokens, temperature, record)

        def make_processor(hass, request):
            return _FakeProcessor(hass, request, record)

        return (
            patch("custom_components.llmvision.voice.Request", make_request),
            patch("custom_components.llmvision.voice.MediaProcessor", make_processor),
        )

    async def test_analyze_wires_the_service_call(self):
        record = {}
        agent = _agent(_hass_with_cameras("camera.front_door"))
        req_patch, proc_patch = self._fakes(record)
        with req_patch, proc_patch:
            answer = await agent._analyze("camera.front_door", "anyone there?")
        assert answer == "a dog on the sofa"
        # ServiceCallData got the right fields
        assert record["add"]["image_entities"] == ["camera.front_door"]
        assert record["add"]["image_paths"] is None
        assert record["call"].provider == "entry-1"  # this entry's provider
        assert record["call"].image_entities == ["camera.front_door"]
        # the spoken question reaches the prompt, with the camera context
        assert "anyone there?" in record["request_message"]
        assert "live snapshot" in record["request_message"]
        # the camera's friendly name is in the prompt so answers can cite it
        assert '"Front Door"' in record["request_message"]

    async def test_full_flow_without_patching_analyze(self):
        """Question → camera pick → real _analyze → spoken answer."""
        record = {}
        agent = _agent(_hass_with_cameras("camera.front_door"))
        req_patch, proc_patch = self._fakes(record)
        with req_patch, proc_patch:
            result = await agent.async_process(_user_input("what do you see?"))
        assert result.response.speech["plain"]["speech"] == "a dog on the sofa"
        assert result.conversation_id == "conv-1"

    async def test_provider_failure_gets_a_friendly_line(self):
        """Provider errors carry internals — the user hears a clean answer."""
        from homeassistant.exceptions import ServiceValidationError

        record = {}
        agent = _agent(_hass_with_cameras("camera.front_door"))
        req_patch, proc_patch = self._fakes(record)
        with req_patch, proc_patch, patch.object(
            _FakeRequest,
            "call",
            AsyncMock(
                side_effect=ServiceValidationError(
                    "Cannot connect to host ollama.local:11434"
                )
            ),
        ):
            result = await agent.async_process(_user_input("what do you see?"))
        speech = result.response.speech["plain"]["speech"]
        assert speech == voice_module._PROVIDER_FAILED
        assert "ollama" not in speech  # internals are never spoken

    async def test_camera_phase_error_stays_verbatim_through_analyze(self):
        """Only the provider call is translated; camera messages pass on."""
        from homeassistant.exceptions import ServiceValidationError

        record = {}
        agent = _agent(_hass_with_cameras("camera.front_door"))
        req_patch, proc_patch = self._fakes(record)
        with req_patch, proc_patch, patch.object(
            _FakeProcessor,
            "add_images",
            AsyncMock(
                side_effect=ServiceValidationError(
                    "No cameras available - all cameras offline or unavailable"
                )
            ),
        ):
            with pytest.raises(
                ServiceValidationError, match="No cameras available"
            ):
                await agent._analyze("camera.front_door", "hello")

    async def test_follow_up_context_reaches_the_prompt(self):
        """A remembered turn is replayed into the real prompt for follow-ups."""
        record = {}
        agent = _agent(_hass_with_cameras("camera.front_door"))
        agent._turns["conv-1"] = {
            "camera": "camera.front_door",
            "question": "what do you see?",
            "answer": "a red car in the driveway",
        }
        req_patch, proc_patch = self._fakes(record)
        with req_patch, proc_patch:
            result = await agent.async_process(_user_input("is it open?"))
        assert result.response.speech["plain"]["speech"] == "a dog on the sofa"
        message = record["request_message"]
        assert "is it open?" in message
        assert "a red car in the driveway" in message
        assert "Front Door" in message  # friendly name of the remembered camera


class TestConversationMemory:
    """Follow-up turns keep the camera and previous answer in play."""

    async def test_follow_up_reuses_the_last_camera(self):
        agent = _agent(_hass_with_cameras("camera.front_door"))
        analyze = AsyncMock(
            side_effect=["a red car is parked", "yes, the door is open"]
        )
        with patch.object(agent, "_analyze", analyze):
            first = await agent.async_process(_user_input("what do you see?"))
            second = await agent.async_process(_user_input("is it open?"))
        assert first.response.speech["plain"]["speech"] == "a red car is parked"
        assert second.response.speech["plain"]["speech"] == "yes, the door is open"
        # both turns analyzed the same camera
        assert analyze.call_args_list[0].args[0] == "camera.front_door"
        assert analyze.call_args_list[1].args[0] == "camera.front_door"
        # the follow-up carried the previous Q&A as context
        context = analyze.call_args_list[1].kwargs["context"]
        assert "a red car is parked" in context
        assert "what do you see?" in context

    async def test_follow_up_without_memory_asks(self):
        agent = _agent(_hass_with_cameras("camera.one", "camera.two"))
        result = await agent.async_process(_user_input("is it open?"))
        assert result.response.speech["plain"]["speech"] == _ASK_CAMERA

    async def test_errors_do_not_overwrite_the_memory(self):
        agent = _agent(_hass_with_cameras("camera.front_door"))
        analyze = AsyncMock(side_effect=["a red car", RuntimeError("boom")])
        with patch.object(agent, "_analyze", analyze):
            await agent.async_process(_user_input("what do you see?"))
            failed = await agent.async_process(_user_input("describe the scene"))
            await agent.async_process(_user_input("is it open?"))
        assert failed.response.speech["plain"]["speech"] == _ANALYSIS_FAILED
        # the follow-up still sees the first, successful answer
        context = analyze.call_args_list[2].kwargs["context"]
        assert "a red car" in context

    async def test_conversations_are_remembered_separately(self):
        agent = _agent(_hass_with_cameras("camera.one", "camera.two"))
        analyze = AsyncMock(return_value="person at one")
        with patch.object(agent, "_analyze", analyze):
            await agent.async_process(_user_input("is anyone at camera one"))
            result = await agent.async_process(
                _user_input("is it open?", conversation_id="conv-2")
            )
        # the second conversation never saw the first turn, so it must ask
        assert result.response.speech["plain"]["speech"] == _ASK_CAMERA

    async def test_removed_camera_asks_again(self):
        hass = _hass_with_cameras("camera.front_door")
        agent = _agent(hass)
        with patch.object(agent, "_analyze", AsyncMock(return_value="a red car")):
            await agent.async_process(_user_input("what do you see?"))
        # the camera disappears from Home Assistant
        hass.states.async_entity_ids.return_value = []
        hass.states.get.side_effect = lambda _eid: None
        result = await agent.async_process(_user_input("is it open?"))
        assert result.response.speech["plain"]["speech"] == _NO_CAMERA

    async def test_memory_caps_old_conversations(self):
        agent = _agent(_hass_with_cameras("camera.one"))
        with patch.object(agent, "_analyze", AsyncMock(return_value="ok")):
            for i in range(voice_module._MEMORY_MAX_CONVERSATIONS + 5):
                await agent.async_process(
                    _user_input("what do you see?", conversation_id=f"conv-{i}")
                )
        assert len(agent._turns) == voice_module._MEMORY_MAX_CONVERSATIONS


class TestVoiceRateLimit:
    """A runaway automation must not hammer the provider from voice turns."""

    async def test_rapid_questions_are_limited(self, monkeypatch):
        monkeypatch.setattr(voice_module, "_RATE_LIMIT", 2)
        agent = _agent(_hass_with_cameras("camera.one"))
        analyze = AsyncMock(return_value="fine")
        with patch.object(agent, "_analyze", analyze):
            for _ in range(2):
                turn = await agent.async_process(_user_input("what do you see?"))
                assert turn.response.speech["plain"]["speech"] == "fine"
            blocked = await agent.async_process(_user_input("what do you see?"))
        assert blocked.response.speech["plain"]["speech"] == voice_module._RATE_LIMITED
        assert analyze.await_count == 2  # the third never reached the provider

    async def test_rate_limit_window_resets(self, monkeypatch):
        monkeypatch.setattr(voice_module, "_RATE_LIMIT", 1)
        clock = {"now": 1000.0}
        monkeypatch.setattr(voice_module, "_monotonic", lambda: clock["now"])
        agent = _agent(_hass_with_cameras("camera.one"))
        analyze = AsyncMock(return_value="fine")
        with patch.object(agent, "_analyze", analyze):
            await agent.async_process(_user_input("what do you see?"))
            blocked = await agent.async_process(_user_input("what do you see?"))
            clock["now"] += voice_module._RATE_WINDOW_SECONDS + 1
            allowed = await agent.async_process(_user_input("what do you see?"))
        assert blocked.response.speech["plain"]["speech"] == voice_module._RATE_LIMITED
        assert allowed.response.speech["plain"]["speech"] == "fine"


class TestCameraFetchResilience:
    """One broken camera must not sink the batch; an all-broken batch fails
    with the message the voice agent speaks verbatim."""

    @staticmethod
    def _processor(hass, fetch):
        from custom_components.llmvision.media_handlers import MediaProcessor

        request = Mock()
        with patch(
            "custom_components.llmvision.media_handlers.async_get_clientsession",
            return_value=Mock(),
        ):
            processor = MediaProcessor(hass, request)
        processor._fetch = fetch  # type: ignore[method-assign]
        return processor, request

    @staticmethod
    def _give_pictures(hass, *entity_ids: str) -> None:
        for entity_id in entity_ids:
            hass.states.get(entity_id).attributes["entity_picture"] = (
                f"/api/camera_proxy/{entity_id}"
            )

    @staticmethod
    def _patches():
        return (
            patch(
                "custom_components.llmvision.media_handlers.get_url",
                return_value="http://home.local",
            ),
            patch(
                "custom_components.llmvision.media_handlers.MediaProcessor.resize_image",
                AsyncMock(return_value="base64-frame"),
            ),
        )

    async def test_one_broken_camera_does_not_sink_the_others(self):
        hass = _hass_with_cameras("camera.bad", "camera.good")
        self._give_pictures(hass, "camera.bad", "camera.good")
        attempted: list[str] = []

        async def fetch(url, **kwargs):
            attempted.append(url)
            if "camera.bad" in url:
                raise OSError("connection refused")
            return b"frame-bytes"

        processor, request = self._processor(hass, fetch)
        url_patch, resize_patch = self._patches()
        with url_patch, resize_patch:
            result = await processor.add_images(
                image_entities=["camera.bad", "camera.good"],
                image_paths=None,
                target_width=3840,
                include_filename=False,
                expose_images=False,
            )
        assert result is request
        assert len(attempted) == 2  # the good camera was still tried
        request.add_frame.assert_called_once()  # ...and produced a frame

    async def test_all_cameras_broken_raises_the_spoken_message(self):
        from homeassistant.exceptions import ServiceValidationError

        hass = _hass_with_cameras("camera.bad")
        self._give_pictures(hass, "camera.bad")

        async def fetch(url, **kwargs):
            raise OSError("connection refused")

        processor, _request = self._processor(hass, fetch)
        url_patch, resize_patch = self._patches()
        with url_patch, resize_patch:
            with pytest.raises(
                ServiceValidationError,
                match="No cameras available - all cameras offline",
            ):
                await processor.add_images(
                    image_entities=["camera.bad"],
                    image_paths=None,
                    target_width=3840,
                    include_filename=False,
                    expose_images=False,
                )


class TestEntryWiring:
    @staticmethod
    def _provider_entry():
        entry = Mock()
        entry.entry_id = "entry1"
        entry.title = "OpenAI"
        entry.data = {"provider": "OpenAI", "api_key": "key"}
        return entry

    async def test_setup_entry_registers_voice_agent(self):
        hass = Mock()
        hass.data = {}
        hass.config_entries = Mock()
        hass.config_entries.async_forward_entry_setups = AsyncMock()
        entry = self._provider_entry()
        with patch("custom_components.llmvision.voice.register_voice_agent") as reg:
            assert await init_module.async_setup_entry(hass, entry) is True
        reg.assert_called_once_with(hass, entry)
        # provider entries also forward the component-wide usage sensors
        hass.config_entries.async_forward_entry_setups.assert_awaited_once_with(
            entry, ["sensor"]
        )

    async def test_setup_entry_skips_settings(self):
        hass = Mock()
        hass.data = {}
        hass.config_entries = Mock()
        hass.config_entries.async_forward_entry_setups = AsyncMock()
        entry = Mock()
        entry.entry_id = "settings"
        entry.title = "Settings"
        entry.data = {"provider": "Settings", "retention_time": 7}
        timeline = Mock()
        timeline._cleanup = AsyncMock()
        with (
            patch("custom_components.llmvision.Timeline", return_value=timeline),
            patch("custom_components.llmvision.voice.register_voice_agent") as reg,
            # plate retention schedules a daily interval on real HA only
            patch("custom_components.llmvision.plates.async_track_time_interval"),
        ):
            assert await init_module.async_setup_entry(hass, entry) is True
        reg.assert_not_called()

    async def test_unload_entry_unregisters_voice_agent(self):
        hass = Mock()
        hass.data = {}
        entry = Mock()
        entry.title = "OpenAI"
        entry.data = {"provider": "OpenAI"}
        with patch(
            "custom_components.llmvision.voice.unregister_voice_agent"
        ) as unreg:
            assert await init_module.async_unload_entry(hass, entry) is True
        unreg.assert_called_once_with(hass, entry)

    async def test_unload_settings_does_not_unregister(self):
        hass = Mock()
        hass.config_entries = Mock()
        hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
        entry = Mock()
        entry.title = "Settings"
        entry.data = {"provider": "Settings", "retention_time": 7}
        with patch(
            "custom_components.llmvision.voice.unregister_voice_agent"
        ) as unreg:
            assert await init_module.async_unload_entry(hass, entry) is True
            unreg.assert_not_called()


class TestAnnounce:
    """llmvision.announce: analyze a camera, speak the result."""

    @staticmethod
    def _hass(*tts_entities: str) -> Mock:
        hass = Mock()
        hass.states.async_entity_ids.return_value = list(tts_entities)
        hass.services.has_service.return_value = True
        hass.services.async_call = AsyncMock()
        return hass

    async def test_announcement_speaks_the_analysis(self):
        hass = self._hass("tts.google_en")
        analyze = AsyncMock(return_value="A person is at the front door")
        with patch.object(voice_module, "analyze_camera", analyze):
            await voice_module.async_announce(
                hass, "entry-1", "camera.front_door", "anyone there?"
            )
        analyze.assert_awaited_once_with(
            hass, "entry-1", "camera.front_door", "anyone there?"
        )
        hass.services.async_call.assert_awaited_once()
        domain, service, data = hass.services.async_call.await_args.args
        assert (domain, service) == ("tts", "tts.speak")
        assert data["message"] == "A person is at the front door"
        assert data["entity_id"] == "tts.google_en"  # default engine

    async def test_explicit_tts_entity_wins(self):
        hass = self._hass("tts.google_en")
        analyze = AsyncMock(return_value="ok")
        with patch.object(voice_module, "analyze_camera", analyze):
            await voice_module.async_announce(
                hass,
                "entry-1",
                "camera.front_door",
                None,
                tts_entity="tts.custom",
            )
        data = hass.services.async_call.await_args.args[2]
        assert data["entity_id"] == "tts.custom"

    async def test_missing_question_uses_the_default(self):
        hass = self._hass("tts.google_en")
        analyze = AsyncMock(return_value="ok")
        with patch.object(voice_module, "analyze_camera", analyze):
            await voice_module.async_announce(hass, "entry-1", "camera.one", None)
        assert analyze.await_args.args[3] == voice_module._ANNOUNCE_QUESTION_DEFAULT

    async def test_no_tts_engine_raises(self):
        hass = self._hass()  # no engines configured
        analyze = AsyncMock(return_value="ok")
        with patch.object(voice_module, "analyze_camera", analyze):
            with pytest.raises(ServiceValidationError, match="text-to-speech"):
                await voice_module.async_announce(hass, "entry-1", "camera.one", "hi")
        # fail fast: no provider call was spent on a doomed announcement
        analyze.assert_not_awaited()

    async def test_missing_tts_service_fails_before_analysis(self):
        hass = self._hass("tts.google_en")
        hass.services.has_service.return_value = False
        analyze = AsyncMock(return_value="ok")
        with patch.object(voice_module, "analyze_camera", analyze):
            with pytest.raises(
                ServiceValidationError, match="text-to-speech service"
            ):
                await voice_module.async_announce(hass, "entry-1", "camera.one", "hi")
        analyze.assert_not_awaited()

    async def test_camera_is_required(self):
        with pytest.raises(ServiceValidationError, match="camera"):
            await voice_module.async_announce(self._hass(), "entry-1", None, "hi")

    async def test_analysis_failure_is_raised_verbatim(self):
        analyze = AsyncMock(
            side_effect=ServiceValidationError(
                "No cameras available - all cameras offline or unavailable"
            )
        )
        hass = self._hass("tts.google_en")
        with patch.object(voice_module, "analyze_camera", analyze):
            with pytest.raises(ServiceValidationError, match="No cameras available"):
                await voice_module.async_announce(hass, "entry-1", "camera.one", "hi")

    async def test_provider_failure_becomes_a_friendly_error(self):
        analyze = AsyncMock(
            side_effect=voice_module._ProviderFailure("invalid_provider")
        )
        hass = self._hass("tts.google_en")
        with patch.object(voice_module, "analyze_camera", analyze):
            with pytest.raises(ServiceValidationError) as excinfo:
                await voice_module.async_announce(hass, "entry-1", "camera.one", "hi")
        assert str(excinfo.value) == voice_module._PROVIDER_FAILED

    async def test_announcement_timeout_raises_a_friendly_error(self, monkeypatch):
        monkeypatch.setattr(voice_module, "VOICE_TIMEOUT_SECONDS", 0.01)

        async def _slow(*_args, **_kwargs):
            import asyncio

            await asyncio.sleep(0.2)
            return "too late"

        hass = self._hass("tts.google_en")
        with patch.object(voice_module, "analyze_camera", _slow):
            with pytest.raises(ServiceValidationError, match="too long"):
                await voice_module.async_announce(hass, "entry-1", "camera.one", "hi")
