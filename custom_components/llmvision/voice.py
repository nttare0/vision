"""Voice mode: talk to LLM Vision through Home Assistant's voice assistants.

Each provider config entry registers a conversation agent — ask a camera
question by voice or text and get a spoken answer from the same image
analysis pipeline the services use.

Camera selection: a camera named in the question wins; with exactly one
camera it is used directly; otherwise the user is asked to name one.
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace
from typing import Literal

from homeassistant.components.conversation import (
    AbstractConversationAgent,
    ConversationInput,
    ConversationResult,
    async_set_agent,
    async_unset_agent,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent

from .const import IMAGE_ENTITY, MESSAGE, PROVIDER
from .media_handlers import MediaProcessor
from .providers import Request

_LOGGER = logging.getLogger(__name__)

_PROMPT_PREFIX = (
    "The attached image is a live snapshot from a home camera. "
    "Answer the user's question briefly and conversationally, in the "
    "language they used."
)
_NO_CAMERA = "I could not find a camera to look at."
_ASK_CAMERA = "I found several cameras — please say which camera you mean."
_ANALYSIS_FAILED = "Sorry, I could not analyze the camera image right now."
_EMPTY_ANSWER = "I looked at the camera but got no description back."


def pick_camera(hass: HomeAssistant, text: str) -> str | None:
    """Choose the camera entity to snapshot for a spoken question."""
    cameras = list(hass.states.async_entity_ids("camera"))
    if not cameras:
        return None
    if len(cameras) == 1:
        return cameras[0]
    tokens = {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 3}
    best: str | None = None
    best_score = 0
    for camera in cameras:
        state = hass.states.get(camera)
        name = camera.lower().replace(".", " ").replace("_", " ")
        if state is not None and state.attributes.get("friendly_name"):
            name += " " + str(state.attributes["friendly_name"]).lower()
        score = sum(1 for token in tokens if token in name)
        if score > best_score:
            best, best_score = camera, score
    return best


def _result(user_input: ConversationInput, speech: str) -> ConversationResult:
    """Wrap spoken text into a conversation result."""
    response = intent.IntentResponse(language=user_input.language)
    response.async_set_speech(speech)
    return ConversationResult(
        response=response, conversation_id=user_input.conversation_id
    )


class LLMVisionConversationAgent(AbstractConversationAgent):
    """Answer questions about camera images with the configured provider."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Answer in whatever language the user speaks."""
        return ["*"]

    async def async_process(self, user_input: ConversationInput) -> ConversationResult:
        """Snapshot the chosen camera and answer the spoken question."""
        text = (user_input.text or "").strip()
        camera = pick_camera(self.hass, text) if text else None
        if camera is None:
            if not text:
                return _result(user_input, _ASK_CAMERA)
            cameras = list(self.hass.states.async_entity_ids("camera"))
            return _result(
                user_input, _NO_CAMERA if not cameras else _ASK_CAMERA
            )
        try:
            answer = await self._analyze(camera, text)
        except Exception:  # noqa: BLE001 - a failed analysis must still answer
            _LOGGER.exception("voice analysis failed (camera=%s)", camera)
            return _result(user_input, _ANALYSIS_FAILED)
        return _result(user_input, answer)

    async def _analyze(self, camera: str, text: str) -> str:
        """Run one image analysis through the service pipeline."""
        from . import ServiceCallData  # local import: avoids a load-order cycle

        data = {
            PROVIDER: self.entry.entry_id,
            MESSAGE: _PROMPT_PREFIX + text,
            IMAGE_ENTITY: [camera],
        }
        call = ServiceCallData(SimpleNamespace(data=data))
        request = Request(
            hass=self.hass,
            message=call.message,
            max_tokens=call.max_tokens,
            temperature=call.temperature,
        )
        processor = MediaProcessor(self.hass, request)
        request = await processor.add_images(
            image_entities=[camera],
            image_paths=None,
            target_width=call.target_width,
            include_filename=call.include_filename,
            expose_images=call.expose_images,
        )
        response = await request.call(call)
        answer = (response or {}).get("response_text")
        return str(answer) if answer else _EMPTY_ANSWER


def register_voice_agent(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Expose this provider entry as a Home Assistant conversation agent."""
    async_set_agent(hass, entry, LLMVisionConversationAgent(hass, entry))


def unregister_voice_agent(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Remove the conversation agent when the entry unloads."""
    async_unset_agent(hass, entry)
