"""Voice mode: talk to LLM Vision through Home Assistant's voice assistants.

Each provider config entry registers a conversation agent — ask a camera
question by voice or text and get a spoken answer from the same image
analysis pipeline the services use.

Camera selection: a camera named in the question wins; with exactly one
camera it is used directly; otherwise the user is asked to name one.
"""

from __future__ import annotations

import asyncio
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
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import intent

from .const import IMAGE_ENTITY, MESSAGE, PROVIDER
from .media_handlers import MediaProcessor
from .providers import Request

_LOGGER = logging.getLogger(__name__)

# Voice assistants feel dead past ~30s; cap the analysis well below that.
VOICE_TIMEOUT_SECONDS = 30.0

_PROMPT_PREFIX = (
    "The attached image is a live snapshot from a home camera. "
    "Answer the user's question briefly and conversationally, in the "
    "language they used."
)
_NO_SPEECH = "Sorry, I did not catch that."
_NO_CAMERA = "I could not find a camera to look at."
_ASK_CAMERA = "I found several cameras — please say which camera you mean."
_ANALYSIS_FAILED = "Sorry, I could not analyze the camera image right now."
_TOO_LONG = "The camera analysis took too long — please try again."
_EMPTY_ANSWER = "I looked at the camera but got no description back."
_PROVIDER_FAILED = (
    "Sorry, I could not get a reply from the AI service. "
    "Please check that it is configured and running."
)
# How many conversations keep a remembered turn, and how much of the
# previous answer is replayed into the prompt as context.
_MEMORY_MAX_CONVERSATIONS = 20
_CONTEXT_ANSWER_CHARS = 300


def pick_camera(hass: HomeAssistant, text: str) -> str | None:
    """Choose the camera entity to snapshot for a spoken question.

    The domain prefix and generic words do not count as a match, and a
    tie between cameras means the question was ambiguous — ask again
    instead of guessing.
    """
    cameras = list(hass.states.async_entity_ids("camera"))
    if not cameras:
        return None
    if len(cameras) == 1:
        return cameras[0]
    tokens = {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 3}
    scores: list[tuple[int, str]] = []
    for camera in cameras:
        state = hass.states.get(camera)
        # score against the name without the "camera." domain prefix
        name = camera.split(".", 1)[-1].lower().replace("_", " ").replace("-", " ")
        if state is not None and state.attributes.get("friendly_name"):
            name += " " + str(state.attributes["friendly_name"]).lower()
        score = sum(1 for token in tokens if token in name)
        scores.append((score, camera))
    best_score = max(score for score, _ in scores)
    if best_score == 0:
        return None
    winners = [camera for score, camera in scores if score == best_score]
    return winners[0] if len(winners) == 1 else None


class _ProviderFailure(Exception):
    """The provider call failed; its raw error must not be spoken aloud."""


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
        # conversation_id -> last successful turn (camera, question, answer)
        self._turns: dict[str, dict[str, str]] = {}

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Answer in whatever language the user speaks."""
        return ["*"]

    async def async_process(self, user_input: ConversationInput) -> ConversationResult:
        """Snapshot the chosen camera and answer the spoken question."""
        text = (user_input.text or "").strip()
        if not text:
            return _result(user_input, _NO_SPEECH)
        last_turn = self._last_turn(user_input.conversation_id)
        context = self._continuation(last_turn) if last_turn else ""
        camera = pick_camera(self.hass, text)
        if camera is None:
            if last_turn and self.hass.states.get(last_turn["camera"]) is not None:
                # Follow-up: keep discussing the camera from the last turn.
                camera = last_turn["camera"]
            else:
                cameras = list(self.hass.states.async_entity_ids("camera"))
                return _result(
                    user_input, _NO_CAMERA if not cameras else _ASK_CAMERA
                )
        try:
            answer = await asyncio.wait_for(
                self._analyze(camera, text, context=context),
                timeout=VOICE_TIMEOUT_SECONDS,
            )
        except ServiceValidationError as exc:
            # Camera offline / no image — the message is already user-facing
            return _result(user_input, str(exc))
        except _ProviderFailure:
            # Provider/config errors carry internals (codes, URLs) — answer
            # with a friendly line instead of speaking them.
            return _result(user_input, _PROVIDER_FAILED)
        except (asyncio.TimeoutError, TimeoutError):
            return _result(user_input, _TOO_LONG)
        except Exception:  # noqa: BLE001 - a failed analysis must still answer
            _LOGGER.exception("voice analysis failed (camera=%s)", camera)
            return _result(user_input, _ANALYSIS_FAILED)
        # Remember only successful turns — errors must not overwrite context.
        self._remember(user_input.conversation_id, camera, text, answer)
        return _result(user_input, answer)

    async def _analyze(self, camera: str, text: str, context: str = "") -> str:
        """Run one image analysis through the service pipeline."""
        from . import ServiceCallData  # local import: avoids a load-order cycle

        prompt = _PROMPT_PREFIX + (f"{context} " if context else "") + text
        data = {
            PROVIDER: self.entry.entry_id,
            MESSAGE: prompt,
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
        try:
            response = await request.call(call)
        except ServiceValidationError as exc:
            _LOGGER.warning("voice provider call failed: %s", exc)
            raise _ProviderFailure(str(exc)) from exc
        answer = (response or {}).get("response_text")
        return str(answer) if answer else _EMPTY_ANSWER

    def _remember(
        self, conversation_id: str | None, camera: str, question: str, answer: str
    ) -> None:
        """Store the last successful turn for follow-up questions."""
        cid = conversation_id or "_default"
        # Re-insert so active conversations stay warm under the cap.
        self._turns.pop(cid, None)
        self._turns[cid] = {"camera": camera, "question": question, "answer": answer}
        while len(self._turns) > _MEMORY_MAX_CONVERSATIONS:
            self._turns.pop(next(iter(self._turns)))

    def _last_turn(self, conversation_id: str | None) -> dict[str, str] | None:
        """Return the last successful turn of this conversation, if any."""
        return self._turns.get(conversation_id or "_default")

    def _continuation(self, last_turn: dict[str, str]) -> str:
        """Describe the previous turn so follow-up pronouns make sense."""
        camera = last_turn["camera"]
        name = camera
        state = self.hass.states.get(camera)
        if state is not None and state.attributes.get("friendly_name"):
            name = str(state.attributes["friendly_name"])
        answer = str(last_turn["answer"])
        if len(answer) > _CONTEXT_ANSWER_CHARS:
            answer = answer[:_CONTEXT_ANSWER_CHARS].rsplit(" ", 1)[0] + "..."
        return (
            "Ongoing conversation, follow-up question. "
            f'Camera under discussion: "{name}". '
            f'Previously you were asked: "{last_turn["question"]}" '
            f'and answered: "{answer}".'
        )


def register_voice_agent(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Expose this provider entry as a Home Assistant conversation agent."""
    async_set_agent(hass, entry, LLMVisionConversationAgent(hass, entry))


def unregister_voice_agent(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Remove the conversation agent when the entry unloads."""
    async_unset_agent(hass, entry)
