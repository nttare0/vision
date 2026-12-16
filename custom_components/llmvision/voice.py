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
import time
from difflib import SequenceMatcher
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
from homeassistant.core import Context, HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import intent

from .const import IMAGE_ENTITY, MESSAGE, MODEL, PROVIDER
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
# Provider calls per window per entry: protects against runaway
# automations without slowing down a curious human.
_RATE_LIMIT = 20
_RATE_WINDOW_SECONDS = 60.0
_RATE_LIMITED = (
    "You are asking a lot of questions right now. "
    "Please wait about a minute and try again."
)
# What the announce service asks when the automation supplies no question.
_ANNOUNCE_QUESTION_DEFAULT = (
    "Describe what you see and any activity worth announcing."
)


def _monotonic() -> float:
    """Clock indirection so tests can fast-forward the rate-limit window."""
    return time.monotonic()


def _camera_names(hass: HomeAssistant, cameras: list[str]) -> dict[str, str]:
    """Map camera entity ids to their searchable lowercase names."""
    names: dict[str, str] = {}
    for camera in cameras:
        state = hass.states.get(camera)
        # name without the "camera." domain prefix
        name = camera.split(".", 1)[-1].lower().replace("_", " ").replace("-", " ")
        if state is not None and state.attributes.get("friendly_name"):
            name += " " + str(state.attributes["friendly_name"]).lower()
        names[camera] = name
    return names


def _fuzzy_hit(token: str, name: str) -> bool:
    """True when a token nearly matches a word of the name ("frnt" ~ "front").

    Words shorter than four letters are skipped: short words produce
    false positives ("open" ~ "one").
    """
    return any(
        len(word) >= 4 and SequenceMatcher(None, token, word).ratio() >= 0.8
        for word in name.split()
    )


def _decide(scores: list[tuple[int, str]]) -> str | None:
    """Unique best score wins; a tie or all-zero means ask again."""
    best = max((score for score, _ in scores), default=0)
    if best == 0:
        return None
    winners = [camera for score, camera in scores if score == best]
    return winners[0] if len(winners) == 1 else None


def pick_camera(hass: HomeAssistant, text: str) -> str | None:
    """Choose the camera entity to snapshot for a spoken question.

    The domain prefix and generic words do not count as a match, a tie
    between cameras means the question was ambiguous — ask again instead
    of guessing — and when exact matching finds nothing, a fuzzy pass
    catches names mangled by speech-to-text ("frnt dor").
    """
    cameras = list(hass.states.async_entity_ids("camera"))
    if not cameras:
        return None
    if len(cameras) == 1:
        return cameras[0]
    tokens = {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 3}
    names = _camera_names(hass, cameras)
    exact = [
        (sum(1 for token in tokens if token in names[camera]), camera)
        for camera in cameras
    ]
    if max(score for score, _ in exact) > 0:
        return _decide(exact)
    fuzzy = [
        (sum(1 for token in tokens if _fuzzy_hit(token, names[camera])), camera)
        for camera in cameras
    ]
    return _decide(fuzzy)


class _ProviderFailure(Exception):
    """The provider call failed; its raw error must not be spoken aloud."""


def _result(user_input: ConversationInput, speech: str) -> ConversationResult:
    """Wrap spoken text into a conversation result."""
    response = intent.IntentResponse(language=user_input.language)
    response.async_set_speech(speech)
    return ConversationResult(
        response=response, conversation_id=user_input.conversation_id
    )


def _camera_name(hass: HomeAssistant, camera: str) -> str:
    """Friendly name of a camera for prompts."""
    state = hass.states.get(camera)
    if state is not None and state.attributes.get("friendly_name"):
        return str(state.attributes["friendly_name"])
    return camera


async def run_camera_analysis(
    hass: HomeAssistant,
    entry_id: str,
    camera: str,
    prompt: str,
    model: str | None = None,
) -> str | None:
    """Send one camera snapshot through the analysis pipeline.

    Returns the model's answer, or None when it produced nothing.
    """
    from . import ServiceCallData  # local import: avoids a load-order cycle

    data: dict[str, object] = {
        PROVIDER: entry_id,
        MESSAGE: prompt,
        IMAGE_ENTITY: [camera],
    }
    if model:
        data[MODEL] = model
    call = ServiceCallData(SimpleNamespace(data=data))
    request = Request(
        hass=hass,
        message=call.message,
        max_tokens=call.max_tokens,
        temperature=call.temperature,
    )
    processor = MediaProcessor(hass, request)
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
        _LOGGER.warning("camera analysis provider call failed: %s", exc)
        raise _ProviderFailure(str(exc)) from exc
    answer = (response or {}).get("response_text")
    return str(answer) if answer else None


async def analyze_camera(
    hass: HomeAssistant, entry_id: str, camera: str, text: str, context: str = ""
) -> str:
    """Run one conversational image analysis through the service pipeline."""
    prompt = (
        _PROMPT_PREFIX
        + f'The image is from the camera "{_camera_name(hass, camera)}". '
        + "Mention this camera by name when you answer. "
        + (f"{context} " if context else "")
        + text
    )
    answer = await run_camera_analysis(hass, entry_id, camera, prompt)
    return answer if answer else _EMPTY_ANSWER


def _default_tts_engine(hass: HomeAssistant) -> str | None:
    """First configured TTS entity when the caller did not pick one."""
    engines = hass.states.async_entity_ids("tts")
    return engines[0] if engines else None


async def async_announce(
    hass: HomeAssistant,
    entry_id: str | None,
    camera: str | None,
    question: str | None,
    tts_entity: str | None = None,
    context: Context | None = None,
) -> None:
    """Analyze a camera and speak the answer through Home Assistant's TTS.

    Backs the llmvision.announce service: automations call it after an
    event and the result is read aloud instead of only landing in logs.
    """
    if not entry_id:
        raise ServiceValidationError(
            "A provider configuration is required to announce."
        )
    if not camera:
        raise ServiceValidationError("A camera entity is required to announce.")
    # Validate the TTS path first: a broken automation must fail fast
    # without spending a provider call or waiting out the analysis.
    engine = tts_entity or _default_tts_engine(hass)
    if not engine:
        raise ServiceValidationError(
            "No text-to-speech engine is available. Configure a TTS engine "
            "or pass tts_entity with this call."
        )
    if not hass.services.has_service("tts", "tts.speak"):
        raise ServiceValidationError(
            "The Home Assistant text-to-speech service is unavailable."
        )
    try:
        answer = await asyncio.wait_for(
            analyze_camera(
                hass, entry_id, camera, question or _ANNOUNCE_QUESTION_DEFAULT
            ),
            timeout=VOICE_TIMEOUT_SECONDS,
        )
    except ServiceValidationError:
        # Camera messages are already user-facing
        raise
    except _ProviderFailure as exc:
        raise ServiceValidationError(_PROVIDER_FAILED) from exc
    except (asyncio.TimeoutError, TimeoutError) as exc:
        raise ServiceValidationError(_TOO_LONG) from exc
    await hass.services.async_call(
        "tts",
        "tts.speak",
        {"entity_id": engine, "message": answer},
        blocking=True,
        context=context,
    )


class LLMVisionConversationAgent(AbstractConversationAgent):
    """Answer questions about camera images with the configured provider."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        # conversation_id -> last successful turn (camera, question, answer)
        self._turns: dict[str, dict[str, str]] = {}
        # timestamps of recent provider calls, for the rate limit
        self._recent_turns: list[float] = []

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
        if not self._take_rate_slot():
            return _result(user_input, _RATE_LIMITED)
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
        return await analyze_camera(
            self.hass, self.entry.entry_id, camera, text, context
        )

    def _take_rate_slot(self) -> bool:
        """Consume one provider-call slot; False when the window is full."""
        now = _monotonic()
        self._recent_turns = [
            t for t in self._recent_turns if now - t < _RATE_WINDOW_SECONDS
        ]
        if len(self._recent_turns) >= _RATE_LIMIT:
            return False
        self._recent_turns.append(now)
        return True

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
        name = _camera_name(self.hass, last_turn["camera"])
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
