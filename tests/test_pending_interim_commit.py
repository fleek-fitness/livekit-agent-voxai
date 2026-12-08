"""A turn must not be committed while later speech of it is still only an interim transcript.

The user pauses and goes on: the first part is already final and has a preemptive generation, the
second part has only interims when VAD reports the end of speech. Each case drives VAD and STT
events into a real AgentSession, so the commit, the preemptive generation and its tool call are the
real ones.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest

from livekit.agents import Agent, AgentSession, function_tool, vad
from livekit.agents.llm import FunctionToolCall
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType
from livekit.agents.voice.audio_recognition import _EndOfTurnInfo
from livekit.agents.voice.events import PreemptiveGenerationOutcomeEvent

from .fake_llm import FakeLLM, FakeLLMResponse

pytestmark = pytest.mark.unit

FIRST = "I was wondering"
SECOND = "what time is it"
BOTH = f"{FIRST} {SECOND}"


class _Agent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="help the caller")
        self.skipped = 0

    @function_tool
    async def skip_turn(self) -> None:
        """Say nothing and wait for the user."""
        self.skipped += 1


class _Call:
    def __init__(self, session: AgentSession[None], agent: _Agent) -> None:
        self.session = session
        self.agent = agent
        activity = session._activity
        assert activity is not None and activity._audio_recognition is not None
        self.recognition = activity._audio_recognition
        # events are injected below; this only marks the session as transcribing
        self.recognition._stt = object()  # type: ignore[assignment]

        self.commits: list[tuple[str, float]] = []
        self.late_finals: list[str] = []
        end_of_turn, late_final = activity.on_end_of_turn, activity.on_late_final

        def _on_end_of_turn(info: _EndOfTurnInfo) -> bool:
            self.commits.append((info.new_transcript, time.monotonic()))
            return end_of_turn(info)

        def _on_late_final(ev: SpeechEvent, **kwargs: Any) -> None:
            self.late_finals.append(ev.alternatives[0].text)
            late_final(ev, **kwargs)

        activity.on_end_of_turn = _on_end_of_turn  # type: ignore[method-assign]
        activity.on_late_final = _on_late_final  # type: ignore[method-assign]

        self.speech_started_at = 0.0
        self.speech_ended_at = 0.0

    @property
    def texts(self) -> list[str]:
        return [text for text, _ in self.commits]

    async def _vad(self, type: vad.VADEventType) -> None:
        await self.recognition._on_vad_event(
            vad.VADEvent(
                type=type,
                samples_index=0,
                timestamp=time.time(),
                speech_duration=0.0,
                silence_duration=0.0,
            )
        )

    async def start_speech(self) -> None:
        self.speech_started_at = time.time()
        await self._vad(vad.VADEventType.START_OF_SPEECH)

    async def end_speech(self) -> float:
        await asyncio.sleep(0.02)
        self.speech_ended_at = time.time()
        ended = time.monotonic()
        await self._vad(vad.VADEventType.END_OF_SPEECH)
        return ended

    async def interim(self, text: str) -> None:
        await self.recognition._on_stt_event(
            SpeechEvent(
                type=SpeechEventType.INTERIM_TRANSCRIPT,
                alternatives=[SpeechData(language="en", text=text)],
            )
        )

    async def secondary_preflight(self, text: str) -> None:
        """A guess from a second recognizer: the words since the primary's last final."""
        await self.recognition._on_stt_event(
            SpeechEvent(
                type=SpeechEventType.PREFLIGHT_TRANSCRIPT,
                alternatives=[
                    SpeechData(
                        language="en",
                        text=text,
                        confidence=1.0,
                        metadata={"preflight_unconfirmed": True, "source": "shadow_endpoint"},
                    )
                ],
            )
        )

    async def final(self, text: str, span: tuple[float, float]) -> None:
        await self.recognition._on_stt_event(
            SpeechEvent(
                type=SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[SpeechData(language="en", text=text)],
                transcript_span=span,
            )
        )

    async def pause_and_go_on(self) -> float:
        """First part, a pause, then the second part with interims only.

        Returns when VAD reported the end of the second part.
        """
        await self.start_speech()
        first_start = self.speech_started_at
        await self.end_speech()
        first_span = (first_start, self.speech_ended_at)
        await asyncio.sleep(0.02)
        await self.start_speech()
        await self.final(FIRST, first_span)
        await self.interim("what")
        await self.interim("what time")
        # the preemptive generation for the first part completes
        await asyncio.sleep(0.15)
        return await self.end_speech()

    async def second_final(self) -> None:
        await self.final(SECOND, (self.speech_started_at, self.speech_ended_at))


class _TurnDetector:
    model = "fake"
    provider = "fake"

    def __init__(self) -> None:
        self.delay = 0.0

    async def supports_language(self, language: object) -> bool:
        return True

    async def unlikely_threshold(self, language: object) -> float:
        return 0.5

    async def predict_end_of_turn(self, chat_ctx: object) -> float:
        await asyncio.sleep(self.delay)
        return 1.0


@asynccontextmanager
async def _call(
    *, turn_detection: Any = "vad", endpointing_delay: float = 0.05, **session_options: Any
) -> AsyncIterator[_Call]:
    llm = FakeLLM(
        fake_responses=[
            FakeLLMResponse(
                input=FIRST,
                content="",
                ttft=0.01,
                duration=0.02,
                tool_calls=[FunctionToolCall(name="skip_turn", arguments="{}", call_id="skip")],
            ),
            FakeLLMResponse(input=BOTH, content="It is noon.", ttft=0.01, duration=0.02),
            FakeLLMResponse(input=SECOND, content="It is noon.", ttft=0.01, duration=0.02),
        ]
    )
    session: AgentSession[None] = AgentSession(
        llm=llm,
        turn_handling={
            "turn_detection": turn_detection,
            "endpointing": {"min_delay": endpointing_delay, "max_delay": endpointing_delay},
        },
        **session_options,
    )
    agent = _Agent()
    await session.start(agent=agent)
    try:
        yield _Call(session, agent)
    finally:
        await session.aclose()


def _replies(call: _Call) -> list[str]:
    return [
        item.text_content or ""
        for item in call.session.history.items
        if item.type == "message" and item.role == "assistant"
    ]


@pytest.mark.parametrize("final_after", [0.1, 0.22])
async def test_second_part_still_interim_at_end_of_speech_is_answered_once(
    final_after: float,
) -> None:
    async with _call() as call:
        await call.pause_and_go_on()
        await asyncio.sleep(final_after)
        await call.second_final()
        await asyncio.sleep(0.5)

        assert call.texts == [BOTH]
        assert call.late_finals == []
        # the tool call prepared from the first part alone never ran
        assert call.agent.skipped == 0
        assert _replies(call) == ["It is noon."]


async def test_without_a_pending_interim_the_turn_is_not_held() -> None:
    async with _call() as call:
        await call.start_speech()
        await call.interim("I was")
        await call.interim("I was wandering")
        await call.interim(FIRST)
        await call.final(FIRST, (call.speech_started_at, time.time()))
        ended = await call.end_speech()
        await asyncio.sleep(0.3)

        assert call.texts == [FIRST]
        assert call.commits[0][1] - ended < 0.25
        # the first part alone is the whole turn, so its tool call runs
        assert call.agent.skipped == 1


async def test_a_stale_interim_is_not_waited_for() -> None:
    async with _call() as call:
        await call.start_speech()
        await call.final(FIRST, (call.speech_started_at, time.time()))
        await call.interim("what")
        await asyncio.sleep(1.1)
        ended = await call.end_speech()
        await asyncio.sleep(0.6)

        assert call.texts == [FIRST]
        assert call.commits[0][1] - ended < 0.25


async def test_an_interim_replayed_after_being_held_back_keeps_its_age() -> None:
    async with _call() as call:
        await call.start_speech()
        first_span = (call.speech_started_at, time.time())
        await call.end_speech()
        # both transcripts arrive while they are held back during agent speech
        call.recognition._transcript_gate_active = True
        await call.final(FIRST, first_span)
        await call.interim("what")
        await asyncio.sleep(1.1)
        released = time.monotonic()
        call.recognition._flush_held_transcripts()
        await asyncio.sleep(0.8)

        assert call.texts == [FIRST]
        assert call.commits[0][1] - released < 0.25


async def test_interim_without_a_final_commits_once_after_the_hold() -> None:
    async with _call() as call:
        ended = await call.pause_and_go_on()
        await asyncio.sleep(0.15)
        assert call.commits == []
        await asyncio.sleep(0.6)

        assert call.texts == [FIRST]
        assert 0.3 <= call.commits[0][1] - ended < 0.55
        assert call.agent.skipped == 1


async def test_final_after_the_hold_is_answered_without_a_second_turn() -> None:
    async with _call() as call:
        await call.pause_and_go_on()
        await asyncio.sleep(0.65)
        await call.second_final()
        await asyncio.sleep(0.5)

        assert call.texts == [FIRST]
        assert call.late_finals == []
        # the reply to the first part was a silent skip: the rest is answered once
        assert call.agent.skipped == 1
        assert _replies(call) == ["It is noon."]
        users = [m.text_content for m in call.session.history.messages() if m.role == "user"]
        assert users == [FIRST, SECOND]


async def test_a_filler_after_the_hold_is_only_recorded() -> None:
    async with _call() as call:
        await call.pause_and_go_on()
        await asyncio.sleep(0.65)
        await call.final("음...", (call.speech_started_at, call.speech_ended_at))
        await asyncio.sleep(0.5)

        assert call.texts == [FIRST]
        assert call.late_finals == ["음..."]
        assert _replies(call) == []


async def test_rescheduled_end_of_turn_keeps_the_first_deadline() -> None:
    async with _call() as call:
        ended = await call.pause_and_go_on()
        await asyncio.sleep(0.1)
        # both paths ask for the end of the turn again while it is held
        chat_ctx = call.session.history
        call.recognition._run_eou_detection(chat_ctx, trigger="stt")
        call.recognition._run_eou_detection(chat_ctx, trigger="vad")
        await asyncio.sleep(0.1)
        call.recognition._run_eou_detection(chat_ctx, trigger="stt")
        await asyncio.sleep(0.5)

        assert call.texts == [FIRST]
        assert 0.3 <= call.commits[0][1] - ended < 0.5
        assert call.agent.skipped == 1


async def test_a_later_stt_end_of_speech_does_not_move_the_deadline() -> None:
    async with _call(endpointing_delay=0.3) as call:
        # the session has no STT instance to select this mode with
        call.recognition._turn_detection_mode = "stt"
        call.recognition._vad_base_turn_detection = False

        async def _stt(type: SpeechEventType, **kwargs: Any) -> None:
            await call.recognition._on_stt_event(SpeechEvent(type=type, **kwargs))

        await _stt(SpeechEventType.START_OF_SPEECH)
        await call.final(FIRST, (time.time() - 0.1, time.time()))
        await call.interim("what")
        spoken = time.monotonic()
        await _stt(SpeechEventType.END_OF_SPEECH, speech_end_time=time.time())
        # held from 0.3s to 0.6s; shortly before that the provider moves the end of speech
        await asyncio.sleep(0.5)
        assert call.commits == []
        await _stt(SpeechEventType.END_OF_SPEECH, speech_end_time=time.time())
        await asyncio.sleep(0.6)

        assert call.texts == [FIRST]
        assert 0.55 <= call.commits[0][1] - spoken < 0.75


async def test_a_slow_turn_detector_does_not_move_the_deadline() -> None:
    detector = _TurnDetector()
    async with _call(turn_detection=detector) as call:
        ended = await call.pause_and_go_on()
        await asyncio.sleep(0.1)
        detector.delay = 2.0
        call.recognition._run_eou_detection(call.session.history, trigger="stt")
        await asyncio.sleep(0.6)

        assert call.texts == [FIRST]
        assert 0.3 <= call.commits[0][1] - ended < 0.55


async def test_a_new_interim_after_the_final_does_not_extend_the_hold() -> None:
    # a long hold keeps the checks below far from the deadline on a loaded machine
    async with _call(pending_interim_hold=1.0) as call:
        await call.pause_and_go_on()
        await asyncio.sleep(0.3)
        deadline = call.recognition._pending_interim_deadline
        assert deadline is not None
        # a final and, before the rescheduled task runs, another interim
        await call.second_final()
        await call.interim("please")
        await asyncio.sleep(0.2)

        assert call.commits == []
        assert call.recognition._pending_interim_deadline == deadline
        await asyncio.sleep(1.0)

        assert call.texts == [BOTH]
        assert call.commits[0][1] < deadline + 0.2
        assert call.agent.skipped == 0


async def test_new_speech_during_the_hold_cancels_it() -> None:
    async with _call() as call:
        await call.pause_and_go_on()
        second_span = (call.speech_started_at, call.speech_ended_at)
        await asyncio.sleep(0.15)
        await call.start_speech()
        await asyncio.sleep(0.6)
        assert call.commits == []

        # the next end of speech gets a hold of its own
        await call.interim("what time is")
        ended = await call.end_speech()
        await asyncio.sleep(0.15)
        assert call.commits == []
        await call.final(SECOND, second_span)
        await asyncio.sleep(0.5)

        assert call.texts == [BOTH]
        assert call.commits[0][1] - ended < 0.3
        assert call.agent.skipped == 0
        assert _replies(call) == ["It is noon."]


async def test_a_secondary_preflight_alone_does_not_hold_the_turn() -> None:
    async with _call(pending_interim_hold=10.0) as call:
        await call.start_speech()
        await call.final(FIRST, (call.speech_started_at, time.time()))
        await call.secondary_preflight(SECOND)
        ended = await call.end_speech()
        await asyncio.sleep(0.3)

        assert call.texts == [FIRST]
        assert call.commits[0][1] - ended < 0.25


async def test_secondary_preflight_during_the_hold_is_reused_by_the_commit() -> None:
    async with _call() as call:
        outcomes: list[PreemptiveGenerationOutcomeEvent] = []
        call.session.on("preemptive_generation_outcome", outcomes.append)
        await call.pause_and_go_on()
        await asyncio.sleep(0.1)
        await call.secondary_preflight(SECOND)
        assert call.commits == []
        activity = call.session._activity
        assert activity is not None and activity._preemptive_generation is not None
        candidate = activity._preemptive_generation
        assert candidate.info.new_transcript == BOTH
        await asyncio.sleep(0.05)
        await call.second_final()
        await asyncio.sleep(0.5)

        assert call.texts == [BOTH]
        reused = [(o.speech_id, o.trigger_source) for o in outcomes if o.outcome == "reused"]
        assert reused == [(candidate.speech_handle.id, "preflight")]
        assert call.agent.skipped == 0
        assert _replies(call) == ["It is noon."]


async def test_secondary_preflight_after_the_hold_does_not_commit_again() -> None:
    async with _call() as call:
        await call.pause_and_go_on()
        await asyncio.sleep(0.5)
        assert call.texts == [FIRST]
        await call.secondary_preflight(SECOND)
        await asyncio.sleep(0.5)

        assert call.texts == [FIRST]
        assert call.agent.skipped == 1
        assert _replies(call) == []


async def test_zero_disables_the_hold() -> None:
    async with _call(pending_interim_hold=0) as call:
        ended = await call.pause_and_go_on()
        await asyncio.sleep(0.3)

        assert call.texts == [FIRST]
        assert call.commits[0][1] - ended < 0.25


async def test_closing_during_the_hold_commits_without_waiting() -> None:
    async with _call(pending_interim_hold=10.0) as call:
        await call.pause_and_go_on()
        await asyncio.sleep(0.2)
        assert call.commits == []
        async with asyncio.timeout(3):
            await call.session.aclose()

        # closing takes the interim into the turn itself, as it did before
        assert call.texts == [f"{FIRST} what time"]
