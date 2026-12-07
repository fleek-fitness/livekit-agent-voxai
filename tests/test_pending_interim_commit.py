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


@asynccontextmanager
async def _call(**session_options: Any) -> AsyncIterator[_Call]:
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
        ]
    )
    session: AgentSession[None] = AgentSession(
        llm=llm,
        turn_handling={
            "turn_detection": "vad",
            "endpointing": {"min_delay": 0.05, "max_delay": 0.05},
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


@pytest.mark.parametrize("final_after", [0.1, 0.4])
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
