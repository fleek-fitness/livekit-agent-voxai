"""A delayed ignore-word acknowledgement that answers a finished agent question is a reply turn.

Reproduces the sequence that leads to dead air: the customer starts "예, 예" while the AI
is still asking a question, the AI finishes normally, and the final transcript arrives afterwards.
Ignore words still never interrupt the AI while it is speaking.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from livekit.agents import Agent, function_tool, llm
from livekit.agents.voice import SpeechHandle
from livekit.agents.voice.agent_activity import (
    DELAYED_INTERRUPTION_CONSUMED_EXTRA_KEY,
    AgentActivity,
)
from livekit.agents.voice.events import ConversationItemAddedEvent, RunContext

from .fake_session import FakeActions, create_session, run_session

pytestmark = pytest.mark.unit

SPEED = 5.0
SESSION_TIMEOUT = 90.0
IGNORE_WORDS = ["네", "예", "안녕하세요"]

# The fake session replays a scripted timeline on the wall clock: the customer's audio and
# transcripts are timed from one origin, while the agent's speech starts and ends whenever its
# fake LLM/TTS pipeline gets scheduled. On a loaded machine that pipeline lags by a variable
# amount, so every scenario below keeps real-time slack (SLACK_REAL, seconds) between the events
# whose order the test depends on, instead of the few tens of milliseconds a quiet machine needs:
#
#   - AI_START ... AI_END   the agent's question is audible (a lag only shifts both later)
#   - the customer's "ack" starts well after AI_START and, depending on the scenario, ends well
#     after AI_END (answer) or before it (echo-like)
#   - the final transcript lands well after AI_END
#
# Times are in scripted seconds (SPEED scripted seconds pass per real second). The pipeline
# lag is absorbed by the slack; the tests then wait for the record they expect rather than for a
# fixed time.
SLACK_REAL = 1.5
SLACK = SLACK_REAL * SPEED
MIN_USER_AUDIO_AFTER_AGENT_END = 0.3 * SPEED  # mirrors _DELAYED_ACK_MIN_USER_SPEECH_AFTER_AGENT_END
QUESTION_DURATION = 14.0
AI_START = 3.3  # the question becomes audible about here (user speech ends at 2.5)
AI_END = AI_START + QUESTION_DURATION
ACK_START = AI_START + SLACK
# real seconds, wider than any scripted gap between the ack's audio end and its final
MAX_ENDPOINTING_DELAY = 10.0
# real seconds to wait for an expected record before the assertion fails
WAIT_TIMEOUT = 45.0


class _Agent(Agent):
    def __init__(self, *, allow_delayed_ack: bool) -> None:
        super().__init__(instructions="You are a helpful assistant.")
        self._allow_delayed_ack = allow_delayed_ack

    def delayed_ack_answer_allowed(self) -> bool:
        return self._allow_delayed_ack


async def _run(
    actions: FakeActions,
    *,
    allow_delayed_ack: bool,
    until: Callable[[_Agent, list[ConversationItemAddedEvent], list[Any]], bool] | None = None,
    settle: float = 1.5,
) -> tuple[_Agent, list[ConversationItemAddedEvent], list[Any]]:
    """Replay `actions`, wait until `until(agent, items, playbacks)` holds, then settle."""
    session = create_session(
        actions,
        speed_factor=SPEED,
        # the consumer's interruption gate: VAD alone never interrupts, words have to
        # (a late final is only timed against the user's audio end while it arrives within
        # endpointing.max_delay, so keep that window wider than the scripted lag)
        turn_handling={
            "interruption": {"min_words": 1},
            "endpointing": {"max_delay": MAX_ENDPOINTING_DELAY},
        },
        extra_kwargs={"interruption_ignore_words": IGNORE_WORDS},
    )
    agent = _Agent(allow_delayed_ack=allow_delayed_ack)
    items: list[ConversationItemAddedEvent] = []
    playbacks: list[Any] = []
    session.on("conversation_item_added", items.append)
    session.output.audio.on("playback_finished", playbacks.append)
    await asyncio.wait_for(
        run_session(
            session,
            agent,
            drain_delay=settle,
            until=(lambda: until(agent, items, playbacks)) if until else None,
            until_timeout=WAIT_TIMEOUT,
        ),
        timeout=SESSION_TIMEOUT,
    )
    return agent, items, playbacks


def _assistant_messages(agent: Agent) -> list[Any]:
    return [
        item for item in agent.chat_ctx.items if item.type == "message" and item.role == "assistant"
    ]


def _question_then_ack(
    *, ack_start: float, ack_end: float, ack_text: str, final_at: float
) -> FakeActions:
    """The AI asks a long question (audible AI_START - AI_END); the customer acks over it.

    The final transcript of the ack arrives at `final_at` (scripted seconds).
    """
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "Are both rooms still vacant?")
    actions.add_llm("Are both rooms still vacant?")
    actions.add_tts(QUESTION_DURATION)
    actions.add_user_speech(ack_start, ack_end, ack_text, stt_delay=final_at - ack_end)
    actions.add_llm("Great, I will register them as they are.")
    actions.add_tts(1.0)
    return actions


def _answered_ack() -> FakeActions:
    """The ack starts over the question, keeps going well past its end; the final follows."""
    ack_end = AI_END + MIN_USER_AUDIO_AFTER_AGENT_END + SLACK
    return _question_then_ack(
        ack_start=ACK_START, ack_end=ack_end, ack_text="예, 예", final_at=ack_end + 0.3
    )


def _echo_like_ack(ack_text: str) -> FakeActions:
    """The ack's audio ends just before the question does; its final lands after the question."""
    return _question_then_ack(
        ack_start=ACK_START, ack_end=AI_END - 1.0, ack_text=ack_text, final_at=AI_END + SLACK
    )


def _has_decision(caplog: pytest.LogCaptureFixture) -> Callable[..., bool]:
    return lambda *_: bool(_decisions(caplog))


def _consumed_user_messages(items: list[ConversationItemAddedEvent]) -> list[Any]:
    return [
        ev.item
        for ev in items
        if ev.item.type == "message"
        and ev.item.role == "user"
        and ev.item.extra.get(DELAYED_INTERRUPTION_CONSUMED_EXTRA_KEY)
    ]


def _has_two_assistant_messages(agent: _Agent, *_: Any) -> bool:
    return len(_assistant_messages(agent)) >= 2


def _decisions(caplog: pytest.LogCaptureFixture) -> list[Any]:
    return [r for r in caplog.records if r.message == "delayed_ack_as_answer"]


async def test_delayed_ack_after_finished_question_is_answered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="livekit.agents")
    # ack starts while the AI still speaks, the AI finishes normally, the customer keeps
    # talking well past the AI's end, and the final arrives afterwards
    agent, _, _ = await _run(
        _answered_ack(),
        allow_delayed_ack=True,
        until=_has_two_assistant_messages,
        settle=0.3,
    )

    assert len(_assistant_messages(agent)) == 2
    assert _assistant_messages(agent)[0].interrupted is False
    (decision,) = _decisions(caplog)
    assert decision.decision is True
    assert not [r for r in caplog.records if r.message.startswith("consuming delayed")]


async def test_delayed_ack_without_opt_in_is_recorded_without_reply(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="livekit.agents")
    agent, items, _ = await _run(
        _answered_ack(),
        allow_delayed_ack=False,
        until=lambda _agent, items, _playbacks: bool(_consumed_user_messages(items)),
    )

    # old behaviour: no reply, and the user message is recorded with the consumed marker
    assert len(_assistant_messages(agent)) == 1
    assert len(_consumed_user_messages(items)) == 1
    assert not _decisions(caplog)  # the agent never opted in: no predicate evaluation at all


async def test_consumed_marker_absent_when_answered() -> None:
    _, items, _ = await _run(
        _answered_ack(),
        allow_delayed_ack=True,
        until=_has_two_assistant_messages,
        settle=0.3,
    )

    ack_messages = [ev.item for ev in items if ev.item.type == "message" and ev.item.role == "user"]
    assert ack_messages
    assert not any(m.extra.get(DELAYED_INTERRUPTION_CONSUMED_EXTRA_KEY) for m in ack_messages)


@pytest.mark.parametrize("ack_text", ["예", "안녕하세요"])
async def test_echo_like_ack_ending_with_agent_speech_is_not_answered(
    ack_text: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="livekit.agents")
    # the customer's utterance (a backchannel or a greeting said over the AI's greeting) ends
    # before the AI does: it must not trigger a second reply
    agent, _, _ = await _run(
        _echo_like_ack(ack_text),
        allow_delayed_ack=True,
        until=_has_decision(caplog),
    )

    assert len(_assistant_messages(agent)) == 1
    (decision,) = _decisions(caplog)
    assert decision.decision is False
    assert decision.reasons == ["user_audio_ended_with_agent"]


async def test_ignore_word_during_agent_speech_does_not_interrupt() -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.5, "Tell me a story.")
    actions.add_llm("Here is a long story for you ... the end.")
    actions.add_tts(QUESTION_DURATION)
    # ack fully inside the AI's playout, with slack on both sides
    actions.add_user_speech(ACK_START, ACK_START + 1.0, "예", stt_delay=0.3)
    agent, _, playbacks = await _run(
        actions,
        allow_delayed_ack=True,
        until=lambda _agent, _items, playbacks: bool(playbacks),
        settle=0.3,
    )

    assert playbacks[-1].interrupted is False
    messages = _assistant_messages(agent)
    assert len(messages) == 1
    assert messages[0].interrupted is False


def _stub_activity(**overrides: Any) -> AgentActivity:
    """An activity in the post-condition state of that timeline (predicate inputs only)."""
    finished_speech = SimpleNamespace(
        done=lambda: True, interrupted=False, _is_silent_tool_turn=lambda: False
    )
    activity = object.__new__(AgentActivity)
    state: dict[str, Any] = {
        "_agent": SimpleNamespace(delayed_ack_answer_allowed=lambda: True),
        "_session": SimpleNamespace(agent_state="listening", user_state="listening"),
        "_delayed_interruption_speech": finished_speech,
        "_last_finished_speech": (finished_speech, 100.0),
        "_last_user_speech_end_time": 101.0,
        "_speech_q": [],
        "_current_speech": None,
        "_background_speeches": set(),
    }
    state.update(overrides)
    for key, value in state.items():
        setattr(activity, key, value)
    return activity


def _info(transcript: str = "예, 예") -> Any:
    return SimpleNamespace(new_transcript=transcript)


def test_predicate_true_for_completed_speech_and_later_user_audio() -> None:
    assert _stub_activity()._delayed_ack_is_answer(_info()) is True


def _interrupted() -> dict[str, Any]:
    speech = SimpleNamespace(done=lambda: True, interrupted=True)
    return {"_delayed_interruption_speech": speech, "_last_finished_speech": (speech, 100.0)}


_NEGATIVE_CASES = {
    "agent_speech_interrupted": _interrupted(),
    "agent_speech_not_finished": {
        "_delayed_interruption_speech": SimpleNamespace(done=lambda: False, interrupted=False)
    },
    "speech_not_tracked": {"_delayed_interruption_speech": None},
    "queued_speech": {"_speech_q": [(0, 0, object())]},
    "current_speech_running": {
        "_current_speech": SimpleNamespace(done=lambda: False, interrupted=False)
    },
    "background_speech": {"_background_speeches": {object()}},
    "agent_thinking": {"_session": SimpleNamespace(agent_state="thinking", user_state="listening")},
    "user_still_speaking": {
        "_session": SimpleNamespace(agent_state="listening", user_state="speaking")
    },
    "user_ended_with_agent": {"_last_user_speech_end_time": 100.2},
    "user_end_unknown": {"_last_user_speech_end_time": None},
    "agent_vetoes": {"_agent": SimpleNamespace(delayed_ack_answer_allowed=lambda: False)},
}


@pytest.mark.parametrize("name", list(_NEGATIVE_CASES))
def test_predicate_false(name: str) -> None:
    assert _stub_activity(**_NEGATIVE_CASES[name])._delayed_ack_is_answer(_info()) is False


@pytest.mark.parametrize(
    ("case", "answered"),
    [
        ("silent", True),
        ("unmarked", False),
        ("spoken", False),
        ("mixed", False),
        ("refused", False),
        ("followup", False),
        ("error", False),
        ("interrupted", False),
        ("pending", False),
        ("no_vad", False),
        ("vetoed", False),
        ("different_call", False),
    ],
)
async def test_ack_overlapping_a_completed_silent_tool_turn(case: str, answered: bool) -> None:
    speech = SpeechHandle.create()
    call = llm.FunctionCall(call_id="call-1", name="yield_tool", arguments="{}")
    output = llm.FunctionCallOutput(
        call_id="other" if case == "different_call" else call.call_id,
        output="refused" if case == "refused" else "",
        is_error=case == "error",
        reply_required=case == "followup",
    )
    if case != "unmarked":
        RunContext(session=MagicMock(), speech_handle=speech, function_call=call).mark_silent_turn()
    speech._item_added([call, output])
    if case == "mixed":
        speech._item_added([llm.FunctionCall(call_id="call-2", name="lookup", arguments="{}")])
    if case == "interrupted":
        speech.interrupt()
    speech._output_started = case == "spoken"
    speech._mark_done()
    activity = _stub_activity(
        _delayed_interruption_speech=speech,
        _last_finished_speech=(speech, 100.0),
        _last_user_speech_end_time=None if case == "no_vad" else 100.1,
        _background_speeches={object()} if case == "pending" else set(),
        _agent=SimpleNamespace(delayed_ack_answer_allowed=lambda: case != "vetoed"),
    )
    assert activity._delayed_ack_is_answer(_info("여보세요?")) is answered


@pytest.mark.parametrize("transcript", ["", "   ", "...", "?"])
def test_predicate_false_for_empty_transcript(transcript: str) -> None:
    assert _stub_activity()._delayed_ack_is_answer(_info(transcript)) is False


def test_predicate_false_when_hook_raises() -> None:
    def boom() -> bool:
        raise RuntimeError("boom")

    activity = _stub_activity(_agent=SimpleNamespace(delayed_ack_answer_allowed=boom))
    assert activity._delayed_ack_is_answer(_info()) is False


def test_predicate_logs_decision_and_reasons(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="livekit.agents")
    _stub_activity(_last_user_speech_end_time=100.2)._delayed_ack_is_answer(_info())
    record = next(r for r in caplog.records if r.message == "delayed_ack_as_answer")
    assert record.decision is False
    assert record.reasons == ["user_audio_ended_with_agent"]
    assert not hasattr(record, "user_input")


def _end_of_speech_activity() -> AgentActivity:
    activity = object.__new__(AgentActivity)
    activity._audio_recognition = None
    activity._session = MagicMock()
    activity._user_silence_event = asyncio.Event()
    activity._stt_eos_received = False
    activity._dynamic_interruption = MagicMock()
    activity._paused_speech = None
    activity._last_user_speech_end_time = None
    return activity


def test_vad_end_of_speech_records_user_audio_end() -> None:
    activity = _end_of_speech_activity()
    vad_event = SimpleNamespace(silence_duration=0.5, inference_duration=0.0)
    before = time.time()
    activity.on_end_of_speech(vad_event)  # type: ignore[arg-type]
    assert activity._last_user_speech_end_time is not None
    assert activity._last_user_speech_end_time <= time.time() - 0.5 + 0.05
    assert activity._last_user_speech_end_time >= before - 0.5 - 0.05


def test_stt_only_end_of_speech_is_not_user_audio_timing() -> None:
    # turn_detection="stt": the end-of-speech event carries only its arrival time
    activity = _end_of_speech_activity()
    activity.on_end_of_speech(None)
    assert activity._last_user_speech_end_time is None

    # and it never erases a VAD end already recorded for the same segment
    activity._last_user_speech_end_time = 123.0
    activity.on_end_of_speech(None)
    assert activity._last_user_speech_end_time == 123.0


@pytest.mark.parametrize("marked", [False, True])
async def test_connection_check_arriving_after_tool_only_reply(
    marked: bool, caplog: pytest.LogCaptureFixture
) -> None:
    class YieldingAgent(_Agent):
        @function_tool()
        async def yield_turn(self, ctx: RunContext) -> None:
            if marked:
                ctx.mark_silent_turn()

    # User audio overlaps the model's first generation; its final arrives after
    # the tool-only turn completes. Both runs differ only in the tool's opt-in.
    actions = FakeActions()
    actions.add_user_speech(0.3, 1.0, "응, 그.")
    actions.add_llm(
        "",
        duration=3.0,
        tool_calls=[llm.FunctionToolCall(name="yield_turn", arguments="{}", call_id="yield-1")],
    )
    actions.add_user_speech(2.5, 3.2, "여보세요?", stt_delay=2.8)
    actions.add_llm("네, 듣고 있어요.")
    actions.add_tts(0.5)
    session = create_session(
        actions,
        extra_kwargs={"interruption_ignore_words": ["여보세요"]},
        turn_handling={"interruption": {"min_words": 1}, "endpointing": {"max_delay": 6.0}},
    )
    agent = YieldingAgent(allow_delayed_ack=True)
    caplog.set_level(logging.INFO, logger="livekit.agents")
    await run_session(session, agent, drain_delay=0.3, until=lambda: bool(_decisions(caplog)))
    (decision,) = _decisions(caplog)
    assert decision.decision is marked
    assert decision.reasons == [
        "answer_after_silent_tool_turn" if marked else "user_audio_ended_with_agent"
    ]
    checks = [
        item
        for item in agent.chat_ctx.items
        if isinstance(item, llm.ChatMessage) and item.text_content == "여보세요?"
    ]
    assert len(checks) == 1
    assert bool(checks[0].extra.get(DELAYED_INTERRUPTION_CONSUMED_EXTRA_KEY)) is not marked
    assert [m.text_content for m in _assistant_messages(agent)] == (
        ["네, 듣고 있어요."] if marked else []
    )


@pytest.mark.parametrize("last_chunk", ["", "hello"])
async def test_empty_transcript_chunk_does_not_start_output(last_chunk: str) -> None:
    from livekit.agents.voice.generation import perform_text_forwarding

    async def chunks():
        yield ""
        yield last_chunk

    task, out = perform_text_forwarding(text_output=None, source=chunks())
    await task
    assert out.first_text_fut.done() == bool(last_chunk)
    assert out.text == last_chunk
