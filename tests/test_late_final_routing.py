"""Routing of a final that reaches AudioRecognition after its turn, and the record queue.

AudioRecognition decides from spans and onsets alone whether a final belongs to an already
committed turn; the RecordGate keeps the stored order while such a turn is open. Both are driven
directly here with the exact event orders the provider shapes produce.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from livekit.agents import Agent
from livekit.agents.llm import ChatContext, ChatMessage
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType
from livekit.agents.voice.agent_activity import LATE_FINAL_EXTRA_KEY, AgentActivity
from livekit.agents.voice.audio_recognition import AudioRecognition, _ConfirmedTurn
from livekit.agents.voice.io import PlaybackFinishedEvent
from livekit.agents.voice.record_gate import RecordGate
from livekit.agents.voice.transcription.synchronizer import _SyncedAudioOutput

from .fake_llm import FakeLLM
from .fake_session import FakeActions, create_session, run_session
from .fake_stt import FakeFinal
from .test_held_segment_turn_owner import _recognition

pytestmark = pytest.mark.unit


def _final(text: str, *, span: Any = None, onset: float | None = None) -> SpeechEvent:
    kwargs: dict[str, Any] = {} if span == "not_given" else {"transcript_span": span}
    return SpeechEvent(
        type=SpeechEventType.FINAL_TRANSCRIPT,
        alternatives=[SpeechData(language="ko", text=text)],
        finalize_onset=onset,
        **kwargs,
    )


def _with_turn(ar: AudioRecognition) -> AudioRecognition:
    ar._confirmed_turns = {5: _ConfirmedTurn(5, [(100.0, 101.0), (101.4, 102.0)], 102.0)}
    ar._completed_vad_bursts = deque([(130.0, 131.0)])
    ar._active_vad_speech_started_at = None
    ar._last_confirmed_end = 102.0
    return ar


async def _send(ar: AudioRecognition, ev: SpeechEvent) -> tuple[list[Any], int]:
    await ar._on_stt_event(ev)
    late = [(c.kwargs["turn_id"], c.kwargs["span"]) for c in ar._hooks.on_late_final.call_args_list]
    return late, ar._process_stt_event.call_count


async def test_span_inside_a_turn_segment_is_that_turns_late_final() -> None:
    ar = _with_turn(_recognition(aligned=False))
    late, normal = await _send(ar, _final("없습니다", span=(100.5, 100.9)))
    assert late == [(5, (100.5, 101.0))]
    assert normal == 0


async def test_span_over_the_gap_between_segments_is_not_that_turns() -> None:
    ar = _with_turn(_recognition(aligned=False))
    late, normal = await _send(ar, _final("음", span=(101.1, 101.3)))
    # not the turn's audio, but it ended before everything the pending turn has seen:
    # recorded as its own message where it arrives, never joined to the pending turn
    assert late == [(None, (101.1, 101.3))]
    assert normal == 0


async def test_onset_without_span_takes_the_segment_of_the_turn() -> None:
    ar = _with_turn(_recognition(aligned=False))
    late, normal = await _send(ar, _final("없습니다", span=None, onset=101.4))
    assert late == [(5, (101.4, 102.0))]
    assert normal == 0


async def test_no_span_and_no_onset_keeps_the_normal_path() -> None:
    ar = _with_turn(_recognition(aligned=False))
    late, normal = await _send(ar, _final("없습니다", span=None))
    assert late == []
    assert normal == 1


async def test_unknown_onset_keeps_the_normal_path() -> None:
    ar = _with_turn(_recognition(aligned=False))
    late, normal = await _send(ar, _final("없습니다", span=None, onset=555.0))
    assert late == []
    assert normal == 1


async def test_provider_without_spans_keeps_the_normal_path() -> None:
    ar = _with_turn(_recognition(aligned=False))
    late, normal = await _send(ar, _final("없습니다", span="not_given"))
    assert late == []
    assert normal == 1


async def test_final_of_the_open_segment_is_not_late() -> None:
    ar = _with_turn(_recognition(aligned=False))
    ar._active_vad_speech_started_at = 129.0
    late, normal = await _send(ar, _final("네", span=(129.4, 129.9)))
    assert late == []
    assert normal == 1


async def test_final_of_the_pending_turn_is_not_late() -> None:
    ar = _with_turn(_recognition(aligned=False))
    late, normal = await _send(ar, _final("네", span=(130.2, 130.8)))
    assert late == []
    assert normal == 1


async def test_record_gone_but_earlier_than_the_pending_turn_is_recorded_alone() -> None:
    ar = _with_turn(_recognition(aligned=False))
    ar._confirmed_turns = {}
    late, normal = await _send(ar, _final("없습니다", span=(100.5, 100.9)))
    assert late == [(None, (100.5, 100.9))]
    assert normal == 0


async def test_watermark_closes_turns_and_a_closed_turn_is_forgotten() -> None:
    ar = _with_turn(_recognition(aligned=False))
    await ar._on_stt_event(SpeechEvent(type=SpeechEventType.FINALIZED_UNTIL, speech_end_time=101.5))
    assert ar._confirmed_turns == {5: ar._confirmed_turns[5]}  # audio up to 102.0 still open
    await ar._on_stt_event(SpeechEvent(type=SpeechEventType.FINALIZED_UNTIL, speech_end_time=102.0))
    assert ar._confirmed_turns == {}
    ar._hooks.on_turn_released.assert_called_once_with(5)
    # a closed turn takes no late final
    late, normal = await _send(ar, _final("없습니다", span=(100.5, 100.9)))
    assert late == [(None, (100.5, 100.9))]


async def test_turn_committed_after_the_watermark_is_never_held() -> None:
    ar = _recognition(aligned=False)
    ar._stt_watermark = 200.0
    info = SimpleNamespace(turn_id=9, normal_turn=True, transcript_span=(150.0, 151.0))
    ar._record_confirmed_turn(info, [(150.0, 151.0)], [(150.2, 150.9)])  # type: ignore[arg-type]
    assert not ar._confirmed_turns
    ar._hooks.on_turn_released.assert_called_once_with(9)


async def test_backchannel_turn_and_unsupported_provider_are_not_recorded() -> None:
    ar = _recognition(aligned=False)
    ar._record_confirmed_turn(
        SimpleNamespace(turn_id=1, normal_turn=False, transcript_span=(1.0, 2.0)),  # type: ignore[arg-type]
        [(1.0, 2.0)],
        [],
    )
    from livekit.agents import NOT_GIVEN

    ar._record_confirmed_turn(
        SimpleNamespace(turn_id=2, normal_turn=True, transcript_span=NOT_GIVEN),  # type: ignore[arg-type]
        [(1.0, 2.0)],
        [],
    )
    assert not ar._confirmed_turns


async def test_empty_signal_never_erases_a_segment_that_has_text() -> None:
    ar = _recognition(aligned=False)
    ar._completed_vad_bursts = deque([(10.0, 11.0)])
    ar._turn_final_spans = [(10.2, 10.9)]
    await ar._on_stt_event(
        SpeechEvent(type=SpeechEventType.VAD_FINALIZE_EMPTY, finalize_onset=10.0)
    )
    assert list(ar._completed_vad_bursts) == [(10.0, 11.0)]


async def test_empty_signal_closes_only_the_named_segment() -> None:
    ar = _recognition(aligned=False)
    ar._completed_vad_bursts = deque([(10.0, 10.3), (12.0, 13.0)])
    await ar._on_stt_event(
        SpeechEvent(type=SpeechEventType.VAD_FINALIZE_EMPTY, finalize_onset=10.0)
    )
    assert list(ar._completed_vad_bursts) == [(12.0, 13.0)]
    await ar._on_stt_event(
        SpeechEvent(type=SpeechEventType.VAD_FINALIZE_EMPTY, finalize_onset=99.0)
    )
    assert list(ar._completed_vad_bursts) == [(12.0, 13.0)]


async def test_a_span_proves_earlier_textless_segments_empty() -> None:
    ar = _recognition(aligned=False)
    ar._completed_vad_bursts = deque([(1.0, 1.3), (5.0, 6.0), (8.0, 9.0)])
    ar._turn_final_spans = [(5.1, 5.8)]
    ar._close_empty_bursts_before((8.2, 8.9))
    # the first segment had no text; the second kept its own; the third is this final's
    assert list(ar._completed_vad_bursts) == [(5.0, 6.0), (8.0, 9.0)]


def test_onset_names_a_segment_only_when_it_is_unique() -> None:
    ar = _recognition(aligned=False)
    ar._completed_vad_bursts = deque([(10.0, 11.0), (12.0, 13.0)])
    assert ar._resolve_final_span(_final("a", span=None, onset=12.0)) == (12.0, 13.0)
    assert ar._resolve_final_span(_final("a", span=None, onset=7.0)) is None
    ar._completed_vad_bursts = deque([(10.0, 11.0), (10.0, 12.0)])
    assert ar._resolve_final_span(_final("a", span=None, onset=10.0)) is None
    # a span the provider gave is never replaced
    assert ar._resolve_final_span(_final("a", span=(1.0, 2.0), onset=10.0)) == (1.0, 2.0)


# --- the record queue -------------------------------------------------------------------------


def _gate() -> tuple[RecordGate, list[str], Any]:
    out: list[str] = []
    gate = RecordGate(lambda name, arg: out.append(arg.item))

    def event(label: str, bound_to: int | None = None) -> Any:
        ev = SimpleNamespace(item=label)
        return ev

    return gate, out, event


async def test_late_final_is_recorded_after_its_turn_and_before_the_reply() -> None:
    gate, out, event = _gate()
    gate.open_turn(1)
    message = SimpleNamespace()
    gate.bind_message(1, message)
    # the turn's message, then the reply to it, arrive in order
    gate.push("conversation_item_added", SimpleNamespace(item=message))
    out_len_after_message = len(out)
    gate.push("conversation_item_added", event("reply"))
    assert out_len_after_message == 1  # the turn's own message is never held
    assert out[1:] == []  # the reply waits behind the open turn
    gate.insert_late(1, "conversation_item_added", event("late"))
    assert out[1:] == ["late"]
    gate.release_turn(1)
    assert out[1:] == ["late", "reply"]


async def test_other_records_keep_their_relative_order_behind_an_open_turn() -> None:
    gate, out, event = _gate()
    gate.open_turn(1)
    message = SimpleNamespace()
    gate.bind_message(1, message)
    gate.push("conversation_item_added", SimpleNamespace(item=message))
    for label in ("reply", "tool call", "tool output", "next question"):
        gate.push("conversation_item_added", event(label))
    gate.release_turn(1)
    assert out[1:] == ["reply", "tool call", "tool output", "next question"]


async def test_two_open_turns_release_in_turn_order() -> None:
    gate, out, event = _gate()
    m1, m2 = SimpleNamespace(), SimpleNamespace()
    gate.open_turn(1)
    gate.bind_message(1, m1)
    gate.open_turn(2)
    gate.bind_message(2, m2)
    gate.push("conversation_item_added", SimpleNamespace(item=m1))
    gate.push("conversation_item_added", event("reply 1"))
    gate.push("conversation_item_added", SimpleNamespace(item=m2))
    gate.push("conversation_item_added", event("reply 2"))
    gate.insert_late(2, "conversation_item_added", event("late 2"))
    gate.insert_late(1, "conversation_item_added", event("late 1"))
    assert out == [m1, "late 1"]
    gate.release_turn(2)  # the newer turn closing first changes nothing for the older one
    assert out == [m1, "late 1"]
    gate.release_turn(1)
    assert out == [m1, "late 1", "reply 1", m2, "late 2", "reply 2"]


async def test_close_flushes_everything_once_and_a_late_record_after_release_is_emitted_now() -> (
    None
):
    gate, out, event = _gate()
    gate.open_turn(1)
    message = SimpleNamespace()
    gate.bind_message(1, message)
    gate.push("conversation_item_added", SimpleNamespace(item=message))
    gate.push("conversation_item_added", event("reply"))
    gate.release_all()
    assert out == [message, "reply"]
    gate.insert_late(1, "conversation_item_added", event("very late"))
    assert out == [message, "reply", "very late"]
    gate.release_all()
    assert out == [message, "reply", "very late"]


async def test_late_final_before_the_turn_message_follows_it() -> None:
    gate, out, event = _gate()
    gate.open_turn(1)
    message = SimpleNamespace()
    gate.bind_message(1, message)
    gate.insert_late(1, "conversation_item_added", event("late"))
    assert out == []
    gate.push("conversation_item_added", SimpleNamespace(item=message))
    gate.push("conversation_item_added", event("reply"))
    gate.release_turn(1)
    assert out == [message, "late", "reply"]


async def test_late_final_is_consumed_even_when_its_record_was_dropped_and_vad_is_close() -> None:
    ar = _recognition(aligned=False)
    ar._last_confirmed_end = 102.0
    ar._completed_vad_bursts = deque([(102.05, 103.0)])
    late, normal = await _send(ar, _final("없습니다", span=(101.5, 101.95)))
    assert late == [(None, (101.5, 101.95))]
    assert normal == 0


async def test_without_a_committed_turn_nothing_is_late() -> None:
    # the first utterance whose VAD segment is missing must still get its reply
    ar = _recognition(aligned=False)
    ar._completed_vad_bursts = deque([(130.0, 131.0)])
    late, normal = await _send(ar, _final("여보세요", span=(100.0, 100.8)))
    assert late == []
    assert normal == 1


async def test_a_final_after_the_last_committed_turn_is_the_pending_turns() -> None:
    ar = _with_turn(_recognition(aligned=False))
    ar._confirmed_turns = {}
    late, normal = await _send(ar, _final("네", span=(102.5, 102.9)))
    assert late == []
    assert normal == 1


async def test_empty_segment_clears_the_clock_it_set_through_an_inference_event() -> None:
    ar = _recognition(aligned=False)
    ar._completed_vad_bursts = deque([(10.0, 10.3), (12.0, 13.0)])
    ar._speech_start_time = 10.07  # set by INFERENCE_DONE, not equal to the SOS time
    ar._speech_clock_burst = 10.0
    ar._retire_empty_vad_burst(10.0)
    assert ar._speech_start_time == 12.0


@pytest.mark.parametrize("first", [1.0, 2.0])
async def test_overlap_flag_stays_up_until_every_waiting_segment_is_gone(first: float) -> None:
    ar = _recognition(aligned=False)
    ar._completed_vad_bursts = deque([(1.0, 1.3), (2.0, 3.0)])
    ar._agent_overlap_segment_unfinalized = True
    ar._overlap_unfinalized_bursts = frozenset({1.0, 2.0})
    ar._retire_empty_vad_burst(first)
    assert ar._agent_overlap_segment_unfinalized is True
    ar._retire_empty_vad_burst(3.0 - first)
    assert ar._agent_overlap_segment_unfinalized is False


async def test_a_final_clears_the_overlap_flag_and_its_segments() -> None:
    ar = _recognition(aligned=False)
    ar._agent_overlap_segment_unfinalized = True
    ar._overlap_unfinalized_bursts = frozenset({1.0})
    ar._agent_overlap_segment_unfinalized = False
    assert ar._overlap_unfinalized_bursts == frozenset()


async def test_provider_without_spans_never_runs_the_span_corrections() -> None:
    ar = _recognition(aligned=False)
    ar._process_stt_event = AudioRecognition._process_stt_event.__get__(ar)  # type: ignore[method-assign]
    ar._session.options.turn_handling = {"user_turn_limit": {}}
    ar._anchor_turn_to_first_final = MagicMock()  # type: ignore[method-assign]
    ar._close_empty_bursts_before = MagicMock()  # type: ignore[method-assign]
    ar._completed_vad_bursts = deque([(1.0, 1.3), (5.0, 6.0)])
    ar._user_turn_start = 1.0
    await ar._on_stt_event(_final("네", span="not_given"))
    ar._anchor_turn_to_first_final.assert_not_called()
    ar._close_empty_bursts_before.assert_not_called()


# --- the record queue: the turn's own message is added by a task ------------------------------


async def test_late_final_waits_for_a_message_that_is_not_there_yet_after_release() -> None:
    gate, out, event = _gate()
    gate.open_turn(1)
    message = SimpleNamespace()
    gate.bind_message(1, message)
    gate.insert_late(1, "conversation_item_added", event("second"))
    gate.release_turn(1)  # the watermark closed the turn before the first message was added
    assert out == []
    gate.push("conversation_item_added", SimpleNamespace(item=message))
    gate.push("conversation_item_added", event("reply"))
    assert out == [message, "second", "reply"]


async def test_session_end_emits_a_late_final_whose_message_never_came_once() -> None:
    gate, out, event = _gate()
    gate.open_turn(1)
    gate.bind_message(1, SimpleNamespace())
    gate.insert_late(1, "conversation_item_added", event("second"))
    gate.release_all()
    gate.release_all()
    assert out == ["second"]


async def test_session_end_orders_first_then_second_once() -> None:
    gate, out, event = _gate()
    gate.open_turn(1)
    message = SimpleNamespace()
    gate.bind_message(1, message)
    gate.insert_late(1, "conversation_item_added", event("second"))
    gate.push("conversation_item_added", SimpleNamespace(item=message))
    gate.release_all()
    assert out == [message, "second"]


async def test_the_session_emit_path_hands_the_waiting_first_message_to_the_gate() -> None:
    gate, out, event = _gate()
    gate.open_turn(1)
    message = SimpleNamespace()
    gate.bind_message(1, message)
    gate.insert_late(1, "conversation_item_added", event("second"))
    gate.release_turn(1)  # closed by the watermark before the first message exists

    def emit(name: str, arg: Any) -> None:  # what AgentSession.emit does
        if gate.active:
            gate.push(name, arg)
        else:
            out.append(arg.item)

    emit("conversation_item_added", SimpleNamespace(item=message))
    emit("conversation_item_added", event("reply"))
    assert out == [message, "second", "reply"]  # in order, before the session ends
    gate.release_all()
    assert out == [message, "second", "reply"]


# --- the end of a message stretches to the end of its VAD segment -------------------------------


def test_end_stretches_to_the_one_overlapping_segment() -> None:
    from livekit.agents.voice.audio_recognition import _extend_span_end

    assert _extend_span_end((10.0, 12.0), [(9.9, 12.6)]) == (10.0, 12.6)


def test_end_never_stretches_past_one_second_or_shrinks() -> None:
    from livekit.agents.voice.audio_recognition import _extend_span_end

    assert _extend_span_end((10.0, 12.0), [(9.9, 13.5)]) == (10.0, 12.0)  # trailing noise
    assert _extend_span_end((10.0, 12.0), [(9.9, 12.0)]) == (10.0, 12.0)
    assert _extend_span_end((10.0, 12.0), [(9.9, 11.5)]) == (10.0, 12.0)  # never shrinks
    assert _extend_span_end((10.0, 12.0), [(9.9, 13.0)]) == (10.0, 13.0)  # exactly 1.0 allowed


def test_end_is_kept_with_zero_or_several_overlapping_segments() -> None:
    from livekit.agents.voice.audio_recognition import _extend_span_end

    assert _extend_span_end((10.0, 12.0), [(20.0, 21.0)]) == (10.0, 12.0)
    assert _extend_span_end((10.0, 12.0), [(9.9, 11.0), (11.2, 12.5)]) == (10.0, 12.0)


async def test_late_final_end_follows_the_same_rule() -> None:
    ar = _with_turn(_recognition(aligned=False))
    ar._confirmed_turns[5].segments[0] = (100.0, 101.4)
    late, _ = await _send(ar, _final("없습니다", span=(100.5, 101.0)))
    assert late == [(5, (100.5, 101.4))]


async def test_late_final_takes_back_a_stretched_end() -> None:
    ar = _recognition(aligned=False)
    ar._confirmed_turns = {
        5: _ConfirmedTurn(5, [(100.0, 101.0)], 101.0, original_end=100.4, stretched_end=101.0)
    }
    ar._completed_vad_bursts = deque()
    await ar._on_stt_event(_final("없습니다", span=(100.5, 101.0)))
    kwargs = ar._hooks.on_late_final.call_args.kwargs
    assert kwargs["restore_end"] == 100.5  # max(original end, late final start)
    assert ar._confirmed_turns[5].stretched_end == 100.5


async def test_late_final_before_the_stretched_end_is_untouched_when_not_stretched() -> None:
    ar = _with_turn(_recognition(aligned=False))
    await ar._on_stt_event(_final("없습니다", span=(100.5, 100.9)))
    assert ar._hooks.on_late_final.call_args.kwargs["restore_end"] is None


def test_gate_lowers_only_the_stretched_end_on_the_same_metrics_object() -> None:
    gate = RecordGate(lambda *_: None)
    gate.open_turn(1)
    message = SimpleNamespace(metrics={"stopped_speaking_at": 9.65})
    metrics = message.metrics
    gate.bind_message(1, message)
    gate.lower_end(1, 9.2)
    assert message.metrics is metrics and metrics["stopped_speaking_at"] == 9.2
    gate.lower_end(1, 9.5)  # never raises it back
    assert metrics["stopped_speaking_at"] == 9.2


def test_gate_applies_a_lowering_that_arrived_before_the_message() -> None:
    gate = RecordGate(lambda *_: None)
    gate.open_turn(1)
    gate.lower_end(1, 9.2)
    message = SimpleNamespace(metrics={"stopped_speaking_at": 9.65})
    gate.bind_message(1, message)
    assert message.metrics["stopped_speaking_at"] == 9.2
    other = SimpleNamespace(metrics={"stopped_speaking_at": 9.1})
    gate.open_turn(2)
    gate.bind_message(2, other)
    gate.lower_end(2, 9.2)
    assert other.metrics["stopped_speaking_at"] == 9.1  # a value that was not stretched stays


def _turn_with_new_sound(
    ar: AudioRecognition, *, burst: tuple[float, float] | None, active: float | None = None
) -> AudioRecognition:
    ar._confirmed_turns = {4: _ConfirmedTurn(4, [(15.6, 17.45), (19.26, 20.90)], 20.90)}
    ar._completed_vad_bursts = deque([burst] if burst else [])
    ar._active_vad_speech_started_at = active
    ar._last_confirmed_end = 20.90
    return ar


async def test_final_running_far_into_a_new_sound_goes_to_the_normal_path() -> None:
    ar = _turn_with_new_sound(_recognition(aligned=False), burst=(22.1, 23.35))
    late, normal = await _send(ar, _final("번호", span=(19.42, 22.90)))
    assert late == []
    assert normal == 1
    # the turn record stays open for its later records
    assert 4 in ar._confirmed_turns
    ar._hooks.on_turn_released.assert_not_called()


async def test_a_small_overflow_stays_a_late_final() -> None:
    ar = _turn_with_new_sound(_recognition(aligned=False), burst=(22.1, 23.35))
    late, normal = await _send(ar, _final("번호", span=(19.42, 22.15)))
    assert [t for t, _ in late] == [4]
    assert normal == 0


async def test_an_overflow_past_the_margin_is_new_speech() -> None:
    ar = _turn_with_new_sound(_recognition(aligned=False), burst=(22.1, 23.35))
    late, normal = await _send(ar, _final("번호", span=(19.42, 22.28)))
    assert late == []
    assert normal == 1


async def test_no_new_sound_keeps_the_late_final() -> None:
    ar = _turn_with_new_sound(_recognition(aligned=False), burst=None)
    late, normal = await _send(ar, _final("번호", span=(19.42, 22.90)))
    assert [t for t, _ in late] == [4]
    assert normal == 0


async def test_an_open_new_sound_counts_like_a_finished_one() -> None:
    ar = _turn_with_new_sound(_recognition(aligned=False), burst=None, active=22.1)
    late, normal = await _send(ar, _final("번호", span=(19.42, 22.90)))
    assert late == []
    assert normal == 1


async def test_the_margin_compares_raw_times_not_rounded_ones() -> None:
    # 0.1504 s over: above the margin, though it rounds to 0.150
    ar = _turn_with_new_sound(_recognition(aligned=False), burst=(22.1, 23.35))
    late, normal = await _send(ar, _final("번호", span=(19.42, 22.2504)))
    assert late == []
    assert normal == 1


async def test_exactly_the_margin_is_still_a_late_final() -> None:
    ar = _turn_with_new_sound(_recognition(aligned=False), burst=(22.0, 23.35))
    late, normal = await _send(ar, _final("번호", span=(19.42, 22.15)))
    assert [t for t, _ in late] == [4]
    assert normal == 0


async def test_a_burst_that_began_before_the_turn_ended_is_not_a_new_sound() -> None:
    # open when the turn was committed, closed afterwards: it keeps its old start
    ar = _turn_with_new_sound(_recognition(aligned=False), burst=(20.0, 22.5))
    late, normal = await _send(ar, _final("번호", span=(19.42, 22.40)))
    assert [t for t, _ in late] == [4]
    assert normal == 0
    ar._active_vad_speech_started_at = 20.5
    late, normal = await _send(ar, _final("번호", span=(19.42, 22.40)))
    assert [t for t, _ in late] == [4, 4]
    assert normal == 0


async def test_real_path_gives_the_new_sound_one_pending_transcript_and_later_tail_stays_late() -> (
    None
):
    ar = _turn_with_new_sound(_recognition(aligned=False), burst=(22.1, 23.35))
    del ar._process_stt_event  # run the real transcript accumulation
    ar._hooks.retrieve_chat_ctx.return_value = MagicMock()
    ar._run_eou_detection = MagicMock()  # type: ignore[method-assign]
    ar._check_user_turn_limit = MagicMock()  # type: ignore[method-assign]
    await ar._on_stt_event(_final("번호는", span=(19.42, 22.90)))
    assert ar._audio_transcript.strip() == "번호는"
    ar._hooks.on_late_final.assert_not_called()
    ar._run_eou_detection.assert_called_once()
    # a following final of the old turn is still recorded as its own message, not appended
    await ar._on_stt_event(_final("입니다", span=(19.5, 20.5)))
    assert [c.kwargs["turn_id"] for c in ar._hooks.on_late_final.call_args_list] == [4]
    assert ar._audio_transcript.strip() == "번호는"
    ar._run_eou_detection.assert_called_once()


async def test_exactly_the_margin_survives_float_subtraction_error() -> None:
    # 22.35 - 22.2 is 0.15000000000000213 in floats
    ar = _turn_with_new_sound(_recognition(aligned=False), burst=(22.2, 23.35))
    late, normal = await _send(ar, _final("번호", span=(19.42, 22.35)))
    assert [t for t, _ in late] == [4]
    assert normal == 0


def _answerable(ar: AudioRecognition) -> AudioRecognition:
    """Turn 5 is the last reply turn, nothing newer is pending and its reply can be replaced."""
    _with_turn(ar)
    ar._completed_vad_bursts = None
    ar._confirmed_turns[5].text = "제 번호는"  # type: ignore[index]
    ar._last_reply_turn_id = 5
    ar._hooks.on_late_final_reanswer.return_value = "reply_active"
    return ar


async def test_words_said_before_the_reply_are_answered_once() -> None:
    ar = _answerable(_recognition(aligned=False))
    ar._on_start_of_agent_speech(started_at=103.0)
    ev = _final("삼사오륙", span=(101.5, 101.9))
    late, normal = await _send(ar, ev)
    assert (late, normal) == ([], 0)
    ar._hooks.on_late_final_reanswer.assert_called_once_with(
        ev, turn_id=5, span=(101.5, 102.0), restore_end=None, reply_heard=True
    )
    # a second late final of the same turn is only recorded
    late, normal = await _send(ar, _final("입니다", span=(101.6, 101.95)))
    assert ([t for t, _ in late], normal) == ([5], 0)
    ar._hooks.on_late_final_reanswer.assert_called_once()


@pytest.mark.parametrize("text", ["네", "네.", "음...", "어, 아.", "음 네", "번호는", "제 번호는?"])
async def test_ignore_words_and_already_committed_text_are_only_recorded(text: str) -> None:
    ar = _answerable(_recognition(aligned=False))
    late, normal = await _send(ar, _final(text, span=(101.5, 101.9)))
    assert ([t for t, _ in late], normal) == ([5], 0)
    ar._hooks.on_late_final_reanswer.assert_not_called()


async def test_words_said_during_the_reply_are_only_recorded() -> None:
    ar = _answerable(_recognition(aligned=False))
    ar._on_start_of_agent_speech(started_at=101.7)
    late, normal = await _send(ar, _final("삼사오륙", span=(101.5, 101.9)))
    assert ([t for t, _ in late], normal) == ([5], 0)
    ar._hooks.on_late_final_reanswer.assert_not_called()


async def test_a_span_running_past_the_turn_audio_does_not_count_as_during_the_reply() -> None:
    ar = _answerable(_recognition(aligned=False))
    ar._on_start_of_agent_speech(started_at=102.3)
    # the turn's audio ended at 102.0, before the reply; only the reported end is after it
    late, normal = await _send(ar, _final("삼사오륙", span=(101.5, 103.5)))
    assert (late, normal) == ([], 0)
    ar._hooks.on_late_final_reanswer.assert_called_once()


@pytest.mark.parametrize(
    "sound",
    [
        {"_completed_vad_bursts": deque([(102.5, 103.0)])},
        {"_active_vad_speech_started_at": 102.5},
    ],
)
async def test_a_sound_begun_during_the_reply_keeps_the_record(sound: dict[str, Any]) -> None:
    ar = _answerable(_recognition(aligned=False))
    ar._on_start_of_agent_speech(started_at=102.3)
    for name, value in sound.items():
        setattr(ar, name, value)
    late, normal = await _send(ar, _final("삼사오륙", span=(101.5, 102.6)))
    assert ([t for t, _ in late], normal) == ([5], 0)
    ar._hooks.on_late_final_reanswer.assert_not_called()


@pytest.mark.parametrize(
    "state",
    [
        {"_speaking": True},
        {"_audio_transcript": "다른 질문"},
        {"_completed_vad_bursts": deque([(130.0, 131.0)])},
        {"_transcript_buffer": deque([_final("다른 질문", span="not_given")])},
        # a newer turn was committed, e.g. its reply is playing now
        {"_last_reply_turn_id": 6},
    ],
)
async def test_a_newer_user_turn_keeps_the_late_final_record_only(state: dict[str, Any]) -> None:
    ar = _answerable(_recognition(aligned=False))
    for name, value in state.items():
        setattr(ar, name, value)
    audio_transcript = ar._audio_transcript
    late, normal = await _send(ar, _final("삼사오륙", span=(101.5, 101.9)))
    assert ([t for t, _ in late], normal) == ([5], 0)
    assert ar._audio_transcript == audio_transcript
    ar._hooks.on_late_final_reanswer.assert_not_called()


async def test_a_reply_that_cannot_be_replaced_keeps_the_record() -> None:
    ar = _answerable(_recognition(aligned=False))
    ar._hooks.on_late_final_reanswer.return_value = None
    late, normal = await _send(ar, _final("삼사오륙", span=(101.5, 101.9)))
    assert ([t for t, _ in late], normal) == ([5], 0)
    assert not ar._confirmed_turns[5].reanswered  # type: ignore[index]


async def test_the_answered_final_is_not_held_behind_the_agent_speech() -> None:
    ar = _answerable(_recognition(aligned=False))
    ar._on_start_of_agent_speech(started_at=103.0)
    ar._transcript_gate_active = True
    ar._transcript_buffer.append(
        SpeechEvent(
            type=SpeechEventType.INTERIM_TRANSCRIPT,
            alternatives=[SpeechData(language="ko", text="삼사")],
        )
    )
    _, normal = await _send(ar, _final("삼사오륙", span=(101.5, 101.9)))
    assert normal == 0
    assert not ar._transcript_buffer
    ar._on_end_of_agent_speech(ended_at=104.0)
    ar._process_stt_event.assert_not_called()
    ar._hooks.on_late_final_reanswer.assert_called_once()


FRONT, TAIL = "제 번호는", "삼사오륙입니다"
FIRST_REPLY, SECOND_REPLY = "번호를 말씀해 주세요.", "확인했습니다."


@pytest.mark.parametrize("redeliver", [False, True])
async def test_late_tail_interrupts_the_reply_and_gets_one_new_one(redeliver: bool) -> None:
    actions = FakeActions()
    tail = FakeFinal(text=TAIL, start_time=1.3, end_time=2.0, arrive_at=4.5)
    extras = [tail, tail.model_copy(update={"arrive_at": 7.0})] if redeliver else [tail]
    actions.add_user_speech(
        0.5, 2.0, FRONT, span="given", main_end=1.2, main_arrive_at=1.5, extra_finals=extras
    )
    actions.add_llm(FIRST_REPLY, input=FRONT)
    actions.add_tts(10.0, input=FIRST_REPLY)
    actions.add_llm(SECOND_REPLY, input=TAIL)
    actions.add_tts(2.0, input=SECOND_REPLY)

    session = create_session(actions, extra_kwargs={"interruption_ignore_words": ["네"]})
    model_inputs: list[list[str]] = []
    playbacks: list[PlaybackFinishedEvent] = []

    class _Agent(Agent):
        def llm_node(self, chat_ctx: Any, tools: Any, model_settings: Any) -> Any:
            model_inputs.append(
                [i.text_content for i in chat_ctx.items if getattr(i, "role", None) == "user"]
            )
            return Agent.default.llm_node(self, chat_ctx, tools, model_settings)

    agent = _Agent(instructions="test")
    session.output.audio.on("playback_finished", playbacks.append)  # type: ignore[union-attr]
    await asyncio.wait_for(run_session(session, agent, drain_delay=6.0), timeout=40.0)

    assert [p.interrupted for p in playbacks] == [True, False]
    assert model_inputs[-1] == [FRONT, TAIL]
    users = [m for m in session.history.messages() if m.role == "user"]
    assert [m.text_content for m in users[:2]] == [FRONT, TAIL]
    assert LATE_FINAL_EXTRA_KEY not in users[1].extra
    # a redelivered copy is only recorded and starts no third reply
    assert [bool(m.extra.get(LATE_FINAL_EXTRA_KEY)) for m in users[2:]] == [True] * redeliver
    replies = [m for m in session.history.messages() if m.role == "assistant"]
    assert [m.interrupted for m in replies] == [True, False]
    assert replies[1].text_content == SECOND_REPLY


@pytest.mark.parametrize(
    ("reply", "scheduled_after", "heard", "expected"),
    [
        ("active", False, False, "reply_active"),
        ("done", False, True, "reply_over"),
        # e.g. the model chose to stay silent: the user is still unanswered
        ("done", False, False, "reply_over"),
        # cut off before any audio
        ("interrupted", False, False, None),
        ("active", True, True, None),
        ("uninterruptible", False, True, None),
    ],
)
async def test_only_the_turns_own_latest_reply_is_replaced(
    reply: str, scheduled_after: bool, heard: bool, expected: str | None
) -> None:
    handle = MagicMock(
        interrupted=reply == "interrupted", allow_interruptions=reply != "uninterruptible"
    )
    handle.done.return_value = reply in ("done", "interrupted")
    activity = SimpleNamespace(
        _scheduling_paused=False,
        _new_turns_blocked=False,
        llm=FakeLLM(),
        _turn_reply=(5, handle),
        _last_scheduled_speech=MagicMock() if scheduled_after else handle,
        _cancel_false_interruption_timer=MagicMock(),
        _cancel_preemptive_generation=MagicMock(),
        _clear_user_speech_interruption_context=MagicMock(),
        _record_late_final=MagicMock(),
        _late_final_reply_task=MagicMock(),
        _create_speech_task=MagicMock(),
        _user_turn_completed_atask=None,
    )
    state = AgentActivity.on_late_final_reanswer(
        activity,  # type: ignore[arg-type]
        _final("삼사오륙", span=(101.5, 101.9)),
        span=(101.5, 101.9),
        turn_id=5,
        restore_end=None,
        reply_heard=heard,
    )
    assert state == expected
    assert handle.interrupt.called == (expected == "reply_active")
    assert activity._create_speech_task.called == (expected is not None)


NEWER, NEWER_REPLY = "아니 잠깐만요", "네, 말씀하세요."


def _held_reanswer(newer_end: float) -> tuple[Any, Any, list[str], asyncio.Event]:
    """A re-answer whose on_user_turn_completed returns only once the user is speaking again."""
    actions = FakeActions()
    tail = FakeFinal(text=TAIL, start_time=1.3, end_time=2.0, arrive_at=4.5)
    actions.add_user_speech(
        0.5, 2.0, FRONT, span="given", main_end=1.2, main_arrive_at=1.5, extra_finals=[tail]
    )
    actions.add_user_speech(6.0, newer_end, NEWER, span="given")
    actions.add_llm(FIRST_REPLY, input=FRONT)
    actions.add_tts(1.0, input=FIRST_REPLY)
    actions.add_llm(SECOND_REPLY, input=TAIL)
    actions.add_tts(2.0, input=SECOND_REPLY)
    actions.add_llm(NEWER_REPLY, input=NEWER)
    actions.add_tts(1.0, input=NEWER_REPLY)

    session = create_session(actions, extra_kwargs={"interruption_ignore_words": ["네"]})
    model_inputs: list[str] = []
    released = asyncio.Event()

    class _Agent(Agent):
        async def on_user_turn_completed(self, turn_ctx: Any, new_message: Any) -> None:
            if new_message.text_content == TAIL:
                while session.user_state != "speaking":
                    await asyncio.sleep(0.05)
                released.set()

        def llm_node(self, chat_ctx: Any, tools: Any, model_settings: Any) -> Any:
            users = [i for i in chat_ctx.items if getattr(i, "role", None) == "user"]
            model_inputs.append(users[-1].text_content)
            return Agent.default.llm_node(self, chat_ctx, tools, model_settings)

    return session, _Agent(instructions="test"), model_inputs, released


async def test_newer_speech_during_the_reanswer_hook_gets_the_only_reply() -> None:
    session, agent, model_inputs, released = _held_reanswer(newer_end=8.0)
    playbacks: list[PlaybackFinishedEvent] = []
    session.output.audio.on("playback_finished", playbacks.append)
    await asyncio.wait_for(run_session(session, agent, drain_delay=5.0), timeout=40.0)

    assert released.is_set()
    assert model_inputs == [FRONT, NEWER]
    assert len(playbacks) == 2
    replies = [m.text_content for m in session.history.messages() if m.role == "assistant"]
    assert replies == [FIRST_REPLY, NEWER_REPLY]
    users = [m.text_content for m in session.history.messages() if m.role == "user"]
    assert users == [FRONT, TAIL, NEWER]


async def test_session_closes_while_a_reanswer_waits_for_newer_speech() -> None:
    session, agent, model_inputs, released = _held_reanswer(newer_end=40.0)
    synced = session.output.audio
    assert isinstance(synced, _SyncedAudioOutput)
    run = asyncio.create_task(run_session(session, agent, drain_delay=60.0))
    try:
        await asyncio.wait_for(released.wait(), timeout=20.0)
        await asyncio.sleep(0.3)
        assert session.user_state == "speaking"
        activity = session._activity
        assert activity is not None
        task = activity._user_turn_completed_atask
        assert task is not None and not task.done()

        await asyncio.wait_for(session.aclose(), timeout=10.0)
        assert task.done()
        assert model_inputs == [FRONT]
    finally:
        run.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await run
        # run_session was cancelled before its own teardown of the transcript synchronizer
        await synced._synchronizer.aclose()


@pytest.mark.parametrize("own", [True, False])
async def test_the_reanswer_interrupts_only_the_reply_it_replaces(own: bool) -> None:
    replaced = MagicMock()
    current = replaced if own else MagicMock()
    current.interrupt = AsyncMock()
    agent = SimpleNamespace(chat_ctx=ChatContext.empty(), on_user_turn_completed=AsyncMock())
    activity = SimpleNamespace(
        _scheduling_paused=False,
        _new_turns_blocked=False,
        _user_turn_completed_atask=asyncio.current_task(),
        _interrupt_background_speeches=MagicMock(return_value=[]),
        _current_speech=current,
        _cancel_speech_pause=AsyncMock(),
        _cancel_speech_pause_task=None,
        _agent=agent,
        _wait_for_newer_user_input=AsyncMock(),
        _generate_reply=MagicMock(),
    )
    await AgentActivity._late_final_reply_task(
        activity,  # type: ignore[arg-type]
        None,
        ChatMessage(role="user", content=[TAIL]),
        replaced,
        since=0.0,
    )
    assert current.interrupt.await_count == int(own)
    assert activity._generate_reply.call_count == int(own)


async def test_an_outdated_reanswer_leaves_background_speech_alone() -> None:
    activity = SimpleNamespace(
        _scheduling_paused=False,
        _new_turns_blocked=False,
        _user_turn_completed_atask=None,
        _interrupt_background_speeches=MagicMock(),
    )
    await AgentActivity._late_final_reply_task(
        activity,  # type: ignore[arg-type]
        None,
        ChatMessage(role="user", content=[TAIL]),
        None,
        since=0.0,
    )
    activity._interrupt_background_speeches.assert_not_called()


async def test_speech_that_ends_before_the_reanswer_starts_gets_the_only_reply() -> None:
    """The newer speech starts and ends while the re-answer still waits for the turn's hook."""
    actions = FakeActions()
    tail = FakeFinal(text=TAIL, start_time=1.3, end_time=2.0, arrive_at=4.5)
    actions.add_user_speech(
        0.5, 2.0, FRONT, span="given", main_end=1.2, main_arrive_at=1.5, extra_finals=[tail]
    )
    actions.add_user_speech(5.0, 5.8, NEWER, stt_delay=0.8, span="given")
    actions.add_llm(SECOND_REPLY, input=TAIL)
    actions.add_tts(2.0, input=SECOND_REPLY)
    actions.add_llm(NEWER_REPLY, input=NEWER)
    actions.add_tts(1.0, input=NEWER_REPLY)

    session = create_session(actions, extra_kwargs={"interruption_ignore_words": ["네"]})
    model_inputs: list[str] = []
    released = asyncio.Event()

    class _Agent(Agent):
        async def on_user_turn_completed(self, turn_ctx: Any, new_message: Any) -> None:
            if new_message.text_content == FRONT:
                while session.user_state != "speaking":
                    await asyncio.sleep(0.01)
                while session.user_state == "speaking":
                    await asyncio.sleep(0.01)
                released.set()

        def llm_node(self, chat_ctx: Any, tools: Any, model_settings: Any) -> Any:
            users = [i for i in chat_ctx.items if getattr(i, "role", None) == "user"]
            model_inputs.append(users[-1].text_content)
            return Agent.default.llm_node(self, chat_ctx, tools, model_settings)

    playbacks: list[PlaybackFinishedEvent] = []
    session.output.audio.on("playback_finished", playbacks.append)
    await asyncio.wait_for(
        run_session(session, _Agent(instructions="test"), drain_delay=5.0), timeout=40.0
    )

    assert released.is_set()
    assert TAIL not in model_inputs
    assert model_inputs.count(NEWER) == 1
    assert len(playbacks) == 1
    replies = [m.text_content for m in session.history.messages() if m.role == "assistant"]
    assert replies == [NEWER_REPLY]
    users = [m.text_content for m in session.history.messages() if m.role == "user"]
    assert users == [FRONT, TAIL, NEWER]
