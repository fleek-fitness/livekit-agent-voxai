from __future__ import annotations

import asyncio
import contextlib
import json
import math
import time
import unicodedata
from collections import deque
from collections.abc import AsyncIterable, Callable, Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol

from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from pydantic import BaseModel

from livekit import rtc

from .. import inference, llm, stt, tokenize, utils, vad
from .._exceptions import APIError
from ..inference.eot.base import MIN_SILENCE_DURATION_MS
from ..inference.interruption import (
    _AgentSpeechEndedSentinel,
    _AgentSpeechStartedSentinel,
    _OverlapSpeechEndedSentinel,
    _OverlapSpeechStartedSentinel,
)
from ..language import LanguageCode
from ..log import logger
from ..stt import SpeechEvent
from ..telemetry import trace_types, tracer
from ..types import NOT_GIVEN, NotGivenOr
from ..utils import aio, is_given
from ..vad import VADStream
from . import io
from ._ignore_words import matches_ignore_words_exactly
from ._utils import _set_participant_attributes
from .endpointing import BaseEndpointing
from .events import (
    EotPredictionEvent,
    UserTurnExceededEvent,
    _AgentBackchannelOpportunityEvent,
)
from .turn import (
    TurnDetectionEvent,
    TurnDetectionMode as TurnDetectionMode,
    _StreamingTurnDetector,
    _StreamingTurnDetectorStream,
    _TurnDetector,
)

if TYPE_CHECKING:
    from .agent_session import AgentSession

MIN_LANGUAGE_DETECTION_LENGTH = 5
_NON_SPECIFIC_LANGUAGE_CODES = frozenset({"auto", "multi"})
# Mirrors turn_detector.base.MAX_HISTORY_TURNS for tracing
_EOU_MAX_HISTORY_TURNS = 6
# backoff before recreating the stt stream after an unrecoverable error
_STT_RECONNECT_INTERVAL = 0.5
_END_OF_TURN_CLOSE_TIMEOUT = 5.0
_STALE_INTERIM_AGE = 1.0


@dataclass
class _EndOfTurnMetrics:
    started_speaking_at: float | None
    stopped_speaking_at: float | None
    transcription_delay: float | None
    end_of_turn_delay: float | None


@dataclass
class _EndOfTurnInfo:
    skip_reply: bool
    """If True, a reply was already triggered and should be skipped after end of turn detection."""
    new_transcript: str
    transcript_confidence: float
    metrics: _EndOfTurnMetrics
    transcript_clock_suppressed: bool = False
    transcript_span: NotGivenOr[tuple[float, float] | None] = NOT_GIVEN
    turn_id: int | None = None
    """Identifies the committed turn; a late final of the same audio is recorded against it."""
    normal_turn: bool = False
    """Set by the hook when the turn is an ordinary reply turn (not a consumed backchannel)."""
    backchannel_over_agent: bool = False
    """The turn's speech overlapped agent speech and was classified a backchannel by adaptive interruption."""


def _compute_end_of_turn_metrics(
    *,
    speech_start_time: float | None,
    last_speaking_time: float | None,
    last_final_transcript_time: float | None,
    now: float,
) -> _EndOfTurnMetrics:
    """Compute the end-of-turn timing metrics from the captured turn anchors.

    ``last_speaking_time`` is the internal ``_last_speaking_time`` anchor (reported
    as ``stopped_speaking_at``). When the turn detector commits a turn whose anchor
    was never refreshed for this segment, that value can be stale and predate the
    start of the current turn, producing wildly inflated delays (see issue #6093).

    We treat such an inconsistent anchor the same way we treat unreliable VAD: skip
    the calculation and return ``None`` rather than emit a likely wrong value. A
    valid anchor must satisfy ``last_speaking_time >= speech_start_time`` (you cannot
    stop speaking before the turn started).
    """
    if (
        speech_start_time is None
        or last_speaking_time is None
        or last_final_transcript_time is None
        # stale/out-of-order anchor: stopping to speak cannot predate the turn start
        or last_speaking_time < speech_start_time
    ):
        return _EndOfTurnMetrics(
            started_speaking_at=None,
            stopped_speaking_at=None,
            transcription_delay=None,
            end_of_turn_delay=None,
        )

    return _EndOfTurnMetrics(
        started_speaking_at=speech_start_time,
        stopped_speaking_at=last_speaking_time,
        transcription_delay=max(last_final_transcript_time - last_speaking_time, 0),
        end_of_turn_delay=max(now - last_speaking_time, 0),
    )


@dataclass
class _PreemptiveGenerationInfo:
    new_transcript: str
    transcript_confidence: float
    started_speaking_at: float | None
    trigger_source: Literal["preflight", "final_transcript"] = "final_transcript"


@dataclass
class _PreflightStaleInfo:
    new_transcript: str
    """Transcript of the turn so far, including the latest interim transcript."""


def _normalize_preflight_transcript(transcript: str, *, casefold: bool = True) -> str:
    """Reduce a transcript to the characters that distinguish it from another one.

    Applies NFC and, unless disabled, case folding, then drops whitespace and punctuation.
    Question marks, ``%`` and ``.``, ``,`` or ``:`` between two digits are kept: they change
    the meaning.
    """
    text = unicodedata.normalize("NFC", transcript)
    if casefold:
        text = text.casefold()
    text = "".join(text.split())
    return "".join(
        char
        for i, char in enumerate(text)
        if not unicodedata.category(char).startswith("P")
        or char in "?\uff1f%"
        or (char in ".,:" and 0 < i < len(text) - 1 and (text[i - 1] + text[i + 1]).isdecimal())
    )


def _normalized_preflight_match(first: str, second: str) -> bool:
    if first == second:
        return True

    normalized = _normalize_preflight_transcript(first)
    return bool(normalized) and normalized == _normalize_preflight_transcript(second)


def _preflight_transcript_diff(
    preflight: str, final: str
) -> Literal["same", "whitespace_only", "punctuation_only", "changed"]:
    preflight = unicodedata.normalize("NFC", preflight)
    final = unicodedata.normalize("NFC", final)
    if preflight == final:
        return "same"
    if "".join(preflight.split()) == "".join(final.split()):
        return "whitespace_only"

    # case is kept here: a change of case is not a change of punctuation
    stripped = _normalize_preflight_transcript(preflight, casefold=False)
    if stripped and stripped == _normalize_preflight_transcript(final, casefold=False):
        return "punctuation_only"
    return "changed"


@dataclass
class _UserTurnTracker:
    words: int = 0
    transcript: str = ""
    started_at: float | None = None


_TRANSCRIPT_EVENT_TYPES = (
    stt.SpeechEventType.FINAL_TRANSCRIPT,
    stt.SpeechEventType.INTERIM_TRANSCRIPT,
    stt.SpeechEventType.PREFLIGHT_TRANSCRIPT,
)


@dataclass
class _HeldSegment:
    """A VAD segment that started during agent speech while the transcript gate held it."""

    start: float
    end: float | None = None
    verdict: Literal["pending", "backchannel", "interruption"] = "pending"
    # a final transcript was attributed to it
    finalized: bool = False
    empty_finalized: bool = False
    # some of its held text was trimmed: that text never reaches a turn
    consumed: bool = False


class _HeldSegments:
    """The overlap segments of the gate's agent speech, oldest first.

    VAD onsets and ends and overlap verdicts are local and ordered, so they decide which segment
    may own the turn clock. STT events are only attributed to a segment, to know whether its
    text is still pending and, for untimed finals, where it was spoken.
    """

    def __init__(self) -> None:
        self.segments: list[_HeldSegment] = []
        # id(event) -> segment, for events still held in the transcript buffer
        self._owners: dict[int, _HeldSegment] = {}
        # the turn clock / span was cleared because every segment was settled; a segment that
        # becomes a turn candidate again takes it back
        self.cleared_clock = False
        self.cleared_span = False

    def reset(self) -> None:
        self.segments.clear()
        self._owners.clear()
        self.cleared_clock = False
        self.cleared_span = False

    def forget_events(self) -> None:
        self._owners.clear()

    def open(self, start: float) -> None:
        if self.segments and self.segments[-1].start == start:
            return
        if self.segments and self.segments[-1].end is None:
            # VAD segments do not overlap: a new onset ends the previous one
            self.segments[-1].end = start
        self.segments.append(_HeldSegment(start=start))

    def end_latest(self, ended_at: float) -> None:
        if self.segments and self.segments[-1].end is None:
            self.segments[-1].end = ended_at

    def find(self, start: float | None) -> _HeldSegment | None:
        """The segment an overlap verdict belongs to; the latest one when it has no start."""
        if start is None:
            return self.segments[-1] if self.segments else None
        return next((s for s in reversed(self.segments) if s.start == start), None)

    def ended(self, segment: _HeldSegment, *, speaking: bool) -> bool:
        return segment.end is not None or segment is not self.segments[-1] or not speaking

    def attribute(self, ev: SpeechEvent, *, speaking: bool) -> _HeldSegment | None:
        """Attribute a held transcript event to the segment it was spoken in.

        Timed events go by their end time. An untimed final follows the end of its speech, so
        it belongs to the one ended segment still without a final; with several such segments
        (one final late, another missing) it is ambiguous and stays unattributed.
        """
        if ev.type not in _TRANSCRIPT_EVENT_TYPES:
            return None
        segment = self._by_time(ev)
        if segment is None and ev.speech_end_time is None and self.segments:
            latest = self.segments[-1]
            open_segment = latest if not self.ended(latest, speaking=speaking) else None
            if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                unfinalized = [
                    s
                    for s in self.segments
                    if s is not open_segment and not (s.finalized or s.empty_finalized)
                ]
                if len(unfinalized) == 1:
                    segment = unfinalized[0]
                elif not unfinalized:
                    segment = open_segment or latest
            else:
                segment = open_segment or latest
        if segment is not None:
            self._owners[id(ev)] = segment
            if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                segment.finalized = True
        return segment

    def adopt(self, previous: SpeechEvent, ev: SpeechEvent) -> None:
        if (segment := self._owners.pop(id(previous), None)) is not None:
            self._owners[id(ev)] = segment

    def owner_of(self, ev: SpeechEvent) -> _HeldSegment | None:
        return self._owners.get(id(ev)) or self._by_time(ev)

    def release(self, ev: SpeechEvent) -> _HeldSegment | None:
        return self._owners.pop(id(ev), None) or self._by_time(ev)

    def _by_time(self, ev: SpeechEvent) -> _HeldSegment | None:
        if ev.speech_end_time is None:
            return None
        owner = None
        for segment in self.segments:
            if segment.start <= ev.speech_end_time:
                owner = segment
        return owner


class RecognitionHooks(Protocol):
    @property
    def interruption_by_audio_activity_enabled(self) -> bool: ...

    @interruption_by_audio_activity_enabled.setter
    def interruption_by_audio_activity_enabled(self, enabled: bool) -> None: ...

    def on_overlap_speech(self, ev: inference.OverlappingSpeechEvent) -> None: ...
    def on_backchannel_confirmed(self) -> None: ...
    def on_start_of_speech(self, ev: vad.VADEvent | None, speech_start_time: float) -> None: ...
    def on_vad_inference_done(self, ev: vad.VADEvent) -> None: ...
    def on_end_of_speech(self, ev: vad.VADEvent | None) -> None: ...
    def on_interim_transcript(self, ev: stt.SpeechEvent, *, speaking: bool | None) -> None: ...
    def on_final_transcript(self, ev: stt.SpeechEvent, *, speaking: bool | None = None) -> None: ...
    def on_held_ignore_word_discarded(
        self,
        ev: stt.SpeechEvent,
        *,
        started_speaking_at: float,
        stopped_speaking_at: float,
    ) -> None: ...
    def on_transcription_timeout(self, *, speech_duration: float, turn_start: float) -> None: ...
    def on_late_final(
        self,
        ev: stt.SpeechEvent,
        *,
        turn_id: int | None,
        span: tuple[float, float],
        restore_end: float | None = None,
    ) -> None: ...
    def on_late_final_reanswer(
        self,
        ev: stt.SpeechEvent,
        *,
        turn_id: int,
        span: tuple[float, float],
        restore_end: float | None,
        reply_heard: bool,
    ) -> str | None: ...
    def on_turn_released(self, turn_id: int) -> None: ...
    def on_empty_vad_segment_retired(self, start: float) -> None: ...
    def on_end_of_turn(self, info: _EndOfTurnInfo) -> bool: ...
    def on_eot_prediction(self, ev: EotPredictionEvent) -> None: ...
    def on_agent_backchannel_opportunity(self, ev: _AgentBackchannelOpportunityEvent) -> None: ...
    def on_preemptive_generation(self, info: _PreemptiveGenerationInfo) -> None: ...
    def on_preflight_stale(self, info: _PreflightStaleInfo) -> bool: ...
    def on_final_after_preflight(
        self, preflight_transcript: str, final_transcript: str
    ) -> bool: ...
    def on_user_turn_exceeded(self, ev: UserTurnExceededEvent) -> None: ...
    def retrieve_chat_ctx(self) -> llm.ChatContext: ...


@dataclass
class _ConfirmedTurn:
    """A committed reply turn that a final of its audio may still reach."""

    turn_id: int
    segments: list[tuple[float, float]]
    end: float
    original_end: float | None = None
    """End of the turn's last final as the provider reported it, when the message end was stretched."""
    stretched_end: float | None = None
    """The stretched end the message was given (None when the end was not stretched)."""
    text: str = ""
    """The transcript the turn was committed with."""
    reply_started_at: float | None = None
    """When agent audio first started after the turn was committed."""
    reanswered: bool = False
    """A late final of this turn has already been given a reply of its own."""


_MAX_CONFIRMED_TURNS = 16
# a message end may be extended to the end of its VAD segment by at most this much; a longer
# tail is taken as trailing noise and the final's own end is kept
_MAX_SPAN_END_EXTENSION = 1.0
# a late final that runs this far (seconds) into a sound that began after its turn closed is new speech
LATE_FINAL_NEW_SOUND_MARGIN = 0.15
# float slack so a span ending exactly one margin past the sound start is not pushed over by rounding
_LATE_FINAL_MARGIN_EPSILON = 1e-6
# hesitation sounds: on their own they never make a late final worth a new reply
_FILLER_WORDS = ("음", "어", "아")


def _extend_span_end(
    span: tuple[float, float], segments: Iterable[tuple[float, float]]
) -> tuple[float, float]:
    """Stretch a final's end to the end of the one VAD segment it overlaps.

    Providers report the end of the last token, which can precede the acoustic end of the speech.
    The end only grows, by at most _MAX_SPAN_END_EXTENSION, and only when exactly one ended
    segment overlaps the span; the start is never touched.
    """
    overlapping = [seg for seg in segments if seg[0] <= span[1] and span[0] <= seg[1]]
    if len(overlapping) != 1:
        return span
    seg_end = overlapping[0][1]
    if span[1] < seg_end <= span[1] + _MAX_SPAN_END_EXTENSION:
        return (span[0], seg_end)
    return span


class _STTPipeline:
    """Transferable STT pipeline that survives agent handoff.

    The pump task iterates the STT generator and forwards events into event_ch.
    It is never cancelled during handoff — only the consumer is swapped.
    """

    def __init__(
        self, stt_node: io.STTNode, *, is_closing: Callable[[], bool] | None = None
    ) -> None:
        self._stt_node = stt_node
        # don't recreate the stream while the session is closing
        self._is_closing = is_closing or (lambda: False)
        self._audio_ch = aio.Chan[rtc.AudioFrame]()
        self._event_ch = aio.Chan[stt.SpeechEvent]()
        self._pump_task = asyncio.create_task(self._stt_pump())
        self._pump_task.add_done_callback(lambda _: self._event_ch.close())
        # wall-clock anchor for stream-based (STT and barge-in) timestamps
        self.input_started_at: float | None = None

    @property
    def audio_ch(self) -> aio.Chan[rtc.AudioFrame]:
        return self._audio_ch

    @property
    def event_ch(self) -> aio.Chan[stt.SpeechEvent]:
        return self._event_ch

    @utils.log_exceptions(logger=logger)
    async def _stt_pump(self) -> None:
        """Iterate the STT node and forward events into *event_ch*.

        Owns the generator lifecycle — never cancelled during handoff, only the
        consumer is swapped. On a connection failure the long-lived stream is
        recreated after a backoff; the session tolerance is what closes it.
        """
        from .agent import ModelSettings

        while True:
            try:
                node = self._stt_node(self._audio_ch, ModelSettings())
                if asyncio.iscoroutine(node):
                    node = await node

                if not isinstance(node, AsyncIterable):
                    # None or a non-streaming node: nothing to iterate or recover
                    return

                async for ev in node:
                    assert isinstance(ev, stt.SpeechEvent), (
                        f"STT node must yield SpeechEvent, got: {type(ev)}"
                    )
                    self._event_ch.send_nowait(ev)
            except APIError:
                # only a connection failure is retried (it was emitted and counted by the
                # session); any other error propagates and stops the pump
                if self._is_closing():
                    return
                logger.warning(
                    "STT stream ended on an unrecoverable error, recreating",
                    exc_info=True,
                )
                await asyncio.sleep(_STT_RECONNECT_INTERVAL)
                # the session may have started closing during the backoff
                if self._is_closing():
                    return
                continue

            # node ended without error (audio input closed): stop
            return

    def _rebind_node(self, stt_node: io.STTNode) -> None:
        # the pipeline outlives the agent that created it (reused across handoff);
        # recreation must call the currently-active node, not the previous agent's
        # bound node whose activity is torn down (would raise, stopping the pump)
        self._stt_node = stt_node

    async def aclose(self) -> None:
        await aio.cancel_and_wait(self._pump_task)


class AudioRecognition:
    _transcript_span: NotGivenOr[tuple[float, float] | None] = NOT_GIVEN
    # Keep recent VAD bounds until STT confirms which burst supplied the first text.
    _vad_finalize_start: float | None = None
    _confirmed_turns: dict[int, _ConfirmedTurn] | None = None
    _last_reply_turn_id: int | None = None
    _next_turn_id: int = 0
    _turn_final_spans: list[tuple[float, float]] | None = None
    _stt_watermark: float | None = None
    _last_confirmed_end: float | None = None
    # which VAD segment (by onset) set the speech clock / the agent-overlap flag
    _speech_clock_burst: float | None = None
    _overlap_unfinalized_bursts: frozenset[float] = frozenset()

    @property
    def _agent_overlap_segment_unfinalized(self) -> bool:
        return self._overlap_flag

    @_agent_overlap_segment_unfinalized.setter
    def _agent_overlap_segment_unfinalized(self, value: bool) -> None:
        self._overlap_flag = value
        if not value:
            self._overlap_unfinalized_bursts = frozenset()

    _completed_vad_bursts: deque[tuple[float, float]] | None = None

    # bounded wait for the final of speech that is so far only an interim. The deadline is set by
    # the turn's first hold and shared by every end-of-turn task that replaces it
    _pending_interim_hold: float = 0.0
    _pending_interim_deadline: float | None = None
    _audio_interim_received_at: float = 0.0

    # late-ack merge state; immutable class-level defaults keep instances that skip __init__ valid
    _last_agent_speech_interval: tuple[float, float] | None = None
    _active_vad_speech_started_at: float | None = None
    _vad_segment_overlaps_agent: bool = False
    _overlap_flag: bool = False
    _final_since_agent_overlap_segment: bool = False
    _post_agent_vad_segment_start: float | None = None
    _late_ack_wait_timer: asyncio.TimerHandle | None = None
    _stt_aligned_transcript: bool = False

    @property
    def _late_ack_waiting(self) -> bool:
        return bool(self.__dict__.get("_late_ack_waiting_value", False))

    @_late_ack_waiting.setter
    def _late_ack_waiting(self, value: bool) -> None:
        self.__dict__["_late_ack_waiting_value"] = value
        # idle checks await this event, so it is set whenever no merged ack waits for its turn
        event = self.__dict__.get("_late_ack_idle_ev")
        if event is None:
            event = self.__dict__["_late_ack_idle_ev"] = asyncio.Event()
        if value:
            event.clear()
        else:
            event.set()

    async def _wait_for_late_ack_wait(self) -> bool:
        """Wait until no merged late ack is waiting for its turn, for at most a hard cap.

        Returns False when the cap was hit. The merged ack keeps its state either way: the
        bounded timer, the re-arm after agent speech and the close fallback still commit it.
        """
        if not self._late_ack_waiting:
            return True
        # hard cap: the bounded wait plus one re-arm. Idle checks sit on teardown paths (end_call,
        # handoff), so they must never hang on a wait that nothing releases
        max_delay = self._endpointing.max_delay
        cap = 2 * max_delay + 1.0
        started = time.time()
        try:
            await asyncio.wait_for(self.__dict__["_late_ack_idle_ev"].wait(), timeout=cap)
        except asyncio.TimeoutError:
            logger.warning(
                "late_ack_idle_wait_timeout",
                extra={"cap": cap, "max_delay": max_delay, "waited": time.time() - started},
            )
            return False
        return True

    def __init__(
        self,
        session: AgentSession,
        *,
        hooks: RecognitionHooks,
        endpointing: BaseEndpointing,
        stt: io.STTNode | None,
        vad: vad.VAD | None,
        interruption_detection: inference.AdaptiveInterruptionDetector | None,
        turn_detection: TurnDetectionMode | None,
        stt_model: str | None = None,
        stt_provider: str | None = None,
        stt_aligned_transcript: bool = False,
        pending_interim_hold: float = 0.0,
    ) -> None:
        self._pending_interim_hold = pending_interim_hold
        self._session = session
        self._hooks = hooks
        self._audio_input_atask: asyncio.Task[None] | None = None
        self._commit_user_turn_atask: asyncio.Task[None] | None = None
        self._stt_consumer_atask: asyncio.Task[None] | None = None
        self._vad_atask: asyncio.Task[None] | None = None
        self._end_of_turn_task: asyncio.Task[None] | None = None
        self._endpointing: BaseEndpointing = endpointing
        self._turn_detector = turn_detection if not isinstance(turn_detection, str) else None
        self._stt = stt
        self._vad = vad
        self._stt_model = stt_model
        self._stt_provider = stt_provider
        self._stt_aligned_transcript = stt_aligned_transcript
        self._turn_detection_mode = turn_detection if isinstance(turn_detection, str) else None
        self._vad_base_turn_detection = self._turn_detection_mode in ("vad", None)
        self._user_turn_committed = False  # true if user turn ended but EOU task not done

        self._sample_rate: int | None = None

        # set on END_OF_SPEECH, cleared on START_OF_SPEECH; _speaking is its inverse.
        # exposed as an event so _wait_for_inactive can level-wait on it
        self._user_silence_ev = asyncio.Event()
        self._user_silence_ev.set()

        self._last_final_transcript_time: float | None = None
        self._final_transcript_clock_suppressed = False
        self._last_speaking_time: float | None = None
        self._speech_start_time: float | None = None

        # used for manual commit_user_turn
        self._final_transcript_received = asyncio.Event()
        self._final_transcript_confidence: list[float] = []
        self._audio_transcript = ""
        self._transcript_span = NOT_GIVEN
        self._audio_interim_transcript = ""
        # used for STTs that support preflight mode, so it could start preemptive generation earlier
        self._audio_preflight_transcript = ""
        self._last_language: LanguageCode | None = None

        self._stt_pipeline: _STTPipeline | None = None
        self._vad_ch: aio.Chan[rtc.AudioFrame] | None = None
        self._vad_stream: VADStream | None = None

        self._tasks: set[asyncio.Task[Any]] = set()

        # region: adaptive interruption detection
        self._interruption_atask: asyncio.Task[None] | None = None
        self._interruption_detection = interruption_detection
        self._interruption_ch: aio.Chan[inference.InterruptionDataFrameType] | None = None
        self._transcript_buffer: deque[SpeechEvent] = deque()
        self._transcript_gate_active: bool = False
        # overlap segments of the gated agent speech; the only owner of the turn clock while
        # held segments are judged (see _recompute_turn_owner)
        self._held_segments = _HeldSegments()
        self._interruption_enabled: bool = interruption_detection is not None and vad is not None
        # Tracks active audio playout, independently of the generation lifecycle.
        self._agent_speaking: bool = False
        self._agent_speech_started_at: float | None = None
        self._active_vad_speech_started_at: float | None = None
        # region: late acknowledgement merge
        # (start, end) of the most recent active agent speech interval, kept after it ends
        self._last_agent_speech_interval: tuple[float, float] | None = None
        # the current VAD segment started while the agent was speaking, and is still open
        self._vad_segment_overlaps_agent = False
        # a VAD segment started during agent speech and ended; no final has arrived since
        self._agent_overlap_segment_unfinalized = False
        # a final transcript arrived since the last VAD segment that started during agent speech
        self._final_since_agent_overlap_segment = False
        # start of the first VAD segment that began after the agent stopped and whose own
        # final transcript has not arrived yet
        self._post_agent_vad_segment_start: float | None = None
        # a late ack-only final was merged into the turn; commit waits for the segment's own final
        self._late_ack_waiting = False
        self._late_ack_wait_timer: asyncio.TimerHandle | None = None
        # endregion
        # turn-scoped backchannel-over-agent verdict from adaptive interruption, consumed and reset at end of turn
        self._overlap_in_current_turn: bool = False
        self._turn_backchannel_over_agent: bool = False
        # an overlap is open right now, awaiting a verdict; several can occur within one turn
        self._overlap_open: bool = False

        _backchannel_boundary: float | tuple[float, float] | None = (
            session.options.interruption.get("backchannel_boundary")
        )
        self._backchannel_boundary: tuple[float, float] | None = (
            (_backchannel_boundary, _backchannel_boundary)
            if isinstance(_backchannel_boundary, int | float)
            else _backchannel_boundary
        )
        if self._backchannel_boundary and (
            len(self._backchannel_boundary) != 2 or any(x < 0.0 for x in self._backchannel_boundary)
        ):
            raise ValueError("backchannel_boundary must be a tuple of two non-negative floats")
        self._backchannel_boundary_timer: asyncio.TimerHandle | None = None
        self._backchannel_boundary_callback: Callable[[], None] | None = None
        # endregion

        self._user_turn_span: trace.Span | None = None
        self._user_turn_start: float | None = None
        self._stt_request_ids: list[str] = []
        self._closing = asyncio.Event()
        self.__stt_context: BaseModel | None = None

        self._vad_speech_started: bool = False

        self._transcription_timeout_handle: asyncio.TimerHandle | None = None
        self._turn_speech_duration: float = 0.0
        self._turn_transcript_received: bool = False

        # user turn limit tracking — accumulates across turns until agent speaks
        self._turn_tracker = _UserTurnTracker()
        self._word_tokenizer = tokenize.basic.WordTokenizer()

        # streaming audio turn detection
        self._turn_detector_stream: _StreamingTurnDetectorStream | None = None
        self._turn_detector_prediction_fut: asyncio.Future[TurnDetectionEvent] | None = None
        self._turn_detector_flushed: bool = False
        self._turn_detector_late_prediction_warned: bool = False
        self._last_emitted_prediction: TurnDetectionEvent | None = None

    def _update_options(
        self,
        *,
        endpointing: NotGivenOr[BaseEndpointing] = NOT_GIVEN,
        turn_detection: NotGivenOr[TurnDetectionMode | None] = NOT_GIVEN,
        # deprecated
        min_endpointing_delay: NotGivenOr[float] = NOT_GIVEN,
        max_endpointing_delay: NotGivenOr[float] = NOT_GIVEN,
    ) -> None:
        if is_given(endpointing):
            self._endpointing = endpointing

        if is_given(turn_detection):
            self._update_turn_detector(
                turn_detection if not isinstance(turn_detection, str) else None
            )

            mode = turn_detection if isinstance(turn_detection, str) else None
            if self._turn_detection_mode != mode:
                previous_mode = self._turn_detection_mode
                self._turn_detection_mode = mode
                self._vad_base_turn_detection = self._turn_detection_mode in ("vad", None)

                if self._turn_detection_mode == "manual" or previous_mode == "manual":
                    if self._end_of_turn_task:
                        if not self._end_of_turn_task.done():
                            self._end_of_turn_task.cancel()
                    self._end_of_turn_task = None
                    self._user_turn_committed = False
                    self._pending_interim_deadline = None
                    if self._turn_detector_stream is not None:
                        self._turn_detector_stream.cancel_inference()
                    self._turn_detector_prediction_fut = None

    def _adaptive_endpointing_enabled(self) -> bool:
        return bool(getattr(self._session.options, "enable_adaptive_endpointing", False))

    def _apply_adaptive_endpointing_multiplier(self, endpointing_delay: float) -> float:
        if not self._adaptive_endpointing_enabled():
            return endpointing_delay

        dyn_mgr = getattr(self._hooks, "_dynamic_interruption", None)
        if dyn_mgr is None:
            return endpointing_delay

        try:
            multiplier = float(dyn_mgr.get_endpointing_multiplier())
        except Exception:
            multiplier = 1.0

        if multiplier <= 1.0:
            return endpointing_delay

        adjusted_delay = min(max(endpointing_delay, 1.0) * multiplier, self._endpointing.max_delay)
        logger.debug(
            "adaptive endpointing: multiplier=%s, delay=%s",
            round(multiplier, 2),
            round(adjusted_delay, 2),
        )
        return adjusted_delay

    def _update_last_language(self, language: LanguageCode, transcript: str) -> None:
        if not language or language.language in _NON_SPECIFIC_LANGUAGE_CODES:
            return

        if not self._last_language or len(transcript) > MIN_LANGUAGE_DETECTION_LENGTH:
            self._last_language = language

    @property
    def _input_started_at(self) -> float | None:
        return self._stt_pipeline.input_started_at if self._stt_pipeline is not None else None

    def _start(
        self,
        *,
        stt_pipeline: _STTPipeline | None = None,
        turn_detector_stream: _StreamingTurnDetectorStream | None = None,
    ) -> None:
        self._update_stt(self._stt, pipeline=stt_pipeline)
        self._update_vad(self._vad)
        self._update_interruption_detection(self._interruption_detection)
        if isinstance(self._turn_detector, _StreamingTurnDetector) or self._turn_detector is None:
            self._update_turn_detector(self._turn_detector, stream=turn_detector_stream)

    def _stop(self) -> None:
        self._update_stt(None)
        self._update_vad(None)
        self._update_turn_detector(None)
        self._update_interruption_detection(None)

    @property
    def stt_context(self) -> BaseModel | None:
        """Live speaker metadata from the STT stream.

        STT plugins set ``RecognizeStream.context`` during recognition.
        The framework copies it here so it's accessible even after the stream
        is replaced (e.g. during agent handoff).
        """
        return self.__stt_context

    @stt_context.setter
    def stt_context(self, value: BaseModel | None) -> None:
        self.__stt_context = value

    def llm_instructions(self) -> str | None:
        """Speaker context formatted as LLM instructions.

        Returns ``stt_context.to_instructions()`` if the context implements
        :class:`SpeakerContext`, otherwise ``None``.
        """
        ctx = self.__stt_context
        if ctx is not None and isinstance(ctx, stt.SpeakerContext):
            result = ctx.to_instructions()
            return result if result else None
        return None

    @property
    def _adaptive_interruption_active(self) -> bool:
        return (
            self._interruption_enabled
            and self._interruption_ch is not None
            and not self._interruption_ch.closed
        )

    # region: boundary for adaptive interruption detection

    @property
    def _backchannel_boundary_active(self) -> bool:
        return self._backchannel_boundary_timer is not None

    def _on_backchannel_boundary_done(self) -> None:
        self._backchannel_boundary_timer = None
        cb, self._backchannel_boundary_callback = (
            self._backchannel_boundary_callback,
            None,
        )
        if cb is not None:
            cb()

    def _cancel_backchannel_boundary(self) -> None:
        if self._backchannel_boundary_timer is not None:
            self._backchannel_boundary_timer.cancel()
            self._backchannel_boundary_timer = None
        self._backchannel_boundary_callback = None

    # endregion

    def _on_start_of_agent_speech(self, started_at: float) -> None:
        """Mark the start of active agent speech.

        This lifecycle follows audible playout, not the generation. Resuming paused playout
        starts a new active-speech interval.
        """
        self._transcript_gate_active = False
        self._agent_speaking = True
        self._agent_speech_started_at = started_at
        # a user segment that began before this speech is no longer "after the agent stopped"
        self._post_agent_vad_segment_start = None
        # never commit a merged ack-only turn during agent speech; the wait is re-armed (and the
        # text kept) when the playout ends
        self._cancel_late_ack_timer()
        # only an overlap with the most recent agent speech counts; a user segment still open
        # now overlaps this speech
        self._agent_overlap_segment_unfinalized = False
        self._vad_segment_overlaps_agent = self._active_vad_speech_started_at is not None
        for turn in (self._confirmed_turns or {}).values():
            if turn.reply_started_at is None:
                turn.reply_started_at = started_at
        self._final_since_agent_overlap_segment = False
        self._endpointing.on_start_of_agent_speech(started_at=started_at)

        # reset user turn tracker when agent starts speaking
        self._turn_tracker = _UserTurnTracker()

        if self._backchannel_boundary and (start_cooldown := self._backchannel_boundary[0]) > 0:
            self._cancel_backchannel_boundary()
            self._backchannel_boundary_timer = asyncio.get_running_loop().call_later(
                start_cooldown, self._on_backchannel_boundary_done
            )

        if self._adaptive_interruption_active:
            self._interruption_ch.send_nowait(_AgentSpeechStartedSentinel())  # type: ignore[union-attr]

        if self._speaking and self._vad_speech_started:
            vad_started_at = self._active_vad_speech_started_at or started_at
            self._on_start_of_overlap_speech(
                started_at=vad_started_at,
                speech_duration=max(0.0, started_at - vad_started_at),
                user_speaking_span=self._session._user_speaking_span,
            )

    def _on_end_of_agent_speech(self, *, ended_at: float) -> None:
        """Mark the end of active agent speech.

        This can occur while the generation remains active, such as when playout is paused.
        """
        agent_was_speaking = self._agent_speaking
        self._end_of_agent_speech(ended_at=ended_at)
        if (
            agent_was_speaking
            and self._late_ack_waiting
            and self._audio_transcript
            and not self._speaking
        ):
            self._arm_late_ack_wait()

    def _end_of_agent_speech(self, *, ended_at: float) -> None:
        self._cancel_backchannel_boundary()
        agent_was_speaking = self._agent_speaking

        if agent_was_speaking:
            self._endpointing.on_end_of_agent_speech(ended_at=ended_at)
        if agent_was_speaking and self._agent_speech_started_at is not None:
            self._last_agent_speech_interval = (self._agent_speech_started_at, ended_at)
        # Replayed STT events must observe the post-playout state.
        self._agent_speaking = False

        if not self._adaptive_interruption_active:
            self._flush_held_transcripts()
            self._overlap_open = False
            self._agent_speech_started_at = None
            return

        if agent_was_speaking:
            # close any unresolved overlap before resetting the detector
            self._on_end_of_overlap_speech(ended_at=ended_at, agent_ended=True)

        self._interruption_ch.send_nowait(_AgentSpeechEndedSentinel())  # type: ignore[union-attr]

        self._overlap_open = False

        self._flush_held_transcripts(
            resolved_at=ended_at,
            vad_speech_started_at=self._active_vad_speech_started_at,
        )

        self._agent_speech_started_at = None

    def _on_start_of_speech(
        self,
        started_at: float,
        speech_duration: float = 0.0,
        user_speaking_span: trace.Span | None = None,
        *,
        skip_adaptive_interruption: bool = False,
    ) -> None:
        self._endpointing.on_start_of_speech(
            started_at=started_at, overlapping=self._agent_speaking
        )
        # every speech onset clears the prior backchannel verdict; an overlap re-derives it below
        self._turn_backchannel_over_agent = False
        if not self._agent_speaking:
            self._overlap_in_current_turn = False

        if not skip_adaptive_interruption:
            self._on_start_of_overlap_speech(
                started_at=started_at,
                speech_duration=speech_duration,
                user_speaking_span=user_speaking_span,
            )

    def _on_start_of_overlap_speech(
        self,
        started_at: float,
        speech_duration: float = 0.0,
        user_speaking_span: trace.Span | None = None,
    ) -> None:
        if not self._adaptive_interruption_active or not self._agent_speaking:
            return

        start_boundary = self._backchannel_boundary[0] if self._backchannel_boundary else 0.0
        started_in_boundary = (
            start_boundary > 0
            and self._agent_speech_started_at is not None
            and started_at <= self._agent_speech_started_at + start_boundary
        )
        if (
            self._hooks.interruption_by_audio_activity_enabled
            or self._backchannel_boundary_active
            or started_in_boundary
        ):
            # VAD/STT owns the rest of this agent-speech interval because this
            # overlap's transcript can arrive after VAD EOS.
            self._hooks.interruption_by_audio_activity_enabled = True
            self._flush_held_transcripts()
            return

        # overlap over agent speech started this turn; gates verdict acceptance below
        self._overlap_in_current_turn = True
        self._overlap_open = True
        if not self._transcript_gate_active:
            self._held_segments.reset()
        self._held_segments.open(started_at)
        self._recompute_turn_owner()
        self._transcript_gate_active = True
        self._interruption_ch.send_nowait(  # type: ignore[union-attr]
            _OverlapSpeechStartedSentinel(
                speech_duration=speech_duration,
                user_speaking_span=user_speaking_span,
                started_at=started_at,
            )
        )

    def _held_segment_settled(self, segment: _HeldSegment) -> bool:
        """Whether a held segment can no longer start a turn.

        It has ended, was judged a backchannel or lost its held text to a trim, and none of its
        held text is still pending. Whether its final arrived does not matter: a final that is
        late, missing, or corrected from another interim must not keep its clock alive.
        """
        segments = self._held_segments
        if not segments.ended(segment, speaking=self._speaking):
            return False
        if segment.empty_finalized and not segment.finalized:
            return True
        if segment.verdict == "interruption":
            return False
        if segment.verdict != "backchannel" and not segment.consumed:
            return False
        ignore_words = self._session.options.interruption_ignore_words
        # A held transcript that is not an exact ignore word may be a real answer. An interim
        # or preflight followed by a final of the same segment was superseded by that final
        # ("내" corrected to "네"); only the ones after its last final are still pending.
        superseded = False
        for event in reversed(self._transcript_buffer):
            if event.type not in _TRANSCRIPT_EVENT_TYPES or segments.owner_of(event) is not segment:
                continue
            if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                superseded = True
            elif superseded:
                continue
            if (
                event.alternatives
                and event.alternatives[0].text
                and not matches_ignore_words_exactly(event.alternatives[0].text, ignore_words)
            ):
                return False
        return True

    def _recompute_turn_owner(self) -> None:
        """Keep the turn clock on the earliest held segment that can still start a turn.

        This is the only place that moves the clock between held segments. The owner is a pure
        function of the segments' state, recomputed on every change: an onset or end, a verdict,
        a held transcript, a trim, and the end of agent speech. A clock that is not a held
        segment's start (an earlier turn, a newer segment after the agent stopped) is left alone.
        """
        held = self._held_segments
        if not held.segments:
            return
        if self._audio_transcript:
            # a final already in the turn owns its clock; an interim alone may still vanish
            return
        candidates = [s for s in held.segments if not self._held_segment_settled(s)]
        owner = candidates[0] if candidates else None
        retired = {s.start for s in held.segments if s not in candidates}
        # a later candidate's start is stale once an earlier segment becomes a candidate again
        # (a late final turns out to be a real answer)
        later = {s.start for s in candidates[1:]}

        if (
            self._speech_start_time in retired
            or (self._speech_start_time in later and owner is not None)
            or (self._speech_start_time is None and held.cleared_clock)
        ):
            if owner is not None:
                self._restore_segment_clock(owner)
                held.cleared_clock = False
            elif not self._speaking or self._active_vad_speech_started_at in retired:
                # (the VAD end of a retired segment is handled before _speaking is cleared)
                self._speech_start_time = None
                self._last_speaking_time = None
                self._vad_speech_started = False
                held.cleared_clock = True
        elif self._speech_start_time is not None:
            held.cleared_clock = False

        # without a held candidate, a newer onset outside the held segments (speech after the
        # agent stopped) owns the turn
        start = owner.start if owner is not None else self._speech_start_time
        if start in retired:
            start = None
        if self._user_turn_start in later and owner is not None:
            self._end_user_turn_span()
            self._ensure_user_turn_span(start_time=owner.start)
            held.cleared_span = False
        elif self._user_turn_start in retired or (
            self._user_turn_start is None and held.cleared_span
        ):
            if self._user_turn_start is not None:
                # EOU metrics read the span's start, not _speech_start_time
                self._end_user_turn_span()
                self._stt_request_ids = []
                self._reset_transcription_timeout()
                # a held final of the segment that takes the turn still counts as received
                self._turn_transcript_received = any(
                    ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT
                    and ev.alternatives
                    and ev.alternatives[0].text
                    and held.owner_of(ev) in candidates
                    for ev in self._transcript_buffer
                )
                logger.debug(
                    "retired held backchannel clock",
                    extra={"retired_segments": len(retired), "has_owner": start is not None},
                )
            if start is not None:
                self._ensure_user_turn_span(start_time=start)
            held.cleared_span = start is None
        elif self._user_turn_start is not None:
            held.cleared_span = False

    def _on_end_of_speech(
        self,
        ended_at: float,
        user_speaking_span: trace.Span | None = None,
        interruption: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        if self._speaking:
            self._endpointing.on_end_of_speech(
                ended_at=ended_at,
                interruption=interruption,
            )

        self._on_end_of_overlap_speech(ended_at=ended_at, user_speaking_span=user_speaking_span)
        self._held_segments.end_latest(ended_at)
        self._recompute_turn_owner()

    def _on_end_of_overlap_speech(
        self,
        ended_at: float,
        user_speaking_span: trace.Span | None = None,
        agent_ended: bool = False,
    ) -> None:
        """End interruption inference when agent is speaking and overlap speech ends.

        agent_ended is True when the overlap is force-ended because the agent finished
        speaking (the user may still be talking), in which case the synthesized verdict
        is inconclusive and must not be treated as a confirmed backchannel.
        """
        # the overlap ends once, on the first of: a verdict, the user stopping, the agent
        # stopping, or a teardown — so a call can arrive with it already closed
        if not self._adaptive_interruption_active or not self._overlap_open:
            return
        self._overlap_open = False

        # Only set is_interruption=false if not already set (avoid overwriting true from interruption detection)
        if user_speaking_span and user_speaking_span.is_recording():
            if isinstance(user_speaking_span, ReadableSpan):
                if (
                    user_speaking_span.attributes
                    and user_speaking_span.attributes.get(trace_types.ATTR_IS_INTERRUPTION) is None
                ):
                    user_speaking_span.set_attribute(trace_types.ATTR_IS_INTERRUPTION, "false")
            else:
                user_speaking_span.set_attribute(trace_types.ATTR_IS_INTERRUPTION, "false")

        self._interruption_ch.send_nowait(  # type: ignore[union-attr]
            _OverlapSpeechEndedSentinel(ended_at=ended_at or time.time(), agent_ended=agent_ended)
        )

    @property
    def _speaking(self) -> bool:
        return not self._user_silence_ev.is_set()

    @_speaking.setter
    def _speaking(self, value: bool) -> None:
        if value:
            self._user_silence_ev.clear()
        else:
            self._user_silence_ev.set()

    async def _wait_for_user_silence(self) -> None:
        if self._user_silence_ev.is_set():
            return
        await self._user_silence_ev.wait()

    def _trim_held_transcripts(
        self,
        *,
        resolved_at: float,
        vad_speech_started_at: float | None,
    ) -> None:
        end_boundary = self._backchannel_boundary[1] if self._backchannel_boundary else 0.0
        trim_start = resolved_at - end_boundary
        if vad_speech_started_at is not None:
            trim_start = min(trim_start, vad_speech_started_at)
        if self._agent_speech_started_at is not None:
            trim_start = max(trim_start, self._agent_speech_started_at)

        while self._transcript_buffer:
            event = self._transcript_buffer[0]
            # Known speech timing takes precedence; arrival time is the fallback.
            if event.speech_end_time is not None:
                should_trim = event.speech_end_time < trim_start and (
                    self._agent_speech_started_at is None
                    or self._agent_speech_started_at < event.speech_end_time
                )
            else:
                should_trim = event.created_at < trim_start

            if not should_trim:
                # Keep the provider-ordered suffix. Events have no stable utterance ID,
                # so filtering later events can separate SOS, transcripts, and EOS.
                break
            self._transcript_buffer.popleft()
            self._record_discarded_ignore_word(event)
            segment = self._held_segments.release(event)
            if (
                segment is not None
                and event.type in _TRANSCRIPT_EVENT_TYPES
                and event.alternatives
                and event.alternatives[0].text
            ):
                # recorded or dropped, this text never reaches a turn
                segment.consumed = True
        self._recompute_turn_owner()

    def _record_discarded_ignore_word(self, ev: stt.SpeechEvent) -> None:
        """Hand a trimmed ignore-word final to the hooks so it is still recorded.

        Trimming drops a backchannel's transcript so it never becomes a user turn. An ignore
        word ("네") over the agent is often the customer's answer, so it is recorded where it
        was spoken, without a turn or a reply. Other trimmed events are dropped as before.
        """
        if ev.type != stt.SpeechEventType.FINAL_TRANSCRIPT or not ev.alternatives:
            return
        alt = ev.alternatives[0]
        if not matches_ignore_words_exactly(
            alt.text, self._session.options.interruption_ignore_words
        ):
            return

        # Known speech timing takes precedence; arrival time is the fallback. Word times are
        # relative to the STT input only for aligned transcripts (_on_stt_event).
        stopped_at = ev.speech_end_time if ev.speech_end_time is not None else ev.created_at
        started_at = ev.speech_start_time
        input_started_at = self._input_started_at
        if (
            started_at is None
            and self._stt_aligned_transcript
            and alt.start_time > 0
            and input_started_at is not None
        ):
            started_at = input_started_at + alt.start_time
        started_at = stopped_at if started_at is None else min(started_at, stopped_at)
        self._hooks.on_held_ignore_word_discarded(
            ev, started_speaking_at=started_at, stopped_speaking_at=stopped_at
        )

    def _flush_held_transcripts(
        self,
        *,
        resolved_at: float | None = None,
        vad_speech_started_at: float | None = None,
    ) -> None:
        """Stop holding transcripts and emit the retained events in provider order."""
        gate_was_active = self._transcript_gate_active
        if gate_was_active or self._transcript_buffer:
            logger.trace(
                "flushing held transcripts",
                extra={
                    "event_count": len(self._transcript_buffer),
                    "gate_was_active": gate_was_active,
                    "resolved_at": resolved_at,
                    "vad_speech_started_at": vad_speech_started_at,
                },
            )

        self._transcript_gate_active = False
        if resolved_at is not None:
            self._trim_held_transcripts(
                resolved_at=resolved_at,
                vad_speech_started_at=vad_speech_started_at,
            )
        # the gate is released: the remaining events replay into the turn. The segments stay
        # until the next gated speech, so a verdict that lands after this still retires its
        # backchannel's clock.
        owners = [self._held_segments.owner_of(ev) for ev in self._transcript_buffer]
        self._held_segments.forget_events()

        if not self._transcript_buffer:
            return

        events_to_emit = list(self._transcript_buffer)
        self._transcript_buffer.clear()
        for ev, segment in zip(events_to_emit, owners, strict=True):
            logger.trace("re-emitting held STT event", extra={"event": ev.type})
            self._restore_retired_turn_clock(ev, segment)
            self._process_stt_event(ev)

    def _set_interruption_enabled(self, enabled: bool) -> None:
        self._interruption_enabled = enabled
        if not enabled:
            self._flush_held_transcripts()

    def _push_audio(
        self, frame: rtc.AudioFrame, *, stt_frame: rtc.AudioFrame | None = None
    ) -> None:
        """Forward an audio frame to STT, VAD, AMD and the interruption detector.

        When ``stt_frame`` is provided, it is sent to the STT pipeline in place of
        ``frame`` (e.g. a silence substitute during AEC warmup or uninterruptible
        speech). VAD, AMD and the interruption channel always receive ``frame``.
        """
        self._sample_rate = frame.sample_rate
        if self._stt_pipeline is not None:
            # stamp the wall-clock anchor on the first frame to reach the pipeline
            if self._stt_pipeline.input_started_at is None:
                self._stt_pipeline.input_started_at = time.time() - frame.duration
            outgoing = stt_frame if stt_frame is not None else frame
            outgoing.userdata["lk.audio_frame_start"] = time.time() - frame.duration
            self._stt_pipeline.audio_ch.send_nowait(outgoing)

        if self._vad_ch is not None:
            self._vad_ch.send_nowait(frame)

        if self._session.amd is not None:
            self._session.amd.push_audio(frame)

        if self._interruption_ch is not None:
            self._interruption_ch.send_nowait(frame)

        if self._turn_detector_stream is not None:
            self._turn_detector_stream.push_audio(frame)

    async def _aclose(self) -> None:
        self._closing.set()
        commit_pending = (
            self._commit_user_turn_atask is not None and not self._commit_user_turn_atask.done()
        )
        if (
            self._late_ack_waiting
            and self._audio_transcript
            and not self._speaking
            and not commit_pending
            and (self._end_of_turn_task is None or self._end_of_turn_task.done())
        ):
            # closing inside the bounded wait: commit the merged text now, never drop it. A
            # pending commit task commits the whole transcript itself once the following
            # transcript arrives, so committing the ack alone here would split the turn
            self._clear_late_ack_wait()
            self._run_eou_detection(self._hooks.retrieve_chat_ctx().copy(), trigger="vad")
        self._clear_late_ack_wait()
        try:
            if self._commit_user_turn_atask is not None:
                result = (
                    await asyncio.gather(self._commit_user_turn_atask, return_exceptions=True)
                )[0]
                if isinstance(result, Exception):
                    logger.warning(
                        "error while committing the final user turn on close: %s",
                        type(result).__name__,
                    )

            if self._stt_pipeline is not None:
                await self._stt_pipeline.aclose()
                self._stt_pipeline = None

            await aio.cancel_and_wait(*self._tasks)

            if self._stt_consumer_atask is not None:
                await aio.cancel_and_wait(self._stt_consumer_atask)

            if self._vad_atask is not None:
                await aio.cancel_and_wait(self._vad_atask)

            if self._interruption_atask is not None:
                await aio.cancel_and_wait(self._interruption_atask)

            if self._end_of_turn_task is not None:
                try:
                    result = (
                        await asyncio.wait_for(
                            asyncio.gather(self._end_of_turn_task, return_exceptions=True),
                            timeout=_END_OF_TURN_CLOSE_TIMEOUT,
                        )
                    )[0]
                except asyncio.TimeoutError:
                    logger.warning("timed out completing the final user turn on close")
                    result = None
                if isinstance(result, Exception):
                    logger.warning(
                        "error while completing the final user turn on close: %s",
                        type(result).__name__,
                    )

            if self._turn_detector_stream is not None:
                await self._turn_detector_stream.aclose()
                self._turn_detector_stream = None
            self._turn_detector_prediction_fut = None

            if self._backchannel_boundary_timer is not None:
                self._backchannel_boundary_timer.cancel()
                self._backchannel_boundary_timer = None
                self._backchannel_boundary_callback = None
        finally:
            self._cancel_transcription_timeout()
            # EOU normally ends this span, but teardown cancels EOU before a
            # pending speech segment necessarily produces a transcript.
            self._end_user_turn_span()

    def _update_stt(
        self,
        stt: io.STTNode | None,
        *,
        pipeline: _STTPipeline | None = None,
        model: NotGivenOr[str | None] = NOT_GIVEN,
        provider: NotGivenOr[str | None] = NOT_GIVEN,
        aligned_transcript: NotGivenOr[bool] = NOT_GIVEN,
        reset_context: bool = False,
    ) -> None:
        self._stt = stt
        # model/provider drive the user_turn span attributes; swapping to a different STT must
        # refresh them (they default to unchanged for same-STT resets like _clear_user_turn)
        if is_given(model):
            self._stt_model = model
        if is_given(provider):
            self._stt_provider = provider
        if is_given(aligned_transcript):
            self._stt_aligned_transcript = aligned_transcript
        # speaker metadata belongs to the old stream; drop it so a new STT starts clean
        if reset_context:
            self.stt_context = None
        if pipeline is None and stt is not None:
            pipeline = _STTPipeline(stt, is_closing=self._session._is_closing)
        elif pipeline is not None and stt is not None:
            # reused pipeline: rebind to this activity's node so a recreation
            # after an error doesn't call into the previous (torn-down) agent
            pipeline._rebind_node(stt)

        if pipeline is not None:
            self._stt_consumer_atask = asyncio.create_task(
                self._stt_consumer(
                    event_ch=pipeline.event_ch,
                    old_pipeline=self._stt_pipeline,
                    old_consumer=self._stt_consumer_atask,
                )
            )
            self._stt_pipeline = pipeline
            # reset interruption handling related state
            self._transcript_buffer.clear()
            self._held_segments.reset()
        else:
            self._cancel_transcription_timeout()

            if self._stt_consumer_atask is not None:
                task = asyncio.create_task(aio.cancel_and_wait(self._stt_consumer_atask))
                task.add_done_callback(lambda _: self._tasks.discard(task))
                self._tasks.add(task)
                self._stt_consumer_atask = None

            if self._stt_pipeline is not None:
                task = asyncio.create_task(self._stt_pipeline.aclose())
                task.add_done_callback(lambda _: self._tasks.discard(task))
                self._tasks.add(task)
                self._stt_pipeline = None

    def _check_vad_silence_requirement(
        self,
        detector: NotGivenOr[_TurnDetector | _StreamingTurnDetector | None] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
    ) -> None:
        if not is_given(detector):
            detector = self._turn_detector
        # validate a candidate vad (before it's applied) when given, else the active one
        target_vad = vad if is_given(vad) else self._vad
        if not isinstance(detector, _StreamingTurnDetector) or target_vad is None:
            return
        if (current := getattr(target_vad, "min_silence_duration", None)) is None:
            return
        required = (MIN_SILENCE_DURATION_MS + 50) / 1000
        if current < required:
            raise ValueError(
                f"vad min_silence_duration={current}s is too low for the TurnDetector. "
                f"Raise the VAD's min_silence_duration to at least {required}s."
            )

    def _update_vad(self, vad: vad.VAD | None) -> None:
        self._vad = vad
        self._check_vad_silence_requirement()
        if vad:
            self._vad_stream = None
            self._vad_ch = aio.Chan[rtc.AudioFrame]()
            self._vad_atask = asyncio.create_task(
                self._vad_task(vad, self._vad_ch, self._vad_atask)
            )
        elif self._vad_atask is not None:
            task = asyncio.create_task(aio.cancel_and_wait(self._vad_atask))
            task.add_done_callback(lambda _: self._tasks.discard(task))
            self._tasks.add(task)
            self._vad_atask = None
            self._vad_ch = None
            self._vad_stream = None

        self._set_interruption_enabled(
            self._interruption_detection is not None and self._vad is not None
        )

    async def _detach_stt(self) -> _STTPipeline | None:
        """Detach the STT pipeline for handoff to another AudioRecognition.

        Returns the pipeline (pump task + channels) without stopping it.
        The caller is responsible for passing it to the new AudioRecognition
        via start(..., stt_pipeline=pipeline).
        """
        pipeline = self._stt_pipeline
        self._stt_pipeline = None

        # stop the consumer — the new AudioRecognition will start its own
        if self._stt_consumer_atask is not None:
            await aio.cancel_and_wait(self._stt_consumer_atask)
            self._stt_consumer_atask = None

        return pipeline

    def _update_interruption_detection(
        self, interruption_detection: inference.AdaptiveInterruptionDetector | None
    ) -> None:
        self._flush_held_transcripts()
        self._interruption_detection = interruption_detection
        self._overlap_open = False  # the stream it belonged to is gone either way
        if interruption_detection is not None:
            self._interruption_ch = aio.Chan[inference.InterruptionDataFrameType]()
            self._interruption_atask = asyncio.create_task(
                self._interruption_task(
                    interruption_detection, self._interruption_ch, self._interruption_atask
                )
            )
        else:
            if self._interruption_atask is not None:
                task = asyncio.create_task(aio.cancel_and_wait(self._interruption_atask))
                task.add_done_callback(lambda _: self._tasks.discard(task))
                self._tasks.add(task)
                self._interruption_atask = None
            self._interruption_ch = None
            self._cancel_backchannel_boundary()

        self._set_interruption_enabled(
            self._interruption_detection is not None and self._vad is not None
        )

    def _update_turn_detector(
        self,
        detector: _TurnDetector | _StreamingTurnDetector | None,
        *,
        stream: _StreamingTurnDetectorStream | None = None,
    ) -> None:
        """Update the turn detector and turn detector stream if possible.

        When *stream* is provided it is adopted as-is (handoff reuse) instead of
        opening a fresh stream on *detector*; the live transport stream — and its
        per-session cloud->local fallback state — survives the handoff.
        """
        self._check_vad_silence_requirement(detector)
        self._turn_detector = detector

        if (old_stream := self._turn_detector_stream) is not None and old_stream is not stream:
            task = asyncio.create_task(old_stream.aclose())
            task.add_done_callback(lambda _: self._tasks.discard(task))
            self._tasks.add(task)
        if stream is None:
            stream = detector.stream() if isinstance(detector, _StreamingTurnDetector) else None
        if self._turn_detector_stream is not stream:
            self._turn_detector_prediction_fut = None
            self._turn_detector_flushed = False
        self._turn_detector_stream = stream

    def _detach_turn_detector(self) -> _StreamingTurnDetectorStream | None:
        """Detach the turn detector stream for handoff to another AudioRecognition.

        Returns the live stream (transport run loop intact) without closing it.
        The caller passes it to the new AudioRecognition via
        ``start(..., turn_detector_stream=stream)``. The adopting recognition
        starts a fresh inference request on its next VAD event, superseding
        any request that survived the handoff.
        """
        stream, self._turn_detector_stream = self._turn_detector_stream, None
        self._turn_detector_prediction_fut = None
        return stream

    def _clear_user_turn(self) -> None:
        self._pending_interim_deadline = None
        self._clear_late_ack_wait()
        self._held_segments.reset()
        self._completed_vad_bursts = None
        self._turn_final_spans = None
        self._agent_overlap_segment_unfinalized = False
        self._post_agent_vad_segment_start = None
        self._audio_transcript = ""
        self._transcript_span = NOT_GIVEN
        self._audio_interim_transcript = ""
        self._audio_preflight_transcript = ""
        self._final_transcript_confidence = []
        self._last_final_transcript_time = None
        self._final_transcript_clock_suppressed = False
        self._speech_start_time = None
        self._last_speaking_time = None
        self._vad_speech_started = False
        self._user_turn_committed = False
        self._last_emitted_prediction = None
        if self._turn_detector_stream is not None:
            self._turn_detector_stream.flush(reason="clear_user_turn")
            self._turn_detector_prediction_fut = None
            self._turn_detector_flushed = True

        self._turn_tracker = _UserTurnTracker()

        # end any in-progress user_turn span so the next speech starts a fresh one
        self._end_user_turn_span()
        self._stt_request_ids = []
        self._reset_transcription_timeout()

        # reset stt to clear the buffer from previous user turn
        stt = self._stt
        self._update_stt(None)
        self._update_stt(stt)

    def _commit_user_turn(
        self,
        *,
        audio_detached: bool,
        transcript_timeout: float,
        stt_flush_duration: float = 2.0,
        skip_reply: bool = False,
    ) -> asyncio.Future[str]:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str] = loop.create_future()

        if not self._stt or self._closing.is_set():
            fut.set_result("")
            return fut

        async def _commit_user_turn() -> None:
            if self._last_final_transcript_time is None or (
                time.time() - self._last_final_transcript_time > 0.5
            ):
                # if the last final transcript is received more than 0.5s ago
                # append a silence frame to the stt to flush the buffer

                self._final_transcript_received.clear()

                # flush the stt by pushing silence
                if audio_detached and self._sample_rate:
                    silence = utils.audio.silence_frame(0.2, self._sample_rate)
                    num_frames = max(0, int(math.ceil(stt_flush_duration / silence.duration)))
                    for _ in range(num_frames):
                        self._push_audio(silence)

                # wait for the final transcript to be available
                try:
                    await asyncio.wait_for(
                        self._final_transcript_received.wait(),
                        timeout=transcript_timeout,
                    )
                except asyncio.TimeoutError:
                    if self._audio_interim_transcript:
                        logger.warning(
                            "final transcript not received after timeout",
                            extra={
                                "transcript_timeout": transcript_timeout,
                                "lk.pii.interim_transcript": self._audio_interim_transcript,
                            },
                        )

            if self._audio_interim_transcript:
                # emit interim transcript as final for frontend display
                self._hooks.on_final_transcript(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                        alternatives=[
                            stt.SpeechData(
                                language=LanguageCode(""), text=self._audio_interim_transcript
                            )
                        ],
                    )
                )

                if is_given(self._transcript_span):
                    self._transcript_span = None

                # append interim transcript in case the final transcript is not ready
                self._audio_transcript = (
                    f"{self._audio_transcript} {self._audio_interim_transcript}".strip()
                )

            transcript = self._audio_transcript
            self._audio_interim_transcript = ""
            chat_ctx = self._hooks.retrieve_chat_ctx().copy()
            self._run_eou_detection(
                chat_ctx,
                skip_reply=skip_reply,
                trigger="manual",
            )
            self._user_turn_committed = True
            if not fut.done():
                fut.set_result(transcript)

        def _on_task_done(task: asyncio.Task[None]) -> None:
            if fut.done():
                return
            if task.cancelled():
                fut.cancel()
            elif exc := task.exception():
                fut.set_exception(exc)

        if self._commit_user_turn_atask is not None:
            self._commit_user_turn_atask.cancel()

        self._commit_user_turn_atask = asyncio.create_task(_commit_user_turn())
        self._commit_user_turn_atask.add_done_callback(_on_task_done)
        return fut

    @property
    def _current_transcript(self) -> str:
        """
        Transcript for this turn, including interim transcript if available.
        """
        if self._audio_interim_transcript:
            return self._audio_transcript + " " + self._audio_interim_transcript
        return self._audio_transcript

    async def _on_stt_event(self, ev: stt.SpeechEvent) -> None:
        if ev.type == stt.SpeechEventType.VAD_FINALIZE_EMPTY:
            # the provider proved the finalize of the segment that began at this onset ended
            # with no text; only an exact, unambiguous segment of the pending turn is closed
            self._retire_empty_vad_burst(ev.finalize_onset)
            return

        if ev.type == stt.SpeechEventType.FINALIZED_UNTIL:
            if ev.speech_end_time is not None:
                self._on_finalized_until(ev.speech_end_time)
            return

        if (
            ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT
            and ev.alternatives
            and ev.alternatives[0].text
            and self._consume_late_final(ev)
        ):
            return

        if (
            ev.speech_end_time is None
            and self._stt_aligned_transcript
            and ev.alternatives
            and ev.alternatives[0].end_time > 0
            and self._input_started_at is not None
        ):
            speech_end_time = self._input_started_at + ev.alternatives[0].end_time
            if speech_end_time <= ev.created_at:
                ev = replace(ev, speech_end_time=speech_end_time)

        # Collect provider-known STT ids for this user turn. The actual attribute
        # is written once when the user_turn span ends (see _on_end_of_turn), to
        # avoid ordering issues with span creation.
        if ev.request_id and ev.request_id not in self._stt_request_ids:
            self._stt_request_ids.append(ev.request_id)

        if (
            self._turn_detection_mode == "manual"
            and self._user_turn_committed
            and (
                self._end_of_turn_task is None
                or self._end_of_turn_task.done()
                or ev.type == stt.SpeechEventType.INTERIM_TRANSCRIPT
            )
        ):
            # ignore transcript for manual turn detection when user turn already committed
            # and EOU task is done or this is an interim transcript
            return

        if (
            ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT
            and ev.alternatives
            and ev.alternatives[0].text
        ):
            self._mark_turn_transcribed()
            # whenever there is a final transcript when the gate is off
            # fall back to vad interruption for the rest of the turn:
            # - late STT transcript during backchannel boundary
            # - late STT transcript when no overlap speech has been detected
            if self._agent_speaking and not self._transcript_gate_active:
                self._hooks.interruption_by_audio_activity_enabled = True

        if ev.type != stt.SpeechEventType.RECOGNITION_USAGE and self._transcript_gate_active:
            segment = self._held_segments.attribute(ev, speaking=self._speaking)
            # Unaligned providers may omit wall-clock timestamps. Take the VAD timing of the
            # ended segment the final was attributed to.
            if (
                segment is not None
                and ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT
                and ev.alternatives
                and matches_ignore_words_exactly(
                    ev.alternatives[0].text, self._session.options.interruption_ignore_words
                )
                and ev.speech_start_time is None
                and ev.speech_end_time is None
                and not self._stt_aligned_transcript
                and not self._speaking
                and (segment_end := segment.end or self._last_speaking_time) is not None
                and self._agent_speech_started_at is not None
                and self._agent_speech_started_at <= segment.start <= segment_end <= ev.created_at
            ):
                held = replace(ev, speech_start_time=segment.start, speech_end_time=segment_end)
                self._held_segments.adopt(ev, held)
                ev = held
            logger.trace("holding STT event during agent speech", extra={"event": ev.type})
            self._transcript_buffer.append(ev)
            self._recompute_turn_owner()
            return

        if self._held_segments.cleared_clock or self._held_segments.cleared_span:
            self._restore_retired_turn_clock(
                ev, self._held_segments.attribute(ev, speaking=self._speaking)
            )
        self._process_stt_event(ev)

    def _restore_segment_clock(self, segment: _HeldSegment) -> None:
        self._speech_start_time = segment.start
        if self._last_speaking_time is None and segment.end is not None:
            # without it the final's arrival is taken as the end of speech
            self._last_speaking_time = segment.end

    def _restore_retired_turn_clock(
        self, ev: stt.SpeechEvent, segment: _HeldSegment | None
    ) -> None:
        """Give a final that reaches the turn the clock its segment lost to a backchannel verdict.

        A final that is replayed or arrives after the gate closed was not a pending candidate
        when the clock was retired; without this the turn would start with no speech time at all.
        A newer onset has set its own clock, which is left alone.
        """
        held = self._held_segments
        if (
            segment is None
            or ev.type != stt.SpeechEventType.FINAL_TRANSCRIPT
            or not ev.alternatives
            or not ev.alternatives[0].text
        ):
            return
        if held.cleared_clock and self._speech_start_time is None:
            self._restore_segment_clock(segment)
            held.cleared_clock = False
        if held.cleared_span and self._user_turn_start is None:
            self._ensure_user_turn_span(start_time=segment.start)
            held.cleared_span = False

    def _process_stt_event(self, ev: stt.SpeechEvent) -> None:
        has_stt_end_time = bool(
            len(ev.alternatives) > 0
            and ev.alternatives[0].end_time > 0
            and self._input_started_at is not None
        )
        now = time.time()
        stt_last_speaking_time = (
            min(ev.alternatives[0].end_time + self._input_started_at, now)
            if has_stt_end_time and self._input_started_at is not None
            else now
        )
        # Prefer the provider's speaking time when there is no VAD anchor to beat:
        # no VAD at all, or the VAD missed this segment. In STT turn detection the
        # provider owns the turn boundary, so its timestamp wins there too
        # one issue to note: without `end_time` the estimate collapses to `now`
        # which would report a ~0 transcription_delay for STT mode.
        use_stt_speaking_time = (
            self._vad is None
            or self._last_speaking_time is None
            or (self._turn_detection_mode == "stt" and has_stt_end_time)
        )
        if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
            transcript = ev.alternatives[0].text
            language = ev.alternatives[0].language
            confidence = ev.alternatives[0].confidence

            self._update_last_language(language, transcript)

            self._final_transcript_received.set()
            if not transcript:
                return

            # what was said so far, for whoever the hook asks, includes these words also when no
            # interim announced them
            self._audio_interim_transcript = transcript
            self._hooks.on_final_transcript(
                ev,
                speaking=self._speaking
                if (self._vad is not None) or self._turn_detection_mode == "stt"
                else None,
            )
            if self._session.amd is not None:
                self._session.amd._on_transcript(transcript)

            extra: dict[str, Any] = {
                "lk.pii.user_transcript": transcript,
                "language": self._last_language,
            }
            if self._last_speaking_time:
                extra["transcript_delay"] = time.time() - self._last_speaking_time
            logger.debug("received user transcript", extra=extra)

            bounds = self._resolve_final_span(ev)
            if isinstance(bounds, tuple):
                self._close_empty_bursts_before(bounds)
            late_ack = self._is_late_ack_final(ev, transcript)
            if not late_ack and is_given(ev.transcript_span):
                # providers without spans keep the VAD-owned turn start they always had
                self._anchor_turn_to_first_final(ev)
            self._record_final_transcript_time()
            if isinstance(bounds, tuple):
                if self._turn_final_spans is None:
                    self._turn_final_spans = []
                self._turn_final_spans.append(bounds)
            if not self._audio_transcript:
                self._transcript_span = bounds
            elif isinstance(self._transcript_span, tuple) and isinstance(bounds, tuple):
                self._transcript_span = (
                    min(self._transcript_span[0], bounds[0]),
                    max(self._transcript_span[1], bounds[1]),
                )
            elif is_given(self._transcript_span) or is_given(bounds):
                self._transcript_span = None
            self._audio_transcript += f" {transcript}"
            self._audio_transcript = self._audio_transcript.lstrip()
            self._final_transcript_confidence.append(confidence)
            transcript_changed = self._audio_transcript != self._audio_preflight_transcript
            if transcript_changed and self._audio_preflight_transcript:
                transcript_changed = not self._hooks.on_final_after_preflight(
                    self._audio_preflight_transcript, self._audio_transcript
                )
            self._audio_interim_transcript = ""
            self._audio_preflight_transcript = ""

            if use_stt_speaking_time:
                self._last_speaking_time = stt_last_speaking_time

            if self._user_turn_start is None and self._stt_aligned_transcript:
                # no onset opened this turn: the final's words carry when they were spoken
                start = ev.speech_start_time
                if start is None and self._input_started_at is not None:
                    # only a start the provider really gave: a final that carries just an
                    # end time has start_time 0, which is "unknown", not the stream's start
                    alt = ev.alternatives[0]
                    words = alt.words
                    if alt.start_time > 0:
                        start = self._input_started_at + alt.start_time
                    elif words and utils.is_given(words[0].start_time):
                        start = self._input_started_at + words[0].start_time
                if start is not None and start <= stt_last_speaking_time:
                    self._ensure_user_turn_span(start_time=start)

            # check user turn limit after accumulating transcript
            self._check_user_turn_limit(transcript)

            self._final_since_agent_overlap_segment = True
            self._agent_overlap_segment_unfinalized = False
            if late_ack:
                # merged into the turn in progress: it neither starts a generation nor commits
                # a turn by itself; the segment that is running owns the turn
                self._late_ack_waiting = True
                if not self._speaking:
                    self._arm_late_ack_wait()
                return
            self._clear_late_ack_wait()
            self._post_agent_vad_segment_start = None

            if self._vad_base_turn_detection or self._user_turn_committed:
                if transcript_changed:
                    self._hooks.on_preemptive_generation(
                        _PreemptiveGenerationInfo(
                            new_transcript=self._audio_transcript,
                            transcript_confidence=(
                                sum(self._final_transcript_confidence)
                                / len(self._final_transcript_confidence)
                                if self._final_transcript_confidence
                                else 0
                            ),
                            started_speaking_at=self._speech_start_time,
                            trigger_source="final_transcript",
                        )
                    )

                if not self._speaking:
                    chat_ctx = self._hooks.retrieve_chat_ctx().copy()
                    self._run_eou_detection(
                        chat_ctx,
                        trigger="stt",
                    )

        elif ev.type == stt.SpeechEventType.PREFLIGHT_TRANSCRIPT:
            self._hooks.on_interim_transcript(
                ev,
                speaking=self._speaking
                if (self._vad is not None) or self._turn_detection_mode == "stt"
                else None,
            )
            transcript = ev.alternatives[0].text
            language = ev.alternatives[0].language
            confidence = ev.alternatives[0].confidence

            self._update_last_language(language, transcript)

            if not transcript:
                return

            logger.debug(
                "received user preflight transcript",
                extra={"lk.pii.user_transcript": transcript, "language": self._last_language},
            )

            # A secondary recognizer can speculate, but its text is not a primary
            # interim and must never be promoted to final during session shutdown.
            unconfirmed = (ev.alternatives[0].metadata or {}).get("preflight_unconfirmed") is True
            if not unconfirmed:
                # Existing primary-provider preflights retain their old behavior.
                self._record_final_transcript_time()
                self._audio_interim_transcript = transcript
                self._audio_interim_received_at = ev.created_at
            # Preflight includes all previously committed transcripts.
            self._audio_preflight_transcript = (self._audio_transcript + " " + transcript).lstrip()

            if use_stt_speaking_time:
                self._last_speaking_time = stt_last_speaking_time

            if self._turn_detection_mode != "manual" or self._user_turn_committed:
                confidence_vals = list(self._final_transcript_confidence) + [confidence]
                self._hooks.on_preemptive_generation(
                    _PreemptiveGenerationInfo(
                        new_transcript=self._audio_preflight_transcript,
                        trigger_source="preflight",
                        transcript_confidence=sum(confidence_vals) / len(confidence_vals),
                        started_speaking_at=self._speech_start_time,
                    )
                )

        elif ev.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
            self._hooks.on_interim_transcript(
                ev,
                speaking=self._speaking
                if (self._vad is not None) or self._turn_detection_mode == "stt"
                else None,
            )
            self._audio_interim_transcript = ev.alternatives[0].text
            self._audio_interim_received_at = ev.created_at

            if self._audio_preflight_transcript and self._audio_interim_transcript:
                if self._hooks.on_preflight_stale(
                    _PreflightStaleInfo(new_transcript=self._current_transcript.lstrip())
                ):
                    # nothing is left to match: the next final must start a new generation
                    self._audio_preflight_transcript = ""

        elif ev.type == stt.SpeechEventType.END_OF_SPEECH and self._turn_detection_mode == "stt":
            with tracer.use_span(self._ensure_user_turn_span()):
                self._hooks.on_end_of_speech(None)

            # STT EOT changes user state from speaking to listening without updating VAD internal states
            # VAD EOS will also skip updating user state from listening (STT enforced) to listening (VAD detected)
            # and user state won't be updated until a new VAD SOS is received
            # reset VAD so that incorrect end of turn from STT can be corrected by VAD interruption
            # if user is still speaking (an immediate VAD SOS will interrupt the agent)
            if self._vad:
                if self._vad_speech_started:
                    if self._vad_stream is not None:
                        self._vad_stream.flush()
                    else:
                        self._update_vad(self._vad)

                    logger.warning(
                        "stt end of speech received while vad is still in a speech segment, "
                        "flushing vad",
                        extra={
                            "vad_speech_start_time": self._speech_start_time,
                            "flushed": self._vad_stream is not None,
                        },
                    )

            self._speaking = False
            self._user_turn_committed = True

            # always use STT speaking time since turn detection mode is set to STT. we would want
            # alignment here since _last_speaking_time is used for turn detection timing
            if ev.speech_end_time is not None:
                # clamped like the other anchors: a provider clock running ahead would
                # otherwise push the anchor into the future and extend `extra_sleep`,
                # delaying the turn commit by the skew
                self._last_speaking_time = min(ev.speech_end_time, now)
            else:
                # use an implied version computed based on either word timestamps or current time
                self._last_speaking_time = stt_last_speaking_time

            chat_ctx = self._hooks.retrieve_chat_ctx().copy()
            self._run_eou_detection(
                chat_ctx,
                trigger="stt",
            )

        elif ev.type == stt.SpeechEventType.START_OF_SPEECH and self._turn_detection_mode == "stt":
            # If the plugin provided a server onset timestamp, use it;
            # otherwise fall back to message arrival time.
            if self._speech_start_time is None:
                self._speech_start_time = ev.speech_start_time or time.time()

            with tracer.use_span(self._ensure_user_turn_span(start_time=self._speech_start_time)):
                self._hooks.on_start_of_speech(None, speech_start_time=self._speech_start_time)

            self._speaking = True
            self._last_speaking_time = stt_last_speaking_time
            self._pending_interim_deadline = None

            if self._end_of_turn_task is not None:
                self._end_of_turn_task.cancel()

    # region: finals that reach a turn after it was committed

    def _consume_late_final(self, ev: stt.SpeechEvent) -> bool:
        """Record a final whose audio belongs to an already committed turn, as its own message.

        Words the reply to that turn was made without (see `_reanswer_skip_reason`) are
        recorded the same way and also get a reply that replaces it. Either way it never touches the pending turn: no transcript, held segment, late-ack
        state, end-of-turn timer or interruption is involved. A final whose audio cannot be tied
        to a committed turn or to a position before the pending turn is left to the normal path.
        """
        span = ev.transcript_span
        turns = list(self._confirmed_turns.values()) if self._confirmed_turns else []
        active = self._active_vad_speech_started_at
        owner: _ConfirmedTurn | None = None
        own_span: tuple[float, float] | None = None

        if isinstance(span, tuple):
            if active is not None and span[0] >= active:
                return False
            for turn in reversed(turns):
                if any(seg[0] <= span[1] and span[0] <= seg[1] for seg in turn.segments):
                    owner, own_span = turn, span
                    break
            if owner is None:
                # the record of its turn is gone: a final that ended before everything the
                # pending turn has seen cannot belong to it
                # a final that ended before the last committed turn did cannot be audio of the
                # pending turn, whether or not that turn's record is still kept
                firsts = [b[0] for b in self._completed_vad_bursts or ()]
                if active is not None:
                    firsts.append(active)
                confirmed_end = self._last_confirmed_end
                if (
                    confirmed_end is None
                    or span[1] > confirmed_end
                    or (firsts and span[1] > min(firsts))
                ):
                    return False
                own_span = span
        elif span is None and ev.finalize_onset is not None:
            for turn in reversed(turns):
                matches = [seg for seg in turn.segments if seg[0] == ev.finalize_onset]
                if len(matches) == 1:
                    owner, own_span = turn, matches[0]
                    break
            if owner is None:
                return False
        else:
            return False

        if own_span is None:
            return False

        overflow: float | None = None
        if owner is not None:
            # only sounds that began after this turn ended count as new: a burst that was open
            # when the turn was committed and closed afterwards still carries its old start.
            # The turn record stays open so later records of the same turn keep their reference.
            new_sounds = [b[0] for b in self._completed_vad_bursts or () if b[0] >= owner.end]
            if active is not None and active >= owner.end:
                new_sounds.append(active)
            if new_sounds:
                overflow = own_span[1] - min(new_sounds)
                if overflow > LATE_FINAL_NEW_SOUND_MARGIN + _LATE_FINAL_MARGIN_EPSILON:
                    logger.info(
                        "late final routed as new turn",
                        extra={
                            "turn_id": owner.turn_id,
                            "span": own_span,
                            "overflow": round(overflow, 3),
                        },
                    )
                    return False

        # same end rule as a committed turn: the segments of its own turn, else the pending ones
        pool = owner.segments if owner is not None else list(self._completed_vad_bursts or ())
        own_span = _extend_span_end(own_span, pool)
        restore_end: float | None = None
        if (
            owner is not None
            and owner.stretched_end is not None
            and owner.original_end is not None
            and owner.stretched_end > own_span[0]
        ):
            # the turn's message end was stretched over this late final's audio: take it back
            restore_end = max(owner.original_end, own_span[0])
            owner.stretched_end = restore_end if restore_end > owner.original_end else None

        skipped = self._reanswer_skip_reason(ev.alternatives[0].text, owner, own_span)
        if skipped is None and owner is not None:
            reply_state = self._hooks.on_late_final_reanswer(
                ev,
                turn_id=owner.turn_id,
                span=own_span,
                restore_end=restore_end,
                reply_heard=owner.reply_started_at is not None,
            )
            if reply_state is not None:
                owner.reanswered = True
                # interims held during the reply are earlier versions of these words
                kept: deque[stt.SpeechEvent] = deque()
                for held in self._transcript_buffer:
                    if held.type in (
                        stt.SpeechEventType.INTERIM_TRANSCRIPT,
                        stt.SpeechEventType.PREFLIGHT_TRANSCRIPT,
                    ):
                        self._held_segments.release(held)
                    else:
                        kept.append(held)
                self._transcript_buffer = kept
                logger.info(
                    "late final routed as re-answer",
                    extra={"turn_id": owner.turn_id, "span": own_span, "reason": reply_state},
                )
                return True
            skipped = "reply_not_replaceable"

        logger.info(
            "late final recorded as its own message",
            extra={
                "turn_id": owner.turn_id if owner else None,
                "span": own_span,
                "overflow": round(overflow, 3) if overflow is not None else None,
                "reanswer_skipped": skipped,
            },
        )
        self._hooks.on_late_final(
            ev,
            turn_id=owner.turn_id if owner is not None else None,
            span=own_span,
            restore_end=restore_end,
        )
        return True

    def _reanswer_skip_reason(
        self, transcript: str, owner: _ConfirmedTurn | None, span: tuple[float, float]
    ) -> str | None:
        """Why a late final must not be answered again; None when it may be."""
        if owner is None:
            return "no_owner_turn"
        if not self._vad_base_turn_detection:
            return "turn_detection"
        if owner.turn_id != self._last_reply_turn_id:
            return "newer_turn"
        if owner.reanswered:
            return "already_reanswered"
        if (
            self._speaking
            or self._active_vad_speech_started_at is not None
            or self._audio_transcript
            or any(burst[0] >= owner.end for burst in self._completed_vad_bursts or ())
            or any(
                held.type == stt.SpeechEventType.FINAL_TRANSCRIPT
                for held in self._transcript_buffer
            )
        ):
            return "user_turn_pending"
        # provider timestamps can run well past the audio they transcribe: the words end no later
        # than the turn's own VAD segments they overlap (a sound begun after the turn is already
        # covered by "user_turn_pending")
        heard_end = max(
            (end for start, end in owner.segments if start <= span[1] and span[0] <= end),
            default=span[1],
        )
        if owner.reply_started_at is not None and min(span[1], heard_end) > owner.reply_started_at:
            return "spoken_during_reply"
        ignore_words = self._session.options.interruption_ignore_words or []
        if matches_ignore_words_exactly(transcript, [*ignore_words, *_FILLER_WORDS]):
            return "ignore_words"
        words, committed = (
            _normalize_preflight_transcript(text).replace("?", "").replace("\uff1f", "")
            for text in (transcript, owner.text)
        )
        if words in committed:
            return "already_in_turn"
        return None

    def _on_finalized_until(self, until: float) -> None:
        if self._stt_watermark is None or until > self._stt_watermark:
            self._stt_watermark = until
        for turn_id, turn in list((self._confirmed_turns or {}).items()):
            if turn.end <= until:
                self._close_confirmed_turn(turn_id)

    def _close_confirmed_turn(self, turn_id: int) -> None:
        if self._confirmed_turns is not None:
            self._confirmed_turns.pop(turn_id, None)
        self._hooks.on_turn_released(turn_id)

    def _record_confirmed_turn(
        self,
        info: _EndOfTurnInfo,
        bursts: list[tuple[float, float]],
        final_spans: list[tuple[float, float]],
        original_end: float | None = None,
    ) -> None:
        """Remember a committed reply turn while a final of its audio may still arrive."""
        turn_id = info.turn_id
        if turn_id is None or not info.normal_turn:
            return
        self._last_reply_turn_id = turn_id
        if not is_given(info.transcript_span):
            return
        segments = bursts or final_spans
        if not segments:
            self._hooks.on_turn_released(turn_id)
            return
        end = max([b[1] for b in segments] + [s[1] for s in final_spans])
        if self._last_confirmed_end is None or end > self._last_confirmed_end:
            self._last_confirmed_end = end
        if self._stt_watermark is not None and self._stt_watermark >= end:
            self._hooks.on_turn_released(turn_id)
            return
        if self._confirmed_turns is None:
            self._confirmed_turns = {}
        while len(self._confirmed_turns) >= _MAX_CONFIRMED_TURNS:
            oldest = next(iter(self._confirmed_turns))
            logger.warning("dropping the oldest confirmed turn record", extra={"turn_id": oldest})
            self._close_confirmed_turn(oldest)
        stretched = (
            isinstance(info.transcript_span, tuple)
            and original_end is not None
            and info.transcript_span[1] > original_end
        )
        self._confirmed_turns[turn_id] = _ConfirmedTurn(
            turn_id,
            list(segments),
            end,
            original_end=original_end if stretched else None,
            stretched_end=info.transcript_span[1] if stretched else None,  # type: ignore[index]
            text=info.new_transcript,
        )

    # endregion

    def _burst_has_text(self, burst: tuple[float, float]) -> bool:
        return any(
            span[0] <= burst[1] and burst[0] <= span[1] for span in self._turn_final_spans or ()
        )

    def _segment_for_onset(self, onset: float) -> tuple[float, float] | None:
        """The one ended VAD segment of the pending turn that began at `onset`, if unambiguous."""
        matches = [b for b in self._completed_vad_bursts or () if b[0] == onset]
        return matches[0] if len(matches) == 1 else None

    def _resolve_final_span(self, ev: stt.SpeechEvent) -> NotGivenOr[tuple[float, float] | None]:
        """The call-clock span of a final's audio.

        A final with no span of its own takes the VAD segment its finalize onset names, when
        that segment is unique; anything else stays unknown.
        """
        span = ev.transcript_span
        if span is None and ev.finalize_onset is not None:
            return self._segment_for_onset(ev.finalize_onset)
        return span

    def _close_empty_bursts_before(self, span: tuple[float, float]) -> None:
        """A final with its own span proves the segments that ended before it had no text.

        The stream emits finals in audio order, so a text-less segment that ended before this
        final's audio started will never get one.
        """
        for burst in list(self._completed_vad_bursts or ()):
            if burst[1] < span[0] and not self._burst_has_text(burst):
                self._retire_empty_vad_burst(burst[0])

    def _retire_empty_vad_burst(self, start: float | None) -> None:
        """Take back everything an ended VAD segment with no text left behind."""
        bursts = self._completed_vad_bursts
        if start is None or not bursts:
            return
        matches = [b for b in bursts if b[0] == start]
        if len(matches) != 1:
            return
        burst = matches[0]
        if self._burst_has_text(burst):
            return

        held_segment = self._held_segments.find(start)
        if held_segment is not None and held_segment.finalized:
            return
        owned_turn = self._user_turn_start == start
        bursts.remove(burst)

        if held_segment is not None:
            held_segment.empty_finalized = True
            self._recompute_turn_owner()

        next_start = next(
            (burst_start for burst_start, _ in bursts if burst_start > start),
            self._active_vad_speech_started_at,
        )
        if not self._audio_transcript:
            if self._speech_start_time == start or self._speech_clock_burst == start:
                self._speech_start_time = next_start
                self._speech_clock_burst = next_start
            if self._user_turn_start == start:
                self._end_user_turn_span()
            if owned_turn and self._user_turn_start is None and next_start is not None:
                self._ensure_user_turn_span(start_time=next_start)
                self._held_segments.cleared_span = False

        # the late-acknowledgement bookkeeping saw this segment start and end
        if self._post_agent_vad_segment_start == start:
            self._post_agent_vad_segment_start = next(
                (b[0] for b in bursts if b[0] > start), self._active_vad_speech_started_at
            )
        if start in self._overlap_unfinalized_bursts:
            # every overlapped segment still waiting for text keeps the flag up; only the
            # last one to go takes it down
            self._overlap_unfinalized_bursts -= {start}
            if not self._overlap_unfinalized_bursts:
                self._agent_overlap_segment_unfinalized = False
        self._hooks.on_empty_vad_segment_retired(start)

    def _anchor_turn_to_first_final(self, ev: stt.SpeechEvent) -> None:
        """Move a provisional VAD onset only when a newer burst supplied the text."""
        turn_start = self._user_turn_start
        completed_bursts = self._completed_vad_bursts
        if (
            turn_start is None
            or self._audio_transcript
            or not completed_bursts
            or self._held_segments.segments
            or self._final_transcript_clock_suppressed
        ):
            return

        start, end = ev.speech_start_time, ev.speech_end_time
        if self._stt_aligned_transcript and (input_start := self._input_started_at) is not None:
            alt = ev.alternatives[0]
            if start is None and alt.start_time >= 0 and alt.end_time > 0:
                start = input_start + alt.start_time
            if end is None and alt.end_time > 0:
                end = input_start + alt.end_time
        if start is None or end is None or not start <= end <= ev.created_at or end < turn_start:
            return

        # Use the earliest burst covered by the final. This also preserves an
        # earlier burst when a late final spans both sides of a VAD pause.
        for burst_start, burst_end in completed_bursts:
            if burst_start >= turn_start and burst_start <= end and start <= burst_end:
                break
        else:
            active_start = self._active_vad_speech_started_at
            if active_start is None or not turn_start <= active_start <= end:
                return
            burst_start = active_start

        if burst_start > turn_start:
            self._end_user_turn_span()
            self._ensure_user_turn_span(start_time=burst_start)

    @utils.log_exceptions(logger=logger)
    async def _on_vad_event(self, ev: vad.VADEvent) -> None:
        if ev.type == vad.VADEventType.START_OF_SPEECH:
            speech_start_time = time.time() - ev.speech_duration - ev.inference_duration
            self._active_vad_speech_started_at = speech_start_time
            if not self._vad_speech_started:
                self._speech_start_time = speech_start_time
                self._speech_clock_burst = speech_start_time
                self._vad_speech_started = True

            self._on_vad_segment_started(speech_start_time)
            self._cancel_transcription_timeout()

            with tracer.use_span(self._ensure_user_turn_span(start_time=speech_start_time)):
                self._hooks.on_start_of_speech(ev, speech_start_time=speech_start_time)

            self._speaking = True

            if self._turn_detector_stream is not None:
                self._turn_detector_stream.cancel_inference()
            self._turn_detector_prediction_fut = None
            self._turn_detector_flushed = False

            self._pending_interim_deadline = None
            if self._end_of_turn_task is not None:
                self._end_of_turn_task.cancel()

            if self._session.amd is not None:
                self._session.amd._on_user_speech_started()

        elif ev.type == vad.VADEventType.INFERENCE_DONE:
            self._hooks.on_vad_inference_done(ev)

            # for metrics, get the "earliest" signal of speech as possible
            if ev.raw_accumulated_speech > 0.0:
                self._last_speaking_time = time.time()

                if self._speech_start_time is None:
                    self._speech_start_time = time.time() - ev.raw_accumulated_speech
                    self._speech_clock_burst = self._active_vad_speech_started_at
                if self._speaking and self._turn_detector_prediction_fut is not None:
                    if self._turn_detector_stream is not None:
                        self._turn_detector_stream.cancel_inference()
                    self._turn_detector_prediction_fut = None

            if ev.raw_accumulated_silence >= MIN_SILENCE_DURATION_MS / 1000 and self._speaking:
                if (
                    self._turn_detector_stream is not None
                    and self._turn_detector_prediction_fut is None
                ):
                    self._turn_detector_prediction_fut = self._turn_detector_stream.predict()

        elif ev.type == vad.VADEventType.END_OF_SPEECH:
            vad_speech_started = self._vad_speech_started
            self._vad_finalize_start = (
                self._active_vad_speech_started_at if vad_speech_started else None
            )
            try:
                with tracer.use_span(self._ensure_user_turn_span()):
                    self._hooks.on_end_of_speech(ev)
            finally:
                self._vad_finalize_start = None

            if self._vad_segment_overlaps_agent:
                self._vad_segment_overlaps_agent = False
                if not self._final_since_agent_overlap_segment:
                    self._agent_overlap_segment_unfinalized = True
                    if self._active_vad_speech_started_at is not None:
                        self._overlap_unfinalized_bursts |= {self._active_vad_speech_started_at}
            speech_end_time = time.time() - ev.silence_duration - ev.inference_duration
            if (
                self._stt is not None
                and (burst_start := self._active_vad_speech_started_at) is not None
            ):
                if self._completed_vad_bursts is None:
                    self._completed_vad_bursts = deque(maxlen=64)
                self._completed_vad_bursts.append((burst_start, speech_end_time))
            self._active_vad_speech_started_at = None
            self._vad_speech_started = False
            self._speaking = False
            self._last_speaking_time = speech_end_time

            # A committed turn clears _vad_speech_started before its late VAD EOS arrives.
            if self._stt_pipeline is not None and vad_speech_started:
                self._arm_transcription_timeout(
                    ev.speech_duration,
                    delay=ev.silence_duration + ev.inference_duration,
                )

            if self._vad_base_turn_detection or (
                self._turn_detection_mode == "stt" and self._user_turn_committed
            ):
                chat_ctx = self._hooks.retrieve_chat_ctx().copy()
                self._run_eou_detection(chat_ctx, trigger="vad")

            if self._session.amd is not None:
                self._session.amd._on_user_speech_ended(ev.silence_duration)

    def _on_overlap_speech_event(self, ev: inference.OverlappingSpeechEvent) -> None:
        # every verdict is terminal for its overlap, including one the cooldown then ignores
        self._overlap_open = False

        if self._backchannel_boundary_active and not ev.is_interruption:
            logger.trace(
                "ignoring backchannel event during backchannel boundary cooldown, falling back to vad"
            )
            return

        # The verdict belongs to the overlap that started at overlap_started_at, even when it
        # lands after a newer overlap started or after the agent stopped.
        segment = (
            self._held_segments.find(ev.overlap_started_at)
            if self._transcript_gate_active or ev.overlap_started_at is not None
            else None
        )
        if segment is not None and not ev.agent_ended:
            segment.verdict = "interruption" if ev.is_interruption else "backchannel"

        if ev.is_interruption and self._transcript_gate_active:
            self._flush_held_transcripts(
                resolved_at=ev.detected_at,
                vad_speech_started_at=ev.overlap_started_at,
            )
        elif self._transcript_gate_active:
            self._trim_held_transcripts(
                resolved_at=ev.detected_at,
                vad_speech_started_at=self._active_vad_speech_started_at,
            )
        else:
            self._recompute_turn_owner()

        # only honor the verdict while this turn's overlap is unresolved so a late verdict
        # can't leak into the next turn; an interruption supersedes a prior backchannel
        if self._overlap_in_current_turn and not ev.agent_ended:
            self._turn_backchannel_over_agent = not ev.is_interruption
            # clear the backchannel audio, but only between segments — else we'd clip a real turn
            if not ev.is_interruption and not self._speaking:
                self._hooks.on_backchannel_confirmed()

    def _on_missing_eot_prediction(self) -> None:
        if self._turn_detector_flushed:
            if not self._turn_detector_late_prediction_warned:
                self._turn_detector_late_prediction_warned = True
                logger.warning(
                    "transcript arrives after turn has been committed. consider raising `min_delay` in the "
                    "endpointing options to accommodate a slow stt. subsequent "
                    "occurrences will log at debug level.",
                )
            else:
                logger.debug("stt transcript arrived after a turn flush, skipping eot prediction")
        else:
            logger.debug("no eot inference request in flight, skipping eot prediction")

    # region: late acknowledgement merge

    def _on_vad_segment_started(self, started_at: float) -> None:
        interval = self._last_agent_speech_interval
        during_agent = self._agent_speaking or (
            interval is not None and interval[0] <= started_at <= interval[1]
        )
        # a new segment: the previous bounded wait no longer applies, VAD EOS re-arms it
        self._cancel_late_ack_timer()
        if during_agent:
            self._vad_segment_overlaps_agent = True
            self._final_since_agent_overlap_segment = False
        elif self._post_agent_vad_segment_start is None:
            self._post_agent_vad_segment_start = started_at

    def _is_late_ack_final(self, ev: stt.SpeechEvent, transcript: str) -> bool:
        """Whether a final is an ack-only transcript of audio from the agent's last speech that
        reached us only after the agent stopped and the user began a newer VAD segment."""
        if not self._vad_base_turn_detection or self._vad is None or self._agent_speaking:
            return False
        interval = self._last_agent_speech_interval
        newer_start = self._post_agent_vad_segment_start
        if interval is None or newer_start is None or newer_start < interval[1]:
            return False
        if self._audio_transcript and not self._late_ack_waiting:
            # real text is already in the turn: the ack just appends to it
            return False

        ignore_words = self._session.options.interruption_ignore_words
        if not ignore_words or not matches_ignore_words_exactly(transcript, ignore_words):
            return False

        alt = ev.alternatives[0]
        timestamped = alt.start_time > 0 and self._input_started_at is not None
        stt_timestamp = "absent"
        audio_start = 0.0
        if timestamped and self._input_started_at is not None:
            audio_start = self._input_started_at + alt.start_time
            # a provider clock that restarted (e.g. an internal reconnect without advancing the
            # time offset) maps the audio to an implausible wall-clock time
            implausible = audio_start > time.time() or audio_start < interval[0] - 10.0
            stt_timestamp = "unreliable" if implausible else "reliable"
        # the VAD bookkeeping must always agree; a plausible STT timestamp only narrows the
        # decision, so a wrong time base can turn the merge off (the old behavior), never on
        # a further ack while one is already merged is part of the same overlap segment, whose
        # first final cleared the unfinalized flag
        late = self._agent_overlap_segment_unfinalized or self._late_ack_waiting
        if late and stt_timestamp == "reliable":
            late = interval[0] <= audio_start <= interval[1] and audio_start < newer_start

        if late:
            logger.info(
                "late_ack_merged_into_turn",
                extra={
                    "user_speaking": self._speaking,
                    "stt_timestamp": stt_timestamp,
                    "since_agent_speech_end": time.time() - interval[1],
                    "max_wait": self._endpointing.max_delay,
                },
            )
        return late

    def _arm_late_ack_wait(self) -> None:
        """Bound the wait for the running segment's own final: after `max_delay` the turn is
        evaluated anyway and the merged ack text is committed, never dropped."""
        self._cancel_late_ack_timer()
        if self._agent_speaking:
            return  # re-armed when the agent's speech ends
        self._late_ack_wait_timer = asyncio.get_running_loop().call_later(
            self._endpointing.max_delay, self._on_late_ack_wait_expired
        )

    def _on_late_ack_wait_expired(self) -> None:
        self._late_ack_wait_timer = None
        if not self._late_ack_waiting or self._speaking or self._agent_speaking:
            return
        self._late_ack_waiting = False
        self._run_eou_detection(self._hooks.retrieve_chat_ctx().copy(), trigger="vad")

    def _cancel_late_ack_timer(self) -> None:
        if self._late_ack_wait_timer is not None:
            self._late_ack_wait_timer.cancel()
            self._late_ack_wait_timer = None

    def _clear_late_ack_wait(self) -> None:
        self._late_ack_waiting = False
        self._cancel_late_ack_timer()

    # endregion

    async def _wait_for_pending_interim(self) -> None:
        """Give speech that is so far only an interim a bounded time to become final.

        Committing now would leave that speech out of the turn. Its final replaces the waiting
        end-of-turn task, which then commits the whole transcript; without one, the turn is
        committed as it is when the deadline passes.
        """
        if self._pending_interim_hold <= 0 or not self._audio_interim_transcript:
            return

        if self._pending_interim_deadline is None:
            # an interim left this long without a final is not going to get one
            if time.time() - self._audio_interim_received_at > _STALE_INTERIM_AGE:
                return
            self._pending_interim_deadline = time.monotonic() + self._pending_interim_hold

        remaining = self._pending_interim_deadline - time.monotonic()
        if remaining <= 0:
            return

        logger.debug("holding end of turn for a pending transcript", extra={"max_wait": remaining})
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._closing.wait(), timeout=remaining)

    def _run_eou_detection(
        self,
        chat_ctx: llm.ChatContext,
        *,
        trigger: Literal["vad", "stt", "manual"],
        skip_reply: bool = False,
    ) -> None:
        if self._stt and not self._audio_transcript and self._turn_detection_mode != "manual":
            # stt enabled but no transcript yet
            return

        if trigger == "vad" and self._late_ack_waiting and self._audio_transcript:
            # only a late ack is in the turn so far: the segment that just ended has not
            # delivered its own final yet, committing now would answer the ack alone
            self._arm_late_ack_wait()
            return

        chat_ctx = chat_ctx.copy()
        if self._audio_transcript:
            chat_ctx.add_message(role="user", content=self._audio_transcript)

        turn_detector = (
            (
                self._turn_detector_stream
                if isinstance(self._turn_detector, _StreamingTurnDetector)
                else self._turn_detector
            )
            if self._turn_detection_mode != "manual"
            and (self._audio_transcript or isinstance(self._turn_detector, _StreamingTurnDetector))
            else None  # disable EOU model if manual turn detection enabled
        )

        @utils.log_exceptions(logger=logger)
        async def _bounce_eou_task(
            last_speaking_time: float | None = None,
            last_final_transcript_time: float | None = None,
            speech_start_time: float | None = None,
            transcript_clock_suppressed: bool = False,
        ) -> None:
            endpointing_delay = self._endpointing.min_delay
            user_turn_span = self._ensure_user_turn_span()

            end_of_turn_probability: float | None = None
            unlikely_threshold: float | None = None
            backchannel_threshold: float | None = None

            # a turn already held for a pending transcript was evaluated before the hold
            # began; neither the detector nor the endpointing delay may outlast its deadline
            held_until = self._pending_interim_deadline if trigger != "manual" else None

            if turn_detector is not None and held_until is None:
                if not await turn_detector.supports_language(self._last_language):
                    logger.info("Turn detector does not support language %s", self._last_language)
                else:
                    with (
                        tracer.use_span(user_turn_span),
                        tracer.start_as_current_span("eou_detection") as eou_detection_span,
                    ):
                        from_cache = False
                        prediction_event: TurnDetectionEvent | None = None
                        if isinstance(turn_detector, _StreamingTurnDetectorStream):
                            fut = self._turn_detector_prediction_fut
                            if fut is None:
                                if trigger == "stt":
                                    self._on_missing_eot_prediction()
                            else:
                                from_cache = fut.done()
                                prediction_timeout = turn_detector.prediction_timeout
                                done, _ = await asyncio.wait([fut], timeout=prediction_timeout)
                                if fut in done and not fut.cancelled():
                                    prediction_event = fut.result()
                                    end_of_turn_probability = (
                                        prediction_event.end_of_turn_probability
                                    )
                                    unlikely_threshold = await turn_detector.unlikely_threshold(
                                        self._last_language
                                    )
                                    backchannel_threshold = (
                                        await turn_detector.backchannel_threshold(
                                            self._last_language
                                        )
                                    )
                                else:
                                    logger.warning(
                                        "eot prediction timed out, committing without a prediction",
                                        extra={"timeout": prediction_timeout},
                                    )
                                    turn_detector.cancel_inference(timed_out=True)
                                    self._turn_detector_prediction_fut = None
                        else:
                            try:
                                end_of_turn_probability = await turn_detector.predict_end_of_turn(
                                    chat_ctx,
                                )
                                unlikely_threshold = await turn_detector.unlikely_threshold(
                                    self._last_language
                                )
                            except Exception:
                                logger.exception("Error predicting end of turn")

                        if (
                            end_of_turn_probability is not None
                            and unlikely_threshold is not None
                            and end_of_turn_probability < unlikely_threshold
                        ):
                            endpointing_delay = self._endpointing.max_delay

                        eou_span_attributes: dict[str, Any] = {
                            trace_types.ATTR_CHAT_CTX: json.dumps(
                                llm.ChatContext(chat_ctx.items[-_EOU_MAX_HISTORY_TURNS:])
                                .copy(
                                    exclude_function_call=True,
                                    exclude_instructions=True,
                                    exclude_empty_message=True,
                                    exclude_handoff=True,
                                    exclude_config_update=True,
                                )
                                .to_dict(
                                    exclude_audio=True,
                                    exclude_image=True,
                                    exclude_timestamp=True,
                                    exclude_metrics=True,
                                )
                            ),
                            trace_types.ATTR_EOU_DELAY: endpointing_delay,
                            trace_types.ATTR_EOU_LANGUAGE: self._last_language or "",
                            trace_types.ATTR_EOU_SOURCE: trigger,
                            trace_types.ATTR_EOU_FROM_CACHE: from_cache,
                        }
                        if end_of_turn_probability is not None:
                            eou_span_attributes[trace_types.ATTR_EOU_PROBABILITY] = (
                                end_of_turn_probability
                            )
                        if unlikely_threshold is not None:
                            eou_span_attributes[trace_types.ATTR_EOU_UNLIKELY_THRESHOLD] = (
                                unlikely_threshold
                            )
                        eou_detection_span.set_attributes(eou_span_attributes)
                        logger.debug(
                            "eot prediction",
                            extra={
                                "probability": end_of_turn_probability,
                                "unlikely_threshold": unlikely_threshold,
                                "endpointing_delay": endpointing_delay,
                                "language": self._last_language or "",
                                "trigger": trigger,
                                "from_cache": from_cache,
                            },
                        )

                        if (
                            end_of_turn_probability is not None
                            and unlikely_threshold is not None
                            and (
                                prediction_event is None
                                or prediction_event is not self._last_emitted_prediction
                            )
                        ):
                            self._last_emitted_prediction = prediction_event
                            inference_duration = (
                                prediction_event.inference_duration
                                if prediction_event is not None
                                and prediction_event.inference_duration is not None
                                else 0.0
                            )
                            # end of speech -> prediction receive time
                            delay = (
                                time.time() - last_speaking_time
                                if last_speaking_time is not None
                                else 0.0
                            )
                            self._hooks.on_eot_prediction(
                                EotPredictionEvent(
                                    probability=end_of_turn_probability,
                                    threshold=unlikely_threshold,
                                    inference_duration=inference_duration,
                                    delay=delay,
                                )
                            )
                            # surface the backchannel opportunity whenever it clears its
                            # threshold, regardless of end-of-turn; AgentActivity decides
                            # whether to acknowledge mid-turn or let it lead the reply
                            backchannel_probability = (
                                prediction_event.backchannel_probability
                                if prediction_event is not None
                                else None
                            )
                            if (
                                backchannel_probability is not None
                                and backchannel_threshold is not None
                                and backchannel_probability >= backchannel_threshold
                            ):
                                self._hooks.on_agent_backchannel_opportunity(
                                    _AgentBackchannelOpportunityEvent(
                                        probability=backchannel_probability,
                                        threshold=backchannel_threshold,
                                        end_of_turn_probability=end_of_turn_probability,
                                        end_of_turn_threshold=unlikely_threshold,
                                        language=self._last_language,
                                    )
                                )
                        if (
                            prediction_event is not None
                            and prediction_event.detection_delay is not None
                        ):
                            eou_detection_span.set_attribute(
                                trace_types.ATTR_EOU_DETECTION_DELAY,
                                prediction_event.detection_delay,
                            )

            endpointing_delay = self._apply_adaptive_endpointing_multiplier(endpointing_delay)
            extra_sleep = endpointing_delay
            if last_speaking_time:
                extra_sleep += last_speaking_time - time.time()
            if held_until is not None:
                extra_sleep = min(extra_sleep, held_until - time.monotonic())
            delay_completed = False
            if extra_sleep > 0:
                try:
                    await asyncio.wait_for(self._closing.wait(), timeout=extra_sleep)
                except asyncio.TimeoutError:
                    delay_completed = True
                    pass

            # a manual commit has already taken the interim into the transcript
            if trigger != "manual":
                await self._wait_for_pending_interim()

            confidence_avg = (
                sum(self._final_transcript_confidence) / len(self._final_transcript_confidence)
                if self._final_transcript_confidence
                else 0
            )

            # sometimes, we can't calculate the metrics because VAD was unreliable or
            # the speaking anchor is stale/out-of-order (see issue #6093). in this case,
            # we just ignore the calculation, it's better than providing likely wrong values
            metrics = _compute_end_of_turn_metrics(
                speech_start_time=None if transcript_clock_suppressed else speech_start_time,
                last_speaking_time=last_speaking_time,
                last_final_transcript_time=last_final_transcript_time,
                now=time.time(),
            )
            turn_id = self._next_turn_id
            self._next_turn_id += 1
            turn_span = self._transcript_span
            original_end = turn_span[1] if isinstance(turn_span, tuple) else None
            if isinstance(turn_span, tuple) and self._turn_final_spans:
                # the turn's last final (latest end) decides how far its end can stretch
                last = max(self._turn_final_spans, key=lambda sp: sp[1])
                extended = _extend_span_end(last, self._completed_vad_bursts or ())
                if extended[1] > turn_span[1]:
                    turn_span = (turn_span[0], extended[1])
            turn_info = _EndOfTurnInfo(
                skip_reply=skip_reply,
                new_transcript=self._audio_transcript,
                turn_id=turn_id,
                transcript_span=turn_span,
                transcript_confidence=confidence_avg,
                metrics=metrics,
                transcript_clock_suppressed=transcript_clock_suppressed,
                backchannel_over_agent=self._turn_backchannel_over_agent,
            )
            self._pending_interim_deadline = None
            committed = self._hooks.on_end_of_turn(turn_info)
            if committed:
                self._record_confirmed_turn(
                    turn_info,
                    list(self._completed_vad_bursts or ()),
                    list(self._turn_final_spans or ()),
                    original_end,
                )
                self._turn_final_spans = None
                logger.debug(
                    "user turn committed",
                    extra={
                        "last_speaking_time": last_speaking_time,
                        "last_final_transcript_time": last_final_transcript_time,
                        "speech_start_time": speech_start_time,
                        "delay_completed": delay_completed,
                        "source": trigger,
                        "end_of_turn_probability": end_of_turn_probability,
                        "unlikely_threshold": unlikely_threshold,
                    },
                )
                user_turn_span.set_attributes(
                    {
                        trace_types.ATTR_USER_TRANSCRIPT: self._audio_transcript,
                        trace_types.ATTR_TRANSCRIPT_CONFIDENCE: confidence_avg,
                        trace_types.ATTR_TRANSCRIPTION_DELAY: metrics.transcription_delay or 0,
                        trace_types.ATTR_END_OF_TURN_DELAY: metrics.end_of_turn_delay or 0,
                    }
                )
                if self._stt_request_ids:
                    user_turn_span.set_attribute(
                        trace_types.ATTR_PROVIDER_REQUEST_IDS, self._stt_request_ids
                    )
                user_turn_span.end()
                self._user_turn_span = None
                self._user_turn_start = None
                self._stt_request_ids = []
                self._reset_transcription_timeout()
                # the held segments' clock went into this turn
                self._held_segments.reset()
                self._completed_vad_bursts = None

                # clear the transcript if the user turn was committed
                self._audio_transcript = ""
                self._transcript_span = NOT_GIVEN
                self._final_transcript_confidence = []
                self._last_final_transcript_time = None
                self._clear_late_ack_wait()
                self._agent_overlap_segment_unfinalized = False
                # concurrent user speech might have changed it
                # only reset if there is no new speech
                if self._last_speaking_time == last_speaking_time:
                    self._speech_start_time = None
                    self._vad_speech_started = False
                    self._last_speaking_time = None
                    self._post_agent_vad_segment_start = None

                if self._turn_detector_stream is not None:
                    self._turn_detector_stream.flush(reason="turn committed")
                    self._turn_detector_prediction_fut = None
                    self._turn_detector_flushed = True

            # reset turn-scoped barge-in state once per logical turn (commit or drop)
            self._turn_backchannel_over_agent = False
            self._overlap_in_current_turn = False
            self._final_transcript_clock_suppressed = False
            self._user_turn_committed = False
            # the end-of-turn evaluation is over, committed or dropped: nothing waits any more
            self._clear_late_ack_wait()

        if self._end_of_turn_task is not None:
            # TODO(theomonnom): disallow cancel if the extra sleep is done
            self._end_of_turn_task.cancel()
        # copy the last_speaking_time before awaiting (the value can change)
        self._end_of_turn_task = asyncio.create_task(
            _bounce_eou_task(
                self._last_speaking_time,
                self._last_final_transcript_time,
                self._user_turn_start,
                self._final_transcript_clock_suppressed,
            )
        )

    def _should_advance_final_transcript_clock(self) -> bool:
        if self._last_speaking_time is None:
            return True
        if self._speaking:
            return True
        return time.time() - self._last_speaking_time <= self._endpointing.max_delay

    def _record_final_transcript_time(self) -> None:
        if not self._should_advance_final_transcript_clock():
            self._final_transcript_clock_suppressed = True
        self._last_final_transcript_time = time.time()

    def _check_user_turn_limit(self, transcript: str) -> None:
        """Check if the user turn exceeds configured limits.
        Called when a final transcript event is received."""
        opts = self._session.options.turn_handling["user_turn_limit"]
        max_words = opts.get("max_words")
        max_duration = opts.get("max_duration")

        if max_words is None and max_duration is None:
            return

        now = time.time()
        if self._turn_tracker.started_at is None:
            self._turn_tracker.started_at = self._speech_start_time or now

        words = self._word_tokenizer.tokenize(transcript)
        self._turn_tracker.words += len(words)
        self._turn_tracker.transcript = f"{self._turn_tracker.transcript} {transcript}".strip()

        duration = now - self._turn_tracker.started_at
        time_exceeded = max_duration is not None and duration >= max_duration
        words_exceeded = max_words is not None and self._turn_tracker.words >= max_words

        if not time_exceeded and not words_exceeded:
            return

        ev = UserTurnExceededEvent(
            transcript=self._current_transcript,
            accumulated_transcript=self._turn_tracker.transcript,
            accumulated_word_count=self._turn_tracker.words,
            duration=duration,
        )
        self._hooks.on_user_turn_exceeded(ev)

    @utils.log_exceptions(logger=logger)
    async def _stt_consumer(
        self,
        event_ch: aio.Chan[stt.SpeechEvent],
        old_pipeline: _STTPipeline | None,
        old_consumer: asyncio.Task[None] | None,
    ) -> None:
        """Consume STT events from the pump. Swapped on handoff."""

        if old_pipeline is not None:
            await old_pipeline.aclose()

        if old_consumer is not None:
            await aio.cancel_and_wait(old_consumer)

        async for ev in event_ch:
            await self._on_stt_event(ev)

    @utils.log_exceptions(logger=logger)
    async def _vad_task(
        self,
        vad: vad.VAD,
        audio_input: AsyncIterable[rtc.AudioFrame],
        task: asyncio.Task[None] | None,
    ) -> None:
        if task is not None:
            await aio.cancel_and_wait(task)

        stream = vad.stream()
        self._vad_stream = stream

        @utils.log_exceptions(logger=logger)
        async def _forward() -> None:
            async for frame in audio_input:
                stream.push_frame(frame)

        forward_task = asyncio.create_task(_forward())

        try:
            async for ev in stream:
                await self._on_vad_event(ev)
        finally:
            await aio.cancel_and_wait(forward_task)
            await stream.aclose()
            if self._vad_stream is stream:
                self._vad_stream = None

            # reset the speaking state to prevent stuck user speaking state during handoff
            if self._speaking:
                with tracer.use_span(self._ensure_user_turn_span()):
                    self._hooks.on_end_of_speech(None)
                self._speaking = False
                self._vad_speech_started = False
                if self._late_ack_waiting and not self._closing.is_set():
                    # no VAD end of speech will arrive for the interrupted segment
                    self._arm_late_ack_wait()
            self._active_vad_speech_started_at = None

    @utils.log_exceptions(logger=logger)
    async def _interruption_task(
        self,
        interruption_detection: inference.AdaptiveInterruptionDetector,
        audio_input: AsyncIterable[inference.InterruptionDataFrameType],
        task: asyncio.Task[None] | None,
    ) -> None:
        if task is not None:
            await aio.cancel_and_wait(task)

        stream = interruption_detection.stream()

        @utils.log_exceptions(logger=logger)
        async def _forward() -> None:
            async for frame in audio_input:
                stream.push_frame(frame)

        forward_task = asyncio.create_task(_forward())

        try:
            async for ev in stream:
                self._hooks.on_overlap_speech(ev)
        except APIError:
            # avoid already emitted error from the stream
            return
        finally:
            await aio.cancel_and_wait(forward_task)
            await stream.aclose()
            if self._interruption_ch is audio_input:
                self._flush_held_transcripts()

    def _cancel_transcription_timeout(self) -> None:
        if (handle := getattr(self, "_transcription_timeout_handle", None)) is not None:
            handle.cancel()
            self._transcription_timeout_handle = None

    def _reset_transcription_timeout(self) -> None:
        self._cancel_transcription_timeout()
        self._turn_speech_duration = 0.0
        self._turn_transcript_received = False

    def _mark_turn_transcribed(self) -> None:
        self._turn_transcript_received = True
        self._cancel_transcription_timeout()

    def _arm_transcription_timeout(self, speech_duration: float, *, delay: float) -> None:
        timeout = self._session.options.transcription_timeout
        if timeout is None or self._turn_transcript_received:
            return

        self._turn_speech_duration += speech_duration
        self._cancel_transcription_timeout()
        remaining_timeout = max(0.0, timeout - delay)
        self._transcription_timeout_handle = asyncio.get_running_loop().call_later(
            remaining_timeout, self._on_transcription_timeout
        )

    def _on_transcription_timeout(self) -> None:
        self._transcription_timeout_handle = None
        if self._user_turn_start is None or self._turn_transcript_received:
            return

        self._hooks.on_transcription_timeout(
            speech_duration=self._turn_speech_duration, turn_start=self._user_turn_start
        )

    def _ensure_user_turn_span(self, start_time: float | None = None) -> trace.Span:
        if self._user_turn_span and self._user_turn_span.is_recording():
            return self._user_turn_span

        if start_time is None:
            start_time = time.time()
        start_time_ns = int(start_time * 1_000_000_000)
        self._user_turn_span = tracer.start_span("user_turn", start_time=start_time_ns)

        if self._user_turn_start is None:
            self._user_turn_start = start_time

        if (room_io := self._session._room_io) and room_io.linked_participant:
            _set_participant_attributes(self._user_turn_span, room_io.linked_participant)

        # add STT model/provider attributes
        if self._stt_model:
            self._user_turn_span.set_attribute(
                trace_types.ATTR_GEN_AI_REQUEST_MODEL, self._stt_model
            )
        if self._stt_provider:
            self._user_turn_span.set_attribute(
                trace_types.ATTR_GEN_AI_PROVIDER_NAME, self._stt_provider
            )

        return self._user_turn_span

    def _end_user_turn_span(self) -> None:
        if self._user_turn_span is not None and self._user_turn_span.is_recording():
            self._user_turn_span.end()
        self._user_turn_span = None
        self._user_turn_start = None
