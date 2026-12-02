"""Playout prebuffer of _ParticipantAudioOutput.

The first prebuffer_ms of each answer is collected before playback starts. After the source
runs dry mid-answer, reprime_ms controls whether the next audio is also collected. The test
source drains on the event loop clock so its queue and the flush timers share virtual time.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from livekit import rtc
from livekit.agents import utils
from livekit.agents.voice.room_io import _output as output_module
from livekit.agents.voice.room_io._output import _ParticipantAudioOutput

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

SR = 24000
PRE_MS = 100


class _ClockAudioSource:
    """rtc.AudioSource stand-in: the queue drains with the monotonic clock."""

    def __init__(self, *_args, **_kwargs) -> None:
        self.captured: list[tuple[float, rtc.AudioFrame]] = []
        self._end = 0.0

    @property
    def queued_duration(self) -> float:
        return max(0.0, self._end - asyncio.get_running_loop().time())

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        now = asyncio.get_running_loop().time()
        self.captured.append((now, frame))
        self._end = max(self._end, now) + frame.duration

    def clear_queue(self) -> None:
        self._end = 0.0

    async def wait_for_playout(self) -> None:
        await asyncio.sleep(self.queued_duration)


def _make(monkeypatch, *, prebuffer_ms: int = PRE_MS, reprime_ms: int = 0, fade_out_ms: int = 0):
    monkeypatch.setattr(output_module.rtc, "AudioSource", _ClockAudioSource)
    out = _ParticipantAudioOutput(
        room=object(),
        sample_rate=SR,
        num_channels=1,
        track_publish_options=None,
        prebuffer_ms=prebuffer_ms,
        reprime_ms=reprime_ms,
        fade_out_ms=fade_out_ms,
    )
    out._subscribed_fut.set_result(None)
    return out, out._audio_source


def _frame(ms: int = 50) -> rtc.AudioFrame:
    n = SR * ms // 1000
    data = np.full(n, 1000, dtype=np.int16).tobytes()
    return rtc.AudioFrame(data=data, sample_rate=SR, num_channels=1, samples_per_channel=n)


def _played(source: _ClockAudioSource) -> float:
    return sum(f.duration for _, f in source.captured)


async def _settle(seconds: float = 0.02) -> None:
    await asyncio.sleep(seconds)


async def _stop(out, task) -> None:
    if out._flush_task and not out._flush_task.done():
        await asyncio.wait_for(out._flush_task, 2)
    await utils.aio.cancel_and_wait(task)


async def test_off_forwards_immediately(monkeypatch) -> None:
    out, source = _make(monkeypatch, prebuffer_ms=0)
    task = asyncio.create_task(out._forward_audio())
    await out.capture_frame(_frame())
    await _settle()
    assert source.captured
    await _stop(out, task)


async def test_burst_starts_without_waiting(monkeypatch) -> None:
    out, source = _make(monkeypatch)
    task = asyncio.create_task(out._forward_audio())
    out._prebuffer_max_wait_s = 3600
    for _ in range(4):  # 200ms arrives at once
        await out.capture_frame(_frame())
    await _settle()
    assert source.captured
    await _stop(out, task)


async def test_trickle_waits_for_audio_length_not_longer(monkeypatch) -> None:
    out, source = _make(monkeypatch)
    task = asyncio.create_task(out._forward_audio())
    t0 = asyncio.get_running_loop().time()
    await out.capture_frame(_frame())
    await _settle(0.06)
    assert out.playback_state().paused
    assert source.captured == []  # 50ms collected < 100ms
    await out.capture_frame(_frame())
    await out.capture_frame(_frame())
    await _settle()
    assert source.captured
    assert not out.playback_state().paused
    assert source.captured[0][0] - t0 >= 0.06
    await _stop(out, task)


async def test_short_answer_flush_is_prompt_and_complete(monkeypatch) -> None:
    out, source = _make(monkeypatch)
    task = asyncio.create_task(out._forward_audio())
    await out.capture_frame(_frame(30))
    await _settle()
    assert source.captured == []
    out._prebuffer_max_wait_s = 3600
    out.flush()
    await _settle()
    assert source.captured
    assert _played(source) == pytest.approx(0.03, abs=0.001)
    await _stop(out, task)


async def test_mid_answer_exhaustion_collects_again_without_loss(monkeypatch, caplog) -> None:
    import logging

    from livekit.agents.log import logger as lk_logger

    caplog.set_level(logging.INFO, logger=lk_logger.name)
    out, source = _make(monkeypatch, reprime_ms=PRE_MS)
    task = asyncio.create_task(out._forward_audio())
    for _ in range(4):
        await out.capture_frame(_frame())
    await _settle()
    first = _played(source)
    assert first >= PRE_MS / 1000

    await asyncio.sleep(source.queued_duration + 0.05)  # really runs dry
    assert source.queued_duration == 0.0
    await out.capture_frame(_frame())  # one late frame, 50ms
    await _settle(0.03)
    assert _played(source) == first  # held, not played as a short blip

    await out.capture_frame(_frame())
    await out.capture_frame(_frame())
    out.flush()
    await _settle()
    assert _played(source) == pytest.approx(0.35, abs=0.001)  # 200ms + 150ms, none lost
    waits = [m for m in caplog.messages if "playout_prebuffer_wait" in m]
    assert len(waits) == 2  # the first collect and the mid-answer refill
    assert "since_dry_ms=-1" in waits[0] and "since_dry_ms=-1" not in waits[1]
    await _stop(out, task)


async def test_mid_answer_dry_plays_first_frame_immediately_by_default(monkeypatch, caplog) -> None:
    import logging

    from livekit.agents.log import logger as lk_logger

    caplog.set_level(logging.INFO, logger=lk_logger.name)
    out, source = _make(monkeypatch)
    task = asyncio.create_task(out._forward_audio())
    try:
        for _ in range(4):
            await out.capture_frame(_frame())
        await _settle()
        first = _played(source)
        assert first >= PRE_MS / 1000

        await asyncio.sleep(source.queued_duration + 0.05)
        assert source.queued_duration == 0.0
        await out.capture_frame(_frame())
        await _settle()
        assert _played(source) == pytest.approx(first + 0.05, abs=0.001)
    finally:
        await _stop(out, task)

    waits = [message for message in caplog.messages if "playout_prebuffer_wait" in message]
    assert len(waits) == 1
    assert "since_dry_ms=-1" in waits[0]


async def test_stalled_provider_is_released_after_bounded_wait(monkeypatch) -> None:
    out, source = _make(monkeypatch)
    out._prebuffer_max_wait_s = 0.05
    task = asyncio.create_task(out._forward_audio())
    await out.capture_frame(_frame())
    await asyncio.sleep(0.15)
    assert _played(source) > 0  # released although under 100ms
    await _stop(out, task)


async def test_pause_then_one_frame_then_resume_does_not_bypass_buffer(monkeypatch) -> None:
    out, source = _make(monkeypatch)
    task = asyncio.create_task(out._forward_audio())
    out.pause()
    await out.capture_frame(_frame())
    await _settle()
    out.resume()
    await _settle(0.05)
    assert source.captured == []  # 50ms < 100ms: still collecting after resume

    await out.capture_frame(_frame())
    await out.capture_frame(_frame())
    out.flush()
    await _settle()
    assert _played(source) == pytest.approx(0.15, abs=0.001)  # nothing lost
    await _stop(out, task)


async def test_pause_during_hold_waits_for_resume(monkeypatch) -> None:
    out, source = _make(monkeypatch)
    task = asyncio.create_task(out._forward_audio())
    await out.capture_frame(_frame())
    await _settle()
    out.pause()
    await out.capture_frame(_frame())
    await out.capture_frame(_frame())  # enough, but paused
    await _settle()
    assert source.captured == []
    out.resume()
    out.flush()
    await _settle()
    assert _played(source) == pytest.approx(0.15, abs=0.001)
    await _stop(out, task)


async def test_clear_and_flush_during_hold_then_next_answer_is_clean(monkeypatch) -> None:
    out, source = _make(monkeypatch)
    finished = []
    out.on("playback_finished", finished.append)
    task = asyncio.create_task(out._forward_audio())
    await out.capture_frame(_frame())
    await _settle()
    out.clear_buffer()
    out.flush()
    await _settle(0.05)
    assert source.captured == []  # held audio dropped, none leaked
    assert len(finished) == 1 and finished[0].interrupted
    assert out._buffered_samples == 0 and not out._flush_requested

    # next answer behaves like a fresh one: held, then played whole
    await out.capture_frame(_frame())
    await _settle(0.03)
    assert source.captured == []
    await out.capture_frame(_frame())
    await out.capture_frame(_frame())
    out.flush()
    await _settle()
    assert _played(source) == pytest.approx(0.15, abs=0.001)
    await _stop(out, task)


async def test_pause_flush_clear_then_immediate_resume_drops_old_frame(monkeypatch) -> None:
    out, source = _make(monkeypatch)
    finished = []
    out.on("playback_finished", finished.append)
    task = asyncio.create_task(out._forward_audio())
    await out.capture_frame(_frame())
    await _settle()  # the frame is being held, then pause arrives during the hold
    out.pause()
    await _settle()
    # flush releases the hold; the forwarder now waits for resume. clear and resume then
    # arrive back to back, before the playout task has moved the interruption generation.
    out.flush()
    await _settle()
    out.clear_buffer()
    out.resume()
    await _settle(0.05)
    assert source.captured == []  # nothing of the old answer reaches the source
    assert len(finished) == 1 and finished[0].interrupted

    await out.capture_frame(_frame())
    await out.capture_frame(_frame())
    await out.capture_frame(_frame())
    out.flush()
    await _settle()
    assert _played(source) == pytest.approx(0.15, abs=0.001)  # next answer plays whole
    await _stop(out, task)


@pytest.mark.parametrize("target_ms", [275, 500])
@pytest.mark.parametrize("refill", [False, True])
async def test_exact_target_starts_without_more_input(monkeypatch, target_ms, refill) -> None:
    out, source = _make(monkeypatch, prebuffer_ms=0 if refill else target_ms, reprime_ms=target_ms)
    task = asyncio.create_task(out._forward_audio())
    try:
        if refill:
            await out.capture_frame(_frame(50))
            await _settle()
            await asyncio.sleep(source.queued_duration + 0.01)
        before = len(source.captured)
        await out.capture_frame(_frame(target_ms))
        await _settle()
        assert len(source.captured) > before
    finally:
        await _stop(out, task)


async def test_clear_partial_first_frame_finishes_segment_once(monkeypatch) -> None:
    out, source = _make(monkeypatch)
    finished = []
    out.on("playback_finished", finished.append)
    await out.capture_frame(_frame(20))
    out.clear_buffer()
    out.clear_buffer()
    out.flush()
    event = await asyncio.wait_for(out.wait_for_playout(), timeout=1)
    assert finished == [event]
    assert event.interrupted and event.playback_position == 0
    assert not source.captured


async def test_refill_suspends_transcript_through_interrupt(monkeypatch) -> None:
    from livekit.agents.voice.transcription.synchronizer import TranscriptSynchronizer

    from .fake_io import FakeTextOutput

    out, source = _make(monkeypatch, reprime_ms=200)
    sync = TranscriptSynchronizer(next_in_chain_audio=out, next_in_chain_text=FakeTextOutput())
    sync.audio_output.on_attached()
    sync.text_output.on_attached()
    task = asyncio.create_task(out._forward_audio())
    try:
        await sync.audio_output.capture_frame(_frame(100))
        await asyncio.sleep(0.12)
        assert source.queued_duration == 0
        assert out.playback_state().paused
        assert sync._buffering  # the source ran dry before any subsequent frame arrived
        await sync.text_output.capture_text("unheard words ")
        await asyncio.sleep(0.3)
        assert sync._impl.synchronized_transcript == ""
        sync.text_output.flush()
        sync.audio_output.clear_buffer()
        sync.audio_output.flush()
        event = await asyncio.wait_for(sync.audio_output.wait_for_playout(), timeout=2)
        assert event.interrupted and not event.synchronized_transcript
    finally:
        await _stop(out, task)
        await sync.aclose()


async def test_clear_partial_frame_rotates_transcript_once(monkeypatch) -> None:
    from livekit.agents.voice.transcription.synchronizer import TranscriptSynchronizer

    from .fake_io import FakeTextOutput

    out, _ = _make(monkeypatch)
    sync = TranscriptSynchronizer(next_in_chain_audio=out, next_in_chain_text=FakeTextOutput())
    sync.audio_output.on_attached()
    sync.text_output.on_attached()
    try:
        await sync.audio_output.capture_frame(_frame(20))
        await sync.text_output.capture_text("old answer ")
        sync.audio_output.clear_buffer()
        rotation = sync._rotate_segment_atask
        assert rotation is not None
        await sync.barrier()
        sync.text_output.flush()
        assert not sync._impl.text_input_ended
        await sync.text_output.capture_text("next answer ")
        sync.audio_output.flush()
        assert sync._rotate_segment_atask is rotation
        await sync.barrier()
    finally:
        await sync.aclose()


async def test_resume_after_pause_keeps_clock_stopped_until_audio_returns(monkeypatch) -> None:
    out, source = _make(monkeypatch, reprime_ms=100)
    states = []
    out.on("playback_buffering", states.append)
    task = asyncio.create_task(out._forward_audio())
    try:
        await out.capture_frame(_frame(200))
        await _settle()
        out.pause()
        await _settle()
        assert source.queued_duration == 0
        out.resume()
        assert states == [True]
        await out.capture_frame(_frame(100))
        await _settle()
        assert states == [True, False]
        out.flush()
    finally:
        await _stop(out, task)


async def test_interrupt_counts_only_played_pause_fade(monkeypatch) -> None:
    out, source = _make(monkeypatch, prebuffer_ms=0, fade_out_ms=50)
    progress = []
    out.on("playback_progressed", progress.append)
    cleared = []
    clear_queue = source.clear_queue

    def record_clear():
        cleared.append(source.queued_duration)
        clear_queue()

    monkeypatch.setattr(source, "clear_queue", record_clear)
    task = asyncio.create_task(out._forward_audio())
    try:
        await out.capture_frame(_frame(200))
        await asyncio.sleep(0.02)
        out.pause()
        await asyncio.sleep(0.005)
        assert 0 < source.queued_duration < 0.05
        out.clear_buffer()
        out.flush()
        event = await asyncio.wait_for(out.wait_for_playout(), timeout=1)
        assert event.interrupted
        before_fade, remaining_fade = cleared
        expected = 0.2 - before_fade + source.captured[-1][1].duration - remaining_fade
        assert event.playback_position == pytest.approx(expected, abs=0.001)
        assert sum(run.duration for run in progress) == pytest.approx(expected, abs=0.001)
        assert out._source_discarded_duration == 0
        assert out._fade_in_remaining == 0
    finally:
        await _stop(out, task)


async def test_refill_clock_resumes_before_capture_returns(monkeypatch) -> None:
    out, source = _make(monkeypatch, prebuffer_ms=0, reprime_ms=50)
    task = asyncio.create_task(out._forward_audio())
    released = asyncio.Event()
    try:
        await out.capture_frame(_frame(50))
        await asyncio.sleep(0.06)
        assert out._refilling
        original_capture = source.capture_frame

        async def slow_capture(frame):
            await original_capture(frame)
            await released.wait()

        monkeypatch.setattr(source, "capture_frame", slow_capture)
        await out.capture_frame(_frame(50))
        await asyncio.sleep(0.01)
        assert not out._refilling
        await asyncio.sleep(0.05)
        assert out._refilling
        released.set()
        out.flush()
    finally:
        released.set()
        await _stop(out, task)


@pytest.mark.parametrize("first_ms", [10, 50])
async def test_partial_clear_then_capture_through_proxy_waits_for_new_playout(
    monkeypatch, first_ms
) -> None:
    from livekit.agents.voice.io import _AudioSinkProxy

    out, _ = _make(monkeypatch, prebuffer_ms=100)
    proxy = _AudioSinkProxy(out)
    task = asyncio.create_task(out._forward_audio())
    try:
        await proxy.capture_frame(_frame(first_ms))
        if first_ms == 50:
            await _settle()
        proxy.clear_buffer()
        first = await proxy.wait_for_playout()
        assert first.interrupted and first.playback_position == 0
        await proxy.capture_frame(_frame(50))
        proxy.flush()
        second = await asyncio.wait_for(proxy.wait_for_playout(), timeout=1)
        assert not second.interrupted
        assert second.playback_position == pytest.approx(0.05)
    finally:
        await _stop(out, task)


async def test_clear_from_playback_started_discards_current_frame(monkeypatch) -> None:
    out, source = _make(monkeypatch)
    out.once("playback_started", lambda _: out.clear_buffer())
    task = asyncio.create_task(out._forward_audio())
    try:
        await out.capture_frame(_frame(100))
        event = await asyncio.wait_for(out.wait_for_playout(), timeout=1)
        assert event.interrupted and event.playback_position == 0
        assert not source.captured
        assert not out._first_frame_event.is_set()
        await out.capture_frame(_frame(100))
        out.flush()
        event = await asyncio.wait_for(out.wait_for_playout(), timeout=1)
        assert not event.interrupted and event.playback_position == pytest.approx(0.1)
    finally:
        await _stop(out, task)


async def test_buffering_listener_can_flush_then_pause_at_release(monkeypatch) -> None:
    out, source = _make(monkeypatch, prebuffer_ms=100)
    out._prebuffer_max_wait_s = 60
    starts = []
    out.on("playback_started", starts.append)
    task = asyncio.create_task(out._forward_audio())
    out.on("playback_buffering", lambda waiting: out.flush() if waiting else out.pause())
    try:
        await out.capture_frame(_frame(50))
        await _settle()
        assert not out._playback_enabled.is_set()
        assert not source.captured and not starts
        out.resume()
        event = await asyncio.wait_for(out.wait_for_playout(), timeout=1)
        assert event.playback_position == pytest.approx(0.05)
        assert len(starts) == 1
    finally:
        out.resume()
        await _stop(out, task)


async def test_pause_discarding_last_audio_reports_partial_playout(monkeypatch) -> None:
    out, _ = _make(monkeypatch, prebuffer_ms=0)
    task = asyncio.create_task(out._forward_audio())
    try:
        await out.capture_frame(_frame(200))
        await _settle()
        out.pause()
        await _settle()
        out.flush()
        finished = await asyncio.wait_for(out.wait_for_playout(), timeout=1)
        assert finished.interrupted
        assert 0 < finished.playback_position < 0.2
    finally:
        out.resume()
        await _stop(out, task)


async def test_clear_after_text_end_then_complete_text_only_turn(monkeypatch) -> None:
    from livekit.agents.voice.transcription.synchronizer import TranscriptSynchronizer

    from .fake_io import FakeTextOutput

    out, _ = _make(monkeypatch)
    sync = TranscriptSynchronizer(next_in_chain_audio=out, next_in_chain_text=FakeTextOutput())
    sync.audio_output.on_attached()
    sync.text_output.on_attached()
    try:
        await sync.audio_output.capture_frame(_frame(10))
        await sync.text_output.capture_text("old ")
        sync.text_output.flush()
        sync.audio_output.clear_buffer()
        await sync.barrier()
        new_impl = sync._impl
        await sync.text_output.capture_text("text only ")
        sync.text_output.flush()
        sync.audio_output.flush()
        await sync.barrier()
        assert sync._impl is not new_impl
    finally:
        await sync.aclose()
