"""The first frames of a call wait for the callee's subscription.

A speech that is interrupted during that wait is cancelled. The future it waited for belongs to
the whole call: it must survive, or every later speech is cancelled with it and the call stays
silent to its end.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from livekit import rtc
from livekit.agents.voice.room_io import _output as output_module
from livekit.agents.voice.room_io._output import _ParticipantAudioOutput

pytestmark = pytest.mark.unit

SR = 24000


class _AudioSource:
    queued_duration = 0.0

    def __init__(self, *_args, **_kwargs) -> None:
        self.captured: list[rtc.AudioFrame] = []

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        self.captured.append(frame)

    def clear_queue(self) -> None:
        pass

    async def wait_for_playout(self) -> None:
        pass

    async def aclose(self) -> None:
        pass


class _Room:
    """A room whose callee subscribes when ``subscribe`` is set."""

    def __init__(self) -> None:
        self.subscribe = asyncio.Event()
        self.local_participant = self
        self.published = 0

    async def publish_track(self, *_args) -> _Room:
        self.published += 1
        return self

    async def wait_for_subscription(self) -> None:
        await self.subscribe.wait()


def _frame(ms: int = 50) -> rtc.AudioFrame:
    n = SR * ms // 1000
    data = np.full(n, 1000, dtype=np.int16).tobytes()
    return rtc.AudioFrame(data=data, sample_rate=SR, num_channels=1, samples_per_channel=n)


@pytest.fixture
def make_output(monkeypatch):
    monkeypatch.setattr(output_module.rtc, "AudioSource", _AudioSource)
    monkeypatch.setattr(
        output_module.rtc.LocalAudioTrack, "create_audio_track", lambda *_args: object()
    )

    def make(room: _Room, **options) -> _ParticipantAudioOutput:
        return _ParticipantAudioOutput(
            room=room,  # type: ignore[arg-type]
            sample_rate=SR,
            num_channels=1,
            track_publish_options=None,  # type: ignore[arg-type]
            **options,
        )

    return make


async def test_speech_cancelled_before_the_subscription_does_not_silence_the_call(
    make_output,
) -> None:
    room = _Room()
    out = make_output(room)
    started = asyncio.create_task(out.start())

    greeting = asyncio.create_task(out.capture_frame(_frame()))
    await asyncio.sleep(0.01)
    greeting.cancel()  # the callee spoke first
    with pytest.raises(asyncio.CancelledError):
        await greeting

    room.subscribe.set()
    await asyncio.wait_for(started, 1)
    await asyncio.wait_for(out.capture_frame(_frame()), 1)  # the reply
    await asyncio.sleep(0.05)

    assert not out.subscribed.cancelled()
    assert out._audio_source.captured, "the reply was never heard"
    await out.aclose()


async def test_a_call_rings_until_there_is_something_to_hear(make_output) -> None:
    """The publication answers the phone; what is played before the call is active is lost."""
    room, active = _Room(), asyncio.Event()
    room.subscribe.set()
    out = make_output(room, publish_with_first_frame=True, ready_to_play=active.wait)

    await asyncio.wait_for(out.start(), 1)
    await asyncio.sleep(0.01)
    assert room.published == 0

    greeting = asyncio.create_task(out.capture_frame(_frame()))
    await asyncio.sleep(0.01)
    assert room.published == 1
    assert not greeting.done() and not out._audio_source.captured

    active.set()
    await asyncio.wait_for(greeting, 1)
    await out.capture_frame(_frame())
    await asyncio.sleep(0.05)
    assert out._audio_source.captured
    assert room.published == 1
    await out.aclose()


async def test_a_call_can_be_answered_with_nothing_to_hear(make_output) -> None:
    room = _Room()
    room.subscribe.set()
    out = make_output(room, publish_with_first_frame=True)
    await out.start()

    out.publish()
    out.publish()
    await asyncio.wait_for(asyncio.shield(out.subscribed), 1)
    await out.capture_frame(_frame())

    assert room.published == 1
    await out.aclose()


async def test_a_call_that_ends_while_it_is_answered_leaves_nothing_running(make_output) -> None:
    """Whoever waits for the answer waits from the start: the track may never get through."""
    room = _Room()  # nobody ever subscribes
    waits: list[asyncio.Task[None] | None] = []

    async def answered() -> None:
        waits.append(asyncio.current_task())
        await asyncio.Event().wait()

    out = make_output(room, publish_with_first_frame=True, ready_to_play=answered)
    await out.start()
    out.publish()
    await asyncio.sleep(0.01)
    [waiting] = waits
    assert waiting is not None and not waiting.done()

    await asyncio.wait_for(out.aclose(), 1)
    await asyncio.sleep(0)

    assert out._publish_task is not None and out._publish_task.cancelled()
    assert waiting.cancelled()


async def test_nothing_is_played_to_a_call_that_is_active_but_does_not_listen_yet(
    make_output,
) -> None:
    room, active = _Room(), asyncio.Event()
    active.set()
    out = make_output(room, publish_with_first_frame=True, ready_to_play=active.wait)
    await out.start()

    greeting = asyncio.create_task(out.capture_frame(_frame()))
    await asyncio.sleep(0.01)
    assert not greeting.done() and not out._audio_source.captured

    room.subscribe.set()
    await asyncio.wait_for(greeting, 1)
    await out.aclose()


async def test_other_calls_publish_at_the_start(make_output) -> None:
    room = _Room()
    room.subscribe.set()
    out = make_output(room)

    await asyncio.wait_for(out.start(), 1)
    out.publish()
    await asyncio.sleep(0.01)

    assert room.published == 1
    await out.aclose()
