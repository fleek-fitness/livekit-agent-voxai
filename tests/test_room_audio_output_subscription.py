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

    async def publish_track(self, *_args) -> _Room:
        return self

    async def wait_for_subscription(self) -> None:
        await self.subscribe.wait()


def _frame(ms: int = 50) -> rtc.AudioFrame:
    n = SR * ms // 1000
    data = np.full(n, 1000, dtype=np.int16).tobytes()
    return rtc.AudioFrame(data=data, sample_rate=SR, num_channels=1, samples_per_channel=n)


async def test_speech_cancelled_before_the_subscription_does_not_silence_the_call(
    monkeypatch,
) -> None:
    monkeypatch.setattr(output_module.rtc, "AudioSource", _AudioSource)
    monkeypatch.setattr(
        output_module.rtc.LocalAudioTrack, "create_audio_track", lambda *_args: object()
    )
    room = _Room()
    out = _ParticipantAudioOutput(
        room=room,  # type: ignore[arg-type]
        sample_rate=SR,
        num_channels=1,
        track_publish_options=None,  # type: ignore[arg-type]
    )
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
