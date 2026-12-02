from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from typing import NamedTuple

from google.protobuf.json_format import MessageToDict

from livekit import rtc
from livekit.protocol.agent_pb import agent_session as agent_pb

from ... import utils
from ...log import logger
from ...tts._provider_format import (
    ExpressiveTag,
    TranscriptMarkupStripper,
    expression_attribute,
    split_all_markup,
    strip_all_markup,
)
from ...types import (
    ATTRIBUTE_PUBLISH_ON_BEHALF,
    ATTRIBUTE_TRANSCRIPTION_FINAL,
    ATTRIBUTE_TRANSCRIPTION_SEGMENT_ID,
    ATTRIBUTE_TRANSCRIPTION_TRACK_ID,
    TOPIC_TRANSCRIPTION,
    TimedString,
)
from .. import io
from ..transcription import find_micro_track_id


class PlaybackState(NamedTuple):
    """Playhead of a room audio output, in seconds of source audio."""

    position: float
    run_offset: float
    paused: bool


class _ParticipantAudioOutput(io.AudioOutput):
    def __init__(
        self,
        room: rtc.Room,
        *,
        sample_rate: int,
        num_channels: int,
        track_publish_options: rtc.TrackPublishOptions,
        track_name: str = "roomio_audio",
        fade_out_ms: int = 0,
        prebuffer_ms: int = 0,
        reprime_ms: int = 0,
    ) -> None:
        super().__init__(
            label="RoomIO",
            next_in_chain=None,
            sample_rate=sample_rate,
            capabilities=io.AudioOutputCapabilities(pause=True),
        )
        self._room = room
        self._track_name = track_name
        self._lock = asyncio.Lock()
        self._audio_source = rtc.AudioSource(sample_rate, num_channels, queue_size_ms=200)
        self._publish_options = track_publish_options
        self._publication: rtc.LocalTrackPublication | None = None
        self._subscribed_fut = asyncio.Future[None]()

        self._audio_buf = utils.aio.Chan[rtc.AudioFrame | None]()
        self._audio_bstream = utils.audio.AudioByteStream(
            sample_rate, num_channels, samples_per_channel=sample_rate // 20
        )
        # Flush a partial frame before the output runs dry.
        self._refill_timer: asyncio.TimerHandle | None = None
        self._refilling = False
        self._bstream_flush_timer: asyncio.TimerHandle | None = None

        self._flush_task: asyncio.Task[None] | None = None
        self._interrupted_event = asyncio.Event()
        self._forwarding_task: asyncio.Task[None] | None = None

        # voxai: fade-stop support. 0 keeps the stock instant clear_queue
        # behavior bit-for-bit. When >0, a rolling copy of the last captured
        # audio lets us replay the *dropped* queue content as a short gain
        # ramp instead of cutting mid-phoneme.
        self._fade_out_ms = max(0, int(fade_out_ms))
        self._fade_in_ms = 80
        self._sample_rate_hz = sample_rate
        self._num_channels = num_channels
        self._fade_ring: deque[rtc.AudioFrame] = deque()
        self._fade_ring_duration = 0.0
        self._fade_in_remaining = 0  # samples left to ramp in after resume
        self._pause_fade_end: float | None = None
        self._fade_tail_active = False

        # voxai: collect the start of each answer, then optionally collect again after a dry
        # queue. A flush releases whatever is collected; clear_buffer drops it.
        self._prebuffer_s = max(0, int(prebuffer_ms)) / 1000
        self._prebuffer_max_wait_s = max(1.0, self._prebuffer_s * 3)
        self._reprime_s = max(0, int(reprime_ms)) / 1000
        self._reprime_max_wait_s = max(1.0, self._reprime_s * 3)
        self._buffered_samples = 0  # audio sitting in _audio_buf, not yet forwarded
        self._prebuffer_wakeup = asyncio.Event()
        self._flush_requested = False

        self._pushed_duration: float = 0.0
        self._source_pushed_duration: float = 0.0
        self._source_discarded_duration: float = 0.0
        self._tail_discarded = False
        self._interruption_generation = 0

        # the playhead sits at `_source_pushed_duration - queued_duration`; `_dry_at` is when
        # the source runs out if nothing more is pushed, which dates a run that has ended
        self._run_offset: float = 0.0
        self._dry_at: float | None = None

        self._playback_enabled = asyncio.Event()
        self._playback_enabled.set()
        # set only when _forward_audio is neither holding nor submitting a frame
        self._forwarding_idle = asyncio.Event()
        self._forwarding_idle.set()
        # playback_started fires once per segment; a mid-segment pause/resume does not re-arm this
        self._first_frame_event = asyncio.Event()

    async def _publish_track(self) -> None:
        async with self._lock:
            track = rtc.LocalAudioTrack.create_audio_track(self._track_name, self._audio_source)
            self._publication = await self._room.local_participant.publish_track(
                track, self._publish_options
            )
            await self._publication.wait_for_subscription()
            if not self._subscribed_fut.done():
                self._subscribed_fut.set_result(None)

    @property
    def subscribed(self) -> asyncio.Future[None]:
        return self._subscribed_fut

    async def start(self) -> None:
        self._forwarding_task = asyncio.create_task(self._forward_audio())
        await self._publish_track()

    def _set_refilling(self, value: bool) -> None:
        if self._refilling != value:
            self._refilling = value
            self.on_playback_buffering(value)

    def _cancel_refill_timer(self) -> None:
        if self._refill_timer is not None:
            self._refill_timer.cancel()
            self._refill_timer = None

    def _watch_source_drain(self, submitted: float = 0.0) -> None:
        self._cancel_refill_timer()
        if self._flush_requested or self._interrupted_event.is_set():
            return
        remaining = self._audio_source.queued_duration + submitted
        if remaining > 0:
            self._refill_timer = asyncio.get_running_loop().call_later(
                remaining, self._watch_source_drain
            )
        else:
            self._set_refilling(True)

    async def aclose(self) -> None:
        self._cancel_refill_timer()
        if self._bstream_flush_timer:
            self._bstream_flush_timer.cancel()
        if self._flush_task:
            await utils.aio.cancel_and_wait(self._flush_task)
        if self._forwarding_task:
            await utils.aio.cancel_and_wait(self._forwarding_task)

        await self._audio_source.aclose()

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await self._subscribed_fut

        await super().capture_frame(frame)

        if self._flush_task and not self._flush_task.done():
            logger.error("capture_frame called while flush is in progress")
            await self._flush_task

        for f in self._audio_bstream.push(frame.data):
            self._audio_buf.send_nowait(f)
            self._pushed_duration += f.duration
            self._buffered_samples += f.samples_per_channel
        self._arm_bstream_flush()
        self._prebuffer_wakeup.set()

    def flush(self) -> None:
        super().flush()
        self._flush_bstream(force=True)

        if not self._pushed_duration:
            return

        # the answer is complete: release whatever the prebuffer is holding
        self._flush_requested = True
        self._cancel_refill_timer()
        self._prebuffer_wakeup.set()

        if self._flush_task and not self._flush_task.done():
            # shouldn't happen if only one active speech handle at a time
            logger.error("flush called while playback is in progress")
            self._flush_task.cancel()

        self._flush_task = asyncio.create_task(self._wait_for_playout())

    def clear_buffer(self) -> None:
        self._cancel_refill_timer()
        if self._bstream_flush_timer:
            self._bstream_flush_timer.cancel()
            self._bstream_flush_timer = None
        self._audio_bstream.clear()

        if not self._pending_playback_count:
            return
        if not self._source_pushed_duration and not (
            self._flush_task and not self._flush_task.done()
        ):
            # No frame reached the source. Drop byte-stream, queued and held input
            # together, even if the caller starts another segment without flushing.
            self._interruption_generation += 1
            while not self._audio_buf.empty():
                self._audio_buf.recv_nowait()
            self._pushed_duration = 0
            self._buffered_samples = 0
            self._first_frame_event.clear()
            self._fade_in_remaining = 0
            self._prebuffer_wakeup.set()
            super().flush()
            self.on_playback_finished(playback_position=0.0, interrupted=True)
            self._set_refilling(False)
            return

        # a detaching sink never reaches the playout wait, so the playhead is reported here
        self._report_run(
            offset=self._playhead(self._audio_source.queued_duration),
            ended_at=time.time(),
        )
        self._interrupted_event.set()
        self._prebuffer_wakeup.set()  # a held prebuffer is dropped, not played

    def _playhead(self, queued: float) -> float:
        # During a pause fade the device queue ends at the fade tail, before the
        # hole in the original segment. Resume starts beyond that hole.
        end = (
            self._pause_fade_end
            if self._pause_fade_end is not None
            else self._source_pushed_duration
        )
        return max(0.0, end - queued)

    def playback_state(self) -> PlaybackState:
        """Public read of the playhead for consumers that pace work against playback.

        ``position`` is the seconds of source audio played so far (what ``playback_progressed``
        will report once the run ends), ``run_offset`` is where the open run started, and
        ``paused`` is true while playback is held. Safe to call at any time and cheap.
        """
        return PlaybackState(
            position=self._playhead(self._audio_source.queued_duration),
            run_offset=self._run_offset,
            paused=self._refilling or not self._playback_enabled.is_set(),
        )

    def pause(self) -> None:
        super().pause()
        if not self._playback_enabled.is_set():
            return
        self._playback_enabled.clear()
        if not self._flush_requested and self._audio_source.queued_duration > 0:
            # A flushed segment may already be draining its last submitted frame.
            # Wake even when the byte stream is still assembling the next frame.
            self._audio_buf.send_nowait(None)
        if self._bstream_flush_timer:
            self._bstream_flush_timer.cancel()
            self._bstream_flush_timer = None
        self._prebuffer_wakeup.set()
        # self._audio_source.clear_queue()

    def resume(self) -> None:
        super().resume()
        self._playback_enabled.set()
        self._arm_bstream_flush()
        self._prebuffer_wakeup.set()

    def _arm_bstream_flush(self, *, margin: float = 0.02) -> None:
        if self._bstream_flush_timer:
            self._bstream_flush_timer.cancel()
            self._bstream_flush_timer = None
        if (
            not self._playback_enabled.is_set()
            or not self._audio_bstream.buffered_samples_per_channel
        ):
            return
        queued = (
            self._audio_source.queued_duration
            + self._pushed_duration
            - self._source_pushed_duration
        )
        self._bstream_flush_timer = asyncio.get_running_loop().call_later(
            max(queued - margin, 0.0), self._flush_bstream
        )

    def _flush_bstream(self, *, force: bool = False) -> None:
        if self._bstream_flush_timer:
            self._bstream_flush_timer.cancel()
            self._bstream_flush_timer = None
        if (
            not force
            and not self._pushed_duration
            and self._audio_bstream.buffered_duration < 0.02
            and self._prebuffer_s == 0
        ):
            return
        for frame in self._audio_bstream.flush():
            self._audio_buf.send_nowait(frame)
            self._pushed_duration += frame.duration
            self._buffered_samples += frame.samples_per_channel
        self._prebuffer_wakeup.set()

    def _report_run(
        self, *, offset: float, ended_at: float, resumes_at: float | None = None
    ) -> None:
        """Report the open run, and begin the next past any audio that never played.

        The run covers ``[_run_offset, offset)`` and stopped at ``ended_at``. The next one
        starts at ``offset``, or at ``resumes_at`` when the audio between the two was
        discarded rather than played.
        """
        if self._dry_at is not None:
            # a run cannot outlast the audio the source held, however late the caller noticed
            ended_at = min(ended_at, self._dry_at)

        duration = offset - self._run_offset
        if duration > 0:
            self.on_playback_progressed(
                started_at=ended_at - duration, offset=self._run_offset, duration=duration
            )
        self._run_offset = offset if resumes_at is None else resumes_at
        self._dry_at = None

    async def _wait_for_playout(self) -> None:
        wait_for_interruption = asyncio.create_task(self._interrupted_event.wait())

        async def _wait_buffered_audio() -> None:
            while True:
                await self._forwarding_idle.wait()
                if self._audio_buf.empty():
                    break

                await self._playback_enabled.wait()
                await asyncio.sleep(0)

            await self._audio_source.wait_for_playout()

        wait_for_playout = asyncio.create_task(_wait_buffered_audio())
        await asyncio.wait(
            [wait_for_playout, wait_for_interruption],
            return_when=asyncio.FIRST_COMPLETED,
        )

        interrupted = self._interrupted_event.is_set()
        pushed_duration = max(
            self._source_pushed_duration - self._source_discarded_duration,
            0,
        )

        if interrupted:
            self._interruption_generation += 1
            queued_duration = self._audio_source.queued_duration
            while not self._audio_buf.empty():
                self._audio_buf.recv_nowait()
            self._buffered_samples = 0

            position_before_clear = self._playhead(queued_duration)
            pushed_duration = max(pushed_duration - queued_duration, 0)
            fade_duration = 0.0
            if self._fade_out_ms > 0:
                fade_duration = await self._play_fade_tail()
                pushed_duration += fade_duration
            else:
                self._audio_source.clear_queue()
            # the playhead stops where the cleared queue begins
            self._report_run(
                offset=position_before_clear + fade_duration,
                ended_at=time.time(),
            )
            wait_for_playout.cancel()
        else:
            wait_for_interruption.cancel()
            # the source drained, so everything pushed has played
            self._report_run(offset=self._source_pushed_duration, ended_at=time.time())

        self._run_offset = 0.0

        self._pause_fade_end = None
        self._fade_in_remaining = 0
        self._flush_requested = False
        self._pushed_duration = 0
        self._source_pushed_duration = 0
        self._source_discarded_duration = 0
        self._interrupted_event.clear()
        self._first_frame_event.clear()
        truncated = interrupted or self._tail_discarded
        self._tail_discarded = False
        self.on_playback_finished(playback_position=pushed_duration, interrupted=truncated)
        self._set_refilling(False)

    def _fade_ring_push(self, frame: rtc.AudioFrame) -> None:
        """Keep a rolling copy of recently captured audio (~2x fade window)."""
        self._fade_ring.append(frame)
        self._fade_ring_duration += frame.duration
        max_duration = self._fade_out_ms / 1000 * 2 + 0.25
        while self._fade_ring and self._fade_ring_duration > max_duration:
            self._fade_ring_duration -= self._fade_ring.popleft().duration

    def _apply_fade_in(self, frame: rtc.AudioFrame) -> rtc.AudioFrame:
        data = bytearray(frame.data)
        samples = memoryview(data).cast("h")
        total = int(self._fade_in_ms / 1000 * self._sample_rate_hz)
        done = total - self._fade_in_remaining
        n = min(len(samples) // self._num_channels, self._fade_in_remaining)
        for i in range(n):
            gain = 0.5 * (1 - math.cos(math.pi * (done + i) / total))
            for ch in range(self._num_channels):
                idx = i * self._num_channels + ch
                samples[idx] = int(samples[idx] * gain)
        self._fade_in_remaining -= n
        return rtc.AudioFrame(
            data=bytes(data),
            sample_rate=frame.sample_rate,
            num_channels=frame.num_channels,
            samples_per_channel=frame.samples_per_channel,
        )

    async def _play_fade_tail(self, *, paused: bool = False, queued: float | None = None) -> float:
        """Replace the instant clear_queue with a short gain-ramped tail.

        Clears the source queue immediately (same reactivity as stock), then
        replays the first ``fade_out_ms`` of the *dropped* content from the
        rolling ring copy with a cosine ramp to zero. Returns the tail
        duration in seconds (audio actually heard).
        """
        if self._fade_tail_active:
            # concurrent fade (e.g. hard interrupt landing mid pause-fade):
            # drop whatever is left instead of fading the fade
            self._audio_source.clear_queue()
            return 0.0

        if queued is None:
            queued = self._audio_source.queued_duration
        if paused:
            self._source_discarded_duration += queued
        self._audio_source.clear_queue()
        if queued <= 0 or not self._fade_ring:
            return 0.0
        self._fade_tail_active = True

        # the dropped content = last `queued` seconds of what we captured
        dropped: list[rtc.AudioFrame] = []
        acc = 0.0
        for f in reversed(self._fade_ring):
            dropped.append(f)
            acc += f.duration
            if acc >= queued:
                break
        dropped.reverse()

        samples = bytearray()
        skip = max(0.0, acc - queued)  # partial leading frame alignment
        skip_samples = int(skip * self._sample_rate_hz) * self._num_channels * 2
        for f in dropped:
            samples.extend(f.data)
        samples = samples[skip_samples:]

        fade_samples = int(self._fade_out_ms / 1000 * self._sample_rate_hz)
        view = memoryview(samples).cast("h")
        n = min(len(view) // self._num_channels, fade_samples, round(queued * self._sample_rate_hz))
        if n <= 0:
            self._fade_tail_active = False
            return 0.0
        for i in range(n):
            gain = 0.5 * (1 + math.cos(math.pi * i / n))
            for ch in range(self._num_channels):
                idx = i * self._num_channels + ch
                view[idx] = int(view[idx] * gain)

        tail = rtc.AudioFrame(
            data=bytes(samples[: n * self._num_channels * 2]),
            sample_rate=self._sample_rate_hz,
            num_channels=self._num_channels,
            samples_per_channel=n,
        )
        generation = self._interruption_generation
        if paused:
            self._pause_fade_end = self._source_pushed_duration - queued + tail.duration
            self._source_discarded_duration -= tail.duration
        try:
            await self._audio_source.capture_frame(tail)
            await self._audio_source.wait_for_playout()
        except Exception:
            if paused and generation == self._interruption_generation:
                self._source_discarded_duration += tail.duration
            logger.debug("fade tail capture failed", exc_info=True)
            return 0.0
        finally:
            self._fade_tail_active = False
        return n / self._sample_rate_hz

    async def _wait_for_prebuffer(
        self, held_samples: int, *, target_s: float, max_wait_s: float
    ) -> None:
        """Hold playback until the requested audio length has arrived.

        `held_samples` counts the samples per channel in the frame already taken off the channel. Returns on flush (short
        answers), interruption, enough audio, or after a bounded wait so a stalled provider
        cannot hold the output forever. While paused nothing is played: the wait (and its
        time limit) resumes after resume(), and the amount held is judged again then.
        """
        loop = asyncio.get_running_loop()
        target_samples = round(target_s * self._sample_rate_hz)
        deadline = loop.time() + max_wait_s
        generation = self._interruption_generation
        while generation == self._interruption_generation:
            if self._flush_requested or self._interrupted_event.is_set():
                return
            if not self._playback_enabled.is_set():
                # paused: wait for resume/flush/clear, then judge again with a fresh limit
                self._prebuffer_wakeup.clear()
                await self._prebuffer_wakeup.wait()
                deadline = loop.time() + max_wait_s
                continue
            queued_samples = held_samples + self._buffered_samples
            if queued_samples >= target_samples:
                return
            if queued_samples + self._audio_bstream.buffered_samples_per_channel >= target_samples:
                self._flush_bstream(force=True)
                return
            remaining = deadline - loop.time()
            if remaining <= 0:
                return
            self._prebuffer_wakeup.clear()
            self._set_refilling(True)
            try:
                await asyncio.wait_for(self._prebuffer_wakeup.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return

    async def _wait_for_resume(self, generation: int) -> bool:
        while generation == self._interruption_generation and not self._interrupted_event.is_set():
            if self._playback_enabled.is_set():
                return True
            self._prebuffer_wakeup.clear()
            await self._prebuffer_wakeup.wait()
        return False

    async def _forward_audio(self) -> None:
        async for frame in self._audio_buf:
            interruption_generation = self._interruption_generation
            self._forwarding_idle.clear()
            if frame is not None:
                self._buffered_samples -= frame.samples_per_channel
            try:
                if not self._playback_enabled.is_set():
                    queued = self._audio_source.queued_duration
                    if queued > 0 or self._dry_at is not None:
                        fade_duration = 0.0
                        if self._fade_out_ms > 0:
                            fade_duration = await self._play_fade_tail(paused=True, queued=queued)
                            if (
                                interruption_generation != self._interruption_generation
                                or self._interrupted_event.is_set()
                            ):
                                continue
                            self._pause_fade_end = None
                        else:
                            self._source_discarded_duration += queued
                            self._audio_source.clear_queue()
                        if round(queued * self._sample_rate_hz) > round(
                            fade_duration * self._sample_rate_hz
                        ):
                            self._tail_discarded = True
                        if self._reprime_s > 0:
                            self._watch_source_drain()
                        # the dropped queue never plays, so the next run resumes past it
                        self._report_run(
                            offset=self._source_pushed_duration - queued + fade_duration,
                            ended_at=time.time(),
                            resumes_at=self._source_pushed_duration,
                        )
                    if frame is None:
                        if self._fade_out_ms > 0:
                            self._fade_in_remaining = int(
                                self._fade_in_ms / 1000 * self._sample_rate_hz
                            )
                        continue
                    if not await self._wait_for_resume(interruption_generation):
                        continue
                    if self._fade_out_ms > 0:
                        self._fade_in_remaining = int(
                            self._fade_in_ms / 1000 * self._sample_rate_hz
                        )
                    # TODO(long): ignore frames from previous syllable

                if frame is None:
                    continue

                if self._interrupted_event.is_set() or self._pushed_duration == 0:
                    if self._interrupted_event.is_set() and self._flush_task:
                        await self._flush_task

                    # ignore frames if interrupted
                    continue

                if self._audio_source.queued_duration <= 0:
                    # Keep the initial answer prebuffer; a dry mid-answer uses its own threshold.
                    is_reprime = self._first_frame_event.is_set()
                    target_s = self._reprime_s if is_reprime else self._prebuffer_s
                    if target_s > 0:
                        _wait_started = time.monotonic()
                        await self._wait_for_prebuffer(
                            frame.samples_per_channel,
                            target_s=target_s,
                            max_wait_s=(
                                self._reprime_max_wait_s
                                if is_reprime
                                else self._prebuffer_max_wait_s
                            ),
                        )
                        logger.info(
                            "playout_prebuffer_wait waited_ms=%d since_dry_ms=%d",
                            int((time.monotonic() - _wait_started) * 1000),
                            int(max(time.time() - self._dry_at, 0.0) * 1000)
                            if self._dry_at
                            else -1,
                        )
                    if interruption_generation != self._interruption_generation:
                        continue
                    if self._interrupted_event.is_set() or self._pushed_duration == 0:
                        if self._interrupted_event.is_set() and self._flush_task:
                            await self._flush_task
                        continue
                    if not await self._wait_for_resume(interruption_generation):
                        continue

                if self._dry_at is not None and time.time() >= self._dry_at:
                    # the source ran out before this frame arrived
                    self._report_run(offset=self._source_pushed_duration, ended_at=self._dry_at)

                self._set_refilling(False)
                # Start/progress/buffering observers may synchronously clear this segment.
                if not await self._wait_for_resume(interruption_generation):
                    continue
                if not self._first_frame_event.is_set():
                    self._first_frame_event.set()
                    self.on_playback_started(created_at=time.time())
                    if not await self._wait_for_resume(interruption_generation):
                        continue
                self._tail_discarded = False
                self._source_pushed_duration += frame.duration
                if self._fade_out_ms > 0:
                    if self._fade_in_remaining > 0:
                        frame = self._apply_fade_in(frame)
                    self._fade_ring_push(frame)
                dry_at = time.time() + self._audio_source.queued_duration + frame.duration
                if self._reprime_s > 0:
                    self._watch_source_drain(submitted=frame.duration)
                await self._audio_source.capture_frame(frame)
                if interruption_generation != self._interruption_generation:
                    continue
                self._dry_at = dry_at
                if self._reprime_s > 0:
                    self._watch_source_drain()
            finally:
                self._forwarding_idle.set()


class _ParticipantLegacyTranscriptionOutput:
    def __init__(
        self,
        room: rtc.Room,
        *,
        is_delta_stream: bool = True,
        participant: rtc.Participant | str | None = None,
    ):
        self._room, self._is_delta_stream = room, is_delta_stream
        self._track_id: str | None = None
        self._participant_identity: str | None = None

        # identity of the participant that on behalf of the current participant
        self._represented_by: str | None = None

        self._room.on("track_published", self._on_track_published)
        self._room.on("local_track_published", self._on_local_track_published)
        self._flush_task: asyncio.Task[None] | None = None
        self._closed = False

        self._reset_state()
        self.set_participant(participant)

    def set_participant(
        self,
        participant: rtc.Participant | str | None,
    ) -> None:
        self._participant_identity = (
            participant.identity if isinstance(participant, rtc.Participant) else participant
        )
        self._represented_by = self._participant_identity
        if self._participant_identity is None:
            return

        # find track id from existing participants
        if self._participant_identity == self._room.local_participant.identity:
            for local_track in self._room.local_participant.track_publications.values():
                self._on_local_track_published(local_track, local_track.track)
                if self._track_id is not None:
                    break
        if not self._track_id:
            for p in self._room.remote_participants.values():
                if not self._is_local_proxy_participant(p):
                    continue
                for remote_track in p.track_publications.values():
                    self._on_track_published(remote_track, p)
                    if self._track_id is not None:
                        break

        self.flush()
        self._reset_state()

    def _reset_state(self) -> None:
        self._current_id = utils.shortuuid("SG_")
        self._capturing = False
        self._pushed_text = ""

    @utils.log_exceptions(logger=logger)
    async def capture_text(self, text: str) -> None:
        if self._participant_identity is None or self._track_id is None:
            return

        if self._flush_task and not self._flush_task.done():
            await self._flush_task

        if not self._capturing:
            self._reset_state()
            self._capturing = True

        if self._is_delta_stream:
            self._pushed_text += text
        else:
            self._pushed_text = text

        # _pushed_text keeps the raw text (markup intact); publish the visible text only.
        # Stripping the whole accumulation each time avoids partial-tag edge cases; the
        # expression is dropped here — the deprecated rtc Transcription API has no
        # attribute channel (the stream-based output carries lk.expression instead).
        clean_text = strip_all_markup(self._pushed_text)
        await self._publish_transcription(self._current_id, clean_text, final=False)

    @utils.log_exceptions(logger=logger)
    def flush(self) -> None:
        if self._participant_identity is None or self._track_id is None or not self._capturing:
            return

        clean_text = strip_all_markup(self._pushed_text)
        self._flush_task = asyncio.create_task(
            self._publish_transcription(self._current_id, clean_text, final=True)
        )
        self._reset_state()

    async def aclose(self) -> None:
        if self._closed:
            return

        self._closed = True
        self._room.off("track_published", self._on_track_published)
        self._room.off("local_track_published", self._on_local_track_published)
        if self._flush_task:
            await self._flush_task

    async def _publish_transcription(self, id: str, text: str, final: bool) -> None:
        if self._participant_identity is None or self._track_id is None:
            return

        transcription = rtc.Transcription(
            participant_identity=self._represented_by or self._participant_identity,
            track_sid=self._track_id,
            segments=[
                rtc.TranscriptionSegment(
                    id=id,
                    text=text,
                    start_time=0,
                    end_time=0,
                    final=final,
                    language="",
                )
            ],
        )
        try:
            if self._room.isconnected():
                await self._room.local_participant.publish_transcription(transcription)
        except Exception as e:
            if self._room.isconnected():
                logger.warning("failed to publish agent transcription to room: %s", e)

    def _on_track_published(
        self, track: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
    ) -> None:
        if (
            not self._is_local_proxy_participant(participant)
            or track.source != rtc.TrackSource.SOURCE_MICROPHONE
        ):
            return

        self._track_id = track.sid
        self._represented_by = participant.identity

    def _on_local_track_published(
        self, track: rtc.LocalTrackPublication, _: rtc.Track | None
    ) -> None:
        if (
            self._participant_identity is None
            or self._participant_identity != self._room.local_participant.identity
            or track.source != rtc.TrackSource.SOURCE_MICROPHONE
        ):
            return

        self._track_id = track.sid

    def _is_local_proxy_participant(self, participant: rtc.Participant) -> bool:
        if not self._participant_identity:
            return False

        if participant.identity == self._participant_identity or (
            (on_behalf := participant.attributes.get(ATTRIBUTE_PUBLISH_ON_BEHALF)) is not None
            and on_behalf == self._participant_identity
        ):
            return True

        return False


class _ParticipantStreamTranscriptionOutput:
    def __init__(
        self,
        room: rtc.Room,
        *,
        is_delta_stream: bool = True,
        participant: rtc.Participant | str | None = None,
        attributes: dict[str, str] | None = None,
        json_format: bool = False,
    ):
        self._room, self._is_delta_stream = room, is_delta_stream
        self._track_id: str | None = None
        self._participant_identity: str | None = None
        self._additional_attributes = attributes or {}
        self._writer: rtc.TextStreamWriter | None = None
        self._json_format = json_format

        self._room.on("track_published", self._on_track_published)
        self._room.on("local_track_published", self._on_local_track_published)
        self._flush_atask: asyncio.Task[None] | None = None
        self._closed = False

        self._reset_state()
        self.set_participant(participant)

    def set_participant(
        self,
        participant: rtc.Participant | str | None,
    ) -> None:
        self._participant_identity = (
            participant.identity if isinstance(participant, rtc.Participant) else participant
        )
        if self._participant_identity is None:
            return

        try:
            self._track_id = find_micro_track_id(self._room, self._participant_identity)
        except ValueError:
            # track id is optional for TextStream when audio is not published
            self._track_id = None

        self.flush()
        self._reset_state()

    def _reset_state(self) -> None:
        self._current_id = utils.shortuuid("SG_")
        self._capturing = False
        self._latest_text = ""
        # per-segment markup stripping: delta streams strip incrementally (buffering a tag
        # split across chunks); non-delta streams re-strip the full text each time and keep
        # the latest tags here for the expression attribute (see TranscriptMarkupStripper)
        self._stripper = TranscriptMarkupStripper()
        self._segment_tags: list[ExpressiveTag] = []

    def _encode(self, clean_text: str, timing_src: str | None = None) -> str:
        """Wrap visible text for the wire (JSON TimedString when json_format, else raw)."""
        if not self._json_format:
            return clean_text

        ts_pb = agent_pb.TimedString(text=clean_text)
        if isinstance(timing_src, TimedString):
            if utils.is_given(timing_src.start_time):
                ts_pb.start_time = timing_src.start_time
            if utils.is_given(timing_src.end_time):
                ts_pb.end_time = timing_src.end_time
            if utils.is_given(timing_src.confidence):
                ts_pb.confidence = timing_src.confidence
            if utils.is_given(timing_src.start_time_offset):
                ts_pb.start_time_offset = timing_src.start_time_offset
        return json.dumps(MessageToDict(ts_pb, preserving_proto_field_name=True)) + "\n"

    async def _create_text_writer(
        self,
        attributes: dict[str, str] | None = None,
        extra: dict[str, str] | None = None,
    ) -> rtc.TextStreamWriter:
        assert self._participant_identity is not None, "participant_identity is not set"

        if not attributes:
            attributes = {
                ATTRIBUTE_TRANSCRIPTION_FINAL: "false",
            }
            if self._track_id:
                attributes[ATTRIBUTE_TRANSCRIPTION_TRACK_ID] = self._track_id
        attributes[ATTRIBUTE_TRANSCRIPTION_SEGMENT_ID] = self._current_id
        # overlaid rather than replacing, so the caller can add a key without
        # dropping the transcription attributes the protocol requires
        if extra:
            attributes.update(extra)

        for key, val in self._additional_attributes.items():
            if key not in attributes:
                attributes[key] = val

        return await self._room.local_participant.stream_text(
            topic=TOPIC_TRANSCRIPTION,
            sender_identity=self._participant_identity,
            attributes=attributes,
        )

    @utils.log_exceptions(logger=logger)
    async def capture_text(self, text: str) -> None:
        if self._participant_identity is None:
            return

        if self._flush_atask and not self._flush_atask.done():
            await self._flush_atask

        if not self._capturing:
            self._reset_state()
            self._capturing = True

        # the raw text (expressive markup intact) arrives here; publish only the visible
        # text. Skip a chunk that strips to nothing (a partial tag still buffering, or a
        # markup-only token) so the transcript cadence isn't disturbed.
        if self._is_delta_stream:
            clean_text = self._stripper.push(text)
        else:
            clean_text, self._segment_tags = split_all_markup(text)
        if not clean_text:
            return

        payload = self._encode(clean_text, text)
        self._latest_text = payload

        try:
            if self._room.isconnected():
                if self._is_delta_stream:  # reuse the existing writer
                    if self._writer is None:
                        # the leading expression is stripped before any visible text, so it is
                        # already known here. Put it on the opening header as well as the closing
                        # one, or a frontend can't colour the turn until the agent stops talking.
                        self._writer = await self._create_text_writer(
                            extra=expression_attribute(self._stripper.tags)
                        )

                    await self._writer.write(payload)
                else:  # always create a new writer
                    tmp_writer = await self._create_text_writer()
                    await tmp_writer.write(payload)
                    await tmp_writer.aclose()
        except Exception as e:
            logger.warning("failed to publish agent transcription to room: %s", e)

    async def _flush_task(
        self,
        writer: rtc.TextStreamWriter | None,
        extra_attributes: dict[str, str] | None = None,
        pending_text: str = "",
    ) -> None:
        attributes = {ATTRIBUTE_TRANSCRIPTION_FINAL: "true"}
        if self._track_id:
            attributes[ATTRIBUTE_TRANSCRIPTION_TRACK_ID] = self._track_id
        for key, val in (extra_attributes or {}).items():
            attributes.setdefault(key, val)

        try:
            if self._room.isconnected():
                if self._is_delta_stream:
                    if writer:
                        if pending_text:  # visible text left in the strip buffer
                            await writer.write(pending_text)
                        await writer.aclose(attributes=attributes)
                else:
                    tmp_writer = await self._create_text_writer(attributes=attributes)
                    await tmp_writer.write(self._latest_text)
                    await tmp_writer.aclose()
        except Exception as e:
            logger.warning("failed to publish agent transcription to room: %s", e)

    def flush(self) -> None:
        # only emit on a segment that captured text (keeps lk.transcription cadence intact).
        # The leading expression the sinks stripped rides along on the closing header as the
        # lk.expression attribute.
        if self._participant_identity is None or not self._capturing:
            return

        self._capturing = False
        curr_writer = self._writer
        self._writer = None

        if self._is_delta_stream:
            remaining = self._stripper.flush()
            tags = self._stripper.tags
        else:
            remaining = ""
            tags = self._segment_tags

        pending_text = self._encode(remaining) if remaining else ""
        self._flush_atask = asyncio.create_task(
            self._flush_task(curr_writer, expression_attribute(tags), pending_text)
        )

    async def aclose(self) -> None:
        if self._closed:
            return

        self._closed = True
        self._room.off("track_published", self._on_track_published)
        self._room.off("local_track_published", self._on_local_track_published)

        if self._flush_atask:
            await self._flush_atask

        if self._writer:
            writer = self._writer
            self._writer = None
            await writer.aclose()

    def _on_track_published(
        self, track: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
    ) -> None:
        if (
            self._participant_identity is None
            or participant.identity != self._participant_identity
            or track.source != rtc.TrackSource.SOURCE_MICROPHONE
        ):
            return

        self._track_id = track.sid

    def _on_local_track_published(self, track: rtc.LocalTrackPublication, _: rtc.Track) -> None:
        if (
            self._participant_identity is None
            or self._participant_identity != self._room.local_participant.identity
            or track.source != rtc.TrackSource.SOURCE_MICROPHONE
        ):
            return

        self._track_id = track.sid


# Keep this utility private for now
class _ParticipantTranscriptionOutput(io.TextOutput):
    def __init__(
        self,
        *,
        room: rtc.Room,
        is_delta_stream: bool = True,
        participant: rtc.Participant | str | None = None,
        next_in_chain: io.TextOutput | None = None,
        json_format: bool = False,
    ) -> None:
        super().__init__(label="RoomIO", next_in_chain=next_in_chain)

        self.__outputs: list[
            _ParticipantLegacyTranscriptionOutput | _ParticipantStreamTranscriptionOutput
        ] = [
            _ParticipantLegacyTranscriptionOutput(
                room=room,
                is_delta_stream=is_delta_stream,
                participant=participant,
            ),
            _ParticipantStreamTranscriptionOutput(
                room=room,
                is_delta_stream=is_delta_stream,
                participant=participant,
                json_format=json_format,
            ),
        ]
        self.__closed = False

    def set_participant(self, participant: rtc.Participant | str | None) -> None:
        for source in self.__outputs:
            source.set_participant(participant)

    async def capture_text(self, text: str) -> None:
        await asyncio.gather(*[sink.capture_text(text) for sink in self.__outputs])

        if self.next_in_chain:
            await self.next_in_chain.capture_text(text)

    def flush(self) -> None:
        for source in self.__outputs:
            source.flush()

        if self.next_in_chain:
            self.next_in_chain.flush()

    async def aclose(self) -> None:
        if self.__closed:
            return

        self.__closed = True
        await asyncio.gather(*[source.aclose() for source in self.__outputs])
