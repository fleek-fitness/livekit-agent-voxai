from __future__ import annotations

import asyncio
import base64
import json
import time
from collections import deque
from unittest.mock import MagicMock

import aiohttp
import pytest
from aiohttp import RequestInfo, WSServerHandshakeError
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from livekit.agents import APIConnectionError, APIStatusError

pytestmark = pytest.mark.plugin("cartesia")

SECRET_API_KEY = "cartesia-secret-api-key-do-not-log"


def _handshake_error_with_api_key(api_key: str) -> WSServerHandshakeError:
    url = URL("wss://api.cartesia.ai/tts/websocket")
    headers = CIMultiDict(
        {
            "Host": "api.cartesia.ai",
            "User-Agent": "LiveKit Agents Cartesia Plugin/test",
            "X-API-Key": api_key,
        }
    )
    request_info = RequestInfo(
        url=url, method="GET", headers=CIMultiDictProxy(headers), real_url=url
    )
    return WSServerHandshakeError(request_info, (), status=401, message="Unauthorized")


@pytest.mark.asyncio
async def test_connect_ws_redacts_api_key_from_handshake_error():
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)

    async def _raise(*_args, **_kwargs):
        raise _handshake_error_with_api_key(SECRET_API_KEY)

    session = MagicMock()
    session.ws_connect = MagicMock(side_effect=_raise)
    tts._session = session

    with pytest.raises(APIStatusError) as exc_info:
        await tts._connect_ws(timeout=5.0)

    err = exc_info.value
    assert err.status_code == 401
    assert SECRET_API_KEY not in repr(err)
    assert err.__cause__ is None


@pytest.mark.asyncio
async def test_connect_ws_generic_error_does_not_chain_cause():
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)
    leaky = ConnectionError(f"wss://api.cartesia.ai/tts/websocket?api_key={SECRET_API_KEY}")

    async def _raise(*_args, **_kwargs):
        raise leaky

    session = MagicMock()
    session.ws_connect = MagicMock(side_effect=_raise)
    tts._session = session

    with pytest.raises(APIConnectionError) as exc_info:
        await tts._connect_ws(timeout=5.0)

    err = exc_info.value
    assert err.__cause__ is None
    assert str(err) == "ConnectionError"
    assert SECRET_API_KEY not in repr(err)
    assert SECRET_API_KEY not in str(err)


# --- pooled websocket: stale frames/done from previous contexts must be ignored ---


class _FakeMsg:
    def __init__(self, type: aiohttp.WSMsgType, data=None, extra=None) -> None:
        self.type = type
        self.data = data
        self.extra = extra

    @classmethod
    def text(cls, payload: dict) -> _FakeMsg:
        return cls(aiohttp.WSMsgType.TEXT, json.dumps(payload))


class _FakeWS:
    """Yield stale frames/done first, then the current context's frames/done."""

    def __init__(self) -> None:
        self._sent: list[dict] = []
        self._context_id: str | None = None
        self._end_pkt_sent = asyncio.Event()
        self._built = False
        self._queue: deque[_FakeMsg] = deque()

    async def send_str(self, data: str) -> None:
        pkt = json.loads(data)
        self._sent.append(pkt)
        if self._context_id is None and pkt.get("context_id"):
            self._context_id = pkt["context_id"]
        if pkt.get("continue") is False:
            self._end_pkt_sent.set()

    async def receive(self, timeout: float | None = None) -> _FakeMsg:
        if not self._built:
            self._built = True
            stale = "stale-context-id"
            # stale leftovers from the previous context arrive first
            self._queue.append(_FakeMsg.text({"context_id": stale, "data": _b64(b"\x00" * 160)}))
            self._queue.append(_FakeMsg.text({"context_id": stale, "done": True}))

        if self._queue:
            return self._queue.popleft()

        # current frames; delay done until end_pkt so the tokenizer is closed
        ctx = self._context_id or ""
        self._queue.append(_FakeMsg.text({"context_id": ctx, "data": _b64(b"\x01" * 160)}))
        await self._end_pkt_sent.wait()
        self._queue.append(_FakeMsg.text({"context_id": ctx, "done": True}))
        return self._queue.popleft()


class _FakePool:
    def __init__(self, ws: _FakeWS) -> None:
        self._ws = ws
        self._available = {ws}
        self._connections = {ws: time.time()}
        self.last_acquire_time = 0.0
        self.last_connection_reused = False

    def connection(self, timeout: float):  # noqa: ANN201
        ws = self._ws

        class _Ctx:
            async def __aenter__(self_):  # noqa: N805
                return ws

            async def __aexit__(self_, *exc):  # noqa: N805
                return False

        return _Ctx()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.mark.asyncio
async def test_synthesize_skips_stale_frames_from_previous_context():
    """Only the current context's audio is played when stale frames are pooled."""
    from livekit.agents import APIConnectOptions
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)
    tts._pool = _FakePool(_FakeWS())  # type: ignore[assignment]

    stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5.0))
    stream.push_text("hello world")
    stream.end_input()

    frames: list[bytes] = []
    async for ev in stream:
        frames.append(bytes(ev.frame.data))

    # stale frame (b"\x00") must be dropped; only current audio (b"\x01") is played
    assert frames, "no audio frames were synthesized"
    assert all(f == b"\x01" * 160 for f in frames)


@pytest.mark.asyncio
async def test_update_options_invalidates_the_pool_when_api_version_changes():
    """cartesia_version rides on the websocket URL, so pooled sockets go stale."""
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)
    invalidated = 0
    original = tts._pool.invalidate

    def counting_invalidate() -> None:
        nonlocal invalidated
        invalidated += 1
        original()

    tts._pool.invalidate = counting_invalidate  # type: ignore[method-assign]

    # a no-op update must not throw away warm connections
    tts.update_options(api_version=tts._opts.api_version)
    assert invalidated == 0, "Expected no invalidation when api_version is unchanged."

    tts.update_options(api_version="2099-01-01")
    assert tts._opts.api_version == "2099-01-01"
    assert invalidated == 1, "Changing api_version must drop pooled connections."

    # unrelated options ride in the per-request body and need no reconnect
    tts.update_options(speed=1.2)
    assert invalidated == 1, "Only connection-bound options should invalidate the pool."

    await tts.aclose()


@pytest.mark.asyncio
async def test_ws_url_carries_the_updated_api_version():
    from livekit.plugins.cartesia import TTS

    tts = TTS(api_key=SECRET_API_KEY)
    tts.update_options(api_version="2099-01-01")

    captured: dict[str, str] = {}

    class _Session:
        def ws_connect(self_, url, **kwargs):  # noqa: ANN001, N805
            captured["url"] = str(url)
            raise ConnectionError("stop here, the URL is what matters")

    tts._ensure_session = lambda: _Session()  # type: ignore[method-assign]

    with pytest.raises(APIConnectionError):
        await tts._connect_ws(timeout=1.0)

    assert "cartesia_version=2099-01-01" in captured["url"], (
        f"Expected the new api_version in the handshake URL, got {captured['url']}"
    )

    await tts.aclose()


@pytest.mark.asyncio
async def test_rest_request_sends_the_configured_api_version_header():
    """The header and the body must agree; the body is shaped by _opts.api_version."""
    from livekit.plugins.cartesia import TTS
    from livekit.plugins.cartesia.tts import API_VERSION_HEADER

    tts = TTS(api_key=SECRET_API_KEY, api_version="2099-01-01")
    captured: dict[str, object] = {}

    class _Resp:
        async def __aenter__(self_):  # noqa: N805
            raise ConnectionError("stop here, the headers are what matter")

        async def __aexit__(self_, *exc):  # noqa: N805
            return False

    class _Session:
        def post(self_, url, *, headers, **kwargs):  # noqa: ANN001, N805
            captured["headers"] = headers
            return _Resp()

    tts._ensure_session = lambda: _Session()  # type: ignore[method-assign]

    stream = tts.synthesize("hello")
    with pytest.raises(APIConnectionError):
        async for _ in stream:
            pass
    await stream.aclose()

    headers = captured.get("headers")
    assert headers is not None, "The REST path never issued a request."
    assert headers[API_VERSION_HEADER] == "2099-01-01", (
        f"Header sent {headers[API_VERSION_HEADER]!r} while the body was built for "
        f"{tts._opts.api_version!r}"
    )

    await tts.aclose()


# --- speaking does not wait for a connection that is still opening ---

FIRST, SECOND = "Hello there.", "How can I help you today?"
BY_REQUEST, BY_CONNECTION = b"\x02", b"\x01"


class _Cartesia:
    """Both ways to be heard: POST /tts/bytes and the websocket, each with its own fate."""

    def __init__(
        self,
        *,
        request_takes: float = 0.0,
        breaks_after: int | None = None,
        sentence_lasts: float = 0.04,
    ) -> None:
        self.requested: list[str] = []
        self.timeout: aiohttp.ClientTimeout | None = None
        self.request_fails: Exception | None = None
        self.connect_fails: Exception | None = None
        self.may_open = asyncio.Event()
        self.sockets: list[_FakeWS] = []
        self._request_takes = request_takes
        self._breaks_after = breaks_after
        self.sentence = BY_REQUEST * int(sentence_lasts * 48000)

    def tts(self):  # noqa: ANN201
        from livekit.agents import tokenize, utils
        from livekit.plugins.cartesia import TTS

        tts = TTS(
            api_key=SECRET_API_KEY,
            tokenizer=tokenize.blingfire.SentenceTokenizer(min_sentence_len=5),
        )
        tts._ensure_session = lambda: self  # type: ignore[method-assign, return-value]
        tts._pool = utils.ConnectionPool(connect_cb=self._connect, max_session_duration=300)
        return tts

    async def _connect(self, timeout: float) -> _FakeWS:
        await self.may_open.wait()
        if self.connect_fails is not None:
            raise self.connect_fails
        self.sockets.append(_FakeWS())
        return self.sockets[-1]

    @property
    def sent(self) -> list[str]:
        return [p["transcript"].strip() for w in self.sockets for p in w._sent if p["continue"]]

    def post(self, url, *, headers, json, timeout):  # noqa: ANN001, ANN201
        cartesia = self
        cartesia.requested.append(json["transcript"])
        cartesia.timeout = timeout

        class _Content:
            async def iter_any(self_):  # noqa: ANN202, N805
                await asyncio.sleep(cartesia._request_takes)
                for i in range(2):
                    if i == cartesia._breaks_after:
                        raise ConnectionError("reset by peer")
                    yield cartesia.sentence[i::2]

        class _Response:
            content = _Content()

            async def __aenter__(self_):  # noqa: N805
                if cartesia.request_fails is not None:
                    raise cartesia.request_fails
                return self_

            async def __aexit__(self_, *exc):  # noqa: N805
                return False

            def raise_for_status(self_) -> None:  # noqa: N805
                pass

        return _Response()


async def _say(tts, text: str) -> bytes:  # noqa: ANN001
    """The audio of *text*, which has to come in one segment."""
    from livekit.agents import APIConnectOptions

    stream = tts.stream(conn_options=APIConnectOptions(max_retry=0, timeout=5.0))
    stream.push_text(text)
    stream.end_input()

    async def _events() -> list:
        return [ev async for ev in stream]

    try:
        events = await asyncio.wait_for(_events(), 2)
    finally:
        await stream.aclose()
    assert len({ev.segment_id for ev in events}) == 1
    return b"".join(bytes(ev.frame.data) for ev in events)


@pytest.mark.asyncio
async def test_sentences_go_out_as_requests_while_the_connection_opens():
    cartesia = _Cartesia()
    tts = cartesia.tts()

    heard = await _say(tts, f"{FIRST} {SECOND}")

    assert cartesia.requested == [FIRST, SECOND]
    assert heard == cartesia.sentence * 2

    cartesia.may_open.set()
    await asyncio.sleep(0.01)
    await _say(tts, SECOND)  # the connection that was opened meanwhile carries the next line
    assert cartesia.requested == [FIRST, SECOND]
    assert cartesia.sent == [SECOND]
    await tts.aclose()


@pytest.mark.asyncio
async def test_the_next_sentence_waits_for_the_connection_while_the_first_is_playing():
    cartesia = _Cartesia(sentence_lasts=1.0)
    tts = cartesia.tts()
    asyncio.get_running_loop().call_later(0.2, cartesia.may_open.set)

    heard = await _say(tts, f"{FIRST} {SECOND}")

    assert cartesia.requested == [FIRST]
    assert cartesia.sent == [SECOND]
    assert heard.startswith(cartesia.sentence + BY_CONNECTION)
    await tts.aclose()


@pytest.mark.asyncio
async def test_an_open_connection_speaks_everything():
    cartesia = _Cartesia()
    cartesia.may_open.set()
    tts = cartesia.tts()
    tts.prewarm()
    await asyncio.sleep(0.01)

    await _say(tts, f"{FIRST} {SECOND}")

    assert cartesia.requested == []
    assert cartesia.sent == [FIRST, SECOND]
    await tts.aclose()


@pytest.mark.asyncio
async def test_a_connection_that_sat_too_long_is_replaced_while_a_request_speaks():
    cartesia = _Cartesia()
    cartesia.may_open.set()
    tts = cartesia.tts()
    tts.prewarm()
    await asyncio.sleep(0.01)
    old = cartesia.sockets[0]
    tts._pool._connections[old] -= 301

    await _say(tts, FIRST)
    await asyncio.sleep(0.01)

    assert cartesia.requested == [FIRST]
    assert tts._pool._available == {cartesia.sockets[1]}
    await tts.aclose()


@pytest.mark.asyncio
async def test_speech_goes_on_when_no_connection_can_be_opened():
    cartesia = _Cartesia()
    cartesia.may_open.set()
    cartesia.connect_fails = APIStatusError("too many connections", status_code=429)
    tts = cartesia.tts()

    heard = await _say(tts, f"{FIRST} {SECOND}")

    assert cartesia.requested == [FIRST, SECOND]
    assert heard == cartesia.sentence * 2
    await tts.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["it fails", "it is slower than the connection"])
async def test_the_connection_speaks_what_a_request_could_not(why: str):
    cartesia = _Cartesia(request_takes=60.0 if "slower" in why else 0.0)
    cartesia.request_fails = ConnectionError("no route") if "fails" in why else None
    tts = cartesia.tts()
    asyncio.get_running_loop().call_later(0.05, cartesia.may_open.set)

    heard = await _say(tts, f"{FIRST} {SECOND}")

    assert cartesia.requested == [FIRST]
    assert cartesia.sent == [FIRST, SECOND]
    assert BY_REQUEST not in heard
    await tts.aclose()


@pytest.mark.asyncio
async def test_a_request_that_breaks_halfway_is_not_said_again():
    cartesia = _Cartesia(breaks_after=1)
    cartesia.may_open.set()
    tts = cartesia.tts()

    with pytest.raises(APIConnectionError):
        await _say(tts, f"{FIRST} {SECOND}")

    assert cartesia.sent == []
    await tts.aclose()


@pytest.mark.asyncio
async def test_a_silent_server_is_given_up_in_time():
    cartesia = _Cartesia()
    tts = cartesia.tts()

    await _say(tts, FIRST)

    assert cartesia.timeout is not None
    assert cartesia.timeout.sock_connect == 5.0
    assert cartesia.timeout.sock_read == 5.0
    await tts.aclose()


@pytest.mark.asyncio
async def test_a_request_is_heard_to_its_end_however_the_network_cuts_it():
    """The mark that ends an HTTP chunk can come later than its data. It is not the end."""
    from livekit.agents import utils

    async def _serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while (await reader.readline()).strip():
            pass
        writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
        for _ in range(10):
            writer.write(b"%x\r\n" % 4800 + BY_REQUEST * 4800)
            await writer.drain()
            await asyncio.sleep(0.005)
            writer.write(b"\r\n")
            await writer.drain()
            await asyncio.sleep(0.005)
        writer.write(b"0\r\n\r\n")
        await writer.drain()
        writer.close()

    cartesia = _Cartesia()
    tts = cartesia.tts()
    async with await asyncio.start_server(_serve, "127.0.0.1", 0) as server:
        tts._opts.base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        async with utils.http_context.open():
            tts._ensure_session = utils.http_context.http_session  # type: ignore[method-assign]
            heard = await _say(tts, FIRST)
    await tts.aclose()

    assert heard == BY_REQUEST * 48000
