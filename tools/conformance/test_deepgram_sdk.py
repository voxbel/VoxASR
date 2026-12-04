"""deepgram-sdk (Python), the client Pipecat and many others build on."""

import asyncio
import os

from conftest import Server, chunks, tone_then_silence
from deepgram import AsyncDeepgramClient, DeepgramClientEnvironment
from deepgram.listen.v1.types import (
    ListenV1CloseStream,
    ListenV1Finalize,
    ListenV1Metadata,
    ListenV1Results,
)

RATE = 16_000


async def stream(server: Server, model: str = "nova-3") -> list:
    ws, http = server.url("wss" if server.secure else "ws"), server.url("https" if server.secure else "http")
    env = DeepgramClientEnvironment(base=http, production=ws, agent=ws, agent_rest=http)
    client = AsyncDeepgramClient(api_key="any key", environment=env)
    got = []
    async with client.listen.v1.connect(
        model=model, encoding="linear16", sample_rate=str(RATE), channels="1",
        interim_results="true", punctuate="true", smart_format="true",
    ) as conn:
        async def send():
            # Two seconds of silence hold the default 800 ms end after the
            # fake's trailing piece.
            for c in chunks(tone_then_silence(RATE, 1.0, 2.0), RATE):
                await conn.send_media(c)
            await conn.send_finalize(ListenV1Finalize(type="Finalize"))
            await conn.send_close_stream(ListenV1CloseStream(type="CloseStream"))

        sender = asyncio.create_task(send())
        async for message in conn:
            got.append(message)
        await sender
    return got


def check(got: list, lookahead: str = "voxasr-160"):
    # The SDK builds its models without validating them; validate each.
    for m in got:
        type(m).model_validate(m.model_dump(mode="json"))
    results = [m for m in got if isinstance(m, ListenV1Results)]
    text = lambda r: r.channel.alternatives[0].transcript
    assert any(not r.is_final and text(r).startswith("hello") for r in results), got
    ends = [r for r in results if r.speech_final]
    assert ends and text(ends[0]).startswith("hello world."), got
    words = ends[0].channel.alternatives[0].words
    assert (words[0].word, words[1].punctuated_word) == ("hello", "world."), words
    assert any(r.from_finalize for r in results), got
    assert isinstance(got[-1], ListenV1Metadata), got
    ids = {r.metadata.request_id for r in results} | {got[-1].request_id}
    assert len(ids) == 1, ids
    assert got[-1].duration == 3.0
    assert {r.metadata.model_info.name for r in results} == {lookahead}


def test_a_stream_over_ws(server):
    check(asyncio.run(asyncio.wait_for(stream(server), 30)))


def test_a_voxasr_model_picks_its_lookahead(server):
    check(asyncio.run(asyncio.wait_for(stream(server, "voxasr-560"), 30)), "voxasr-560")


def test_a_stream_over_wss(tls_server):
    # websockets builds its default context from OpenSSL's, which reads this.
    os.environ["SSL_CERT_FILE"] = str(tls_server.cert)
    try:
        check(asyncio.run(asyncio.wait_for(stream(tls_server), 30)))
    finally:
        del os.environ["SSL_CERT_FILE"]
