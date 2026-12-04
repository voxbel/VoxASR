"""livekit-plugins-deepgram's streaming STT."""

import asyncio

import aiohttp
from conftest import Server, chunks, tone_then_silence
from livekit import rtc
from livekit.agents import stt
from livekit.plugins import deepgram

RATE = 16_000


async def stream(server: Server) -> list[stt.SpeechEvent]:
    async with aiohttp.ClientSession() as http:
        dg = deepgram.STT(
            api_key="any key", base_url=server.url("http") + "/v1/listen", http_session=http,
            interim_results=True, sample_rate=RATE, vad_events=True,
        )
        s = dg.stream()
        for c in chunks(tone_then_silence(RATE, 1.0), RATE):
            s.push_frame(rtc.AudioFrame(c, RATE, 1, len(c) // 2))
        s.flush()
        s.end_input()
        events = [e async for e in s]
        await s.aclose()
        return events




def test_a_stream_gives_interims_a_final_and_the_end_of_speech(server):
    events = asyncio.run(asyncio.wait_for(stream(server), 30))
    kinds = [e.type for e in events]
    text = lambda e: e.alternatives[0].text if e.alternatives else ""
    assert stt.SpeechEventType.START_OF_SPEECH in kinds, events
    assert any(e.type == stt.SpeechEventType.INTERIM_TRANSCRIPT and text(e).startswith("hello") for e in events), events
    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert finals and text(finals[0]).startswith("hello world."), events
    assert all(e.request_id for e in finals), finals
    assert stt.SpeechEventType.END_OF_SPEECH in kinds, events
    assert kinds.index(stt.SpeechEventType.END_OF_SPEECH) > kinds.index(stt.SpeechEventType.FINAL_TRANSCRIPT)
