"""livekit-plugins-openai's realtime STT with a server-VAD model: it never
commits, and closes the socket once its input ends (stt.py `closing_ws`),
so its final and END_OF_SPEECH come from that close at any stop.
test_openai_realtime.py is the suite that rests on server_vad's default."""

import asyncio

from conftest import Server, chunks, tone_then_silence
from livekit import rtc
from livekit.agents import stt
from livekit.agents.utils import http_context
from livekit.plugins import openai

RATE = 24_000


async def stream(server: Server) -> list[stt.SpeechEvent]:
    async with http_context.open():
        o = openai.STT(model="gpt-4o-mini-transcribe", use_realtime=True, api_key="any key",
                       base_url=server.url("http") + "/v1")
        s = o.stream()
        for c in chunks(tone_then_silence(RATE, 1.0), RATE):
            s.push_frame(rtc.AudioFrame(c, RATE, 1, len(c) // 2))
        s.flush()
        s.end_input()
        events = [e async for e in s]
        await s.aclose()
        return events


def test_a_stream_gives_a_final_between_the_servers_speech_events(realtime_server):
    events = asyncio.run(asyncio.wait_for(stream(realtime_server), 30))
    kinds = [e.type for e in events]
    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert finals and finals[0].alternatives[0].text.startswith("hello world."), events
    assert all(f.request_id for f in finals), finals
    assert stt.SpeechEventType.START_OF_SPEECH in kinds and stt.SpeechEventType.END_OF_SPEECH in kinds, kinds
