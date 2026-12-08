"""livekit-plugins-deepgram's streaming STT."""

import asyncio
import time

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


# The server's own /v2 tests end a turn at 600 ms of pause. The silence runs well past it and short of the
# server's default 5,000 ms, so an end of speech can only come from the timeout STTv2 sends.
EOT_TIMEOUT_MS = 600
TONE_S = 1.0
SILENCE_S = 3.0


async def stream_v2(server: Server, deadline_s: float) -> list[stt.SpeechEvent]:
    """One turn to /v2/listen through STTv2, pushed at real time: the tone, then silence until the end of
    speech comes. The input ends only after it, as STTv2 sends CloseStream when its input ends and a close
    ends no turn on /v2."""
    events: list[stt.SpeechEvent] = []
    ended = asyncio.Event()
    async with aiohttp.ClientSession() as http:
        dg = deepgram.STTv2(
            api_key="any key", base_url=server.url("ws") + "/v2/listen", http_session=http,
            sample_rate=RATE, eot_timeout_ms=EOT_TIMEOUT_MS,
        )
        s = dg.stream()

        async def read():
            async for e in s:
                events.append(e)
                if e.type == stt.SpeechEventType.END_OF_SPEECH:
                    ended.set()

        reader = asyncio.create_task(read())
        start = time.monotonic()
        for i, c in enumerate(chunks(tone_then_silence(RATE, TONE_S, SILENCE_S), RATE)):
            if ended.is_set():
                break
            s.push_frame(rtc.AudioFrame(c, RATE, 1, len(c) // 2))
            await asyncio.sleep(max(0.0, start + (i + 1) * 0.02 - time.monotonic()))
        try:
            await asyncio.wait_for(ended.wait(), max(0.0, start + deadline_s - time.monotonic()))
        except TimeoutError:
            pass
        s.end_input()
        await asyncio.wait_for(reader, 10)
        await s.aclose()
    return events


def test_a_v2_turn_gives_the_start_interims_a_final_and_the_end_of_speech(flux_server):
    events = asyncio.run(stream_v2(flux_server, TONE_S + SILENCE_S))
    kinds = [e.type for e in events]
    text = lambda e: e.alternatives[0].text if e.alternatives else ""
    seen = [(e.type.name, text(e)) for e in events]
    assert stt.SpeechEventType.END_OF_SPEECH in kinds, f"no end of speech within {TONE_S + SILENCE_S} s: {seen}"
    assert stt.SpeechEventType.START_OF_SPEECH in kinds, seen
    assert any(e.type == stt.SpeechEventType.INTERIM_TRANSCRIPT and text(e).startswith("hello") for e in events), seen
    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert finals and text(finals[0]).startswith("hello world"), seen
    assert kinds.index(stt.SpeechEventType.START_OF_SPEECH) < kinds.index(stt.SpeechEventType.FINAL_TRANSCRIPT), seen
    assert kinds.index(stt.SpeechEventType.END_OF_SPEECH) > kinds.index(stt.SpeechEventType.FINAL_TRANSCRIPT), seen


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
