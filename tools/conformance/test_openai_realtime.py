"""openai's Realtime client in a transcription session: server VAD, and
client commits with turn detection off."""

import asyncio
import base64

from conftest import Server, chunks, tone_then_silence
from openai import AsyncOpenAI

RATE = 24_000


async def session(server: Server, turn_detection, commit: bool) -> list:
    client = AsyncOpenAI(api_key="any key", base_url=server.url("http") + "/v1")
    events = []
    async with client.realtime.connect(extra_query={"intent": "transcription"}) as conn:
        events.append(await conn.recv())
        await conn.session.update(session={"type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": RATE},
            "transcription": {"model": "gpt-4o-mini-transcribe"},
            "turn_detection": turn_detection}}})
        # 2 s of silence holds server VAD's 800 ms default after the fake's trailing piece.
        for c in chunks(tone_then_silence(RATE, 1.0, silence=2.0), RATE, 50):
            await conn.input_audio_buffer.append(audio=base64.b64encode(c).decode())
        if commit:
            await conn.input_audio_buffer.commit()
        async for e in conn:
            events.append(e)
            if e.type == "conversation.item.input_audio_transcription.completed":
                break
    return events


def test_server_vad_ends_the_item_and_completes_it(server):
    events = asyncio.run(asyncio.wait_for(session(server, {"type": "server_vad"}, False), 30))
    kinds = [e.type for e in events]
    assert kinds[0] == "session.created" and "session.updated" in kinds, kinds
    assert kinds[-1] == "conversation.item.input_audio_transcription.completed", kinds
    assert "input_audio_buffer.speech_started" in kinds and "input_audio_buffer.speech_stopped" in kinds, kinds
    deltas = [e for e in events if e.type == "conversation.item.input_audio_transcription.delta"]
    done = events[-1]
    assert deltas and all(d.item_id == done.item_id for d in deltas), events
    assert done.transcript.startswith("hello world."), done
    assert done.usage.type == "duration" and done.usage.seconds > 0, done


def test_a_commit_with_turn_detection_off_is_committed_then_completed(server):
    events = asyncio.run(asyncio.wait_for(session(server, None, True), 30))
    kinds = [e.type for e in events]
    assert kinds[-1] == "conversation.item.input_audio_transcription.completed", kinds
    assert "input_audio_buffer.speech_started" not in kinds, kinds
    committed = next(e for e in events if e.type == "input_audio_buffer.committed")
    assert committed.item_id == events[-1].item_id, events
    assert kinds.index("input_audio_buffer.committed") < len(kinds) - 1, kinds
    assert events[-1].transcript.startswith("hello world."), events[-1]
