"""A stream's language, and the detected one under auto, through the
clients' own libraries against a server of the multilingual release on a
card: a German FLEURS clip gives German text, and
under auto the clients see `de` or `de-DE` where each protocol puts it.
Skipped, naming why, without VOXASR_RELEASE_3_5."""

import asyncio
import base64
import io
import json
import re
import wave
from pathlib import Path

import numpy as np
import riva.client
import soxr
from conftest import Server, chunks
from deepgram import AsyncDeepgramClient, DeepgramClientEnvironment
from deepgram.listen.v1.types import ListenV1CloseStream, ListenV1Results
from openai import AsyncOpenAI, OpenAI

RATE = 16_000
FLEURS = Path(__file__).resolve().parents[2] / "crates/backend-cuda/tests/fixtures/fleurs"


def clip(name: str) -> tuple[bytes, str]:
    """A FLEURS clip as 16 kHz linear16 with two seconds of silence after, and its text."""
    meta = next(c for c in json.loads((FLEURS / "clips.json").read_text()) if c["id"] == name)
    return (FLEURS / f"{name}.s16").read_bytes() + bytes(4 * RATE), meta["text"]


GERMAN, GERMAN_TEXT = clip("de_de-1660")


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def german(transcript: str):
    """Most of the clip's words, which no English or Japanese transcript gives."""
    want = words(GERMAN_TEXT)
    got = words(transcript)
    assert len(want & got) >= len(want) / 2, (transcript, GERMAN_TEXT)


async def deepgram(server: Server, language: str) -> list:
    env = DeepgramClientEnvironment(
        base=server.url("http"), production=server.url("ws"), agent=server.url("ws"), agent_rest=server.url("http"))
    client = AsyncDeepgramClient(api_key="any key", environment=env)
    got = []
    async with client.listen.v1.connect(
        model="nova-3", language=language, encoding="linear16", sample_rate=str(RATE), channels="1",
        punctuate="true",
    ) as conn:
        async def send():
            for c in chunks(GERMAN, RATE):
                await conn.send_media(c)
            await conn.send_close_stream(ListenV1CloseStream(type="CloseStream"))

        sender = asyncio.create_task(send())
        async for message in conn:
            got.append(message)
        await sender
    for m in got:
        type(m).model_validate(m.model_dump(mode="json"))
    return [m for m in got if isinstance(m, ListenV1Results) and m.is_final]


def test_deepgram_takes_the_streams_language_and_sends_the_detected_one_under_multi(release_3_5):
    finals = asyncio.run(asyncio.wait_for(deepgram(release_3_5, "de"), 60))
    german(" ".join(f.channel.alternatives[0].transcript for f in finals))
    assert all("languages" not in f.channel.alternatives[0].model_dump(exclude_none=True) for f in finals), finals
    finals = asyncio.run(asyncio.wait_for(deepgram(release_3_5, "multi"), 60))
    # The clip is past the 10 s segment, so its utterance's first final is a
    # segment, which carries no tag: only a final at an endpoint, a finish or a
    # close does. The endpoint's carries it.
    ends = [f for f in finals if f.speech_final]
    assert ends, finals
    for f in ends:
        a = f.channel.alternatives[0].model_dump()
        assert a["languages"] == ["de"], a
        assert {w["language"] for w in a["words"]} == {"de"}, a


def wav(pcm: bytes) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return out.getvalue()


def test_openais_file_takes_the_language_and_names_the_detected_one_under_auto(release_3_5):
    client = OpenAI(api_key="any key", base_url=release_3_5.url("http") + "/v1", max_retries=0)
    file = ("de.wav", wav(GERMAN), "audio/wav")
    t = client.audio.transcriptions.create(file=file, model="gpt-4o-transcribe", language="de")
    german(t.text)
    assert t.model_dump().get("languages") is None, t
    t = client.audio.transcriptions.create(file=file, model="gpt-4o-transcribe")
    german(t.text)
    assert t.model_dump()["languages"] == [{"code": "de"}], t
    v = client.audio.transcriptions.create(file=file, model="whisper-1", response_format="verbose_json")
    assert v.language == "de", v


async def realtime(server: Server, transcription: dict) -> dict:
    client = AsyncOpenAI(api_key="any key", base_url=server.url("http") + "/v1")
    async with client.realtime.connect(extra_query={"intent": "transcription"}) as conn:
        await conn.recv()
        await conn.session.update(session={"type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24_000}, "transcription": transcription,
            "turn_detection": None}}})
        pcm24 = upsampled(GERMAN)
        for c in chunks(pcm24, 24_000, 50):
            await conn.input_audio_buffer.append(audio=base64.b64encode(c).decode())
        await conn.input_audio_buffer.commit()
        async for e in conn:
            if e.type == "conversation.item.input_audio_transcription.completed":
                return e.model_dump()
    raise AssertionError("no completed")


def upsampled(pcm16k: bytes) -> bytes:
    """16 kHz linear16 to 24 kHz, as OpenAI's PCM is, by a band-limited resampler: a linear one's
    images change what the model hears enough to cost the utterance's last mark and tag."""
    x = np.frombuffer(pcm16k, dtype="<i2").astype(np.float32) / 32768
    y = soxr.resample(x, RATE, 24_000)
    return (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


def test_openais_realtime_takes_the_language_and_names_the_detected_one_under_auto(release_3_5):
    done = asyncio.run(asyncio.wait_for(realtime(release_3_5, {"model": "gpt-4o-transcribe", "language": "de"}), 60))
    german(done["transcript"])
    assert done.get("languages") is None, done
    done = asyncio.run(asyncio.wait_for(realtime(release_3_5, {"model": "gpt-4o-transcribe"}), 60))
    german(done["transcript"])
    assert done["languages"] == [{"code": "de"}], done


def riva_finals(server: Server, language_code: str) -> list:
    asr = riva.client.ASRService(riva.client.Auth(uri=f"{server.host}:{server.grpc_port}"))
    config = riva.client.RecognitionConfig(
        encoding=riva.client.AudioEncoding.LINEAR_PCM, sample_rate_hertz=RATE, language_code=language_code,
        max_alternatives=1, enable_word_time_offsets=True, enable_automatic_punctuation=True)
    stream = riva.client.StreamingRecognitionConfig(config=config, interim_results=False)
    return [r for resp in asr.streaming_response_generator(chunks(GERMAN, RATE), stream)
            for r in resp.results if r.is_final]


def test_riva_takes_the_language_code_and_names_the_detected_locale_under_auto(release_3_5):
    finals = riva_finals(release_3_5, "de-DE")
    german(" ".join(f.alternatives[0].transcript for f in finals))
    assert all(not f.alternatives[0].language_code for f in finals), finals
    finals = [f for f in riva_finals(release_3_5, "") if f.alternatives[0].words]
    assert finals, finals
    for f in finals:
        a = f.alternatives[0]
        assert list(a.language_code) == ["de-DE"], a
        assert {w.language_code for w in a.words} == {"de-DE"}, a
