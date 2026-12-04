"""openai's HTTP transcription, audio.transcriptions.create, as the SDK and
the agent frameworks' HTTP modes (livekit-plugins-openai, Pipecat's
OpenAISTTService) call it: json, text, verbose_json and a stream."""

import asyncio
import io
import wave

import openai
import pytest
from conftest import Server, chunks, tone_then_silence
from livekit import rtc
from livekit.agents.utils import http_context
from livekit.plugins import openai as lk_openai
from openai import OpenAI
from pipecat.frames.frames import (
    InputAudioRawFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.tests.utils import SleepFrame, run_test

RATE = 16_000


def wav(pcm: bytes, rate: int = RATE) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out.getvalue()


def client(server: Server) -> OpenAI:
    return OpenAI(api_key="any key", base_url=server.url("http") + "/v1", max_retries=0)


AUDIO = wav(tone_then_silence(RATE, 1.0))


def test_json_carries_the_text_and_the_audios_length(server):
    t = client(server).audio.transcriptions.create(
        file=("audio.wav", AUDIO, "audio/wav"), model="gpt-4o-mini-transcribe", language="en",
        prompt="names", temperature=0.0, include=["logprobs"], response_format="json")
    assert t.text.startswith("hello world."), t
    assert t.usage.type == "duration" and t.usage.seconds == pytest.approx(2.0, abs=0.05), t


def test_text_is_the_text_alone(server):
    t = client(server).audio.transcriptions.create(
        file=("audio.wav", AUDIO, "audio/wav"), model="gpt-4o-transcribe", response_format="text")
    assert isinstance(t, str) and t.startswith("hello world."), t


def test_verbose_json_carries_segments_and_words(server):
    t = client(server).audio.transcriptions.create(
        file=("audio.wav", AUDIO, "audio/wav"), model="whisper-1", response_format="verbose_json",
        timestamp_granularities=["word", "segment"])
    assert t.text.startswith("hello world.") and t.language == "en", t
    assert t.duration == pytest.approx(2.0, abs=0.05), t
    assert t.segments and t.segments[0].text and t.segments[0].end > t.segments[0].start, t
    assert [w.word for w in t.words][:2] == ["hello", "world"], t
    assert all(0 <= w.start <= w.end <= t.duration for w in t.words), t


def test_a_stream_gives_deltas_then_the_text(server):
    events = list(client(server).audio.transcriptions.create(
        file=("audio.wav", AUDIO, "audio/wav"), model="gpt-4o-mini-transcribe", stream=True))
    kinds = [e.type for e in events]
    assert kinds[-1] == "transcript.text.done" and set(kinds[:-1]) == {"transcript.text.delta"}, kinds
    assert events[-1].text.startswith("hello world."), events[-1]
    assert "".join(e.delta for e in events[:-1]).strip() == events[-1].text, events


def test_audio_it_cannot_read_is_a_bad_request_naming_what_it_takes(server):
    with pytest.raises(openai.BadRequestError) as e:
        client(server).audio.transcriptions.create(
            file=("audio.mp3", b"ID3\x03" + bytes(64), "audio/mpeg"), model="gpt-4o-mini-transcribe")
    assert e.value.status_code == 400 and "a WAV file" in e.value.message, e.value


@pytest.mark.parametrize("model", ["gpt-4o-mini-transcribe", "whisper-1"])
def test_livekits_http_mode_recognizes_a_buffer(server, model):
    async def recognize():
        async with http_context.open():
            o = lk_openai.STT(model=model, use_realtime=False, api_key="any key",
                              base_url=server.url("http") + "/v1")
            pcm = tone_then_silence(RATE, 1.0)
            frames = [rtc.AudioFrame(c, RATE, 1, len(c) // 2) for c in chunks(pcm, RATE)]
            return await o.recognize(frames)

    event = asyncio.run(asyncio.wait_for(recognize(), 30))
    assert event.alternatives[0].text.startswith("hello world."), event


def test_pipecats_segmented_service_transcribes_what_its_vad_bounds(server):
    service = OpenAISTTService(api_key="any key", base_url=server.url("http") + "/v1")
    tone = tone_then_silence(RATE, 1.0)
    frames = [VADUserStartedSpeakingFrame()]
    frames += [InputAudioRawFrame(audio=c, sample_rate=RATE, num_channels=1) for c in chunks(tone, RATE)]
    frames += [VADUserStoppedSpeakingFrame(), SleepFrame(sleep=2.0)]
    down, _ = asyncio.run(asyncio.wait_for(run_test(service, frames_to_send=frames), 60))
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert finals and finals[0].text.startswith("hello world."), down
