"""NVIDIA's own Riva client (nvidia-riva-client) and Pipecat's NVIDIA STT
services against the server's Riva gRPC API."""

import asyncio
import io
import wave

import grpc
import pytest
import riva.client
from conftest import chunks, tone_then_silence
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.nvidia.stt import NvidiaSegmentedSTTService, NvidiaSTTService
from pipecat.tests.utils import SleepFrame, run_test
from riva.client.proto import riva_asr_pb2

RATE = 16_000


def service(server, tls: bool = False) -> riva.client.ASRService:
    auth = riva.client.Auth(
        ssl_root_cert=str(server.cert) if tls else None,
        use_ssl=tls,
        uri=f"{server.host}:{server.grpc_port}",
    )
    return riva.client.ASRService(auth)


def recognition(model: str = "", **kw) -> riva.client.RecognitionConfig:
    return riva.client.RecognitionConfig(
        encoding=riva.client.AudioEncoding.LINEAR_PCM,
        sample_rate_hertz=RATE,
        language_code="en-US",
        max_alternatives=1,
        model=model,
        **kw,
    )


def streamed(asr: riva.client.ASRService, config: riva.client.RecognitionConfig) -> list:
    stream = riva.client.StreamingRecognitionConfig(config=config, interim_results=True)
    pcm = tone_then_silence(RATE, 1.0)
    return [r for resp in asr.streaming_response_generator(chunks(pcm, RATE), stream) for r in resp.results]


def test_a_stream_gets_interims_then_finals_with_word_times_on_finals_only(server):
    results = streamed(service(server), recognition(enable_word_time_offsets=True))
    interims = [r for r in results if not r.is_final]
    finals = [r for r in results if r.is_final]
    assert interims and finals, results
    assert all(not r.alternatives[0].words for r in interims), interims
    assert finals[0].alternatives[0].transcript.startswith("hello"), finals
    words = [w for r in finals for w in r.alternatives[0].words]
    assert words and all(0 <= w.start_time < w.end_time for w in words), words


def test_a_file_through_recognize_comes_back_as_one_result(server):
    pcm = tone_then_silence(RATE, 1.0)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    asr = service(server)
    for audio, config in [(pcm, recognition()), (out.getvalue(), riva.client.RecognitionConfig())]:
        response = asr.offline_recognize(audio, config)
        assert len(response.results) == 1, response
        assert response.results[0].alternatives[0].transcript.startswith("hello"), response


def test_a_lookahead_by_model_name(server):
    asr = service(server)
    loaded = asr.stub.GetRivaSpeechRecognitionConfig(riva_asr_pb2.RivaSpeechRecognitionConfigRequest())
    assert [m.model_name for m in loaded.model_config] == ["voxasr-160", "voxasr-560"], loaded
    finals = [r for r in streamed(asr, recognition(model="voxasr-560")) if r.is_final]
    assert finals and finals[0].alternatives[0].transcript.startswith("hello"), finals
    with pytest.raises(grpc.RpcError) as refused:
        streamed(asr, recognition(model="voxasr-1120"))
    assert refused.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "model" in refused.value.details()


def test_a_stream_over_tls(tls_server):
    finals = [r for r in streamed(service(tls_server, tls=True), recognition()) if r.is_final]
    assert finals and finals[0].alternatives[0].transcript.startswith("hello"), finals


def nvidia(cls, server):
    return cls(
        server=f"{server.host}:{server.grpc_port}",
        use_ssl=False,
        model_function_map={"function_id": "", "model_name": ""},
        sample_rate=RATE,
    )


def test_pipecats_streaming_nvidia_service_gets_interims_and_a_final(server):
    tone = tone_then_silence(RATE, 1.0)
    frames = [SleepFrame(sleep=0.5)]
    frames += [InputAudioRawFrame(audio=c, sample_rate=RATE, num_channels=1) for c in chunks(tone, RATE)]
    frames += [SleepFrame(sleep=2.0)]
    down, _ = asyncio.run(asyncio.wait_for(run_test(nvidia(NvidiaSTTService, server), frames_to_send=frames), 60))
    interims = [f for f in down if isinstance(f, InterimTranscriptionFrame)]
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert any(f.text.startswith("hello") for f in interims), down
    assert finals and finals[0].text.startswith("hello"), down


def test_pipecats_segmented_nvidia_service_transcribes_each_segment_through_recognize(server):
    tone = tone_then_silence(RATE, 1.0)
    frames = [SleepFrame(sleep=0.5), VADUserStartedSpeakingFrame()]
    frames += [InputAudioRawFrame(audio=c, sample_rate=RATE, num_channels=1) for c in chunks(tone, RATE)]
    frames += [VADUserStoppedSpeakingFrame(), SleepFrame(sleep=2.0)]
    service = nvidia(NvidiaSegmentedSTTService, server)
    down, _ = asyncio.run(asyncio.wait_for(run_test(service, frames_to_send=frames), 60))
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert finals and finals[0].text.startswith("hello"), down
