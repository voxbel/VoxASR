"""Pipecat's OpenAIRealtimeSTTService with its default turn detection off:
it configures the session on session.created and commits on its own
VAD's stop."""

import asyncio

from conftest import chunks, tone_then_silence
from pipecat.frames.frames import InputAudioRawFrame, TranscriptionFrame, VADUserStoppedSpeakingFrame
from pipecat.services.openai.stt import OpenAIRealtimeSTTService
from pipecat.tests.utils import SleepFrame, run_test

RATE = 24_000


def test_a_commit_on_the_users_stop_gives_its_transcript(realtime_server):
    service = OpenAIRealtimeSTTService(api_key="any key", base_url=realtime_server.url("ws") + "/v1/realtime")
    tone = tone_then_silence(RATE, 1.0)[: 2 * RATE]
    frames = [SleepFrame(sleep=0.5)]
    frames += [InputAudioRawFrame(audio=c, sample_rate=RATE, num_channels=1) for c in chunks(tone, RATE)]
    frames += [VADUserStoppedSpeakingFrame(), SleepFrame(sleep=2.0)]
    down, _ = asyncio.run(asyncio.wait_for(run_test(service, frames_to_send=frames), 60))
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert finals and finals[0].text.startswith("hello world."), down
