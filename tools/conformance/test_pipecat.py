"""Pipecat's DeepgramSTTService: a Finalize on the speaker's stop, and a
transcript it marks finalized only when the answer says from_finalize."""

import asyncio

from conftest import chunks, tone_then_silence
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.tests.utils import SleepFrame, run_test

RATE = 16_000


def test_a_finalize_after_speech_gives_a_finalized_transcript(server):
    service = DeepgramSTTService(api_key="any key", base_url=server.url("ws"))
    tone = tone_then_silence(RATE, 1.0)[: 2 * RATE]
    frames = [SleepFrame(sleep=0.5)]
    frames += [InputAudioRawFrame(audio=c, sample_rate=RATE, num_channels=1) for c in chunks(tone, RATE)]
    # No silence first, so the answer to the Finalize carries the utterance.
    frames += [VADUserStoppedSpeakingFrame(), SleepFrame(sleep=2.0)]
    down, _ = asyncio.run(asyncio.wait_for(run_test(service, frames_to_send=frames), 60))
    interims = [f for f in down if isinstance(f, InterimTranscriptionFrame)]
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert any(f.text.startswith("hello") for f in interims), down
    assert finals, down
    done = [f for f in finals if f.finalized]
    assert done and done[0].text.startswith("hello world."), [(f.text, f.finalized) for f in finals]
