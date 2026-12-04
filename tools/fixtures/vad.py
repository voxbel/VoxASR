"""Silero VAD (v6.2.3's ONNX, MIT) over many 16 kHz streams at once, and its probabilities as speech intervals.

The frame loop follows Silero's `OnnxWrapper`: 512-sample frames, each with the previous frame's last 64 samples
in front, and the recurrent state carried per stream."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

RATE = 16000
FRAME = 512
CONTEXT = 64
FRAME_MS = FRAME * 1000 // RATE  # 32


class Vad:
    def __init__(self, model: Path, threads: int = 1):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])

    def probabilities(self, streams: list[np.ndarray]) -> list[np.ndarray]:
        """Each stream's speech probability per 32 ms frame; a stream's last partial frame is dropped."""
        frames = [len(s) // FRAME for s in streams]
        n = max(frames, default=0)
        batch = len(streams)
        audio = np.zeros((batch, n * FRAME), dtype=np.float32)
        for i, s in enumerate(streams):
            audio[i, : frames[i] * FRAME] = s[: frames[i] * FRAME]
        state = np.zeros((2, batch, 128), dtype=np.float32)
        context = np.zeros((batch, CONTEXT), dtype=np.float32)
        sr = np.array(RATE, dtype=np.int64)
        out = np.zeros((batch, n), dtype=np.float32)
        for f in range(n):
            x = np.concatenate([context, audio[:, f * FRAME : (f + 1) * FRAME]], axis=1)
            prob, state = self.session.run(None, {"input": x, "state": state, "sr": sr})
            out[:, f] = prob[:, 0]
            context = x[:, -CONTEXT:]
        return [out[i, : frames[i]] for i in range(batch)]


def intervals(probs: np.ndarray, threshold: float = 0.5, neg_threshold: float = 0.35,
              min_speech_ms: int = 250, frame_ms: int = FRAME_MS) -> list[tuple[int, int]]:
    """Speech from a frame at or over `threshold` until a frame under `neg_threshold` (Silero's hysteresis), in
    milliseconds of `frame_ms` frames; runs shorter than `min_speech_ms` dropped."""
    out = []
    start = None
    for f, p in enumerate(probs):
        if start is None and p >= threshold:
            start = f
        elif start is not None and p < neg_threshold:
            out.append((start * frame_ms, f * frame_ms))
            start = None
    if start is not None:
        out.append((start * frame_ms, len(probs) * frame_ms))
    return [(s, e) for s, e in out if e - s >= min_speech_ms]
