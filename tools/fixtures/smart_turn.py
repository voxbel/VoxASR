"""Smart Turn v3.2 (pipecat-ai/smart-turn-v3, BSD-2-Clause) scored offline, as its authors' `inference.py` does:
the last 8 s of 16 kHz audio before the moment scored, zeros in front when there is less, through Whisper's
feature extractor, into the ONNX model, whose output is the probability that the turn is over."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import WhisperFeatureExtractor

RATE = 16000
WINDOW = 8 * RATE


class SmartTurn:
    def __init__(self, model: Path, threads: int = 1):
        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
        self.features = WhisperFeatureExtractor(chunk_length=8)

    @staticmethod
    def window(x: np.ndarray, from_ms: int, at_ms: int) -> np.ndarray:
        """`x` (16 kHz) from `from_ms` to `at_ms`, at most its last 8 s, zeros in front to make 8 s."""
        end = min(len(x), at_ms * RATE // 1000)
        w = x[max(0, from_ms * RATE // 1000, end - WINDOW): end]
        return np.pad(w, (WINDOW - len(w), 0)) if len(w) < WINDOW else w

    def scores(self, windows: list[np.ndarray]) -> np.ndarray:
        if not windows:
            return np.zeros(0, dtype=np.float32)
        feats = self.features(windows, sampling_rate=RATE, return_tensors="np", padding="max_length",
                              max_length=WINDOW, truncation=True, do_normalize=True)
        x = feats.input_features.astype(np.float32)
        return self.session.run(None, {"input_features": x})[0].reshape(-1)


def scorer(model: SmartTurn, x: np.ndarray, batch: int):
    def score(windows: list[tuple[int, int]]) -> list[float]:
        out: list[float] = []
        for k in range(0, len(windows), batch):
            part = windows[k: k + batch]
            out += model.scores([SmartTurn.window(x, f, a) for f, a in part]).tolist()
        return out

    return score
