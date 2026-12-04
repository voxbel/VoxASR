"""Reference values for crates/turn's tests, from Smart Turn's own path: transformers' WhisperFeatureExtractor
and smart_turn.SmartTurn, this folder's offline scorer. For windows of the public
LibriSpeech clips in crates/backend-ort/tests/fixtures, shorter and longer than Smart Turn's 8 s: the features at some
frames and the model's probability.

    python tools/fixtures/smart_turn_reference.py <smart-turn-v3.2-gpu.onnx> crates/turn/tests/fixtures/reference.json
"""

import json
import sys
from pathlib import Path

import numpy as np

from smart_turn import WINDOW, SmartTurn

CLIPS = Path(__file__).resolve().parents[2] / "crates/backend-ort/tests/fixtures/librispeech"
# (clip, first sample, end sample): a turn's audio as the engine hands it, at 16 kHz.
WINDOWS = [
    ("121-123852-0000", 0, 4_800),
    ("121-123852-0000", 16_000, 32_000),
    ("237-126133-0000", 8_000, 56_000),
    ("260-123288-0005", 0, 127_999),
    ("672-122797-0001", 32_000, 160_000),
    ("121-123852-0000", 20_000, 212_000),
]
FRAMES = [0, 1, 2, *range(50, 800, 50), 797, 798, 799]


def audio(clip: str, start: int, end: int) -> np.ndarray:
    x = np.frombuffer((CLIPS / f"{clip}.s16").read_bytes(), dtype="<i2").astype(np.float32) / 32768.0
    assert end <= len(x), (clip, end, len(x))
    return x[start:end]


def main() -> None:
    model = SmartTurn(Path(sys.argv[1]))
    windows = [SmartTurn.window(audio(c, s, e), 0, (e - s) * 1000 // 16000 + 1) for c, s, e in WINDOWS]
    assert all(len(w) == WINDOW for w in windows)
    feats = model.features(windows, sampling_rate=16000, return_tensors="np", padding="max_length",
                           max_length=WINDOW, truncation=True, do_normalize=True).input_features
    probs = model.scores(windows)
    out = {
        "frames": FRAMES,
        "windows": [
            {
                "clip": c,
                "from": s,
                "to": e,
                "features": [[round(float(v), 6) for v in feats[i][:, f]] for f in FRAMES],
                "probability": round(float(probs[i]), 7),
            }
            for i, (c, s, e) in enumerate(WINDOWS)
        ],
    }
    Path(sys.argv[2]).write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
