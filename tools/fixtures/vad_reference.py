"""Reference values for crates/turn's detector tests, from the offline harness's own path: vad.Vad, this folder's
offline detector, on streams cut from the public LibriSpeech clips in crates/backend-ort/tests/fixtures, one
with digital silence between its speech. Each stream's speech probability per 32 ms frame.

    python tools/fixtures/vad_reference.py <silero_vad.onnx> crates/turn/tests/fixtures/vad_reference.json
"""

import json
import sys
from pathlib import Path

import numpy as np

from vad import FRAME, Vad

CLIPS = Path(__file__).resolve().parents[2] / "crates/backend-ort/tests/fixtures/librispeech"
# Each stream's parts in order: (clip, first sample, end sample), or (None, samples) of zeros.
STREAMS = [
    [("121-123852-0000", 0, 64_000), (None, 9_600), ("121-123852-0000", 64_000, 96_000)],
    [("237-126133-0000", 0, 80_000)],
    [(None, 4_000), ("260-123288-0005", 16_000, 56_000)],
]


def part(p) -> np.ndarray:
    if p[0] is None:
        return np.zeros(p[1], dtype=np.float32)
    x = np.frombuffer((CLIPS / f"{p[0]}.s16").read_bytes(), dtype="<i2").astype(np.float32) / 32768.0
    assert p[2] <= len(x), p
    return x[p[1]: p[2]]


def main() -> None:
    streams = [np.concatenate([part(p) for p in s]) for s in STREAMS]
    probs = Vad(Path(sys.argv[1])).probabilities(streams)
    out = {
        "frame": FRAME,
        "streams": [
            {"parts": [list(p) for p in s], "probabilities": [round(float(v), 7) for v in pr]}
            for s, pr in zip(STREAMS, probs)
        ],
    }
    Path(sys.argv[2]).write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
