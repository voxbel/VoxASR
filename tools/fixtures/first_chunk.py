"""Per lookahead, where NeMo's tokens on the parity clips differ between its
default first chunk (1 + 8R frames, no pre-encode cache, nothing dropped)
and the padded one VoxASR runs (`pad_and_drop_preencoded`). Each
clip streamed whole through NeMo 3.0.0 on the CPU, as NeMo's own streaming
script runs it. Prints the differing stretches as text.

    python -I tools/fixtures/first_chunk.py --checkpoint .../nemotron-speech-streaming-en-0.6b.nemo \\
        --clips crates/backend-ort/tests/fixtures/librispeech
"""

import argparse
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "export"))
import streaming  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--clips", type=Path, required=True)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(min(16, torch.get_num_threads()))
    model = streaming.load(args.checkpoint)
    text = model.tokenizer.ids_to_text
    for right, ms in streaming.LOOKAHEADS.items():
        streaming.set_lookahead(model, right)
        differ = total = 0
        for id_, clip in streaming.clips(args.clips):
            runs = {}
            for pad in (False, True):
                chunks = streaming.windows(model, clip, None, pad_and_drop=pad)
                runs[pad] = [t[0] for t in streaming.tokens(model, chunks, pad_and_drop=pad)]
            default, padded = runs[False], runs[True]
            total += len(padded)
            for op, a0, a1, b0, b1 in difflib.SequenceMatcher(a=default, b=padded, autojunk=False).get_opcodes():
                if op == "equal":
                    continue
                differ += max(a1 - a0, b1 - b0)
                print(f"{ms} ms, {id_}, token {b0}: default {text(default[a0:a1])!r}, padded {text(padded[b0:b1])!r}")
        print(f"{ms} ms: {differ} of {total} tokens differ", flush=True)


if __name__ == "__main__":
    main()
