"""Our whole encoder (the host's encoder-run) against the references, with
no pass mark (a block's or a layer's bound does not carry to the encoder
output): each layer's output against its own reference (tools/
encoder_refs.py, the CPU provider's run of the whole graph), where every
layer's input is our layer before's, and the encoder's output against the
CPU provider's.

    python -I tools/encoder_check.py --layers RUN/layers --got DIR
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402
from reference import errors, line  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=Path, required=True)
    ap.add_argument("--got", type=Path, required=True)
    a = ap.parse_args()
    got, attrs = blob.load(a.got)
    for layer in range(int(attrs["layers"])):
        r, _ = blob.load(a.layers / str(layer) / "refs")
        print(line(f"layer {layer} out vs its reference", errors(got[f"out{layer}"], r["ref8_out"])))
    ref, _ = blob.load(a.layers / "encoder")
    last = got[f"out{int(attrs['layers']) - 1}"]
    ours = last.astype(np.float32).transpose(0, 2, 1)
    print(line("encoder outputs vs the CPU provider's", errors(ours, ref["outputs"])))


if __name__ == "__main__":
    main()
