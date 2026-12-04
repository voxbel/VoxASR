"""One layer of our chained encoder (the host's encoder-run) against the
NumPy reading of that layer (tools/layer_ref.py `whole`) on the same input:
our layer before's output in place of the reference's, the layer's own
caches, masks and position encoding. If ours equals the reading there, an
outlier in the chained output is its input's, not the layer's kernels'.

    python3 -I tools/chain_trace.py --layers RUN/layers --got ENCODER_OUT --layer L
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402
from layer_ref import whole  # noqa: E402
from reference import errors, line  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=Path, required=True)
    ap.add_argument("--got", type=Path, required=True)
    ap.add_argument("--layer", type=int, required=True)
    a = ap.parse_args()
    got, _ = blob.load(a.got)
    r, _ = blob.load(a.layers / str(a.layer) / "refs")
    p, attrs = blob.load(a.layers / str(a.layer) / "params")
    r = dict(r)
    r["x"] = got[f"out{a.layer - 1}"]
    w = whole(r, p, attrs)["out"]
    ours = got[f"out{a.layer}"].astype(np.float64)
    print(line(f"layer {a.layer}, ours vs the NumPy reading on our own input", errors(ours, w)))
    print(line(f"layer {a.layer}, the reference vs the NumPy reading on its input", errors(r["ref8_out"], whole(
        {**r, "x": blob.load(a.layers / str(a.layer) / "refs")[0]["x"]}, p, attrs)["out"])))
    d = np.abs(ours - w)
    i = np.unravel_index(np.argmax(d), d.shape)
    print(f"largest difference {d[i]:.4g} at {tuple(int(v) for v in i)}: ours {ours[i]:.4g}, the reading {w[i]:.4g}; "
          f"the reference's own value there {float(r['ref8_out'][i]):.4g}")


if __name__ == "__main__":
    main()
