"""The pre-encoder's NumPy reading (the kernel
check for kernels with no quantiser): each stage in float64 from the
references' own input to it (pre_refs.py), rounded to fp16 where the graph
rounds, against voxasr-cuda-check pre-stages' output. With --whole,
pre-run's output and the CPU provider's against the reading of the whole
pre-encoder from the features, reported with no pass mark.

    python -I tools/cuda/pre_ref.py --refs PRE --got DIR [--whole] [--rule ulp|bound]

`--rule bound` (the default, for summing stages with no
quantiser): every element of a stage that sums (the convolutions and the
output product) lies within fp32 accumulation's error bound of the exact
sum, n * 2^-24 * sum|terms| plus half an fp16 ulp of it; the share exactly
equal is reported, with no floor. A stage that does not sum (the cast, the
bias) is at least 99.9% equal and every difference one fp16 ulp, as
`--rule ulp` holds every stage.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402

EQUAL = 0.999
ULPS = 1
SKIP = 2


def f16(a):
    return np.asarray(a, dtype=np.float64).astype(np.float16)


def pad(x, pads):
    """The graph's Pad: pads [N, C, T, F] begins then ends."""
    b, e = pads[:4], pads[4:]
    return np.pad(x, [(b[i], e[i]) for i in range(4)])


def conv3(x, w, b, pads, stride):
    """A 3x3 convolution, one input channel to many (w [C][1][3][3]) or
    depthwise (x with C channels), in float64."""
    xp = pad(x.astype(np.float64), pads)
    win = sliding_window_view(xp, (3, 3), axis=(2, 3))[:, :, ::stride[0], ::stride[1]]
    w = w.astype(np.float64)[:, 0]
    if x.shape[1] == 1:
        y = np.einsum("rtfij,cij->rctf", win[:, 0], w)
    else:
        y = np.einsum("rctfij,cij->rctf", win, w)
    return y + b.astype(np.float64)[None, :, None, None]


def pointwise(x, w, b):
    r, c, t, f = x.shape
    flat = x.astype(np.float64).transpose(0, 2, 3, 1).reshape(-1, c)
    y = flat @ w.astype(np.float64)[:, :, 0, 0].T + b.astype(np.float64)
    return y.reshape(r, t, f, -1).transpose(0, 3, 1, 2)


def ulp16(v):
    v = np.abs(np.asarray(v, dtype=np.float64))
    return 2.0 ** (np.floor(np.log2(np.maximum(v, 2.0 ** -14))) - 10)


class Reading:
    def __init__(self, refs: dict, attrs: dict):
        self.r, self.a = refs, attrs

    def conv(self, name, x, relu):
        c = self.a["convs"][name]
        pads = self.a["pads"][{"conv.0": "pad0", "conv.2": "pad2", "conv.5": "pad5"}[name]]
        y = f16(conv3(x, self.r[f"{name}.weight"], self.r[f"{name}.bias"], pads, c["strides"]))
        return np.maximum(y, np.float16(0)) if relu else y

    def pw(self, name, x):
        return np.maximum(f16(pointwise(x, self.r[f"{name}.weight"], self.r[f"{name}.bias"])), np.float16(0))

    def mm(self, flat):
        return f16(flat.astype(np.float64) @ self.r["out.weight"].astype(np.float64))

    def bias(self, mm):
        return f16(mm[:, SKIP:].astype(np.float64) + self.r["out.bias"].astype(np.float64))

    def x16(self, audio):
        return f16(audio.astype(np.float64).transpose(0, 2, 1))[:, None]

    def stages(self):
        """Each stage on the references' own input to it."""
        r = self.r
        return {
            "x16": self.x16(r["audio"]),
            "conv0": self.conv("conv.0", r["x16"], True),
            "dw2": self.conv("conv.2", r["dw2_in"], False),
            "pw3": self.pw("conv.3", r["pw3_in"]),
            "dw5": self.conv("conv.5", r["dw5_in"], False),
            "pw6": self.pw("conv.6", r["pw6_in"]),
            "mm": self.mm(r["flat"]),
            "out": self.bias(r["mm"]),
        }

    def exact(self):
        """Each stage's exact sum before rounding, its terms' absolute sum and
        their count, on the references' own inputs."""
        r, a = self.r, self.a
        def conv(name, x, pk):
            c = a["convs"][name]
            e = conv3(x, r[f"{name}.weight"], r[f"{name}.bias"], a["pads"][pk], c["strides"])
            m = conv3(np.abs(x.astype(np.float64)), np.abs(r[f"{name}.weight"].astype(np.float64)),
                      np.abs(r[f"{name}.bias"].astype(np.float64)), a["pads"][pk], c["strides"])
            return e, m, 10
        def pw(name, x):
            e = pointwise(x, r[f"{name}.weight"], r[f"{name}.bias"])
            m = pointwise(np.abs(x.astype(np.float64)), np.abs(r[f"{name}.weight"].astype(np.float64)),
                          np.abs(r[f"{name}.bias"].astype(np.float64)))
            return e, m, x.shape[1] + 1
        w = r["out.weight"].astype(np.float64)
        return {
            "conv0": conv("conv.0", r["x16"], "pad0"),
            "dw2": conv("conv.2", r["dw2_in"], "pad2"),
            "pw3": pw("conv.3", r["pw3_in"]),
            "dw5": conv("conv.5", r["dw5_in"], "pad5"),
            "pw6": pw("conv.6", r["pw6_in"]),
            "mm": (r["flat"].astype(np.float64) @ w, np.abs(r["flat"].astype(np.float64)) @ np.abs(w), w.shape[0]),
        }

    def whole(self):
        x = self.x16(self.r["audio"])
        y = self.conv("conv.0", x, True)
        y = self.pw("conv.3", self.conv("conv.2", y, False))
        y = self.pw("conv.6", self.conv("conv.5", y, False))
        flat = y.transpose(0, 2, 1, 3).reshape(y.shape[0], y.shape[2], -1)
        return self.bias(self.mm(flat))


def ordered(a):
    i = np.asarray(a, dtype=np.float16).view(np.int16).astype(np.int32)
    return np.where(i < 0, -(i & 0x7FFF), i)


RELU = {"conv0", "pw3", "pw6"}


def compare(name, got, want, exact=None):
    if got.shape != want.shape:
        return f"{name}: shape {got.shape}, the reading's {want.shape}", False
    ulps = np.abs(ordered(got) - ordered(want))
    equal = float(np.mean(ulps == 0))
    line = f"{name}: {equal:.5%} of elements equal, largest difference {int(ulps.max())} ulp"
    if exact is None:
        return line, equal >= EQUAL and int(ulps.max()) <= ULPS
    e, m, n = exact
    stage = name.split()[1]
    target = np.maximum(e, 0) if stage in RELU else e
    bound = n * 2.0 ** -24 * m + 0.5 * ulp16(e)
    outside = int(np.sum(np.abs(got.astype(np.float64) - target) > bound))
    return line + f"; {outside} outside fp32 accumulation's bound", outside == 0


def distance(name, a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    rel = np.sqrt(np.mean((a - b) ** 2) / np.mean(b ** 2))
    ulps = np.abs(ordered(a) - ordered(b))
    return f"{name}: rel_rms {rel:.3e}, {np.mean(ulps == 0):.3%} equal, largest {int(ulps.max())} ulp"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--got", type=Path, required=True)
    ap.add_argument("--whole", action="store_true")
    ap.add_argument("--rule", choices=["ulp", "bound"], default="bound")
    a = ap.parse_args()
    refs, attrs = blob.load(a.refs)
    got, _ = blob.load(a.got)
    reading = Reading(refs, attrs)
    if a.whole:
        want = reading.whole()
        print(distance("got out vs the reading of the whole pre-encoder", got["out"], want))
        print(distance("CPU provider out vs the reading", refs["out"], want))
        print(distance("got out vs the CPU provider's", got["out"], refs["out"]))
        return
    bad = []
    exact = reading.exact() if a.rule == "bound" else {}
    for name, want in reading.stages().items():
        line, ok = compare(f"kernel {name} vs numpy's", got[name], want, exact.get(name))
        rule = "every element within the bound" if name in exact else f"at least {EQUAL:.1%} equal, at most {ULPS} ulp"
        print(line + ("" if ok else f"  ({rule})"))
        if name in refs:
            print("  " + distance(f"CPU provider {name} vs numpy's", refs[name], want))
        bad += [] if ok else [name]
    print(f"each kernel against the reading: {'failed: ' + ', '.join(bad) if bad else 'held'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
