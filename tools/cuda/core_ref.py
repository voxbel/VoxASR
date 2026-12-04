"""The attention core in NumPy, a second reading of the FP8 graph from its
nodes (tools/weights.py's scales): from ref8's own projections to the
dequantised context, every quantiser and fp16 rounding where the graph
puts them, each dot product summed in float64. It is compared with ref8's
context and, given --got, with a kernel's (the host's `core-check`).

    python -I tools/core_ref.py --refs refs/ --params params/ [--got core-out/] [--save]

It prints how much of ref8's scores, softmax, probabilities and context it
reproduces, so a disagreement can be placed. --save adds its context and
probabilities to the references (`numpy_ctx`, `numpy_probs`), which
tools/reference.py check-core holds an attention core to.
"""

import argparse
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402

HEADS, DK = 8, 128


def h(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def hd(x):
    """A float64 sum rounded once to fp16: through float32 first, a value just
    below an fp16 midpoint can become the midpoint and round the other way."""
    return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float32)


def fq(x, s):
    """QuantizeLinear to float8e4m3fn (saturating), DequantizeLinear to fp16."""
    q = np.clip(np.asarray(x, np.float32) / np.float32(s), -448, 448).astype(ml_dtypes.float8_e4m3fn)
    return h(q.astype(np.float32) * np.float32(s))


def core(r: dict, p: dict, attrs: dict, stages: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    sc = attrs["scales"]
    # The FP8 core's quantisers where the graph has them; the 80 ms graph's core has none, every
    # tensor fp16 to its context's quantiser.
    q8 = "k" in sc
    fq_ = (lambda x, role: fq(x, sc[role])) if q8 else (lambda x, role: h(x))
    # T query frames, FRAMES keys: the lookahead's, from the references' shapes.
    rows, T = r["ref8_q"].shape[:2]
    FRAMES = r["ref8_k"].shape[1]
    q = r["ref8_q"].astype(np.float32).reshape(rows, T, HEADS, DK)
    k = fq_(r["ref8_k"].astype(np.float32), "k").reshape(rows, FRAMES, HEADS, DK)
    v = fq_(r["ref8_v"].astype(np.float32), "v").reshape(rows, FRAMES, HEADS, DK)
    pos = fq_(r["ref8_pos"].astype(np.float32)[0], "p").reshape(-1, HEADS, DK)
    qu = fq_(h(q + p["bias_u"]), "q_u")
    qv = fq_(h(q + p["bias_v"]), "q_v")
    ac_exact = np.einsum("bthd,bjhd->bhtj", qu.astype(np.float64), k.astype(np.float64))
    bd_exact = np.einsum("bthd,ihd->bhti", qv.astype(np.float64), pos.astype(np.float64))
    ac, bd_full = hd(ac_exact), hd(bd_exact)
    # The graph's relative shift (Pad, Reshape, Slice): frame t, key position j reads P's row j + T - 1 - t.
    bd = np.stack([bd_full[:, :, t, T - 1 - t:T - 1 - t + FRAMES] for t in range(T)], axis=2)
    if stages is not None:
        # Each sum's terms' magnitudes, for its fp32 rounding bound (core_trace.py).
        ac_abs = np.einsum("bthd,bjhd->bhtj", np.abs(qu.astype(np.float64)), np.abs(k.astype(np.float64)))
        bd_abs = np.einsum("bthd,ihd->bhti", np.abs(qv.astype(np.float64)), np.abs(pos.astype(np.float64)))
        stages.update(ac=ac, bd=bd_full, ac_exact=ac_exact, bd_exact=bd_exact, ac_abs=ac_abs, bd_abs=bd_abs)
    s = h(h(fq_(ac, "ac") + bd) / np.float32(attrs["div"]))
    mask = r["mask"].astype(bool)[:, None, :, :]
    s = np.where(mask, np.float32(attrs["fill"]), s)
    if stages is not None:
        stages["score"] = s
    e = np.exp((s - s.max(axis=-1, keepdims=True)).astype(np.float64))
    prob = hd(e / e.sum(axis=-1, keepdims=True))
    if stages is not None:
        stages["softmax"] = prob
        stages["softmax_exact"] = e / e.sum(axis=-1, keepdims=True)
    prob = fq_(np.where(mask, np.float32(attrs["fill_after"]), prob), "prob")
    ctx_exact = np.einsum("bhtj,bjhd->bthd", prob.astype(np.float64), v.astype(np.float64))
    ctx = hd(ctx_exact)
    if stages is not None:
        # The context sum's terms' magnitudes and its exact value, for its fp32 bound (core_trace.py).
        stages.update(ctx_exact=ctx_exact, ctx_abs=np.einsum(
            "bhtj,bjhd->bthd", np.abs(prob.astype(np.float64)), np.abs(v.astype(np.float64))))
    ctx = ctx.reshape(rows, T, HEADS * DK)
    # The fp16 path (layer16.py) has no context quantiser either: its context is the sum in fp16.
    return (fq(ctx, sc["ctx"]) if "ctx" in sc else ctx).astype(np.float16), prob.astype(np.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--got", type=Path)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    r, _ = blob.load(a.refs)
    p, attrs = blob.load(a.params)
    stages = {}
    ctx, prob = core(r, p, attrs, stages)
    for k, v in stages.items():
        if f"ref8_{k}" in r:
            ref = r[f"ref8_{k}"].astype(np.float32)
            same = (v.astype(np.float16) == ref.astype(np.float16)).mean()
            ulp = np.abs(v - ref) / np.maximum(np.abs(ref), 1e-30)
            print(f"numpy {k} vs ref8's: {same * 100:.3f}% equal, largest relative difference {ulp.max():.2e}")
    print(f"numpy context vs ref8's: {(ctx == r['ref8_ctx']).mean() * 100:.3f}% of elements equal")
    print(f"numpy probabilities vs ref8's: {(prob == r['ref8_probs']).mean() * 100:.3f}% of elements equal")
    if a.got:
        got, _ = blob.load(a.got)
        print(f"kernel context vs numpy's: {(got['ctx'] == ctx).mean() * 100:.3f}% of elements equal")
    if a.save:
        r["numpy_ctx"], r["numpy_probs"] = ctx, prob
        blob.save(a.refs, r, blob.load(a.refs)[1])


if __name__ == "__main__":
    main()
