"""The fp16 path's layer against two
float64 readings of the fp32 graph:

- ROUNDS, the path's rounding points: each kernel's, in its trace's slot
  order (kernels/layer.cu under TRACE16), and each product's output. Reading
  D rounds to fp16 there and nowhere else.
- Reading D, `stages`: each kernel alone from the references' inputs (one
  CPU-provider run of the fp32 graph, rounded to fp16 as the kernels read
  them), the weights the fp16 file holds (the fp32 graph's, through
  tools/export/runtime.py's half), no quantisers.
- `check`: at each point, the kernel's traced fp32 value, from its own
  rounded values before the point, rounds to fp16 as the exact value does,
  or is an fp16 tie, the exact value within the point's fp32 error bound of
  the midpoint (core_trace.fp16_tie). Each stored output is its last point's
  traced value rounded. The attention core: core_trace.check16 on
  attn_core16h's trace.
- Reading 2, `whole`: the layer from its inputs in float64 with the fp32
  graph's own weights, no rounding anywhere; our output and TensorRT's fp16
  engine's against it (`layer`).

    python -I tools/cuda/layer16.py check --refs refs16/ --params params32/ --got stages16/
    python -I tools/cuda/layer16.py core --refs refs16/ --params params32/ --got stages16/
    python -I tools/cuda/layer16.py trt --cut LAYER.onnx --refs refs16/ --engines DIR --out trt16/
    python -I tools/cuda/layer16.py layer --refs refs16/ --params params32/ --got run16/ --trt trt16-0/ trt16-1/ ...

`trt` runs extract_layer.py --layer's cut of the fp32 graph on ONNX
Runtime's TensorRT provider in fp16, on the references' inputs as our
kernels read them (fp16, widened), in a venv with ONNX Runtime's GPU wheel.
    python -I tools/cuda/layer16.py layer --refs refs16/ --params params32/ --got run16/ [--trt trt16/]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))
import blob  # noqa: E402

D, FF, CONV_CACHE, KERNEL = 1024, 4096, 8, 9
U = 2.0 ** -24
# The fp16 path's rounding points by kernel, in trace slot order: (point, what is rounded). A kernel that
# rounds anywhere else differs from reading D where this list places nothing, and fails.
ROUNDS = {
    "ln_in16": [("ln", "norm_feed_forward1's output")],
    "swish16": [("sigmoid", "swish's Sigmoid"), ("mul", "swish's Mul")],
    "res_ln16_ff1": [("half", "FF1's output times 0.5"), ("add", "the residual sum"),
                     ("ln", "norm_self_att's output")],
    "res_ln16_att": [(None, "no half"), ("add", "the residual sum"), ("ln", "norm_conv's output")],
    "res_ln16_conv": [(None, "no half"), ("add", "the residual sum"), ("ln", "norm_feed_forward2's output")],
    "res_ln16_ff2": [("half", "FF2's output times 0.5"), ("add", "the residual sum"), ("ln", "norm_out's output")],
    "conv_module16": [("sigmoid", "GLU's Sigmoid"), ("mul", "GLU's Mul"), ("dw", "the depthwise sum"),
                      ("ln", "conv.batch_norm's output"), ("sigmoid", "swish's Sigmoid"), ("mul", "swish's Mul")],
    "attn_core16h": [("add", "Q + pos_bias_u"), ("add", "Q + pos_bias_v"), ("sum", "Q+u . K"),
                     ("sum", "Q+v . P"), ("add", "their sum"), ("div", "the sum over div"),
                     ("softmax", "each probability"), ("sum", "the context")],
    "product": [("sum", "each product's output, accumulated in fp32")],
}
# fp32 error bounds, in units of 2^-24 of the value's terms: expf within 2 fp32 ulps (CUDA's bound without
# fast math), the add and the quotient one each: relative 6 of the Sigmoid's value.
SIGMOID_TERMS = 6


def hd(x):
    return np.asarray(x, np.float64).astype(np.float16).astype(np.float64)


def f16(a):
    """An array as the kernel reads it: fp16, widened."""
    return np.asarray(a, np.float32).astype(np.float16).astype(np.float64)


def half_weights(w32: np.ndarray) -> np.ndarray:
    """The fp16 file's weights from the fp32 graph's (tools/export/runtime.py's half)."""
    import runtime
    return runtime.half(np.asarray(w32, np.float32)).astype(np.float64)


def ln_exact(x, g, b, eps):
    """A LayerNormalization in float64, and its fp32 computation's error bound: the mean's and the
    variance's sums of D terms, the square root and reciprocal, the final multiply and add."""
    x = np.asarray(x, np.float64)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    inv = 1 / np.sqrt(var + eps)
    u = (x - mu) * inv
    y = u * g + b
    mean_abs = np.abs(x).mean(-1, keepdims=True)
    bound = U * (np.abs(g) * (np.abs(u) * (D / 2 + 8) + D * mean_abs * inv) + 3 * np.abs(y))
    return y, bound


def tie(site: str, exact, v32, bound_abs, bad: list, counts: dict, where=None) -> None:
    """Every element: the traced fp32 value rounds as the exact one, or is a tie within `bound_abs`."""
    exact, v32 = np.asarray(exact, np.float64), np.asarray(v32, np.float32)
    bound_abs = np.broadcast_to(np.asarray(bound_abs, np.float64), exact.shape)
    moved = exact.astype(np.float16) != v32.astype(np.float16)
    if where is not None:
        moved &= where
    counts[site] = counts.get(site, 0) + int(moved.sum())
    at = np.nonzero(moved)
    e, g, b = exact[at], v32[at], bound_abs[at]
    # core_trace.fp16_tie(e, g, b / U, 1) by element; test_layer16.Tie holds the two equal.
    dist = np.abs(e - (e.astype(np.float16).astype(np.float64) + g.astype(np.float16).astype(np.float64)) / 2)
    ulp = np.spacing(np.abs(e).astype(np.float32)).astype(np.float64)
    for j in np.nonzero(~(dist <= b))[0]:
        i = tuple(int(x[j]) for x in at)
        bad.append(f"{site} at {i}: exact {float(e[j]):.9g}, traced {float(g[j]):.9g}, "
                   f"{dist[j] / ulp[j]:.1f} ulps from the fp16 midpoint, bound {b[j] / ulp[j]:.1f}")


def stored(site: str, got, last32, bad: list) -> None:
    """A kernel's stored output is its last point's traced value, rounded."""
    differ = np.asarray(got, np.float16) != np.asarray(last32, np.float32).astype(np.float16)
    if differ.any():
        bad.append(f"{site}: {int(differ.sum())} stored elements are not their last point's traced value rounded")


def slots(trace: np.ndarray, kernel: str, shape: tuple) -> np.ndarray:
    """A kernel's trace as [slot][...shape]."""
    n = len(ROUNDS[kernel])
    return np.asarray(trace, np.float32).reshape((n, *shape))


def check_kernels(r: dict, p: dict, a: dict, got: dict) -> tuple[list, dict]:
    """Each fp16 kernel's points against the exact values from its own rounded values before them."""
    bad, counts = [], {}
    T = r["x"].shape[1]
    rows = r["x"].shape[0]
    eps = a["eps"]
    norm = lambda x, k: ln_exact(x, p["g_" + k], p["b_" + k], eps[k])  # noqa: E731

    # ln_in16: FF1's norm of the layer input.
    x = f16(r["ref32_x8"])
    tr = slots(got["t_ln_in16"], "ln_in16", (rows, T, D))
    y, bnd = norm(x, "norm_feed_forward1")
    tie("ln_in16 ln", y, tr[0], bnd, bad, counts)
    stored("ln_in16", got["ff1_in"], tr[0], bad)

    # swish16 at each FF.
    for ff in ("ff1", "ff2"):
        h = f16(r[f"ref32_{ff}_h"])
        tr = slots(got[f"t_{ff}_swish16"], "swish16", (rows, T, FF))
        sig = 1 / (1 + np.exp(-h))
        tie(f"{ff} swish16 sigmoid", sig, tr[0], SIGMOID_TERMS * U * np.abs(sig), bad, counts)
        m = h * hd(tr[0])
        tie(f"{ff} swish16 mul", m, tr[1], U * np.abs(m), bad, counts)
        stored(f"{ff} swish16", got[f"{ff}_act"], tr[1], bad)

    # res_ln16 at its four places: (place, the product's output, the residual, its norm, the outputs).
    places = [("ff1", "ref32_ff1_out", "ref32_x8", "norm_self_att", "add", "att_in"),
              ("att", "ref32_att_out", "ref32_add", "norm_conv", "res2", "pw1_in"),
              ("conv", "ref32_pw2_out", "ref32_res2", "norm_feed_forward2", "res3", "ff2_in"),
              ("ff2", "ref32_ff2_out", "ref32_res3", "norm_out", None, "out")]
    for place, out_key, resid_key, nk, sum_key, norm_key in places:
        kernel = f"res_ln16_{place}"
        o = f16(r[out_key])
        if place == "conv":
            o = o.transpose(0, 2, 1)  # the pointwise conv's output is [rows, D, T]
        resid = f16(r[resid_key])
        tr = slots(got[f"t_{kernel}"], kernel, (rows, T, D))
        if ROUNDS[kernel][0][0] == "half":
            hv = o * 0.5
            tie(f"{kernel} half", hv, tr[0], U * np.abs(hv), bad, counts)
            o = hd(tr[0])
        s = resid + o
        tie(f"{kernel} add", s, tr[1], U * (np.abs(resid) + np.abs(o)), bad, counts)
        if sum_key is not None:
            stored(f"{kernel} sum", got[sum_key], tr[1], bad)
        y, bnd = norm(hd(tr[1]), nk)
        tie(f"{kernel} ln", y, tr[2], bnd, bad, counts)
        stored(f"{kernel} norm", got[norm_key], tr[2], bad)

    # conv_module16: GLU, mask, the depthwise sum over cache and new frames, its norm, swish.
    pw1 = f16(r["ref32_pw1_out"]).transpose(0, 2, 1)  # [rows, T, 2D]
    tr = slots(got["t_conv_module16"], "conv_module16", (rows, T, D))
    a_, b_ = pw1[..., :D], pw1[..., D:]
    sig = 1 / (1 + np.exp(-b_))
    tie("conv_module16 GLU sigmoid", sig, tr[0], SIGMOID_TERMS * U * np.abs(sig), bad, counts)
    m = a_ * hd(tr[0])
    tie("conv_module16 GLU mul", m, tr[1], U * np.abs(m), bad, counts)
    masked = np.asarray(r["conv_mask"], bool)[:, :, None]  # [rows, T, 1]
    glu = np.where(masked, a["conv_fill"], hd(tr[1]))
    frames = np.concatenate([f16(r["conv_cache"]).transpose(0, 2, 1), glu], axis=1)  # [rows, 8 + T, D]
    w = np.asarray(p["wdw"], np.float64)  # [D, 9]: the fp16 file's, fp16 values
    terms = np.stack([frames[:, t:t + KERNEL, :] * w.T[None] for t in range(T)], axis=1)  # [rows, T, 9, D]
    dw = terms.sum(2)
    tie("conv_module16 dw", dw, tr[2], (KERNEL + 1) * U * np.abs(terms).sum(2), bad, counts)
    y, bnd = norm(hd(tr[2]), "conv_batch_norm")
    tie("conv_module16 ln", y, tr[3], bnd, bad, counts)
    v = hd(tr[3])
    sig = 1 / (1 + np.exp(-v))
    tie("conv_module16 swish sigmoid", sig, tr[4], SIGMOID_TERMS * U * np.abs(sig), bad, counts)
    m = v * hd(tr[4])
    tie("conv_module16 swish mul", m, tr[5], U * np.abs(m), bad, counts)
    stored("conv_module16", got["pw2_in"], tr[5], bad)
    return bad, counts


def ln64(x, g, b, eps):
    x = np.asarray(x, np.float64)
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + eps) * g + b


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def core64(q, k, v, pos, mask, p: dict, a: dict) -> np.ndarray:
    """The attention core in float64, no rounding: [rows, T, D] from Q [rows, T, D], K and V [rows, FRAMES, D]
    and the position product [pos rows, D], with the graph's relative shift."""
    from core_ref import DK, HEADS
    rows, T = q.shape[:2]
    frames = k.shape[1]
    q = q.reshape(rows, T, HEADS, DK)
    qu, qv = q + p["bias_u"], q + p["bias_v"]
    ac = np.einsum("bthd,bjhd->bhtj", qu, k.reshape(rows, frames, HEADS, DK))
    bd_full = np.einsum("bthd,ihd->bhti", qv, pos.reshape(-1, HEADS, DK))
    bd = np.stack([bd_full[:, :, t, T - 1 - t:T - 1 - t + frames] for t in range(T)], axis=2)
    s = (ac + bd) / a["div"]
    m = np.asarray(mask, bool)[:, None]
    s = np.where(m, a["fill"], s)
    e = np.exp(s - s.max(-1, keepdims=True))
    prob = np.where(m, a["fill_after"], e / e.sum(-1, keepdims=True))
    return np.einsum("bhtj,bjhd->bthd", prob, v.reshape(rows, frames, HEADS, DK)).reshape(rows, T, D)


def whole32(r: dict, p: dict, a: dict) -> dict:
    """Reading 2: the layer from its inputs as the kernels read them (fp16), in float64 with the fp32
    graph's weights, no rounding anywhere: its output, the attention cache's new frames, the conv cache."""
    T = r["x"].shape[1]
    eps = a["eps"]
    nrm = lambda x, k: ln64(x, p["g_" + k], p["b_" + k], eps[k])  # noqa: E731
    mm = lambda x, key: x @ np.asarray(p["w" + key], np.float64).T  # noqa: E731
    swish = lambda x: x * sigmoid(x)  # noqa: E731
    x = f16(r["x"])
    add = x + a["half_ff1"] * mm(swish(mm(nrm(x, "norm_feed_forward1"), "ff1a")), "ff1b")
    att_in = nrm(add, "norm_self_att")
    kv = mm(np.concatenate([f16(r["att_cache"]), att_in], axis=1), "kv")
    pos = mm(f16(r["pos"])[0], "pos")
    ctx = core64(mm(att_in, "q"), kv[..., :D], kv[..., D:], pos, r["mask"], p, a)
    res2 = add + mm(ctx, "out")
    pw1 = mm(nrm(res2, "norm_conv"), "pw1")  # [rows, T, 2D]
    glu = pw1[..., :D] * sigmoid(pw1[..., D:])
    glu = np.where(np.asarray(r["conv_mask"], bool)[:, :, None], a["conv_fill"], glu)
    frames = np.concatenate([f16(r["conv_cache"]).transpose(0, 2, 1), glu], axis=1)  # [rows, 8 + T, D]
    w = np.asarray(p["wdw"], np.float64)
    dw = np.stack([(frames[:, t:t + KERNEL, :] * w.T[None]).sum(1) for t in range(T)], axis=1)
    res3 = res2 + mm(swish(nrm(dw, "conv_batch_norm")), "pw2")
    out = nrm(res3 + a["half_ff2"] * mm(swish(mm(nrm(res3, "norm_feed_forward2"), "ff2a")), "ff2b"),
              "norm_out")
    return {"out": out, "att_new": att_in, "conv_next": frames[:, -CONV_CACHE:, :].transpose(0, 2, 1)}


def rel_rms(got, want) -> float:
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return float(np.sqrt(((g - w) ** 2).mean() / (w ** 2).mean()))


# Ours no further from reading 2 than the worst of TensorRT's fp16 builds is, plus this share of RMS: one
# build's distance moves about 15% from the next.
MARGIN = 1 / 1024


def within(ours: float, builds: list[float]) -> bool:
    """Ours, a distance from reading 2, no further than the worst of TensorRT's builds plus MARGIN."""
    return ours <= max(builds) + MARGIN


def check_layer(r: dict, p32: dict, a: dict, got: dict, trts: list[dict]) -> list:
    """Ours and TensorRT's builds' output and new cache frames against reading 2, ours held to the worst build
    plus MARGIN, and the conv cache's carried-over frames against the references'."""
    T = r["x"].shape[1]
    want = whole32(r, p32, a)
    layer = int(a.get("layer", 0))
    bad = []
    new = lambda k, v: v[..., -T:] if k == "conv_next" else v  # noqa: E731
    for k in ("out", "att_new", "conv_next"):
        w = new(k, want[k])
        e_ours = rel_rms(new(k, got[k]), w)
        e_trt = [rel_rms(new(k, t["att_next"][:, -T:] if k == "att_new" else t[k]), w) for t in trts]
        ok = within(e_ours, e_trt)
        print(f"layer {layer} {k}: ours {e_ours:.3e} from reading 2, TensorRT fp16's builds "
              + ", ".join(f"{e:.3e}" for e in e_trt) + "; " + ("within" if ok else "NOT within")
              + f" the worst plus {MARGIN:.4g}")
        if not ok:
            bad.append(k)
    carried = np.array_equal(np.asarray(got["conv_next"], np.float16)[..., :-T],
                             f16(r["conv_cache"]).astype(np.float16)[..., T:])
    print(f"layer {layer} conv cache's carried-over frames: {'the references' if carried else 'NOT the references'}")
    if not carried:
        bad.append("carried-over conv frames")
    # TensorRT holds the weights at or below 2^-25 as 0 where the fp16 file holds the smallest subnormal: the
    # whole-layer reading with those zeroed, against reading 2 with the fp32 graph's.
    tiny = {k: np.where((v != 0) & (np.abs(v) <= 2.0 ** -25), 0, v) if k.startswith("w") else v
            for k, v in p32.items()}
    n = sum(int(((v != 0) & (np.abs(v) <= 2.0 ** -25)).sum()) for k, v in p32.items() if k.startswith("w"))
    moved = rel_rms(whole32(r, tiny, a)["out"], want["out"])
    print(f"layer {layer}: {n} product weights at or below 2^-25; zeroed, reading 2's output moves {moved:.3e}")
    return bad


# The layer's scalar constants: reading D takes them as the fp16 file holds them, reading 2 as the fp32 graph does.
CONSTANTS = ("div", "fill", "fill_after", "conv_fill", "half_ff1", "half_ff2")


def fp16_attrs(a: dict) -> dict:
    """The fp32 graph's attributes with its constants as the fp16 file holds them (half)."""
    return {**a, **{k: float(half_weights(np.float32(a[k]))) for k in CONSTANTS if k in a}}


def fp16_params(p: dict) -> dict:
    """The fp32 graph's parameters as the fp16 file holds them: every fp32 array but the norms' eps through
    half, as tools/export/runtime.py's fp16 build takes it."""
    return {k: (half_weights(v) if np.asarray(v).dtype == np.float32 else v) for k, v in p.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["check", "core", "layer", "trt"])
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--params", type=Path)
    ap.add_argument("--got", type=Path)
    ap.add_argument("--trt", type=Path, nargs="+", help="TensorRT's fp16 builds' runs of the cut-out layer, for layer")
    ap.add_argument("--cut", type=Path, help="extract_layer.py --layer's cut of the fp32 graph, for trt")
    ap.add_argument("--engines", type=Path, help="TensorRT's engine cache, for trt")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    r, _ = blob.load(a.refs)
    if a.what == "trt":
        import json

        import onnxruntime as ort
        names = json.loads(Path(str(a.cut) + ".json").read_text())
        feeds = {}
        for k, name in names["inputs"].items():
            v = np.asarray(r[k])
            feeds[name] = v.astype(bool) if k in ("mask", "conv_mask") else f16(v).astype(np.float32)
        # TensorRT's build log at verbose, its tactics among it, kept with the run for each build.
        ort.set_default_logger_severity(1)
        so = ort.SessionOptions()
        so.log_severity_level = 1
        opts = {"device_id": 0, "trt_fp16_enable": True, "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(a.engines), "trt_detailed_build_log": True}
        s = ort.InferenceSession(str(a.cut), so, providers=[("TensorrtExecutionProvider", opts)])
        if s.get_providers()[0] != "TensorrtExecutionProvider":
            raise SystemExit(f"TensorRT did not load: {s.get_providers()}")
        got = dict(zip([o.name for o in s.get_outputs()], s.run(None, feeds)))
        blob.save(a.out, {k: np.asarray(got[name], np.float32) for k, name in names["outputs"].items()},
                  {"provenance": f"TensorRT fp16 on {a.cut}, {a.refs}'s inputs as fp16", "layer": names["layer"]})
        print(f"wrote {a.out}")
        return
    p32, attrs = blob.load(a.params)
    got, _ = blob.load(a.got)
    if a.what == "layer":
        bad = check_layer(r, p32, attrs, got, [blob.load(t)[0] for t in a.trt])
        print(f"layer {int(attrs.get('layer', 0))}: " + (f"failed: {bad}" if bad else "ours within TensorRT's plus the margin"))
        sys.exit(1 if bad else 0)
    p, attrs = fp16_params(p32), fp16_attrs(attrs)
    if a.what == "core":
        # core_trace.check16 on the core's inputs as attn_core16h reads them, fp16, under its ref8 names.
        from core_trace import check16
        core_in = {f"ref8_{k}": f16(r[f"ref32_{k}"]).astype(np.float32) for k in ("q", "k", "v", "pos")}
        core_in["mask"] = r["mask"]
        check16(core_in, attrs, p, attrs, got)
    bad, counts = check_kernels(r, p, attrs, got)
    layer = int(attrs.get("layer", 0))
    print(f"layer {layer}, fp16 kernels: elements whose rounding moved, by point: "
          + ", ".join(f"{k} {v}" for k, v in counts.items()))
    for b in bad[:20]:
        print(f"NOT placed: {b}")
    if bad:
        from core_trace import unplaced_by_site
        print(f"NOT placed by site: {unplaced_by_site(bad)}")
    print(f"layer {layer}, fp16 kernels: " + (f"failed, {len(bad)} not placed" if bad else
                                              "every moved rounding an fp16 tie within its bound"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
