"""Each of the layer's kernels in NumPy, a second reading of the FP8 graph
from its nodes (tools/layer_weights.py's parameters), from ref8's own
inputs to that kernel: every quantiser where the graph puts it, every fp16
op rounded once from its exact value (sums and norms in float64), the
attention core as tools/core_ref.py reads it. A kernel run on the same
inputs (the host's `layer-stages`) must equal it in STAGE_EQUAL of the
elements: only the order of a sum or another exp differs.

    python -I tools/layer_ref.py --refs refs/ --params params/ [--got stages-out/] [--save]
    python -I tools/layer_ref.py --refs refs/ --params params/ --whole [--got out/]

It prints how much of ref8's own stage outputs it reproduces, so a
disagreement can be placed. --got compares a kernel run's outputs with it
and exits 1 below STAGE_EQUAL; --save adds its outputs to the references
(`numpy_<name>`).

--whole reads the whole layer from its inputs instead, every product exact
in float64 over the graph's DequantizeLinear'd fp16 weights: a reference
beside ref8 that rounds each DequantizeLinear output to fp16, as the graph
does, where ref8's CPU provider skips it before at least one Add
(tools/ref8_add.py).
It prints ref8's, TensorRT's and (given --got, a layer-run's) distance from
it on the output and each cache's new frames, with no pass mark.
"""

import argparse
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402
import core_ref  # noqa: E402

D, CONV_CACHE, KERNEL = 1024, 8, 9
STAGE_EQUAL = 0.999
# Layers past 0 (tools/encoder_refs.py's): each quantised output's differences one FP8 step too, but the
# attention core's, whose own quantisers' flips tools/core_trace.py lists.
# Each quantised output's quantiser.
QUANTISER = {"x8": "x_in", "ff1_in": "ff1_in", "ff1_act": "ff1_act", "ff2_act": "ff2_act", "res1": "res1",
             "att_in": "x", "k8": "k", "v8": "v", "res2": "res2", "pw1_in": "pw1_in", "pw2_in": "pw2_in",
             "res3": "res3", "ff2_in": "ff2_in", "att_ctx": "ctx"}
# The output whose kernel's own quantisers can move it more than a step, traced by tools/core_trace.py.
INTERNAL_FLIPS = {"att_ctx": "attn_core8 quantises its scores and probabilities; tools/core_trace.py lists each flip"}


def hd(x):
    """Rounded once to fp16 from float64."""
    return np.asarray(x, np.float64).astype(np.float16).astype(np.float64)


def q8(x, s):
    """QuantizeLinear to float8e4m3fn, saturating, as ONNX Runtime divides (in float32)."""
    return np.clip(np.asarray(x, np.float32) / np.float32(s), -448, 448).astype(ml_dtypes.float8_e4m3fn)


def fq(x, s):
    """QuantizeLinear, then DequantizeLinear to fp16."""
    return hd(q8(x, s).astype(np.float64) * np.float64(np.float16(s)))


def ln(x, g, b, eps):
    x = np.asarray(x, np.float64)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return hd((x - mu) / np.sqrt(var + eps) * g + b)


def swish(x):
    sig = hd(1 / (1 + np.exp(-np.asarray(x, np.float64))))
    return hd(x * sig)


def code_steps(got, want, s) -> np.ndarray:
    """How many FP8 codes apart two dequantised tensors are, at scale `s`."""
    def line(v):
        c = q8(np.asarray(v, np.float64), s).view(np.uint8).astype(np.int32)
        return np.where(c & 0x80, -(c & 0x7F), c & 0x7F)
    return np.abs(line(got) - line(want))


def stages(r: dict, p: dict, a: dict) -> dict:
    """Each kernel's outputs from ref8's inputs to it."""
    T = r["x"].shape[1]  # the step's new frames, the lookahead's R + 1
    sc, eps = a["scales"], a["eps"]
    f = lambda x: np.asarray(x, np.float64)  # noqa: E731
    o = {}
    # ln_in: the layer's input, its quantiser, FF1's norm and quantiser.
    o["x8"] = fq(f(r["x"]), sc["x_in"])
    o["ff1_in"] = fq(ln(o["x8"], p["g_norm_feed_forward1"], p["b_norm_feed_forward1"], eps["norm_feed_forward1"]),
                     sc["ff1_in"])
    # swish: each FF's activation and quantiser.
    o["ff1_act"] = fq(swish(f(r["ref8_ff1_h"])), sc["ff1_act"])
    o["ff2_act"] = fq(swish(f(r["ref8_ff2_h"])), sc["ff2_act"])
    # res_ln after FF1: half and its quantiser, the residual sum (carried on unquantised), its quantised copy
    # through attention's norm and quantiser.
    half = fq(hd(f(r["ref8_ff1_out"]) * a["half_ff1"]), sc["ff1_half"])
    o["add"] = hd(f(r["x"]) + half)
    o["res1"] = fq(o["add"], sc["res1"])
    o["att_in"] = fq(ln(o["res1"], p["g_norm_self_att"], p["b_norm_self_att"], eps["norm_self_att"]), sc["x"])
    # kv_write: the new frames' K and V into the rings, at the K and V quantisers.
    # K and V through their quantisers, or fp16 where the graph has none (80 ms).
    o["k8"] = fq(f(r["ref8_k"])[:, -T:], sc["k"]) if "k" in sc else hd(f(r["ref8_k"])[:, -T:])
    o["v8"] = fq(f(r["ref8_v"])[:, -T:], sc["v"]) if "v" in sc else hd(f(r["ref8_v"])[:, -T:])
    # res_ln after attention: the output's quantiser, the unquantised sum after FF1 plus it, the sum's
    # quantiser, the conv module's norm and quantiser.
    o["res2"] = fq(hd(f(r["ref8_add"]) + fq(f(r["ref8_att_out"]), sc["att_out"])), sc["res2"])
    o["pw1_in"] = fq(ln(o["res2"], p["g_norm_conv"], p["b_norm_conv"], eps["norm_conv"]), sc["pw1_in"])
    # conv: GLU, the frame mask, the depthwise convolution over the cache, its norm, swish, quantiser.
    pw1 = f(r["ref8_pw1_out"])  # [rows, 2048, T]
    glu = hd(pw1[:, :D] * hd(1 / (1 + np.exp(-pw1[:, D:]))))
    glu = np.where(r["conv_mask"].astype(bool)[:, None, :], a["conv_fill"], glu)
    o["glu"] = glu
    frames = np.concatenate([f(r["conv_cache"]), glu], axis=-1)  # [rows, D, 10]
    o["conv_next"] = frames[..., -CONV_CACHE:]
    w = np.asarray(p["wdw"], np.float64)  # [D, 9]
    dw = hd(np.stack([(frames[..., t:t + KERNEL] * w[None]).sum(-1) for t in range(T)], axis=-1))
    o["dw_out"] = dw
    norm = ln(dw.transpose(0, 2, 1), p["g_conv_batch_norm"], p["b_conv_batch_norm"], eps["conv_batch_norm"])
    o["pw2_in"] = fq(swish(norm), sc["pw2_in"])  # [rows, T, D]
    # res_ln after the conv module: its output is added unquantised.
    res2 = f(r["ref8_res2"])
    o["res3"] = fq(hd(res2 + f(r["ref8_pw2_out"]).transpose(0, 2, 1)), sc["res3"])
    o["ff2_in"] = fq(ln(o["res3"], p["g_norm_feed_forward2"], p["b_norm_feed_forward2"], eps["norm_feed_forward2"]),
                     sc["ff2_in"])
    # res_ln after FF2: half and its quantiser, the residual (not quantised), the output norm, its quantiser.
    half = fq(hd(f(r["ref8_ff2_out"]) * a["half_ff2"]), sc["ff2_half"])
    o["res4"] = hd(f(r["ref8_res3"]) + half)
    o["out"] = ln(o["res4"], p["g_norm_out"], p["b_norm_out"], eps["norm_out"])
    # The attention core on ref8's projections.
    core_in = {"ref8_q": r["ref8_q"], "ref8_k": r["ref8_k"], "ref8_v": r["ref8_v"], "ref8_pos": r["ref8_pos"],
               "mask": r["mask"]}
    ctx, _ = core_ref.core(core_in, p, a)
    o["att_ctx"] = ctx.astype(np.float64)
    return o


def weight(p: dict, key: str) -> np.ndarray:
    """A product's FP8 weights [out][in] through their DequantizeLinear: fp16 values."""
    w = p["w" + key].view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    return hd(w * np.asarray(p["s" + key], np.float64)[:, None])


def mm(x, w: np.ndarray) -> np.ndarray:
    """x [..., in] by w [out][in], exact in float64, rounded once to fp16."""
    return hd(np.asarray(x, np.float64) @ w.T)


def whole(r: dict, p: dict, a: dict) -> dict:
    """The layer from its inputs: its output, the attention cache's new frames, the conv cache."""
    T = r["x"].shape[1]  # the step's new frames, the lookahead's R + 1
    sc, eps = a["scales"], a["eps"]
    nrm = lambda x, k: ln(x, p["g_" + k], p["b_" + k], eps[k])  # noqa: E731
    x = np.asarray(r["x"], np.float64)
    ff1_in = fq(nrm(fq(x, sc["x_in"]), "norm_feed_forward1"), sc["ff1_in"])
    ff1_out = mm(fq(swish(mm(ff1_in, weight(p, "ff1a"))), sc["ff1_act"]), weight(p, "ff1b"))
    add = hd(x + fq(hd(ff1_out * a["half_ff1"]), sc["ff1_half"]))
    att_in = fq(nrm(fq(add, sc["res1"]), "norm_self_att"), sc["x"])
    frames = fq(np.concatenate([np.asarray(r["att_cache"], np.float64), att_in], axis=1), sc["concat"])
    kv = mm(frames, weight(p, "kv"))
    pos = mm(fq(np.asarray(r["pos"], np.float64), sc["pos_in"]), weight(p, "pos"))
    core_in = {"ref8_q": mm(att_in, weight(p, "q")), "ref8_k": kv[..., :D], "ref8_v": kv[..., D:],
               "ref8_pos": pos, "mask": r["mask"]}
    ctx, _ = core_ref.core(core_in, p, a)
    att_out = mm(ctx.astype(np.float64), weight(p, "out"))
    res2 = fq(hd(add + fq(att_out, sc["att_out"])), sc["res2"])
    pw1 = mm(fq(nrm(res2, "norm_conv"), sc["pw1_in"]), weight(p, "pw1")).transpose(0, 2, 1)
    glu = hd(pw1[:, :D] * hd(1 / (1 + np.exp(-pw1[:, D:]))))
    glu = np.where(r["conv_mask"].astype(bool)[:, None, :], a["conv_fill"], glu)
    conv = np.concatenate([np.asarray(r["conv_cache"], np.float64), glu], axis=-1)
    w = np.asarray(p["wdw"], np.float64)
    dw = hd(np.stack([(conv[..., t:t + KERNEL] * w[None]).sum(-1) for t in range(T)], axis=-1))
    pw2 = mm(fq(swish(nrm(dw.transpose(0, 2, 1), "conv_batch_norm")), sc["pw2_in"]), weight(p, "pw2"))
    res3 = fq(hd(res2 + pw2), sc["res3"])
    ff2_out = mm(fq(swish(mm(fq(nrm(res3, "norm_feed_forward2"), sc["ff2_in"]), weight(p, "ff2a"))),
                    sc["ff2_act"]), weight(p, "ff2b"))
    out = nrm(hd(res3 + fq(hd(ff2_out * a["half_ff2"]), sc["ff2_half"])), "norm_out")
    return {"out": out, "att_new": att_in, "conv_next": conv[..., -CONV_CACHE:]}


def report_whole(r: dict, w: dict, got: dict | None) -> None:
    T = r["x"].shape[1]  # the step's new frames, the lookahead's R + 1
    from reference import errors, line

    sets = [("ref8", {"out": r["ref8_out"], "att_new": r["ref8_att_next"][:, -T:], "conv_next": r["ref8_conv_next"]})]
    # tools/encoder_refs.py's layers have no TensorRT references.
    if "trt_out" in r:
        sets.append(("trt", {"out": r["trt_out"], "att_new": r["trt_att_next"][:, -T:], "conv_next": r["trt_conv_next"]}))
    if got is not None:
        sets.append(("got", got))
    for label, s in sets:
        print(line(f"{label} out vs numpy layer", errors(s["out"], w["out"])))
        print(line(f"{label} att_new vs numpy layer", errors(s["att_new"], w["att_new"])))
        print(line(f"{label} conv new vs numpy layer", errors(s["conv_next"][..., -T:], w["conv_next"][..., -T:])))


# Values no kernel writes out: each is internal to one kernel, and that
# kernel's checked output is computed from it. Every other value must be in
# a kernel run's outputs, so a new stage cannot go unchecked.
INTERNAL = {
    "x8": "ln_in quantises its input before the norm; ff1_in is checked",
    "res1": "res_ln_ff1 quantises the raw sum before attention's norm; att_in is checked",
    "res4": "res_ln_ff2 normalises the raw sum; out is checked",
}

# Each NumPy output against ref8's own tensor for it, where ref8 has one.
REF8 = {"x8": "x8", "ff1_in": "ff1_in", "ff1_act": "ff1_act", "ff2_act": "ff2_act", "add": "add", "res1": "res1",
        "att_in": "att_in", "res2": "res2", "pw1_in": "pw1_in", "glu": "glu", "dw_out": "dw_out",
        "pw2_in": "pw2_in", "res3": "res3", "ff2_in": "ff2_in", "res4": "res4", "att_ctx": "att_ctx"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--got", type=Path)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--whole", action="store_true")
    args = ap.parse_args()
    r, rattrs = blob.load(args.refs)
    p, a = blob.load(args.params)
    layer = int(rattrs.get("layer", 0))
    floor = STAGE_EQUAL
    if args.whole:
        report_whole(r, whole(r, p, a), blob.load(args.got)[0] if args.got else None)
        return
    o = stages(r, p, a)
    for k, ref in REF8.items():
        want = np.asarray(r["ref8_" + ref], np.float64)
        if want.shape != o[k].shape and want.transpose(0, 2, 1).shape == o[k].shape:
            want = want.transpose(0, 2, 1)  # the conv module's tensors are [rows, channels, frames] in the graph
        print(f"numpy {k} vs ref8's: {100 * (o[k].astype(np.float16) == want.astype(np.float16)).mean():.3f}% equal")
    print(f"numpy out vs ref8's: {100 * (o['out'].astype(np.float16) == r['ref8_out']).mean():.3f}% equal")
    print(f"numpy conv_next vs ref8's: {100 * (o['conv_next'].astype(np.float16) == r['ref8_conv_next']).mean():.3f}% equal")
    bad = []
    if args.got:
        got, _ = blob.load(args.got)
        for k in sorted(set(got) & set(o)):
            g = np.asarray(got[k], np.float64).astype(np.float16)
            eq = (g == o[k].astype(np.float16)).mean()
            print(f"kernel {k} vs numpy's: {100 * eq:.3f}% of elements equal (at least {100 * floor:.1f}%)")
            if eq < floor:
                bad.append(k)
            if layer and k in QUANTISER and QUANTISER[k] in a["scales"]:
                far = int((code_steps(got[k], o[k], a["scales"][QUANTISER[k]]) > 1).sum())
                print(f"kernel {k}: {far} elements more than one FP8 step from numpy's"
                      + (f" (reported: {INTERNAL_FLIPS[k]})" if k in INTERNAL_FLIPS and far else ""))
                if far and k not in INTERNAL_FLIPS:
                    bad.append(f"{k} past one step")
        for k, why in INTERNAL.items():
            print(f"internal {k}: {why}")
        missing = sorted(set(o) - set(got) - set(INTERNAL))
        if missing:
            bad.append(f"not checked: {missing}")
    if args.save:
        for k, v in o.items():
            r["numpy_" + k] = v.astype(np.float16)
        blob.save(args.refs, r, rattrs)
    if bad:
        raise SystemExit(f"below {floor} or past one step: {bad}")


if __name__ == "__main__":
    main()
