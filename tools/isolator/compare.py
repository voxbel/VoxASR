"""The isolator's kernels, products and blocks (voxasr-cuda-check isolator-stages) against the float64 readings
(reading.py) of the package's own inputs to them (capture.py), by these rules:

- a bf16 output (a kernel's): at least 99.9% of elements equal to the reading rounded to bf16, every other one
  bf16 step from it, as the encoder's kernels are held;
- a bf16 output of fp32 sums that can cancel (the norms, the rope, the convolution, the scans' outputs, the
  exclusive projection, the time and band attentions): every element within its own fp32 bound, carried through
  the kernel, plus half a bf16 step, as the encoder's kernel check holds a tie; an attention output's bound is ATTENTION_K
  2^-24 times its terms (sum_j p_j |v_j|), a norm's NORM_K, the rope's ROPE_K and a scan's SCAN_K times theirs
  (reading.py's magnitudes);
- a product: every element within the bound of fp32 accumulation of its bf16 operands (its bias among them, bf16
  as cuBLASLt takes it), k 2^-24 times the sum of its terms' magnitudes, plus the bias's add, plus half a step of
  its bf16 output;
- an fp32 add of two values: equal to the exact sum rounded to fp32;
- an fp32 output with reductions inside (a norm into the residual, the step size, the scan's state): every element
  within K 2^-24 (|exact| + its RMS), K the kernel's own, stated with it;
- a whole block: its RMS distance from the reading of the whole block at most the package's own (its captured
  output's) plus 1/128 of the reading's RMS, the encoder's layer rule for FP8. The encoder's fp16 path
  takes 1/1024; bf16 carries 3 fewer mantissa bits than fp16, so its rounding is 8 times as coarse, 1/128.

Under the FP8 history variant (variants.py's fp8; a capture made with --history fp8) the history's readings are the variant's: the
attention reads the package's stored keys and values, and the whole block's reading stores the step's own. The FP8
write is held exactly: its codes and scales equal reading.py's store of the write's own bf16 keys and values (held
to their rules above), and its queries equal the bf16 write's.

    python -I tools/isolator/compare.py --capture <frame dir> --got <stages dir> --checkpoint <file> \\
        [--out report.json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cuda"))
import reading  # noqa: E402

BF16_EQUAL = 0.999
U = 2.0 ** -24


def bf16(x) -> np.ndarray:
    """float64 values rounded to the nearest bfloat16, ties to even (through float32, exact for bf16 targets)."""
    f = np.asarray(x, dtype=np.float64)
    b = f.astype(np.float32).view(np.uint32).astype(np.uint64)
    # The float32 rounding can itself land on a bf16 tie; decide those from the float64 value.
    rest = b & 0xFFFF
    kept = b >> 16
    lo = (kept << 16).astype(np.uint32).view(np.float32).astype(np.float64)
    hi = ((kept + 1) << 16).astype(np.uint32).view(np.float32).astype(np.float64)
    nearer_hi = np.abs(hi - f) < np.abs(f - lo)
    tie = np.abs(hi - f) == np.abs(f - lo)
    up = np.where(rest == 0x8000, nearer_hi | (tie & (kept & 1 == 1)), rest > 0x8000)
    return (((kept + up.astype(np.uint64)) << 16).astype(np.uint32)).view(np.float32).astype(np.float64)


def ulp_bf16(x) -> np.ndarray:
    """The spacing of bfloat16s at x's magnitude (the smallest normal's below it)."""
    a = np.maximum(np.abs(np.asarray(x, dtype=np.float64)), 2.0 ** -126)
    return 2.0 ** (np.floor(np.log2(a)) - 7)


def bf16_rule(got, exact) -> dict:
    g, r = np.asarray(got, np.float64), bf16(exact)
    equal = g == r
    steps = np.abs(g - r) / ulp_bf16(r)
    return {"rule": "bf16", "n": int(g.size), "equal": float(equal.mean()), "max_steps": float(steps.max()),
            "pass": bool(equal.mean() >= BF16_EQUAL and steps.max() <= 1.0)}


def product_rule(got, x, w, bias=None) -> dict:
    """got [n][m] against x [n][k] (bf16 values) times w [m][k] (bf16 values), plus an fp32 bias."""
    g, x, w = np.asarray(got, np.float64), np.asarray(x, np.float64), np.asarray(w, np.float64)
    exact = x @ w.T
    terms = np.abs(x) @ np.abs(w).T
    b = np.zeros(w.shape[0]) if bias is None else np.asarray(bias, np.float64)
    exact = exact + b
    bound = x.shape[1] * U * terms + U * (np.abs(exact) + np.abs(b)) + 0.5 * ulp_bf16(np.maximum(np.abs(g), np.abs(exact)))
    over = np.abs(g - exact) > bound
    return {"rule": "product", "n": int(g.size), "k": int(x.shape[1]), "over": int(over.sum()),
            "max_of_bound": float((np.abs(g - exact) / bound).max()), "pass": not bool(over.any())}


def sum_rule(got, exact, bound, what: str) -> dict:
    """A bf16 output computed from fp32 sums that can cancel: every element within its own fp32 bound, carried
    through the kernel, plus half a bf16 step, as the products' rule (the encoder's kernel check's ties)."""
    g, e = np.asarray(got, np.float64), np.asarray(exact, np.float64)
    allowed = np.asarray(bound, np.float64) + 0.5 * ulp_bf16(np.maximum(np.abs(g), np.abs(e)))
    over = np.abs(g - e) > allowed
    return {"rule": f"bf16 within {what}'s fp32 bound", "n": int(g.size), "equal": float((g == bf16(e)).mean()),
            "over": int(over.sum()), "max_of_bound": float((np.abs(g - e) / allowed).max()), "pass": not bool(over.any())}


def attention_rule(got, exact, terms) -> dict:
    """An attention output, a weighted sum of values: within ATTENTION_K 2^-24 of its terms plus half a bf16 step."""
    return sum_rule(got, exact, ATTENTION_K * U * np.asarray(terms, np.float64), "the attention")


def norm_rule(got, x, g, b) -> dict:
    """A norm's bf16 output: within NORM_K 2^-24 of its terms plus half a bf16 step."""
    terms = reading.layer_norm(x, g, b, magnitudes=True)
    return sum_rule(got, reading.layer_norm(x, g, b), NORM_K * U * terms, "the norm")


def rope_rule(got, x, positions) -> dict:
    """The rope's bf16 output, laid out as reading.rope's: within ROPE_K 2^-24 of its terms plus half a bf16 step."""
    terms = reading.rope(x, positions, magnitudes=True)
    return sum_rule(got, reading.rope(x, positions), ROPE_K * U * terms, "the rope")


def scan_rule(got, *args, **seq) -> dict:
    """A scan's bf16 output y (reading.scan's arguments): within SCAN_K 2^-24 of its terms plus half a bf16 step."""
    y, _ = reading.scan(*args, **seq)
    terms, _ = reading.scan(*args, **seq, magnitudes=True)
    return sum_rule(got, y, SCAN_K * U * terms, "the scan")


def conv_bound(xz, w, bias, frames, tail=None, across=False, backward=False) -> np.ndarray:
    """The convolution's fp32 bound, 5 x 2^-24 times its terms' magnitudes (|bias| and each |tap x input|), times
    SiLU's largest slope (1.1), plus 4 fp32 steps of the SiLU itself."""
    R = reading
    u = np.abs(np.asarray(xz, np.float64)[:, :R.INNER])
    w = np.abs(np.asarray(w, np.float64).reshape(R.INNER, R.CONV))
    mag = np.zeros_like(u)
    for s, seq in enumerate(R.sequences(frames, across, backward)):
        hist = np.zeros((R.CONV - 1, R.INNER)) if across else np.abs(np.asarray(tail[s], np.float64)).T
        x = np.concatenate((hist, u[seq]), axis=0)
        for i, tok in enumerate(seq):
            mag[tok] = (x[i: i + R.CONV] * w.T).sum(0) + np.abs(np.asarray(bias, np.float64))
    return 5 * U * mag * 1.1 + 4 * U * mag


def exclusive_bound(o, v) -> np.ndarray:
    """The exclusive projection's fp32 bound: the coefficient's two 64-term sums, k 2^-24 times their terms'
    magnitudes over the value's square, times |v|, plus the subtraction's rounding."""
    o, v = np.abs(np.asarray(o, np.float64)), np.asarray(v, np.float64)
    vv = np.maximum((v * v).sum(-1, keepdims=True), 1e-6)
    c = np.abs((np.asarray(o) * v).sum(-1, keepdims=True)) / vv
    dc = v.shape[-1] * U * ((o * np.abs(v)).sum(-1, keepdims=True) + c * (v * v).sum(-1, keepdims=True)) / vv
    return dc * np.abs(v) + 2 * U * (o + c * np.abs(v))


def add_rule(got, exact) -> dict:
    g = np.asarray(got, np.float32)
    want = np.asarray(exact, np.float64).astype(np.float32)
    return {"rule": "fp32 add", "n": int(g.size), "unequal": int((g != want).sum()), "pass": bool((g == want).all())}


def store_rule(codes, scales, want_codes, want_scales) -> dict:
    """An FP8 write: every code and every scale equal to the reading's store."""
    c, sc = np.asarray(codes, np.float64), np.asarray(scales, np.float32)
    cw, sw = np.asarray(want_codes, np.float64), np.asarray(want_scales, np.float32)
    unequal_codes, unequal_scales = int((c != cw).sum()), int((sc.view(np.uint32) != sw.view(np.uint32)).sum())
    return {"rule": "store", "n": int(c.size), "unequal_codes": unequal_codes, "unequal_scales": unequal_scales,
            "pass": unequal_codes == 0 and unequal_scales == 0}


def fp32_rule(got, exact, k: float) -> dict:
    g, e = np.asarray(got, np.float64), np.asarray(exact, np.float64)
    rms = float(np.sqrt(np.mean(e * e)))
    ratio = np.abs(g - e) / (U * (np.abs(e) + rms))
    return {"rule": f"fp32 within {k:g} x 2^-24", "n": int(g.size), "max_k": float(ratio.max()),
            "pass": bool(ratio.max() <= k)}


def block_rule(ours, package, exact) -> dict:
    o, p, e = (np.asarray(a, np.float64) for a in (ours, package, exact))
    rms = lambda a: float(np.sqrt(np.mean(a * a)))  # noqa: E731
    d_ours, d_pkg, r = rms(o - e), rms(p - e), rms(e)
    return {"rule": "block", "ours_rms": d_ours, "package_rms": d_pkg, "reading_rms": r,
            "ours_max": float(np.abs(o - e).max()), "package_max": float(np.abs(p - e).max()),
            "pass": bool(d_ours <= d_pkg + r / 128)}


# The fp32 kernels' own K: the norm's two passes of 512-term sums and its add (ln_add), torch-like softplus,
# and the scan's state over the step's two frames.
LN_ADD_K = 4 * reading.WIDTH
# The attentions' K (sums that can cancel): their softmax weights and the weighted sum's rounding.
ATTENTION_K = 64
# The norms', the rope's and the scans' outputs' K (sums that can cancel).
NORM_K = 8
ROPE_K = 4
SCAN_K = 64
SOFTPLUS_K = 8
STATE_K = 64


def compare(cap: dict, got: dict, w, attrs: dict) -> dict:
    """Each stage's verdict. `w(name)` gives a checkpoint tensor (float32 values)."""
    R = reading
    frames = int(attrs["frames"])
    a_at, m_at = f"blocks.{int(attrs['attention'])}", f"blocks.{int(attrs['mamba'])}"
    first = int(cap["a.first"][0])
    out = {}

    def g(k):
        return got[f"got.{k}"]

    def wb(name):
        return bf16(w(name))

    def lin(stage, x, name, bias=None, rows=None):
        ww = wb(f"{name}")
        if rows is not None:
            ww = ww[rows[0]: rows[0] + rows[1]]
        b = None if bias is None else bf16(w(bias))
        out[stage] = product_rule(g(stage), bf16(x), ww, b)

    tt, bt = f"{a_at}.time_transformer", f"{a_at}.band_transformer"
    out["a.n1"] = norm_rule(g("a.n1"), cap["a.x"], w(f"{tt}.norm1.weight"), w(f"{tt}.norm1.bias"))
    lin("a.qkv", cap["a.n1"], f"{tt}.attn.qkv.weight", f"{tt}.attn.qkv.bias")
    t = np.asarray(cap["a.qkv"], np.float64).reshape(R.BANDS, frames, 3, R.HEADS, R.HEAD)
    pos = first + np.arange(frames)

    def by_head(a):  # [token][head][dim] as reading.rope lays it, [band][head][frame][dim]
        return np.asarray(a, np.float64).reshape(R.BANDS, frames, R.HEADS, R.HEAD).transpose(0, 2, 1, 3)
    out["a.q_rot"] = rope_rule(by_head(g("a.q_rot")), t[:, :, 0].transpose(0, 2, 1, 3), pos)
    out["a.k_new"] = rope_rule(by_head(g("a.k_new")), t[:, :, 1].transpose(0, 2, 1, 3), pos)
    out["a.v_new"] = add_rule(g("a.v_new"), t[:, :, 2].reshape(-1, R.HEADS, R.HEAD))
    keys = np.concatenate((cap["a.hist_k"], np.asarray(cap["a.k_new"]).reshape(R.BANDS, frames, R.HEADS, R.HEAD)
                           .transpose(0, 2, 1, 3)), axis=2)
    values = np.concatenate((cap["a.hist_v"], np.asarray(cap["a.v_new"]).reshape(R.BANDS, frames, R.HEADS, R.HEAD)
                             .transpose(0, 2, 1, 3)), axis=2)
    qc = np.asarray(cap["a.q_rot"]).reshape(R.BANDS, frames, R.HEADS, R.HEAD)
    att = R.time_attention(qc, keys, values, first).reshape(-1, R.HEADS, R.HEAD)
    att_terms = R.time_attention(qc, keys, values, first, magnitudes=True).reshape(-1, R.HEADS, R.HEAD)
    out["a.att"] = attention_rule(g("a.att"), att, att_terms)
    fp8 = attrs.get("history") == "fp8"
    if fp8:
        out["a.q_rot8"] = add_rule(g("a.q_rot8"), g("a.q_rot"))
        for kv in ("k", "v"):
            codes, scales = R.fp8_store(np.asarray(g(f"a.{kv}_new"), np.float32))
            out[f"a.{kv}_store"] = store_rule(g(f"a.{kv}_codes"), g(f"a.{kv}_scales"), codes, scales)
    v = t[:, :, 2].reshape(-1, R.HEADS, R.HEAD)
    out["a.exc"] = sum_rule(g("a.exc"), R.exclusive(cap["a.att"], v), exclusive_bound(cap["a.att"], v), "exclusive")
    lin("a.proj", np.asarray(cap["a.exc"]).reshape(-1, R.WIDTH), f"{tt}.attn.proj.weight", f"{tt}.attn.proj.bias")
    out["a.x1"] = add_rule(g("a.x1"), np.asarray(cap["a.x"], np.float64) + cap["a.proj"])
    out["a.n2"] = norm_rule(g("a.n2"), cap["a.x1"], w(f"{tt}.norm2.weight"), w(f"{tt}.norm2.bias"))
    lin("a.f0", cap["a.n2"], f"{tt}.ffn.0.weight", f"{tt}.ffn.0.bias")
    out["a.g"] = bf16_rule(g("a.g"), R.gelu(cap["a.f0"]))
    lin("a.f3", cap["a.g"], f"{tt}.ffn.3.weight", f"{tt}.ffn.3.bias")
    out["a.x2"] = add_rule(g("a.x2"), np.asarray(cap["a.x1"], np.float64) + cap["a.f3"])
    out["b.b1"] = norm_rule(g("b.b1"), cap["a.x2"], w(f"{bt}.norm1.weight"), w(f"{bt}.norm1.bias"))
    lin("b.qkv", cap["b.b1"], f"{bt}.self_attn.in_proj_weight", f"{bt}.self_attn.in_proj_bias")
    out["b.att"] = attention_rule(g("b.att"), R.band_attention(cap["b.qkv"], frames),
                                  R.band_attention(cap["b.qkv"], frames, magnitudes=True))
    lin("b.out", np.asarray(cap["b.att"]).reshape(-1, R.WIDTH), f"{bt}.self_attn.out_proj.weight",
        f"{bt}.self_attn.out_proj.bias")
    out["b.x3"] = add_rule(g("b.x3"), np.asarray(cap["a.x2"], np.float64) + cap["b.out"])
    out["b.b2"] = norm_rule(g("b.b2"), cap["b.x3"], w(f"{bt}.norm2.weight"), w(f"{bt}.norm2.bias"))
    lin("b.l1", cap["b.b2"], f"{bt}.linear1.weight", f"{bt}.linear1.bias")
    out["b.g"] = bf16_rule(g("b.g"), R.gelu(cap["b.l1"]))
    lin("b.l2", cap["b.g"], f"{bt}.linear2.weight", f"{bt}.linear2.bias")
    out["b.x4"] = add_rule(g("b.x4"), np.asarray(cap["b.x3"], np.float64) + cap["b.l2"])
    wa = R.weights(w, a_at)
    store = (lambda x: R.fp8_load(*R.fp8_store(R.bf16_of(x)))) if fp8 else None
    exact, _, _ = R.attention_block(wa, cap["a.x"], cap["a.hist_k"], cap["a.hist_v"], first, frames, store)
    out["block.a"] = block_rule(g("block.a"), cap["b.x4"], exact)

    def mamba_stages(at, mw, x_key, seq_args, tail=None, state=None):
        lin(f"{at}.xz", cap[x_key], f"{mw}.in_proj.weight")
        u, new_tail = R.conv_silu(cap[f"{at}.xz"], w(f"{mw}.conv1d.weight"), w(f"{mw}.conv1d.bias"), frames,
                                  None if tail is None else cap[tail], **seq_args)
        out[f"{at}.u"] = sum_rule(g(f"{at}.u"), u, conv_bound(cap[f"{at}.xz"], w(f"{mw}.conv1d.weight"),
                                                               w(f"{mw}.conv1d.bias"), frames,
                                                               None if tail is None else cap[tail], **seq_args),
                                  "the convolution")
        if tail is not None:
            out[f"{at}.tail_after"] = add_rule(g(f"{at}.tail_after"), new_tail)
        lin(f"{at}.dt", cap[f"{at}.u"], f"{mw}.x_proj.weight", rows=(0, R.DT_RANK))
        lin(f"{at}.bc", cap[f"{at}.u"], f"{mw}.x_proj.weight", rows=(R.DT_RANK, 2 * R.STATE))
        lin(f"{at}.dtp", cap[f"{at}.dt"], f"{mw}.dt_proj.weight")
        out[f"{at}.delta"] = fp32_rule(g(f"{at}.delta"), R.softplus(np.asarray(cap[f"{at}.dtp"], np.float64)
                                                                     + w(f"{mw}.dt_proj.bias")), SOFTPLUS_K)
        scan_args = (cap[f"{at}.u"], cap[f"{at}.delta"], cap[f"{at}.bc"], cap[f"{at}.xz"], w(f"{mw}.A_log"),
                     w(f"{mw}.D"), frames, None if state is None else cap[state])
        _, new_state = R.scan(*scan_args, **seq_args)
        out[f"{at}.y"] = scan_rule(g(f"{at}.y"), *scan_args, **seq_args)
        if state is not None:
            out[f"{at}.state_after"] = fp32_rule(g(f"{at}.state_after"), new_state, STATE_K)
        lin(f"{at}.out", cap[f"{at}.y"], f"{mw}.out_proj.weight")

    mamba_stages("m", f"{m_at}.time_mamba.forward_blocks", "m.x", {}, "m.tail", "m.state")
    out["m.oin"] = bf16_rule(g("m.oin"), np.asarray(cap["m.out"], np.float64) + cap["m.x"])
    lin("m.op", cap["m.oin"], f"{m_at}.time_mamba.output_proj.weight", f"{m_at}.time_mamba.output_proj.bias")
    out["m.t"] = fp32_rule(g("m.t"), np.asarray(cap["m.x"], np.float64) + R.layer_norm(
        cap["m.op"], w(f"{m_at}.time_mamba.norm.weight"), w(f"{m_at}.time_mamba.norm.bias")), LN_ADD_K)
    mamba_stages("f", f"{m_at}.freq_mamba.forward_blocks", "m.t", {"across": True})
    mamba_stages("r", f"{m_at}.freq_mamba.backward_blocks", "m.t", {"across": True, "backward": True})
    tf = np.asarray(cap["m.t"], np.float64)
    out["q.cat"] = bf16_rule(g("q.cat"), np.concatenate((cap["f.out"] + tf, cap["r.out"] + tf), axis=-1))
    lin("q.op", cap["q.cat"], f"{m_at}.freq_mamba.output_proj.weight", f"{m_at}.freq_mamba.output_proj.bias")
    out["q.out"] = fp32_rule(g("q.out"), tf + R.layer_norm(cap["q.op"], w(f"{m_at}.freq_mamba.norm.weight"),
                                                           w(f"{m_at}.freq_mamba.norm.bias")), LN_ADD_K)
    wm = R.weights(w, m_at)
    exact, new_tail, new_state = R.mamba_block(wm, cap["m.x"], cap["m.tail"], cap["m.state"], frames)
    out["block.m"] = block_rule(g("block.m"), cap["q.out"], exact)
    out["block.m.tail"] = block_rule(g("block.m.tail"), cap["m.tail_after"], new_tail)
    out["block.m.state"] = block_rule(g("block.m.state"), cap["m.state_after"], new_state)
    return out


def checkpoint_reader(path: Path):
    from safetensors.numpy import load_file

    tensors = load_file(str(path))
    return lambda name: tensors[name]


def main() -> None:
    import blob

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--got", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cap, attrs = blob.load(args.capture)
    got, _ = blob.load(args.got)
    verdicts = compare(cap, got, checkpoint_reader(args.checkpoint), attrs)
    bad = [k for k, v in verdicts.items() if not v["pass"]]
    for k, v in verdicts.items():
        print(f"{'ok  ' if v['pass'] else 'FAIL'} {k}: {json.dumps({x: y for x, y in v.items() if x != 'pass'})}")
    if args.out:
        args.out.write_text(json.dumps({"frame": attrs.get("frame"), "verdicts": verdicts}, indent=1))
    print(f"{len(verdicts) - len(bad)} of {len(verdicts)} stages pass" + (f"; failing: {bad}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
