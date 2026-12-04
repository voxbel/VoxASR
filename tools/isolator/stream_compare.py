# Reads inworld-voice-isolation 1.0.0's streaming.py: see crates/backend-cuda/src/isolator/NOTICE.
"""Each of the isolator stream's new kernels alone, from the records
voxasr-cuda-check isolator-stream --record keeps: each stage's output against the float64 reading of its own
recorded input, by compare.py's rules.

- the frames' cut: equal to the input's samples, zeros outside it;
- the DFT and the inverse DFT (fp32 products): within fp32 accumulation's bound of the exact transform;
- the encoder's norm, the decoder's input and GELU: compare.py's bf16 rule;
- the band products: compare.py's product rule, each band on its own operands;
- the embeddings' adds and the blend: equal to the same fp32 operations;
- the decoder's gather: equal to its band rows;
- the read-ahead: synthesis frame t's spectrum is frame t's, its decoder output frame t + 2's;
- the swap's history copy, at a step whose window ends: the main lane's first 200 slots of the first attention
  block's keys and values, after the copy, equal to the crossfade lane's 200, slot for slot; in an FP8 run their
  codes and each slot's scale;
- the correction, the decoder's input and the release, whose sums can cancel: every element within its own
  bound, K 2^-24 times its terms' magnitudes, K stated with each (compare.py's sum_rule, carried through the
  operations' own roundings).

    python -I tools/isolator/stream_compare.py --ours <isolator-stream out dir> --input <input.f32> \\
        --checkpoint <file> [--out report.json]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cuda"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as C  # noqa: E402
import reading as R  # noqa: E402

U = 2.0 ** -24
# The smallest normal fp32: a flushed subnormal term is off by at most this.
TINY = 2.0 ** -126
# The correction's terms: tanhf, hypotf and sqrtf within 2 steps each, the products and sums one rounding each.
CORRECTION_K = 16
# The decoder's input: the layer norm's two 512-term sums (compare.py's LN_ADD_K), on the scaled and shifted terms.
DEC_IN_K = 4 * 512
# The release: an overlap-add and an envelope of at most 5 frames each, the division and the add.
RELEASE_K = 2


def dft_matrix() -> np.ndarray:
    """The analysis as the runtime's matrix holds it, exact: [component][sample]."""
    k, n = np.arange(R.BINS)[:, None], np.arange(R.N_FFT)[None, :]
    a = 2 * math.pi * ((k * n) % R.N_FFT) / R.N_FFT
    w = R.hann()
    m = np.empty((2 * R.BINS, R.N_FFT))
    m[0::2], m[1::2] = w * np.cos(a), -w * np.sin(a)
    return m


def idft_matrix() -> np.ndarray:
    """The synthesis as the runtime's matrix holds it, exact: [sample][component]."""
    n, k = np.arange(R.N_FFT)[:, None], np.arange(R.BINS)[None, :]
    a = 2 * math.pi * ((k * n) % R.N_FFT) / R.N_FFT
    edge = (k == 0) | (k == R.BINS - 1)
    scale = R.hann()[:, None] * np.where(edge, 1.0, 2.0) / R.N_FFT
    m = np.empty((R.N_FFT, 2 * R.BINS))
    m[:, 0::2], m[:, 1::2] = scale * np.cos(a), np.where(edge, 0.0, -scale * np.sin(a))
    return m


def fp32_product(got, x, m) -> dict:
    """got [n][rows of m] against x [n][k] times m [rows][k] in fp32: within k 2^-24 times the terms' magnitudes
    plus one rounding, the matrix's own fp32 rounding among the terms."""
    g, x = np.asarray(got, np.float64), np.asarray(x, np.float64)
    exact, terms = x @ m.T, np.abs(x) @ np.abs(m).T
    bound = (x.shape[1] + 1) * (U * terms + TINY) + U * np.abs(exact)
    over = np.abs(g - exact) > bound
    return {"rule": "fp32 product", "n": int(g.size), "over": int(over.sum()),
            "max_of_bound": float((np.abs(g - exact) / np.maximum(bound, 1e-300)).max()), "pass": not bool(over.any())}


def equal(got, want, what: str) -> dict:
    g, w = np.asarray(got, np.float32), np.asarray(want, np.float32)
    differ = int((g != w).sum()) if g.shape == w.shape else -1
    return {"rule": f"equal to {what}", "n": int(g.size), "differ": differ, "pass": differ == 0}


def bands(get) -> list[dict]:
    """Each band's weights as the runtime holds them."""
    out = []
    for b, (start, end) in enumerate(R.band_edges()):
        e, h = f"encoders.{b}", f"denoise_decoder.heads.{b}"
        out.append({
            "start": start, "end": end, "count": 2 * (end - start),
            "enc_w": C.bf16(get(f"{e}.1.weight")), "enc_b": C.bf16(get(f"{e}.1.bias")),
            "enc_g": get(f"{e}.0.weight"), "enc_beta": get(f"{e}.0.bias"),
            "g": get(f"{h}.0.weight"), "beta": get(f"{h}.0.bias"),
            "h1_w": C.bf16(get(f"{h}.1.weight")), "h1_b": C.bf16(get(f"{h}.1.bias")),
            "h2_w": C.bf16(get(f"{h}.3.weight")), "h2_b": C.bf16(get(f"{h}.3.bias")),
        })
    return out


def check(rec: dict, audio: np.ndarray, get, condition_exact: bool = False, history: str = "bf16") -> dict:
    out = {}
    steps = sorted({int(k.split(".")[0][1:]) for k in rec})
    bs = bands(get)
    band_emb, look = get("band_embedding"), get("lookahead_embedding.weight")[1]
    cw, cb = get("denoise_decoder.condition.weight"), get("denoise_decoder.condition.bias")
    if condition_exact:
        cond = np.asarray(cw, np.float64)[:, 0] + np.asarray(cb, np.float64)
        scale1, shift = 1 + cond[:R.WIDTH], cond[R.WIDTH:]
    else:
        # The package's autocast: the layer in bf16 (its operands and its output), then 1 + scale in bf16.
        cond = C.bf16(np.float32(C.bf16(cw[:, 0])) + np.float32(C.bf16(cb)))
        scale1, shift = C.bf16(1 + cond[:R.WIDTH]), cond[R.WIDTH:]
    dft, idft = dft_matrix(), idft_matrix()
    raws, specs = {}, {}
    for f in steps:
        p = f"f{f}."
        if p + "frames" in rec:
            fr = rec[p + "frames"]
            count = fr.shape[0]
            out[p + "frames"] = equal(fr, from_cut(audio, f, count), "the input's samples")
            out[p + "spec"] = fp32_product(rec[p + "spec"], fr, dft)
            for i in range(count):
                specs[f + i] = rec[p + "spec"][i]
        if p + "ein" in rec:
            spec = rec[p + "spec"].reshape(-1, R.BINS, 2)
            normed = R.encoder_norm(spec, [b["enc_g"] for b in bs], [b["enc_beta"] for b in bs])
            ein, eo = rec[p + "ein"], rec[p + "eo"]
            out[p + "ein"] = C.bf16_rule(np.concatenate([ein[b, :, :bd["count"]].ravel() for b, bd in enumerate(bs)]),
                                         np.concatenate([n.ravel() for n in normed]))
            pads = np.concatenate([ein[b, :, bd["count"]:].ravel() for b, bd in enumerate(bs)])
            out[p + "ein.padding"] = equal(pads, np.zeros_like(pads), "zeros")
            out[p + "eo"] = per_band(lambda b, bd: C.product_rule(eo[b], ein[b, :, :bd["count"]], bd["enc_w"],
                                                                 bd["enc_b"]), bs)
            f32 = np.float32
            want = (eo.astype(f32) + band_emb[:, None].astype(f32)).astype(f32) + look.astype(f32)
            for lane in range(rec[p + "x"].shape[0]):
                out[p + f"x.lane{lane}"] = equal(rec[p + "x"][lane], want.astype(f32), "the fp32 adds")
        if p + "di" in rec:
            x6, di = rec[p + "x6"], rec[p + "di"]
            lanes, _, count, _ = x6.shape
            want = np.stack([np.concatenate([R.decoder_in(x6[lane, b], scale1, shift, bd["g"], bd["beta"])
                                             for lane in range(lanes)]) for b, bd in enumerate(bs)])
            terms = np.stack([np.concatenate([dec_in_terms(x6[lane, b], scale1, shift, bd["g"], bd["beta"])
                                              for lane in range(lanes)]) for b, bd in enumerate(bs)])
            out[p + "di"] = dec_in_rule(di, want, terms)
            h1, g, h2 = rec[p + "h1"], rec[p + "g"], rec[p + "h2"]
            out[p + "h1"] = per_band(lambda b, bd: C.product_rule(h1[b], di[b], bd["h1_w"], bd["h1_b"]), bs)
            out[p + "g"] = C.bf16_rule(g, R.gelu(h1))
            out[p + "h2"] = per_band(lambda b, bd: C.product_rule(h2[b][:, :2 * bd["count"]], g[b], bd["h2_w"],
                                                                 bd["h2_b"]), bs)
            pads = np.concatenate([h2[b][:, 2 * bd["count"]:].ravel() for b, bd in enumerate(bs)])
            out[p + "h2.padding"] = equal(pads, np.zeros_like(pads), "zeros")
            gathered = np.zeros((h2.shape[1], R.BINS, 4), np.float32)
            for b, bd in enumerate(bs):
                gathered[:, bd["start"]:bd["end"]] = h2[b][:, :2 * bd["count"]].reshape(-1, bd["end"] - bd["start"], 4)
            lanes_raw = rec[p + "raw_lanes"]
            out[p + "raw_lanes"] = equal(lanes_raw.reshape(gathered.shape), gathered, "the band rows gathered")
            if p + "raw" in rec:
                w = rec[p + "weights"]
                want_w = np.clip((np.array([(f + i) % 600 for i in range(count)]) - 400 + 1).astype(np.float32)
                                 / np.float32(200), 0, 1)
                out[p + "weights"] = equal(w, want_w, "the package's weights")
                out[p + "raw"] = equal(rec[p + "raw"], R.blend_f32(lanes_raw[0], lanes_raw[1], w), "the fp32 blend")
                final = rec[p + "raw"]
            else:
                final = lanes_raw[0]
            for i in range(count):
                raws[f + i] = final[i]
    syn = {}
    for f in steps:
        p = f"f{f}."
        if p + "delta" not in rec:
            continue
        sspec, sraw = rec[p + "syn_spec"], rec[p + "syn_raw"]
        for i in range(sspec.shape[0]):
            if f + i in specs:
                out[p + f"readahead.spec{i}"] = equal(sspec[i], specs[f + i], f"frame {f + i}'s spectrum")
            if f + i + 2 in raws:
                out[p + f"readahead.raw{i}"] = equal(sraw[i], raws[f + i + 2], f"frame {f + i + 2}'s decoder output")
        out[p + "delta"] = correction_rule(rec[p + "delta"].reshape(-1, R.BINS, 2), sspec.reshape(-1, R.BINS, 2),
                                           sraw)
        out[p + "syn"] = fp32_product(rec[p + "syn"], rec[p + "delta"], idft)
        for i in range(sspec.shape[0]):
            syn[f + i] = np.asarray(rec[p + "syn"][i], np.float64)
    for f in steps:
        p = f"f{f}."
        if p + "out" not in rec:
            continue
        start, got = int(rec[p + "released_from"][0]), rec[p + "out"]
        need = range(max(0, (start - R.N_FFT // 2) // R.HOP - 1), (start + len(got) + R.N_FFT // 2) // R.HOP + 2)
        if not all(t in syn or t * R.HOP - R.N_FFT // 2 >= start + len(got) for t in need):
            continue
        out[p + "out"] = release_rule(got, audio, {t: syn[t] for t in need if t in syn}, start)
    out.update(swap_stages(rec, history))
    return out


def swap_stages(rec: dict, history: str = "bf16") -> dict:
    """The swap's copy at each recorded swap: the main lane's first slots after it, keys and values, equal to the
    crossfade lane's; for an FP8 history the codes and each slot's scale, every swap required to record both."""
    out = {}
    for k in sorted(rec):
        if ".swap.fade_" in k:
            p, kv = k.split(".swap.fade_")
            out[f"{p}.swap.{kv}"] = equal(rec[f"{p}.swap.main_{kv}"], rec[k], "the crossfade lane's slots")
    if history == "fp8":
        for k in [k for k in out if k.endswith((".swap.k", ".swap.v"))]:
            if f"{k}_scale" not in out:
                out[f"{k}_scale"] = {"rule": "equal", "missing": "no scales recorded", "pass": False}
    return out


def correction_rule(got, spec, raw) -> dict:
    """The correction of spec [..][BINS][2] by raw [..][BINS][4]: each component within CORRECTION_K 2^-24 times
    its terms (correction_terms)."""
    exact = R.correction(spec, raw)
    return within(got, exact, CORRECTION_K * U * correction_terms(spec, raw) + TINY, "the correction")


def dec_in_rule(got, exact, terms) -> dict:
    """The decoder's input, bf16: each element within DEC_IN_K 2^-24 times its terms (dec_in_terms) plus half a
    bf16 step."""
    return C.sum_rule(got, exact, DEC_IN_K * U * np.asarray(terms), "the decoder's input")


def release_rule(got, audio, frames: dict, start: int) -> dict:
    """Released samples start..start + len(got) from `frames`' overlap-add: each within RELEASE_K 2^-24 times its
    terms (released_exact)."""
    want, terms = released_exact(audio, frames, start, len(got))
    return within(got, want, RELEASE_K * U * terms + TINY, "the release")


def released_exact(audio, frames, start, count):
    """The release's reading and its terms' magnitude per sample: the add's two terms, the division's quotient,
    the overlap-add's frames and the envelope's, each over the envelope, 5 roundings each sum."""
    w = R.hann()
    ola, absola, env = np.zeros(count), np.zeros(count), np.zeros(count)
    for t, fr in frames.items():
        lo = t * R.HOP - R.N_FFT // 2
        a, b = max(0, start - lo), min(R.N_FFT, start + count - lo)
        if b > a:
            ola[lo + a - start:lo + b - start] += fr[a:b]
            absola[lo + a - start:lo + b - start] += np.abs(fr[a:b])
            env[lo + a - start:lo + b - start] += w[a:b] ** 2
    env = np.maximum(env, 1e-11)
    q = ola / env
    x = np.asarray(audio, np.float64)[start:start + count]
    terms = np.abs(x) + 2 * np.abs(q) + 5 * absola / env + 5 * np.abs(q)
    return x + q, terms


def dec_in_terms(x, scale1, shift, g, b) -> np.ndarray:
    """The decoder input's terms per element: the scaled and shifted input, normed, through the band's affine,
    and the affine's bias."""
    y = np.abs(np.asarray(x, np.float64) * scale1) + np.abs(shift)
    yy = np.asarray(x, np.float64) * scale1 + shift
    c = yy - yy.mean(-1, keepdims=True)
    inv = 1 / np.sqrt((c * c).mean(-1, keepdims=True) + R.EPS)
    return (y + np.abs(yy).mean(-1, keepdims=True)) * inv * np.abs(g) + np.abs(b)


def correction_terms(spec, raw) -> np.ndarray:
    """The correction's terms per component: the complex product's two and the residual's."""
    s, r = np.asarray(spec, np.float64), np.asarray(raw, np.float64)
    m = 2 * np.abs(np.tanh(r[..., :2]))
    c = np.tanh(r[..., 2:])
    c = np.abs(c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1))
    mag = R.CORRECTION_BOUND * np.hypot(s[..., 0], s[..., 1])
    re = np.abs(s[..., 0]) * m[..., 0] + np.abs(s[..., 1]) * m[..., 1] + c[..., 0] * mag
    im = np.abs(s[..., 0]) * m[..., 1] + np.abs(s[..., 1]) * m[..., 0] + c[..., 1] * mag
    return np.stack([re, im], axis=-1)


def within(got, exact, bound, what: str) -> dict:
    """fp32 values each within its own bound."""
    g, e, b = (np.asarray(a, np.float64) for a in (got, exact, bound))
    d = np.abs(g - e)
    over = d > b
    return {"rule": f"fp32 within {what}'s bound", "n": int(g.size), "over": int(over.sum()),
            "max_of_bound": float((d / b).max()), "pass": not bool(over.any())}


def from_cut(audio: np.ndarray, first: int, count: int) -> np.ndarray:
    out = np.zeros((count, R.N_FFT), np.float32)
    for f in range(count):
        lo = (first + f) * R.HOP - R.N_FFT // 2
        a, b = max(lo, 0), min(lo + R.N_FFT, len(audio))
        if b > a:
            out[f, a - lo:b - lo] = audio[a:b]
    return out


def per_band(rule, bs) -> dict:
    """A rule over each band's operands, the worst band's verdict."""
    rs = [rule(b, bd) for b, bd in enumerate(bs)]
    worst = max(rs, key=lambda r: r.get("max_of_bound", 0))
    return {**worst, "bands": len(rs), "pass": all(r["pass"] for r in rs)}


def main() -> None:
    import blob
    from compare import checkpoint_reader

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rec, attrs = blob.load(args.ours)
    rec = {k: v for k, v in rec.items() if k != "out"}
    verdicts = check(rec, np.fromfile(args.input, np.float32), checkpoint_reader(args.checkpoint),
                     attrs.get("condition_exact", False), attrs.get("history", "bf16"))
    bad = [k for k, v in verdicts.items() if not v["pass"]]
    for k, v in verdicts.items():
        print(f"{'ok  ' if v['pass'] else 'FAIL'} {k}: {json.dumps({x: y for x, y in v.items() if x != 'pass'})}")
    if args.out:
        args.out.write_text(json.dumps(verdicts, indent=1))
    print(f"{len(verdicts) - len(bad)} of {len(verdicts)} stages pass" + (f"; failing: {bad}" if bad else ""))
    sys.exit(1 if bad or not verdicts else 0)


if __name__ == "__main__":
    main()
