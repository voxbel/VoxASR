"""attn_core8's internal values against tools/core_ref.py's: the scores it
takes into the softmax and the probabilities after their quantiser, for the
core alone on ref8's projections (layer-stages). For each element of the
context more than one FP8 step from the NumPy reading's, whether its row,
head and frame hold a probability (or score) that differs: a difference
downstream of a flip of the core's own quantisers, or one with none.

    python3 tools/cuda/core_trace.py make crates/backend-cuda/kernels/layer.cu OUT.cu
    VOXASR_TRACE_CORE=1 voxasr-cuda-check layer-stages ... --kernel OUT.cu --out STAGES
    python3 -I tools/cuda/core_trace.py check --refs refs/ --params params/ --got STAGES

`make` writes a copy of layer.cu whose attention cores take a last argument,
`trace` (SLOTS, the regions below), fp32: each score, each probability, the
two fp32 dot products the score sums, the softmax's fp32 quotient, each
query's Q+u and Q+v, and each context element's fp32 sum. The host passes it
when VOXASR_TRACE_CORE is set.
"""

import sys
from pathlib import Path

# The trace's regions: [row][head][T][FRAMES][5] (the score, the probability after its quantiser or as
# fp16, ac and bd as the fp32 sums, the softmax's fp32 e / sum), [row][head][T][DK][2] (Q+u and Q+v),
# [row][T][D] (the context's fp32 sum).
SLOTS = 5
EDITS = [
    ("      const int *head, const int *rows, unsigned long long stride, unsigned char *ctx, Scales s\n",
     "      const int *head, const int *rows, unsigned long long stride, unsigned char *ctx, Scales s, float *trace\n"),
    ("#define CORE_ARGS q, fq_, kring, vring, p8, bias_u, bias_v, mask, head, rows, stride, ctx, s\n",
     "#define CORE_ARGS q, fq_, kring, vring, p8, bias_u, bias_v, mask, head, rows, stride, ctx, s, trace\n"),
    ("      qv[t][d0 + i] = Q8 ? fq(h(qq + bias_v[c0 + i]), s.q_v, iqv) : h(qq + bias_v[c0 + i]);\n",
     "      qv[t][d0 + i] = Q8 ? fq(h(qq + bias_v[c0 + i]), s.q_v, iqv) : h(qq + bias_v[c0 + i]);\n"
     "      trace[(size_t)gridDim.y * HEADS * T * FRAMES * 5 + ((((size_t)r * HEADS + hd) * T + t) * DK + d0 + i) * 2]"
     " = qu[t][d0 + i];\n"
     "      trace[(size_t)gridDim.y * HEADS * T * FRAMES * 5 + ((((size_t)r * HEADS + hd) * T + t) * DK + d0 + i) * 2 + 1]"
     " = qv[t][d0 + i];\n"),
    ("        score[t][pos] = mask[((size_t)r * T + t) * FRAMES + pos] ? s.fill : sc;\n",
     "        score[t][pos] = mask[((size_t)r * T + t) * FRAMES + pos] ? s.fill : sc;\n"
     "        trace[((((size_t)r * HEADS + hd) * T + t) * FRAMES + pos) * 5] = score[t][pos];\n"
     "        trace[((((size_t)r * HEADS + hd) * T + t) * FRAMES + pos) * 5 + 2] = ac[g];\n"
     "        trace[((((size_t)r * HEADS + hd) * T + t) * FRAMES + pos) * 5 + 3] = bd[g];\n"),
    ("        score[t][j] = Q8 ? fq(pr, s.prob, ip) : pr;\n",
     "        score[t][j] = Q8 ? fq(pr, s.prob, ip) : pr;\n"
     "        trace[((((size_t)r * HEADS + hd) * T + t) * FRAMES + j) * 5 + 1] = score[t][j];\n"
     "        trace[((((size_t)r * HEADS + hd) * T + t) * FRAMES + j) * 5 + 4] = e[i] / sum;\n"),
    ("    ctx[((size_t)r * T + t) * D + hd * DK + d] = q8(h(c), s.ctx, ic);\n",
     "    ctx[((size_t)r * T + t) * D + hd * DK + d] = q8(h(c), s.ctx, ic);\n"
     "    trace[(size_t)gridDim.y * HEADS * T * (FRAMES * 5 + DK * 2) + ((size_t)r * T + t) * D + hd * DK + d] = c;\n"),
]


def make(src: Path, out: Path) -> None:
    s = src.read_text()
    for old, new in EDITS:
        if s.count(old) != 1:
            raise SystemExit(f"{src}: {s.count(old)} occurrences of {old.strip()!r}, not 1")
        s = s.replace(old, new)
    out.write_text(s)
    print(f"wrote {out}")


# The kernel check's rule for the core's flips: each flip of the core's own quantisers either within 1/16 of a
# step of the reading's rounding boundary, or downstream of an fp16 rounding (the score's ac or bd) whose
# exact sum lies within the fp32 sum's own error bound, TERMS x 2^-24 x sum|terms|, of the fp16 midpoint,
# which an fp32 sum cannot resolve; and at most 0.01% of the core's output elements a layer.
NEAR = 1 / 16
SHARE = 1e-4
# The products a score's ac or bd sums: one head's channels.
TERMS = 128


def boundary_steps(x):
    """How far x (in a quantiser's units) is from the nearest e4m3 rounding boundary, in e4m3 steps."""
    import numpy as np

    a = np.abs(np.asarray(x, np.float64))
    e = np.floor(np.log2(np.maximum(a, 2.0 ** -40)))
    step = np.where(a >= 2.0 ** -6, 2.0 ** (e - 3), 2.0 ** -9)
    r = a / step
    return np.abs(r - np.floor(r) - 0.5)


def unplaced_by_site(bad: list[str]) -> str:
    """The checks' unplaced roundings counted by site, in the order first met, each with its largest distance
    from the fp16 midpoint as a multiple of its bound where the line gives both."""
    import re

    sites: dict[str, list[float]] = {}
    for b in bad:
        site = b.split(" at (")[0] if " at (" in b else b.split(":")[0]
        m = re.search(r"([\d.]+) ulps from the fp16 midpoint, bound ([\d.]+)", b)
        sites.setdefault(site, []).append(float(m[1]) / float(m[2]) if m and float(m[2]) > 0 else float("nan"))
    if not sites:
        return "none"
    out = []
    for site, ratios in sites.items():
        known = [r for r in ratios if r == r]
        out.append(f"{site} {len(ratios)}" + (f" (largest {max(known):.3f} of its bound)" if known else ""))
    return "; ".join(out)


def fp16_tie(exact, got32, abs_sum, n: int | None = None) -> tuple[bool, float, float]:
    """Whether the kernel's fp16 rounding of its fp32 value is the exact value's, or differs from it with
    the exact value within the fp32 computation's error bound (n x 2^-24 x `abs_sum`: for a sum, its
    terms' magnitudes summed; n is TERMS unless given) of the fp16 midpoint between them; and that distance
    and bound, in fp32 ulps of the value."""
    import numpy as np

    a, b = np.float16(np.float64(exact)), np.float16(got32)
    if a == b:
        return True, 0.0, 0.0
    ulp = float(np.spacing(np.float32(abs(exact))))
    dist = abs(float(exact) - (np.float64(a) + np.float64(b)) / 2)
    bound = (TERMS if n is None else n) * 2.0 ** -24 * float(abs_sum)
    return dist <= bound, dist / ulp, bound / ulp


# The softmax's fp32 quotient e / sum against the exact one, relative, in units of 2^-24: expf within 2
# fp32 ulps (CUDA's documented bound without fast math), 4 units, in the numerator's e and again in the
# sum's; the sum's FRAMES - 1 additions; the division's 1. Its n is FRAMES + EXP_EXTRA.
EXP_EXTRA = 8


def check16(r: dict, rattrs: dict, p: dict, a: dict, got: dict) -> None:
    """The fp16 core (80 ms): every fp32-to-fp16 rounding of the kernel's that differs from the reading's
    (ac, bd, the probability, the context's sum) is an fp16 tie, the exact value within its fp32 bound of
    the fp16 midpoint. A score is fp16 arithmetic on its ac and bd, so it differs only where they do; a
    probability or context element downstream of a differing score or probability is placed by it."""
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from core_ref import DK, core

    st = {}
    ctx, _ = core({k: r[k] for k in ("ref8_q", "ref8_k", "ref8_v", "ref8_pos", "mask")}, p, a, st)
    tr = got["core_trace"]
    rows, heads, T, F = tr.shape[:4]
    mask = np.broadcast_to(r["mask"].astype(bool)[:, None], tr.shape[:4])
    shift = lambda full: np.stack([full[:, :, t, T - 1 - t:T - 1 - t + F] for t in range(T)], axis=2)  # noqa: E731
    sites = {s: [] for s in ("ac", "bd", "score", "probability", "context")}
    bad = []

    def place(site, exact, k32, abs_sum, n, where):
        """Each element of `where`: a tie, or a failure named by site and index."""
        for idx in np.argwhere(where):
            i = tuple(int(v) for v in idx)
            ok, d, b = fp16_tie(exact[i], k32[i], abs_sum[i], n)
            if ok:
                sites[site].append((d, b, i[0]))
            else:
                bad.append(f"{site} at {i}: exact {float(exact[i]):.9g}, {d:.1f} ulps from the fp16 midpoint, "
                           f"bound {b:.1f}")

    moved = {}
    for site, exact, k32, abs_sum in (("ac", st["ac_exact"], tr[..., 2], st["ac_abs"]),
                                      ("bd", shift(st["bd_exact"]), tr[..., 3], shift(st["bd_abs"]))):
        moved[site] = (exact.astype(np.float16) != k32.astype(np.float16)) & ~mask
        place(site, exact, k32, abs_sum, TERMS, moved[site])
    scores = (tr[..., 0] != np.asarray(st["score"], np.float32)) & ~mask
    upstream = moved["ac"] | moved["bd"]
    sites["score"] = [(0.0, 0.0, int(i[0])) for i in np.argwhere(scores & upstream)]
    for idx in np.argwhere(scores & ~upstream):
        bad.append(f"score at {tuple(int(v) for v in idx)} differs with its ac and bd equal")
    # Probabilities in a slice whose scores all equal: the softmax's own rounding.
    clean = ~scores.any(axis=-1, keepdims=True)
    pexact = st["softmax_exact"]
    probs = (tr[..., 1] != np.asarray(st["softmax"], np.float32)) & ~mask
    place("probability", pexact, tr[..., 4], pexact, F + EXP_EXTRA, probs & clean)
    # Context sums of a head and frame whose scores and probabilities all equal.
    sums = got["core_ctx"].reshape(rows, T, heads, DK)
    exact = st["ctx_exact"]
    still = (clean & ~probs.any(axis=-1, keepdims=True))[..., 0].transpose(0, 2, 1)[..., None]  # [rows, T, heads, 1]
    ctxs = exact.astype(np.float16) != sums.astype(np.float16)
    place("context", exact, sums, st["ctx_abs"], F, ctxs & still)
    # The output: each element that differs is downstream of a placed difference in its head and frame.
    out = got["att_ctx"].astype(np.float16).reshape(rows, T, heads, DK) != ctx.reshape(rows, T, heads, DK)
    slices = (scores.any(axis=-1) | probs.any(axis=-1)).transpose(0, 2, 1)[..., None]
    for idx in np.argwhere(out & ~slices & ~ctxs):
        bad.append(f"context element at {tuple(int(v) for v in idx)} differs with no rounding moved upstream")

    def by_site(keep: set) -> str:
        lines = []
        for site, ties in sites.items():
            ties = [x for x in ties if x[2] in keep]
            if site == "score":
                lines.append(f"score {len(ties)} (each downstream of its ac or bd)")
                continue
            if not ties:
                lines.append(f"{site} 0")
                continue
            # Near zero a sum's own ulps are small against its terms': the share of the bound says more.
            far = max(ties)
            near = max(ties, key=lambda x: x[0] / x[1])
            lines.append(f"{site} {len(ties)} (largest {far[0]:.1f} ulps against {far[1]:.1f}; nearest its bound "
                         f"{near[0] / near[1]:.4f} of it, {near[0]:.1f} ulps against {near[1]:.1f})")
        return "; ".join(lines)

    # tools/cuda/core_ties.py's rows, counted apart from the real ones.
    made = {kind: set(rs) for kind, rs in rattrs.get("constructed", {}).items()}
    real = set(range(rows)) - set().union(*made.values())
    layer = int(rattrs.get("layer", 0))
    keep = np.isin(np.arange(rows), sorted(real))
    print(f"layer {layer}, fp16 core: {int(out[keep].sum())} of {int(out[keep].size)} context elements differ; "
          f"fp16 ties placed by site: {by_site(real)}" + (f" (the {len(real)} rows not constructed)" if made else ""))
    for kind, rs in made.items():
        keep = np.isin(np.arange(rows), sorted(rs))
        print(f"layer {layer}, fp16 core, constructed {kind} rows {sorted(rs)}: {int(out[keep].sum())} of "
              f"{int(out[keep].size)} context elements differ; fp16 ties placed by site: {by_site(rs)}")
    for b in bad[:20]:
        print(f"NOT placed: {b}")
    if bad:
        print(f"NOT placed by site: {unplaced_by_site(bad)}")
    print("fp16 core's roundings: " + (f"failed: {len(bad)} not placed" if bad else "each an fp16 tie within its bound"))
    sys.exit(1 if bad else 0)


def check(refs: Path, params: Path, got_dir: Path) -> None:
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import blob
    from core_ref import core
    from layer_ref import code_steps

    r, rattrs = blob.load(refs)
    p, a = blob.load(params)
    got, _ = blob.load(got_dir)
    if "k" not in a["scales"]:
        return check16(r, rattrs, p, a, got)
    stages = {}
    ctx, prob = core({k: r[k] for k in ("ref8_q", "ref8_k", "ref8_v", "ref8_pos", "mask")}, p, a, stages)
    trace = got["core_trace"]  # [rows, heads, T, FRAMES, SLOTS]
    sc = a["scales"]
    mask = np.broadcast_to(r["mask"].astype(bool)[:, None], trace.shape[:4])
    ac_k = trace[..., 2].astype(np.float16).astype(np.float64)
    ac_n = np.asarray(stages["ac"], np.float64)
    ac_flip = (code_steps(ac_k, ac_n, sc["ac"]) > 0) & ~mask
    prob_flip = code_steps(trace[..., 1], prob.astype(np.float32), sc["prob"]) > 0
    flips = [("ac", ac_flip, ac_n / sc["ac"]), ("prob", prob_flip, np.asarray(stages["softmax"], np.float64) / sc["prob"])]
    elements = got["att_ctx"].size
    bad, count = [], 0
    T, F = trace.shape[2:4]
    shift = lambda full: np.stack([full[:, :, t, T - 1 - t:T - 1 - t + F] for t in range(T)], axis=2)  # noqa: E731
    bd_exact, bd_abs = shift(stages["bd_exact"]), shift(stages["bd_abs"])
    placed, ties = 0, []  # the flips the bound placed, and each of their ties: (distance, bound), fp32 ulps
    for name, where, x in flips:
        d = boundary_steps(x[where])
        count += int(where.sum())
        unexplained = 0
        for i, (idx, dist) in enumerate(zip(np.argwhere(where), d)):
            why = f"{dist:.4f} of a step from a rounding boundary"
            if dist > NEAR:
                # (ii): every score of the slice that differs, differs through an fp16 tie in ac or bd.
                rw, hd, t = (int(v) for v in idx[:3])
                keys = np.nonzero((trace[rw, hd, t, :, 0] != np.asarray(stages["score"], np.float32)[rw, hd, t])
                                  & ~mask[rw, hd, t])[0]
                def tied(j):
                    terms = [(stages["ac_exact"][rw, hd, t, j], trace[rw, hd, t, j, 2], stages["ac_abs"][rw, hd, t, j]),
                             (bd_exact[rw, hd, t, j], trace[rw, hd, t, j, 3], bd_abs[rw, hd, t, j])]
                    moved = [fp16_tie(e, k, s) for e, k, s in terms if np.float16(np.float64(e)) != np.float16(k)]
                    return bool(moved) and all(ok for ok, _, _ in moved), [(d, b) for _, d, b in moved]

                found = [tied(j) for j in keys]
                spans = [s for _, ss in found for s in ss]
                if len(keys) and all(ok for ok, _ in found):
                    placed += 1
                    ties.extend(spans)
                    why += (f"; downstream of fp16 ties at keys {keys.tolist()}, each exact sum within its fp32 "
                            f"bound of the midpoint (ulps, distance/bound: "
                            f"{', '.join(f'{d:.1f}/{b:.1f}' for d, b in spans)})")
                else:
                    unexplained += 1
                    why += (f"; NOT traced to an fp16 tie within its fp32 bound (differing scores at keys "
                            f"{keys.tolist()}; ulps, distance/bound: {', '.join(f'{d:.1f}/{b:.1f}' for d, b in spans)})")
            if i < 20 or dist > NEAR:
                print(f"{name} flip at (row, head, frame, key) {tuple(int(v) for v in idx)}: the reading's input "
                      f"{float(x[tuple(idx)]):.6g}, {why}")
        if unexplained:
            bad.append(f"{unexplained} {name} flips neither within {NEAR} of a step nor downstream of an fp16 tie")
    far = code_steps(got["att_ctx"], ctx, sc["ctx"]) > 1
    worst = max(ties, default=None)
    bound = (f"{placed} flips placed as fp16 ties within their fp32 bound, the largest distance {worst[0]:.1f} ulps "
             f"against a bound of {worst[1]:.1f}" if worst else "no flip placed as an fp16 tie")
    print(f"layer {int(rattrs.get('layer', 0))}: {count} internal flips (ac {int(ac_flip.sum())}, prob {int(prob_flip.sum())}) "
          f"against at most {SHARE * elements:.0f}; {int(far.sum())} context elements more than one step off; {bound}")
    if count > SHARE * elements:
        bad.append(f"{count} flips, more than {SHARE:.2%} of {elements}")
    print("internal flips: " + ("failed: " + "; ".join(bad) if bad else "each near a boundary or an fp16 tie, and few enough"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--refs", type=Path, required=True)
        ap.add_argument("--params", type=Path, required=True)
        ap.add_argument("--got", type=Path, required=True)
        a = ap.parse_args()
        check(a.refs, a.params, a.got)
