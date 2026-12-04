"""Constructed inputs for the attention core's kernel
check: a copy of a layer's references with some rows' core inputs
(ref8_q, ref8_k) rewritten and every other tensor as it was, for
layer_trial.sh and layer_mutants.py to run like the real ones.

    python -I tools/cuda/core_ties.py --refs layers/0/refs --params layers/0/params --out ties/0/refs

- ac rows (an fp16 core): in each head, KEYS unmasked keys' K moved in a few
  channels so that Q+u . K lies on an fp16 midpoint, or a few fp32 ulps from
  one (OFFSETS), where an fp32 sum may round either way.
- bd rows (an fp16 core): the same for Q+v . P at the first unmasked key,
  through Q, since P is every row's.
- big rows (either core): Q+v along the sign of P's row at the first unmasked
  key, so that key's score is past 100 after the divide in every head, where
  exp without the softmax's max shift overflows.

The rows are the first with KEYS unmasked keys. Each construction is checked
through tools/core_ref.py's reading of the result, and the rows go in the
copy's attrs ("constructed") for core_trace.py to count apart.
"""

import argparse
import math
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402
from core_ref import DK, HEADS, core, fq, h  # noqa: E402

KEYS = 8
ROWS = {"ac": 8, "bd": 8, "big": 4}
# fp32 ulps from the midpoint, by key (ac) or by row (bd).
OFFSETS = [0, 1, -1, 2, -2, 4, -4, 8]
# The pair search: how far the stepped channel goes either way, and how many pairs a sum takes.
PAIR_STEPS = 1024
PAIRS = 3
# A moved channel's value stays within this.
LIMIT = 16.0
BIG = 150.0


def h16(x: float) -> float:
    return float(np.float16(x))


def ulp32(x: float) -> float:
    return float(np.spacing(np.float32(abs(x))))


def nearest_midpoint(x: float) -> float:
    """The fp16 midpoint nearest x."""
    a = np.float16(x)
    lo, hi = np.nextafter(a, np.float16(-np.inf)), np.nextafter(a, np.float16(np.inf))
    return min(((float(a) + float(lo)) / 2, (float(a) + float(hi)) / 2), key=lambda m: abs(x - m))


def midpoint_ulps(x: float) -> float:
    """How far x lies from its nearest fp16 midpoint, in fp32 ulps."""
    m = nearest_midpoint(x)
    return abs(x - m) / ulp32(m)


def steps(x: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """fp16 `x` moved `k` representable values (either way), and whether each stays finite and of x's sign."""
    bits = np.asarray(x, np.float16).view(np.uint16).astype(np.int32)
    moved = bits + k
    neg = bits >= 0x8000
    ok = np.where(neg, (moved >= 0x8000) & (moved <= 0xFBFF), (moved >= 0) & (moved <= 0x7BFF))
    return np.clip(moved, 0, 0xFFFF).astype(np.uint16).view(np.float16), ok


def land(target: float, coef: np.ndarray, var: np.ndarray, value, inverse) -> np.ndarray:
    """`var` (fp16) moved in a few channels so that sum(coef[c] * value(c, var[c])) lies as near `target`
    as fp16 lets it, each value within LIMIT. value(c, xs) and inverse(c, vs) take arrays; inverse(c, v)
    is about the var whose value is v. A coarse move of one channel, then pairs: one channel stepped up
    to PAIR_STEPS values either way, the other set to the nearest value that closes what is left."""
    var = np.array(var, np.float16)
    n = len(var)
    vals = np.array([float(value(c, var[c:c + 1])[0]) for c in range(n)])
    now = math.fsum(coef * vals)
    live = [c for c in range(n) if coef[c] != 0]
    near = np.arange(-4, 5)
    best = (abs(target - now), None, None)
    for c in live:
        rest = now - coef[c] * vals[c]
        x, ok = steps(np.full(near.shape, np.float16(inverse(c, (target - rest) / coef[c]))), near)
        v = value(c, x)
        miss = np.where(ok & (np.abs(v) <= LIMIT), np.abs(target - rest - coef[c] * v), np.inf)
        i = int(np.argmin(miss))
        if miss[i] < best[0]:
            best = (miss[i], c, x[i])
    if best[1] is not None:
        c = best[1]
        var[c] = best[2]
        vals[c] = float(value(c, var[c:c + 1])[0])
    ks = np.arange(-PAIR_STEPS, PAIR_STEPS + 1)
    for _ in range(PAIRS):
        now = math.fsum(coef * vals)
        r = target - now
        if r == 0:
            break
        grain = np.array([abs(coef[c]) * float(np.spacing(np.float16(vals[c]))) if coef[c] else np.inf
                          for c in range(n)])
        bs = [int(c) for c in np.argsort(grain)[:4]]
        as_ = [int(c) for c in np.argsort(-np.abs(coef))[:8] if c not in bs]
        best = (abs(r), None)
        for a in as_:
            xa, oka = steps(np.full(ks.shape, var[a]), ks)
            da = coef[a] * (value(a, xa) - vals[a])
            for b in bs:
                left = r - da
                xb0 = np.asarray(inverse(b, vals[b] + left / coef[b]), np.float64).astype(np.float16)
                for kb in (-1, 0, 1):
                    xb, okb = steps(xb0, np.full(ks.shape, kb))
                    vb = value(b, xb)
                    miss = np.abs(left - coef[b] * (vb - vals[b]))
                    miss = np.where(oka & okb & (np.abs(vb) <= LIMIT) & (np.abs(value(a, xa)) <= LIMIT), miss, np.inf)
                    i = int(np.argmin(miss))
                    if miss[i] < best[0]:
                        best = (miss[i], (a, xa[i], b, xb[i]))
        if best[1] is None:
            break
        a, xa, b, xb = best[1]
        var[a], var[b] = xa, xb
        vals[a], vals[b] = float(value(a, var[a:a + 1])[0]), float(value(b, var[b:b + 1])[0])
    return var


def construct(r: dict, p: dict, attrs: dict) -> tuple[dict, dict]:
    """The rewritten references and the rows each kind fills."""
    sc = attrs["scales"]
    q8 = "k" in sc
    q = np.array(r["ref8_q"], np.float16)          # [rows, T, D]
    k = np.array(r["ref8_k"], np.float16)          # [rows, FRAMES, D]
    pos = np.asarray(r["ref8_pos"], np.float16)[0]  # [rows of P, D]
    rows, T, _ = q.shape
    t = T - 1
    mask = np.asarray(r["mask"]).astype(bool)      # [rows, T, FRAMES]
    bu = np.asarray(p["bias_u"], np.float32).reshape(-1)
    bv = np.asarray(p["bias_v"], np.float32).reshape(-1)
    full = [row for row in range(rows) if (~mask[row, t]).sum() >= KEYS]
    kinds = ["big"] if q8 else ["ac", "bd", "big"]
    need = sum(ROWS[kind] for kind in kinds)
    if len(full) < need:
        raise SystemExit(f"{len(full)} rows with {KEYS} unmasked keys, not {need}")
    picked, at = {}, 0
    for kind in kinds:
        picked[kind] = full[at:at + ROWS[kind]]
        at += ROWS[kind]
    # Key j of query frame t reads P's row j + T - 1 - t (the graph's relative shift).
    prow = lambda j: j + T - 1 - t  # noqa: E731

    for row in picked.get("ac", []):
        keys = np.nonzero(~mask[row, t])[0][:KEYS]
        for hd in range(HEADS):
            c = slice(hd * DK, hd * DK + DK)
            qu = h(q[row, t, c].astype(np.float32) + bu[c]).astype(np.float64)
            for key, off in zip(keys, OFFSETS):
                now = math.fsum(qu * k[row, key, c].astype(np.float64))
                m = nearest_midpoint(now)
                k[row, key, c] = land(m + off * ulp32(m), qu, k[row, key, c],
                                      lambda _, x: np.asarray(x, np.float64), lambda _, v: v)

    for i, row in enumerate(picked.get("bd", [])):
        j = int(np.nonzero(~mask[row, t])[0][0])
        for hd in range(HEADS):
            c = slice(hd * DK, hd * DK + DK)
            pp = pos[prow(j), c].astype(np.float64)
            b = bv[c]
            qv = lambda ch, x: (np.asarray(x, np.float32) + b[ch]).astype(np.float16).astype(np.float64)  # noqa: E731
            now = math.fsum(pp * (q[row, t, c].astype(np.float32) + b).astype(np.float16).astype(np.float64))
            m = nearest_midpoint(now)
            q[row, t, c] = land(m + OFFSETS[i % len(OFFSETS)] * ulp32(m), pp, q[row, t, c], qv,
                                lambda ch, v: np.asarray(v, np.float64) - float(b[ch]))

    div = float(attrs["div"])
    for row in picked.get("big", []):
        j = int(np.nonzero(~mask[row, t])[0][0])
        for hd in range(HEADS):
            c = slice(hd * DK, hd * DK + DK)
            pp = pos[prow(j), c].astype(np.float32)
            if q8:
                pp = fq(pp, sc["p"])
            # Q+v of A along P's sign: bd is A x sum|P|, the score about (ac + bd) / div.
            a = BIG * 2 * div / max(float(np.abs(pp).sum()), 1e-3)
            if q8:
                a = min(a, 0.9 * 448 * sc["q_v"])
            q[row, t, c] = (np.sign(pp) * a - bv[c]).astype(np.float16)
    out = dict(r)
    out["ref8_q"], out["ref8_k"] = q, k
    return out, picked


def verify(r: dict, p: dict, attrs: dict, picked: dict) -> list[str]:
    """What the reading of the rewritten references shows of each construction; refuses a failed one."""
    st = {}
    core({key: r[key] for key in ("ref8_q", "ref8_k", "ref8_v", "ref8_pos", "mask")}, p, attrs, st)
    rows, T = r["ref8_q"].shape[:2]
    t = T - 1
    mask = np.asarray(r["mask"]).astype(bool)
    lines = []
    if picked.get("ac"):
        d = [midpoint_ulps(float(st["ac_exact"][row, hd, t, key]))
             for row in picked["ac"] for hd in range(HEADS) for key in np.nonzero(~mask[row, t])[0][:KEYS]]
        lines.append(f"ac: rows {picked['ac']}, {len(d)} sums, {sum(x < 0.5 for x in d)} on a midpoint (under "
                     f"half an fp32 ulp), the largest {max(d):.2f} fp32 ulps from one")
        if max(d) > max(abs(o) for o in OFFSETS) + 1:
            raise SystemExit(f"ac sums as far as {max(d):.2f} fp32 ulps from a midpoint")
    if picked.get("bd"):
        d = [midpoint_ulps(float(st["bd_exact"][row, hd, t, int(np.nonzero(~mask[row, t])[0][0]) + T - 1 - t]))
             for row in picked["bd"] for hd in range(HEADS)]
        lines.append(f"bd: rows {picked['bd']}, {len(d)} sums, {sum(x < 0.5 for x in d)} on a midpoint, the largest "
                     f"{max(d):.2f} fp32 ulps from one")
        if max(d) > max(abs(o) for o in OFFSETS) + 1:
            raise SystemExit(f"bd sums as far as {max(d):.2f} fp32 ulps from a midpoint")
    if picked.get("big"):
        top = [float(st["score"][row, hd, t][~mask[row, t]].max()) for row in picked["big"] for hd in range(HEADS)]
        lines.append(f"big: rows {picked['big']}, each head's largest score {min(top):.1f} to {max(top):.1f}")
        if min(top) <= 100 or not np.isfinite(max(top)):
            raise SystemExit(f"a big row's largest score is {min(top):.1f}, not past 100, or not finite")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r, rattrs = blob.load(a.refs)
    p, attrs = blob.load(a.params)
    out, picked = construct(r, p, attrs)
    for line in verify(out, p, attrs, picked):
        print(line)
    if a.out.exists():
        shutil.rmtree(a.out)
    blob.save(a.out, out, {**rattrs, "constructed": picked})
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
