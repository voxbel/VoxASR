"""Constructed inputs for the fp16 path's norms' kernel check: a copy of a
layer's fp32 references with a few rows' norm inputs rewritten and every other tensor as it was, for
layer16.py's checks and layer16_mutants.py to run like the real ones.

- eps rows: each norm's input at the row's first frame is +-sqrt(eps) by channel, a variance of eps;
- small rows: the same at sqrt(eps) / 10, a variance of eps / 100.

At ln_in16 and each res_ln16 place the norm's input is the residual alone, its branch zero, at every
frame. At conv_module16 it is the depthwise sum of GLU's first frame over a zero cache: GLU's gate is
zero, so its Sigmoid is 0.5, and its first frame scaled so the sum's variance comes out near the target.
A real layer's norms see variances far above eps, where a kernel's eps moves nothing past the bound.

    python -I tools/cuda/norm_rows.py --refs layers16/<L>/refs --params layers16/<L>/params32 \\
        --out rows/<L>/refs
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402
import layer16  # noqa: E402

D, KERNEL = layer16.D, layer16.KERNEL
# Each norm by the reference keys of its residual and branch (the branch zeroed); ln_in16 reads ref32_x8.
RESIDUALS = {"res_ln16_ff1": ("ref32_x8", "ref32_ff1_out"), "res_ln16_att": ("ref32_add", "ref32_att_out"),
             "res_ln16_conv": ("ref32_res2", "ref32_pw2_out"), "res_ln16_ff2": ("ref32_res3", "ref32_ff2_out")}
HALVED = {"res_ln16_ff1", "res_ln16_ff2"}


def put(a: np.ndarray, row: int, value) -> None:
    a[row] = np.asarray(value, np.float64).astype(a.dtype)


def construct(r: dict, p: dict, a: dict, eps_rows: list[int], small_rows: list[int]) -> tuple[dict, dict]:
    """The references with `eps_rows` and `small_rows` rewritten, and which rows each holds."""
    eps = set(a["eps"].values())
    if len(eps) != 1:
        raise SystemExit(f"the norms' eps differ ({sorted(eps)}): one construction cannot take each to its eps")
    eps = eps.pop()
    out = {k: np.array(v) for k, v in r.items()}
    T = out["ref32_x8"].shape[1]
    sign = np.where(np.arange(D) % 2 == 0, 1.0, -1.0)
    w_last = np.asarray(p["wdw"], np.float64)[:, KERNEL - 1]
    kappa = 1 / np.sqrt(np.mean(w_last ** 2))
    for rows, scale in ((eps_rows, 1.0), (small_rows, 0.1)):
        d = float(np.float16(np.sqrt(eps) * scale))
        x = np.broadcast_to(sign * d, (T, D))
        for row in rows:
            if np.asarray(out["conv_mask"])[row].any():
                raise SystemExit(f"row {row}: a frame is masked, where the conv module's GLU is the fill")
            for resid, branch in RESIDUALS.values():
                put(out[resid], row, x)
                put(out[branch], row, 0.0)
            # GLU's first frame: a * Sigmoid(0), its others and the conv cache zero.
            pw1 = np.zeros(out["ref32_pw1_out"].shape[1:])
            pw1[:D, 0] = 2 * sign * d * kappa
            put(out["ref32_pw1_out"], row, pw1)
            put(out["conv_cache"], row, 0.0)
    return out, {"eps": list(eps_rows), "small": list(small_rows)}


def input_variances(r: dict, p: dict, a: dict) -> dict[str, np.ndarray]:
    """Each norm's input variance at each row's first frame, as layer16.py's check reads the input."""
    f16, hd = layer16.f16, layer16.hd
    out = {"ln_in16": f16(r["ref32_x8"])[:, 0]}
    for place, (resid, branch) in RESIDUALS.items():
        o = f16(r[branch])
        if place == "res_ln16_conv":
            o = o.transpose(0, 2, 1)
        if place in HALVED:
            o = hd(o * 0.5)
        out[place] = hd(f16(r[resid]) + o)[:, 0]
    pw1 = f16(r["ref32_pw1_out"]).transpose(0, 2, 1)
    gate = pw1[..., :D] * hd(1 / (1 + np.exp(-pw1[..., D:])))
    glu = np.where(np.asarray(r["conv_mask"], bool)[:, :, None], a["conv_fill"], hd(gate))
    frames = np.concatenate([f16(r["conv_cache"]).transpose(0, 2, 1), glu], axis=1)
    w = np.asarray(p["wdw"], np.float64)
    out["conv_module16"] = hd((frames[:, :KERNEL, :] * w.T[None]).sum(1))
    return {k: v.var(-1) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=2, help="rows of each kind")
    a = ap.parse_args()
    r, rattrs = blob.load(a.refs)
    p32, attrs = blob.load(a.params)
    p, attrs = layer16.fp16_params(p32), layer16.fp16_attrs(attrs)
    free = [i for i in range(r["conv_mask"].shape[0]) if not np.asarray(r["conv_mask"])[i].any()]
    if len(free) < 2 * a.rows:
        raise SystemExit(f"{len(free)} rows with no masked frame, past {2 * a.rows} wanted")
    out, info = construct(r, p, attrs, free[:a.rows], free[a.rows:2 * a.rows])
    var = input_variances(out, p, attrs)
    eps = next(iter(attrs["eps"].values()))
    for place, v in var.items():
        print(f"{place}: input variance over eps, eps rows {[round(float(v[i]) / eps, 3) for i in info['eps']]}, "
              f"small rows {[round(float(v[i]) / eps, 4) for i in info['small']]}, the drawn rows' least "
              f"{float(np.delete(v, info['eps'] + info['small']).min()) / eps:.1f}")
    blob.save(a.out, out, {**rattrs, "norm_rows": info})
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
