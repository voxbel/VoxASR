"""Calibration's instrument against the kernel tests' readings: the
readings `voxasr-cuda-check layer16-readings` writes of
member 0's roles (`calib`: ROLES16, then the attention input's largest on
each new frame), on the references' inputs, held to:

- each role a stage stores: the largest magnitude of that stored output, bit
  for bit; `ff1_half` and `ff2_half` half of the references' product outputs
  as the stages read them, and `att_out` the references' own;
- each new frame's: the largest of that frame of the stored attention input;
- the core's: core_ref.py's float64 reading on the same fp16 inputs, `q_u`,
  `q_v`, `k` and `v` bit for bit, `ac` and `prob` within one fp16 step (the
  kernel sums in fp32), over the slots the core does not mask;
- `p`, which no audio moves: the references' position product over every
  row the graph takes, within 1%, as ours is the fp16 file's product of it.

    python -I tools/cuda/calib_check.py --refs refs16/ --params params32/ --got readings16/
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402
from core_ref import DK, HEADS, core, h  # noqa: E402
from layer16 import f16, fp16_attrs, fp16_params  # noqa: E402

# Each role a stage stores, by the key it stores it under.
STORED = {
    "ff1_in": "ff1_in", "ff1_act": "ff1_act", "res1": "add", "att_in": "att_in", "ctx": "att_ctx",
    "res2": "res2", "pw1_in": "pw1_in", "pw2_in": "pw2_in", "res3": "res3", "ff2_in": "ff2_in",
    "ff2_act": "ff2_act", "out": "out",
}
# The roles on the products' outputs, which the stages take from the references, and their factor.
FROM_REFS = {"ff1_half": ("ref32_ff1_out", 0.5), "ff2_half": ("ref32_ff2_out", 0.5), "att_out": ("ref32_att_out", 1.0)}


def largest(x) -> np.float32:
    return np.float32(np.abs(np.asarray(x, np.float64)).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--got", type=Path, required=True)
    a = ap.parse_args()
    r, _ = blob.load(a.refs)
    p32, attrs = blob.load(a.params)
    got, gattrs = blob.load(a.got)
    roles = list(gattrs["roles"])
    calib = np.asarray(got["calib"], np.float32)
    read = {role: calib[i] for i, role in enumerate(roles)}
    bad = []

    def held(role: str, want, step: bool) -> None:
        g, w = np.float32(read[role]), np.float32(want)
        ok = g == w if not step else abs(float(g) - float(w)) <= float(np.spacing(np.float16(w)))
        print(f"{role}: read {g:.6g}, reference {w:.6g}" + ("" if ok else "  DIFFERS"))
        if not ok:
            bad.append(role)

    for role, key in STORED.items():
        held(role, largest(got[key][0]), False)
    for role, (key, factor) in FROM_REFS.items():
        held(role, np.float32(factor) * largest(f16(r[key])[0]), False)
    att = np.asarray(got["att_in"][0], np.float64)
    for j in range(att.shape[0]):
        g, w = calib[len(roles) + j], largest(att[j])
        if g != w:
            print(f"att_in frame {j}: read {g:.6g}, reference {w:.6g}  DIFFERS")
            bad.append(f"att_in frame {j}")
    p, at = fp16_params(p32), fp16_attrs(attrs)
    core_in = {f"ref8_{k}": f16(r[f"ref32_{k}"]).astype(np.float32) for k in ("q", "k", "v", "pos")}
    core_in["mask"] = r["mask"]
    stages = {}
    _, prob = core(core_in, p, at, stages)
    masked = np.asarray(r["mask"][0], bool)
    valid = ~masked[0]
    T = masked.shape[0]
    q = core_in["ref8_q"][0].reshape(T, HEADS, DK)
    held("q_u", largest(h(q + p["bias_u"])), False)
    held("q_v", largest(h(q + p["bias_v"])), False)
    held("k", largest(core_in["ref8_k"][0][valid]), False)
    held("v", largest(core_in["ref8_v"][0][valid]), False)
    held("ac", largest(np.asarray(stages["ac"][0])[:, ~masked]), True)
    held("prob", largest(prob[0]), True)
    g, w = float(got["calib_p"][0]), float(largest(f16(r["ref32_pos"])))
    ok = abs(g - w) <= 0.01 * w
    print(f"p: read {g:.6g}, reference {w:.6g}" + ("" if ok else "  DIFFERS"))
    if not ok:
        bad.append("p")
    print("calibration's readings: " + (f"failed: {bad}" if bad else f"all {len(roles) + 1} roles held"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
