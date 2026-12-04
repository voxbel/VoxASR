"""Mutants of the isolator stream's new kernels (kernels/isolator.cu, one line each): each must fail the records'
check (stream_compare.py) or the stream's rule against the package (stream.py compare), on one windowed item.
Only the source given to voxasr-cuda-check's --kernel changes; the tree's own kernels are not touched. With
HISTORY=fp8 the stream runs with the FP8 history, on an item made under the FP8 history variant, and the FP8 history's
mutants run (FP8_MUTANTS).

    BIN=<voxasr-cuda-check> CHECKPOINT=<file> PY=<the package's venv python> [HISTORY=fp8] \\
        python3 -I tools/isolator/stream_mutants.py <item dir> <out dir> [mutant name...]
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import items  # noqa: E402

SRC = HERE.parent.parent / "crates" / "backend-cuda" / "kernels" / "isolator.cu"
RECORD = "0,2,4,6,396,398,400,402,594,596,598,600,602,996,998,1000,1002"

# The frames' guards against samples before the first and from `total` on are not mutated: before the first
# sample the ring is still zeroed, and a frame is computed only once its window is complete, so in a stream neither
# guard changes a value.
MUTANTS = [
    ("frames a sample late", "const long s = S.first + (t / N_FFT) * HOP + t % N_FFT;",
     "const long s = S.first + 1 + (t / N_FFT) * HOP + t % N_FFT;"),
    ("encoder norm eps 1e-3", "const float inv = rsqrtf(block_sum(q, shared) / bd.count + 1e-5f);",
     "const float inv = rsqrtf(block_sum(q, shared) / bd.count + 1e-3f);"),
    ("encoder norm over the padding", "const float mean = block_sum(s, shared) / bd.count;",
     "const float mean = block_sum(s, shared) / ENC_IN;"),
    ("encoder without the band embedding", "x[l * per + t] = __fadd_rn(__fadd_rn(load(enc + src), band_emb[band * WIDTH + j]), look[j]);",
     "x[l * per + t] = __fadd_rn(load(enc + src), look[j]);"),
    ("encoder without the look-ahead embedding", "x[l * per + t] = __fadd_rn(__fadd_rn(load(enc + src), band_emb[band * WIDTH + j]), look[j]);",
     "x[l * per + t] = __fadd_rn(load(enc + src), band_emb[band * WIDTH + j]);"),
    ("encoder fills one lane", "  if (t >= per) return;\n  const int j = t % WIDTH, f = (t / WIDTH) % count",
     "  if (t >= per || l > 0) return;\n  const int j = t % WIDTH, f = (t / WIDTH) % count"),
    ("decoder without the scale", "v[i] = __fadd_rn(__fmul_rn(xp[j], scale1[j]), shift[j]);", "v[i] = __fadd_rn(xp[j], shift[j]);"),
    ("decoder without the shift", "v[i] = __fadd_rn(__fmul_rn(xp[j], scale1[j]), shift[j]);", "v[i] = __fmul_rn(xp[j], scale1[j]);"),
    ("decoder with band 0's affine", "o[j] = round_bf16(__fadd_rn(__fmul_rn(v[i] * inv, g[band * WIDTH + j]), b[band * WIDTH + j]));",
     "o[j] = round_bf16(__fadd_rn(__fmul_rn(v[i] * inv, g[j]), b[j]));"),
    ("gather a band late", "while (band + 1 < BANDS && bands[band + 1].first <= 2 * bin) ++band;",
     "while (band + 1 < BANDS && bands[band].first <= 2 * bin) ++band;"),
    ("blend weights swapped", "out[m * per + t] = __fadd_rn(__fmul_rn(a, __fsub_rn(1.f, w)), __fmul_rn(raw[B.second * per + t], w));",
     "out[m * per + t] = __fadd_rn(__fmul_rn(a, w), __fmul_rn(raw[B.second * per + t], __fsub_rn(1.f, w)));"),
    ("blend the first lane only", "out[m * per + t] = __fadd_rn(__fmul_rn(a, __fsub_rn(1.f, w)), __fmul_rn(raw[B.second * per + t], w));", "out[m * per + t] = a;"),
    ("correction mask not doubled", "const float mr = 2.f * tanhf(r[0]), mi = 2.f * tanhf(r[1]);",
     "const float mr = tanhf(r[0]), mi = tanhf(r[1]);"),
    ("correction residual unbounded", "const float norm = fmaxf(sqrtf(cr * cr + ci * ci), 1.f);",
     "const float norm = sqrtf(cr * cr + ci * ci);"),
    ("correction cross term's sign", "delta[2 * t + 1] = (sr * mi + si * mr) + ci / norm * mag;",
     "delta[2 * t + 1] = (sr * mi - si * mr) + ci / norm * mag;"),
    ("correction without the residual", "delta[2 * t] = (sr * mr - si * mi) + cr / norm * mag;",
     "delta[2 * t] = (sr * mr - si * mi);"),
    ("overlap-add a sample late", "const long p = (long)S.row * ring + ((S.first + q) & (ring - 1));",
     "const long p = (long)S.row * ring + ((S.first + q + 1) & (ring - 1));"),
    ("envelope unsquared", "env[p] += w2[n];", "env[p] += 1.f;"),
    ("release a sample early", "const long p = (long)S.row * oring + ((i + N_FFT / 2) & (oring - 1));",
     "const long p = (long)S.row * oring + ((i + N_FFT / 2 - 1) & (oring - 1));"),
    ("release leaves the ring", "  ola[p] = 0.f;\n  env[p] = 0.f;\n}", "}"),
    ("swap copies half the history", "  to[rh * to_slots * HEAD + e] = from[rh * from_slots * HEAD + e];",
     "  if (e < per / 2) to[rh * to_slots * HEAD + e] = from[rh * from_slots * HEAD + e];"),
]

# The FP8 history's swap copy (history_copy_fp8).
FP8_MUTANTS = [
    ("fp8 swap copies no scales", "  if (e % HEAD == 0) to_s[head * to_slots + e / HEAD] = from_s[head * from_slots + e / HEAD];\n", ""),
    ("fp8 swap copies half the codes", "  to[head * to_slots * HEAD + e] = from[head * from_slots * HEAD + e];",
     "  if (e < per / 2) to[head * to_slots * HEAD + e] = from[head * from_slots * HEAD + e];"),
]


def main() -> None:
    item, out = Path(sys.argv[1]), Path(sys.argv[2])
    only = sys.argv[3:]
    binary, checkpoint, py = os.environ["BIN"], os.environ["CHECKPOINT"], os.environ["PY"]
    src = SRC.read_text()
    out.mkdir(parents=True, exist_ok=True)
    survived, unbuilt = [], []
    fp8 = os.environ.get("HISTORY") == "fp8"
    meta = json.loads((item / "item.json").read_text())
    history = meta.get("history", "bf16")
    if history != ("fp8" if fp8 else "bf16"):
        raise SystemExit(f"a {history} item for the {'fp8' if fp8 else 'bf16'} mutants")
    for name, old, new in FP8_MUTANTS if fp8 else MUTANTS:
        if only and name not in only:
            continue
        if src.count(old) != 1:
            print(f"MISSING  {name}: {src.count(old)} matches", flush=True)
            survived.append(name)
            continue
        tag = name.replace(" ", "-").replace("'", "")
        cu, d = out / f"{tag}.cu", out / tag
        cu.write_text(src.replace(old, new))
        t = time.time()
        r = subprocess.run([binary, "isolator-stream", "--checkpoint", checkpoint, "--input", str(item / "input.f32"),
                            "--out", str(d), "--record", RECORD, "--kernel", str(cu), *items.ours_flags(meta)],
                           capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            # A mutant that does not compile tests nothing; one that fails at run time is caught.
            built = "Compile" not in r.stderr
            if not built:
                unbuilt.append(name)
            print(f"{'red' if built else 'UNBUILT':8} {name} ({time.time() - t:.0f} s): {r.stderr.strip()[-200:]}", flush=True)
            continue
        rc = subprocess.run([py, "-I", str(HERE / "stream_compare.py"), "--ours", str(d), "--input",
                             str(item / "input.f32"), "--checkpoint", checkpoint], capture_output=True, text=True,
                            timeout=3600)
        rs = subprocess.run([py, "-I", str(HERE / "stream.py"), "compare", "--item", str(item), "--ours", f"m={d}"],
                            capture_output=True, text=True, timeout=3600)
        rule = json.loads(rs.stdout.strip().splitlines()[-1])["m"] if rs.returncode == 0 else {}
        stages = rc.stdout.strip().splitlines()[-1] if rc.stdout.strip() else rc.stderr.strip()[-200:]
        # The whole item's ratio: the crossfade's frame-by-frame form is noisy unmutated (see the entry).
        whole = rule.get("ours_db", -1.0) >= rule.get("fp32_db", 0.0)
        caught = rc.returncode != 0 or not whole
        if not caught:
            survived.append(name)
        print(f"{'red' if caught else 'SURVIVED':8} {name} ({time.time() - t:.0f} s): {stages[:200]} | rule "
              f"{rule.get('ours_db', float('nan')):.2f} dB against {rule.get('fp32_db', float('nan')):.2f}", flush=True)
    print(f"survived: {survived or 'none'}; did not build: {unbuilt or 'none'}")
    sys.exit(1 if survived or unbuilt else 0)


if __name__ == "__main__":
    main()
