"""The faults that rule 2b must catch (the per-frame decoder bound, tools/isolator/stream.py), each injected into one
windowed run, against the package's bf16 decoder output: the factor by which each fault's worst frame passes the
bound, and the rules' other verdicts.

- (a) the crossfade's weights reversed (stream_mutants.py's "blend weights swapped");
- (b) the second lane started with its Mamba states zeroed, not copied from the main lane's (model.rs);
- (c) the copy at the swap one slot off: crossfade slot s to main slot s + 1 (history_copy);
- (d) the second lane's rotary positions counted from its first crossfade's start, 400 frames on, not from its own
  start: queries and keys alike (rope_write, the crossfade lane being the one with 200 slots);
- (d2) the same for the second lane's queries only, its keys at its own age.

The kernel faults run the given binary on a mutated isolator.cu; (b) builds a copy of the tree with model.rs
changed. Only the copies change.

    BIN=<voxasr-cuda-check> CHECKPOINT=<file> PY=<the package's venv python> FAULT_TARGET=<a cargo target dir> \\
        python3 -I tools/isolator/stream_faults.py <windowed item dir> <out dir> [fault...]
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import items  # noqa: E402

ROOT = HERE.parent.parent
CU = ROOT / "crates" / "backend-cuda" / "kernels" / "isolator.cu"
MODEL = Path("crates") / "backend-cuda" / "src" / "isolator" / "model.rs"

ROPE = "  const float cf = rope[2 * (pos * (HEAD / 2) + i)], sf = rope[2 * (pos * (HEAD / 2) + i) + 1];"
KERNEL = {
    "a": ("out[m * per + t] = __fadd_rn(__fmul_rn(a, __fsub_rn(1.f, w)), __fmul_rn(raw[B.second * per + t], w));",
          "out[m * per + t] = __fadd_rn(__fmul_rn(a, w), __fmul_rn(raw[B.second * per + t], __fsub_rn(1.f, w)));"),
    "c": ("  to[rh * to_slots * HEAD + e] = from[rh * from_slots * HEAD + e];",
          "  if (e + HEAD < per) to[rh * to_slots * HEAD + e + HEAD] = from[rh * from_slots * HEAD + e];"),
    "d": (ROPE, "  const int at = slots == 200 ? pos + 400 : pos;\n"
                "  const float cf = rope[2 * (at * (HEAD / 2) + i)], sf = rope[2 * (at * (HEAD / 2) + i) + 1];"),
    "d2": ("  qo[i] = round_bf16(q1 * cf - q2 * sf);\n  qo[i + HEAD / 2] = round_bf16(q1 * sf + q2 * cf);",
           "  double qs, qc;\n"
           "  sincos((double)(slots == 200 ? pos + 400 : pos) * pow(10000.0, -(double)i / (HEAD / 2)), &qs, &qc);\n"
           "  qo[i] = round_bf16(q1 * (float)qc - q2 * (float)qs);\n"
           "  qo[i + HEAD / 2] = round_bf16(q1 * (float)qs + q2 * (float)qc);"),
}
SOURCE = {
    "b": ("                Self::lane_copy(m, &mut self.tails[b], 2 * row, 2 * row + 1, TAIL)?;\n"
          "                Self::lane_copy(m, &mut self.states[b], 2 * row, 2 * row + 1, MSTATE)?;\n",
          "                let (t, st) = ((2 * row + 1) * TAIL, (2 * row + 1) * MSTATE);\n"
          "                m.dev.stream.memset_zeros(&mut self.tails[b].slice_mut(t..t + TAIL))?;\n"
          "                m.dev.stream.memset_zeros(&mut self.states[b].slice_mut(st..st + MSTATE))?;\n"),
}


def build_b(out: Path) -> Path:
    """A copy of the tree with (b) in model.rs, built; its binary."""
    src = out / "b-src"
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(ROOT, src, ignore=shutil.ignore_patterns("target", ".git"))
    f = src / MODEL
    text = f.read_text()
    old, new = SOURCE["b"]
    if text.count(old) != 1:
        raise SystemExit(f"(b)'s lines are in model.rs {text.count(old)} times")
    f.write_text(text.replace(old, new))
    target = Path(os.environ["FAULT_TARGET"])
    subprocess.run(["cargo", "build", "--release", "-p", "voxasr-backend-cuda", "--features", "gpu", "--bin",
                    "voxasr-cuda-check"], cwd=src, check=True, env={**os.environ, "CARGO_TARGET_DIR": str(target)},
                   capture_output=True)
    return target / "release" / "voxasr-cuda-check"


def main() -> None:
    item, out = Path(sys.argv[1]), Path(sys.argv[2])
    only = sys.argv[3:] or ["a", "b", "c", "d", "d2"]
    binary, checkpoint, py = os.environ["BIN"], os.environ["CHECKPOINT"], os.environ["PY"]
    out.mkdir(parents=True, exist_ok=True)
    cu = CU.read_text()
    passed = []
    for name in only:
        t = time.time()
        args = []
        run_bin = binary
        if name in KERNEL:
            old, new = KERNEL[name]
            if cu.count(old) != 1:
                raise SystemExit(f"({name})'s lines are in isolator.cu {cu.count(old)} times")
            k = out / f"{name}.cu"
            k.write_text(cu.replace(old, new))
            args = ["--kernel", str(k)]
        else:
            run_bin = str(build_b(out))
        d = out / name
        meta = json.loads((item / "item.json").read_text())
        subprocess.run([run_bin, "isolator-stream", "--checkpoint", checkpoint, "--input", str(item / "input.f32"),
                        "--out", str(d), "--keep-raw", *items.ours_flags(meta), *args], check=True, capture_output=True,
                       timeout=3600)
        r = subprocess.run([py, "-I", str(HERE / "stream.py"), "compare", "--item", str(item), "--ours", f"m={d}"],
                           check=True, capture_output=True, text=True, timeout=3600)
        m = json.loads(r.stdout.strip().splitlines()[-1])["m"]
        dec = m["decoder"]
        if dec["frame_pass"]:
            passed.append(name)
        print(json.dumps({"fault": name, "seconds": round(time.time() - t), "frame_pass": dec["frame_pass"],
                          "largest_over_bound": dec["largest_over_bound"], "largest": dec["largest"],
                          "largest_frame": dec["largest_frame"], "fp32_largest": dec["fp32_largest"],
                          "median_pass": dec["pass"], "ours_median": dec["ours_median"],
                          "output_db": m["ours_db"], "fp32_db": m["fp32_db"]}), flush=True)
    print(f"passing 2b: {passed or 'none'}")


if __name__ == "__main__":
    main()
