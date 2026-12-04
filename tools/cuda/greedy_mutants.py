"""crates/backend-cuda/kernels/greedy.cu's mutants through tools/cuda/greedy_trial.sh: each must fail it,
by a kernel falling short of the NumPy reading (`stages`) or by the step's
tokens or state breaking the criterion against the package's greedy graph. Each
mutant is one literal replacement, which must occur exactly once in
greedy.cu, so a mutant cannot silently not apply.

    python3 tools/cuda/greedy_mutants.py RUN [--only NAME]...

RUN's references are at lookahead R ($RIGHT, 1 if unset). A mutant the
lookahead's own shape makes the same kernel (EQUIVALENT) is not run there,
and says so. Each mutant's kernel and log go to RUN/greedy-mutants/. Exits
1 if any mutant passes.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent.parent / "crates/backend-cuda/kernels"
MUTANTS = {
    # enc_frames
    "enc_frames_swapped": ("enc[((size_t)r * ENC + e) * frames + t]", "enc[((size_t)r * ENC + e) * frames + (frames - 1 - t)]"),
    # enc_frames16
    "enc_frames16_swapped": ("__half2float(enc[((size_t)r * frames + t) * ENC + e])",
                             "__half2float(enc[((size_t)r * frames + (frames - 1 - t)) * ENC + e])"),
    "enc_frames16_reads_frame_major": ("enc[((size_t)r * frames + t) * ENC + e]", "enc[((size_t)t * rows + r) * ENC + e]"),
    "enc_frames16_writes_row_major": ("out[((size_t)t * rows + r) * ENC + e] = __half2float(",
                                      "out[((size_t)r * frames + t) * ENC + e] = __half2float("),
    # joint
    "joint_no_relu": ("z[i] = fmaxf(f[i] + p[i], 0.f);", "z[i] = f[i] + p[i];"),
    # decide
    "argmax_last_in_thread": ("if (l[v] > best) {", "if (l[v] >= best) {"),
    "argmax_last_across_threads": ("(b2 == vb[threadIdx.x] && a2 < va[threadIdx.x])",
                                   "(b2 == vb[threadIdx.x] && a2 > va[threadIdx.x])"),
    "blank_emits": ("const bool emit = active[r] && y != blank;", "const bool emit = active[r];"),
    "silent_rows_emit": ("const bool emit = active[r] && y != blank;", "const bool emit = y != blank;"),
    "active_not_carried": ("    active[r] = emit;\n", ""),
    "saturated_on_any_symbol": ("if (s == symbols - 1 && emit) saturated[r] = 1;", "if (emit) saturated[r] = 1;"),
    "saturated_never": ("    if (s == symbols - 1 && emit) saturated[r] = 1;\n", ""),
    "nan_row_past_embedding": ("  int arg = blank;", "  int arg = VOCAB;"),
    "embed_of_argmax": ("embed[(size_t)tok * H + i]", "embed[(size_t)y * H + i]"),
    "token_slot_shifted": ("tokens[((size_t)r * frames + t) * symbols + s] = tok;",
                           "tokens[((size_t)r * frames + t) * symbols + (s + 1) % symbols] = tok;"),
    # lstm_cell
    "gate_i_from_f": ("const float ig = sigmoid(gr[j] + b[j]);", "const float ig = sigmoid(gr[2 * H + j] + b[2 * H + j]);"),
    "gate_o_from_c": ("const float og = sigmoid(gr[H + j] + b[H + j]);", "const float og = sigmoid(gr[3 * H + j] + b[3 * H + j]);"),
    "candidate_sigmoid": ("const float cc = tanhf(", "const float cc = sigmoid("),
    "candidate_no_bias": ("tanhf(gr[3 * H + j] + b[3 * H + j])", "tanhf(gr[3 * H + j])"),
    "cell_forgets_all": ("const float cn = fg * c[i] + ig * cc;", "const float cn = ig * cc;"),
    "silent_rows_step": ("if (emitted[r]) {", "if (true) {"),
    "c_not_kept": ("    c[i] = cn;\n", ""),
    "g_not_kept": ("    if (g) g[i] = hn;\n", ""),
    # frame_start
    "frame_not_reset": ("if (i < rows) active[i] = 1;", "if (i < rows) active[i] = active[i];"),
}

# Mutants that are the same kernel at a lookahead, by its right context R: at
# R=0 a step has one frame, t is 0 and frames 1, so a frame reversed or
# frame-major is the same index.
EQUIVALENT = {
    "enc_frames_swapped": {0},
    "enc_frames16_swapped": {0},
    "enc_frames16_reads_frame_major": {0},
    "enc_frames16_writes_row_major": {0},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--only", action="append", choices=sorted(MUTANTS))
    a = ap.parse_args()
    run = a.run
    mutants = {k: v for k, v in MUTANTS.items() if not a.only or k in a.only}
    right = int(os.environ.get("RIGHT", "1"))
    for name in [n for n in mutants if right in EQUIVALENT.get(n, ())]:
        print(f"{name}: the same kernel at R={right}; not run", flush=True)
        del mutants[name]
    src = (KERNELS / "greedy.cu").read_text()
    out = run / "greedy-mutants"
    out.mkdir(exist_ok=True)
    survived = []
    for name, (old, new) in mutants.items():
        if src.count(old) != 1:
            raise SystemExit(f"{name}: {src.count(old)} occurrences of its text in greedy.cu, not 1")
        path = out / f"{name}.cu"
        path.write_text(src.replace(old, new))
        log = out / f"{name}.log"
        with log.open("w") as f:
            rc = subprocess.run([str(HERE / "greedy_trial.sh"), str(run), str(path)], stdout=f,
                                stderr=subprocess.STDOUT, timeout=1200).returncode
        failed = [line.strip() for line in log.read_text().splitlines()
                  if "NOT" in line or "failed" in line or "broken" in line or "Error" in line]
        if rc == 0:
            survived.append(name)
        print(f"{name}: {'SURVIVED' if rc == 0 else 'killed'}; {failed[:3]}", flush=True)
    print(f"{len(mutants) - len(survived)} of {len(mutants)} killed; survived: {survived}")
    sys.exit(1 if survived else 0)


if __name__ == "__main__":
    main()
