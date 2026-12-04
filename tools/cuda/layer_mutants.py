"""crates/backend-cuda/kernels/layer.cu's mutants through tools/cuda/layer_trial.sh: each must fail it,
by a kernel falling below the NumPy reading (1b) or by the step's check
(1a, 1c). Each mutant is one literal replacement, which must occur exactly
once in layer.cu, so a mutant cannot silently not apply.

    RIGHT=R python3 tools/cuda/layer_mutants.py RUN [--only NAME]

RUN's references are at lookahead R (layer_trial.sh's $RIGHT, 1 if unset).
A mutant the lookahead's own shape makes the same kernel (EQUIVALENT) is
not run there, and says so. Each mutant's kernel and log go to
RUN/layer-mutants/. Exits 1 if any mutant passes. --only runs one: the
quantiser's mutants on layer 13 as well, whose Q+v scale (63/2048) puts real
values on exact ties.
"""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent.parent / "crates/backend-cuda/kernels"
MUTANTS = {
    # ln_in
    "ln_in_no_input_quant": ("v[i] = fq(__half2float(x[at + i]), s_in, iin);", "v[i] = __half2float(x[at + i]);"),
    "norm_no_bias": ("y[i] = h((x[i] - mean) * inv * g[c0 + i] + b[c0 + i]);", "y[i] = h((x[i] - mean) * inv * g[c0 + i]);"),
    "norm_no_mean": ("q += (x[i] - mean) * (x[i] - mean);", "q += x[i] * x[i];"),
    # swish_q
    "swish_times_scale": ("q[i] = q8(swish_h(h(__half2float(v[i]) * f[c0 + i])), s, inv);",
                          "q[i] = q8(swish_h(h(__half2float(v[i]) * f[c0 + i])), inv, s);"),
    "swish_is_sigmoid": ("__device__ __forceinline__ float swish_h(float v) { return h(v * sigmoid_h(v)); }",
                         "__device__ __forceinline__ float swish_h(float v) { return sigmoid_h(v); }"),
    # res_ln
    "ff_half_unquantised": ("if (P == FF1 || P == FF2) o = fq(h(o * 0.5f), s_branch, ib);",
                            "if (P == FF1 || P == FF2) o = h(o * 0.5f);"),
    "ff_no_half": ("if (P == FF1 || P == FF2) o = fq(h(o * 0.5f), s_branch, ib);",
                   "if (P == FF1 || P == FF2) o = fq(o, s_branch, ib);"),
    "att_out_unquantised": ("if (P == ATT) o = fq(o, s_branch, ib);", ""),
    "ff1_sum_quantised": ("sum_out[at + i] = __float2half_rn(sum);",
                          "sum_out[at + i] = __float2half_rn(fq(sum, s_sum, isum));"),
    "ff1_norm_of_raw_sum": ("      x[i] = fq(sum, s_sum, isum);\n    } else if (P == FF2) {",
                            "      x[i] = sum;\n    } else if (P == FF2) {"),
    "sum_written_raw": ("sum_out[at + i] = __float2half_rn(x[i]);", "sum_out[at + i] = __float2half_rn(sum);"),
    "ff2_norm_of_quantised": ("x[i] = sum;\n    } else {", "x[i] = fq(sum, 25.734375f, 1.f / 25.734375f);\n    } else {"),
    # kv_write
    "kv_slot_off_by_one": ("const int slot = (head[r] + p0 + i) % FRAMES;", "const int slot = (head[r] + p0 + i + 1) % FRAMES;"),
    "kv_k_at_v_scale": ("const float ik = 1.f / sk, iv = 1.f / sv;", "const float ik = 1.f / sv, iv = 1.f / sv;"),
    # attn_core8
    "core_k_at_v_scale": ("L::get(kr[i], s.k, k);", "L::get(kr[i], s.v, k);"),
    "core_no_mask": ("score[t][pos] = mask[((size_t)r * T + t) * FRAMES + pos] ? s.fill : sc;", "score[t][pos] = sc;"),
    "core_per_warp_truncated": ("#define PER_WARP ((FRAMES + 3) / 4)", "#define PER_WARP (FRAMES / 4)"),
    "core_last_warp_unguarded": ("const int n = min(PER_WARP, FRAMES - s0);", "const int n = PER_WARP;"),
    "core_short_run_unchecked": ("#define SHORT (FRAMES % 4 != 0)", "#define SHORT 0"),
    "core_two_query_frames": ("for (int t0 = 0; t0 < T; t0 += 2) {", "for (int t0 = 0; t0 < T && t0 < 2; t0 += 2) {"),
    "core_shift_of_two_frames": ("(pos + T - 1 - t) * DK", "(pos + 1 - t) * DK"),
    "core_table_rows_of_two_frames": ("pt = p8 + (size_t)hd * (FRAMES + T - 1) * DK * E;",
                                      "pt = p8 + (size_t)hd * (FRAMES + 1) * DK * E;"),
    "core_without_position_term": ("const float sc = h(h(a + h(bd[g])) / s.div);", "const float sc = h(h(a) / s.div);"),
    "core_softmax_without_max_shift": ("e[i] = lane + 32 * i < FRAMES ? expf(v[i] - m) : 0.f;",
                                       "e[i] = lane + 32 * i < FRAMES ? expf(v[i]) : 0.f;"),
    "core_softmax_four_frames": ("for (int t = warp; t < T; t += 4) {\n    const float ip",
                                 "for (int t = warp; t < T && t < 4; t += 4) {\n    const float ip"),
    "core_scores_summed_in_fp16": ("          ac[g] += qu[t][d0 + j] * k[j];\n          bd[g] += qv[t][d0 + j] * p[j];",
                                   "          ac[g] = h(ac[g] + qu[t][d0 + j] * k[j]);\n          bd[g] = h(bd[g] + qv[t][d0 + j] * p[j]);"),
    "core_context_summed_in_fp16": ("for (int j = 0; j < 4; j++) acc[t][j] += w * v[j];",
                                    "for (int j = 0; j < 4; j++) acc[t][j] = h(acc[t][j] + w * v[j]);"),
    "core_q_four_frames": ("for (int t = warp; t < T; t += 4) {\n    for (int i = 0; i < 4; i++) {",
                           "for (int t = warp; t < T && t < 4; t += 4) {\n    for (int i = 0; i < 4; i++) {"),
    # conv_module
    "glu_halves_swapped": ("const float glu = masked ? fill : h(a * sigmoid_h(b));",
                           "const float glu = masked ? fill : h(b * sigmoid_h(a));"),
    "conv_mask_inverted": ("const bool masked = fmask[(size_t)r * T + t];", "const bool masked = !fmask[(size_t)r * T + t];"),
    "conv_new_frames_swapped": ("ring[(size_t)((h0 + CONV_CACHE + t) % CONV_SLOTS) * D + c] = __float2half_rn(glu);",
                                "ring[(size_t)((h0 + CONV_CACHE + 1 - t) % CONV_SLOTS) * D + c] = __float2half_rn(glu);"),
    "dw_frame_off_by_one": ("acc += w[c * KW + j] * __half2float(ring[(size_t)((h0 + t + j) % CONV_SLOTS) * D + c]);",
                            "acc += w[c * KW + j] * __half2float(ring[(size_t)((h0 + t + j + 1) % CONV_SLOTS) * D + c]);"),
    "dw_kernel_reversed": ("acc += w[c * KW + j] * __half2float(ring[(size_t)((h0 + t + j) % CONV_SLOTS) * D + c]);",
                           "acc += w[c * KW + KW - 1 - j] * __half2float(ring[(size_t)((h0 + t + j) % CONV_SLOTS) * D + c]);"),
    "conv_no_swish": ("out8[((size_t)r * T + t) * D + c0 + i] = q8(swish_h(y[i]), s_out, iout);",
                      "out8[((size_t)r * T + t) * D + c0 + i] = q8(y[i], s_out, iout);"),
    # advance
    "advance_by_one": ("head[r] = (head[r] + T) % FRAMES;", "head[r] = (head[r] + 1) % FRAMES;"),
    # every quantiser
    "quantise_by_reciprocal": ("  return to_fp8(copysignf(fmaf(r, inv, q), q));", "  return to_fp8(q);"),
    "sign_from_residual": ("  return to_fp8(copysignf(fmaf(r, inv, q), q));", "  return to_fp8(fmaf(r, inv, q));"),
    "residual_unfused": ("  const float r = fmaf(-q, s, v);", "  const float r = v - __fmul_rn(q, s);"),
}

# Mutants that are the same kernel at a lookahead, by its right context R: at
# R=0 and 1 (T of 1 and 2) any number of query frames up to 4 is all of them,
# at FRAMES of 72 and 84 (R=1, 13) every warp's run of slots is whole, and at
# R=0 the fp16 core reads no FP8 scale, K's or V's, and a step advances the
# rings by its one frame.
EQUIVALENT = {
    "core_per_warp_truncated": {1, 13},
    "core_last_warp_unguarded": {1, 13},
    "core_short_run_unchecked": {1, 13},
    "core_two_query_frames": {0, 1},
    "core_shift_of_two_frames": {1},
    "core_table_rows_of_two_frames": {1},
    "core_softmax_four_frames": {0, 1},
    "core_q_four_frames": {0, 1},
    "core_k_at_v_scale": {0},
    "kv_k_at_v_scale": {0},
    "advance_by_one": {0},
}


def main() -> None:
    # layer_trial.sh changes into RUN before it opens the mutant's kernel: the paths must not be relative.
    run = Path(sys.argv[1]).resolve()
    only = sys.argv[3] if sys.argv[2:3] == ["--only"] else None
    src = (KERNELS / "layer.cu").read_text()
    out = run / "layer-mutants"
    out.mkdir(exist_ok=True)
    survived = []
    right = int(os.environ.get("RIGHT", "1"))
    picked = {n: m for n, m in MUTANTS.items() if only in (None, n)}
    if not picked:
        raise SystemExit(f"no mutant {only}")
    for name in [n for n in picked if right in EQUIVALENT.get(n, ())]:
        print(f"{name}: the same kernel at R={right}; not run", flush=True)
        del picked[name]
    for name, (old, new) in picked.items():
        if src.count(old) != 1:
            raise SystemExit(f"{name}: {src.count(old)} occurrences of its text in layer.cu, not 1")
        path = out / f"{name}.cu"
        path.write_text(src.replace(old, new))
        log = out / f"{name}.log"
        with log.open("w") as f:
            rc = subprocess.run([str(HERE / "layer_trial.sh"), str(run), str(path)], stdout=f,
                                stderr=subprocess.STDOUT, timeout=1200).returncode
        failed = [line.strip() for line in log.read_text().splitlines()
                  if "below" in line or "breached" in line or " NOT " in line or "Error" in line]
        if "NotFound" in log.read_text() or "No such file" in log.read_text():
            raise SystemExit(f"{name}: the trial could not open a file ({log}); not a kill")
        if rc == 0:
            survived.append(name)
        print(f"{name}: {'SURVIVED' if rc == 0 else 'killed'}; {failed[:3]}", flush=True)
    print(f"{len(picked) - len(survived)} of {len(picked)} killed; survived: {survived}")
    sys.exit(1 if survived else 0)


if __name__ == "__main__":
    main()
