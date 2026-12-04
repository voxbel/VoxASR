"""Mutants of the isolator's kernels (kernels/isolator.cu), each run through trial.sh on the captured steps: each
must fail compare.py on some step. Mutant sources go to RUN/mutants/. With HISTORY=fp8 the steps are captured under
the FP8 history variant (variants.py's fp8) and the FP8 history's mutants run (FP8_MUTANTS).

    PY=<the package's venv python> CHECKPOINT=<file> [HISTORY=fp8] python3 -I tools/isolator/mutants.py RUN CLIP \
        [NAME ...]
"""

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "crates/backend-cuda/kernels/isolator.cu"

# (name, the source's text, its mutant)
MUTANTS = [
    # The block norm's line, not the decoder input's (dec_in), which reads the same but goes on to its own output.
    ("norm eps 1e-3", "rsqrtf(block_sum(q, shared) / WIDTH + 1e-5f);\n  for (int i = 0; i < PER; ++i) {", "rsqrtf(block_sum(q, shared) / WIDTH + 1e-3f);\n  for (int i = 0; i < PER; ++i) {"),
    ("norm unbiased", "rsqrtf(block_sum(q, shared) / WIDTH + 1e-5f);\n  for (int i = 0; i < PER; ++i) {", "rsqrtf(block_sum(q, shared) / (WIDTH - 1) + 1e-5f);\n  for (int i = 0; i < PER; ++i) {"),
    ("ln_add writes", "residual[n * WIDTH + j] += y[j];", "residual[n * WIDTH + j] = y[j];"),
    ("residual subtracts", "if (i < count) residual[i] += load(d + i);", "if (i < count) residual[i] -= load(d + i);"),
    ("gelu tanh", "y[i] = round_bf16(0.5f * v * erfcf(-v * 0.70710678118654752f));",
     "y[i] = round_bf16(0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))));"),
    ("gelu cancelling", "y[i] = round_bf16(0.5f * v * erfcf(-v * 0.70710678118654752f));",
     "y[i] = round_bf16(0.5f * v * (1.f + erff(v * 0.70710678118654752f)));"),
    ("rope sign", "qo[i] = round_bf16(q1 * cf - q2 * sf);", "qo[i] = round_bf16(q1 * cf + q2 * sf);"),
    ("rope from 0", "const int band = row % BANDS, slots = L.slots, pos = L.first + f;",
     "const int band = row % BANDS, slots = L.slots, pos = f;"),
    ("attention scale", "      s *= 0.125f;\n", "      s *= 0.12f;\n"),
    ("attention skips itself", "      if (j > pos || j <= pos - window) continue;", "      if (j >= pos || j <= pos - window) continue;"),
    ("attention sees the next frame", "      if (j > pos || j <= pos - window) continue;", "      if (j > pos + 1 || j <= pos - window) continue;"),
    ("attention short window", "      if (j > pos || j <= pos - window) continue;", "      if (j > pos || j <= pos - 64) continue;"),
    ("attention merges one warp", "    for (int w = 0; w < NT / 32; ++w) {\n      if (m_s[w][f]", "    for (int w = 0; w < 1; ++w) {\n      if (m_s[w][f]"),
    ("exclusive dropped", "o[d] = round_bf16(load(o + d) - coef * load(v + d));", "o[d] = round_bf16(load(o + d));"),
    ("band attention scale", "    s[j] = a * 0.125f;\n", "    s[j] = a * 0.12f;\n"),
    ("band attention misses a band", "  for (int j = 0; j < BANDS; ++j) {\n    float a = 0.f;", "  for (int j = 0; j < BANDS - 1; ++j) {\n    float a = 0.f;"),
    ("conv taps reversed", "const float y = b + w0 * hist[0] + w1 * hist[1] + w2 * hist[2] + w3 * x;",
     "const float y = b + w3 * hist[0] + w2 * hist[1] + w1 * hist[2] + w0 * x;"),
    ("conv without SiLU", "u_out[token * INNER + c] = round_bf16(silu(y));", "u_out[token * INNER + c] = round_bf16(y);"),
    ("tail kept", "    for (int j = 0; j < CONV - 1; ++j) tail[(r * INNER + c) * (CONV - 1) + j] = round_bf16(hist[j]);\n",
     "    {}\n"),
    ("softplus without its bias", "const float x = load(dtp + i) + bias[i % INNER];", "const float x = load(dtp + i);"),
    ("scan without D", "    out += skip * x;\n", ""),
    ("scan b and c swapped", "h[n] = expf(dt * a[n]) * h[n] + dt * load(bc + token * 2 * STATE + n) * x;",
     "h[n] = expf(dt * a[n]) * h[n] + dt * load(bc + token * 2 * STATE + STATE + n) * x;"),
    ("scan without the gate", "y[token * INNER + c] = round_bf16(out * silu(load(xz + token * 2 * INNER + INNER + c)));",
     "y[token * INNER + c] = round_bf16(out);"),
    ("scan state kept", "    for (int n = 0; n < STATE; ++n) state[(r * INNER + c) * STATE + n] = h[n];\n", "    {}\n"),
    ("backward not reversed", "const int band = q.backward ? BANDS - 1 - i : i;", "const int band = i;"),
    ("add_cast without x", "if (i < count) out[i] = round_bf16(load(a + i) + x[i]);", "if (i < count) out[i] = round_bf16(load(a + i));"),
    ("cat_cast without x", "out[token * 2 * WIDTH + WIDTH + j] = round_bf16(load(bwd + i) + x[i]);",
     "out[token * 2 * WIDTH + WIDTH + j] = round_bf16(load(bwd + i));"),
]

# The FP8 history's write (rope_write_fp8's store8) and read (Fp8History, load8).
FP8_MUTANTS = [
    ("fp8 key not rounded to bf16 before its store", "  const float ka = __bfloat162float(round_bf16(k1 * cf - k2 * sf));",
     "  const float ka = k1 * cf - k2 * sf;"),
    ("fp8 scale from one half of the head", "  float m = fmaxf(fabsf(a), fabsf(b));", "  float m = fabsf(a);"),
    ("fp8 scale over 240", "  const float s = m > 0.f ? m * (1.f / 448.f) : 1.f;", "  const float s = m > 0.f ? m * (1.f / 240.f) : 1.f;"),
    ("fp8 scale divided exactly", "  const float s = m > 0.f ? m * (1.f / 448.f) : 1.f;", "  const float s = m > 0.f ? m / 448.f : 1.f;"),
    ("fp8 divides by a reciprocal", "  o[i] = to_e4m3(a / s);", "  o[i] = to_e4m3(a * (1.f / s));"),
    ("fp8 scale to the next slot", "  if (i == 0) *scale = s;", "  if (i == 0) scale[1] = s;"),
    ("fp8 read without its scale", "  return __bfloat162float(__float2bfloat16_rn(from_e4m3(*p) * scale));",
     "  return __bfloat162float(__float2bfloat16_rn(from_e4m3(*p)));"),
    ("fp8 read not rounded to bf16", "  return __bfloat162float(__float2bfloat16_rn(from_e4m3(*p) * scale));",
     "  return from_e4m3(*p) * scale;"),
    ("fp8 values read with the keys' scales", "      const float sk = ks[j], sv = vs[j];", "      const float sk = ks[j], sv = ks[j];"),
    ("fp8 read a slot ahead", "      const float sk = ks[j], sv = vs[j];", "      const float sk = ks[j + 1], sv = vs[j + 1];"),
]


def main() -> None:
    run, clip = Path(sys.argv[1]).resolve(), sys.argv[2]
    only = sys.argv[3:]
    src = SRC.read_text()
    (run / "mutants").mkdir(parents=True, exist_ok=True)
    survived, unbuilt = [], []
    for name, old, new in FP8_MUTANTS if os.environ.get("HISTORY") == "fp8" else MUTANTS:
        if only and name not in only:
            continue
        if src.count(old) != 1:
            print(f"MISSING  {name}: {src.count(old)} matches", flush=True)
            survived.append(name)
            continue
        path = run / "mutants" / (name.replace(" ", "-") + ".cu")
        path.write_text(src.replace(old, new))
        t = time.time()
        r = subprocess.run([str(HERE / "trial.sh"), str(run), clip, str(path)], capture_output=True, text=True,
                           timeout=7200)
        # A mutant that does not compile tests nothing.
        verdict = "UNBUILT" if "stages failed" in r.stdout else "red" if r.returncode != 0 else "SURVIVED"
        if verdict == "UNBUILT":
            unbuilt.append(name)
        elif verdict == "SURVIVED":
            survived.append(name)
        print(f"{verdict:8} {name} ({time.time() - t:.0f} s): {' | '.join(r.stdout.strip().splitlines())[:300]}",
              flush=True)
    print(f"survived: {survived or 'none'}; did not build: {unbuilt or 'none'}")
    sys.exit(1 if survived or unbuilt else 0)


if __name__ == "__main__":
    main()
