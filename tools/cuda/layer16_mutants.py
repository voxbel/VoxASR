"""Mutants of the fp16 path's kernels in kernels/layer.cu, each one literal
edit that must make tools/cuda/layer16.py check or core fail on a layer's
stages (voxasr-cuda-check layer16-stages). Among them roundings the list
(layer16.py ROUNDS) does not name, a listed rounding left out, an FP8
quantiser kept and a channel factor not 1.

    python3 -I tools/cuda/layer16_mutants.py RUN --package PKG --layer L [--right R] [--only NAME]

RUN holds the layer's refs and params (encoder_refs.py --fp32's
RUN/<L>/refs, layer_weights.py's RUN/<L>/params32); run on a GPU machine
after tools/cuda/common.sh's environment, the checks in venv-nemo.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import box  # noqa: E402

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parents[1] / "crates/backend-cuda/kernels/layer.cu"
# name: (text, replacement), the text once in layer.cu.
MUTANTS = {
    # A rounding the list does not name.
    "ln_mean_in_fp16": ("  for (int i = 0; i < PER; i++) y[i] = (x[i] - mean) * inv * g[c0 + i] + b[c0 + i];\n",
                        "  for (int i = 0; i < PER; i++) y[i] = (x[i] - h(mean)) * inv * g[c0 + i] + b[c0 + i];\n"),
    "score_terms_rounded": ("          ac[g] += qu[t][d0 + j] * k[j];\n", "          ac[g] += h(qu[t][d0 + j] * k[j]);\n"),
    # A listed rounding left out.
    "swish_sigmoid_unrounded": ("    const float m = x * h(sig);\n", "    const float m = x * sig;\n"),
    "dw_sum_unrounded": ("        TRACE(2, nt, ((size_t)r * T + t) * D + c, acc);\n        x[i] = h(acc);\n",
                         "        TRACE(2, nt, ((size_t)r * T + t) * D + c, acc);\n        x[i] = acc;\n"),
    # The FP8 path's own: a quantiser kept, a channel factor kept.
    "fp8_quantiser_kept": ("      x[i] = h(s32);\n", "      x[i] = fq(h(s32), 0.03125f, 32.f);\n"),
    "channel_factor_kept": ("      float o = __half2float(g[at + i]);\n",
                            "      float o = h(__half2float(g[at + i]) * 1.0009765625f);\n"),
    # One kernel's own point: ln_in16's norm, a res_ln16 sum and norm, attn_core16h's context. The eps ones show
    # only on norm_rows.py's constructed rows, where a norm's input variance is near eps.
    "ln_in16_beta_from_gamma": ("  ln_in_<false>(x, nullptr, out, g, b, eps, 1.f, 1.f, TRACE_PTR);\n",
                                "  ln_in_<false>(x, nullptr, out, g, g, eps, 1.f, 1.f, TRACE_PTR);\n"),
    "ln_in16_stored_off_its_point": ("      out16[at + i] = __float2half_rn(y[i]);\n",
                                     "      out16[at + i] = __float2half_rn(y[i] * 1.0009765625f);\n"),
    "res_ln16_resid_through_factor": ("      const float s32 = __half2float(resid[at + i]) + o;\n",
                                      "      const float s32 = __half2float(resid[at + i]) * 1.0009765625f + o;\n"),
    "ln_variance_over_d_less_1": (
        "  const float inv = 1.f / sqrtf(block_sum(q, red) / D + eps);\n  const int c0 = threadIdx.x * PER;\n"
        "  for (int i = 0; i < PER; i++) y[i] = (x[i] - mean) * inv * g[c0 + i] + b[c0 + i];\n",
        "  const float inv = 1.f / sqrtf(block_sum(q, red) / (D - 1) + eps);\n  const int c0 = threadIdx.x * PER;\n"
        "  for (int i = 0; i < PER; i++) y[i] = (x[i] - mean) * inv * g[c0 + i] + b[c0 + i];\n"),
    "res_ln16_eps_dropped": ("    res_ln<P, false>(g, nullptr, resid, sum_out, nullptr, norm16, lg, lb, eps, 1.f, 1.f, 1.f, TRACE_PTR);",
                             "    res_ln<P, false>(g, nullptr, resid, sum_out, nullptr, norm16, lg, lb, 0.f, 1.f, 1.f, 1.f, TRACE_PTR);"),
    "ln_in16_eps_dropped": ("  ln_in_<false>(x, nullptr, out, g, b, eps, 1.f, 1.f, TRACE_PTR);\n",
                            "  ln_in_<false>(x, nullptr, out, g, b, 0.f, 1.f, 1.f, TRACE_PTR);\n"),
    "conv_module16_eps_dropped": (
        "  conv_module_<false>(g, nullptr, fmask, cring, rows, stride, chead, w, lg, lb, eps, fill, 1.f, nullptr, out16, dw,",
        "  conv_module_<false>(g, nullptr, fmask, cring, rows, stride, chead, w, lg, lb, 0.f, fill, 1.f, nullptr, out16, dw,"),
    "core16h_context_through_factor": (
        "    if constexpr (CTX16) ((__half*)ctx)[((size_t)r * T + t) * D + hd * DK + d] = __float2half_rn(c);\n",
        "    if constexpr (CTX16) ((__half*)ctx)[((size_t)r * T + t) * D + hd * DK + d] = __float2half_rn(c * 1.0009765625f);\n"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--package", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--right", type=int, default=1, help="the lookahead's right context, as the references' (1, 160 ms)")
    ap.add_argument("--only", action="append", choices=sorted(MUTANTS))
    a = ap.parse_args()
    src = KERNEL.read_text()
    out = a.run / "layer16-mutants"
    out.mkdir(exist_ok=True)
    refs, params = a.run / str(a.layer) / "refs", a.run / str(a.layer) / "params32"
    bin_, py = os.environ["bin"], os.environ.get("py", f"{box.cache()}/venv-nemo/bin/python")
    survived = []
    for name, (old, new) in MUTANTS.items():
        if a.only and name not in a.only:
            continue
        if src.count(old) != 1:
            raise SystemExit(f"{name}: {src.count(old)} occurrences of its text in layer.cu, not 1")
        cu = out / f"{name}.cu"
        cu.write_text(src.replace(old, new))
        trace = out / f"trace-{name}.cu"
        traced = subprocess.run([sys.executable, "-I", str(HERE / "core_trace.py"), "make", str(cu), str(trace)],
                                capture_output=True).returncode == 0
        log = out / f"{name}.log"
        stages = out / f"stages-{name}"
        with log.open("w") as f:
            cmd = [bin_, "layer16-stages", "--package", a.package, "--right", str(a.right), "--layer", str(a.layer),
                   "--refs", str(refs), "--kernel", str(cu), "--out", str(stages)]
            env = dict(os.environ)
            if traced:
                cmd += ["--trace-kernel", str(trace)]
                env["VOXASR_TRACE_CORE"] = "1"
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=1200).returncode
            for what in (["check", "core"] if traced else ["check"]):
                if rc == 0:
                    rc = subprocess.run([py, "-I", str(HERE / "layer16.py"), what, "--refs", str(refs), "--params",
                                         str(params), "--got", str(stages)], stdout=f, stderr=subprocess.STDOUT,
                                        timeout=1200).returncode
        subprocess.run(["rm", "-rf", str(stages)], check=True)
        said = [line.strip()[:400] for line in log.read_text().splitlines()
                if line.startswith("NOT placed by site") or "failed" in line or "not the shipped" in line]
        print(f"{name}: {'SURVIVED' if rc == 0 else 'killed'}; {said}", flush=True)
        if rc == 0:
            survived.append(name)
    print(f"survived: {survived}" if survived else "every mutant killed")
    sys.exit(1 if survived else 0)


if __name__ == "__main__":
    main()
