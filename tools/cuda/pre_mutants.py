"""crates/backend-cuda/kernels/pre.cu's mutants through
tools/cuda/pre_trial.sh: each must fail its stage check. A mutant replaces
one occurrence of a text, which must exist; conv0 and dw share lines, so a
mutant names which occurrence.

    python3 tools/cuda/pre_mutants.py PRE [--only NAME]...

Each mutant's kernel and log go to PRE/../pre-mutants/. Exits 1 if any
mutant passes, or if a kill names no check.
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import box  # noqa: E402

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent.parent / "crates/backend-cuda/kernels/pre.cu"
# name: (text, replacement, which occurrence)
MUTANTS = {
    "conv0_bias_dropped": ("float acc = bc;", "float acc = 0.f;", 0),
    "dw_bias_dropped": ("float acc = bc;", "float acc = 0.f;", 1),
    "out_bias_dropped": (" + __half2float(b[i])", "", 0),
    "pad_shifted": ("#define PAD 2", "#define PAD 1", 0),
    "conv0_time_stride_dropped": ("const int t = to * STRIDE + dt - PAD;", "const int t = to + dt - PAD;", 0),
    "dw_freq_stride_dropped": ("const int f = fo * STRIDE + df - PAD;", "const int f = fo + df - PAD;", 1),
    "conv0_axes_swapped": ("wc[dt * K + df]", "wc[df * K + dt]", 0),
    "dw_axes_swapped": ("wc[dt * K + df]", "wc[df * K + dt]", 1),
    "conv0_relu_dropped": ("fmaxf(__half2float(__float2half_rn(acc)), 0.f)", "__half2float(__float2half_rn(acc))", 0),
    "cast_reads_frame_major": ("features[((size_t)r * mel + f) * t_len + t]", "features[((size_t)r * t_len + t) * mel + f]", 0),
    "slice_shifted": ("mm[((size_t)r * frames + t + skip) * d + i]", "mm[((size_t)r * frames + t + skip - 1) * d + i]", 0),
    "conv0_sums_in_fp16": ("acc = fmaf(wc[dt * K + df], __half2float(x16[((size_t)r * t_len + t) * f_len + f]), acc);",
                           "acc = __half2float(__float2half_rn(fmaf(wc[dt * K + df], __half2float(x16[((size_t)r * t_len + t) * f_len + f]), acc)));", 0),
    "dw_sums_in_fp16": ("acc = fmaf(wc[dt * K + df], __half2float(x[(((size_t)r * t_len + t) * f_len + f) * C + c]), acc);",
                        "acc = __half2float(__float2half_rn(fmaf(wc[dt * K + df], __half2float(x[(((size_t)r * t_len + t) * f_len + f) * C + c]), acc)));", 0),
}
# Mutants of the host's Rust, each built in a copy of the tree with its own
# target: name: (file, [(text, replacement)]), each text once in the file.
RUST = {
    "products_sum_in_fp16": ("crates/backend-cuda/src/lt.rs", [
        ("lt::create_matmul_desc(sys::cublasComputeType_t::CUBLAS_COMPUTE_32F, CUDA_R_32F),\n        )?;\n        // SAFETY: `desc` is live and each value is of its attribute's type.\n        unsafe {\n            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSA, &1i32)?;\n            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSB, &0i32)?;\n            use sys::cublasLtEpilogue_t as E;",
         "lt::create_matmul_desc(sys::cublasComputeType_t::CUBLAS_COMPUTE_16F, CUDA_R_16F),\n        )?;\n        // SAFETY: `desc` is live and each value is of its attribute's type.\n        unsafe {\n            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSA, &1i32)?;\n            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSB, &0i32)?;\n            use sys::cublasLtEpilogue_t as E;"),
        ("            half_scales: false,", "            half_scales: types[0] == sys::cudaDataType::CUDA_R_16F,"),
    ]),
}


def nth(src: str, old: str, n: int) -> int:
    at = -1
    for _ in range(n + 1):
        at = src.find(old, at + 1)
        if at < 0:
            raise SystemExit(f"occurrence {n} of {old!r} is not in pre.cu")
    return at


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pre", type=Path)
    ap.add_argument("--only", action="append", choices=sorted({**MUTANTS, **RUST}))
    a = ap.parse_args()
    pre = a.pre.resolve()
    src = KERNEL.read_text()
    out = pre.parent / "pre-mutants"
    out.mkdir(exist_ok=True)
    survived, unnamed = [], []
    mutants = {k: v for k, v in {**MUTANTS, **RUST}.items() if not a.only or k in a.only}
    tree = HERE.parent.parent
    for name, spec in mutants.items():
        log = out / f"{name}.log"
        if name in RUST:
            file, edits = spec
            copy = out / f"tree-{name}"
            subprocess.run(["rm", "-rf", str(copy)], check=True)
            subprocess.run(["rsync", "-a", "--exclude", "target/", "--exclude", ".git", f"{tree}/", f"{copy}/"], check=True)
            text = (copy / file).read_text()
            for old, new in edits:
                if text.count(old) != 1:
                    raise SystemExit(f"{name}: {text.count(old)} occurrences of its text in {file}, not 1")
                text = text.replace(old, new)
            (copy / file).write_text(text)
            with log.open("w") as f:
                rc = subprocess.run([str(copy / "tools/cuda/pre_trial.sh"), str(pre)], stdout=f, stderr=subprocess.STDOUT,
                                    timeout=3600).returncode
            subprocess.run(["rm", "-rf", str(copy), f"{box.cache()}/target/tree-{name}"], check=True)
        else:
            old, new, n = spec
            at = nth(src, old, n)
            path = out / f"{name}.cu"
            path.write_text(src[:at] + new + src[at + len(old):])
            with log.open("w") as f:
                rc = subprocess.run([str(HERE / "pre_trial.sh"), str(pre), str(path)], stdout=f, stderr=subprocess.STDOUT,
                                    timeout=1200).returncode
        failed = [line.strip() for line in log.read_text().splitlines() if "(at least" in line or "failed:" in line]
        if rc == 0:
            survived.append(name)
        elif not failed:
            unnamed.append(name)
        print(f"{name}: {'SURVIVED' if rc == 0 else 'killed'}; {failed[:3]}", flush=True)
    print(f"{len(mutants) - len(survived)} of {len(mutants)} killed; survived: {survived}; killed with no check named: {unnamed}")
    sys.exit(1 if survived or unnamed else 0)


if __name__ == "__main__":
    main()
