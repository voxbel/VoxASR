"""Mutants of the fp16 products, each built in a copy of the tree with the
products' GPU test run on it, which must fail (crates/backend-cuda/tests/gpu.rs,
each_fp16_layer_product_gives_its_exact_sum_rounded_or_a_tie): products
summed in fp16, and alpha one fp16 ulp off 1.

    python3 -I tools/cuda/product16_mutants.py OUT [--only NAME]

Run on a GPU machine after tools/cuda/common.sh's environment; logs in OUT.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import box  # noqa: E402

HERE = Path(__file__).resolve().parent
TEST = "each_fp16_layer_product_gives_its_exact_sum_rounded_or_a_tie"
# name: (file, [(text, replacement)]), each text once in the file.
MUTANTS = {
    "products_sum_in_fp16": ("crates/backend-cuda/src/lt.rs", [
        ("lt::create_matmul_desc(sys::cublasComputeType_t::CUBLAS_COMPUTE_32F, CUDA_R_32F),\n        )?;\n        // SAFETY: `desc` is live and each value is of its attribute's type.\n        unsafe {\n            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSA, &1i32)?;\n            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSB, &0i32)?;\n            use sys::cublasLtEpilogue_t as E;",
         "lt::create_matmul_desc(sys::cublasComputeType_t::CUBLAS_COMPUTE_16F, CUDA_R_16F),\n        )?;\n        // SAFETY: `desc` is live and each value is of its attribute's type.\n        unsafe {\n            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSA, &1i32)?;\n            set(desc, Desc::CUBLASLT_MATMUL_DESC_TRANSB, &0i32)?;\n            use sys::cublasLtEpilogue_t as E;"),
        ("            half_scales: false,", "            half_scales: types[0] == sys::cudaDataType::CUDA_R_16F,"),
    ]),
    "alpha_one_ulp_past_1": ("crates/backend-cuda/src/lt.rs", [
        ("        let one = 1.0f32;\n", "        let one = 1.0f32 + 2f32.powi(-10);\n"),
    ]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", action="append", choices=sorted(MUTANTS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tree = HERE.parent.parent
    survived = []
    for name, (file, edits) in MUTANTS.items():
        if a.only and name not in a.only:
            continue
        copy = a.out / f"tree-{name}"
        subprocess.run(["rm", "-rf", str(copy)], check=True)
        subprocess.run(["rsync", "-a", "--exclude", "target/", "--exclude", ".git", f"{tree}/", f"{copy}/"], check=True)
        text = (copy / file).read_text()
        for old, new in edits:
            if text.count(old) != 1:
                raise SystemExit(f"{name}: {text.count(old)} occurrences of its text in {file}, not 1")
            text = text.replace(old, new)
        (copy / file).write_text(text)
        target = f"{box.cache()}/target/tree-{name}"
        log = a.out / f"{name}.log"
        with log.open("w") as f:
            rc = subprocess.run(["cargo", "test", "-p", "voxasr-backend-cuda", "--features", "gpu", "--test", "gpu",
                                 "--locked", "--", "--exact", TEST, "--nocapture"], cwd=copy,
                                env={**os.environ, "CARGO_TARGET_DIR": target}, stdout=f, stderr=subprocess.STDOUT,
                                timeout=3600).returncode
        subprocess.run(["rm", "-rf", str(copy), target], check=True)
        said = [line.strip()[:200] for line in log.read_text().splitlines() if "outside" in line or "panicked" in line]
        print(f"{name}: {'SURVIVED' if rc == 0 else 'killed'}; {said[:2]}", flush=True)
        if rc == 0:
            survived.append(name)
    print(f"survived: {survived}" if survived else "every mutant killed")
    sys.exit(1 if survived else 0)


if __name__ == "__main__":
    main()
