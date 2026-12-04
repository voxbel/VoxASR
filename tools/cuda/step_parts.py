"""The cuda backend's step by part, from an nsys trace of RUNS steps of one
graph (`nsys profile --cuda-graph-trace=node`, then `nsys stats --report
cuda_gpu_trace --format csv`): each part's kernel time a step and its
launches, as an earlier kernel trial split its step, with the
backend's state and pre-encoder kernels beside them, and the median step's
span on the card, from its step_in's start to its step_out's end, which
holds the gaps between kernels.
Start-up's kernels (setup.cu's, and a product's check, fewer launches than
RUNS) are listed and left out. A kernel whose launches are not a multiple of
RUNS, or that no part names, is listed and the script exits 1.

    python3 -I tools/cuda/step_parts.py TRACE.csv RUNS
"""

import collections
import csv
import re
import sys

STATE = {"step_in", "gather", "scatter", "step_out"}
PRE = {"cast_t", "conv0", "dw", "out_bias"}
LAYER = {"ln_in", "swish_q", "res_ln_att", "res_ln_ff1", "res_ln_ff2", "res_ln_conv", "kv_write", "attn_core8",
         "conv_module", "advance"}
GREEDY = {"lstm_cell", "decide", "joint", "frame_start", "enc_frames", "enc_frames16", "margin"}
SETUP = {"quant", "pos_table", "dequant", "flush"}
PARTS = ["State: our kernels", "Pre-encoder: our kernels", "Pre-encoder: fp16 products",
         "Layers: our kernels", "Layers: FP8 products and split-K reductions",
         "Greedy search: TF32 products and reductions", "Greedy search: our kernels"]


def part(name: str) -> str | None:
    for names, p in ((STATE, PARTS[0]), (PRE, PARTS[1]), (LAYER, PARTS[3]), (GREEDY, PARTS[6])):
        if name in names:
            return p
    # cuBLASLt's names: FP8 operands are qqhsh (sm_120) or e4m3 (sm_89); TF32 is sss_tf32 or s1688gemm;
    # fp16 operands are hsh (nvjet) or f16_s16816gemm (cutlass).
    if re.search(r"qqhsh|e4m3", name) or (name.startswith("void cublasLt::splitKreduce") and "__half" in name):
        return PARTS[4]
    if re.search(r"sss_tf32|s1688gemm", name) or name.startswith("void cublasLt::splitKreduce"):
        return PARTS[5]
    if re.search(r"hsh|f16_s16816gemm", name):
        return PARTS[2]
    return None


def main() -> None:
    trace, runs = sys.argv[1], int(sys.argv[2])
    count, total = collections.Counter(), collections.Counter()
    starts, ends = [], []
    with open(trace, newline="") as f:
        for row in csv.DictReader(f):
            name = row["Name"]
            if name == "step_in":
                starts.append(int(row["Start (ns)"]))
            if name == "step_out":
                ends.append(int(row["Start (ns)"]) + int(row["Duration (ns)"]))
            if name.startswith("[") or name in SETUP:
                continue
            count[name] += 1
            total[name] += int(row["Duration (ns)"])
    if not count:
        raise SystemExit(f"{trace}: no kernels (nsys drops a capture's kernels now and then; profile again)")
    ms, n = dict.fromkeys(PARTS, 0.0), dict.fromkeys(PARTS, 0.0)
    bad, startup = [], []
    for name, c in count.items():
        p = part(name)
        if p is not None and c < runs:
            startup.append(f"{name}: {c} launches")
            continue
        if p is None or c % runs:
            bad.append(f"{name}: {c} launches, {'part ' + p if p else 'no part'}")
            continue
        ms[p] += total[name] / runs / 1e6
        n[p] += c / runs
    for p in PARTS:
        print(f"{p:46s} {ms[p]:6.3f} ms {n[p]:7.1f} launches")
    print(f"{'Total':46s} {sum(ms.values()):6.3f} ms {sum(n.values()):7.1f} launches, over {runs} steps")
    starts.sort()
    ends.sort()
    spans = sorted(b - a for a, b in zip(starts, ends))
    if spans:
        print(f"{'A step on the card, kernels and gaps (median)':46s} {spans[len(spans) // 2] / 1e6:6.3f} ms")
    if startup:
        print("start-up, left out:\n  " + "\n  ".join(sorted(startup)))
    if bad:
        print("unaccounted:\n  " + "\n  ".join(sorted(bad)))
        sys.exit(1)


if __name__ == "__main__":
    main()
