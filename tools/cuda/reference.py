"""The attention block's reference outputs on the captured inputs, and a
candidate's errors against them.

    python -I tools/reference.py refs --inputs inputs-184.npz --fp8 FP8.onnx --fp32 FP32.onnx \\
        --engines DIR --out refs/ [--fp8-quantised FP8Q.onnx]
    python -I tools/reference.py check --refs refs/ --got out/
    python -I tools/reference.py trt --refs refs/ --fp8 FP8.onnx --engines DIR --out out/

`refs` writes a tools/blob.py directory holding the block's inputs as the
host reads them and three sets of outputs:
- ref8, the FP8 sub-graph on ONNX Runtime's CPU provider op by op: what
  the ONNX path defines the block to compute;
- ref32, the fp32 sub-graph on the CPU provider, its inputs widened: the
  block without FP8;
- trt, the FP8 sub-graph on the TensorRT provider as the ONNX Runtime backend ran it.
With --fp8-quantised, extract_attn.py's --quantised copy also gives ref8's
projections (the attention core's inputs, `ref8_q`, `_k`, `_v`, `_p`) and
its dequantised context (linear_out's input) and probabilities. It prints the
TensorRT outputs' errors and the capture's own encoder values' errors
against ref8 and ref32.

`check` prints a candidate's errors the same way, beside TensorRT's, and
exits 1 if it breaches TOLERANCE against ref8 or if its next cache is not
ref8's bit for bit. It prints how much of the candidate's dequantised
context (`ctx`) equals ref8's, for information: upstream, our projections
already differ from ref8's in fp16's last bits.

`check-core` takes an attention core's output on ref8's own projections
(the host's `core-check`) and exits 1 if its dequantised context equals
tools/core_ref.py's (`numpy_ctx`, the graph's arithmetic correctly rounded)
in fewer than CORE_EQUAL of the elements: on the same inputs only the
order of a sum differs, so a missing or misplaced quantiser shows, where
the output's bound does not separate one. It prints ref8's agreement
beside it: ref8 does not round this graph's fp16 arithmetic correctly
(README).

`trt` runs the FP8 sub-graph on the TensorRT provider on the refs' own
inputs and writes its outputs as a candidate for `check`: TensorRT on
another card against the same ref8, which the CPU provider would not
reproduce on another machine (its values move with its thread count).
TensorRT's next cache is not ref8's bit for bit, so `check` exits 1 on it.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402

NAMES = {
    "x": "/layers.0/norm_self_att/LayerNormalization_output_0",
    "cache": "/Gather_2_output_0",
    "pos": "/pos_enc/Slice_output_0",
    "mask": "/Slice_4_output_0",
}
OUT = "/layers.0/self_attn/linear_out/MatMul_output_0"
NEXT = "/layers.0/self_attn/Concat_1_output_0"
CONTEXT = "/layers.0/self_attn/Reshape_8_output_0_DequantizeLinear_Output"
PROBS = "/layers.0/self_attn/Where_1_output_0_DequantizeLinear_Output"
PROJECTIONS = {k: f"/layers.0/self_attn/linear_{k}/MatMul_output_0" for k in ("q", "k", "v", "pos")}
# The core's stages in ref8: q_u K (ac), q_v P before the shift (bd), the softmax.
STAGES = {k: f"/layers.0/self_attn/{n}" for k, n in
          (("ac", "MatMul_1_output_0"), ("bd", "MatMul_output_0"), ("softmax", "Softmax_output_0"),
           ("qv", "Transpose_2_output_0_DequantizeLinear_Output"), ("p", "Transpose_3_output_0_DequantizeLinear_Output"),
           ("q_plus_v", "Add_1_output_0"))}
# The block's output against ref8. A quantiser whose input lands on the
# other side of a rounding boundary under another accumulation order moves
# that element a whole e4m3 step (1/8 or 1/16 of it), so no FP8
# implementation matches ref8 to fp16 precision; TensorRT's own output is
# held to the same bound, and `refs` and `check` print where it lands.
TOLERANCE = {"rel_rms": 1 / 32, "max_abs_of_max": 1 / 16}
# An attention core's dequantised context on ref8's projections, elements
# equal to the NumPy core's. Another order of summation or another exp moves
# an element only where a value lands within an ulp of an fp16 or e4m3
# rounding boundary.
CORE_EQUAL = 0.999


def errors(got: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    g, r = got.astype(np.float64), ref.astype(np.float64)
    d = np.abs(g - r)
    return {
        "rel_rms": float(np.sqrt((d**2).mean() / (r**2).mean())),
        "max_abs_of_max": float(d.max() / np.abs(r).max()),
        "max_abs": float(d.max()),
        "p999_abs": float(np.quantile(d, 0.999)),
        "exact": float((got == ref).mean()),
    }


def line(label: str, e: dict[str, float]) -> str:
    return (f"{label:28} rel_rms {e['rel_rms']:.3e}  max/max {e['max_abs_of_max']:.3e}  "
            f"max {e['max_abs']:.3e}  p99.9 {e['p999_abs']:.3e}  exact {e['exact'] * 100:.2f}%")


def cpu(path: str, feeds: dict):
    import onnxruntime as ort

    o = ort.SessionOptions()
    # Graph rewrites move FP8 Q/DQ pairs past Transposes the CPU provider cannot run in FP8.
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
    return dict(zip([o.name for o in s.get_outputs()], s.run(None, feeds)))


def trt(path: str, feeds: dict, engines: str):
    import onnxruntime as ort

    opts = {"device_id": 0, "trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": engines}
    s = ort.InferenceSession(path, providers=[("TensorrtExecutionProvider", opts)])
    if s.get_providers()[0] != "TensorrtExecutionProvider":
        raise SystemExit(f"TensorRT did not load: {s.get_providers()}")
    return dict(zip([o.name for o in s.get_outputs()], s.run(None, feeds)))


def refs(args) -> None:
    z = np.load(args.inputs)
    feeds = {NAMES[k]: z[NAMES[k]] for k in NAMES}
    wide = {k: v.astype(np.float32) if v.dtype == np.float16 else v for k, v in feeds.items()}
    r8, r32, t = cpu(args.fp8, feeds), cpu(args.fp32, wide), trt(args.fp8, feeds, args.engines)
    arrays = {k: feeds[NAMES[k]] for k in NAMES}
    arrays["ring_head"] = z["ring_head"]
    for label, got in (("ref8", r8), ("ref32", r32), ("trt", t)):
        arrays[f"{label}_out"] = got[OUT].astype(np.float32) if label == "ref32" else got[OUT]
        arrays[f"{label}_next"] = got[NEXT].astype(np.float32) if label == "ref32" else got[NEXT]
    if args.fp8_quantised:
        q = cpu(args.fp8_quantised, feeds)
        if not (np.array_equal(q[OUT], r8[OUT]) and np.array_equal(q[NEXT], r8[NEXT])):
            raise SystemExit(f"{args.fp8_quantised}: its outputs are not {args.fp8}'s")
        arrays["ref8_ctx"], arrays["ref8_probs"] = q[CONTEXT], q[PROBS]
        for k, name in {**PROJECTIONS, **STAGES}.items():
            arrays[f"ref8_{k}"] = q[name]
    blob.save(args.out, arrays, {"provenance": str(z["provenance"])})
    for label, out, nxt in (("encoder (capture)", z["want:" + OUT], z["want:" + NEXT]),
                            ("trt", t[OUT], t[NEXT]), ("ref32", r32[OUT], r32[NEXT])):
        print(line(f"{label} out vs ref8", errors(out, r8[OUT])))
        print(line(f"{label} next vs ref8", errors(nxt, r8[NEXT])))
    print(line("trt out vs ref32", errors(t[OUT], r32[OUT])))
    print(line("ref8 out vs ref32", errors(r8[OUT], r32[OUT])))


def trt_out(args) -> None:
    r, _ = blob.load(args.refs)
    # blob keeps the mask's bools as u8; the graph takes bool.
    feeds = {NAMES[k]: r[k].astype(np.bool_) if r[k].dtype == np.uint8 else r[k] for k in NAMES}
    t = trt(args.fp8, feeds, args.engines)
    blob.save(args.out, {"out": t[OUT], "next": t[NEXT]}, {"provenance": f"TensorRT on {args.refs}'s inputs"})
    print(f"wrote {args.out}")


def check(args) -> None:
    r, _ = blob.load(args.refs)
    got, attrs = blob.load(args.got)
    out, nxt = got["out"], got["next"]
    e8, n8 = errors(out, r["ref8_out"]), errors(nxt, r["ref8_next"])
    print(line("trt out vs ref8", errors(r["trt_out"], r["ref8_out"])))
    print(line("got out vs ref8", e8))
    print(line("trt out vs ref32", errors(r["trt_out"], r["ref32_out"])))
    print(line("got out vs ref32", errors(out, r["ref32_out"])))
    print(line("got next vs ref8", n8))
    if any(errors(r["trt_out"], r["ref8_out"])[k] > v for k, v in TOLERANCE.items()):
        raise SystemExit("TensorRT's own output breaches the tolerance: it does not separate right from wrong")
    bad = [k for k, v in TOLERANCE.items() if e8[k] > v]
    if n8["exact"] != 1.0:
        bad.append("next cache not bit-exact")
    if "ref8_ctx" in r and "ctx" in got:
        equal = float((got["ctx"] == r["ref8_ctx"]).mean())
        print(f"got ctx vs ref8: {equal * 100:.3f}% of elements equal")
    print(f"tolerance {TOLERANCE}: {'breached: ' + ', '.join(bad) if bad else 'within'}")
    sys.exit(1 if bad else 0)


def check_core(args) -> None:
    r, _ = blob.load(args.refs)
    got, _ = blob.load(args.got)
    if "numpy_ctx" not in r:
        raise SystemExit(f"{args.refs}: no numpy_ctx; run tools/core_ref.py --save")
    equal = float((got["ctx"] == r["numpy_ctx"]).mean())
    ok = equal >= CORE_EQUAL
    print(f"core on ref8's projections: context {equal * 100:.3f}% of elements equal to the NumPy core's "
          f"(at least {CORE_EQUAL * 100:.1f}%), {(got['ctx'] == r['ref8_ctx']).mean() * 100:.3f}% to ref8's: "
          f"{'within' if ok else 'breached'}")
    sys.exit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("refs")
    a.add_argument("--inputs", required=True)
    a.add_argument("--fp8", required=True)
    a.add_argument("--fp32", required=True)
    a.add_argument("--engines", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--fp8-quantised")
    b = sub.add_parser("check")
    b.add_argument("--refs", type=Path, required=True)
    b.add_argument("--got", type=Path, required=True)
    c = sub.add_parser("check-core")
    c.add_argument("--refs", type=Path, required=True)
    c.add_argument("--got", type=Path, required=True)
    t = sub.add_parser("trt")
    t.add_argument("--refs", type=Path, required=True)
    t.add_argument("--fp8", required=True)
    t.add_argument("--engines", required=True)
    t.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"refs": refs, "check": check, "check-core": check_core, "trt": trt_out}[args.cmd](args)


if __name__ == "__main__":
    main()
