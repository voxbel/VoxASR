"""The attention block's parameters out of extract_attn.py's FP8 sub-graph,
as the host takes them: each projection's FP8 weight bytes laid out
[out][in] (cuBLASLt's transposed A) with its per-output-channel scale, the
position biases, and every quantiser's scale and constant the block
applies, read by the graph's own names and checked against ONNX Runtime.
Out of the fp32 graph, each projection's fp32 weight [out][in] instead, and
no scales: it has no quantisers.

    python -I tools/weights.py attn0-encoder-r1.fp8.s16.onnx params/

Writes a tools/blob.py directory.
"""

import sys
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402

def attention_names(layer: int) -> tuple[str, dict[str, str]]:
    """Layer `layer`'s attention prefix, and the tensors each activation
    quantiser reads, by what the block calls them."""
    p = f"/layers.{layer}/self_attn/"
    return p, {
        "x": f"/layers.{layer}/norm_self_att/LayerNormalization_output_0",
        "concat": p + "Concat_output_0",
        "pos_in": "/pos_enc/Slice_output_0",
        "p": p + "Transpose_3_output_0",
        "q_u": p + "Transpose_1_output_0",
        "q_v": p + "Transpose_2_output_0",
        "k": p + "Transpose_5_output_0",
        "v": p + "Transpose_output_0",
        "ac": p + "MatMul_1_output_0",
        "prob": p + "Where_1_output_0",
        "ctx": p + "Reshape_8_output_0",
    }


P, ACTIVATIONS = attention_names(0)
# The FP8 core's own quantisers: a graph that leaves the core in fp16 (80 ms) has none of them.
CORE = {"p", "q_u", "q_v", "k", "v", "ac", "prob"}
PROJECTIONS = ["linear_q", "linear_k", "linear_v", "linear_out", "linear_pos"]


def fp8(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """QuantizeLinear to float8e4m3fn with saturation, as bytes."""
    q = np.clip(x.astype(np.float32) / scale.astype(np.float32), -448.0, 448.0)
    return q.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)


def decoded(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """DequantizeLinear of `q` to fp16."""
    return (q.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale.astype(np.float32)).astype(np.float16)


def ort_qdq(nodes, inits, out: str) -> np.ndarray:
    g = helper.make_graph(nodes, "qdq", [], [helper.make_tensor_value_info(out, onnx.TensorProto.FLOAT16, None)],
                          inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 19)])
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    return s.run(None, {})[0]


def extract(m: onnx.ModelProto, layer: int = 0) -> tuple[dict, dict]:
    """The attention block's arrays and attributes out of a graph holding layer `layer`'s attention."""
    P, ACTIVATIONS = attention_names(layer)
    g = m.graph
    init = {t.name: t for t in g.initializer}
    by_out = {o: n for n in g.node for o in n.output}
    consts = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}
    nodes = {n.name: n for n in g.node}

    def value(name: str) -> np.ndarray:
        return numpy_helper.to_array(init[name]) if name in init else consts[name]

    arrays, attrs = {}, {"scales": {}}
    if nodes[P + "linear_q/MatMul"].input[1] in init:
        return extract32(value, nodes, P, layer)
    weights = {}
    for proj in PROJECTIONS:
        mm = nodes[P + proj + "/MatMul"]
        dq = by_out[mm.input[1]]
        q = by_out[dq.input[0]]
        assert dq.op_type == "DequantizeLinear" and q.op_type == "QuantizeLinear", proj
        w, s1, s2 = value(q.input[0]), value(q.input[1]), value(dq.input[1])
        assert np.array_equal(s1, s2) and s1.shape == (w.shape[1],), proj
        assert all(a.i == 1 for a in list(q.attribute) + list(dq.attribute) if a.name == "axis"), proj
        b = fp8(w, s1[None, :])
        want = ort_qdq([q, dq], [init[x] for x in list(q.input) + list(dq.input[1:]) if x in init], dq.output[0])
        if not np.array_equal(decoded(b, s1[None, :]), want):
            raise SystemExit(f"{proj}: the FP8 bytes do not decode to ONNX Runtime's Q/DQ output")
        weights[proj] = (np.ascontiguousarray(b.T), s1.astype(np.float32))
    arrays["wq"], arrays["sq"] = weights["linear_q"]
    arrays["wout"], arrays["sout"] = weights["linear_out"]
    arrays["wpos"], arrays["spos"] = weights["linear_pos"]
    arrays["wkv"] = np.concatenate([weights["linear_k"][0], weights["linear_v"][0]])
    arrays["skv"] = np.concatenate([weights["linear_k"][1], weights["linear_v"][1]])

    # The K/V input's join of cache and new frames, found from linear_k's input: its name moves with
    # the layer (layer 0's `Concat` is later layers' `Concat_1`).
    k_in = by_out[by_out[nodes[P + "linear_k/MatMul"].input[0]].input[0]]
    assert k_in.op_type == "QuantizeLinear" and by_out[k_in.input[0]].op_type == "Concat", "linear_k's input"
    ACTIVATIONS = {**ACTIVATIONS, "concat": k_in.input[0]}
    quant = {n.input[0]: n for n in g.node if n.op_type == "QuantizeLinear"}
    core = {key for key in CORE if ACTIVATIONS[key] in quant}
    if core not in (set(), CORE):
        raise SystemExit(f"layer {layer}: the core quantises {sorted(core)} and not {sorted(CORE - core)}")
    for key, tensor in ACTIVATIONS.items():
        if key in CORE and not core:
            continue
        q = quant[tensor]
        dq = next(n for n in g.node if n.op_type == "DequantizeLinear" and n.input[0] == q.output[0])
        s1, s2 = value(q.input[1]), value(dq.input[1])
        assert s1.shape == () and s1 == s2 and value(q.input[2]).view(np.uint8) == 0, key
        attrs["scales"][key] = float(s1)
    if attrs["scales"]["concat"] != attrs["scales"]["x"]:
        raise SystemExit("the cache and the new frames are quantised with different scales")

    constants(value, nodes, P, arrays, attrs)
    return arrays, attrs


def constants(value, nodes, P: str, arrays: dict, attrs: dict) -> None:
    """The core's constants and position biases, in either graph."""
    attrs["div"] = float(value(nodes[P + "Div"].input[1]))
    attrs["fill"] = float(value(nodes[P + "Where"].input[1]))
    attrs["fill_after"] = float(value(nodes[P + "Where_1"].input[1]))
    pad = nodes[P + "Pad"]
    assert len(pad.input) < 3 or pad.input[2] == "", "Pad has a value"
    bu, bv = value(P[1:].replace("/", ".") + "pos_bias_u"), value(P[1:].replace("/", ".") + "pos_bias_v")
    arrays["bias_u"], arrays["bias_v"] = bu.astype(np.float32), bv.astype(np.float32)
    attrs["heads"], attrs["dk"] = int(bu.shape[0]), int(bu.shape[1])


def extract32(value, nodes, P: str, layer: int) -> tuple[dict, dict]:
    """The attention block out of the fp32 graph: each projection's weight
    [out][in] in fp32, the core's constants, no scales."""
    arrays, attrs = {}, {"scales": {}, "precision": "fp32"}
    w = {}
    for proj in PROJECTIONS:
        mm = nodes[P + proj + "/MatMul"]
        a = value(mm.input[1])
        assert a.dtype == np.float32 and a.ndim == 2, f"layer {layer} {proj}: {a.dtype} {a.shape}"
        w[proj] = np.ascontiguousarray(a.T)
    arrays["wq"], arrays["wout"], arrays["wpos"] = w["linear_q"], w["linear_out"], w["linear_pos"]
    arrays["wkv"] = np.concatenate([w["linear_k"], w["linear_v"]])
    constants(value, nodes, P, arrays, attrs)
    return arrays, attrs


def main() -> None:
    src, dst = sys.argv[1], Path(sys.argv[2])
    arrays, attrs = extract(onnx.load(src))
    blob.save(dst, arrays, attrs)
    print({k: v for k, v in attrs.items()}, {k: (a.dtype.name, a.shape) for k, a in arrays.items()})


if __name__ == "__main__":
    main()
