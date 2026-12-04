"""Layer 0's parameters out of extract_layer.py's FP8 layer, as the host
takes them: the attention block's (tools/weights.py), each other product's
FP8 weight bytes laid out [out][in] with its per-output-channel scale, every
norm's weight, bias and epsilon, the depthwise convolution's weights, and
every quantiser's scale and constant the layer applies, read by the graph's
own names and checked against ONNX Runtime.

    python -I tools/layer_weights.py layer0-encoder-r1.fp8.s16.onnx ENCODER.onnx params/
    python -I tools/layer_weights.py --layer L ENCODER.onnx params/

ENCODER is the whole graph the layer was cut from: the quantiser on the
layer's output belongs to the next layer, outside the cut. With --layer,
layer L's parameters come straight from ENCODER, its weights with it; its
input quantiser is the one on the layer before's output, and the last
layer's output has none.

Out of the fp32 graph (encoder-r<R>.onnx), the fp16 path's references'
parameters: each product's fp32 weight
[out][in], no scales.

Writes a tools/blob.py directory.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402
import weights  # noqa: E402

# Products other than attention's: (key, node, the weight's output-channel axis).
PRODUCTS = [
    ("ff1a", "feed_forward1/linear1/MatMul", 1),
    ("ff1b", "feed_forward1/linear2/MatMul", 1),
    ("pw1", "conv/pointwise_conv1/Conv", 0),
    ("pw2", "conv/pointwise_conv2/Conv", 0),
    ("ff2a", "feed_forward2/linear1/MatMul", 1),
    ("ff2b", "feed_forward2/linear2/MatMul", 1),
]
NORMS = ["norm_feed_forward1", "norm_self_att", "norm_conv", "conv/batch_norm", "norm_feed_forward2", "norm_out"]


def names(layer: int) -> tuple[str, dict[str, str], str]:
    """Layer `layer`'s prefix, the tensors each activation quantiser outside
    attention reads, and its output."""
    L = f"/layers.{layer}/"
    x_in = f"/layers.{layer - 1}/norm_out/LayerNormalization_output_0" if layer else "/Slice_output_0"
    return L, {
        "x_in": x_in,
        "ff1_in": L + "norm_feed_forward1/LayerNormalization_output_0",
        "ff1_act": L + "feed_forward1/activation/Mul_output_0",
        "ff1_half": L + "Mul_output_0",
        "res1": L + "Add_output_0",
        "att_out": L + "self_attn/linear_out/MatMul_output_0",
        "res2": L + "Add_1_output_0",
        "pw1_in": L + "conv/Transpose_output_0",
        "pw2_in": L + "conv/activation/Mul_output_0",
        "res3": L + "Add_2_output_0",
        "ff2_in": L + "norm_feed_forward2/LayerNormalization_output_0",
        "ff2_act": L + "feed_forward2/activation/Mul_output_0",
        "ff2_half": L + "Mul_1_output_0",
    }, L + "norm_out/LayerNormalization_output_0"


def main() -> None:
    argv = sys.argv[1:]
    layer = 0
    if argv[0] == "--layer":
        layer, encoder, dst = int(argv[1]), argv[2], Path(argv[3])
        src = encoder
    else:
        src, encoder, dst = argv[0], argv[1], Path(argv[2])
    L, ACTIVATIONS, OUT = names(layer)
    m = onnx.load(src)
    arrays, attrs = weights.extract(m, layer)
    g = m.graph
    init = {t.name: t for t in g.initializer}
    by_out = {o: n for n in g.node for o in n.output}
    consts = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}
    nodes = {n.name: n for n in g.node}

    def value(name: str) -> np.ndarray:
        return numpy_helper.to_array(init[name]) if name in init else consts[name]

    fp32 = attrs.get("precision") == "fp32"
    for key, node, axis in PRODUCTS:
        mm = nodes[L + node]
        if fp32:
            assert len(mm.input) == 2, f"{key} has a bias"
            w = value(mm.input[1])
            assert w.dtype == np.float32, f"{key}: {w.dtype}"
            arrays["w" + key] = np.ascontiguousarray(w.T if axis == 1 else w.reshape(w.shape[0], -1))
            continue
        dq = by_out[mm.input[1]]
        q = by_out[dq.input[0]]
        assert dq.op_type == "DequantizeLinear" and q.op_type == "QuantizeLinear", key
        assert len(mm.input) == 2, f"{key} has a bias"
        w, s1, s2 = value(q.input[0]), value(q.input[1]), value(dq.input[1])
        assert all(a.i == axis for a in list(q.attribute) + list(dq.attribute) if a.name == "axis"), key
        # [out][in]: a MatMul's weight is [in][out], a 1x1 Conv's [out][in][1].
        w2 = w.T if axis == 1 else w.reshape(w.shape[0], -1)
        assert np.array_equal(s1, s2) and s1.shape == (w2.shape[0],), key
        b = weights.fp8(w2, s1[:, None])
        want = weights.ort_qdq([q, dq], [init[x] for x in list(q.input) + list(dq.input[1:]) if x in init],
                               dq.output[0])
        want2 = want.T if axis == 1 else want.reshape(want.shape[0], -1)
        if not np.array_equal(weights.decoded(b, s1[:, None]), want2):
            raise SystemExit(f"{key}: the FP8 bytes do not decode to ONNX Runtime's Q/DQ output")
        arrays["w" + key], arrays["s" + key] = np.ascontiguousarray(b), s1.astype(np.float32)

    attrs["eps"], attrs["norm_dtype"] = {}, {}
    for norm in NORMS:
        n = nodes[L + norm + "/LayerNormalization"]
        key = norm.replace("conv/", "conv_")
        wt, bs = value(n.input[1]), value(n.input[2])
        attrs["norm_dtype"][key] = str(wt.dtype)
        arrays["g_" + key], arrays["b_" + key] = wt.astype(np.float32), bs.astype(np.float32)
        eps = [a.f for a in n.attribute if a.name == "epsilon"]
        attrs["eps"][key] = float(eps[0]) if eps else 1e-5
        assert all(a.i == -1 for a in n.attribute if a.name == "axis"), norm
    dw = nodes[L + "conv/depthwise_conv/Conv"]
    w = value(dw.input[1])
    assert len(dw.input) == 2 and w.shape == (1024, 1, 9), w.shape
    arrays["wdw"], attrs["dw_dtype"] = w.reshape(1024, 9).astype(np.float32), str(w.dtype)

    quant = {n.input[0]: n for n in g.node if n.op_type == "QuantizeLinear"}
    for key, tensor in ({} if fp32 else ACTIVATIONS).items():
        q = quant[tensor]
        dq = next(n for n in g.node if n.op_type == "DequantizeLinear" and n.input[0] == q.output[0])
        s1, s2 = value(q.input[1]), value(dq.input[1])
        assert s1.shape == () and s1 == s2 and value(q.input[2]).view(np.uint8) == 0, key
        attrs["scales"][key] = float(s1)
    full = m if src == encoder else onnx.load(encoder, load_external_data=False)
    q = next((n for n in full.graph.node if n.op_type == "QuantizeLinear" and n.input[0] == OUT), None)
    if q is not None:
        t = next(t for t in full.graph.initializer if t.name == q.input[1])
        attrs["scales"]["out"] = float(numpy_helper.to_array(t))
    attrs["layer"] = layer
    attrs["half_ff1"] = float(value(nodes[L + "Mul"].input[1]))
    attrs["half_ff2"] = float(value(nodes[L + "Mul_1"].input[1]))
    attrs["conv_fill"] = float(value(nodes[L + "conv/Where"].input[1]))
    blob.save(dst, arrays, attrs)
    print({k: v for k, v in attrs.items()}, {k: (a.dtype.name, a.shape) for k, a in arrays.items()})


if __name__ == "__main__":
    main()
