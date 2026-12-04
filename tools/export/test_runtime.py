"""runtime.py and runtime_check.py on a small
package built here: two lookaheads, each an FP8 encoder of two layers with
the real graphs' node names and Q/DQ shapes, the fp32 encoder it was
quantised from and a greedy graph. The second lookahead's attention core is
unquantised, as the 80 ms graph's is. The check passes on the files
runtime.py writes and fails on their mutants.

    python -m unittest discover -s tools/export
"""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import runtime
import runtime_check
import seal

D, HEADS, DK, FF, K = 8, 2, 4, 16, 3
POS = 9
E, H, V = 6, 4, 5
BLANK = V - 1
LOOKAHEADS = {1: 160, 0: 80}
ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "crates/model/tests/fixtures/runtime-small.safetensors"
# The FP8 file runtime.build wrote of make_package(seed 0), as runtime.safetensors.
TODAY = Path(__file__).resolve().parent / "fixtures/runtime-small-fp8.safetensors"


class Builder:
    """One graph's nodes and initializers, named as the exports name them.
    With `widen`, an rng, each fp16 tensor is written as an fp32 one that
    rounds to it: the fp32 graph an FP8 graph's fp16 parameters came from."""

    def __init__(self, widen=None):
        self.nodes, self.inits, self.n = [], [], 0
        self.widen = widen

    def wide(self, a):
        return widened(a, self.widen) if self.widen is not None and a.dtype == np.float16 else a

    def init(self, name, a):
        self.inits.append(numpy_helper.from_array(self.wide(a), name))
        return name

    def const(self, a):
        self.n += 1
        name = f"/Constant_{self.n}_output_0"
        self.nodes.append(helper.make_node("Constant", [], [name], value=numpy_helper.from_array(self.wide(a)),
                                           name=f"/Constant_{self.n}"))
        return name

    def node(self, op, name, inputs, out=None, **attrs):
        out = out or f"{name}_output_0"
        self.nodes.append(helper.make_node(op, inputs, [out], name=name, **attrs))
        return out

    def model(self, inputs, outputs, opset=19):
        g = helper.make_graph(self.nodes, "g", inputs, outputs, self.inits)
        return helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])


def widened(a16, rng):
    """fp32 values that round to `a16` but are not it, each within 0.4 of
    the nearer fp16 gap; zeros stay zeros of their sign."""
    a = a16.astype(np.float32)
    up = np.nextafter(a16, np.float16(np.inf)).astype(np.float32) - a
    down = a - np.nextafter(a16, np.float16(-np.inf)).astype(np.float32)
    w = np.where(a16 == 0, a, a + rng.uniform(-0.4, 0.4, a.shape).astype(np.float32) * np.minimum(up, down))
    w = w.astype(np.float32).reshape(a16.shape)
    assert w.astype(np.float16).tobytes() == a16.tobytes()
    return w


# fp32 weights set in each product's weight of the fp32 graph past the cases
# weight() sets, and what the fp16 file holds of each: 1 + 3/2048 rounds up
# to the even 1 + 2/1024, where truncation gives 1 + 1/1024; -(1 + 1/2048)
# rounds to -1; values below the smallest subnormal, 2^-24, that round to
# nearest even to 0 are the smallest subnormal of their sign, as the FP8
# graph's export has them.
TIES = {5: (np.float32(1 + 3 * 2**-11), 1 + 2 * 2**-10), 6: (np.float32(-(1 + 2**-11)), -1.0),
        7: (np.float32(1e-8), 2.0**-24), 8: (np.float32(-(2.0**-25)), -(2.0**-24))}
# fp32 values and the fp16 bits both routes give them: to nearest even, but a
# nonzero value below the smallest subnormal is the smallest subnormal of its
# sign. Zero stays zero of its sign.
HALVES = [(1e-8, 0x0001), (-1e-8, 0x8001), (7.861452e-09, 0x0001), (2.0**-25, 0x0001), (-(2.0**-25), 0x8001),
          (2.0**-25 * (1 + 2.0**-23), 0x0001), (1.4 * 2.0**-24, 0x0001), (1.5 * 2.0**-24, 0x0002),
          (-1.6 * 2.0**-24, 0x8002), (2.0**-24, 0x0001), (0.0, 0x0000), (-0.0, 0x8000),
          (1 + 3 * 2**-11, 0x3C02), (6.103515625e-05, 0x0400), (65504.0, 0x7BFF), (np.float32(1e-45), 0x0001)]


def h16(*a):
    return np.array(a, dtype=np.float16).reshape(()) if len(a) == 1 else np.array(a, dtype=np.float16)


def weight(rng, shape):
    """Weights with the cases a quantiser gets wrong, where the channel
    scale is 1/2: 1.0625, an exact tie between 1 and 1.125 that rounds to
    the even 1; a tiny negative that rounds to -0; one past 448 that
    saturates."""
    w = (rng.standard_normal(shape) * 0.3).astype(np.float16)
    flat = w.reshape(-1)
    flat[:3] = [1.0625 * 0.5, -1e-5, 300.0]
    return w


def encoder(rng, scales, quantise_core=True, widen=None):
    """An FP8 encoder of two layers as ModelOpt writes the real one. `scales`
    draws each activation quantiser's scale. With `widen`, the fp32 encoder
    it was quantised from: the same parameters from `rng`, as fp32 values
    that round to them, and no quantisers."""
    b = Builder(widen)
    zero = np.zeros((), dtype=ml_dtypes.float8_e4m3fn)

    def qdq(tensor):
        if widen is not None:
            return tensor
        s = h16(scales.uniform(0.01, 0.5))
        q = b.node("QuantizeLinear", f"{tensor}_QuantizeLinear",
                   [tensor, b.init(f"{tensor}_scale", s), b.init(f"{tensor}_zero_point", zero)],
                   out=f"{tensor}_QuantizeLinear_Output")
        return b.node("DequantizeLinear", f"{tensor}_DequantizeLinear",
                      [q, b.init(f"{tensor}_scale_dq", s.copy()), b.init(f"{tensor}_zero_point_dq", zero.copy())],
                      out=f"{tensor}_DequantizeLinear_Output")

    counter = iter(range(8000, 9000))

    def wqdq(shape, axis, name=None):
        name = name or f"onnx::MatMul_{next(counter)}"
        w = weight(rng, shape)
        out_dim = shape[axis]
        if name.startswith("onnx") and out_dim == D:
            s = np.full(out_dim, 0.5, dtype=np.float16)
            # Layer 13's Q+v scale, 63/2048, and 4.25 of it: a tie that division
            # keeps (4.25, rounding to the even 4) and the product with the
            # reciprocal moves (4.2500005, rounding to 4.5).
            s[3] = 63 / 2048
            w[0, 3] = np.float16(4.25 * 63 / 2048)
        else:
            s = rng.uniform(0.01, 0.05, out_dim).astype(np.float16)
        if widen is not None:
            w32 = widened(w, widen)
            for i, (tie, _) in TIES.items():
                w32.reshape(-1)[i] = tie
            b.inits.append(numpy_helper.from_array(w32, name))
            return name
        zp = np.zeros(out_dim, dtype=ml_dtypes.float8_e4m3fn)
        q = b.node("QuantizeLinear", f"{name}_QuantizeLinear",
                   [b.init(name, w), b.init(f"{name}_scale_1", s), b.init(f"{name}_zero_point_1", zp)],
                   out=f"{name}_QuantizeLinear_Output", axis=axis)
        return b.node("DequantizeLinear", f"{name}_DequantizeLinear",
                      [q, b.init(f"{name}_scale_2", s.copy()), b.init(f"{name}_zero_point_2", zp.copy())],
                      out=f"{name}_DequantizeLinear_Output", axis=axis)

    def ln(prefix, param, x):
        g = b.init(f"{param}.weight", rng.standard_normal(D).astype(np.float16))
        bias = b.init(f"{param}.bias", rng.standard_normal(D).astype(np.float16))
        return b.node("LayerNormalization", f"{prefix}/LayerNormalization", [x, g, bias], axis=-1, epsilon=1e-5)

    # The pre-encoder, unquantised, and its lengths' arithmetic.
    x = "audio_signal"
    for i, (o, c) in enumerate([(4, 1), (4, 1), (4, 4)]):
        n = [0, 2, 3][i]
        x = b.node("Conv", f"/pre_encode/conv/conv.{n}/Conv",
                   [x, b.init(f"pre_encode.conv.{n}.weight", rng.standard_normal((o, c, 3, 3)).astype(np.float16)),
                    b.init(f"pre_encode.conv.{n}.bias", rng.standard_normal(o).astype(np.float16))])
    length = "length_f16"
    for op, v in [("Add", 2.0), ("Div", 2.0), ("Sub", 3.0)]:
        length = b.node(op, f"/pre_encode/conv/{op}", [length, b.const(h16(v))])
    length = b.node("Add", "/pre_encode/conv/Add_1", [length, b.const(h16(1.0))])
    x = b.node("Reshape", "/pre_encode/Reshape", [x, b.const(np.array([1, 1, 12], dtype=np.int64))])
    x = b.node("MatMul", "/pre_encode/out/MatMul", [x, b.init("onnx::MatMul_7000", rng.standard_normal((12, D)).astype(np.float16))])
    x = b.node("Add", "/pre_encode/out/Add", [b.init("pre_encode.out.bias", rng.standard_normal(D).astype(np.float16)), x])
    x = b.node("Slice", "/Slice", [x, b.const(np.array([0], dtype=np.int64)), b.const(np.array([2], dtype=np.int64))])
    x = qdq(x)
    pe = b.const(rng.standard_normal((1, POS, D)).astype(np.float16))
    pos = qdq(b.node("Slice", "/pos_enc/Slice", [pe, b.const(np.array([3], dtype=np.int64)), b.const(np.array([6], dtype=np.int64))]))

    for layer in range(2):
        p = f"/layers.{layer}/"
        m = f"layers.{layer}."
        half = lambda name, y: b.node("Mul", p + name, [y, b.const(h16(0.5))])  # noqa: E731
        # Feed forward 1.
        y = qdq(ln(p + "norm_feed_forward1", m + "norm_feed_forward1", x))
        y = b.node("MatMul", p + "feed_forward1/linear1/MatMul", [y, wqdq((D, FF), 1)])
        y = qdq(b.node("Mul", p + "feed_forward1/activation/Mul", [y, b.node("Sigmoid", p + "feed_forward1/activation/Sigmoid", [y])]))
        y = b.node("MatMul", p + "feed_forward1/linear2/MatMul", [y, wqdq((FF, D), 1)])
        res1 = qdq(b.node("Add", p + "Add", [x, qdq(half("Mul", y))]))
        # Attention.
        a = qdq(ln(p + "norm_self_att", m + "norm_self_att", res1))
        concat = qdq(b.node("Concat", p + ("self_attn/Concat" if layer == 0 else "self_attn/Concat_1"), ["cache", a], axis=1))
        core = qdq if quantise_core else (lambda t: t)
        q = b.node("Reshape", p + "self_attn/Reshape", [b.node("MatMul", p + "self_attn/linear_q/MatMul", [a, wqdq((D, D), 1)]),
                                                         b.const(np.array([1, 1, HEADS, DK], dtype=np.int64))])
        qu = core(b.node("Transpose", p + "self_attn/Transpose_1", [b.node(
            "Add", p + "self_attn/Add", [q, b.init(m + "self_attn.pos_bias_u", rng.standard_normal((HEADS, DK)).astype(np.float16))])]))
        qv = core(b.node("Transpose", p + "self_attn/Transpose_2", [b.node(
            "Add", p + "self_attn/Add_1", [q, b.init(m + "self_attn.pos_bias_v", rng.standard_normal((HEADS, DK)).astype(np.float16))])]))
        k = core(b.node("Transpose", p + "self_attn/Transpose_5", [b.node(
            "Reshape", p + "self_attn/Reshape_1", [b.node("MatMul", p + "self_attn/linear_k/MatMul", [concat, wqdq((D, D), 1)])])]))
        v = core(b.node("Transpose", p + "self_attn/Transpose", [b.node(
            "Reshape", p + "self_attn/Reshape_2", [b.node("MatMul", p + "self_attn/linear_v/MatMul", [concat, wqdq((D, D), 1)])])]))
        pp = core(b.node("Transpose", p + "self_attn/Transpose_3", [b.node(
            "Reshape", p + "self_attn/Reshape_3", [b.node("MatMul", p + "self_attn/linear_pos/MatMul", [pos, wqdq((D, D), 1)])])]))
        ac = core(b.node("MatMul", p + "self_attn/MatMul_1", [qu, k]))
        bd = b.node("MatMul", p + "self_attn/MatMul", [qv, pp])
        s = b.node("Div", p + "self_attn/Div", [b.node("Add", p + "self_attn/Add_2", [ac, bd]), b.const(h16(11.3125))])
        s = b.node("Softmax", p + "self_attn/Softmax", [b.node("Where", p + "self_attn/Where", ["mask", b.const(h16(-10000.0)), s])])
        prob = core(b.node("Where", p + "self_attn/Where_1", ["mask", b.const(h16(0.0)), s]))
        ctx = b.node("MatMul", p + "self_attn/MatMul_2", [prob, v])
        ctx = qdq(b.node("Reshape", p + "self_attn/Reshape_8", [b.node("Transpose", p + "self_attn/Transpose_6", [ctx])]))
        out = qdq(b.node("MatMul", p + "self_attn/linear_out/MatMul", [ctx, wqdq((D, D), 1)]))
        res2 = qdq(b.node("Add", p + "Add_1", [res1, out]))
        # Convolution.
        c = qdq(b.node("Transpose", p + "conv/Transpose", [ln(p + "norm_conv", m + "norm_conv", res2)]))
        c = b.node("Conv", p + "conv/pointwise_conv1/Conv", [c, wqdq((2 * D, D, 1), 0, name=m + "conv.pointwise_conv1.weight")])
        c = b.node("Where", p + "conv/Where", ["pad", b.const(h16(0.0)), b.node("Glu", p + "conv/glu", [c])])
        c = b.node("Conv", p + "conv/depthwise_conv/Conv",
                   [b.node("Concat", p + "conv/depthwise_conv/Concat_1", ["conv_cache", c], axis=2),
                    b.init(m + "conv.depthwise_conv.weight", rng.standard_normal((D, 1, K)).astype(np.float16))], group=D)
        c = ln(p + "conv/batch_norm", m + "conv.batch_norm", c)
        c = qdq(b.node("Mul", p + "conv/activation/Mul", [c, b.node("Sigmoid", p + "conv/activation/Sigmoid", [c])]))
        c = b.node("Conv", p + "conv/pointwise_conv2/Conv", [c, wqdq((D, D, 1), 0, name=m + "conv.pointwise_conv2.weight")])
        res3 = qdq(b.node("Add", p + "Add_2", [res2, b.node("Transpose", p + "conv/Transpose_2", [c])]))
        # Feed forward 2.
        y = qdq(ln(p + "norm_feed_forward2", m + "norm_feed_forward2", res3))
        y = b.node("MatMul", p + "feed_forward2/linear1/MatMul", [y, wqdq((D, FF), 1)])
        y = qdq(b.node("Mul", p + "feed_forward2/activation/Mul", [y, b.node("Sigmoid", p + "feed_forward2/activation/Sigmoid", [y])]))
        y = b.node("MatMul", p + "feed_forward2/linear2/MatMul", [y, wqdq((FF, D), 1)])
        y = b.node("Add", p + "Add_3", [res3, qdq(half("Mul_1", y))])
        x = ln(p + "norm_out", m + "norm_out", y)
        if layer == 0:
            x = qdq(x)
    kind = TensorProto.FLOAT16 if widen is None else TensorProto.FLOAT
    f16 = lambda name, shape: helper.make_tensor_value_info(name, kind, shape)  # noqa: E731
    return b.model([f16("audio_signal", None), f16("length_f16", None), f16("cache", None), f16("conv_cache", None),
                    helper.make_tensor_value_info("mask", TensorProto.BOOL, None),
                    helper.make_tensor_value_info("pad", TensorProto.BOOL, None)],
                   [f16(x, None), f16(length, None)])


def greedy(rng, frames=2, symbols=2):
    """A greedy graph as package.py exports it: its products repeated for
    every frame and symbol, the prediction network's LSTMs per symbol."""
    b = Builder()
    w = {"enc": b.init("onnx::MatMul_100", rng.standard_normal((E, H)).astype(np.float32)),
         "pred": b.init("onnx::MatMul_101", rng.standard_normal((H, H)).astype(np.float32)),
         "out": b.init("onnx::MatMul_102", rng.standard_normal((H, V)).astype(np.float32))}
    bias = {"enc": b.init("joint.enc.bias", rng.standard_normal(H).astype(np.float32)),
            "pred": b.init("joint.pred.bias", rng.standard_normal(H).astype(np.float32)),
            "out": b.init("joint.joint_net.2.bias", rng.standard_normal(V).astype(np.float32))}
    embed = b.init("decoder.prediction.embed.weight", rng.standard_normal((V, H)).astype(np.float32))
    lstm = [[b.init(f"onnx::LSTM_{200 + 10 * layer + i}", rng.standard_normal(shape).astype(np.float32))
             for i, shape in enumerate([(1, 4 * H, H), (1, 4 * H, H), (1, 8 * H)])] for layer in range(2)]
    alias = b.node("Identity", "/Identity", [w["out"]])
    f = b.node("Add", "/enc/Add", [bias["enc"], b.node("MatMul", "/enc/MatMul", ["enc", w["enc"]])])
    g = "g"
    for k in range(frames * symbols):
        sfx = f"_{k}" if k else ""
        pr = b.node("Add", f"/pred{sfx}/Add", [bias["pred"], b.node("MatMul", f"/pred{sfx}/MatMul", [g, w["pred"]])])
        z = b.node("Relu", f"/joint_net{sfx}/joint_net.0/Relu", [b.node("Add", f"/joint{sfx}/Add", [f, pr])])
        logits = b.node("Add", f"/joint_net{sfx}/joint_net.2/Add",
                        [bias["out"], b.node("MatMul", f"/joint_net{sfx}/joint_net.2/MatMul", [z, alias if k % 2 else w["out"]])])
        y = b.node("ArgMax", f"/ArgMax{sfx}", [logits], axis=-1)
        b.node("Equal", f"/Equal{sfx}", [y, b.const(np.array(BLANK, dtype=np.int64))])
        e = b.node("Transpose", f"/Transpose{sfx}_3", [b.node("Gather", f"/embed{sfx}/Gather", [embed, y])])
        l0 = b.node("LSTM", f"/dec_rnn/lstm{sfx}/LSTM", [e, *lstm[0], "", "h0", "c0"], out=f"/dec_rnn/lstm{sfx}/LSTM_output_0",
                    hidden_size=H)
        l0 = b.node("Squeeze", f"/dec_rnn/lstm{sfx}/Squeeze", [l0])
        g = b.node("LSTM", f"/dec_rnn/lstm{sfx}/LSTM_1", [l0, *lstm[1], "", "h1", "c1"], hidden_size=H)
    f32 = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, None)  # noqa: E731
    return b.model([f32("enc"), f32("g"), f32("h0"), f32("c0"), f32("h1"), f32("c1")], [f32(g)], opset=17)


def make_package(out: Path, seed=0, differ=None, fp8=True):
    """The two lookaheads' graphs and meta.json, sealed as fp8.py leaves a
    package, or as package.py does without `fp8`. `differ`, a lookahead,
    gets weights of its own."""
    lookaheads = []
    for right, ms in LOOKAHEADS.items():
        own = 100 if right == differ else 0
        look = {"lookahead_ms": ms, "right": right, "encoder": f"encoder-r{right}.onnx"}
        onnx.save_model(encoder(np.random.default_rng(seed + own), None, widen=np.random.default_rng(seed + 2000 + own)),
                        str(out / look["encoder"]), save_as_external_data=True, all_tensors_to_one_file=True,
                        location=f"encoder-r{right}.data", size_threshold=64)
        if fp8:
            look["encoder_fp8"] = f"encoder-r{right}.fp8.onnx"
            onnx.save_model(encoder(np.random.default_rng(seed + own), np.random.default_rng(1000 + right), quantise_core=right != 0),
                            str(out / look["encoder_fp8"]), save_as_external_data=True,
                            all_tensors_to_one_file=True, location=f"encoder-r{right}.fp8.data", size_threshold=64)
        look["greedy"] = f"greedy-r{right}.onnx"
        onnx.save_model(greedy(np.random.default_rng(seed + 7 + own)), str(out / look["greedy"]))
        lookaheads.append(look)
    meta = {"decoder": {"blank": BLANK, "symbols": 2, "pred_hidden": H, "pred_layers": 2, "enc_dim": E},
            "lookaheads": lookaheads}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    seal.seal(out)


class Built(unittest.TestCase):
    """make_package's package in a directory of its own, and the files built of it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        make_package(self.out)

    def tearDown(self):
        self.tmp.cleanup()

    def built(self, precision="fp8"):
        meta = json.loads((self.out / "meta.json").read_text())
        return runtime.build(self.out, meta, precision)

    def failures_of(self, mutate, metadata_of=lambda m: m, precision="fp8"):
        arrays, metadata = self.built(precision)
        mutate(arrays)
        path = self.out / "mutant.safetensors"
        runtime.save(path, arrays, metadata_of(metadata))
        return runtime_check.failures(self.out, path, precision)

    def edit_graph(self, name, change):
        """One graph changed in place, its weights where they were."""
        path = self.out / name
        m = onnx.load(str(path))
        change(m.graph)
        data = name.replace(".onnx", ".data")
        if (self.out / data).exists():
            onnx.save_model(m, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location=data,
                            size_threshold=64)
        else:
            onnx.save_model(m, str(path))

    def written(self, precision="fp8"):
        """A file the writer wrote, before any graph edit."""
        arrays, metadata = self.built(precision)
        path = self.out / f"written.{precision}.safetensors"
        runtime.save(path, arrays, metadata)
        return path


class Package(Built):
    def test_a_package_whose_file_fails_the_check_is_refused_and_left_as_it_was(self):
        build = runtime.build

        for bad in runtime.FILES:
            def transposed(package, meta, precision):
                arrays, metadata = build(package, meta, precision)
                if precision == bad:
                    w = arrays["layers.0.self_attn.linear_q.weight"]
                    arrays["layers.0.self_attn.linear_q.weight"] = np.ascontiguousarray(w.T)
                return arrays, metadata

            with mock.patch.object(runtime, "build", transposed), self.assertRaisesRegex(SystemExit, "linear_q.weight"):
                runtime.package(self.out)
            self.assertEqual([name for name in runtime.FILES.values() if (self.out / name).exists()], [], bad)
            self.assertNotIn("runtime", json.loads((self.out / "meta.json").read_text()), bad)

    def test_a_graph_tensor_in_no_array_fails_the_check(self):
        path = self.written()

        def stray(g):
            g.initializer.append(numpy_helper.from_array(np.ones(D, dtype=np.float16), "layers.0.stray"))
            g.node.append(helper.make_node("Mul", ["/layers.0/Add_output_0", "layers.0.stray"], ["stray"], name="/layers.0/stray"))
        self.edit_graph("encoder-r1.fp8.onnx", stray)
        self.assertIn("R=1: encoder-r1.fp8.onnx: layers.0.stray is in no array", runtime_check.failures(self.out, path, "fp8"))

    def test_sources_must_name_every_graph_read_with_its_hash(self):
        def without(m):
            s = json.loads(m["sources"])
            del s["greedy-r0.onnx"]
            return {**m, "sources": json.dumps(s)}

        def wrong(m):
            s = json.loads(m["sources"])
            s["encoder-r1.fp8.data"] = "0" * 64
            return {**m, "sources": json.dumps(s)}

        def extra(m):
            s = json.loads(m["sources"])
            s["encoder-r6.fp8.onnx"] = "0" * 64
            return {**m, "sources": json.dumps(s)}

        keep = lambda a: None  # noqa: E731
        self.assertIn("metadata: sources lack greedy-r0.onnx", self.failures_of(keep, without))
        self.assertIn("metadata: encoder-r1.fp8.data's SHA-256 is not the file's", self.failures_of(keep, wrong))
        self.assertIn("metadata: sources name encoder-r6.fp8.onnx, which no lookahead reads", self.failures_of(keep, extra))
        self.assertIn("metadata: no sources", self.failures_of(keep, lambda m: {"format": m["format"]}))

    def scale_edit(self, tensor, change):
        """`change` applied to the initializer named `tensor` in R=1's encoder."""
        def apply(g):
            (t,) = [t for t in g.initializer if t.name == tensor]
            t.CopyFrom(numpy_helper.from_array(change(numpy_helper.to_array(t)), tensor))
        self.edit_graph("encoder-r1.fp8.onnx", apply)

    def test_a_dequantiser_scale_off_by_one_ulp_fails_the_check_and_the_writer(self):
        path = self.written()
        self.scale_edit("/layers.1/Add_1_output_0_scale_dq", lambda a: np.nextafter(a, np.float16(1)))
        self.assertIn("R=1: /layers.1/Add_1_output_0: Q and DQ scales differ or a zero point is not 0",
                      runtime_check.failures(self.out, path, "fp8"))
        with self.assertRaisesRegex(SystemExit, "/layers.1/Add_1_output_0"):
            self.built()

    def test_a_nonzero_zero_point_fails_the_check_and_the_writer(self):
        path = self.written()
        self.scale_edit("/layers.0/self_attn/Reshape_8_output_0_zero_point",
                        lambda a: np.array(0.5, dtype=ml_dtypes.float8_e4m3fn))
        self.assertIn("R=1: /layers.0/self_attn/Reshape_8_output_0: Q and DQ scales differ or a zero point is not 0",
                      runtime_check.failures(self.out, path, "fp8"))
        with self.assertRaisesRegex(SystemExit, "/layers.0/self_attn/Reshape_8_output_0"):
            self.built()

    def test_a_weight_zero_point_or_dequantiser_scale_that_differs_is_refused_by_the_writer(self):
        name = "layers.0.conv.pointwise_conv2.weight"
        self.scale_edit(f"{name}_zero_point_2", lambda a: np.full(a.shape, 0.5, dtype=ml_dtypes.float8_e4m3fn))
        with self.assertRaisesRegex(SystemExit, name):
            self.built()
        make_package(self.out)
        self.scale_edit(f"{name}_scale_2", lambda a: np.nextafter(a, np.float16(1)))
        with self.assertRaisesRegex(SystemExit, name):
            self.built()

    def test_a_greedy_graph_comparing_with_another_blank_fails_the_check(self):
        path = self.written()

        def blank(g):
            for n in g.node:
                if n.op_type == "Constant" and numpy_helper.to_array(n.attribute[0].t).dtype == np.int64 \
                        and int(numpy_helper.to_array(n.attribute[0].t)) == BLANK:
                    n.attribute[0].t.CopyFrom(numpy_helper.from_array(np.array(BLANK - 1, dtype=np.int64)))
                    return
        self.edit_graph("greedy-r0.onnx", blank)
        self.assertIn(f"greedy: /Equal compares with {BLANK - 1}, not the blank {BLANK}", runtime_check.failures(self.out, path, "fp8"))

    def test_the_file_holds_each_kind_of_parameter_in_its_layout(self):
        arrays, metadata = self.built()
        fp8 = np.dtype(ml_dtypes.float8_e4m3fn)
        self.assertEqual((arrays["layers.0.feed_forward1.linear1.weight"].dtype, arrays["layers.0.feed_forward1.linear1.weight"].shape),
                         (fp8, (FF, D)))
        self.assertEqual(arrays["layers.1.conv.pointwise_conv1.weight"].shape, (2 * D, D))
        self.assertEqual(arrays["layers.0.feed_forward1.linear1.scale"].dtype, np.float16)
        self.assertEqual(arrays["layers.0.conv.depthwise_conv.weight"].shape, (D, K))
        self.assertEqual(arrays["pre_encode.conv.0.weight"].shape, (4, 1, 3, 3))
        self.assertEqual(arrays["pre_encode.out.weight"].shape, (D, 12))
        self.assertEqual(arrays["pos_enc.pe"].shape, (POS, D))
        self.assertEqual(float(arrays["layers.1.self_attn.div"]), 11.3125)
        self.assertEqual(float(arrays["layers.1.self_attn.fill"]), -10000.0)
        self.assertEqual(float(arrays["layers.1.feed_forward2.half"]), 0.5)
        self.assertEqual(arrays["layers.0.norm_out.eps"].dtype, np.float32)
        self.assertEqual(arrays["joint.enc.weight"].shape, (H, E))
        self.assertEqual(arrays["decoder.lstm.1.b"].shape, (8 * H,))
        # One copy of the weights; each lookahead's scales by role, the
        # 80 ms graph's without its attention core.
        self.assertFalse(any(k.startswith("r1.") and "linear" in k for k in arrays))
        self.assertIn("r1.layers.0.q_u", arrays)
        self.assertNotIn("r0.layers.0.q_u", arrays)
        self.assertIn("r0.layers.0.ctx", arrays)
        self.assertIn("r1.layers.0.out", arrays)
        self.assertNotIn("r1.layers.1.out", arrays)
        self.assertEqual(json.loads(metadata["sources"]).keys(), {"encoder-r1.fp8.onnx", "encoder-r1.fp8.data", "greedy-r1.onnx",
                                                                  "encoder-r0.fp8.onnx", "encoder-r0.fp8.data", "greedy-r0.onnx"})

    def test_fp8_bytes_keep_ties_negative_zero_and_saturation_as_quantize_linear_does(self):
        arrays, _ = self.built()
        w = arrays["layers.0.self_attn.linear_q.weight"].view(np.uint8)
        # The graph's [in][out] weight's first row is the file's first column.
        self.assertEqual([int(w[0, 0]), int(w[1, 0]), int(w[2, 0]), int(w[3, 0])], [0x38, 0x80, 0x7E, 0x48])

    def test_a_transposed_square_weight_fails(self):
        def mutate(a):
            a["layers.0.self_attn.linear_q.weight"] = np.ascontiguousarray(a["layers.0.self_attn.linear_q.weight"].T)
        self.assertIn("layers.0.self_attn.linear_q.weight", " ".join(self.failures_of(mutate)))

    def test_swapped_layers_fail(self):
        def mutate(a):
            for k in [k for k in a if k.startswith("layers.0.")]:
                other = "layers.1." + k[len("layers.0."):]
                a[k], a[other] = a[other], a[k]
        failed = " ".join(self.failures_of(mutate))
        self.assertIn("layers.0.feed_forward1.linear1.weight", failed)
        self.assertIn("layers.1.norm_out.weight", failed)

    def test_one_lookaheads_scales_written_as_anothers_fail(self):
        def mutate(a):
            for k in [k for k in a if k.startswith("r0.")]:
                a[k] = a["r1." + k[3:]]
        self.assertIn("r0.layers.0.ctx", " ".join(self.failures_of(mutate)))

    def test_a_missing_or_extra_array_fails(self):
        self.assertIn("layers.1.self_attn.pos_bias_v", " ".join(self.failures_of(lambda a: a.pop("layers.1.self_attn.pos_bias_v"))))

        def extra(a):
            a["layers.0.bogus"] = np.zeros(2, dtype=np.float16)
        self.assertIn("layers.0.bogus", " ".join(self.failures_of(extra)))

    def test_lookaheads_with_different_weights_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_package(Path(tmp), differ=0)
            for precision in runtime.FILES:
                with self.assertRaisesRegex(SystemExit, "differ"):
                    runtime.build(Path(tmp), json.loads((Path(tmp) / "meta.json").read_text()), precision)

    def test_a_parameter_of_no_known_kind_is_refused(self):
        path = self.out / "encoder-r1.fp8.onnx"
        m = onnx.load(str(path))
        m.graph.initializer.append(numpy_helper.from_array(np.ones(D, dtype=np.float16), "layers.0.stray"))
        m.graph.node.append(helper.make_node("Mul", ["/layers.0/Add_output_0", "layers.0.stray"], ["stray"], name="/layers.0/stray"))
        onnx.save_model(m, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                        location="encoder-r1.fp8.data", size_threshold=64)
        with self.assertRaisesRegex(SystemExit, "layers.0.stray"):
            self.built()

    def test_a_quantiser_with_no_role_is_refused(self):
        path = self.out / "encoder-r1.fp8.onnx"
        m = onnx.load(str(path))
        zero = np.zeros((), dtype=ml_dtypes.float8_e4m3fn)
        m.graph.initializer.extend([numpy_helper.from_array(h16(0.1), "stray_s"), numpy_helper.from_array(zero, "stray_z")])
        m.graph.node.append(helper.make_node("QuantizeLinear", ["/layers.0/self_attn/Add_2_output_0", "stray_s", "stray_z"],
                                             ["stray_q"], name="/layers.0/stray_QuantizeLinear"))
        onnx.save_model(m, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                        location="encoder-r1.fp8.data", size_threshold=64)
        with self.assertRaisesRegex(SystemExit, "Add_2_output_0"):
            self.built()

    def test_roles_by_structure_and_by_name_must_agree(self):
        """The check finds activation roles by the graph's tensor names, the
        writer by its structure: a graph whose names lie fails."""
        path = self.out / "encoder-r1.fp8.onnx"
        m = onnx.load(str(path))
        swap = {"/layers.1/self_attn/Transpose_1_output_0": "/layers.1/self_attn/Transpose_2_output_0",
                "/layers.1/self_attn/Transpose_2_output_0": "/layers.1/self_attn/Transpose_1_output_0"}
        for n in m.graph.node:
            n.input[:] = [swap.get(i, i) for i in n.input]
            n.output[:] = [swap.get(o, o) for o in n.output]
        onnx.save_model(m, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                        location="encoder-r1.fp8.data", size_threshold=64)
        arrays, metadata = self.built()
        runtime.save(self.out / "lying.safetensors", arrays, metadata)
        self.assertIn("r1.layers.1.q_u", " ".join(runtime_check.failures(self.out, self.out / "lying.safetensors", "fp8")))


class Precisions(Built):
    """A file a precision, each standing alone:
    FP8 from the FP8 graphs, fp16 from the fp32 graphs, both with the same
    fp16 parameters and greedy search's weights."""

    def meta(self):
        return json.loads((self.out / "meta.json").read_text())

    def fp32(self, right, name):
        """The fp32 graph's initializer `name` at lookahead `right`, or the
        weight of its product node `name`."""
        g = onnx.load(str(self.out / f"encoder-r{right}.onnx")).graph
        init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        node = {n.name: n for n in g.node}.get(name)
        return init[node.input[1]] if node else init[name]

    def edit_both_fp32(self, change):
        """`change` applied to each lookahead's fp32 graph, its weights where
        they were, and the package sealed again."""
        for right in LOOKAHEADS:
            self.edit_graph(f"encoder-r{right}.onnx", change)
        seal.seal(self.out)

    def test_the_fp8_file_holds_the_arrays_the_runtime_file_held(self):
        arrays, metadata = self.built("fp8")
        today, _ = runtime.load(TODAY)
        self.assertEqual(len(today), 200)
        self.assertEqual(runtime.same(arrays, today), [])
        self.assertEqual(metadata["precision"], "fp8")

    def test_the_fp16_file_holds_the_fp32_graphs_parameters_rounded_to_fp16(self):
        arrays, metadata = self.built("fp16")
        w = arrays["layers.0.feed_forward1.linear1.weight"]
        self.assertEqual((w.dtype, w.shape), (np.dtype(np.float16), (FF, D)))
        graph = self.fp32(1, "/layers.0/feed_forward1/linear1/MatMul")
        self.assertEqual(graph.dtype, np.float32)
        # The graph's [in][out] weight's first row is the file's first column:
        # to nearest even but at TIES, which hold what each case gives.
        want = np.ascontiguousarray(graph.T).astype(np.float16)
        for i, (_, value) in TIES.items():
            want[i, 0] = value
        self.assertEqual(w.tobytes(), want.tobytes())
        self.assertEqual([float(w[i, 0]) for i in TIES], [want for _, want in TIES.values()])
        self.assertEqual(arrays["layers.1.conv.pointwise_conv1.weight"].shape, (2 * D, D))
        norm = arrays["layers.0.norm_out.weight"]
        self.assertEqual(norm.tobytes(), self.fp32(1, "layers.0.norm_out.weight").astype(np.float16).tobytes())
        self.assertEqual(float(arrays["layers.1.self_attn.div"]), 11.3125)
        self.assertEqual(arrays["layers.0.norm_out.eps"].dtype, np.float32)
        self.assertEqual(arrays["decoder.lstm.1.b"].dtype, np.float32)
        self.assertEqual([k for k in arrays if re.match(r"r\d+\.", k) or k.endswith(".scale")], [])
        self.assertEqual(metadata["precision"], "fp16")
        self.assertEqual(json.loads(metadata["sources"]).keys(), {"encoder-r1.onnx", "encoder-r1.data", "greedy-r1.onnx",
                                                                  "encoder-r0.onnx", "encoder-r0.data", "greedy-r0.onnx"})
        self.assertEqual(runtime_check.failures(self.out, self.written("fp16"), "fp16"), [])

    def test_the_files_share_every_array_but_the_fp8_products_their_scales_and_the_quantisers(self):
        fp8, _ = self.built("fp8")
        fp16, _ = self.built("fp16")
        products = {k for k, a in fp8.items() if a.dtype == runtime.FP8}
        scales = {k.removesuffix(".weight") + ".scale" for k in products}
        quantisers = {k for k in fp8 if re.match(r"r\d+\.", k)}
        self.assertEqual((len(products), len(quantisers)), (22, 80))
        self.assertEqual(fp16.keys(), fp8.keys() - scales - quantisers)
        shared = fp16.keys() - products
        self.assertEqual(runtime.same({k: fp8[k] for k in shared}, {k: fp16[k] for k in shared}), [])
        self.assertEqual({k for k in products if (fp16[k].dtype, fp16[k].shape) != (np.dtype(np.float16), fp8[k].shape)}, set())

    def test_an_fp16_file_without_an_fp8_files_product_or_with_it_in_another_shape_is_unshared(self):
        """runtime_check holds the fp16 file to the fp32 graphs alone: that it
        has every product of the FP8 file, at its shape, is unshared's."""
        fp8, _ = self.built("fp8")
        fp16, _ = self.built("fp16")
        self.assertEqual(runtime.unshared(fp8, fp16), [])
        key = "layers.1.self_attn.linear_k.weight"
        self.assertEqual(runtime.unshared(fp8, {k: a for k, a in fp16.items() if k != key}), [key])
        self.assertEqual(runtime.unshared(fp8, {**fp16, key: np.ascontiguousarray(fp16[key][:, :-1])}), [key])
        self.assertEqual(runtime.unshared(fp8, {**fp16, key: fp16[key].astype(np.float32)}), [key])

    def test_the_writer_and_the_check_round_each_case_alike_by_their_own_routes(self):
        a = np.array([x for x, _ in HALVES], dtype=np.float32)
        want = [bits for _, bits in HALVES]
        self.assertEqual([int(b) for b in runtime.half(a).view(np.uint16)], want)
        self.assertEqual([int(b) for b in runtime_check.half(a, {}).view(np.uint16)], want)
        scalar = np.array(-1e-8, dtype=np.float32)
        self.assertEqual((runtime.half(scalar).shape, int(runtime.half(scalar).view(np.uint16))), ((), 0x8001))
        self.assertEqual(int(runtime_check.half(scalar, {}).view(np.uint16)), 0x8001)

    def test_a_shared_parameter_below_the_smallest_subnormal_is_one_set_of_bytes_in_both_files(self):
        """The probe's case on the real package: the fp32 graph's 7.9e-9 that
        the FP8 graph holds as the smallest subnormal."""
        name = "layers.0.norm_out.bias"

        def at(values):
            def change(g):
                (t,) = [t for t in g.initializer if t.name == name]
                a = numpy_helper.to_array(t).copy()
                a[1:3] = values
                t.CopyFrom(numpy_helper.from_array(a.astype(a.dtype), t.name))
            return change

        self.edit_both_fp32(at([7.861452e-09, -(2.0**-25)]))
        for right in LOOKAHEADS:
            self.edit_graph(f"encoder-r{right}.fp8.onnx", at(np.array([0x0001, 0x8001], dtype=np.uint16).view(np.float16)))
        seal.seal(self.out)
        runtime.package(self.out)
        for precision, file in runtime.FILES.items():
            arrays, _ = runtime.load(self.out / file)
            self.assertEqual([int(b) for b in arrays[name][1:3].view(np.uint16)], [0x0001, 0x8001], precision)

    def test_a_calibrated_package_gains_both_files_by_precision_and_its_manifest_names_fp8(self):
        runtime.package(self.out)
        meta = self.meta()
        self.assertEqual(meta["runtime"], {"fp8": "runtime.fp8.safetensors", "fp16": "runtime.fp16.safetensors"})
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["precision"], "fp8")
        for precision, name in meta["runtime"].items():
            self.assertEqual(manifest["files"][name]["sha256"], seal.sha256(self.out / name))
            self.assertEqual(runtime_check.failures(self.out, self.out / name, precision), [], precision)
        self.assertFalse((self.out / "runtime.safetensors").exists())

    def test_a_package_without_fp8_graphs_gains_the_fp16_file_alone_and_its_manifest_names_fp16(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            make_package(out, fp8=False)
            runtime.package(out)
            meta = json.loads((out / "meta.json").read_text())
            self.assertEqual(meta["runtime"], {"fp16": "runtime.fp16.safetensors"})
            self.assertEqual(json.loads((out / "manifest.json").read_text())["precision"], "fp16")
            self.assertEqual(sorted(p.name for p in out.glob("runtime*")), ["runtime.fp16.safetensors"])
            self.assertEqual(runtime_check.failures(out, out / "runtime.fp16.safetensors", "fp16"), [])

    def test_an_fp16_file_one_ulp_off_in_one_element_fails_the_check(self):
        for key in ("layers.1.self_attn.linear_v.weight", "layers.0.norm_conv.weight", "layers.1.feed_forward1.half",
                    "pos_enc.pe", "pre_encode.out.weight"):
            def mutate(a):
                flat = a[key].copy().reshape(-1)
                flat[-1] = np.nextafter(flat[-1], np.float16(np.inf))
                a[key] = flat.reshape(a[key].shape)
            self.assertIn(f"{key}: not equal to", " ".join(self.failures_of(mutate, precision="fp16")), key)

    def test_a_file_checked_as_the_other_precision_fails(self):
        self.assertIn("metadata: precision fp16, not fp8", runtime_check.failures(self.out, self.written("fp16"), "fp8"))
        self.assertIn("metadata: precision fp8, not fp16", runtime_check.failures(self.out, self.written("fp8"), "fp16"))

    def test_a_parameter_the_fp8_graph_holds_otherwise_than_the_fp32_graph_rounded_is_refused(self):
        def moved(g):
            (t,) = [t for t in g.initializer if t.name == "layers.0.norm_out.weight"]
            a = numpy_helper.to_array(t).copy()
            a[0] = np.nextafter(np.nextafter(a[0].astype(np.float16), np.float16(np.inf)), np.float16(np.inf))
            t.CopyFrom(numpy_helper.from_array(a, t.name))
        self.edit_both_fp32(moved)
        with self.assertRaisesRegex(SystemExit, "layers.0.norm_out.weight"):
            runtime.package(self.out)
        self.assertEqual(sorted(p.name for p in self.out.glob("runtime*")), [])
        self.assertNotIn("runtime", self.meta())

    def test_an_fp32_parameter_past_fp16s_range_is_refused(self):
        nodes = {n.name: n for n in onnx.load(str(self.out / "encoder-r1.onnx")).graph.node}
        name = nodes["/layers.0/self_attn/linear_q/MatMul"].input[1]

        def past(g):
            (t,) = [t for t in g.initializer if t.name == name]
            a = numpy_helper.to_array(t).copy()
            a[0, 0] = 70000.0
            t.CopyFrom(numpy_helper.from_array(a, t.name))
        self.edit_both_fp32(past)
        with self.assertRaisesRegex(SystemExit, "layers.0.self_attn.linear_q.weight"):
            self.built("fp16")


class Layout(unittest.TestCase):
    def test_round_trip_aligned_by_element_size(self):
        arrays = fixture_arrays()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.safetensors"
            runtime.save(path, arrays, {"format": runtime.FORMAT})
            got, metadata = runtime.load(path)
            raw = path.read_bytes()
        self.assertEqual(metadata, {"format": runtime.FORMAT})
        self.assertEqual(got.keys(), arrays.keys())
        for k, a in arrays.items():
            self.assertEqual((got[k].dtype, got[k].shape, got[k].tobytes()), (a.dtype, a.shape, a.tobytes()), k)
        n = int.from_bytes(raw[:8], "little")
        self.assertEqual(n % 8, 0)
        header = json.loads(raw[8:8 + n])
        spans = sorted(v["data_offsets"] for k, v in header.items() if k != "__metadata__")
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], len(raw) - 8 - n)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(spans, spans[1:])))
        for k, v in header.items():
            if k != "__metadata__":
                self.assertEqual((8 + n + v["data_offsets"][0]) % arrays[k].dtype.itemsize, 0, k)

    def test_the_rust_readers_fixture_is_what_save_writes(self):
        """crates/model's tests read this file; it must be what the writer
        writes."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.safetensors"
            runtime.save(path, fixture_arrays(), {"format": runtime.FORMAT, "note": "crates/model's reader fixture"})
            self.assertEqual(path.read_bytes(), FIXTURE.read_bytes())


def fixture_arrays():
    return {
        "w8": np.array([[1.0, -2.0], [0.5, 448.0], [-0.0, 3.0]], dtype=np.float32).astype(ml_dtypes.float8_e4m3fn),
        "h": np.array([1.0, -2.5, 65504.0], dtype=np.float16),
        "scalar": np.array(11.3125, dtype=np.float16),
        "f": np.arange(6, dtype=np.float32).reshape(2, 3) / 4,
        "one": np.array([7.0], dtype=np.float32),
    }


if __name__ == "__main__":
    unittest.main()
