"""A tiny encoder and greedy graph with the real graphs' inputs and outputs,
for testing crates/backend-ort on ONNX Runtime's CPU provider.

The names, the batch dimension and the roles match the package's encoder and
greedy graphs; the sizes are small and the arithmetic is a stand-in that
carries state from step to step. Every value is a max, a sum of two, or a
single float operation with any multiplier a power of two, so the Rust model
in crates/backend-ort/src/tests.rs reproduces it bit for bit.

    python3 tools/fixtures/tiny_graphs.py crates/backend-ort/tests/fixtures

Encoder, per row b:
    m = max(audio_signal[b])
    cache_last_channel_next = cache_last_channel * 0.5 + m
    cache_last_time_next = cache_last_time * 0.25 + m
    cache_last_channel_next_len = cache_last_channel_len + 1
    outputs[b, d, f] = ((m + max(cache_last_channel[b])) + max(cache_last_time[b]))
                       + float(len) + (d * 0.25 + f * 0.125)
    encoded_lengths = FRAMES

Greedy, per row b and frame f:
    v = ((enc[b, 0, f] + (g[b, 0] + g[b, 1])) + (h[b, 0, 0] + h[b, 0, 1])) + (c[b, 0, 0] + c[b, 0, 1])
    tokens[b, f, 0] = floor(abs(v) * 16) mod 997, tokens[b, f, s > 0] = BLANK
    g_next = g + enc[b, 0, FRAMES - 1]
    h_next = h * 0.5 + enc[b, 0, 0]
    c_next = c * 0.25 + enc[b, 0, FRAMES - 1]
    saturated = false

Every state input reaches a token, so a row bound, copied or started wrong
in any one of them changes what the row emits.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

N_MELS, WINDOW, FRAMES = 128, 25, 2
LAYERS, CONTEXT, DIM, TIME = 2, 3, 4, 2
ENC_DIM, HIDDEN, PRED_LAYERS, SYMBOLS = 3, 2, 1, 3
BLANK, VOCAB = 1024, 997
OPSET = 17


def const(name, value, dtype):
    return numpy_helper.from_array(np.array(value, dtype=dtype), name)


def encoder() -> onnx.ModelProto:
    f32, i64 = TensorProto.FLOAT, TensorProto.INT64
    inputs = [
        helper.make_tensor_value_info("audio_signal", f32, ["batch", N_MELS, WINDOW]),
        helper.make_tensor_value_info("length", i64, ["batch"]),
        helper.make_tensor_value_info("cache_last_channel", f32, ["batch", LAYERS, CONTEXT, DIM]),
        helper.make_tensor_value_info("cache_last_time", f32, ["batch", LAYERS, DIM, TIME]),
        helper.make_tensor_value_info("cache_last_channel_len", i64, ["batch"]),
    ]
    outputs = [
        helper.make_tensor_value_info("outputs", f32, ["batch", ENC_DIM, FRAMES]),
        helper.make_tensor_value_info("encoded_lengths", i64, ["batch"]),
        helper.make_tensor_value_info("cache_last_channel_next", f32, ["batch", LAYERS, CONTEXT, DIM]),
        helper.make_tensor_value_info("cache_last_time_next", f32, ["batch", LAYERS, DIM, TIME]),
        helper.make_tensor_value_info("cache_last_channel_next_len", i64, ["batch"]),
    ]
    grid = (np.arange(ENC_DIM)[:, None] * 0.25 + np.arange(FRAMES)[None, :] * 0.125).astype("float32")
    inits = [
        const("half", 0.5, "float32"),
        const("quarter", 0.25, "float32"),
        const("one_i", 1, "int64"),
        const("grid", grid, "float32"),
        const("frames", [FRAMES], "int64"),
        const("shape_b111", [-1, 1, 1, 1], "int64"),
        const("shape_b11", [-1, 1, 1], "int64"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["audio_signal"], ["m3"], axes=[1, 2], keepdims=1),
        helper.make_node("Reshape", ["m3", "shape_b111"], ["m4"]),
        helper.make_node("Mul", ["cache_last_channel", "half"], ["ch_half"]),
        helper.make_node("Add", ["ch_half", "m4"], ["cache_last_channel_next"]),
        helper.make_node("Mul", ["cache_last_time", "quarter"], ["tm_quarter"]),
        helper.make_node("Add", ["tm_quarter", "m4"], ["cache_last_time_next"]),
        helper.make_node("Add", ["cache_last_channel_len", "one_i"], ["cache_last_channel_next_len"]),
        helper.make_node("ReduceMax", ["cache_last_channel"], ["chmax4"], axes=[1, 2, 3], keepdims=1),
        helper.make_node("Reshape", ["chmax4", "shape_b11"], ["chmax"]),
        helper.make_node("Add", ["m3", "chmax"], ["with_ch"]),
        helper.make_node("ReduceMax", ["cache_last_time"], ["tmmax4"], axes=[1, 2, 3], keepdims=1),
        helper.make_node("Reshape", ["tmmax4", "shape_b11"], ["tmmax"]),
        helper.make_node("Add", ["with_ch", "tmmax"], ["state"]),
        helper.make_node("Cast", ["cache_last_channel_len"], ["len_f"], to=TensorProto.FLOAT),
        helper.make_node("Reshape", ["len_f", "shape_b11"], ["len3"]),
        helper.make_node("Add", ["state", "len3"], ["base"]),
        helper.make_node("Add", ["base", "grid"], ["outputs"]),
        helper.make_node("Shape", ["length"], ["batch"]),
        helper.make_node("Expand", ["frames", "batch"], ["encoded_lengths"]),
    ]
    graph = helper.make_graph(nodes, "tiny_encoder", inputs, outputs, inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def greedy() -> onnx.ModelProto:
    f32, i32 = TensorProto.FLOAT, TensorProto.INT32
    inputs = [
        helper.make_tensor_value_info("enc", f32, ["batch", ENC_DIM, FRAMES]),
        helper.make_tensor_value_info("g", f32, ["batch", HIDDEN]),
        helper.make_tensor_value_info("h", f32, ["batch", PRED_LAYERS, HIDDEN]),
        helper.make_tensor_value_info("c", f32, ["batch", PRED_LAYERS, HIDDEN]),
    ]
    outputs = [
        helper.make_tensor_value_info("tokens", i32, ["batch", FRAMES, SYMBOLS]),
        helper.make_tensor_value_info("g_next", f32, ["batch", HIDDEN]),
        helper.make_tensor_value_info("h_next", f32, ["batch", PRED_LAYERS, HIDDEN]),
        helper.make_tensor_value_info("c_next", f32, ["batch", PRED_LAYERS, HIDDEN]),
        helper.make_tensor_value_info("saturated", TensorProto.BOOL, ["batch"]),
    ]
    inits = [
        const("half", 0.5, "float32"),
        const("quarter", 0.25, "float32"),
        const("sixteen", 16.0, "float32"),
        const("vocab", VOCAB, "int64"),
        const("zero_i_i32", 0, "int32"),
        const("starts0", [0], "int64"),
        const("ends1", [1], "int64"),
        const("axis1", [1], "int64"),
        const("axes12", [1, 2], "int64"),
        const("last_s", [FRAMES - 1], "int64"),
        const("last_e", [FRAMES], "int64"),
        const("axis2", [2], "int64"),
        const("shape_bf1", [-1, FRAMES, 1], "int64"),
        const("shape_b1", [-1, 1], "int64"),
        const("shape_b11", [-1, 1, 1], "int64"),
        const("blanks", np.full([1, 1, SYMBOLS - 1], BLANK, dtype="int32"), "int32"),
    ]
    nodes = [
        # enc[:, 0, :] -> [B, FRAMES, 1]
        helper.make_node("Slice", ["enc", "starts0", "ends1", "axis1"], ["enc0"]),
        helper.make_node("Reshape", ["enc0", "shape_bf1"], ["enc0f"]),
        # Each state's two values summed, -> [B, 1, 1].
        helper.make_node("ReduceSum", ["g", "axis1"], ["gsum"], keepdims=1),
        helper.make_node("Reshape", ["gsum", "shape_b11"], ["gsum3"]),
        helper.make_node("ReduceSum", ["h", "axes12"], ["hsum"], keepdims=1),
        helper.make_node("Reshape", ["hsum", "shape_b11"], ["hsum3"]),
        helper.make_node("ReduceSum", ["c", "axes12"], ["csum"], keepdims=1),
        helper.make_node("Reshape", ["csum", "shape_b11"], ["csum3"]),
        helper.make_node("Add", ["enc0f", "gsum3"], ["vg"]),
        helper.make_node("Add", ["vg", "hsum3"], ["vh"]),
        helper.make_node("Add", ["vh", "csum3"], ["v"]),
        helper.make_node("Abs", ["v"], ["av"]),
        helper.make_node("Mul", ["av", "sixteen"], ["sv"]),
        helper.make_node("Floor", ["sv"], ["fv"]),
        helper.make_node("Cast", ["fv"], ["iv"], to=TensorProto.INT64),
        helper.make_node("Mod", ["iv", "vocab"], ["mv"]),
        helper.make_node("Cast", ["mv"], ["t0"], to=TensorProto.INT32),
        # Blanks after the first symbol, broadcast to [B, FRAMES, SYMBOLS - 1].
        helper.make_node("Mul", ["t0", "zero_i_i32"], ["zeros"]),
        helper.make_node("Add", ["zeros", "blanks"], ["rest"]),
        helper.make_node("Concat", ["t0", "rest"], ["tokens"], axis=2),
        # enc[:, 0, 0] -> [B, 1, 1]; enc[:, 0, FRAMES - 1] -> [B, 1] and [B, 1, 1]
        helper.make_node("Slice", ["enc0", "starts0", "ends1", "axis2"], ["enc_first3"]),
        helper.make_node("Reshape", ["enc_first3", "shape_b11"], ["enc_first_l"]),
        helper.make_node("Slice", ["enc0", "last_s", "last_e", "axis2"], ["enc_last3"]),
        helper.make_node("Reshape", ["enc_last3", "shape_b1"], ["enc_last"]),
        helper.make_node("Reshape", ["enc_last3", "shape_b11"], ["enc_last_l"]),
        helper.make_node("Add", ["g", "enc_last"], ["g_next"]),
        helper.make_node("Mul", ["h", "half"], ["h_half"]),
        helper.make_node("Add", ["h_half", "enc_first_l"], ["h_next"]),
        helper.make_node("Mul", ["c", "quarter"], ["c_quarter"]),
        helper.make_node("Add", ["c_quarter", "enc_last_l"], ["c_next"]),
        helper.make_node("ReduceMax", ["g"], ["gmax"], axes=[1], keepdims=0),
        helper.make_node("Less", ["gmax", "gmax"], ["saturated"]),
    ]
    graph = helper.make_graph(nodes, "tiny_greedy", inputs, outputs, inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, model in [("tiny_encoder.onnx", encoder()), ("tiny_greedy.onnx", greedy())]:
        onnx.checker.check_model(model, full_check=True)
        # A fixed producer, so the bytes depend only on this script.
        model.producer_name, model.producer_version = "tiny_graphs.py", "1"
        onnx.save(model, args.out / name)
        print(name, (args.out / name).stat().st_size, "bytes")


if __name__ == "__main__":
    main()
