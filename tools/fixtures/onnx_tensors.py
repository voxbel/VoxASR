"""A small ONNX graph holding tensors every way the turn models' files do and a few more, and onnx's own
reading of them, for testing crates/model's ONNX reader (`voxasr_model::onnx::tensors`).

Initializers with their data as raw bytes and in each typed field, a Constant node in the graph, Constants
inside both branches of an If and inside an If inside one, each Constant's tensor carrying a name of its own
apart from the node's output (as Silero VAD's do). onnx.proto is proto2: dims are written unpacked, the typed
data fields packed.

    python3 tools/fixtures/onnx_tensors.py crates/model/tests/fixtures

writes tensors.onnx and tensors.json: each tensor by the name a graph reads it by (an initializer's own,
a Constant's output), with its dims, its TensorProto data type and its values as onnx's numpy_helper reads
them, a float's also as its bits.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17
IR_VERSION = 13


def constant(output: str, array: np.ndarray, own_name: str, raw: bool) -> onnx.NodeProto:
    """A Constant node whose value tensor is named `own_name`, not `output`."""
    if raw:
        t = numpy_helper.from_array(array, own_name)
    else:
        t = helper.make_tensor(
            own_name, helper.np_dtype_to_tensor_dtype(array.dtype), array.shape, array.flatten().tolist()
        )
    return helper.make_node("Constant", [], [output], value=t)


def branch(name: str, nodes: list, out: str) -> onnx.GraphProto:
    y = helper.make_tensor_value_info(out, TensorProto.FLOAT, [2, 3])
    return helper.make_graph(nodes, name, [], [y])


def model() -> onnx.ModelProto:
    rng = np.random.default_rng(7)
    f = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    inits = [
        numpy_helper.from_array(f(2, 3), "raw_f32"),
        helper.make_tensor("typed_f32", TensorProto.FLOAT, [3], f(3).tolist()),
        helper.make_tensor("typed_f64", TensorProto.DOUBLE, [2], [1.0 / 3.0, -2.5e-300]),
        helper.make_tensor("typed_i32", TensorProto.INT32, [3], [-1, 0, 2**31 - 1]),
        helper.make_tensor("typed_i64", TensorProto.INT64, [2, 2], [-(2**62), -1, 0, 2**62]),
        helper.make_tensor("typed_i8", TensorProto.INT8, [3], [-128, 0, 127]),
        helper.make_tensor("typed_u8", TensorProto.UINT8, [2], [0, 255]),
        numpy_helper.from_array(np.array([-(2**40), 5], dtype=np.int64), "raw_i64"),
        numpy_helper.from_array(np.array([-(2**31), 7], dtype=np.int32), "raw_i32"),
        numpy_helper.from_array(np.array([-128, -1, 127], dtype=np.int8), "raw_i8"),
        numpy_helper.from_array(np.array([0, 200, 255], dtype=np.uint8), "raw_u8"),
        numpy_helper.from_array(np.array([1.0 / 3.0, -0.0], dtype=np.float64), "raw_f64"),
        numpy_helper.from_array(np.array(0.25, dtype=np.float32), "scalar"),
        numpy_helper.from_array(np.zeros((0, 4), dtype=np.float32), "empty"),
    ]
    deep = helper.make_graph(
        [constant("deep_c", f(2, 3), "deep.weight", raw=True)],
        "deep_then",
        [],
        [helper.make_tensor_value_info("deep_c", TensorProto.FLOAT, [2, 3])],
    )
    deep_else = helper.make_graph(
        [constant("deep_e", f(2, 3), "", raw=False)],
        "deep_else",
        [],
        [helper.make_tensor_value_info("deep_e", TensorProto.FLOAT, [2, 3])],
    )
    then = branch(
        "then",
        [
            constant("then_c", f(2, 3), "then.weight", raw=True),
            helper.make_node("If", ["cond"], ["inner"], name="inner_if", then_branch=deep, else_branch=deep_else),
            helper.make_node("Add", ["then_c", "inner"], ["then_out"]),
        ],
        "then_out",
    )
    otherwise = branch("else", [constant("else_c", f(2, 3), "else.weight", raw=False)], "else_c")
    nodes = [
        constant("top_c", f(2, 3), "top.weight", raw=True),
        helper.make_node("If", ["cond"], ["picked"], name="outer_if", then_branch=then, else_branch=otherwise),
        helper.make_node("Add", ["picked", "top_c"], ["sum"]),
        helper.make_node("Add", ["sum", "raw_f32"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tensors",
        [helper.make_tensor_value_info("cond", TensorProto.BOOL, [])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        inits,
    )
    # A fixed IR version, so the bytes do not move with the installed onnx's default.
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=IR_VERSION)
    return m


def tensors(m: onnx.ModelProto) -> dict:
    out = {}

    def add(name: str, t: onnx.TensorProto) -> None:
        assert name not in out, name
        a = numpy_helper.to_array(t)
        out[name] = {"dims": list(t.dims), "data_type": t.data_type, "values": a.flatten().tolist()}
        if a.dtype.kind == "f":
            # A float's bits, which a JSON reader cannot round.
            out[name]["bits"] = a.flatten().view(f"u{a.itemsize}").tolist()

    def walk(g: onnx.GraphProto) -> None:
        for t in g.initializer:
            add(t.name, t)
        for n in g.node:
            for a in n.attribute:
                if n.op_type == "Constant" and a.name == "value":
                    add(n.output[0], a.t)
                if a.type == onnx.AttributeProto.GRAPH:
                    walk(a.g)

    walk(m.graph)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    m = model()
    onnx.checker.check_model(m, full_check=True)
    m.producer_name, m.producer_version = "onnx_tensors.py", "1"
    data = m.SerializeToString()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tensors.onnx").write_bytes(data)
    want = tensors(onnx.load(args.out / "tensors.onnx"))
    (args.out / "tensors.json").write_text(json.dumps(want, indent=1, sort_keys=True) + "\n")
    print("tensors.onnx", len(data), "bytes,", len(want), "tensors")


if __name__ == "__main__":
    main()
