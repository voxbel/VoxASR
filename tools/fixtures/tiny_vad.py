"""A tiny graph with Silero VAD's inputs and outputs, for testing crates/turn on ONNX Runtime's CPU provider
without the model: per row b of a batch of B, output[b, 0] = mean(input[b]) + state[0, b, 0] + (sr - 16000)
+ 1000 (B - 1), and stateN = state + 1, so a stream's output counts the frames it has had and the run's rows.

    python3 tools/fixtures/tiny_vad.py crates/turn/tests/fixtures/tiny_vad.onnx
"""

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main() -> None:
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", "samples"])
    state = helper.make_tensor_value_info("state", TensorProto.FLOAT, [2, "batch", 128])
    sr = helper.make_tensor_value_info("sr", TensorProto.INT64, [])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 1])
    state_n = helper.make_tensor_value_info("stateN", TensorProto.FLOAT, [2, "batch", 128])
    consts = [
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1"),
        numpy_helper.from_array(np.array(0, dtype=np.int64), "zero"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "start"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "end"),
        numpy_helper.from_array(np.array(16000.0, dtype=np.float32), "rate"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), "one"),
        numpy_helper.from_array(np.array(1000.0, dtype=np.float32), "thousand"),
    ]
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["input", "axis1"], ["mean"], keepdims=1),
            helper.make_node("Gather", ["state", "zero"], ["layer0"], axis=0),
            helper.make_node("Slice", ["layer0", "start", "end", "axis1"], ["count"]),
            helper.make_node("Cast", ["sr"], ["srf"], to=TensorProto.FLOAT),
            helper.make_node("Sub", ["srf", "rate"], ["off"]),
            helper.make_node("Add", ["mean", "count"], ["sum"]),
            helper.make_node("Add", ["sum", "off"], ["frame"]),
            helper.make_node("Shape", ["input"], ["shape"]),
            helper.make_node("Gather", ["shape", "zero"], ["rows"], axis=0),
            helper.make_node("Cast", ["rows"], ["rowsf"], to=TensorProto.FLOAT),
            helper.make_node("Sub", ["rowsf", "one"], ["others"]),
            helper.make_node("Mul", ["others", "thousand"], ["batch"]),
            helper.make_node("Add", ["frame", "batch"], ["output"]),
            helper.make_node("Add", ["state", "one"], ["stateN"]),
        ],
        "tiny_vad",
        [x, state, sr],
        [y, state_n],
        consts,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, sys.argv[1])


if __name__ == "__main__":
    main()
