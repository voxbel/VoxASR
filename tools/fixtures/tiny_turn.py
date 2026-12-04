"""A tiny graph with Smart Turn v3.2's input and output, for testing crates/turn on ONNX Runtime's CPU
provider without the 32 MB model: per row b, logits[b, 0] = sigmoid(mean(input_features[b])).

    python3 tools/fixtures/tiny_turn.py crates/turn/tests/fixtures/tiny_turn.onnx
"""

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main() -> None:
    x = helper.make_tensor_value_info("input_features", TensorProto.FLOAT, ["batch", 80, 800])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 1])
    axes = numpy_helper.from_array(np.array([1, 2], dtype=np.int64), "axes")
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["input_features", "axes"], ["mean"], keepdims=1),
            helper.make_node("Sigmoid", ["mean"], ["p"]),
            helper.make_node("Squeeze", ["p", "last"], ["logits"]),
        ],
        "tiny_turn",
        [x],
        [y],
        [axes, numpy_helper.from_array(np.array([2], dtype=np.int64), "last")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, sys.argv[1])


if __name__ == "__main__":
    main()
