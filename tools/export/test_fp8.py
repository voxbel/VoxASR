"""fp8.py leaves the pre-encoder unquantised: a quantised graph
in which a pre-encoder node takes a dequantised input is refused.

    python -m unittest discover -s tools/export
"""

import unittest

from onnx import TensorProto, helper

import fp8


def graph(pre_quantised: bool):
    """x through Q/DQ into layer 0's MatMul, and into the pre-encoder's
    either through the same Q/DQ or as it is."""
    q = helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["xq"], name="/q")
    dq = helper.make_node("DequantizeLinear", ["xq", "s", "zp"], ["xdq"], name="/dq")
    pre = helper.make_node("MatMul", ["xdq" if pre_quantised else "x", "w"], ["p"], name="/pre_encode/out/MatMul")
    layer = helper.make_node("MatMul", ["xdq", "w"], ["y"], name="/layers.0/feed_forward1/linear1/MatMul")
    g = helper.make_graph(
        [q, dq, pre, layer], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info(o, TensorProto.FLOAT, [1, 2]) for o in ("p", "y")],
        [helper.make_tensor("s", TensorProto.FLOAT, [], [1.0]),
         helper.make_tensor("zp", TensorProto.FLOAT8E4M3FN, [], [0.0]),
         helper.make_tensor("w", TensorProto.FLOAT, [2, 2], [1.0, 0.0, 0.0, 1.0])])
    return helper.make_model(g)


class PreEncoder(unittest.TestCase):
    def test_a_quantised_pre_encoder_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            fp8.checked(graph(pre_quantised=True), 1)
        self.assertIn("/pre_encode/out/MatMul", str(e.exception))
        self.assertNotIn("/layers.0/", str(e.exception))

    def test_the_layers_quantised_and_the_pre_encoder_not_pass(self):
        fp8.checked(graph(pre_quantised=False), 1)


if __name__ == "__main__":
    unittest.main()
