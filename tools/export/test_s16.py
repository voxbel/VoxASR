"""s16.py: a graph's fp32 state inputs and outputs become
fp16 through casts and nothing else of it changes; the package gains each
encoder's .s16 graph beside it, sharing its weights file.

    python -m unittest discover -s tools/export
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

import s16


def stepped():
    """A step with fp32 state `cache` and an int64 `cache_len`: cache_next is
    cache times the weight w plus x, y reads cache and z reads cache_next;
    w goes to the external data file."""
    w = numpy_helper.from_array(np.linspace(-2.0, 2.0, 4 * 4, dtype=np.float32).reshape(4, 4), "w")
    nodes = [
        helper.make_node("MatMul", ["cache", "w"], ["cw"], name="/mm"),
        helper.make_node("Add", ["cw", "x"], ["cache_next"], name="/add"),
        helper.make_node("ReduceSum", ["cache", "axis"], ["y"], keepdims=0, name="/sum"),
        helper.make_node("ReduceSum", ["cache_next", "axis"], ["z"], keepdims=0, name="/peek"),
        helper.make_node("Add", ["cache_len", "one"], ["cache_len_next"], name="/len"),
    ]
    g = helper.make_graph(
        nodes, "step",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4]),
         helper.make_tensor_value_info("cache", TensorProto.FLOAT, ["batch", 4]),
         helper.make_tensor_value_info("cache_len", TensorProto.INT64, ["batch"])],
        [helper.make_tensor_value_info("cache_next", TensorProto.FLOAT, ["batch", 4]),
         helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch"]),
         helper.make_tensor_value_info("z", TensorProto.FLOAT, ["batch"]),
         helper.make_tensor_value_info("cache_len_next", TensorProto.INT64, ["batch"])],
        [w, numpy_helper.from_array(np.array(1, dtype=np.int64), "one"),
         numpy_helper.from_array(np.array([1], dtype=np.int64), "axis")])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])


def save(model, path: Path, data: str):
    """As the export saves: small tensors, the reduction's axis among them,
    inline, and the weight in the data file."""
    onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=data, size_threshold=64)


def run(path, feeds):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return dict(zip([o.name for o in s.get_outputs()], s.run(None, feeds)))


def location(path: Path, name: str) -> str:
    t = next(t for t in onnx.load(str(path), load_external_data=False).graph.initializer if t.name == name)
    assert t.data_location == TensorProto.EXTERNAL
    return {e.key: e.value for e in t.external_data}["location"]


class Surgery(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        save(stepped(), self.dir / "step.onnx", "step.data")
        s16.write(self.dir / "step.onnx", self.dir / "step.s16.onnx")
        rng = np.random.default_rng(7)
        self.x = rng.standard_normal((3, 4)).astype(np.float32)
        self.cache = rng.standard_normal((3, 4)).astype(np.float32)
        self.cache_len = np.array([5, 0, 70], dtype=np.int64)

    def test_the_state_is_fp16_and_everything_else_as_it_was(self):
        g = onnx.load(str(self.dir / "step.s16.onnx"), load_external_data=False).graph
        types = {v.name: v.type.tensor_type.elem_type for v in list(g.input) + list(g.output)}
        self.assertEqual(types, {
            "x": TensorProto.FLOAT, "cache": TensorProto.FLOAT16, "cache_len": TensorProto.INT64,
            "cache_next": TensorProto.FLOAT16, "y": TensorProto.FLOAT, "z": TensorProto.FLOAT,
            "cache_len_next": TensorProto.INT64})

    def test_it_computes_what_the_fp32_graph_does_on_the_same_fp16_state(self):
        half = self.cache.astype(np.float16)
        got = run(self.dir / "step.s16.onnx", {"x": self.x, "cache": half, "cache_len": self.cache_len})
        want = run(self.dir / "step.onnx", {"x": self.x, "cache": half.astype(np.float32), "cache_len": self.cache_len})
        self.assertEqual(got["cache_next"].dtype, np.float16)
        np.testing.assert_array_equal(got["cache_next"], want["cache_next"].astype(np.float16))
        np.testing.assert_array_equal(got["y"], want["y"])
        np.testing.assert_array_equal(got["z"], want["z"])
        np.testing.assert_array_equal(got["cache_len_next"], want["cache_len_next"])

    def test_the_weights_stay_in_the_fp32_graphs_file(self):
        self.assertEqual(location(self.dir / "step.s16.onnx", "w"), "step.data")
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["step.data", "step.onnx", "step.s16.onnx"])

    def test_a_graph_without_fp32_state_is_refused(self):
        m = stepped()
        for v in list(m.graph.input) + list(m.graph.output):
            if v.name.startswith("cache") and v.type.tensor_type.elem_type == TensorProto.FLOAT:
                v.type.tensor_type.elem_type = TensorProto.FLOAT16
        with self.assertRaises(SystemExit):
            s16.surgery(m)


class Package(unittest.TestCase):
    def test_each_encoder_gains_its_s16_graph_beside_it(self):
        out = Path(tempfile.mkdtemp())
        save(stepped(), out / "encoder-r1.onnx", "encoder-r1.data")
        save(stepped(), out / "encoder-r1.fp8.onnx", "encoder-r1.fp8.data")
        save(stepped(), out / "encoder-r6.onnx", "encoder-r6.data")
        meta = {"lookaheads": [
            {"lookahead_ms": 160, "right": 1, "encoder": "encoder-r1.onnx", "encoder_fp8": "encoder-r1.fp8.onnx"},
            {"lookahead_ms": 560, "right": 6, "encoder": "encoder-r6.onnx"},
        ]}
        (out / "meta.json").write_text(json.dumps(meta))
        s16.package(out)
        looks = json.loads((out / "meta.json").read_text())["lookaheads"]
        self.assertEqual(looks[0]["encoder_s16"], "encoder-r1.s16.onnx")
        self.assertEqual(looks[0]["encoder_fp8_s16"], "encoder-r1.fp8.s16.onnx")
        self.assertEqual(looks[1]["encoder_s16"], "encoder-r6.s16.onnx")
        self.assertNotIn("encoder_fp8_s16", looks[1])
        self.assertEqual(location(out / "encoder-r1.s16.onnx", "w"), "encoder-r1.data")
        self.assertEqual(location(out / "encoder-r1.fp8.s16.onnx", "w"), "encoder-r1.fp8.data")
        self.assertEqual(location(out / "encoder-r6.s16.onnx", "w"), "encoder-r6.data")
        names = sorted(p.name for p in out.iterdir())
        self.assertEqual([n for n in names if n.endswith(".data")],
                         ["encoder-r1.data", "encoder-r1.fp8.data", "encoder-r6.data"])
        sealed = json.loads((out / "manifest.json").read_text())["files"]
        self.assertEqual(sorted(sealed), [n for n in names if n != "manifest.json"])


if __name__ == "__main__":
    unittest.main()
