"""Holds a runtime file (runtime.py) to the package's graphs element for
element, at every lookahead, by routes of its own. The FP8 file is held to
the FP8 encoders, the fp16 file to the fp32 encoders:

- each FP8 product's weight bytes are ONNX Runtime's QuantizeLinear of the
  graph's weight on the graph's own Q node, laid out [out][in];
- each fp16 parameter, the products [out][in] among them, is ONNX Runtime's
  Cast to fp16 of the fp32 graph's, but the norms' eps, and a nonzero
  value that Cast takes to zero is the smallest subnormal of its sign; the
  fp32 graph has no quantisers;
- the other parameters are found by their initializer names, which are the
  checkpoint's module paths;
- activation scales are found by the graph's tensor names, the table the
  trial's kernels were verified against (tools/cuda's layer_weights.py), where
  runtime.py finds them by structure, so the two must agree;
- greedy search's products are found by shape, its LSTM layers by node name;
- every file array has a source, and every float tensor of every graph is
  in the file or is the pre-encoder's length arithmetic;
- the file's metadata names its precision and exactly the graph files
  read, each with its SHA-256.

`failures` returns what does not hold, each naming the array or tensor.
"""

import hashlib
import json
import re
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

DTYPE = {np.dtype(np.float16): "F16", np.dtype(np.float32): "F32"}
ITEM = {"F8_E4M3": 1, "F16": 2, "F32": 4}
# Each activation quantiser's tensor, after "/layers.L/", by role.
ROLES = {
    "ff1_in": "norm_feed_forward1/LayerNormalization_output_0",
    "ff1_act": "feed_forward1/activation/Mul_output_0",
    "ff1_half": "Mul_output_0",
    "res1": "Add_output_0",
    "att_in": "norm_self_att/LayerNormalization_output_0",
    "kv_in": r"self_attn/Concat(_\d+)?_output_0",
    "q_u": "self_attn/Transpose_1_output_0",
    "q_v": "self_attn/Transpose_2_output_0",
    "p": "self_attn/Transpose_3_output_0",
    "k": "self_attn/Transpose_5_output_0",
    "v": "self_attn/Transpose_output_0",
    "ac": "self_attn/MatMul_1_output_0",
    "prob": "self_attn/Where_1_output_0",
    "ctx": "self_attn/Reshape_8_output_0",
    "att_out": "self_attn/linear_out/MatMul_output_0",
    "res2": "Add_1_output_0",
    "pw1_in": "conv/Transpose_output_0",
    "pw2_in": "conv/activation/Mul_output_0",
    "res3": "Add_2_output_0",
    "ff2_in": "norm_feed_forward2/LayerNormalization_output_0",
    "ff2_act": "feed_forward2/activation/Mul_output_0",
    "ff2_half": "Mul_1_output_0",
    "out": "norm_out/LayerNormalization_output_0",
}
OUTSIDE = {"/Slice_output_0": "pre_out", "/pos_enc/Slice_output_0": "pos"}
# The scalar constant each node applies, after "/layers.L/", by its name in the file.
SCALARS = {
    "self_attn/Div": "self_attn.div",
    "self_attn/Where": "self_attn.fill",
    "self_attn/Where_1": "self_attn.fill_after",
    "conv/Where": "conv.fill",
    "Mul": "feed_forward1.half",
    "Mul_1": "feed_forward2.half",
}
LENGTH = re.compile(r"/pre_encode/conv/(Add|Div|Sub)(_\d+)?")


def read(path: Path) -> tuple[dict, dict]:
    """The file's arrays as (dtype name, shape, bytes), and its metadata."""
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    metadata = header.pop("__metadata__")
    data = raw[8 + n:]
    out = {}
    for k, v in header.items():
        begin, end = v["data_offsets"]
        if end - begin != ITEM[v["dtype"]] * int(np.prod(v["shape"], dtype=np.int64)):
            raise ValueError(f"{k}: {end - begin} bytes for {v['dtype']} {v['shape']}")
        out[k] = (v["dtype"], tuple(v["shape"]), data[begin:end])
    return out, metadata


class Sources:
    """What one graph says each file array must be, and the float tensors
    nothing has claimed yet."""

    def __init__(self, model: onnx.ModelProto):
        g = model.graph
        self.tensors = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        self.tensors.update({n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"})
        self.nodes = list(g.node)
        self.named = {n.name: n for n in g.node}
        self.by_out = {o: n for n in g.node for o in n.output}
        self.users = defaultdict(list)
        for n in g.node:
            for i in n.input:
                self.users[i].append(n)
        self.unclaimed = {k for k, a in self.tensors.items() if a.dtype.kind == "f" or str(a.dtype) == "float8_e4m3fn"}
        self.want = {}

    def take(self, name: str) -> np.ndarray:
        self.unclaimed.discard(name)
        return self.tensors[name]

    def expect(self, key: str, dtype: str, a: np.ndarray, source: str) -> None:
        self.want[key] = (dtype, tuple(a.shape), np.ascontiguousarray(a).tobytes(), source)


def quantized(q, s: Sources, cache: dict) -> np.ndarray:
    """ONNX Runtime's QuantizeLinear on the graph's own node, as bytes."""
    w, scale, zero = (s.tensors[i] for i in q.input[:3])
    key = (hashlib.sha256(w.tobytes()).hexdigest(), hashlib.sha256(scale.tobytes()).hexdigest())
    if key not in cache:
        inits = [numpy_helper.from_array(a, n) for a, n in ((w, "w"), (scale, "s"), (zero, "z"))]
        node = helper.make_node("QuantizeLinear", ["w", "s", "z"], ["y"], name="q")
        node.attribute.extend(q.attribute)
        g = helper.make_graph([node], "q", [], [helper.make_tensor_value_info("y", TensorProto.FLOAT8E4M3FN, None)], inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 19)])
        cache[key] = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {})[0]
    return cache[key]


def half(a: np.ndarray, cache: dict) -> np.ndarray:
    """ONNX Runtime's Cast of an fp32 tensor to fp16, a nonzero value it
    takes to zero set to the smallest subnormal of its sign by its bits."""
    if "cast" not in cache:
        node = helper.make_node("Cast", ["x"], ["y"], to=TensorProto.FLOAT16, name="cast")
        g = helper.make_graph([node], "cast", [helper.make_tensor_value_info("x", TensorProto.FLOAT, None)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT16, None)])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 19)])
        cache["cast"] = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    bits = cache["cast"].run(None, {"x": np.ascontiguousarray(a)})[0].reshape(a.shape).view(np.uint16)
    lost = ((bits & 0x7FFF) == 0) & (a.view(np.uint32) & 0x7FFFFFFF != 0)
    sign = (a.view(np.uint32) >> 16).astype(np.uint16) & 0x8000
    return np.where(lost, sign | 1, bits).astype(np.uint16).view(np.float16)


def encoder(s: Sources, right: int, cache: dict, failed: list, fp16: bool) -> None:
    """With `fp16`, the fp32 encoder's parameters as fp16."""

    def param(a: np.ndarray) -> tuple[str, np.ndarray]:
        a = half(a, cache) if fp16 and a.dtype == np.float32 else a
        return DTYPE[a.dtype], a

    for q in [n for n in s.nodes if n.op_type == "QuantizeLinear"]:
        if fp16:
            failed.append(f"R={right}: {q.input[0]}'s quantiser in the fp32 graph")
            continue
        (dq,) = [u for u in s.users[q.output[0]] if u.op_type == "DequantizeLinear"] or [None]
        if dq is None:
            failed.append(f"R={right}: {q.input[0]}'s quantiser has no DequantizeLinear")
            continue
        scale, scale2 = s.take(q.input[1]), s.take(dq.input[1])
        zeros = [s.take(q.input[2]), s.take(dq.input[2])]
        if scale.tobytes() != scale2.tobytes() or any(z.view(np.uint8).any() for z in zeros):
            failed.append(f"R={right}: {q.input[0]}: Q and DQ scales differ or a zero point is not 0")
        tensor = q.input[0]
        if tensor in s.tensors:
            s.take(tensor)
            (node,) = s.users[dq.output[0]]
            key = ".".join(node.name.strip("/").split("/")[:-1])
            b = quantized(q, s, cache)
            b = b.T if node.op_type == "MatMul" else b.reshape(b.shape[0], -1)
            s.expect(key + ".weight", "F8_E4M3", b, tensor)
            s.expect(key + ".scale", DTYPE[scale.dtype], scale, q.input[1])
            continue
        role = OUTSIDE.get(tensor)
        if role is None and (m := re.fullmatch(r"/layers\.(\d+)/(.*)", tensor)):
            hits = [r for r, pattern in ROLES.items() if re.fullmatch(pattern, m[2])]
            role = f"layers.{m[1]}.{hits[0]}" if len(hits) == 1 else None
        if role is None:
            failed.append(f"R={right}: no role for the quantiser on {tensor}")
            continue
        s.expect(f"r{right}.{role}", DTYPE[scale.dtype], scale, tensor)
    for n in s.nodes:
        inits = [i for i in n.input if i in s.tensors and s.tensors[i].dtype.kind == "f"]
        if n.op_type == "LayerNormalization":
            w, b = n.input[1], n.input[2]
            s.expect(w, *param(s.take(w)), w)
            s.expect(b, *param(s.take(b)), b)
            eps = next((a.f for a in n.attribute if a.name == "epsilon"), 1e-5)
            s.expect(w.removesuffix(".weight") + ".eps", "F32", np.array(eps, dtype=np.float32), n.name)
        elif n.op_type == "Conv" and n.input[1] in s.tensors:
            for i in n.input[1:]:
                a = s.take(i)
                s.expect(i, *param(a.reshape(a.shape[0], -1) if a.ndim == 3 else a), i)
        elif n.op_type == "MatMul" and n.input[1] in s.tensors:
            a = s.take(n.input[1])
            s.expect(".".join(n.name.strip("/").split("/")[:-1]) + ".weight", *param(a.T), n.input[1])
        elif n.op_type == "Add" and any(s.tensors[i].ndim for i in inits):
            for i in inits:
                s.expect(i, *param(s.take(i)), i)
        elif LENGTH.fullmatch(n.name):
            for i in inits:
                s.take(i)
    pe = s.named["/pos_enc/Slice"].input[0]
    a = s.take(pe)
    s.expect("pos_enc.pe", *param(a.reshape(a.shape[-2:])), pe)
    layers = {int(m[1]) for n in s.named if (m := re.match(r"/layers\.(\d+)/", n))}
    for L in sorted(layers):
        for name, key in SCALARS.items():
            node = s.named.get(f"/layers.{L}/{name}")
            consts = [i for i in node.input if i in s.tensors and s.tensors[i].shape == ()] if node else []
            if len(consts) != 1:
                failed.append(f"R={right}: /layers.{L}/{name} has {len(consts)} scalar constants, not 1")
                continue
            s.expect(f"layers.{L}.{key}", *param(s.take(consts[0])), consts[0])


def greedy(s: Sources, decoder: dict, failed: list) -> None:
    alias = {n.output[0]: n.input[0] for n in s.nodes if n.op_type == "Identity"}

    def resolve(x):
        while x in alias:
            x = alias[x]
        return x

    e, h, v = decoder["enc_dim"], decoder["pred_hidden"], decoder["blank"] + 1
    by_shape = {(e, h): "joint.enc", (h, h): "joint.pred", (h, v): "joint.out"}
    bias = {"joint.enc.bias": "joint.enc.bias", "joint.pred.bias": "joint.pred.bias", "joint.joint_net.2.bias": "joint.out.bias",
            "decoder.prediction.embed.weight": "decoder.embed.weight"}
    found = defaultdict(set)
    for n in s.nodes:
        if n.op_type == "MatMul":
            w = resolve(n.input[1])
            key = by_shape.get(s.tensors[w].shape) if w in s.tensors else None
            if key is None:
                failed.append(f"greedy: {n.name}'s weight is no product of the joint")
                continue
            found[key + ".weight"].add(w)
        elif n.op_type == "LSTM":
            layer = {"LSTM": 0, "LSTM_1": 1}.get(n.name.rsplit("/", 1)[-1])
            if layer is None:
                failed.append(f"greedy: {n.name} is no LSTM layer by its name")
                continue
            for part, i in zip("wrb", n.input[1:4]):
                found[f"decoder.lstm.{layer}.{part}"].add(resolve(i))
        elif n.op_type == "Equal":
            for i in n.input:
                if i in s.tensors and s.tensors[i].dtype.kind == "i" and int(s.tensors[i]) != decoder["blank"]:
                    failed.append(f"greedy: {n.name} compares with {int(s.tensors[i])}, not the blank {decoder['blank']}")
    for name, key in bias.items():
        if name in s.tensors:
            found[key].add(name)
    for key, names in found.items():
        if len(names) != 1:
            failed.append(f"greedy: {key} resolves to {sorted(names)}")
            continue
        (name,) = names
        a = s.take(name)
        a = a.T if key.endswith(".weight") and key.startswith("joint.") else a
        a = a[0] if key.startswith("decoder.lstm.") else a
        s.expect(key, DTYPE[a.dtype], a, name)


def failures(package: Path, path: Path, precision: str) -> list[str]:
    """What does not hold of the file at `path` as `precision`'s, fp8 or fp16."""
    meta = json.loads((package / "meta.json").read_text())
    got, metadata = read(path)
    failed, cache, claimed, read_files = [], {}, set(), set()
    if metadata.get("precision") != precision:
        failed.append(f"metadata: precision {metadata.get('precision')}, not {precision}")
    for look in meta["lookaheads"]:
        right = look["right"]
        encoder_graph = look[{"fp8": "encoder_fp8", "fp16": "encoder"}[precision]]
        for kind, graph in (("encoder", encoder_graph), ("greedy", look["greedy"])):
            model = onnx.load(str(package / graph), load_external_data=False)
            read_files |= {graph} | {e.value for t in model.graph.initializer for e in t.external_data if e.key == "location"}
            onnx.load_external_data_for_model(model, str(package))
            s = Sources(model)
            if kind == "encoder":
                encoder(s, right, cache, failed, precision == "fp16")
            else:
                greedy(s, meta["decoder"], failed)
            failed += [f"R={right}: {graph}: {t} is in no array" for t in sorted(s.unclaimed)]
            for key, (dtype, shape, raw, source) in s.want.items():
                claimed.add(key)
                if key not in got:
                    failed.append(f"{key}: missing (R={right}, {source})")
                elif got[key][:2] != (dtype, shape) or got[key][2] != raw:
                    failed.append(f"{key}: not equal to {source} at R={right}")
    failed += [f"{key}: from no graph tensor" for key in sorted(got.keys() - claimed)]
    if "sources" not in metadata:
        return failed + ["metadata: no sources"]
    sources = json.loads(metadata["sources"])
    failed += [f"metadata: sources lack {name}" for name in sorted(read_files - sources.keys())]
    failed += [f"metadata: sources name {name}, which no lookahead reads" for name in sorted(sources.keys() - read_files)]
    failed += [f"metadata: {name}'s SHA-256 is not the file's" for name in sorted(read_files & sources.keys())
               if sources[name] != sha256(package / name)]
    return failed


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
