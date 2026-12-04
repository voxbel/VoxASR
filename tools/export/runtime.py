"""The runtime files: every parameter our own
runtime reads at one precision, in one file the server maps without parsing
ONNX. A calibrated package gets two, each standing alone:

- runtime.fp8.safetensors, from the FP8 encoders and the greedy graphs.
  Parameters keep their graph dtype bit for bit. The one computed array is
  each FP8 product's weight: QuantizeLinear's E4M3 bytes, laid out
  [out][in] as cuBLASLt reads them, beside the graph's channel scales.
  Each lookahead's activation quantiser scales go under `r<R>.` by role.
  Roles come from the graph's structure, never from its export numbering.
  An activation quantiser with no role is refused.
- runtime.fp16.safetensors, from the fp32 encoders and the greedy graphs:
  the encoder's parameters in fp16 but the norms' eps, products [out][in],
  no scales. Each rounds to nearest even, but a nonzero value below the
  smallest subnormal is the smallest subnormal of its sign, as the FP8
  graphs' export has it. A parameter past fp16's range is refused. Every
  array but the FP8 products and the scales must equal the FP8 file's, or
  neither file is written.

A package without FP8 encoders gets the fp16 file alone. In both:

- The layout is safetensors': a little-endian u64 header length, a JSON
  header giving each array's dtype, shape and byte range, then the arrays,
  ordered by element size so each is aligned to it.
- The lookaheads carry the same weights: one copy, refused if any differs.
  A float tensor of no known kind is refused.
- runtime_check.py holds each file to its graphs before meta.json names the
  files by precision and the manifest is sealed again.

    python -I tools/export/runtime.py --package DIR
"""

import argparse
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime_check  # noqa: E402
import seal  # noqa: E402

FILES = {"fp8": "runtime.fp8.safetensors", "fp16": "runtime.fp16.safetensors"}
# The encoder graph each precision's file is built from, by its meta.json key.
ENCODER = {"fp8": "encoder_fp8", "fp16": "encoder"}
FORMAT = "voxasr-runtime/1"
FP8 = np.dtype(ml_dtypes.float8_e4m3fn)
NAMES = {FP8: "F8_E4M3", np.dtype(np.float16): "F16", np.dtype(np.float32): "F32"}
DTYPES = {v: k for k, v in NAMES.items()}
# The pre-encoder's output lengths, in fp16 (NeMo's calc_length): the
# server frames windows itself, so these stay in the graph.
LENGTH_OPS = ("/pre_encode/conv/Add", "/pre_encode/conv/Div", "/pre_encode/conv/Sub")


def save(path: Path, arrays: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
    order = sorted(arrays, key=lambda k: (-arrays[k].dtype.itemsize, k))
    header, offset = {}, 0
    for k in order:
        a = arrays[k]
        header[k] = {"dtype": NAMES[a.dtype], "shape": list(a.shape), "data_offsets": [offset, offset + a.nbytes]}
        offset += a.nbytes
    header["__metadata__"] = metadata
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for k in order:
            f.write(np.ascontiguousarray(arrays[k]).tobytes())


def load(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    raw = memoryview(Path(path).read_bytes())
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(bytes(raw[8:8 + n]))
    metadata = header.pop("__metadata__", {})
    data = raw[8 + n:]
    spans = sorted((v["data_offsets"], k) for k, v in header.items())
    end = 0
    for (begin, stop), k in spans:
        if begin != end:
            raise SystemExit(f"{path}: {k} starts at {begin}, not {end}")
        end = stop
    if end != len(data):
        raise SystemExit(f"{path}: the arrays end at {end} of {len(data)} bytes")
    arrays = {}
    for k, v in header.items():
        dtype = DTYPES[v["dtype"]]
        begin, stop = v["data_offsets"]
        a = np.frombuffer(data[begin:stop], dtype=dtype)
        arrays[k] = a.reshape(v["shape"])
    return arrays, metadata


def fp8(w: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """QuantizeLinear to E4M3 with saturation, `scale` per row of `w`."""
    q = w.astype(np.float32) / scale.astype(np.float32).reshape(-1, *[1] * (w.ndim - 1))
    return np.clip(q, -448.0, 448.0).astype(FP8)


class Graph:
    def __init__(self, model: onnx.ModelProto):
        g = model.graph
        self.init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        self.const = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}
        self.nodes = {n.name: n for n in g.node}
        self.by_out = {o: n for n in g.node for o in n.output}
        self.users = defaultdict(list)
        for n in g.node:
            for i in n.input:
                self.users[i].append(n)
        self.used = set()

    def value(self, name: str) -> np.ndarray:
        self.used.add(name)
        return self.init[name] if name in self.init else self.const[name]

    def tensors(self) -> set[str]:
        """Every float initializer and Constant: what must be in the file
        or accounted for."""
        both = {**self.init, **self.const}
        return {k for k, a in both.items() if a.dtype.kind == "f" or a.dtype == FP8}

    def user(self, tensor: str, op: str):
        found = [u for u in self.users[tensor] if u.op_type == op]
        if len(found) != 1:
            raise SystemExit(f"{tensor}: {len(found)} {op} users, not 1")
        return found[0]

    def quantised_input(self, node, i: int):
        """The QuantizeLinear behind input `i` of `node`, or None."""
        dq = self.by_out.get(node.input[i])
        if dq is None or dq.op_type != "DequantizeLinear":
            return None
        q = self.by_out[dq.input[0]]
        assert q.op_type == "QuantizeLinear", q.name
        return q

    def quantiser_after(self, tensor: str, ops: list[str]):
        """The QuantizeLinear on `tensor` past one user of each op in `ops`, or None."""
        for op in ops:
            tensor = self.user(tensor, op).output[0]
        q = [u for u in self.users[tensor] if u.op_type == "QuantizeLinear"]
        if len(q) > 1:
            raise SystemExit(f"{tensor}: {len(q)} quantisers")
        return q[0] if q else None

    def dequantised(self, q) -> str:
        return self.user(q.output[0], "DequantizeLinear").output[0]

    def scale(self, q) -> np.ndarray:
        """An activation quantiser's scale, its DQ's equal and both zero points zero."""
        dq = self.user(q.output[0], "DequantizeLinear")
        s, s2 = self.value(q.input[1]), self.value(dq.input[1])
        z, z2 = self.value(q.input[2]), self.value(dq.input[2])
        if s.shape != () or s.tobytes() != s2.tobytes() or z.view(np.uint8) != 0 or z2.view(np.uint8) != 0:
            raise SystemExit(f"{q.input[0]}: not one scale with zero points 0")
        return s


def module(node_name: str) -> str:
    """'/layers.0/feed_forward1/linear1/MatMul' as 'layers.0.feed_forward1.linear1'."""
    return ".".join(node_name.strip("/").split("/")[:-1])


def products(g: Graph, out: dict) -> None:
    """Each FP8 product's weight bytes [out][in] and its channel scale."""
    for q in [n for n in g.nodes.values() if n.op_type == "QuantizeLinear" and n.input[0] in g.init]:
        dq = g.user(q.output[0], "DequantizeLinear")
        users = g.users[dq.output[0]]
        if len(users) != 1 or users[0].op_type not in ("MatMul", "Conv") or users[0].input[1] != dq.output[0]:
            raise SystemExit(f"{q.input[0]}: its dequantised weight is not one product's")
        node = users[0]
        w, s, s2 = g.value(q.input[0]), g.value(q.input[1]), g.value(dq.input[1])
        z, z2 = g.value(q.input[2]), g.value(dq.input[2])
        axis = {a.name: a.i for a in list(q.attribute) + list(dq.attribute)}.get("axis", 1)
        if node.op_type == "MatMul":
            want, w = 1, w.T
        else:
            want, w = 0, w.reshape(w.shape[0], -1)
        if axis != want or s.tobytes() != s2.tobytes() or s.shape != (w.shape[0],) or z.view(np.uint8).any() or z2.view(np.uint8).any():
            raise SystemExit(f"{q.input[0]}: not one scale per output channel with zero points 0")
        key = module(node.name)
        out[key + ".weight"] = fp8(np.ascontiguousarray(w), s)
        out[key + ".scale"] = s


def plain(g: Graph, out: dict) -> None:
    """The unquantised parameters by their initializer names, the
    checkpoint's module paths: norms, convolutions, the pre-encoder's output
    product (by its node, its weight being unnamed), position biases and
    the position table."""
    for n in g.nodes.values():
        params = [i for i in n.input if i in g.init and g.init[i].ndim]
        if n.op_type == "LayerNormalization":
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            w, b = n.input[1], n.input[2] if len(n.input) == 3 else ""
            if attrs.get("axis", -1) != -1 or not w.endswith(".weight") or b != w.removesuffix(".weight") + ".bias":
                raise SystemExit(f"{n.name}: not a LayerNormalization over the last axis with a module's weight and bias")
            out[w], out[b] = g.value(w), g.value(b)
            out[w.removesuffix(".weight") + ".eps"] = np.array(attrs.get("epsilon", 1e-5), dtype=np.float32)
        elif n.op_type == "Conv" and n.input[1] in g.init:
            w = g.value(n.input[1])
            # The layers' depthwise convolutions are 1-D: [channels][1][kernel] as [channels][kernel].
            out[n.input[1]] = w.reshape(w.shape[0], -1) if w.ndim == 3 else w
            if len(n.input) > 2 and n.input[2]:
                out[n.input[2]] = g.value(n.input[2])
        elif n.op_type == "MatMul" and n.input[1] in g.init:
            out[module(n.name) + ".weight"] = np.ascontiguousarray(g.value(n.input[1]).T)
        elif n.op_type == "Add" and params:
            for name in params:
                out[name] = g.value(name)
    pe = g.value(g.nodes["/pos_enc/Slice"].input[0])
    out["pos_enc.pe"] = pe.reshape(pe.shape[-2:])


def constants(g: Graph, layers: int, out: dict, dtype=np.float16) -> None:
    """The scalar constants of `dtype` the kernels apply, by role."""

    def one(node) -> np.ndarray:
        found = [i for i in node.input if i in g.const and g.const[i].dtype == dtype and g.const[i].shape == ()]
        if len(found) != 1:
            raise SystemExit(f"{node.name}: {len(found)} {np.dtype(dtype)} scalar constants")
        return g.value(found[0])

    for L in range(layers):
        p = f"/layers.{L}/"
        att = [n for n in g.nodes.values() if n.name.startswith(p + "self_attn/")]
        softmax = [n for n in att if n.op_type == "Softmax"]
        divs = [n for n in att if n.op_type == "Div" and any(i in g.const and g.const[i].dtype == dtype for i in n.input)]
        conv = [n for n in g.nodes.values() if n.name.startswith(p + "conv/") and n.op_type == "Where"]
        if len(softmax) != 1 or len(divs) != 1 or len(conv) != 1:
            raise SystemExit(f"{p}: {len(softmax)} Softmax, {len(divs)} {np.dtype(dtype)} Div, {len(conv)} convolution Where")
        div = divs[0]
        fill = g.by_out[softmax[0].input[0]]
        after = g.user(softmax[0].output[0], "Where")
        if fill.op_type != "Where":
            raise SystemExit(f"{p}: the attention's Softmax does not follow its mask")
        out[f"layers.{L}.self_attn.div"] = one(div)
        out[f"layers.{L}.self_attn.fill"] = one(fill)
        out[f"layers.{L}.self_attn.fill_after"] = one(after)
        out[f"layers.{L}.conv.fill"] = one(conv[0])
        for ff in ("feed_forward1", "feed_forward2"):
            out[f"layers.{L}.{ff}.half"] = one(g.user(g.nodes[p + ff + "/linear2/MatMul"].output[0], "Mul"))
    for n in g.nodes.values():
        if n.name.startswith(LENGTH_OPS):
            for i in n.input:
                if i in g.const:
                    g.value(i)


def roles(g: Graph, layers: int) -> dict[str, object]:
    """Each activation quantiser by role, found from the graph's structure."""
    out = {}
    node = g.nodes
    first = node["/layers.0/norm_feed_forward1/LayerNormalization"]
    out["pre_out"] = g.quantised_input(first, 0)
    pos = {id(g.quantised_input(node[f"/layers.{L}/self_attn/linear_pos/MatMul"], 0)) for L in range(layers)}
    out["pos"] = g.quantised_input(node["/layers.0/self_attn/linear_pos/MatMul"], 0)
    if len(pos) != 1:
        raise SystemExit("the layers' position inputs are not one quantiser")
    for L in range(layers):
        p, r = f"/layers.{L}/", {}
        mm = lambda name: node[p + name + "/MatMul"]  # noqa: E731
        r["ff1_in"] = g.quantised_input(mm("feed_forward1/linear1"), 0)
        r["ff1_act"] = g.quantised_input(mm("feed_forward1/linear2"), 0)
        r["ff1_half"] = g.quantiser_after(mm("feed_forward1/linear2").output[0], ["Mul"])
        r["res1"] = r["ff1_half"] and g.quantiser_after(g.dequantised(r["ff1_half"]), ["Add"])
        r["att_in"] = g.quantised_input(mm("self_attn/linear_q"), 0)
        r["kv_in"] = g.quantised_input(mm("self_attn/linear_k"), 0)
        if g.quantised_input(mm("self_attn/linear_v"), 0) is not r["kv_in"]:
            raise SystemExit(f"{p}: K and V take different inputs")
        for role, bias in (("q_u", "pos_bias_u"), ("q_v", "pos_bias_v")):
            add = g.user(f"layers.{L}.self_attn.{bias}", "Add")
            r[role] = g.quantiser_after(add.output[0], ["Transpose"])
        r["k"] = g.quantiser_after(mm("self_attn/linear_k").output[0], ["Reshape", "Transpose"])
        r["v"] = g.quantiser_after(mm("self_attn/linear_v").output[0], ["Reshape", "Transpose"])
        r["p"] = g.quantiser_after(mm("self_attn/linear_pos").output[0], ["Reshape", "Transpose"])
        r["ac"] = r["q_u"] and g.quantiser_after(g.dequantised(r["q_u"]), ["MatMul"])
        r["prob"] = r["v"] and g.quantised_input(g.user(g.dequantised(r["v"]), "MatMul"), 0)
        r["ctx"] = g.quantised_input(mm("self_attn/linear_out"), 0)
        r["att_out"] = g.quantiser_after(mm("self_attn/linear_out").output[0], [])
        r["res2"] = r["att_out"] and g.quantiser_after(g.dequantised(r["att_out"]), ["Add"])
        r["pw1_in"] = g.quantised_input(node[p + "conv/pointwise_conv1/Conv"], 0)
        r["pw2_in"] = g.quantised_input(node[p + "conv/pointwise_conv2/Conv"], 0)
        r["res3"] = g.quantiser_after(node[p + "conv/pointwise_conv2/Conv"].output[0], ["Transpose", "Add"])
        r["ff2_in"] = g.quantised_input(mm("feed_forward2/linear1"), 0)
        r["ff2_act"] = g.quantised_input(mm("feed_forward2/linear2"), 0)
        r["ff2_half"] = g.quantiser_after(mm("feed_forward2/linear2").output[0], ["Mul"])
        r["out"] = g.quantiser_after(node[p + "norm_out/LayerNormalization"].output[0], [])
        out.update({f"layers.{L}.{k}": q for k, q in r.items()})
    return {k: q for k, q in out.items() if q is not None}


def encoder(model: onnx.ModelProto) -> tuple[dict, dict]:
    """One FP8 encoder's parameters and its activation scales by role."""
    g = Graph(model)
    layers = layer_count(g)
    shared = {}
    products(g, shared)
    plain(g, shared)
    constants(g, layers, shared)
    found = roles(g, layers)
    acts = [n for n in g.nodes.values() if n.op_type == "QuantizeLinear" and n.input[0] not in g.init]
    ids = defaultdict(list)
    for role, q in found.items():
        ids[id(q)].append(role)
    twice = {r[0]: r for r in ids.values() if len(r) > 1}
    unmatched = sorted(q.input[0] for q in acts if id(q) not in ids)
    if twice or unmatched:
        raise SystemExit(f"activation quantisers: {len(unmatched)} with no role {unmatched[:5]}, with two roles {twice}")
    scales = {role: g.scale(q) for role, q in found.items()}
    left = sorted(g.tensors() - g.used)
    if left:
        raise SystemExit(f"{len(left)} float tensors of no known kind: {left[:8]}")
    return shared, scales


def layer_count(g: Graph) -> int:
    return 1 + max(int(n.split("/")[1].split(".")[1]) for n in g.nodes if n.startswith("/layers."))


def half(a: np.ndarray) -> np.ndarray:
    """fp32 as fp16: to nearest even, but a nonzero value below the smallest
    subnormal is the smallest subnormal of its sign."""
    with np.errstate(over="ignore"):
        h = a.astype(np.float16)
    lost = (h == 0) & (a != 0)
    return np.where(lost, np.copysign(np.float16(2.0**-24), a).astype(np.float16), h).astype(np.float16)


def encoder32(model: onnx.ModelProto) -> dict:
    """One fp32 encoder's parameters, rounded to fp16 but the norms' eps."""
    g = Graph(model)
    shared = {}
    plain(g, shared)
    constants(g, layer_count(g), shared, np.float32)
    left = sorted(g.tensors() - g.used)
    if left:
        raise SystemExit(f"{len(left)} float tensors of no known kind: {left[:8]}")
    out = {}
    for k, a in shared.items():
        if k.endswith(".eps") or a.dtype != np.float32:
            out[k] = a
            continue
        h = half(a)
        if not np.isfinite(h[np.isfinite(a)]).all():
            raise SystemExit(f"{k}: past fp16's range")
        out[k] = h
    return out


def greedy(model: onnx.ModelProto) -> dict:
    """The greedy graph's parameters by role: each product [out][in] with its
    bias, named by the bias; the embedding; each LSTM's W and R, gates in
    ONNX's order (i, o, f, c), and its bias unsummed. Every repeat of a
    product or LSTM must resolve to the same initializers."""
    g = Graph(model)
    alias = {n.output[0]: n.input[0] for n in g.nodes.values() if n.op_type == "Identity"}

    def resolve(x: str) -> str:
        while x in alias:
            x = alias[x]
        return x

    out, seen = {}, defaultdict(set)
    for n in g.nodes.values():
        if n.op_type == "MatMul":
            add = g.user(n.output[0], "Add")
            (bias,) = [resolve(i) for i in add.input if resolve(i) in g.init]
            key = bias.removesuffix(".bias")
            seen[key].add((resolve(n.input[1]), bias))
        elif n.op_type == "Gather" and resolve(n.input[0]) in g.init:
            seen[resolve(n.input[0])].add((resolve(n.input[0]),))
    lstm = [n for n in g.nodes.values() if n.op_type == "LSTM"]
    for n in lstm:
        if {a.name for a in n.attribute} != {"hidden_size"}:
            raise SystemExit(f"{n.name}: LSTM attributes beyond hidden_size")
    triples = {tuple(resolve(i) for i in n.input[1:4]) for n in lstm}
    (embed,) = [n for n in g.nodes.values() if n.op_type == "Gather" and resolve(n.input[0]) in g.init][:1]
    # The first layer is the LSTM the embedding reaches without passing another.
    reach, frontier, seen_t = set(), [embed.output[0]], set()
    while frontier:
        t = frontier.pop()
        for u in g.users[t]:
            if u.op_type == "LSTM":
                reach.add(tuple(resolve(i) for i in u.input[1:4]))
            else:
                new = [o for o in u.output if o and o not in seen_t]
                seen_t.update(new)
                frontier += new
    if len(triples) != 2 or len(reach) != 1:
        raise SystemExit(f"{len(triples)} LSTM weight sets, {len(reach)} reached from the embedding: not two layers")
    first = reach.pop()
    for layer, (w, r, b) in enumerate([first, (triples - {first}).pop()]):
        out[f"decoder.lstm.{layer}.w"] = g.value(w)[0]
        out[f"decoder.lstm.{layer}.r"] = g.value(r)[0]
        out[f"decoder.lstm.{layer}.b"] = g.value(b)[0]
    for key, uses in seen.items():
        if len(uses) != 1:
            raise SystemExit(f"{key}: {len(uses)} distinct weights across the graph's repeats")
        (use,) = uses
        if len(use) == 1:
            out[key] = g.value(use[0])
        else:
            out[key + ".weight"] = np.ascontiguousarray(g.value(use[0]).T)
            out[key + ".bias"] = g.value(use[1])
    left = sorted(g.tensors() - g.used)
    if left:
        raise SystemExit(f"greedy: {len(left)} float tensors of no known kind: {left[:8]}")
    return {k.replace("joint.joint_net.2", "joint.out").replace("decoder.prediction.embed", "decoder.embed"): v
            for k, v in out.items()}


def same(a: dict, b: dict) -> list[str]:
    keys = sorted(a.keys() ^ b.keys())
    keys += [k for k in sorted(a.keys() & b.keys())
             if (a[k].dtype, a[k].shape, a[k].tobytes()) != (b[k].dtype, b[k].shape, b[k].tobytes())]
    return keys


def build(package: Path, meta: dict, precision: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """`precision`'s file's arrays and metadata, from every lookahead."""
    manifest = json.loads((package / "manifest.json").read_text())["files"]
    graph = ENCODER[precision]
    arrays, sources, first = {}, {}, None
    for look in meta["lookaheads"]:
        right = look["right"]
        path = package / look[graph]
        model = onnx.load(str(path), load_external_data=False)
        data = {e.value for t in model.graph.initializer for e in t.external_data if e.key == "location"}
        onnx.load_external_data_for_model(model, str(path.parent))
        shared, scales = encoder(model) if precision == "fp8" else (encoder32(model), {})
        shared.update(greedy(onnx.load(str(package / look["greedy"]))))
        if first is None:
            first = shared
            arrays.update(shared)
        elif differ := same(first, shared):
            raise SystemExit(f"R={right}: the lookaheads' weights differ: {differ[:5]}")
        arrays.update({f"r{right}.{k}": v for k, v in scales.items()})
        for name in [look[graph], *sorted(data), look["greedy"]]:
            sources[name] = manifest[name]["sha256"]
    return arrays, {"format": FORMAT, "precision": precision, "sources": json.dumps(sources, sort_keys=True)}


def quantiser(key: str) -> bool:
    """A lookahead's activation quantiser scale, `r<R>.<role>`."""
    return key.startswith("r") and key.split(".")[0][1:].isdigit()


def unshared(fp8: dict, fp16: dict) -> list[str]:
    """The arrays the fp16 file holds otherwise than the FP8 file: each but
    the FP8 products, their scales and the quantisers' must be equal, and
    each product's fp16 weight must have its FP8 one's shape."""
    products = {k for k, a in fp8.items() if a.dtype == FP8}
    scales = {k.removesuffix(".weight") + ".scale" for k in products}
    want = {k: a for k, a in fp8.items() if k not in products | scales and not quantiser(k)}
    differ = same(want, {k: a for k, a in fp16.items() if k not in products})
    return differ + [k for k in sorted(products)
                     if k not in fp16 or (fp16[k].dtype, fp16[k].shape) != (np.dtype(np.float16), fp8[k].shape)]


def report(arrays: dict, path: Path) -> list[str]:
    """Done-when 5: whether the lookaheads' scales differ, and the file's size."""
    by_role = defaultdict(dict)
    for k, a in arrays.items():
        if quantiser(k):
            right, role = k.split(".", 1)
            by_role[role][right] = a.tobytes()
    rights = sorted({r for v in by_role.values() for r in v}, key=lambda r: int(r[1:]))
    lines = [f"{r}: {sum(r in v for v in by_role.values())} quantisers" for r in rights]
    for i, a in enumerate(rights):
        for b in rights[i + 1:]:
            both = [v for v in by_role.values() if a in v and b in v]
            lines.append(f"{a} and {b}: {sum(v[a] != v[b] for v in both)} of the {len(both)} quantisers both have differ")
    lines.append(f"{path.name}: {path.stat().st_size} bytes, {len(arrays)} arrays")
    return lines


def package(out: Path) -> None:
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text())
    precisions = ["fp8", "fp16"] if seal.precision(meta) == "fp8" else ["fp16"]
    built, written = {}, []
    try:
        for precision in precisions:
            arrays, metadata = build(out, meta, precision)
            path = out / FILES[precision]
            save(path, arrays, metadata)
            written.append(path)
            failed = runtime_check.failures(out, path, precision)
            if failed:
                raise SystemExit(f"{path.name} against the graphs: {len(failed)} failures: {failed[:10]}")
            built[precision] = arrays
        if differ := "fp8" in built and unshared(built["fp8"], built["fp16"]):
            raise SystemExit(f"the fp16 file holds {len(differ)} arrays otherwise than the FP8 file: {differ[:10]}")
    except SystemExit:
        for path in written:
            path.unlink()
        raise
    meta["runtime"] = {precision: FILES[precision] for precision in precisions}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    seal.seal(out)
    for precision, path in zip(precisions, written):
        for line in report(built[precision], path):
            print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    package(ap.parse_args().package)


if __name__ == "__main__":
    main()
