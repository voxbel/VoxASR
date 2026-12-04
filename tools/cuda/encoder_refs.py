"""Every layer's references from one run of the whole FP8 encoder on ONNX
Runtime's CPU provider op by op, as tools/layer_reference.py's `refs` makes
layer 0's from the cut-out layer: each layer's inputs as the host reads
them, its outputs (`ref8_out`, `ref8_att_next`, `ref8_conv_next`) and its
tensors at each of our kernels' boundaries (`ref8_<stage>`,
extract_layer.py's stages). A layer's input is the layer before's output
as the graph computed it, and its caches are the encoder's own, sliced out
by the per-layer Gathers the graph has. No TensorRT or fp32 references:
those come from cutting out a layer, which only layer 0 allows without
its mask nodes.

    python -I tools/encoder_refs.py --encoder ENCODER.fp8.s16.onnx --feed FEED.npz --inputs inputs-layer-184.npz \\
        --out RUN/layers [--right R]
    python -I tools/encoder_refs.py --fp32 --encoder ENCODER.s16.onnx --feed FEED.npz --inputs inputs-layer-184.npz \\
        --out RUN/layers16 [--right R]

R is the encoder's right context (1, 160 ms, if not given): a step's T = R + 1
frames.

FEED is capture.py's --encoder-feed; INPUTS its --out, for each row's ring
head. Writes RUN/layers/<L>/refs for each layer, and RUN/layers/encoder,
the encoder's own `outputs`.

With --fp32, the references of the fp16 path: the
fp32 graph with fp16 state, which takes the same feed, its
tensors at the same boundaries before the FP8 graph's quantisers, as
`ref32_<stage>` (and `ref32_out`, `ref32_att_next`, `ref32_conv_next`), in
fp32.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402
from extract_layer import stages  # noqa: E402

LAYERS = 24
SHARED = {"conv_mask": "/Slice_3_output_0", "mask": "/Slice_4_output_0", "pos": "/pos_enc/Slice_output_0"}
BOOLS = set(SHARED.values()) - {SHARED["pos"]}
CACHED, CONV_CACHE = 70, 8


def layer_gathers(m, state: str) -> dict[int, str]:
    """Each layer's slice of a state input: the state through its Casts and
    the layer-first Transpose to one Gather on axis 0 per layer."""
    from onnx import helper, numpy_helper

    consumers = {}
    for n in m.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    consts = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in m.graph.node if n.op_type == "Constant"}
    x = state
    while len(consumers.get(x, [])) == 1 and consumers[x][0].op_type == "Cast":
        x = consumers[x][0].output[0]
    (tr,) = consumers[x]
    perm = next(helper.get_attribute_value(a) for a in tr.attribute if a.name == "perm")
    if tr.op_type != "Transpose" or list(perm)[:2] != [1, 0]:
        raise SystemExit(f"{state}: {tr.name} is not the layer-first Transpose")
    out = {}
    for g in consumers[tr.output[0]]:
        if g.op_type != "Gather":
            raise SystemExit(f"{state}: {g.name} reads the layer-first state but is not a Gather")
        out[int(consts[g.input[1]])] = g.output[0]
    if sorted(out) != list(range(LAYERS)):
        raise SystemExit(f"{state}: Gathers for layers {sorted(out)}")
    return out


def next_cache(m, gather: str) -> str:
    """A layer's next attention cache: the Concat of its cache's kept frames
    (a Slice of the Gather) and the new ones. Its name moves with the layer."""
    consumers = {}
    for n in m.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    (cut,) = [n for n in consumers[gather] if n.op_type == "Slice"]
    (nxt,) = consumers[cut.output[0]]
    if nxt.op_type != "Concat":
        raise SystemExit(f"{gather}: its kept frames go to {nxt.op_type}, not a Concat")
    return nxt.output[0]


def main() -> None:
    import onnx
    import onnxruntime as ort

    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--feed", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--right", type=int, default=1)
    ap.add_argument("--fp32", action="store_true", help="the fp32 graph's references, ref32_<stage>")
    a = ap.parse_args()
    ref = "ref32" if a.fp32 else "ref8"
    t = a.right + 1
    slots = CONV_CACHE + t
    m = onnx.load(str(a.encoder), load_external_data=False)
    att = layer_gathers(m, "cache_last_channel")
    conv = layer_gathers(m, "cache_last_time")
    per_layer = {}
    for layer in range(LAYERS):
        p = f"/layers.{layer}/"
        names = {
            "x": f"/layers.{layer - 1}/norm_out/LayerNormalization_output_0" if layer else "/Slice_output_0",
            "att_cache": att[layer], "conv_cache": conv[layer],
            f"{ref}_out": p + "norm_out/LayerNormalization_output_0",
            f"{ref}_att_next": next_cache(m, att[layer]),
            f"{ref}_conv_next": p + "conv/depthwise_conv/Slice_2_output_0",
        }
        names.update({f"{ref}_{k}": v for k, v in stages(layer, quantised=not a.fp32).items()})
        per_layer[layer] = names
    wanted = sorted({n for names in per_layer.values() for n in names.values()} | set(SHARED.values()))
    known = {o for n in m.graph.node for o in n.output}
    missing = [n for n in wanted if n not in known]
    if missing:
        raise SystemExit(f"not in {a.encoder}: {missing[:5]}")
    types = {v.name: v.type.tensor_type.elem_type for v in m.graph.value_info}
    graph_outputs = {o.name for o in m.graph.output}
    for n in wanted:
        if n not in graph_outputs:
            floats = onnx.TensorProto.FLOAT if a.fp32 else onnx.TensorProto.FLOAT16
            elem = types.get(n, onnx.TensorProto.BOOL if n in BOOLS else floats)
            m.graph.output.append(onnx.helper.make_tensor_value_info(n, elem, None))
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    o.add_session_config_entry("session.model_external_initializers_file_folder_path", str(a.encoder.parent))
    s = ort.InferenceSession(m.SerializeToString(), o, providers=["CPUExecutionProvider"])
    feed = dict(np.load(a.feed))
    feed = {i.name: feed[i.name] for i in s.get_inputs()}
    outs = wanted + ["outputs"]
    got = dict(zip(outs, s.run(outs, feed)))
    heads = np.load(a.inputs)["ring_head"]
    # The conv cache's ring of 8 + T slots, its head at a slot a stream's takes (multiples of gcd(T, slots)),
    # as tools/layer_reference.py draws it at 160 ms.
    g = math.gcd(t, slots)
    conv_head = np.random.default_rng(2).integers(0, slots // g, size=heads.shape[0]).astype(np.int32) * g
    rows = got["outputs"].shape[0]
    shapes = {"x": (rows, t, 1024), "att_cache": (rows, CACHED, 1024), "conv_cache": (rows, 1024, CONV_CACHE),
              f"{ref}_out": (rows, t, 1024), f"{ref}_att_next": (rows, CACHED, 1024),
              f"{ref}_conv_next": (rows, 1024, CONV_CACHE)}
    for layer, names in per_layer.items():
        arrays = {k: got[v] for k, v in names.items()}
        wrong = {k: arrays[k].shape for k, want in shapes.items() if arrays[k].shape != want}
        if wrong:
            raise SystemExit(f"layer {layer}: {wrong}, not {shapes}")
        arrays.update({k: got[v] for k, v in SHARED.items()})
        arrays["ring_head"], arrays["conv_head"] = heads, conv_head
        blob.save(a.out / str(layer) / "refs", arrays, {"layer": layer, "provenance": f"{a.encoder} on {a.feed}"})
    blob.save(a.out / "encoder", {"outputs": got["outputs"]}, {"provenance": f"{a.encoder} on {a.feed}"})
    print(f"{a.out}: {LAYERS} layers' refs from {len(wanted)} of the encoder's tensors; "
          f"outputs {got['outputs'].dtype}{list(got['outputs'].shape)}")


if __name__ == "__main__":
    main()
