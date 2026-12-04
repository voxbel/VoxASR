"""Layer 0's attention inputs at --rows rows (with --layer, the whole
layer's), as the server's FP8 encoder meets them. Each row is an utterance of LibriSpeech dev-clean or dev-other
(FP8 calibration's sets, never a scored one) as 16 kHz linear16, streamed
through the package's fp32 encoder at right context --right (1, 160 ms, if
not given) up to a window drawn with --seed, as tools/export/calibrate.py
draws its samples. The batch of those windows then runs once through that
lookahead's encoder-r<R>.fp8.s16.onnx, with layer 0's attention block's
inputs and outputs added to the graph's outputs. Both run on ONNX
Runtime's CPU provider.

    python -I tools/capture.py --repo SRC --package PKG --manifest DEV/manifest.jsonl \\
        --checkpoint CKPT --out inputs.npz [--right R] [--rows 184] [--seed 1] [--layer] \\
        [--encoder-feed FEED.npz] [--greedy-feed GREEDY.npz]

--repo is the VoxASR tree whose tools/export it imports.

The npz holds the block's inputs under their graph names, the encoder's
own values of the block's outputs (as `want:<name>`), each
row's ring head (`ring_head`, drawn with --seed from the slots a stream's
head takes: multiples of gcd(T, FRAMES) below FRAMES, T = R + 1 and FRAMES
= 70 + T; the even slots below 72 at 160 ms),
and `provenance`, JSON: each row's utterance and window.

Layer 0's cache goes in as the FP8 path holds it: each frame through that
layer's input quantiser, as every frame the FP8 graph writes there is.

--greedy-feed also runs the package's fp32 greedy graph on each window
before the picked one, and saves greedy search's inputs at it: the FP8
encoder's output (`enc`) and the prediction network's state entering the
window (`g`, `h`, `c`), as the server would hand them over.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

LAYER_IN = "/layers.0/norm_self_att/LayerNormalization_output_0"
INPUTS = [LAYER_IN, "/Gather_2_output_0", "/pos_enc/Slice_output_0", "/Slice_4_output_0"]
OUTPUTS = ["/layers.0/self_attn/linear_out/MatMul_output_0", "/layers.0/self_attn/Concat_1_output_0"]
# The whole layer: the residual stream, both caches, the conv module's frame mask, attention's mask and
# the position encoding in; the layer's output and both next caches out.
LAYER_INPUTS = ["/Slice_output_0", "/Gather_2_output_0", "/Gather_3_output_0", "/Slice_3_output_0",
                "/Slice_4_output_0", "/pos_enc/Slice_output_0"]
LAYER_OUTPUTS = ["/layers.0/norm_out/LayerNormalization_output_0", "/layers.0/self_attn/Concat_1_output_0",
                 "/layers.0/conv/depthwise_conv/Slice_2_output_0"]
BOOLS = {"/Slice_3_output_0", "/Slice_4_output_0"}
SETS = ("dev-clean", "dev-other")


def cpu_session(model: bytes, weights: Path, ort):
    """The CPU provider without graph rewrites, which move FP8 Q/DQ pairs
    past Transposes the CPU provider cannot run in FP8; the model's external
    data read from `weights`, so nothing is linked or copied beside it
    (onnx refuses a weights file with a second hard link)."""
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    o.add_session_config_entry("session.model_external_initializers_file_folder_path", str(weights))
    return ort.InferenceSession(model, o, providers=["CPUExecutionProvider"])


def with_outputs(src: Path, names: list[str]) -> bytes:
    """`src` with `names` added to its outputs, serialised."""
    import onnx

    m = onnx.load(str(src), load_external_data=False)
    types = {}
    for v in list(m.graph.value_info) + list(m.graph.input):
        types[v.name] = v.type.tensor_type.elem_type
    for n in names:
        elem = types.get(n, onnx.TensorProto.BOOL if n in BOOLS else onnx.TensorProto.FLOAT16)
        m.graph.output.append(onnx.helper.make_tensor_value_info(n, elem, None))
    return m.SerializeToString()


def fake_quant(x: np.ndarray, scale: np.ndarray, ort) -> np.ndarray:
    """ONNX Runtime's QuantizeLinear to float8e4m3fn and back, as the
    graph's Q/DQ pair computes it."""
    import onnx
    from onnx import TensorProto, helper

    g = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]),
         helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"])],
        "qdq",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, None)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, None)],
        [onnx.numpy_helper.from_array(scale.astype(np.float16), "s"),
         helper.make_tensor("z", TensorProto.FLOAT8E4M3FN, [], [0])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 19)])
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    return s.run(None, {"x": x.astype(np.float16)})[0]


def input_scale(encoder: Path) -> np.ndarray:
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(encoder), load_external_data=False)
    name = LAYER_IN + "_scale_1"
    t = next(t for t in m.graph.initializer if t.name == name)
    return numpy_helper.to_array(t)


def inputs_and_state(model, encoder, greedy, look: dict, x: np.ndarray, decoder: dict, pick: int, init):
    """calibrate.inputs' encoder inputs at window `pick`, and the greedy
    state entering it, each window before it decoded with `greedy`."""
    import streaming

    framing = look["framing"]
    p = model.preprocessor.featurizer
    x, count = streaming.padded(x, framing, p.hop_length, p.win_length)
    pick = min(pick, count - 1)
    ch = np.zeros([1, *decoder["cache_last_channel"]], dtype="float32")
    tm = np.zeros([1, *decoder["cache_last_time"]], dtype="float32")
    ln = np.zeros([1], dtype="int64")
    g, h, c = init
    for k, (chunk, length, _) in enumerate(streaming.windows(model, x, count)):
        feed = {"audio_signal": chunk.numpy(), "length": length.numpy(),
                "cache_last_channel": ch, "cache_last_time": tm, "cache_last_channel_len": ln}
        if k == pick:
            return {name: a[0].copy() for name, a in feed.items()}, (g[0].copy(), h[0].copy(), c[0].copy())
        enc, _, ch, tm, ln = encoder.run(None, feed)
        _, g, h, c, _ = greedy.run(None, {"enc": enc, "g": g, "h": h, "c": c})
    raise SystemExit("no window to pick")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True, help="prepare.py's manifest of dev-clean and dev-other")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--right", type=int, default=1, help="the lookahead's right context")
    ap.add_argument("--rows", type=int, default=184)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layer", action="store_true", help="the whole layer's inputs and outputs")
    ap.add_argument("--encoder-feed", type=Path, help="also the whole encoder's own inputs, as it took them")
    ap.add_argument("--greedy-feed", type=Path, help="also greedy search's inputs at the picked window")
    args = ap.parse_args(argv)
    inputs, outputs = (LAYER_INPUTS, LAYER_OUTPUTS) if args.layer else (INPUTS, OUTPUTS)

    sys.path.insert(0, str(args.repo / "tools/export"))
    import calibrate
    import onnxruntime as ort
    import streaming
    import torch

    torch.set_num_threads(16)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    pool = [r for r in rows if r["set"] in SETS]
    if len(pool) != len(rows):
        raise SystemExit(f"{args.manifest}: the capture takes {', '.join(SETS)} only")
    meta = json.loads((args.package / "meta.json").read_text())
    look = next(l for l in meta["lookaheads"] if l["right"] == args.right)
    decoder = {**meta["decoder"], **meta["encoder"]}
    model = streaming.load(args.checkpoint)
    streaming.set_lookahead(model, look["right"])
    fp32 = ort.InferenceSession(str(args.package / look["encoder"]), providers=["CPUExecutionProvider"])

    if args.greedy_feed:
        greedy = ort.InferenceSession(str(args.package / look["greedy"]), providers=["CPUExecutionProvider"])
        init = np.fromfile(args.package / "init_state.bin", dtype="<f4")
        hidden, layers = meta["decoder"]["pred_hidden"], meta["decoder"]["pred_layers"]
        init = (init[:hidden].reshape(1, hidden), init[hidden:hidden * (1 + layers)].reshape(1, layers, hidden),
                init[hidden * (1 + layers):].reshape(1, layers, hidden))

    rng = random.Random(args.seed)
    picked, records, states = [], [], []
    framing = streaming.Framing(**look["framing"])
    for u in rng.sample(pool, args.rows):
        x = calibrate.samples(u, args.manifest.parent, "linear16", None)
        windows = framing.windows_for(framing.cut(len(x), model.preprocessor.featurizer.hop_length))
        pick = rng.randrange(max(1, windows))
        if args.greedy_feed:
            feed, state = inputs_and_state(model, fp32, greedy, look, x, decoder, pick, init)
            picked.append(feed)
            states.append(state)
        else:
            picked.append(calibrate.inputs(model, fp32, look, x, decoder, pick))
        records.append({"id": u["id"], "set": u["set"], "window": pick})
    feed = {name: np.stack([p[name] for p in picked]) for name in picked[0]}

    encoder = args.package / look["encoder_fp8_s16"]
    channel = feed["cache_last_channel"].astype(np.float16)
    channel[:, 0] = fake_quant(channel[:, 0], input_scale(encoder), ort)
    feed["cache_last_channel"] = channel
    feed["cache_last_time"] = feed["cache_last_time"].astype(np.float16)

    s = cpu_session(with_outputs(encoder, inputs + outputs), encoder.parent, ort)
    feed = {i.name: feed[i.name] for i in s.get_inputs()}
    wanted = inputs + outputs + (["outputs"] if args.greedy_feed else [])
    got = dict(zip(wanted, s.run(wanted, feed)))
    if args.encoder_feed:
        np.savez(args.encoder_feed, **feed)
    if args.greedy_feed:
        g, h, c = (np.stack(v) for v in zip(*states))
        np.savez(args.greedy_feed, enc=got["outputs"], g=g, h=h, c=c,
                 provenance=np.array(json.dumps({"seed": args.seed, "encoder": str(encoder), "rows": records})))

    t = args.right + 1
    frames = meta["encoder"]["cache_last_channel"][1] + t
    heads = np.array([rng.randrange(0, frames, math.gcd(t, frames)) for _ in range(args.rows)], dtype=np.int32)
    out = {n: got[n] for n in inputs}
    out.update({f"want:{n}": got[n] for n in outputs})
    out["ring_head"] = heads
    out["provenance"] = np.array(json.dumps({"seed": args.seed, "encoder": str(encoder), "rows": records}))
    np.savez(args.out, **out)
    lens = feed["cache_last_channel_len"]
    print(f"{args.rows} rows; cache lengths min {lens.min()} median {int(np.median(lens))} max {lens.max()}; "
          f"{', '.join(f'{n} {got[n].dtype}{list(got[n].shape)}' for n in inputs + outputs)}")


if __name__ == "__main__":
    main()
