"""The package's greedy graph's weights (tools/export/package.py's Greedy),
as the host takes them: each product's weight laid out [out][in] in fp32
with its bias, the prediction network's embedding, and both LSTM layers'
input and recurrent weights in ONNX's gate order (i, o, f, c) with their
biases summed. The graph repeats its products for every frame and symbol
through Identity nodes; each repeat must resolve to the same initializer,
or the graph is refused.

    python -I tools/greedy_weights.py greedy-r1.onnx params-greedy/

Writes a tools/blob.py directory; its attrs hold the blank token, the
symbols a frame and the frames a step.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402


def refuse(why: str):
    raise SystemExit(f"refused: {why}")


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    m = onnx.load(str(src))
    g = m.graph
    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    alias = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity"}
    consts = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}

    def resolve(x: str) -> str:
        while x in alias:
            x = alias[x]
        return x

    by_role = defaultdict(set)
    consumers = defaultdict(list)
    for n in g.node:
        for i in n.input:
            consumers[i].append(n)
    for n in g.node:
        if n.op_type == "MatMul":
            w = resolve(n.input[1])
            if w not in inits:
                refuse(f"{n.name}'s weight {n.input[1]} is not an initializer")
            role = {(1024, 640): "enc", (640, 640): "pred", (640, 1025): "out"}.get(inits[w].shape)
            if role is None:
                refuse(f"{n.name}: a product of shape {inits[w].shape}")
            add = [c for c in consumers[n.output[0]] if c.op_type == "Add"]
            if len(add) != 1:
                refuse(f"{n.name} is not followed by one bias Add")
            bias = next(resolve(i) for i in add[0].input if i != n.output[0])
            by_role[role].add((w, bias))
        elif n.op_type == "LSTM":
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            if attrs != {"hidden_size": 640}:
                refuse(f"{n.name}: LSTM attributes {attrs}, not ONNX's defaults at 640")
            layer = "lstm2" if n.name.endswith("LSTM_1") else "lstm1"
            by_role[layer].add(tuple(resolve(i) for i in n.input[1:4]))
    for role in ("enc", "pred", "out", "lstm1", "lstm2"):
        if len(by_role[role]) != 1:
            refuse(f"{role}: {len(by_role[role])} distinct weights across the graph's repeats")
    (we, be), = by_role["enc"]
    (wp, bp), = by_role["pred"]
    (wo, bo), = by_role["out"]
    arrays = {
        "enc_w": inits[we].T, "enc_b": inits[be],
        "pred_w": inits[wp].T, "pred_b": inits[bp],
        "out_w": inits[wo].T, "out_b": inits[bo],
        "embed": inits["decoder.prediction.embed.weight"],
    }
    for layer in ("lstm1", "lstm2"):
        (w, r, b), = by_role[layer]
        arrays[f"{layer}_w"] = inits[w][0]
        arrays[f"{layer}_r"] = inits[r][0]
        arrays[f"{layer}_b"] = inits[b][0][:2560] + inits[b][0][2560:]
    arrays = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in arrays.items()}
    argmax = [n for n in g.node if n.op_type == "ArgMax"]
    lstm = [n for n in g.node if n.op_type == "LSTM"]
    frames = next(d.dim_value for d in g.input[0].type.tensor_type.shape.dim[2:])
    symbols = len(argmax) // frames
    if len(lstm) != 2 * len(argmax) or symbols * frames != len(argmax):
        refuse(f"{len(argmax)} ArgMax and {len(lstm)} LSTM nodes for {frames} frames")
    equal = [n for n in g.node if n.op_type == "Equal"]
    blanks = {int(consts.get(i, inits.get(resolve(i), np.array(-1)))) for n in equal for i in n.input
              if i in consts or resolve(i) in inits}
    if len(blanks) != 1:
        refuse(f"the blank token is not one constant: {blanks}")
    attrs = {"blank": blanks.pop(), "symbols": symbols, "frames": frames, "hidden": 640, "vocab": 1025}
    blob.save(out, arrays, attrs)
    print(f"wrote {out}: {attrs}; " + ", ".join(f"{k} {list(v.shape)}" for k, v in arrays.items()))


if __name__ == "__main__":
    main()
