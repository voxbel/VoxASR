"""Each lookahead's encoders with fp16 state, for TensorRT:
encoder-r<R>.s16.onnx beside encoder-r<R>.onnx, and encoder-r<R>.fp8.s16.onnx
beside the FP8 encoder where the package has one. Each is its encoder with
the state inputs and outputs (each input with a `_next` output) in fp16,
through a Cast to fp32 at each such input and a Cast to fp16 at each such
output; nothing else of the graph changes, and it reads its weights from its
encoder's weights file. meta.json names them per lookahead (`encoder_s16`,
`encoder_fp8_s16`), and the manifest is sealed again.

    python -I tools/export/s16.py --package DIR
"""

import argparse
import json
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seal  # noqa: E402


def surgery(model: onnx.ModelProto) -> onnx.ModelProto:
    """`model` with its fp32 state in fp16, in place; refused without any."""
    g = model.graph
    outputs = {o.name: o for o in g.output}
    states = [i for i in g.input if i.name + "_next" in outputs and i.type.tensor_type.elem_type == TensorProto.FLOAT]
    if not states:
        sys.exit(f"{g.name}: no fp32 state, an input with a `_next` output")
    first, last = [], []
    for i in states:
        inside = f"{i.name}/fp32"
        for n in g.node:
            n.input[:] = [inside if x == i.name else x for x in n.input]
        first.append(helper.make_node("Cast", [i.name], [inside], to=TensorProto.FLOAT, name=f"/state/{i.name}/fp32"))
        i.type.tensor_type.elem_type = TensorProto.FLOAT16
        out = outputs[i.name + "_next"]
        made = f"{out.name}/fp32"
        for n in g.node:
            n.output[:] = [made if x == out.name else x for x in n.output]
            n.input[:] = [made if x == out.name else x for x in n.input]
        last.append(helper.make_node("Cast", [made], [out.name], to=TensorProto.FLOAT16, name=f"/state/{out.name}/fp16"))
        out.type.tensor_type.elem_type = TensorProto.FLOAT16
    nodes = first + list(g.node) + last
    del g.node[:]
    g.node.extend(nodes)
    return model


def write(src: Path, dst: Path) -> None:
    """The graph at `src` with fp16 state, at `dst` beside it, reading the
    weights from where `src` keeps them."""
    if src.parent.resolve() != dst.parent.resolve():
        sys.exit(f"{dst} is not beside {src}: its weights' paths are relative to it")
    model = surgery(onnx.load(str(src), load_external_data=False))
    onnx.save_model(model, str(dst))
    onnx.checker.check_model(str(dst))


def package(out: Path) -> None:
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text())
    for look in meta["lookaheads"]:
        for key in ("encoder", "encoder_fp8"):
            if key not in look:
                continue
            src = out / look[key]
            dst = src.with_name(src.name.removesuffix(".onnx") + ".s16.onnx")
            write(src, dst)
            look[f"{key}_s16"] = dst.name
            print(f"R={look['right']}: {dst.name}", flush=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    seal.seal(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    args = ap.parse_args()
    package(args.package)


if __name__ == "__main__":
    main()
