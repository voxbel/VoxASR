"""The pre-encoder's references: the FP8
graph's pre-encoder (fp16; NeMo's depthwise-striding subsampling) cut out
of a package's encoder, run on the CPU provider on the feed's windows, with
every tensor at our kernels' boundaries as an output, and its parameters
and each Pad's pads read from the graph by name. Writes a blob.py
directory that pre_ref.py's NumPy reading and voxasr-cuda-check's pre-*
commands read.

    python -I tools/cuda/pre_refs.py --encoder ENCODER.fp8.onnx --feed FEED.npz --out DIR

FEED is capture.py's --encoder-feed (audio_signal [rows][128][window] and
length); every window is whole (length = window), as the server passes
them, and a shorter one is refused.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from onnx.utils import Extractor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402

P = "/pre_encode/conv/"
# Our kernels' boundaries, by the graph's tensors: name in the blob, tensor.
STAGES = {
    "x16": P + "Mul_3_output_0",
    "conv0": P + "conv.1/Relu_output_0",
    "dw2_in": P + "Mul_9_output_0",
    "dw2": P + "conv.2/Conv_output_0",
    "pw3_in": P + "Mul_13_output_0",
    "pw3": P + "conv.1_1/Relu_output_0",
    "dw5_in": P + "Mul_17_output_0",
    "dw5": P + "conv.5/Conv_output_0",
    "pw6_in": P + "Mul_21_output_0",
    "pw6": P + "conv.1_2/Relu_output_0",
    "flat": "/pre_encode/Reshape_output_0",
    "mm": "/pre_encode/out/MatMul_output_0",
    "add": "/pre_encode/out/Add_output_0",
    "out": "/Slice_output_0",
}
PADS = {"pad0": P + "conv.0/Reshape_1_output_0", "pad2": P + "conv.2/Reshape_1_output_0",
        "pad5": P + "conv.5/Reshape_1_output_0"}
CONVS = ["conv.0", "conv.2", "conv.3", "conv.5", "conv.6"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--feed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    feed = np.load(a.feed)
    x, length = feed["audio_signal"], feed["length"]
    if np.any(length != x.shape[2]):
        raise SystemExit(f"a window shorter than {x.shape[2]} frames: the kernels assume whole windows")
    m = onnx.load(str(a.encoder))
    g = m.graph
    nodes = {n.name: n for n in g.node}
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    outputs = list(STAGES.values()) + list(PADS.values())
    sub = Extractor(m).extract_model(["audio_signal", "length"], outputs)
    s = ort.InferenceSession(sub.SerializeToString(), providers=["CPUExecutionProvider"],
                             sess_options=ort.SessionOptions())
    got = dict(zip(outputs, s.run(None, {"audio_signal": x, "length": length})))
    arrays = {"audio": x, **{k: got[t] for k, t in STAGES.items()}}
    attrs = {"pads": {k: got[t].tolist() for k, t in PADS.items()}, "convs": {}}
    for c in CONVS:
        n = nodes[f"{P}{c}/Conv"]
        w, b = n.input[1], n.input[2]
        arrays[f"{c}.weight"], arrays[f"{c}.bias"] = init[w], init[b]
        attrs["convs"][c] = {a.name: list(onnx.helper.get_attribute_value(a)) if a.type == onnx.AttributeProto.INTS
                             else onnx.helper.get_attribute_value(a) for a in n.attribute}
    mm, add = nodes["/pre_encode/out/MatMul"], nodes["/pre_encode/out/Add"]
    arrays["out.weight"] = init[mm.input[1]]
    (bias,) = [i for i in add.input if i in init]
    arrays["out.bias"] = init[bias]
    blob.save(a.out, arrays, attrs)
    print(f"wrote {a.out}: {x.shape[0]} rows; pads {attrs['pads']}; "
          + ", ".join(f"{k} {list(v.shape)} {v.dtype}" for k, v in arrays.items()))


if __name__ == "__main__":
    main()
