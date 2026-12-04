"""The encoder's pre-encoder cut out of a whole encoder graph: the audio
window and lengths in; the residual stream layer 0 takes, both masks and
the position encoding out. What our own layers would still take from
TensorRT, timed alone.

    python -I tools/extract_pre.py ENCODER.fp8.s16.onnx OUT.onnx

The cut keeps every input the outputs need; it is refused if that is any
cache.
"""

import sys

import onnx
from onnx.utils import Extractor

OUTPUTS = ["/Slice_output_0", "/Slice_3_output_0", "/Slice_4_output_0", "/pos_enc/Slice_output_0"]


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    m = onnx.load(src)
    producers = {o: n for n in m.graph.node for o in n.output}
    inputs = {i.name for i in m.graph.input}
    need, seen, stack = set(), set(), list(OUTPUTS)
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        if x in inputs:
            need.add(x)
        elif x in producers:
            stack += [i for i in producers[x].input if i]
    if need & {"cache_last_channel", "cache_last_time"}:
        raise SystemExit(f"the pre-encoder's outputs read {sorted(need)}")
    sub = Extractor(m).extract_model(sorted(need), OUTPUTS)
    onnx.save_model(sub, dst)
    print(f"wrote {dst}: inputs {sorted(need)}, {len(sub.graph.node)} nodes, outputs {OUTPUTS}")


if __name__ == "__main__":
    main()
