"""Each lookahead's encoder in FP8: NVIDIA ModelOpt, pinned in
tools/export/package.sh, quantises the package's encoder from calibrate.py's
inputs into encoder-r<R>.fp8.onnx beside it, its weights in
encoder-r<R>.fp8.data. meta.json names it per lookahead, calibrate.py's
calibration.json goes into the package beside it, and the manifest is
sealed again. The greedy graphs are left as they are.

The pre-encoder stays in fp16 (`--nodes_to_exclude`), and a graph with any
of it quantised is refused. Quantised at 160 ms, the encoder's relative
error against fp32 has already reached 7.8% at the pre-encoder's output
(9.6% at the encoder's, measured layer by layer), and over three calibration
seeds it cost about 0.1 points of WER on test-other through G.711, while
quantising it saves no measured step time.

ModelOpt takes opset 19, and the export is opset 17: each Split's output
count is written out before the conversion, as the prototype's opset19.py
did.

    python -I tools/export/fp8.py --package DIR --calibration DIR
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import onnx
from onnx import helper, version_converter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seal  # noqa: E402

UNQUANTISED = "/pre_encode/"


def opset19(src: Path, dst: Path) -> int:
    """`src` at opset 19 as `dst`, in the same directory, reading the
    weights `src` keeps beside it; the Splits whose output count it had to
    write out. The weights stay out of the converter: inline they pass
    protobuf's 2 GB limit."""
    m = onnx.load(str(src), load_external_data=False)
    m = version_converter.convert_version(m, 19)
    fixed = 0
    for g in [m.graph] + [a.g for n in m.graph.node for a in n.attribute if a.type == onnx.AttributeProto.GRAPH]:
        for n in g.node:
            if n.op_type == "Split" and len(n.input) < 2 and not any(a.name == "num_outputs" for a in n.attribute):
                n.attribute.append(helper.make_attribute("num_outputs", len(n.output)))
                fixed += 1
    assert dst.parent == src.parent, "the weights are read where src keeps them"
    onnx.save(m, str(dst))
    onnx.checker.check_model(str(dst))
    return fixed


def checked(graph: onnx.ModelProto, right: int) -> None:
    """Refuses `graph` if a node under UNQUANTISED takes a dequantised input."""
    dq = {o for n in graph.graph.node if n.op_type == "DequantizeLinear" for o in n.output}
    hit = sorted(n.name for n in graph.graph.node if n.name.startswith(UNQUANTISED) and any(i in dq for i in n.input))
    if hit:
        raise SystemExit(f"R={right}: quantised under {UNQUANTISED}: {', '.join(hit)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True, help="calibrate.py's calib-r<R>.npz files")
    args = ap.parse_args()
    meta_path = args.package / "meta.json"
    meta = json.loads(meta_path.read_text())
    for look in meta["lookaheads"]:
        right, t0 = look["right"], time.time()
        name = f"encoder-r{right}.fp8.onnx"
        # Beside its weights for ModelOpt to read: onnx's checker refuses them linked from elsewhere.
        src19 = args.package / f"encoder-r{right}.opset19.onnx"
        with tempfile.TemporaryDirectory(dir=args.package.parent) as tmp:
            try:
                fixed = opset19(args.package / look["encoder"], src19)
                out = Path(tmp) / name
                subprocess.run([sys.executable, "-m", "modelopt.onnx.quantization", "--onnx_path", str(src19),
                                "--quantize_mode", "fp8", "--calibration_data_path",
                                str(args.calibration / f"calib-r{right}.npz"), "--output_path", str(out),
                                "--use_external_data_format", "--nodes_to_exclude", f"{UNQUANTISED}.*"], check=True)
                graph = onnx.load(str(out))
                checked(graph, right)
            finally:
                src19.unlink(missing_ok=True)
        onnx.save_model(graph, str(args.package / name), save_as_external_data=True, all_tensors_to_one_file=True,
                        location=f"encoder-r{right}.fp8.data", size_threshold=1024)
        quantized = sum(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in graph.graph.node)
        print(f"R={right}: {fixed} Splits written out, {quantized} Q/DQ nodes, {time.time() - t0:.0f} s", flush=True)
        look["encoder_fp8"] = name
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    shutil.copyfile(args.calibration / "calibration.json", args.package / "calibration.json")
    seal.seal(args.package)


if __name__ == "__main__":
    main()
