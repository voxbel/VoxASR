"""The calibration rule's box check (`voxasr_model::calibration::scales`), ModelOpt's
side and the fp32 graph's: each FP8 activation quantiser's maximum on the
package's fp32 graph, collected as ModelOpt 0.47.0's max calibration
collects it, beside the scale ModelOpt gave that quantiser and the roles
its concat elimination gave one scale, for the rule's probe
(crates/model/tests/gpu.rs, probe_the_rule_).

ModelOpt ran ONNX Runtime's calibrator on the CPU provider, with graph
optimisation and the CPU arena off, on the opset 19 graph fp8.py gives it,
one sample a run: its CalibrationDataProvider splits calibrate.py's arrays
to the graph's batch, 1. Each role's tensor is its quantiser's input in
ModelOpt's FP8 graph, by runtime.py's roles. Run with ModelOpt's venv:

    VENV/bin/python -I tools/cuda/rule_maxima.py --package PKG --calibration DIR --work WORK

DIR is calibrate.py's --out; its calibration.json must be the package's
byte for byte. WORK holds, per lookahead, encoder-r<R>.opset19.onnx beside
the package's encoder weights, and ModelOpt's encoder-r<R>.fp8.onnx made
from it and DIR with --calibration_method max --calibration_eps cpu.
Writes WORK/maxima.json (each `r<R>.<role>`'s maximum, as float32 bits),
and maxima.linear16.json and maxima.mulaw.json (over each encoding's samples
alone, by calibration.json), WORK/scales.json (ModelOpt's scale by role, as
fp16 bits) and WORK/groups.json (per lookahead, the roles one group of
ModelOpt's concat elimination holds). With --roles, the roles come from the
package's own FP8 graphs instead of ModelOpt's, and only the maxima are
written. They are the model's statistics: they stay on the GPU machine.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))
import runtime  # noqa: E402


def session(path: Path):
    """An ONNX Runtime session as ModelOpt's calibrator opens one
    (ort_patching._create_inference_session_with_ep_config)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
    so.enable_cpu_mem_arena = False
    return ort.InferenceSession(
        str(path), sess_options=so, providers=[("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})]
    )


def augmented(src: Path, dst: Path, tensors: list[str]) -> None:
    """`src` with `tensors` added as outputs, as `dst` beside it, its weights still read from beside `src`."""
    m = onnx.load(str(src), load_external_data=False)
    inferred = onnx.shape_inference.infer_shapes(m)
    known = {v.name: v for v in [*inferred.graph.value_info, *inferred.graph.input, *inferred.graph.output]}
    have = {o.name for o in m.graph.output}
    for t in tensors:
        if t not in known:
            raise SystemExit(f"{src.name}: {t} is not a tensor of the fp32 graph")
        if known[t].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            raise SystemExit(f"{src.name}: {t} is not float32")
        if t not in have:
            m.graph.output.append(known[t])
    assert dst.parent == src.parent, "the weights are read where src keeps them"
    onnx.save(m, str(dst))


def groups(fp32: Path, fp8: onnx.ModelProto, by_tensor: dict[str, str]) -> list[list[str]]:
    """The roles of each tensor group ModelOpt's concat elimination forms
    on `fp32` for the nodes `fp8` quantises
    (graph_utils.get_concat_eliminated_tensors). A member with no role
    is left out only when it is an input of a Concat whose output is in its
    group: that output holds all of it, so it cannot move the group's maximum."""
    from modelopt.onnx.quantization.graph_utils import get_concat_eliminated_tensors

    m = onnx.load(str(fp32), load_external_data=False)
    dq = {o for n in fp8.graph.node if n.op_type == "DequantizeLinear" for o in n.output}
    quantised = [n.name for n in fp8.graph.node if any(i in dq for i in n.input)]
    found = get_concat_eliminated_tensors(m, quantised)
    concat_inputs = {o: set(n.input) for n in m.graph.node if n.op_type == "Concat" for o in n.output}
    out = []
    for g in found.values():
        g = set(g)
        for t in g - set(by_tensor):
            if not any(t in concat_inputs.get(o, ()) for o in g & set(by_tensor)):
                raise SystemExit(f"{t}: in a concat elimination group with no role, nor in a Concat whose output has one")
        roles = sorted(by_tensor[t] for t in g if t in by_tensor)
        if roles not in out:
            out.append(roles)
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--roles", action="store_true", help="the roles from the package's FP8 graphs")
    a = ap.parse_args()
    if (a.calibration / "calibration.json").read_bytes() != (a.package / "calibration.json").read_bytes():
        raise SystemExit(f"{a.calibration}/calibration.json: not the package's draw")
    meta = json.loads((a.package / "meta.json").read_text())
    drawn = json.loads((a.calibration / "calibration.json").read_text())["lookaheads"]
    maxima, scales, grouped = {}, {}, {}
    by_audio = {"linear16": {}, "mulaw": {}}
    for look in meta["lookaheads"]:
        right, t0 = look["right"], time.time()
        fp8 = onnx.load(str((a.package / look["encoder_fp8"]) if a.roles else (a.work / f"encoder-r{right}.fp8.onnx")))
        g = runtime.Graph(fp8)
        found = runtime.roles(g, runtime.layer_count(g))
        acts = [n for n in g.nodes.values() if n.op_type == "QuantizeLinear" and n.input[0] not in g.init]
        if sorted(id(q) for q in found.values()) != sorted(id(q) for q in acts):
            raise SystemExit(f"R={right}: the roles are not ModelOpt's activation quantisers one for one")
        tensor = {role: q.input[0] for role, q in found.items()}
        if not a.roles:
            for role, q in found.items():
                scales[f"r{right}.{role}"] = int(g.scale(q).astype(np.float16).view(np.uint16))
        src = a.work / f"encoder-r{right}.opset19.onnx"
        aug = a.work / f"encoder-r{right}.maxima.onnx"
        names = sorted(set(tensor.values()))
        augmented(src, aug, names)
        s = session(aug)
        feeds = np.load(a.calibration / f"calib-r{right}.npz")
        inputs = [i.name for i in s.get_inputs()]
        n = len(feeds[inputs[0]])
        audio = [w["audio"] for w in drawn[str(look["lookahead_ms"])]]
        if len(audio) != n:
            raise SystemExit(f"R={right}: {n} samples, and calibration.json lists {len(audio)}")
        peak = {t: np.float32(0) for t in names}
        peak_by = {e: {t: np.float32(0) for t in names} for e in by_audio}
        for k in range(n):
            out = s.run(names, {i: feeds[i][k : k + 1] for i in inputs})
            for t, x in zip(names, out, strict=True):
                if x.size:
                    m = np.abs(x).max()
                    peak[t] = max(peak[t], m)
                    peak_by[audio[k]][t] = max(peak_by[audio[k]][t], m)
        aug.unlink()
        for role, t in tensor.items():
            maxima[f"r{right}.{role}"] = int(np.float32(peak[t]).view(np.uint32))
            for e in by_audio:
                by_audio[e][f"r{right}.{role}"] = int(np.float32(peak_by[e][t]).view(np.uint32))
        if not a.roles:
            grouped[str(right)] = groups(src, fp8, {t: role for role, t in tensor.items()})
        print(f"R={right}: {len(found)} roles, {n} samples, {len(grouped.get(str(right), []))} groups, "
              f"{time.time() - t0:.0f} s", flush=True)
    files = [("maxima", maxima), ("maxima.linear16", by_audio["linear16"]), ("maxima.mulaw", by_audio["mulaw"])]
    if not a.roles:
        files += [("scales", scales), ("groups", grouped)]
    for name, data in files:
        (a.work / f"{name}.json").write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
