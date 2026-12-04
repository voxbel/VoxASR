"""ONNX Runtime's side of the cuda backend's comparison with its FP8 path
(crates/backend-cuda/tests/gpu/backend.rs, probe_margins_for_onnx_runtimes_side):
each clip's recorded features through the FP8 encoder of the --ms lookahead
(160 if not given) with fp16 state on TensorRT, from the engines the probe's run built, then greedy
search on TensorRT. Beside it, for the spread between paths that should
agree: --rebuild N, N fresh TensorRT builds of the same path; --fp32, the
package's fp32 encoder on the CPU provider; --cpu, the FP8 encoder on the CPU
provider op by op on --threads threads, whose sums move with the count. Each
path's encoder time a step is printed. Without the probe's engines (DIR/trt),
TensorRT's replay is left out.
Each path's greedy search is the same graph, on TensorRT for TensorRT's paths
and on the CPU provider for the CPU's.

For each two paths, at each decision where their tokens differ it prints
both margins, the best non-blank logit less the blank's: ours as our greedy
kernel gave it, and each ONNX Runtime path's read by greedy_ref.py in
float64 on that path's encoder output along its own tokens. Every differing
decision is listed; after a clip's first, the two sides' prediction states
differ.

    tools/cuda/with-ort.sh VENV VENV/bin/python -I tools/cuda/ort_margins.py --package PKG [--ms MS] \\
        --params params-greedy --dump DIR [--rebuild N] [--fp32] [--cpu [--threads N]]
    tools/cuda/with-ort.sh VENV VENV/bin/python -I tools/cuda/ort_margins.py --package PKG [--ms MS] \\
        --dump DIR --record FIXTURE [--threads N]

--record-trt FIXTURE --rebuild N writes the other side of the test's bar: N
fresh TensorRT builds of the FP8 path (each from an empty engine cache, named
after the probe's), each clip's tokens a step, beside the package's manifest
key and each clip's features' hash (crates/backend-cuda/tests/fixtures/
trt-fp8-tokens-<ms>.json). With --precision fp16, of ONNX Runtime's fp16
path instead, the fp32 encoder with fp16 state in fp16 on TensorRT, after a
probe run in fp16 (trt-fp16-tokens-<ms>.json).

--record writes FIXTURE, the comparison test's reference at the lookahead
(crates/backend-cuda/tests/fixtures/cpu-fp8-tokens-<ms>.json): the FP8 graph and greedy search on the
CPU provider, each clip in its own process on --threads threads, its tokens a
step, beside the package's manifest key and each clip's features' hash
(FNV-1a over DIR/<id>.f32), which the test checks against its own run.

PARAMS is greedy_weights.py's directory for the lookahead's greedy-r<R>.onnx;
DIR the probe's VOXASR_MARGINS_OUT, from a run at the same lookahead. Exits 1 if TensorRT's replay does not
give the tokens the probe's ONNX Runtime run gave.
"""

import argparse
import hashlib
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from greedy_ref import TIE, Reading  # noqa: E402

# The encoder each path runs on TensorRT, with fp16 state.
ENCODER = {"fp8": "encoder_fp8_s16", "fp16": "encoder_s16"}
ENC_OUT = ["outputs", "encoded_lengths", "cache_last_channel_next", "cache_last_time_next", "cache_last_channel_next_len"]
GREEDY_OUT = ["tokens", "g_next", "h_next", "c_next", "saturated"]


def engine_dir(root: Path, stem: str, precision: str) -> Path:
    found = sorted(p for p in root.rglob(f"{stem}-*-{precision}-*") if p.is_dir())
    if len(found) != 1:
        raise SystemExit(f"{root}: {len(found)} engine directories for {stem} in {precision}, want 1")
    return found[0]


def trt_session(graph: Path, d: Path, shapes, fp16: bool) -> ort.InferenceSession:
    """A session as backend-ort builds it for the engine directory `d`, whose
    name ends in the profile's lo, opt and hi."""
    lo, opt, hi = (int(v) for v in d.name.rsplit("-", 3)[1:])
    trt = {"device_id": 0, "trt_fp16_enable": fp16, "trt_engine_cache_enable": True,
           "trt_engine_cache_path": str(d), "trt_timing_cache_enable": True, "trt_timing_cache_path": str(d),
           "trt_context_memory_sharing_enable": False, "trt_profile_min_shapes": shapes(lo),
           "trt_profile_opt_shapes": shapes(opt), "trt_profile_max_shapes": shapes(hi)}
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(str(graph), o, providers=[
        ("TensorrtExecutionProvider", trt),
        ("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"})])
    if s.get_providers()[0] != "TensorrtExecutionProvider":
        raise SystemExit(f"TensorRT did not load: {s.get_providers()}")
    return s


def cpu_session(graph: Path, threads: int) -> ort.InferenceSession:
    o = ort.SessionOptions()
    # Graph rewrites move FP8 Q/DQ pairs past Transposes the CPU provider cannot run in FP8.
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    # The CPU provider's sums move with its thread count.
    o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
    return ort.InferenceSession(str(graph), o, providers=["CPUExecutionProvider"])


def encode(s: ort.InferenceSession, feats: np.ndarray, meta: dict, window: int, fp16: bool) -> np.ndarray:
    """Each step's encoder output [steps, enc_dim, frames], the caches carried from a new stream's zeros."""
    dtype = np.float16 if fp16 else np.float32
    ch = np.zeros([1, *meta["encoder"]["cache_last_channel"]], dtype=dtype)
    tm = np.zeros([1, *meta["encoder"]["cache_last_time"]], dtype=dtype)
    ln = np.zeros([1], dtype=np.int64)
    length = np.array([window], dtype=np.int64)
    out = []
    for x in feats:
        enc, _, ch, tm, ln = s.run(ENC_OUT, {"audio_signal": x[None], "length": length, "cache_last_channel": ch,
                                             "cache_last_time": tm, "cache_last_channel_len": ln})
        out.append(enc[0])
    return np.stack(out)


def search(s: ort.InferenceSession, encs: np.ndarray, init) -> np.ndarray:
    """The greedy graph's tokens [steps, frames, symbols], its state carried."""
    g, h, c = init
    out = []
    for e in encs:
        t, g, h, c, _ = s.run(GREEDY_OUT, {"enc": e[None], "g": g, "h": h, "c": c})
        out.append(t[0])
    return np.stack(out)


def margins(reading: Reading, encs: np.ndarray, tokens: np.ndarray, init) -> np.ndarray:
    """Float64 margins [steps, frames, symbols] along `tokens`."""
    blank = reading.attrs["blank"]
    g, h, c = (v.astype(np.float64) for v in init)
    out = []
    for e, t in zip(encs, tokens):
        o, lg = reading.run(e[None], g, h, c, force=t[None])
        g, h, c = o["g"], o["h"], o["c"]
        out.append(np.delete(lg[0], blank, axis=-1).max(-1) - lg[0][..., blank])
    return np.stack(out)


def emitted(tokens: np.ndarray, blank: int) -> list[list[int]]:
    steps, frames, _ = tokens.shape
    return [[k * frames + t, int(v)] for k in range(steps) for t in range(frames) for v in tokens[k, t] if v != blank]


def differences(a: np.ndarray, ma: np.ndarray, b: np.ndarray, mb: np.ndarray, blank: int) -> list[tuple]:
    """Each decision where a's and b's tokens differ: (frame, symbol, a's token, b's, a's margin, b's).
    A frame's walk ends at its first blank on either side."""
    out = []
    steps, frames, symbols = a.shape
    for k in range(steps):
        for t in range(frames):
            for s in range(symbols):
                x, y = int(a[k, t, s]), int(b[k, t, s])
                if x != y:
                    out.append((k * frames + t, s, x, y, float(ma[k, t, s]), float(mb[k, t, s])))
                if x != y or x == blank:
                    break
    return out


def report(label: str, diffs: list[tuple], blank: int) -> int:
    near = sum(min(abs(m) for m in d[4:]) <= TIE for d in diffs)
    first = sum(x != blank and y == blank for _, _, x, y, _, _ in diffs)
    second = sum(x == blank and y != blank for _, _, x, y, _, _ in diffs)
    print(f"  {label}: {len(diffs)} differing decisions, {near} a near tie (|margin| <= {TIE}) on one side; "
          f"the first emits where the second does not at {first}, the second at {second}")
    for f, s, x, y, mx, my in diffs:
        print(f"    frame {f} symbol {s}: {x} / {y}, margins {mx:+.3f} / {my:+.3f}")
    sys.stdout.flush()
    return len(diffs)


def files(root: Path) -> dict:
    return {p: p.stat().st_mtime for p in root.rglob("*") if p.is_file()}


def fnv64(data: bytes) -> str:
    """FNV-1a, 64 bits: the test's hash of a clip's features."""
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def record_clip(args: tuple) -> tuple:
    """One clip's tokens a step from the FP8 graph and greedy search on the CPU provider."""
    package, ms, threads, dump, clip = args
    meta = json.loads((package / "meta.json").read_text())
    look = next(lk for lk in meta["lookaheads"] if lk["lookahead_ms"] == ms)
    n_mels, window = meta["features"]["n_mels"], look["framing"]["window"]
    hid, layers = meta["decoder"]["pred_hidden"], meta["decoder"]["pred_layers"]
    s = np.fromfile(package / "init_state.bin", dtype="<f4")
    init = (s[:hid].reshape(1, hid), s[hid:hid * (1 + layers)].reshape(1, layers, hid),
            s[hid * (1 + layers):].reshape(1, layers, hid))
    raw = (dump / f"{clip}.f32").read_bytes()
    feats = np.frombuffer(raw, dtype="<f4").reshape(-1, n_mels, window)
    t = time.monotonic()
    encs = encode(cpu_session(package / look["encoder_fp8_s16"], threads), feats, meta, window, True)
    tokens = search(cpu_session(package / look["greedy"], threads), encs, init)
    print(f"{clip}: {len(feats)} steps, {(time.monotonic() - t) / len(feats):.2f} s a step", flush=True)
    return clip, fnv64(raw), tokens.reshape(len(feats), -1).tolist()


def record(a) -> None:
    meta = json.loads((a.package / "meta.json").read_text())
    look = next(lk for lk in meta["lookaheads"] if lk["lookahead_ms"] == a.ms)
    clips = sorted(p.stem for p in a.dump.glob("*.json"))
    with multiprocessing.get_context("spawn").Pool(len(clips)) as pool:
        got = pool.map(record_clip, [(a.package, a.ms, a.threads, a.dump, c) for c in clips])
    head = {"package": hashlib.sha256((a.package / "manifest.json").read_bytes()).hexdigest(),
            "lookahead_ms": a.ms, "threads": a.threads, "encoder": look["encoder_fp8_s16"], "greedy": look["greedy"],
            "onnxruntime": ort.__version__}
    lines = ["{"] + [f"  {json.dumps(k)}: {json.dumps(v)}," for k, v in head.items()] + ['  "clips": [']
    for i, (clip, h, steps) in enumerate(got):
        lines.append(f'    {{"id": {json.dumps(clip)}, "features": {json.dumps(h)}, "steps": [')
        lines += [f"      {json.dumps(t)}{',' if j + 1 < len(steps) else ''}" for j, t in enumerate(steps)]
        lines.append(f"    ]}}{',' if i + 1 < len(got) else ''}")
    lines += ["  ]", "}"]
    a.record.write_text("\n".join(lines) + "\n")
    json.loads(a.record.read_text())
    print(f"wrote {a.record}: {len(got)} clips, {sum(len(s) for _, _, s in got)} steps")


def write_fixture(path: Path, head: dict, groups: list[tuple[str, list]]) -> None:
    """`head`'s fields, then each group's clips (id, features' hash, tokens a step), one step a line."""
    lines = ["{"] + [f"  {json.dumps(k)}: {json.dumps(v)}," for k, v in head.items()]
    for gi, (key, got) in enumerate(groups):
        lines.append(f'  {json.dumps(key)}: [')
        for i, (clip, h, steps) in enumerate(got):
            lines.append(f'    {{"id": {json.dumps(clip)}, "features": {json.dumps(h)}, "steps": [')
            lines += [f"      {json.dumps(t)}{',' if j + 1 < len(steps) else ''}" for j, t in enumerate(steps)]
            lines.append(f"    ]}}{',' if i + 1 < len(got) else ''}")
        lines.append(f"  ]{',' if gi + 1 < len(groups) else ''}")
    lines.append("}")
    path.write_text("\n".join(lines) + "\n")
    json.loads(path.read_text())


def record_trt(a) -> None:
    meta = json.loads((a.package / "meta.json").read_text())
    look = next(lk for lk in meta["lookaheads"] if lk["lookahead_ms"] == a.ms)
    n_mels, window, frames = meta["features"]["n_mels"], look["framing"]["window"], look["framing"]["frames"]
    hid, layers, enc_dim = (meta["decoder"][k] for k in ("pred_hidden", "pred_layers", "enc_dim"))
    s = np.fromfile(a.package / "init_state.bin", dtype="<f4")
    init = (s[:hid].reshape(1, hid), s[hid:hid * (1 + layers)].reshape(1, layers, hid),
            s[hid * (1 + layers):].reshape(1, layers, hid))
    cl, ct = meta["encoder"]["cache_last_channel"], meta["encoder"]["cache_last_time"]
    enc_shapes = lambda b: (  # noqa: E731
        f"audio_signal:{b}x{n_mels}x{window},length:{b},cache_last_channel:{b}x{'x'.join(map(str, cl))},"
        f"cache_last_time:{b}x{'x'.join(map(str, ct))},cache_last_channel_len:{b}")
    greedy_shapes = lambda b: f"enc:{b}x{enc_dim}x{frames},g:{b}x{hid},h:{b}x{layers}x{hid},c:{b}x{layers}x{hid}"  # noqa: E731
    trt_root = a.dump / "trt"
    encoder = look[ENCODER[a.precision]]
    enc_dir = engine_dir(trt_root, Path(encoder).stem, "fp16")
    greedy_dir = engine_dir(trt_root, Path(look["greedy"]).stem, "fp32")
    enc_graph, greedy_graph = a.package / encoder, a.package / look["greedy"]
    clips = sorted(p.stem for p in a.dump.glob("*.json"))
    builds = []
    for i in range(a.rebuild):
        d = a.dump / f"record-trt-{i}"
        if d.exists():
            raise SystemExit(f"{d} exists: a build must start from an empty engine cache")
        e, g = d / enc_dir.name, d / greedy_dir.name
        e.mkdir(parents=True)
        g.mkdir(parents=True)
        t = time.monotonic()
        enc_s, greedy_s = trt_session(enc_graph, e, enc_shapes, True), trt_session(greedy_graph, g, greedy_shapes, False)
        got = []
        for clip in clips:
            raw = (a.dump / f"{clip}.f32").read_bytes()
            feats = np.frombuffer(raw, dtype="<f4").reshape(-1, n_mels, window)
            tokens = search(greedy_s, encode(enc_s, feats, meta, window, True), init)
            got.append((clip, fnv64(raw), tokens.reshape(len(feats), -1).tolist()))
        print(f"TensorRT build {i}: {len(clips)} clips in {time.monotonic() - t:.0f} s", flush=True)
        builds.append((f"build{i}", got))
    head = {"package": hashlib.sha256((a.package / "manifest.json").read_bytes()).hexdigest(),
            "lookahead_ms": a.ms, "precision": a.precision, "encoder": encoder, "greedy": look["greedy"],
            "onnxruntime": ort.__version__, "builds": a.rebuild}
    write_fixture(a.record_trt, head, builds)
    print(f"wrote {a.record_trt}: {a.rebuild} builds of {len(clips)} clips")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--ms", type=int, default=160, help="the lookahead, as the probe ran it")
    ap.add_argument("--params", type=Path)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--cpu", action="store_true", help="the FP8 encoder on the CPU provider too")
    ap.add_argument("--fp32", action="store_true", help="the package's fp32 encoder on the CPU provider too")
    ap.add_argument("--rebuild", type=int, default=0, help="this many fresh TensorRT builds of the FP8 path too")
    ap.add_argument("--threads", type=int, default=16, help="the CPU provider's threads")
    ap.add_argument("--record", type=Path, help="write the CPU provider's FP8 tokens here, and nothing else")
    ap.add_argument("--record-trt", type=Path, help="write --rebuild fresh TensorRT builds' tokens here, and nothing else")
    ap.add_argument("--precision", choices=sorted(ENCODER), default="fp8",
                    help="ONNX Runtime's TensorRT path whose builds --record-trt records")
    a = ap.parse_args()
    if a.precision != "fp8" and not a.record_trt:
        raise SystemExit("--precision fp16 is for --record-trt alone")
    if a.record:
        return record(a)
    if a.record_trt:
        if a.rebuild < 1:
            raise SystemExit("--record-trt records --rebuild N builds")
        return record_trt(a)
    meta = json.loads((a.package / "meta.json").read_text())
    look = next(lk for lk in meta["lookaheads"] if lk["lookahead_ms"] == a.ms)
    n_mels, window, frames = meta["features"]["n_mels"], look["framing"]["window"], look["framing"]["frames"]
    hid, layers, enc_dim = (meta["decoder"][k] for k in ("pred_hidden", "pred_layers", "enc_dim"))
    blank, symbols = meta["decoder"]["blank"], meta["decoder"]["symbols"]
    init_state = np.fromfile(a.package / "init_state.bin", dtype="<f4")
    init = (init_state[:hid].reshape(1, hid), init_state[hid:hid * (1 + layers)].reshape(1, layers, hid),
            init_state[hid * (1 + layers):].reshape(1, layers, hid))
    cl, ct = meta["encoder"]["cache_last_channel"], meta["encoder"]["cache_last_time"]
    enc_shapes = lambda b: (  # noqa: E731
        f"audio_signal:{b}x{n_mels}x{window},length:{b},cache_last_channel:{b}x{'x'.join(map(str, cl))},"
        f"cache_last_time:{b}x{'x'.join(map(str, ct))},cache_last_channel_len:{b}")
    greedy_shapes = lambda b: f"enc:{b}x{enc_dim}x{frames},g:{b}x{hid},h:{b}x{layers}x{hid},c:{b}x{layers}x{hid}"  # noqa: E731
    trt_root = a.dump / "trt"
    enc_graph, greedy_graph = a.package / look["encoder_fp8_s16"], a.package / look["greedy"]
    # Without the probe's engines (cleared after a run), TensorRT's replay is left out.
    replay = trt_root.is_dir()
    if replay:
        enc_dir = engine_dir(trt_root, Path(look["encoder_fp8_s16"]).stem, "fp16")
        greedy_dir = engine_dir(trt_root, Path(look["greedy"]).stem, "fp32")
        before = files(trt_root)
        probe = (trt_session(enc_graph, enc_dir, enc_shapes, True),
                 trt_session(greedy_graph, greedy_dir, greedy_shapes, False))
    elif a.rebuild:
        raise SystemExit(f"--rebuild names its engine directories after the probe's, under {trt_root}")
    # Each other path: its encoder and greedy sessions, and whether its caches are fp16.
    others: dict[str, tuple] = {}
    for i in range(a.rebuild):
        d = a.dump / f"rebuild-{i}"
        if d.exists():
            raise SystemExit(f"{d} exists: a rebuild must start from an empty engine cache")
        e, g = d / enc_dir.name, d / greedy_dir.name
        e.mkdir(parents=True)
        g.mkdir(parents=True)
        others[f"TensorRT rebuilt {i}"] = (trt_session(enc_graph, e, enc_shapes, True),
                                           trt_session(greedy_graph, g, greedy_shapes, False), True)
    if a.cpu:
        others["FP8 on the CPU provider"] = (cpu_session(enc_graph, a.threads), cpu_session(greedy_graph, a.threads),
                                             True)
    if a.fp32:
        o = ort.SessionOptions()
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu = lambda graph: ort.InferenceSession(str(graph), o, providers=["CPUExecutionProvider"])  # noqa: E731
        others["fp32 on the CPU provider"] = (cpu(a.package / look["encoder"]), cpu(greedy_graph), False)
    if a.params is None:
        raise SystemExit("--params, greedy_weights.py's directory, reads the margins")
    reading = Reading(a.params, False)
    if reading.attrs["blank"] != blank or reading.attrs["symbols"] != symbols:
        raise SystemExit(f"{a.params}: blank or symbols differ from the package's")
    faithful, totals = True, {}
    for spec_path in sorted(a.dump.glob("*.json")):
        clip = spec_path.stem
        spec = json.loads(spec_path.read_text())
        feats = np.fromfile(a.dump / f"{clip}.f32", dtype="<f4").reshape(-1, n_mels, window)
        ours = np.array([s["tokens"] for s in spec["steps"]], dtype=np.int64).reshape(-1, frames, symbols)
        ours_m = np.array([s["margins"] for s in spec["steps"]], dtype=np.float64).reshape(-1, frames, symbols)
        if emitted(ours, blank) != spec["ours"]:
            raise SystemExit(f"{clip}: our recorded steps do not give our recorded tokens")
        runs = [("ours", ours, ours_m)]
        if replay:
            enc_t = encode(probe[0], feats, meta, window, True)
            trt = search(probe[1], enc_t, init)
            same = emitted(trt, blank) == spec["theirs"]
            faithful &= same
            runs.append(("TensorRT", trt, margins(reading, enc_t, trt, init)))
            print(f"{clip}: {len(feats)} steps; TensorRT's replay gives the probe's ONNX Runtime tokens: "
                  f"{'yes' if same else 'NO'}", flush=True)
        else:
            print(f"{clip}: {len(feats)} steps", flush=True)
        for name, (enc_s, greedy_s, fp16) in others.items():
            t = time.monotonic()
            enc = encode(enc_s, feats, meta, window, fp16)
            print(f"  {name}: the encoder {(time.monotonic() - t) / len(feats):.2f} s a step", flush=True)
            tokens = search(greedy_s, enc, init)
            runs.append((name, tokens, margins(reading, enc, tokens, init)))
        for i, (na, ta, ma) in enumerate(runs):
            for nb, tb, mb in runs[i + 1:]:
                key = f"{na} / {nb}"
                totals[key] = totals.get(key, 0) + report(key, differences(ta, ma, tb, mb, blank), blank)
    built = [str(p) for p, t in files(trt_root).items() if before.get(p) != t] if replay else []
    print("differing decisions over the clips:")
    for k, v in totals.items():
        print(f"  {k}: {v}")
    if built:
        print(f"files the replay wrote to the probe's engines: {built}")
    if not faithful:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
