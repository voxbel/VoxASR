"""Layer 0's references on the captured inputs, and a candidate's errors
against them.

    python -I tools/layer_reference.py refs --inputs inputs-layer-184.npz --fp8 FP8.onnx --fp32 FP32.onnx \\
        --engines DIR --out refs/ [--fp8-quantised FP8Q.onnx]
    python -I tools/layer_reference.py check --refs refs/ --got out/ [--params params/]
    python -I tools/layer_reference.py trt --refs refs/ --fp8 FP8.onnx --engines DIR --out out/

`refs` writes a tools/blob.py directory holding the layer's inputs as the
host reads them (`x`, `att_cache`, `conv_cache`, `conv_mask`, `mask`,
`pos`), each row's ring heads, and three sets of the layer's outputs
(`out`, `att_next`, `conv_next`):
- ref8, the FP8 layer (tools/extract_layer.py) on ONNX Runtime's CPU
  provider op by op: what the ONNX path defines the layer to compute;
- ref32, the fp32 layer on the CPU provider, its inputs widened;
- trt, the FP8 layer on the TensorRT provider as the ONNX Runtime backend ran it.
With --fp8-quantised, extract_layer.py's --quantised copy also gives ref8's
tensors at each of our kernels' boundaries (`ref8_<stage>`). It prints the
cut-out layer's distance from the whole encoder's own values (the capture's)
and TensorRT's and ref32's from ref8.

`check` prints a candidate's errors beside TensorRT's: its output and the
new frames of each cache, where a computed frame lands near ref8's but not
on it (the CPU provider misrounds this graph's fp16 arithmetic). It exits 1
past LAYER_TOLERANCE, or if a carried-over conv cache frame is not ref8's.
The candidate holds `out` [rows, 2, 1024], `conv_next` [rows, 1024, 8] and
`att_new` [rows, 2, 1024], the attention cache's two new frames. With
`k_next` and `v_next` (the K/V rings after the step, [rows, 70, 1024] FP8
bytes in time order) and `k_reproj`, `v_reproj` (our K/V path over ref8's
next attention cache), the rings' carried-over slots must equal the latter
byte for byte; given --params, each frame's agreement with ref8's own
quantised K and V is printed too, with no pass mark.

`trt` runs the FP8 layer on the TensorRT provider on the refs' own inputs
and writes a candidate for `check`: TensorRT on another card against the
same ref8, which the CPU provider would not reproduce elsewhere.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402
from reference import cpu, errors, line, trt  # noqa: E402

NAMES = {
    "x": "/Slice_output_0",
    "att_cache": "/Gather_2_output_0",
    "conv_cache": "/Gather_3_output_0",
    "conv_mask": "/Slice_3_output_0",
    "mask": "/Slice_4_output_0",
    "pos": "/pos_enc/Slice_output_0",
}
OUTS = {
    "out": "/layers.0/norm_out/LayerNormalization_output_0",
    "att_next": "/layers.0/self_attn/Concat_1_output_0",
    "conv_next": "/layers.0/conv/depthwise_conv/Slice_2_output_0",
}
CONV_CACHE = 8
# The smallest powers of two at or above TensorRT's distance from ref8 on the cut-out layer's output and
# each cache's new frames (`refs`), set before our layer first ran.
LAYER_TOLERANCE = {"rel_rms": 1 / 32, "max_abs_of_max": 1 / 8}
# Layers past 0 (tools/encoder_refs.py's): the output's RMS distance from the NumPy reading of the layer
# (tools/layer_ref.py --whole) within ref8's own plus this. The fixed bound above was set on layer 0, and
# ref8 itself is outside it at layers 21 to 23.
LAYER_MARGIN = 1 / 128


def refs(args) -> None:
    from extract_layer import STAGES

    z = np.load(args.inputs)
    # The 160 ms cut-out layer: its ring of ten conv slots, each row's two free slots from an even slot.
    T, CONV_SLOTS = 2, 10
    feeds = {NAMES[k]: z[NAMES[k]] for k in NAMES}
    wide = {k: v.astype(np.float32) if v.dtype == np.float16 else v for k, v in feeds.items()}
    r8, r32, t = cpu(args.fp8, feeds), cpu(args.fp32, wide), trt(args.fp8, feeds, args.engines)
    arrays = {k: feeds[NAMES[k]] for k in NAMES}
    arrays["ring_head"] = z["ring_head"]
    # The conv cache's ring of ten slots: each row's two free slots start at an even slot.
    rng = np.random.default_rng(2)
    arrays["conv_head"] = rng.integers(0, CONV_SLOTS // 2, size=z["ring_head"].shape[0]).astype(np.int32) * 2
    for label, got in (("ref8", r8), ("ref32", r32), ("trt", t)):
        for k, name in OUTS.items():
            arrays[f"{label}_{k}"] = got[name].astype(np.float32) if label == "ref32" else got[name]
    if args.fp8_quantised:
        q = cpu(args.fp8_quantised, feeds)
        if not all(np.array_equal(q[n], r8[n]) for n in OUTS.values()):
            raise SystemExit(f"{args.fp8_quantised}: its outputs are not {args.fp8}'s")
        for k, name in STAGES.items():
            arrays[f"ref8_{k}"] = q[name]
    blob.save(args.out, arrays, {"provenance": str(z["provenance"])})
    for k, name in OUTS.items():
        print(line(f"encoder (capture) {k} vs ref8", errors(z["want:" + name], r8[name])))
    for label, got in (("trt", t), ("ref32", r32)):
        for k, name in OUTS.items():
            print(line(f"{label} {k} vs ref8", errors(got[name], r8[name])))
    print(line("trt out vs ref32", errors(t[OUTS["out"]], r32[OUTS["out"]])))
    report_caches("trt", {"att_new": t[OUTS["att_next"]][:, -T:], "conv_next": t[OUTS["conv_next"]]}, arrays)


def report_caches(label: str, got: dict, r: dict) -> list[str]:
    """Each cache's new frames against ref8's, and whether the carried-over conv frames are ref8's."""
    T = r["x"].shape[1]
    bad = []
    att = r["ref8_att_next"][:, -T:]
    print(line(f"{label} att_new vs ref8", errors(got["att_new"], att)))
    conv, want = got["conv_next"], r["ref8_conv_next"]
    print(line(f"{label} conv new frames vs ref8", errors(conv[..., -T:], want[..., -T:])))
    carried = np.array_equal(conv[..., :-T], want[..., :-T])
    print(f"{label} conv carried-over frames: {'equal to' if carried else 'NOT'} ref8's in every element")
    if not carried:
        bad.append("carried-over conv frames")
    return bad


def check(args) -> None:
    r, rattrs = blob.load(args.refs)
    T = r["x"].shape[1]  # the step's new frames, the lookahead's R + 1
    layer = int(rattrs.get("layer", 0))
    got, _ = blob.load(args.got)
    e8 = errors(got["out"], r["ref8_out"])
    # tools/encoder_refs.py's layers have no TensorRT or fp32 references: nothing below reads them.
    if "trt_out" in r:
        print(line("trt out vs ref8", errors(r["trt_out"], r["ref8_out"])))
    print(line("got out vs ref8", e8))
    if "ref32_out" in r:
        print(line("trt out vs ref32", errors(r["trt_out"], r["ref32_out"])))
        print(line("got out vs ref32", errors(got["out"], r["ref32_out"])))
    if "trt_out" in r:
        report_caches("trt", {"att_new": r["trt_att_next"][:, -T:], "conv_next": r["trt_conv_next"]}, r)
    bad = report_caches("got", got, r)
    if LAYER_TOLERANCE is None:
        raise SystemExit("LAYER_TOLERANCE is not set: set it from TensorRT's distance before checking a kernel")
    news = {"out": (got["out"], r["ref8_out"]), "att_new": (got["att_new"], r["ref8_att_next"][:, -T:]),
            "conv new frames": (got["conv_next"][..., -T:], r["ref8_conv_next"][..., -T:])}
    if layer:
        if args.params is None:
            raise SystemExit("a layer past 0 is checked against the NumPy reading: give --params")
        from layer_ref import whole

        p, a = blob.load(args.params)
        w = whole(r, p, a)["out"]
        theirs, ours = errors(r["ref8_out"], w)["rel_rms"], errors(got["out"], w)["rel_rms"]
        print(f"layer {layer} out vs the NumPy reading: rel_rms {ours:.4e}, ref8's {theirs:.4e}; "
              f"within ref8's plus {LAYER_MARGIN}: {'yes' if ours <= theirs + LAYER_MARGIN else 'NO'}")
        if ours > theirs + LAYER_MARGIN:
            bad.append("out against the NumPy reading")
        del news["out"]
    for name, (g, w) in news.items():
        e = errors(g, w)
        bad += [f"{name} {k}" for k, v in LAYER_TOLERANCE.items() if e[k] > v]
    if "k_next" in got:
        bad += check_kv(r, got, args.params)
    print(f"tolerance {LAYER_TOLERANCE}: {'breached: ' + ', '.join(bad) if bad else 'within'}")
    sys.exit(1 if bad else 0)


def check_kv(r: dict, got: dict, params: Path | None) -> list[str]:
    """The K/V rings: carried-over slots against our own path over ref8's frames, byte for byte."""
    T = r["x"].shape[1]
    bad = []
    # The slots the step leaves from before it: the cache's less the T it drops.
    carried = r["att_cache"].shape[1] - T
    for kv in ("k", "v"):
        nxt, rep = got[f"{kv}_next"], got[f"{kv}_reproj"]
        same = np.array_equal(nxt[:, :carried], rep[:, :carried])
        print(f"got {kv} ring, {carried} carried-over slots: {'equal to' if same else 'NOT'} our K/V path over "
              f"ref8's next cache, byte for byte")
        if not same:
            bad.append(f"{kv} carried-over slots")
        if f"{kv}_pairs" in got:
            pairs = np.array_equal(got[f"{kv}_pairs"], rep)
            print(f"got {kv}: ref8's next cache through the step's product {T} frames at a time "
                  f"{'equals' if pairs else 'does NOT equal'} the cache's product, byte for byte")
            if not pairs:
                bad.append(f"{kv} two-frame product")
        print(f"got {kv} ring, new frames: {100 * (nxt[:, carried:] == rep[:, carried:]).mean():.3f}% of bytes "
              f"equal to our K/V path over ref8's next cache")
        if params is not None:
            from layer_ref import q8

            _, a = blob.load(params)
            # FP8 bytes through the quantiser, or fp16 where the graph has none (80 ms).
            own = (q8(r[f"ref8_{kv}"][:, T:], a["scales"][kv]).view(np.uint8) if kv in a["scales"]
                   else np.asarray(r[f"ref8_{kv}"][:, T:], np.float16))
            print(f"got {kv} ring vs ref8's own quantised {kv.upper()}: carried {100 * (nxt[:, :carried] == own[:, :carried]).mean():.3f}%, "
                  f"new {100 * (nxt[:, carried:] == own[:, carried:]).mean():.3f}% of bytes equal (reported, no pass mark)")
    return bad


def trt_out(args) -> None:
    r, _ = blob.load(args.refs)
    T = r["x"].shape[1]
    # blob keeps the masks' bools as u8; the graph takes bool.
    feeds = {NAMES[k]: r[k].astype(np.bool_) if r[k].dtype == np.uint8 else r[k] for k in NAMES}
    t = trt(args.fp8, feeds, args.engines)
    blob.save(args.out, {"out": t[OUTS["out"]], "conv_next": t[OUTS["conv_next"]],
                         "att_new": t[OUTS["att_next"]][:, -T:]}, {"provenance": f"TensorRT on {args.refs}'s inputs"})
    print(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("refs")
    a.add_argument("--inputs", required=True)
    a.add_argument("--fp8", required=True)
    a.add_argument("--fp32", required=True)
    a.add_argument("--engines", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--fp8-quantised")
    b = sub.add_parser("check")
    b.add_argument("--refs", type=Path, required=True)
    b.add_argument("--got", type=Path, required=True)
    b.add_argument("--params", type=Path)
    t = sub.add_parser("trt")
    t.add_argument("--refs", type=Path, required=True)
    t.add_argument("--fp8", required=True)
    t.add_argument("--engines", required=True)
    t.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"refs": refs, "check": check, "trt": trt_out}[args.cmd](args)


if __name__ == "__main__":
    main()
