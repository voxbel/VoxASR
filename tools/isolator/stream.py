# Runs inworld-voice-isolation 1.0.0's streaming.Stream: see crates/backend-cuda/src/isolator/NOTICE.
"""The isolator's whole stream against the package's: one item
at 48 kHz through the package's own stream at its defaults but 2 frames a step, in bf16 and in fp32, pushed 960
samples (a 20 ms tick) at a time; then ours (voxasr-cuda-check isolator-stream) on the same samples, scored by
variants.py's signal-to-difference ratio (sdr_db) at 16 kHz against the package's bf16 run.

The rules:
1. the output, over the set: the median over runs (each item, and at block 4 each of its phases) of ours minus the
   package's fp32 run (each in dB against its bf16 run) at least 0, the worst run stated;
2. on every run (each item's plain and windowed, at block 4 on each phase), the decoder's output no farther from the package's bf16 run's
   than its fp32 run's, by the run's median frame (each frame's relative RMS distance); the share of the run's
   frames farther is stated, not held to a bound;
2b. on every frame of every run, crossfades included, ours' distance at most FRAME_FACTOR (3) times the fp32 run's
   largest per-frame distance on the same run: the fp32 run's worst frame is the scale of a change of arithmetic on
   that item, and a fault in a stateful part moves the output by about the output itself. Three is near the
   geometric middle of the cuBLASLt algorithms' own spread (2.15 times, over pins of 1 to 256 streams) and the
   weakest fault on -11 (4.64 times, the swap's copy one slot off). It catches that fault on the set, not on every
   item (measured 2026-11-21, the streams in one batch against each alone);
3. the crossfades: the median over all crossfades, each taken whole (200 frames), of ours minus fp32 at least 0,
   the worst stated. Each item's share of crossfade frames where ours is below fp32, and the share outside them,
   are reported, not held to a bound: they follow the ratio's energy weighting, not the crossfade (a frame's 480
   samples at 48 kHz, 160 at 16 kHz);
4. the plain streams of 5 s, over the set as rule 1 holds the output: the median over
   runs of ours minus fp32 at least 0, the worst run stated.

    python -I tools/isolator/stream.py package --clip <eot-bench row .ulaw> --out <item dir> [--seconds 5] \\
        [--plain] [--checkpoint <file>] [--history fp8] [--block 4 [--shifted]]

With `--history fp8` both of the package's runs (bf16 and fp32) store their keys and values by the FP8 history variant
(variants.py's fp8), and an item compares only against a run of ours with the FP8 history.
    python -I tools/isolator/stream.py compare --item <item dir> --ours <isolator-stream out dir> ...
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fixtures"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cuda"))
# Last, so this directory's capture.py wins over tools/cuda's.
sys.path.insert(0, str(Path(__file__).resolve().parent))

RATE = 48_000
PUSH = 960
HOP = 480
WINDOW, CROSSFADE = 600, 200


def pushes(n: int, block: int, shifted: bool) -> list[int]:
    """The pushes of `n` samples that give the package the blocks our runtime takes: a tick's samples each at
    block_frames 2; at 4, two ticks' each, the first a tick longer for the phase whose blocks are aligned (its first
    block [0, 4)), none longer for the shifted one (its first [0, 2))."""
    sizes = [PUSH] if block == 2 else ([2 * PUSH] if shifted else [3 * PUSH])
    while sum(sizes) < n:
        sizes.append(PUSH if block == 2 else 2 * PUSH)
    sizes[-1] -= sum(sizes) - n
    return sizes


def package_stream(model, audio: np.ndarray, precision: str, plain: bool, device, block: int = 2,
                   shifted: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The package's stream of `audio` at `block` frames a step, pushed as `pushes` gives: the samples its pushes
    release (no flush), and the decoder's output for every frame [frame][bins][4] (Stream._run_block's)."""
    from inworld.voice_isolation import isolator as package

    iso = package.VoiceIsolator(model, device=device, precision=precision, mode="streaming", lookahead_frames=2,
                                block_frames=block)
    stream = iso.stream(window_frames=0) if plain else iso.stream()
    raws = []
    run_block = stream._run_block

    def recorded(spectra):
        raw = run_block(spectra)
        raws.append(raw[:, 0].float().cpu().numpy())
        return raw

    stream._run_block = recorded
    out, at = [], 0
    for size in pushes(len(audio), block, shifted):
        out.append(stream.push(audio[at:at + size]))
        at += size
    return np.concatenate(out).astype(np.float32), np.concatenate(raws).astype(np.float32)


def sdr_db(reference: np.ndarray, other: np.ndarray) -> float:
    """Section 3's measure (variants.py's sdr_db)."""
    import variants

    return variants.sdr_db(reference, other)


def to_16k(x: np.ndarray) -> np.ndarray:
    from audio import resample

    return np.asarray(resample(np.asarray(x, np.float32), RATE, 16_000), np.float64)


def crossfade_frames(frames: int) -> list[int]:
    """Every frame of every crossfade within `frames` frames: 400 to 599 of each 600-frame window."""
    return [f for f in range(frames) if f % WINDOW >= WINDOW - CROSSFADE]


def per_frame(reference: np.ndarray, other: np.ndarray, frames: list[int]) -> np.ndarray:
    """The ratio over each frame's 160 samples at 16 kHz (480 at 48 kHz), output sample i of frame f being
    i in [160 f, 160 f + 160)."""
    out = []
    for f in frames:
        r, o = reference[160 * f:160 * (f + 1)], other[160 * f:160 * (f + 1)]
        if len(r) < 160:
            break
        # A silent frame of the reference has no ratio; it is left out for every run alike.
        if np.any(r):
            out.append(sdr_db(r, o))
    return np.array(out)


def output_pass(ours_db: float, fp32_db: float) -> bool:
    """A run's output: ours at least as near the package's bf16 run as its fp32 run is."""
    return bool(ours_db >= fp32_db)


# Rule 2b's factor on the fp32 run's largest frame.
FRAME_FACTOR = 3.0


def decoder_gate(ours_rel: np.ndarray, fp32_rel: np.ndarray, frames: np.ndarray | None = None) -> dict:
    """Rule 2 over a run's frames, each frame's relative RMS distance from the package's bf16 decoder output: the
    median frame of ours no farther than the fp32 run's; the share of frames farther stated."""
    ro, rf = np.asarray(ours_rel, np.float64), np.asarray(fp32_rel, np.float64)
    # Each entry's frame number: the frames left out (silent in the bf16 run) are not counted.
    numbers = np.arange(ro.size) if frames is None else np.asarray(frames)
    bound = FRAME_FACTOR * float(rf.max())
    return {"frames": int(ro.size), "ours_median": float(np.median(ro)), "fp32_median": float(np.median(rf)),
            "farther_share": float((ro > rf).mean()), "pass": bool(np.median(ro) <= np.median(rf)),
            "largest": float(ro.max()), "largest_frame": int(numbers[np.argmax(ro)]), "fp32_largest": float(rf.max()),
            "largest_over_bound": float(ro.max()) / bound if bound > 0 else float("inf"),
            "frame_pass": bool(ro.max() <= bound)}


def compare(item: Path, ours: dict[str, Path]) -> dict:
    """Each of `ours` (name to an isolator-stream output dir) against the package's bf16 run, beside the package's
    fp32 run, by the rule."""
    import blob

    bf = np.fromfile(item / "pkg_bf16.f32", np.float32)
    fp = np.fromfile(item / "pkg_fp32.f32", np.float32)
    meta = json.loads((item / "item.json").read_text())
    block, shifted = meta.get("block", 2), meta.get("shifted", False)
    results = {"item": meta["clip"], "plain": meta["plain"], "shifted": shifted, "samples": len(bf)}
    history = meta.get("history", "bf16")
    for name, d in ours.items():
        got, attrs = blob.load(d)
        if attrs.get("history", "bf16") != history:
            raise ValueError(f"{name}: a {attrs.get('history', 'bf16')} history against a {history} item")
        if (attrs.get("frames", 2), attrs.get("shifted", False)) != (block, shifted):
            raise ValueError(f"{name}: {attrs.get('frames', 2)} frames a step, shifted {attrs.get('shifted', False)}, "
                             f"against an item of {block}, shifted {shifted}")
        o = np.asarray(got["out"], np.float32)
        n = min(len(o), len(bf), len(fp))
        if len(o) != len(bf):
            results.setdefault("length_note", {})[name] = f"ours released {len(o)}, the package {len(bf)}"
        b16, f16, o16 = to_16k(bf[:n]), to_16k(fp[:n]), to_16k(o[:n])
        ours_db, fp32_db = sdr_db(b16, o16), sdr_db(b16, f16)
        r = {"ours_db": ours_db, "fp32_db": fp32_db, "pass": output_pass(ours_db, fp32_db)}
        if not meta["plain"]:
            total = n // HOP
            inside = crossfade_frames(total)
            outside = sorted(set(range(total)) - set(inside))
            share, counts = {}, {}
            for name_, sel in (("inside", inside), ("outside", outside)):
                po, pf = per_frame(b16, o16, sel), per_frame(b16, f16, sel)
                k = min(len(po), len(pf))
                share[name_], counts[name_] = (float((po[:k] < pf[:k]).mean()) if k else 0.0), k
            pooled = (share["inside"] * counts["inside"] + share["outside"] * counts["outside"]) / max(
                1, counts["inside"] + counts["outside"])
            se = (pooled * (1 - pooled) * (1 / max(1, counts["inside"]) + 1 / max(1, counts["outside"]))) ** 0.5
            whole = []
            for start in range(WINDOW - CROSSFADE, total - CROSSFADE + 1, WINDOW):
                lo, hi = 160 * start, 160 * (start + CROSSFADE)
                b, f_, o_ = b16[lo:hi], f16[lo:hi], o16[lo:hi]
                if not np.any(b):
                    continue
                whole.append({"at": start, "ours_db": sdr_db(b, o_), "fp32_db": sdr_db(b, f_)})
            r["crossfade"] = {
                "whole": whole,
                "worse_share_inside": share["inside"],
                "worse_share_outside": share["outside"],
                "frames_inside": counts["inside"],
                "frames_outside": counts["outside"],
                "standard_error": se,
                "share_pass": bool(share["inside"] <= share["outside"] + 2 * se),
            }
        if "raw" in got and (item / "raw_fp32").exists():
            # The decoder's output over the whole item, against the package's bf16 run's: ours and its fp32 run's.
            pb = np.asarray(blob.load(item / "raw_bf16")[0]["raw"], np.float64)
            pf = np.asarray(blob.load(item / "raw_fp32")[0]["raw"], np.float64)
            po = np.asarray(got["raw"], np.float64)
            k = min(len(po), len(pb), len(pf))
            rms = lambda a: np.sqrt(np.mean(a.reshape(k, -1) ** 2, axis=1))  # noqa: E731
            live = rms(pb[:k]) > 0
            ro = rms(po[:k] - pb[:k])[live] / rms(pb[:k])[live]
            rf = rms(pf[:k] - pb[:k])[live] / rms(pb[:k])[live]
            r["decoder"] = decoder_gate(ro, rf, np.nonzero(live)[0])
        results[name] = r
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("package")
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--history", choices=["bf16", "fp8"], default="bf16")
    p.add_argument("--block", type=int, choices=[2, 4], default=2)
    p.add_argument("--shifted", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--item", type=Path, required=True)
    c.add_argument("--ours", nargs="+", required=True, help="name=dir pairs")
    m = sub.add_parser("summary", help="the set's verdicts from compare's lines")
    m.add_argument("lines", type=Path)
    m.add_argument("--name", default="ours")
    args = ap.parse_args()
    if args.cmd == "package":
        from capture import clip_48k

        import blob
        import variants

        audio = np.asarray(clip_48k(args.clip), np.float32)
        if args.seconds:
            audio = audio[:int(args.seconds * RATE)]
        args.out.mkdir(parents=True, exist_ok=True)
        audio.tofile(args.out / "input.f32")
        model = variants.load(args.device, args.checkpoint)
        for precision in ("bf16", "fp32"):
            with variants.history(variants.STORES.get(args.history)):
                out, raw = package_stream(model, audio, precision, args.plain, args.device, args.block, args.shifted)
            out.tofile(args.out / f"pkg_{precision}.f32")
            blob.save(args.out / f"raw_{precision}", {"raw": raw}, {"frames": len(raw)})
        meta = {"clip": args.clip.name, "plain": args.plain, "samples": len(audio), "history": args.history,
                "block": args.block, "shifted": args.shifted}
        (args.out / "item.json").write_text(json.dumps(meta) + "\n")
        print(json.dumps(meta), flush=True)
    elif args.cmd == "summary":
        rows = [json.loads(line) for line in args.lines.read_text().splitlines() if line.startswith("{")]
        print(json.dumps(summary(rows, args.name), indent=1), flush=True)
    else:
        ours = dict(pair.split("=", 1) for pair in args.ours)
        print(json.dumps(compare(args.item, {k: Path(v) for k, v in ours.items()})), flush=True)


def summary(rows: list[dict], name: str) -> dict:
    """The rules over a set of compare's results for run `name`."""
    plain = [r for r in rows if r["plain"]]
    windows = [r for r in rows if not r["plain"]]

    def over(runs):  # each run (item, phase) once, its margin; the median, the worst and the verdict
        m = {(r["item"], r.get("shifted", False)): r[name]["ours_db"] - r[name]["fp32_db"] for r in runs}
        worst = min(m, key=m.get) if m else None
        median = float(np.median(list(m.values()))) if m else None
        return {"items": len(m), "median_db": median, "worst": [*worst, m[worst]] if worst else None,
                "pass": bool(m) and median >= 0}
    fades = [(r["item"], c["at"], c["ours_db"] - c["fp32_db"]) for r in windows for c in r[name]["crossfade"]["whole"]]
    worst_fade = min(fades, key=lambda x: x[2]) if fades else None
    gate = {(r["item"], "plain" if r["plain"] else "windows", r.get("shifted", False)): r[name]["decoder"]
            for r in rows if "decoder" in r[name]}
    shares = {r["item"]: r[name]["crossfade"]["share_pass"] for r in windows}
    out = {
        "output": over(windows),
        "decoder": {"items": len(gate), "failing": [list(k) for k, v in gate.items() if not v["pass"]],
                    "farther_share": [min((v.get("farther_share", 0.0) for v in gate.values()), default=None),
                                      max((v.get("farther_share", 0.0) for v in gate.values()), default=None)],
                    "pass": bool(gate) and all(bool(v["pass"]) for v in gate.values())},
        "decoder_frames": {"runs": len(gate), "failing": [list(k) for k, v in gate.items() if not v.get("frame_pass")],
                           "worst": max(([list(k), v.get("largest_over_bound")] for k, v in gate.items()),
                                        key=lambda x: x[1] or 0, default=None),
                           "pass": bool(gate) and all(bool(v.get("frame_pass")) for v in gate.values())},
        "crossfades": {"count": len(fades), "median_db": float(np.median([f[2] for f in fades])) if fades else None,
                       "worst": list(worst_fade) if worst_fade else None,
                       "share_above_two_errors": [k for k, v in shares.items() if not v],
                       "pass": bool(fades) and bool(np.median([f[2] for f in fades]) >= 0)},
        "plain": {**over(plain), "below": sorted({(r["item"], r.get("shifted", False)) for r in plain
                                                   if not r[name]["pass"]})},
    }
    out["pass"] = all(bool(v["pass"]) for v in out.values() if isinstance(v, dict))
    return out


if __name__ == "__main__":
    main()
