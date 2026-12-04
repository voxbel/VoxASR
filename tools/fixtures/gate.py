"""The level gate's offline rule, beside detector.py's detector.

On a handset the caller is centimetres from the microphone and other talkers further, so they arrive quieter.
The gate learns the caller's level as a high percentile of the levels of the frames the detector counted as
speech in the last seconds, and a frame more than a margin under it counts as silence: its probability is taken
as 0 before the engine's speech-state rule (detector.live). A frame's level is the mean power of its last 512 ms
(SMOOTH frames), so the gaps between a caller's words keep the caller's level. A frame the gate silenced teaches
nothing, and until MIN_FRAMES frames of speech are heard there is no level and no gate. Frames are the
detector's: 512 samples of the line upsampled to 16 kHz as VoxASR upsamples a call's, each frame's level its
mean square in dBov.

Two stages: Silero once per item, kept, then the rule swept over the kept probabilities and levels. For each set
and rule, two shares against no gate: the detector's speech state on in the caller's silence, and off in the
caller's speech.

    python -I tools/fixtures/gate.py probs apptek --dir <build> --list calls.txt --vad silero_vad.onnx --out <cache>
    python -I tools/fixtures/gate.py sweep --cache <cache> --out sweep.json [--sets NAME ...]
    python -I tools/fixtures/gate.py fixture --out crates/engine/tests/fixtures/gate.json
"""

import argparse
import bisect
import itertools
import json
import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detector  # noqa: E402

FRAME = 512
FRAME_MS = 32
MIN_FRAMES = 8
# A frame is judged on the mean power of its last SMOOTH frames (512 ms), so a gap between words keeps the
# caller's level and only a voice that lasts falls under the margin.
SMOOTH = 16
FLOOR_DB = -130.0
MARGINS_DB = (6.0, 10.0, 15.0, 20.0)
PERCENTILES = (80.0, 90.0, 95.0)
WINDOWS_MS = (2_000, 5_000, 10_000)


@dataclass(frozen=True)
class Rule:
    margin_db: float
    percentile: float
    window_ms: int


def frame_levels(wide: np.ndarray) -> np.ndarray:
    """Each whole frame's mean square in dBov."""
    n = len(wide) // FRAME
    x = np.asarray(wide[: n * FRAME], dtype=np.float64).reshape(n, FRAME)
    return 10.0 * np.log10(np.maximum(np.mean(x * x, axis=1), 10.0 ** (FLOOR_DB / 10.0)))


def smoothed(levels: np.ndarray) -> np.ndarray:
    """Each frame's level as the mean power of its last SMOOTH frames, fewer at the start, in dBov."""
    power = 10.0 ** (np.asarray(levels, dtype=np.float64) / 10.0)
    sums = np.concatenate([[0.0], np.cumsum(power)])
    end = np.arange(1, len(power) + 1)
    begin = np.maximum(0, end - SMOOTH)
    return 10.0 * np.log10(np.maximum((sums[end] - sums[begin]) / (end - begin), 10.0 ** (FLOOR_DB / 10.0)))


def _percentile(sorted_levels: list[float], p: float) -> float:
    """numpy's linear percentile of a sorted list."""
    pos = (len(sorted_levels) - 1) * p / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_levels) - 1)
    return sorted_levels[lo] + (sorted_levels[hi] - sorted_levels[lo]) * (pos - lo)


def gated(probs: np.ndarray, levels: np.ndarray, rule: Rule) -> np.ndarray:
    """The probabilities with every frame the gate silences at 0, each judged and learnt on its smoothed level."""
    levels = smoothed(levels)
    out = np.asarray(probs, dtype=np.float64).copy()
    window = rule.window_ms // FRAME_MS
    heard: deque[tuple[int, float]] = deque()
    ordered: list[float] = []
    on = False
    for f in range(len(out)):
        while heard and heard[0][0] <= f - window:
            ordered.pop(bisect.bisect_left(ordered, heard.popleft()[1]))
        if len(ordered) >= MIN_FRAMES and levels[f] < _percentile(ordered, rule.percentile) - rule.margin_db:
            out[f] = 0.0
        if not on and out[f] >= detector.SPEECH:
            on = True
        elif on and out[f] < detector.QUIET:
            on = False
        if on:
            heard.append((f, float(levels[f])))
            bisect.insort(ordered, float(levels[f]))
    return out


def speech_off(on, truth, duration_ms: int) -> tuple[int, int]:
    """The ms of the truth's speech the state left off, and the ms of that speech, up to `duration_ms`."""
    t = detector._merge((max(0, s), min(e, duration_ms)) for s, e in truth if s < duration_ms)
    speech = sum(e - s for s, e in t)
    covered = 0
    for s, e in detector._merge((max(0, s), min(e, duration_ms)) for s, e in on if s < duration_ms):
        covered += sum(max(0, min(e, te) - max(s, ts)) for ts, te in t)
    return speech - covered, speech


def rules() -> list[Rule]:
    return [Rule(m, p, w) for m, p, w in itertools.product(MARGINS_DB, PERCENTILES, WINDOWS_MS)]


def sets(root: Path) -> list[str]:
    return ["clean"] + sorted(str(p.relative_to(root)) for p in root.glob("*/*")
                              if p.is_dir() and p.parent.name != "clean")


def probs(args) -> None:
    import audio
    import vad

    calls = set(Path(args.list).read_text().split()) if args.list else None
    model = vad.Vad(Path(args.vad))
    root, out = Path(args.dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in args.sets or sets(root):
        path = out / f"{s.replace('/', '-')}.npz"
        if path.exists():
            continue
        batch = list(detector.items(args.kind, root / s, calls))
        ids, ps, ls, truths, durations = [], [], [], [], []
        for i in range(0, len(batch), args.batch):
            chunk = batch[i: i + args.batch]
            wides = [audio.from_telephone(line, vad.RATE) for _, line, _, _ in chunk]
            for (item, _, truth, ms), wide, p in zip(chunk, wides, model.probabilities(wides), strict=True):
                n = min(len(p), len(wide) // FRAME)
                ids.append(item)
                ps.append(np.asarray(p[:n], dtype=np.float32))
                ls.append(frame_levels(wide)[:n].astype(np.float32))
                truths.append(json.dumps(truth))
                durations.append(ms)
        lengths = np.array([len(p) for p in ps])
        np.savez(path.with_suffix(".part.npz"), set=s, ids=np.array(ids), truths=np.array(truths),
                 durations=np.array(durations), lengths=lengths, probs=np.concatenate(ps), levels=np.concatenate(ls))
        path.with_suffix(".part.npz").rename(path)
        print(s, len(ids), flush=True)


def _shares(items, rule: Rule | None) -> dict:
    on_silence = silence = off_speech = speech = 0
    for p, lv, truth, ms in items:
        q = p if rule is None else gated(p, lv, rule)
        state = detector.live(q)
        o, x = detector.false_on(state, truth, ms)
        f, y = speech_off(state, truth, ms)
        on_silence, silence, off_speech, speech = on_silence + o, silence + x, off_speech + f, speech + y
    return {"on_in_silence": on_silence / silence if silence else None,
            "off_in_speech": off_speech / speech if speech else None}


def sweep(args) -> None:
    out = {}
    paths = sorted(p for p in Path(args.cache).glob("*.npz") if not p.name.endswith(".part.npz"))
    for path in paths:
        z = np.load(path)
        name = str(z["set"])
        if args.sets and name not in args.sets:
            continue
        cuts = np.cumsum(z["lengths"])[:-1]
        items = list(zip(np.split(z["probs"], cuts), np.split(z["levels"], cuts),
                         [json.loads(t) for t in z["truths"]], [int(d) for d in z["durations"]], strict=True))
        row = {"items": len(items), "none": _shares(items, None)}
        for rule in rules():
            row[f"{rule.margin_db:g}/{rule.percentile:g}/{rule.window_ms}"] = _shares(items, rule)
        out[name] = row
        print(name, row["none"], flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


def speaking(probs: np.ndarray) -> list[bool]:
    """The speech state after each frame, by detector.live's rule."""
    out, on = [], False
    for p in probs:
        if not on and p >= detector.SPEECH:
            on = True
        elif on and p < detector.QUIET:
            on = False
        out.append(on)
    return out


def fixture(args) -> None:
    """Sequences of 16-bit constant frames and probabilities, with the speech state the rule gives each frame,
    for the engine's gate to match (crates/engine/src/voice.rs). A frame of constant k has level 20 log10(k/32768)."""
    rng = np.random.default_rng(20261117)
    cases = []
    for rule in (Rule(6.0, 80.0, 2_000), Rule(10.0, 90.0, 5_000), Rule(15.0, 95.0, 10_000)):
        for _ in range(2):
            amps, probs = [], []
            while len(amps) < 900:
                n = int(rng.integers(5, 60))
                k = int(rng.choice([int(rng.integers(800, 3_000)), int(rng.integers(30, 600)), 0]))
                p = float(rng.choice([0.05, 0.3, 0.4, 0.6, 0.95])) if k else 0.05
                amps += [k] * n
                probs += [p] * n
            levels = 20.0 * np.log10(np.maximum(np.array(amps, dtype=np.float64) / 32_768.0, 10 ** (FLOOR_DB / 20)))
            got = gated(np.array(probs), levels, rule)
            cases.append({"rule": {"margin_db": rule.margin_db, "percentile": rule.percentile,
                                   "window_ms": rule.window_ms},
                          "amplitudes": amps, "probs": probs, "speaking": speaking(got)})
    # Rank cases: the caller at a new amplitude every frame, so the levels learnt are distinct and the
    # percentile falls between ranks, then a quieter voice rising slowly through the margin, so the frame where
    # the gate lets it through turns on the interpolation. Windows of 5 s and more, so the caller's frames are still
    # in the window when the voice crosses.
    rng = np.random.default_rng(20261118)
    for rule in (Rule(6.0, 80.0, 5_000), Rule(15.0, 90.0, 5_000), Rule(20.0, 95.0, 10_000)):
        amps, probs = [], []
        while len(amps) < 1_200:
            n = int(rng.integers(25, 60))
            amps += [int(k) for k in rng.integers(800, 3_000, n)]
            probs += [0.95] * n
            n = int(rng.integers(16, 24))
            amps += [0] * n
            probs += [0.05] * n
            n = int(rng.integers(60, 90))
            db = np.linspace(-24.0 - rule.margin_db - 2.0, -24.0 - rule.margin_db + 1.0, n)
            amps += [int(round(32_768.0 * 10 ** (d / 20))) for d in db]
            probs += [0.95] * n
            n = int(rng.integers(16, 24))
            amps += [0] * n
            probs += [0.05] * n
        levels = 20.0 * np.log10(np.maximum(np.array(amps, dtype=np.float64) / 32_768.0, 10 ** (FLOOR_DB / 20)))
        got = gated(np.array(probs), levels, rule)
        cases.append({"rule": {"margin_db": rule.margin_db, "percentile": rule.percentile,
                               "window_ms": rule.window_ms},
                      "amplitudes": amps, "probs": probs, "speaking": speaking(got), "ranks": True})
    Path(args.out).write_text(json.dumps(cases))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probs")
    p.add_argument("kind", choices=["apptek", "eotbench"])
    p.add_argument("--dir", required=True, help="a build: its clean/ and <noise>/<level>/ sets")
    p.add_argument("--list", help="apptek: the call ids, one per line")
    p.add_argument("--vad", required=True, help="Silero VAD v6.2.3's silero_vad.onnx")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--sets", nargs="*", help="these sets only, as named under the build")
    p.add_argument("--out", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--cache", required=True)
    s.add_argument("--sets", nargs="*")
    s.add_argument("--out", required=True)
    f = sub.add_parser("fixture")
    f.add_argument("--out", required=True)
    args = ap.parse_args()
    {"probs": probs, "sweep": sweep, "fixture": fixture}[args.cmd](args)


if __name__ == "__main__":
    main()
