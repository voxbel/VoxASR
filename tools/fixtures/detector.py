"""How often the detector's speech state is on where the truth has no caller speech.

Each item's line, upsampled to 16 kHz as VoxASR upsamples a call's, goes through Silero, and its speech is set
against the caller's speech in the truth: an AppTek channel's `speech`, an eot-bench row's speech between its
labelled silences. Two counts, per mix set, each the share of the truth's silence the detector called speech:
- `false_on`, the engine's live state (crates/engine/src/voice.rs, `report`): on from a frame at 0.5 until one
  under 0.35, however short, which holds the pause off while it lasts;
- `false_moves`, the runs of 250 ms and more, which move where the silence starts (vad.py's
  intervals).

    python -I tools/fixtures/detector.py apptek --dir <mixes>/apptek --list calls.txt --vad silero_vad.onnx --out apptek.json
    python -I tools/fixtures/detector.py eotbench --dir <mixes>/eotbench --vad silero_vad.onnx --out eotbench.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


FRAME_MS = 32
SPEECH, QUIET = 0.5, 0.35


def live(probs) -> list[tuple[int, int]]:
    """The engine's speech state over a stream's frame probabilities, in ms: on from a frame at `SPEECH` until a
    frame under `QUIET`, whatever the run's length."""
    out, start = [], None
    for f, p in enumerate(probs):
        if start is None and p >= SPEECH:
            start = f
        elif start is not None and p < QUIET:
            out.append((start * FRAME_MS, f * FRAME_MS))
            start = None
    if start is not None:
        out.append((start * FRAME_MS, len(probs) * FRAME_MS))
    return out


def _merge(intervals) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def false_on(detected, truth, duration_ms: int) -> tuple[int, int]:
    """The ms the detector called speech outside the truth's speech, and the ms of that silence, up to
    `duration_ms`."""
    t = _merge((max(0, s), min(e, duration_ms)) for s, e in truth if s < duration_ms)
    silence = duration_ms - sum(e - s for s, e in t)
    on = 0
    for s, e in _merge((max(0, s), min(e, duration_ms)) for s, e in detected if s < duration_ms):
        inside = sum(max(0, min(e, te) - max(s, ts)) for ts, te in t)
        on += (e - s) - inside
    return on, silence


def rate(parts: list[tuple[int, int]]) -> float | None:
    """The share over items: their on ms over their silence ms."""
    silence = sum(s for _, s in parts)
    return None if silence == 0 else sum(o for o, _ in parts) / silence


def items(kind: str, d: Path, calls: set[str] | None):
    """(id, line bytes, truth speech, duration ms) for each item of a set, of `calls` only if given: AppTek's
    calls, eot-bench's rows."""
    if kind == "apptek":
        for f in sorted((d / "calls").glob("*.json")):
            call = json.loads(f.read_text())
            if calls is not None and call["call"] not in calls:
                continue
            for c, ch in enumerate(call["channels"]):
                if ch["role"] == "customer":
                    line = (d / ch["file"]).read_bytes()
                    yield f"{call['call']}_channel{c + 1}", line, ch["speech"], len(line) // 8
    else:
        for row in map(json.loads, open(d / "rows.jsonl")):
            if calls is not None and row["id"] not in calls:
                continue
            line = (d / "audio" / f"{row['id']}.ulaw").read_bytes()
            yield row["id"], line, speech_between(silences(row), row["duration_ms"]), len(line) // 8


def silences(row: dict) -> list[tuple[int, int]]:
    """An eot-bench row's labelled silences (seconds), in ms."""
    for s in row["silence_spans"]:
        if s["label"] not in ("eot", "hold"):
            raise ValueError(f"silence label {s['label']!r}")
    return [(round(s["start"] * 1000), round(s["end"] * 1000)) for s in row["silence_spans"]]


def speech_between(silent: list[tuple[int, int]], duration_ms: int) -> list[tuple[int, int]]:
    """The speech a row's labelled silences leave: everything else of its audio."""
    out, at = [], 0
    for start, end in sorted(silent):
        if start > at:
            out.append((at, start))
        at = max(at, end)
    if duration_ms > at:
        out.append((at, duration_ms))
    return out


def main() -> None:
    import audio
    import vad

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["apptek", "eotbench"])
    ap.add_argument("--dir", required=True, help="a build: its clean/ and <noise>/<level>/ sets")
    ap.add_argument("--list", help="apptek: the call ids, one per line")
    ap.add_argument("--vad", required=True, help="Silero VAD v6.2.3's silero_vad.onnx")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    calls = set(Path(args.list).read_text().split()) if args.list else None
    detector = vad.Vad(Path(args.vad))
    root = Path(args.dir)
    sets = ["clean"] + sorted(str(p.relative_to(root)) for p in root.glob("*/*")
                              if p.is_dir() and p.parent.name != "clean")
    out = {}
    for s in sets:
        parts, moves = [], []
        batch = list(items(args.kind, root / s, calls))
        for i in range(0, len(batch), args.batch):
            chunk = batch[i: i + args.batch]
            probs = detector.probabilities([audio.from_telephone(line, vad.RATE) for _, line, _, _ in chunk])
            for (_, _, truth, ms), p in zip(chunk, probs, strict=True):
                parts.append(false_on(live(p), truth, ms))
                moves.append(false_on(vad.intervals(p), truth, ms))
        out[s] = {"items": len(parts), "false_on": rate(parts), "false_moves": rate(moves),
                  "on_ms": sum(o for o, _ in parts), "silence_ms": sum(x for _, x in parts)}
        print(s, out[s], flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
