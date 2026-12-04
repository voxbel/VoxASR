"""Many isolator streams in one batch against each stream alone,
bit for bit: voxasr-cuda-check isolator-batch's schedules, and the comparison of each stream's output with its item
run alone in the same pinned model.

- `schedules` writes, from items' 48 kHz inputs (stream.py package's item dirs):
  - each item alone, and alone on the other phase (`shifted`: at 4 frames a step its blocks shift by 2);
  - batches of 4, 16 and 64 streams, the items in turn, each stream joining a few ticks after the last, so the
    crossfades fall on different ticks;
  - a batch with streams leaving at random ticks and others joining into their rows, during the others'
    crossfades and swaps.
- `compare` holds each stream's output to its item's alone on the stream's own phase (its run's `shifted`), byte for
  byte; a stream that left early, the alone output's first samples.

    python3 -I tools/isolator/batch.py schedules --items <item dir or f32 file>... --out <dir> [--seed 20261121] \
        [--tick 320 for 16 kHz inputs]
    python3 -I tools/isolator/batch.py compare --alone <dir of alone runs> --run <batch run dir> --schedule <json>
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cuda"))

WINDOW, CROSSFADE = 600, 200


def stagger(i: int) -> int:
    """Stream i's join tick in a batch: 37 ticks (74 frames) after the last, wrapping a 300-tick (600-frame) window
    cycle, so the streams' crossfades and swaps fall on different ticks."""
    return (37 * i) % 300


def schedules(items: list[Path], out: Path, seed: int, tick: int = 960) -> list[str]:
    """Each item is an item dir (its input.f32) or an f32 file; a stream pushes `tick` samples a tick."""
    items = [i / "input.f32" if i.is_dir() else i for i in items]
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(name: str, capacity: int, streams: list[dict]) -> None:
        (out / f"{name}.json").write_text(json.dumps({"capacity": capacity, "streams": streams}, indent=1) + "\n")
        written.append(name)

    for i, item in enumerate(items):
        save(f"alone-{i}", 1, [{"input": str(item), "join": 0, "leave": None, "item": i}])
        save(f"alone-{i}-shifted", 1, [{"input": str(item), "join": 0, "leave": None, "item": i, "shifted": True}])
    for n in (4, 16, 64):
        save(f"batch-{n}", n, [{"input": str(items[i % len(items)]), "join": stagger(i), "leave": None,
                                "item": i % len(items)} for i in range(n)])
    # 48 streams through 16 rows: each joins at a random tick, pushed later until a row is free, and 60% leave
    # early, so freed rows are taken again.
    rng = random.Random(seed)
    ticks = [-(-item.stat().st_size // 4 // tick) for item in items]
    streams, spans = [], []
    for i in range(48):
        k = i % len(items)
        join = rng.randrange(0, 900)
        leave = join + rng.randrange(150, 1500) if rng.random() < 0.6 else None
        while True:
            end = min(join + ticks[k], leave if leave is not None else join + ticks[k]) + 1
            if sum(1 for a, b in spans if a < end and join < b) < 16:
                break
            join += 10
            leave = None if leave is None else leave + 10
        spans.append((join, end))
        streams.append({"input": str(items[k]), "join": join, "leave": leave, "item": k})
    save("join-leave", 16, streams)
    return written


def compare(alone: Path, run: Path, schedule: Path) -> dict:
    import blob

    doc = json.loads(schedule.read_text())
    bad, checked = [], 0
    for i, s in enumerate(doc["streams"]):
        arrays, attrs = blob.load(run / f"s{i}")
        got = np.asarray(arrays["out"], np.float32)
        name = f"alone-{s['item']}" + ("-shifted" if attrs.get("shifted") else "")
        want = np.asarray(blob.load(alone / name / "s0")[0]["out"], np.float32)
        if s["leave"] is None and len(got) != len(want):
            bad.append({"stream": i, "item": s["item"], "released": len(got), "alone": len(want)})
            continue
        n = min(len(got), len(want))
        if len(got) > len(want) or not np.array_equal(got[:n].view(np.uint32), want[:n].view(np.uint32)):
            differ = int((got[:n].view(np.uint32) != want[:n].view(np.uint32)).sum())
            bad.append({"stream": i, "item": s["item"], "join": s["join"], "differ": differ, "of": n})
        checked += 1
    return {"run": run.name, "streams": len(doc["streams"]), "checked": checked, "bad": bad, "pass": not bad}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("schedules")
    s.add_argument("--items", type=Path, nargs="+", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--seed", type=int, default=20261121)
    s.add_argument("--tick", type=int, default=960)
    c = sub.add_parser("compare")
    c.add_argument("--alone", type=Path, required=True)
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--schedule", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "schedules":
        print(json.dumps(schedules(args.items, args.out, args.seed, args.tick)))
    else:
        r = compare(args.alone, args.run, args.schedule)
        print(json.dumps(r))
        sys.exit(0 if r["pass"] else 1)


if __name__ == "__main__":
    main()
