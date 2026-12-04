"""The isolator's resampling FIRs (16 to 48 kHz before the model, 48 to 16 kHz after it) in float64: the
reading the runtime's kernels are held to, and the check against the chain the reference runs, soxr's very high
quality resampler (tools/fixtures/audio.py's resample) from 16 kHz to 48 kHz before the package and back after it.

Both ways use one prototype: a Kaiser-windowed sinc of N_TAPS taps at 48 kHz, cut at CUTOFF_HZ, unit gain at DC.
- Up, 16 to 48 kHz: the input with two zeros after each sample, filtered, times 3, as three polyphase branches:
  y[3n + p] = 3 sum_k h[3k + p] x[n - k].
- Down, 48 to 16 kHz: filtered, then every third sample: y[n] = sum_j h[j] x[3n - j].
Each is causal and delays by (N_TAPS - 1) / 2 samples at 48 kHz (DELAY_OUT), so the chain delays the 16 kHz audio by
DELAY_OUT / 3 x 2 samples. soxr's one-shot resampler takes its delay out, so each comparison shifts ours by DELAY_OUT.
soxr's one-shot start and flush differ from any stream's for up to about 0.4 s at an item's ends, so the bound holds
over each item less EDGE_S at each end, and the whole item's figure is reported beside it.
Every output's sum runs in a fixed order of its taps, so a stream gives the same values in any pieces.

    python -I tools/isolator/fir.py soxr <build> --mixes <mixes>/<build>/<set> --list <list> [--out report.json]
    python -I tools/isolator/fir.py gpu <build> --binary <voxasr-cuda-check> --mixes <mixes>/<build>/<set> --list <list> \
        --work <dir> [--out report.json]

`gpu` runs the kernels themselves (voxasr-cuda-check isolator-fir) on each item: the up FIR on its 16 kHz line, the
down FIR on soxr's 48 kHz of it, each held to soxr at the bound.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

N_TAPS = 241
CUTOFF_HZ = 7600.0
BETA = 12.0
RATE_IN, RATE_OUT, FACTOR = 16000, 48000, 3
DELAY_OUT = (N_TAPS - 1) // 2
# The bound against soxr, named before any mix ran, both ways, on every item, over all but EDGE_S at each end.
BOUND_DB = 100.0
EDGE_S = 0.5


def taps() -> np.ndarray:
    """The prototype: sinc at CUTOFF_HZ times a Kaiser window of BETA, scaled to unit gain at DC."""
    i = np.arange(N_TAPS)
    c = 2 * CUTOFF_HZ / RATE_OUT
    h = c * np.sinc(c * (i - (N_TAPS - 1) / 2)) * np.i0(BETA * np.sqrt(1 - (2 * i / (N_TAPS - 1) - 1) ** 2))
    h = h / np.i0(BETA)
    h = (h + h[::-1]) / 2
    return h / h.sum()


class Up:
    """16 kHz to 48 kHz, its state the last input samples."""

    def __init__(self, h: np.ndarray | None = None):
        self.h = taps() if h is None else np.asarray(h, np.float64)
        self.keep = (len(self.h) - 1) // FACTOR
        self.tail = np.zeros(self.keep)

    def push(self, x) -> np.ndarray:
        x = np.concatenate([self.tail, np.asarray(x, np.float64)])
        n = len(x) - self.keep
        y = np.zeros((n, FACTOR))
        for p in range(FACTOR):
            for k in range((len(self.h) - 1 - p) // FACTOR + 1):
                y[:, p] += self.h[FACTOR * k + p] * x[self.keep - k:self.keep - k + n]
        self.tail = x[len(x) - self.keep:]
        return FACTOR * y.reshape(-1)


class Down:
    """48 kHz to 16 kHz, its state the last input samples and the phase of the next."""

    def __init__(self, h: np.ndarray | None = None):
        self.h = taps() if h is None else np.asarray(h, np.float64)
        self.keep = len(self.h) - 1
        self.tail = np.zeros(self.keep)
        self.at = 0

    def push(self, x) -> np.ndarray:
        x = np.concatenate([self.tail, np.asarray(x, np.float64)])
        new = len(x) - self.keep
        first = (-self.at) % FACTOR
        idx = np.arange(first, new, FACTOR) + self.keep
        y = np.zeros(len(idx))
        for j in range(len(self.h)):
            y += self.h[j] * x[idx - j]
        self.at += new
        self.tail = x[len(x) - self.keep:]
        return y


def sdr_db(ref, x) -> float:
    ref, x = np.asarray(ref, np.float64), np.asarray(x, np.float64)
    n = min(len(ref), len(x))
    e = np.sum((ref[:n] - x[:n]) ** 2)
    return float("inf") if e == 0 else float(10 * np.log10(np.sum(ref[:n] ** 2) / e))


def soxr_up(x16) -> np.ndarray:
    import soxr

    return soxr.resample(np.asarray(x16, np.float32), RATE_IN, RATE_OUT, quality="VHQ").astype(np.float64)


def soxr_down(x48) -> np.ndarray:
    import soxr

    return soxr.resample(np.asarray(x48, np.float32), RATE_OUT, RATE_IN, quality="VHQ").astype(np.float64)


def inner(ref, x, rate: int, edge_s: float):
    """Both, aligned, less `edge_s` at each end."""
    n = min(len(ref), len(x))
    e = int(edge_s * rate)
    return ref[e:n - e], x[e:n - e]


def sdr_up(x16, ours: np.ndarray | None = None, edge_s: float = EDGE_S) -> float:
    """Ours (or `ours`, a 48 kHz stream of x16) against soxr's, ours shifted back by its delay."""
    y = Up().push(x16) if ours is None else ours
    return sdr_db(*inner(soxr_up(x16), y[DELAY_OUT:], RATE_OUT, edge_s))


def sdr_down(x48, ours: np.ndarray | None = None, edge_s: float = EDGE_S) -> float:
    """Ours (or `ours`, a 16 kHz stream of x48) against soxr's, ours shifted back by its delay."""
    y = Down().push(x48) if ours is None else ours
    return sdr_db(*inner(soxr_down(x48), y[DELAY_OUT // FACTOR:], RATE_IN, edge_s))


def items(kind: str, mixes: Path, listed: Path | None) -> list[tuple[str, np.ndarray]]:
    """Each item of a set as the tables take it (tools/fixtures/detector.py's items: AppTek's customer channels, eot-bench's
    rows), as VoxASR hears it: 8 kHz mu-law to 16 kHz (tools/fixtures/audio.py's from_telephone)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fixtures"))
    from audio import from_telephone

    keep = set(listed.read_text().split()) if listed else None
    files = []
    if kind == "apptek":
        for f in sorted((mixes / "calls").glob("*.json")):
            call = json.loads(f.read_text())
            if keep is None or call["call"] in keep:
                files += [(f"{call['call']}_channel{c + 1}", mixes / ch["file"])
                          for c, ch in enumerate(call["channels"]) if ch["role"] == "customer"]
    else:
        for row in map(json.loads, open(mixes / "rows.jsonl")):
            if keep is None or row["id"] in keep:
                files.append((row["id"], mixes / "audio" / f"{row['id']}.ulaw"))
    if not files:
        raise SystemExit(f"{mixes}: no {kind} items")
    return [(n, from_telephone(f.read_bytes(), RATE_IN).astype(np.float64)) for n, f in files]


def summary(rows: list[dict], mixes: Path) -> dict:
    ups, downs = [r["up_db"] for r in rows], [r["down_db"] for r in rows]
    return {"set": str(mixes), "items": len(rows), "bound_db": BOUND_DB,
            "up_min_db": min(ups), "up_median_db": float(np.median(ups)),
            "down_min_db": min(downs), "down_median_db": float(np.median(downs)),
            "whole_min_db": min(min(r["up_whole_db"], r["down_whole_db"]) for r in rows),
            "pass": min(ups + downs) >= BOUND_DB, "rows": rows}


def gpu_report(binary: Path, kind: str, mixes: Path, listed: Path | None, work: Path) -> dict:
    """voxasr-cuda-check isolator-fir on each item, both ways against soxr."""
    import subprocess

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cuda"))
    import blob

    work.mkdir(parents=True, exist_ok=True)
    jobs, lines = [], []
    for i, (name, x16) in enumerate(items(kind, mixes, listed)):
        x48 = soxr_up(x16)
        f16, f48, out = work / f"in16-{i}.f32", work / f"in48-{i}.f32", work / f"out-{i}"
        x16.astype(np.float32).tofile(f16)
        x48.astype(np.float32).tofile(f48)
        jobs.append((name, x16, x48, out))
        lines.append(f"{f16} {f48} {out}")
    (work / "list.txt").write_text("\n".join(lines) + "\n")
    r = subprocess.run([str(binary), "isolator-fir", "--list", str(work / "list.txt")], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"isolator-fir exited {r.returncode}: {r.stderr[-2000:]}")
    rows = []
    for name, x16, x48, out in jobs:
        got = blob.load(out)[0]
        up, down = np.asarray(got["up"], np.float64), np.asarray(got["down"], np.float64)
        rows.append({"item": name, "up_db": sdr_up(x16, up), "down_db": sdr_down(x48, down),
                     "up_whole_db": sdr_up(x16, up, 0), "down_whole_db": sdr_down(x48, down, 0),
                     "up_against_reading_db": sdr_db(Up().push(x16), up),
                     "down_against_reading_db": sdr_db(Down().push(x48), down)})
    return summary(rows, mixes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("soxr", help="each item of a set both ways against soxr, at the bound")
    s.add_argument("kind", choices=["apptek", "eotbench"])
    s.add_argument("--mixes", type=Path, required=True, help="a set's directory")
    s.add_argument("--list", type=Path)
    s.add_argument("--out", type=Path)
    g = sub.add_parser("gpu", help="the kernels on each item of a set, both ways against soxr, at the bound")
    g.add_argument("kind", choices=["apptek", "eotbench"])
    g.add_argument("--binary", type=Path, required=True)
    g.add_argument("--mixes", type=Path, required=True)
    g.add_argument("--list", type=Path)
    g.add_argument("--work", type=Path, required=True)
    g.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.cmd == "gpu":
        report = gpu_report(args.binary, args.kind, args.mixes, args.list, args.work)
    else:
        rows = []
        for name, x16 in items(args.kind, args.mixes, args.list):
            x48 = soxr_up(x16)
            rows.append({"item": name, "up_db": sdr_up(x16), "down_db": sdr_down(x48),
                         "up_whole_db": sdr_up(x16, edge_s=0), "down_whole_db": sdr_down(x48, edge_s=0)})
        report = summary(rows, args.mixes)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
