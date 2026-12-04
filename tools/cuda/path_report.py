"""Calibration's path, measured per role and reported, not bounded:
each role's maximum from a calibration
(`voxasr calibrate --maxima`, or a stage of the path) over the fp32 graph's
on the same windows (tools/cuda/rule_maxima.py), over all samples and over
each encoding's alone. Per role kind and per lookahead: how many roles, and
the ratio's least, median and largest; then the roles furthest from 1 either
way. Only ratios are printed: the maxima stay on the GPU machine.

    python -I tools/cuda/path_report.py --ours DIR/maxima.json --fp32 WORK/maxima.json [--worst N]

Each file's encodings are read beside it, as <name>.linear16.json and
<name>.mulaw.json, where there.
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: Path) -> dict[str, float]:
    bits = json.loads(path.read_text())
    return {k: float(np.uint32(v).view(np.float32)) for k, v in bits.items()}


def kind(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def report(label: str, ours: dict, fp32: dict, worst: int) -> None:
    common = sorted(set(ours) & set(fp32))
    only = sorted(set(ours) ^ set(fp32))
    print(f"== {label}: {len(common)} roles" + (f", {len(only)} in one file alone, as {only[:4]}" if only else ""))
    ratio = {k: ours[k] / fp32[k] for k in common if fp32[k] > 0}
    for title, key in (("role", kind), ("lookahead", lambda n: n.split(".", 1)[0])):
        by = defaultdict(list)
        for k, q in ratio.items():
            by[key(k)].append(q)
        for name, qs in sorted(by.items(), key=lambda kv: statistics.median(kv[1])):
            print(f"  {title} {name}: {len(qs)}, least {min(qs):.4f}, median {statistics.median(qs):.4f}, "
                  f"largest {max(qs):.4f}")
    far = sorted(ratio.items(), key=lambda kv: abs(np.log(kv[1])), reverse=True)[:worst]
    for k, q in far:
        print(f"  far: {k} {q:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", type=Path, required=True)
    ap.add_argument("--fp32", type=Path, required=True)
    ap.add_argument("--worst", type=int, default=10)
    a = ap.parse_args()
    report("all samples", load(a.ours), load(a.fp32), a.worst)
    for e in ("linear16", "mulaw"):
        o, f = a.ours.with_suffix(f".{e}.json"), a.fp32.with_suffix(f".{e}.json")
        if o.exists() and f.exists():
            report(f"{e} samples", load(o), load(f), a.worst)
        else:
            print(f"== {e} samples: {o if not o.exists() else f} is not there", file=sys.stderr)


if __name__ == "__main__":
    main()
