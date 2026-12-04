"""The decoder's output per frame of each run (stream.py's rule 2b, the
per-frame bound): each frame's relative RMS distance from the package's bf16 decoder output, ours and the
package's fp32 run's, and their ratio. For each run it gives the following, read from the run's
items/*/ours/raw.bin, raw_bf16 and raw_fp32 (CPU only):
- inside and outside the crossfades (frames 400 to 599 of each window): the largest ratio, the 99th percentile,
  and the frames above 1, 2 and 4;
- the worst frames and where they lie;
- the largest distance of ours, against the fp32 run's median and largest.

    python -I tools/isolator/frame_gate.py <run dir> > frame_gate.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cuda"))
import blob  # noqa: E402


def where(f, windows):
    tags = []
    if windows:
        w = f % 600
        if w >= 400: tags.append("crossfade")
        if w in (598, 599) or (f >= 600 and w in (0, 1)): tags.append("swap")
        if w in range(400, 404): tags.append("second lane's first frames")
        if f >= 600 and w in range(0, 4): tags.append("lane after the swap")
    if f < 4: tags.append("stream's first frames")
    return ", ".join(tags) or "none"

def main() -> None:
    run = Path(sys.argv[1])
    out = []
    for d in sorted(run.glob("items/*")):
        windows = d.name.endswith("-windows")
        pb = blob.load(d / "raw_bf16")[0]["raw"].astype(np.float64)
        pf = blob.load(d / "raw_fp32")[0]["raw"].astype(np.float64)
        po = blob.load(d / "ours")[0]["raw"].astype(np.float64)
        k = min(len(pb), len(pf), len(po))
        rms = lambda a: np.sqrt(np.mean(a.reshape(k, -1) ** 2, axis=1))
        ref = rms(pb[:k])
        live = np.nonzero(ref > 0)[0]
        do, df = rms(po[:k] - pb[:k])[live] / ref[live], rms(pf[:k] - pb[:k])[live] / ref[live]
        ratio = np.where(df > 0, do / np.maximum(df, 1e-300), np.where(do > 0, np.inf, 1.0))
        inside = np.array([windows and f % 600 >= 400 for f in live])
        stats = {}
        for name, sel in (("inside", inside), ("outside", ~inside)):
            r = ratio[sel]
            if r.size == 0:
                continue
            stats[name] = {"frames": int(r.size), "max": float(r.max()), "p99": float(np.percentile(r, 99)),
                           "above_1": int((r > 1).sum()), "above_2": int((r > 2).sum()), "above_4": int((r > 4).sum())}
        worst = np.argsort(-ratio)[:5]
        out.append({"run": d.name, "frames": int(live.size), **stats,
                    "worst": [{"frame": int(live[i]), "ratio": float(ratio[i]), "ours": float(do[i]), "fp32": float(df[i]),
                               "where": where(int(live[i]), windows)} for i in worst],
                    "ours_max": float(do.max()), "ours_max_frame": int(live[np.argmax(do)]),
                    "fp32_median": float(np.median(df)), "fp32_max": float(df.max())})
    for o in out:
        print(json.dumps(o))


if __name__ == "__main__":
    main()
