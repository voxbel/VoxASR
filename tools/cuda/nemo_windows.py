"""The path report's first stage (path_report.py): for each of
calibration's windows, NeMo's own features for every window of its
utterance up to it, from the audio calibrate.py reads, for the instrumented
backend to step through with our features and streaming left out
(crates/server's probe_nemo_windows_through_the_instrumented_backend). Run
with NeMo's venv:

    python -I tools/cuda/nemo_windows.py --package PKG --manifest DEV/manifest.jsonl \\
        --decoded DEV/decoded-mulaw --checkpoint NEMO --out DIR

Writes DIR/<ms>/, a blob (tools/cuda/blob.py) per lookahead: f<i>, the
[window + 1, mels, frames] features of the package's calibration.json's
sample i at that lookahead, its utterance's windows up to its own; and
samples.json beside it, each sample's id, set, encoding and window. They
are features of public audio, but stay on the GPU machine beside the maxima.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))
import blob  # noqa: E402
import calibrate  # noqa: E402
import streaming  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--decoded", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch

    torch.set_num_threads(min(16, torch.get_num_threads()))
    rows = {r["id"]: r for r in (json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip())}
    meta = json.loads((a.package / "meta.json").read_text())
    drawn = json.loads((a.package / "calibration.json").read_text())["lookaheads"]
    model = streaming.load(a.checkpoint)
    p = model.preprocessor.featurizer
    for look in meta["lookaheads"]:
        ms = look["lookahead_ms"]
        streaming.set_lookahead(model, look["right"])
        arrays, samples = {}, []
        for i, w in enumerate(drawn[str(ms)]):
            x = calibrate.samples(rows[w["id"]], a.manifest.parent, w["audio"], a.decoded)
            x, count = streaming.padded(x, look["framing"], p.hop_length, p.win_length)
            pick = min(w["window"], count - 1)
            chunks = streaming.windows(model, x, count)
            arrays[f"f{i}"] = np.stack([c.numpy()[0] for c, _, _ in chunks[: pick + 1]]).astype(np.float32)
            samples.append({**w, "window": pick})
        out = a.out / str(ms)
        blob.save(out, arrays, {"lookahead_ms": ms})
        (out / "samples.json").write_text(json.dumps(samples, indent=1) + "\n")
        print(f"{ms} ms: {len(samples)} samples, {sum(v.shape[0] for v in arrays.values())} windows", flush=True)


if __name__ == "__main__":
    main()
