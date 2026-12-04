"""FP8 calibration inputs for each lookahead's encoder: what the
encoder receives, features and both caches and the cache length, at
windows spread over utterances of LibriSpeech dev-clean and dev-other, as
16 kHz linear16 and as the server decodes their G.711 bytes. Never a
set the word error rates are scored on.

Each utterance streams through the package's own fp32 encoder on ONNX
Runtime's CPU provider, in the windows tools/export/streaming.py
frames, from NeMo's preprocessor; one window of it,
drawn with a fixed seed, is kept. An even number of samples comes from each
set and encoding. --seed moves the draw (0, the default, is the one the
package ships with) and --lookahead calibrates one lookahead only, for
the seed and per-layer runs.

    python -I tools/export/calibrate.py --package .../package --manifest .../dev/manifest.jsonl \\
        --decoded .../dev/decoded-mulaw --out DIR [--samples 128] [--seed N] [--lookahead MS]

Writes DIR/calib-r<R>.npz per lookahead, its arrays named as the encoder's
inputs, each with a leading batch of --samples, and DIR/calibration.json:
per lookahead, each sample's utterance, set, encoding and window.

A release with the language prompt calibrates at its first start on FLEURS
dev. Its windows are drawn from each
recording's length and the release's framing alone, with no model:

    python -I tools/export/calibrate.py --fleurs .../fleurs --release .../release \
        --out crates/model/src/calibration/windows-fleurs.json

--fleurs holds <configuration>/dev.tsv from google/fleurs at FLEURS_REVISION.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import streaming  # noqa: E402

SETS = ("dev-clean", "dev-other")
AUDIO = ("linear16", "mulaw")
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
# FLEURS's configurations the windows come from, in the order they are drawn.
FLEURS = ("en_us", "de_de", "es_419", "fr_fr", "ja_jp", "cmn_hans_cn")
FLEURS_PER = 12


def samples(u: dict, root: Path, audio: str, decoded: Path) -> np.ndarray:
    if audio == "linear16":
        return np.fromfile(root / u["s16"], dtype="<i2").astype("float32") / 32768.0
    return np.fromfile(decoded / f"{u['id']}.f32", dtype="<f4")


def inputs(model, session, look: dict, x: np.ndarray, decoder: dict, pick: int) -> dict[str, np.ndarray]:
    """The encoder's inputs at window `pick` of `x`, the windows before it run
    to carry the caches there."""
    framing = look["framing"]
    p = model.preprocessor.featurizer
    x, count = streaming.padded(x, framing, p.hop_length, p.win_length)
    pick = min(pick, count - 1)
    chunks = streaming.windows(model, x, count)
    ch = np.zeros([1, *decoder["cache_last_channel"]], dtype="float32")
    tm = np.zeros([1, *decoder["cache_last_time"]], dtype="float32")
    ln = np.zeros([1], dtype="int64")
    for k, (chunk, length, _) in enumerate(chunks):
        feed = {"audio_signal": chunk.numpy(), "length": length.numpy(),
                "cache_last_channel": ch, "cache_last_time": tm, "cache_last_channel_len": ln}
        if k == pick:
            return {name: a[0].copy() for name, a in feed.items()}
        _, _, ch, tm, ln = session.run(None, feed)
    raise SystemExit("no window to pick")


def draw(lookahead_ms: int, seed: int) -> random.Random:
    """The draw of a lookahead's utterances and windows; seed 0 is the shipped one."""
    return random.Random(lookahead_ms + 1000 * seed)


def recordings(tsv: Path) -> list[tuple[str, int]]:
    """dev.tsv's recordings in its order, by file name, with their samples."""
    out = []
    for line in tsv.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        out.append((cols[1], int(cols[5])))
    return out


def fleurs_windows(release: Path, fleurs: Path, seed: int) -> dict:
    """Per lookahead of the release, FLEURS_PER windows of each configuration in
    each encoding: a recording drawn from dev.tsv, and one window of the
    stream its length gives, as main draws LibriSpeech's."""
    config = json.loads((release / "config.json").read_text())
    feats = json.loads((release / "processor_config.json").read_text())["feature_extractor"]
    factor = config["encoder_config"]["subsampling_factor"]
    hop, rate = feats["hop_length"], feats["sampling_rate"]
    pools = {c: recordings(fleurs / c / "dev.tsv") for c in FLEURS}
    out = {"sets": list(FLEURS), "encodings": list(AUDIO), "samples": FLEURS_PER * len(FLEURS) * len(AUDIO),
           "seed": seed, "lookaheads": {}}
    for right in sorted(config["encoder_config"]["supported_num_lookahead_tokens"]):
        shift = factor * (right + 1)
        framing = streaming.Framing(first=shift, window=shift + factor + 1, shift=shift, frames=right + 1)
        ms = shift * hop * 1000 // rate
        rng = draw(ms, seed)
        records = []
        for c in FLEURS:
            for audio in AUDIO:
                for file, samples in rng.sample(pools[c], FLEURS_PER):
                    pick = rng.randrange(max(1, framing.windows_for(framing.cut(samples, hop))))
                    records.append({"id": file, "set": c, "audio": audio, "window": pick})
        out["lookaheads"][str(ms)] = records
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path)
    ap.add_argument("--manifest", type=Path, help="prepare.py's manifest of the dev sets")
    ap.add_argument("--decoded", type=Path, help="voxasr-wer decode's .f32 files for the dev sets")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--checkpoint", type=Path, help="for NeMo's preprocessor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lookahead", type=int, help="ms; every lookahead in the package by default")
    ap.add_argument("--fleurs", type=Path, help="FLEURS's dev.tsv per configuration, for a release with the prompt")
    ap.add_argument("--release", type=Path, help="the release whose framing the FLEURS windows take")
    args = ap.parse_args(argv)
    if args.fleurs:
        if not args.release:
            raise SystemExit("--fleurs needs --release")
        args.out.write_text(json.dumps(fleurs_windows(args.release, args.fleurs, args.seed), indent=1) + "\n")
        return
    if not (args.package and args.manifest and args.decoded and args.checkpoint):
        raise SystemExit("--package, --manifest, --decoded and --checkpoint, or --fleurs and --release")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if any(r["set"] not in SETS for r in rows):
        raise SystemExit(f"{args.manifest}: calibration takes {', '.join(SETS)} only")
    meta = json.loads((args.package / "meta.json").read_text())
    looks = [l for l in meta["lookaheads"] if args.lookahead in (None, l["lookahead_ms"])]
    if not looks:
        raise SystemExit(f"{args.package}: no {args.lookahead} ms lookahead")
    import onnxruntime as ort
    import torch

    torch.set_num_threads(min(16, torch.get_num_threads()))
    per = args.samples // (len(SETS) * len(AUDIO))
    if per * len(SETS) * len(AUDIO) != args.samples:
        raise SystemExit(f"--samples must be a multiple of {len(SETS) * len(AUDIO)}")
    decoder = {**meta["decoder"], **meta["encoder"]}
    model = streaming.load(args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    provenance = {"sets": list(SETS), "encodings": list(AUDIO), "samples": args.samples, "seed": args.seed,
                  "lookaheads": {}}
    for look in looks:
        streaming.set_lookahead(model, look["right"])
        session = ort.InferenceSession(str(args.package / look["encoder"]), providers=["CPUExecutionProvider"])
        rng = draw(look["lookahead_ms"], args.seed)
        picked, records = [], []
        for s in SETS:
            pool = [r for r in rows if r["set"] == s]
            for audio in AUDIO:
                for u in rng.sample(pool, per):
                    x = samples(u, args.manifest.parent, audio, args.decoded)
                    windows = streaming.Framing(**look["framing"]).windows_for(
                        streaming.Framing(**look["framing"]).cut(len(x), model.preprocessor.featurizer.hop_length))
                    pick = rng.randrange(max(1, windows))
                    picked.append(inputs(model, session, look, x, decoder, pick))
                    records.append({"id": u["id"], "set": u["set"], "audio": audio, "window": pick})
        out = {name: np.stack([p[name] for p in picked]) for name in picked[0]}
        np.savez(args.out / f"calib-r{look['right']}.npz", **out)
        provenance["lookaheads"][str(look["lookahead_ms"])] = records
        print(f"{look['lookahead_ms']} ms: {len(picked)} samples, "
              f"cache lengths {sorted(set(out['cache_last_channel_len'].tolist()))[:5]}...", flush=True)
    (args.out / "calibration.json").write_text(json.dumps(provenance, indent=1) + "\n")


if __name__ == "__main__":
    main()
