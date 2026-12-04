"""FLEURS test clips for the multilingual release's parity tests.

Per configuration, the first two ids of its test split, by id, whose
recording is 5 to 15 seconds long, each id's first recording in test.tsv;
written as 16 kHz 16-bit little-endian PCM with an index and the data
set's attribution. FLEURS's float samples are rounded to 16 bits, the
format every parity clip has.

    python3 -I tools/fixtures/fleurs.py .../fleurs crates/backend-cuda/tests/fixtures/fleurs

The input holds, per configuration, test.tsv and audio/test.tar.gz from
google/fleurs at REVISION, as <configuration>/test.tsv and
<configuration>/test.tar.gz.
"""

import argparse
import json
import struct
import tarfile
from pathlib import Path
from typing import NamedTuple

import numpy as np

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
RATE = 16000
# FLEURS's configuration and the language prompt each clip runs at; FLEURS's Spanish is Latin American.
CONFIGURATIONS = {"en_us": "en-US", "de_de": "de-DE", "es_419": "es-US", "fr_fr": "fr-FR", "ja_jp": "ja-JP",
                  "cmn_hans_cn": "zh-CN"}

README = f"""# FLEURS clips

Two utterances from each of six FLEURS test splits, the input of the
multilingual release's parity tests (`crates/backend-cuda/tests/gpu`). Each
is 16 kHz 16-bit little-endian PCM; `clips.json` names the configuration,
the FLEURS id and file, the language prompt the clip runs at, and FLEURS's
raw transcription. `tools/fixtures/fleurs.py` picks and writes them.

FLEURS, released by Google (Conneau et al., "FLEURS: Few-shot Learning
Evaluation of Universal Representations of Speech", 2022), licensed under
the Creative Commons Attribution 4.0 International License
(https://creativecommons.org/licenses/by/4.0/). Source:
https://huggingface.co/datasets/google/fleurs at revision {REVISION}. The
clips are unchanged but for their format.
"""


class Row(NamedTuple):
    id: int
    file: str
    raw: str
    samples: int
    gender: str


def pick(tsv: str) -> list[Row]:
    """The two rows the clips are: the first two ids of 5 to 15 s, each
    id's first recording of that length."""
    first: dict[int, Row] = {}
    for line in tsv.splitlines():
        if not line:
            continue
        id_, file, raw, _, _, samples, gender = line.split("\t")
        r = Row(int(id_), file, raw, int(samples), gender)
        if 5 * RATE <= r.samples <= 15 * RATE and r.id not in first:
            first[r.id] = r
    chosen = [first[i] for i in sorted(first)[:2]]
    if len(chosen) != 2:
        raise SystemExit(f"{len(chosen)} id of 5 to 15 s in the test split, not 2")
    return chosen


def samples(wav: bytes, name: str) -> np.ndarray:
    """A RIFF WAVE file's samples, 16 kHz mono, as int16: 16-bit PCM as it
    is, 32-bit float rounded."""
    if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        raise SystemExit(f"{name}: not a WAVE file")
    fmt, data, at = None, None, 12
    while at + 8 <= len(wav):
        kind, size = wav[at:at + 4], struct.unpack_from("<I", wav, at + 4)[0]
        body = wav[at + 8:at + 8 + size]
        if kind == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", body)
        elif kind == b"data":
            data = body
        at += 8 + size + (size & 1)
    if fmt is None or data is None:
        raise SystemExit(f"{name}: no fmt or data chunk")
    tag, channels, rate, _, _, bits = fmt
    if (channels, rate) != (1, RATE):
        raise SystemExit(f"{name}: {channels} channels at {rate} Hz, not mono at {RATE}")
    if (tag, bits) == (1, 16):
        return np.frombuffer(data, dtype="<i2")
    if (tag, bits) == (3, 32):
        x = np.frombuffer(data, dtype="<f4").astype(np.float64)
        return np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2")
    raise SystemExit(f"{name}: format {tag} at {bits} bits, not 16-bit PCM or 32-bit float")


def pcm(tar: Path, file: str) -> np.ndarray:
    with tarfile.open(tar) as t:
        member = next(m for m in t.getmembers() if m.isfile() and Path(m.name).name == file)
        return samples(t.extractfile(member).read(), f"{tar}: {file}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("fleurs", type=Path, help="the downloaded test splits")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    for config, language in CONFIGURATIONS.items():
        for r in pick((args.fleurs / config / "test.tsv").read_text(encoding="utf-8")):
            audio = pcm(args.fleurs / config / "test.tar.gz", r.file)
            if len(audio) != r.samples:
                raise SystemExit(f"{config}: {r.file} has {len(audio)} samples, test.tsv says {r.samples}")
            id_ = f"{config}-{r.id}"
            audio.tofile(args.out / f"{id_}.s16")
            index.append({"id": id_, "configuration": config, "fleurs_id": r.id, "file": r.file,
                          "language": language, "gender": r.gender, "samples": r.samples, "text": r.raw})
            print(id_, r.samples / RATE, "s", flush=True)
    (args.out / "clips.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out / "README.md").write_text(README)


if __name__ == "__main__":
    main()
