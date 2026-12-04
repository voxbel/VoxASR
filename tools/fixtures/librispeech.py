"""LibriSpeech test-clean clips for the backend's parity tests.

Picks the first utterance of 12 to 20 seconds from each of the first two
female and first two male speakers that have one, by speaker id, and
writes each as 16 kHz 16-bit little-endian PCM with an index and the
corpus's attribution.

    python tools/fixtures/librispeech.py .../LibriSpeech crates/backend-ort/tests/fixtures/librispeech

LibriSpeech is from https://www.openslr.org/12 (test-clean.tar.gz, md5
32fa31d27d2e1cad72775fee3f4849a9).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

README = """# LibriSpeech clips

Four utterances from LibriSpeech test-clean, the input of the backend's
parity tests (`crates/backend-ort/tests/gpu.rs`). Each is 16 kHz 16-bit
little-endian PCM; `clips.json` names the utterance, its speaker and its
transcript. `tools/fixtures/librispeech.py` picks and writes them.

LibriSpeech ASR corpus (c) 2014 Vassil Panayotov, Guoguo Chen, Daniel
Povey and Sanjeev Khudanpur, from LibriVox audiobooks, licensed under the
Creative Commons Attribution 4.0 International License
(https://creativecommons.org/licenses/by/4.0/). Source:
https://www.openslr.org/12. The clips are unchanged but for their format.
"""


def speakers(root: Path) -> list[tuple[str, str]]:
    out = []
    for line in (root / "SPEAKERS.TXT").read_text().splitlines():
        if line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "test-clean":
            out.append((parts[0], parts[1]))
    return sorted(out, key=lambda s: int(s[0]))


def first_clip(speaker: Path):
    """The speaker's first utterance of 12 to 20 seconds: id, text, samples."""
    for trans in sorted(speaker.glob("*/*.trans.txt")):
        for line in trans.read_text().splitlines():
            utt, text = line.split(" ", 1)
            audio, rate = sf.read(trans.parent / f"{utt}.flac", dtype="int16")
            assert rate == 16000
            if 12 * rate <= len(audio) <= 20 * rate:
                return utt, text, audio
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", type=Path, help="the LibriSpeech directory")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    test = args.corpus / "test-clean"
    chosen = []
    for sex in ["F", "M"]:
        found = 0
        for speaker, _ in [s for s in speakers(args.corpus) if s[1] == sex]:
            pick = first_clip(test / speaker)
            if pick is not None:
                chosen.append((pick[0], speaker, sex, pick[1], pick[2]))
                found += 1
            if found == 2:
                break
    assert len(chosen) == 4, [c[0] for c in chosen]
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    for utt, speaker, sex, text, audio in chosen:
        audio.astype("<i2").tofile(args.out / f"{utt}.s16")
        index.append({"id": utt, "speaker": speaker, "sex": sex, "samples": int(len(audio)), "text": text})
    (args.out / "clips.json").write_text(json.dumps(index, indent=2) + "\n")
    (args.out / "README.md").write_text(README)
    for c in index:
        print(c["id"], c["samples"] / 16000, "s")


if __name__ == "__main__":
    main()
