"""The public set the word error rates are scored on: LibriSpeech
test-clean and test-other from openslr.org, each archive checked by
SHA-256, as 16 kHz linear16 and as 8 kHz G.711 mu-law. Nothing it writes is
committed.

An utterance's 16 kHz samples are its FLAC's as they are. Its 8 kHz mu-law
is sox's: resampled with sox's default anti-alias filter, then G.711
mu-law without dither, as telephony band-limits and encodes speech.

    python -I tools/wer/prepare.py --out .../librispeech

Writes, under --out, the archives, a directory per set with an .s16 and a
.ulaw per utterance, and the --manifest (default manifest.jsonl): per
utterance its id, set, reference text, sample count, and the paths of its
two files. --sets picks the sets, test-clean and test-other by default;
dev-clean and dev-other are FP8 calibration's. An archive already there
with the right hash is not fetched again.
"""

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import soundfile

URL = "https://www.openslr.org/resources/12/{}.tar.gz"
# openslr.org publishes MD5s (resources/12/md5sum.txt); these SHA-256s were
# taken from archives that matched them.
SETS = {
    "test-clean": "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23",
    "test-other": "d09c181bba5cf717b3dee7d4d592af11a3ee3a09e08ae025c5506f6ebe961c29",
    # FP8 calibration's, never scored.
    "dev-clean": "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3",
    "dev-other": "12661c48e8c3fe1de2c1caa4c3e135193bfb1811584f11f569dd12645aa84365",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str, out: Path) -> Path:
    path = out / f"{name}.tar.gz"
    if path.exists() and sha256(path) == SETS[name]:
        return path
    part = path.with_suffix(".part")
    urllib.request.urlretrieve(URL.format(name), part)
    got = sha256(part)
    if got != SETS[name]:
        raise SystemExit(f"{name}: SHA-256 {got}, want {SETS[name]}")
    part.rename(path)
    return path


def convert(flac: Path, s16: Path, ulaw: Path) -> int:
    x, rate = soundfile.read(flac, dtype="int16")
    if rate != 16000 or x.ndim != 1:
        raise SystemExit(f"{flac}: {rate} Hz, {x.ndim} channels")
    x.astype("<i2").tofile(s16)
    # -D: G.711 quantises without the dither sox adds by default.
    subprocess.run(["sox", "-D", str(flac), "-t", "raw", "-r", "8000", "-e", "u-law", "-b", "8", "-c", "1", str(ulaw)],
                   check=True, capture_output=True)
    return len(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", default="test-clean,test-other", help="comma-separated, of " + ", ".join(SETS))
    ap.add_argument("--manifest", default="manifest.jsonl", help="its name under --out")
    args = ap.parse_args()
    names = args.sets.split(",")
    if not names or any(n not in SETS for n in names):
        raise SystemExit(f"--sets {args.sets}: not of {', '.join(SETS)}")
    args.out.mkdir(parents=True, exist_ok=True)
    sox = subprocess.run(["sox", "--version"], check=True, capture_output=True, text=True).stdout.strip()
    rows = []
    for name in names:
        archive = fetch(name, args.out)
        with tarfile.open(archive) as tar:
            tar.extractall(args.out / "extract", filter="data")
        root = args.out / "extract" / "LibriSpeech" / name
        texts = {}
        for trans in sorted(root.rglob("*.trans.txt")):
            for line in trans.read_text().splitlines():
                id_, text = line.split(" ", 1)
                texts[id_] = text
        jobs = {}
        with concurrent.futures.ProcessPoolExecutor() as pool:
            for id_ in sorted(texts):
                speaker, chapter, _ = id_.split("-")
                flac = root / speaker / chapter / f"{id_}.flac"
                rel = Path(name) / speaker / chapter
                (args.out / rel).mkdir(parents=True, exist_ok=True)
                s16, ulaw = rel / f"{id_}.s16", rel / f"{id_}.ulaw"
                jobs[id_] = (s16, ulaw, pool.submit(convert, flac, args.out / s16, args.out / ulaw))
            for id_, (s16, ulaw, job) in jobs.items():
                rows.append({"id": id_, "set": name, "text": texts[id_], "samples": job.result(),
                             "s16": str(s16), "ulaw": str(ulaw)})
        print(f"{name}: {len(jobs)} utterances, {sum(r['samples'] for r in rows if r['set'] == name) / 16000 / 3600:.2f} h",
              flush=True)
    (args.out / args.manifest).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.out / f"{Path(args.manifest).stem}.prepare.json").write_text(
        json.dumps({"sox": sox, "sets": {n: SETS[n] for n in names}, "utterances": len(rows)}) + "\n")


if __name__ == "__main__":
    main()
