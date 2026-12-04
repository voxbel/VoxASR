"""LiveKit's eot-bench English rows (CC BY 4.0, huggingface.co/datasets/livekit/eot-bench-data) at a pinned
revision: its parquet files fetched and checked against their SHA-256, then each row's audio kept as 16 kHz
linear16 (`audio/<id>.s16`) and its labelled silences in `rows.jsonl`. The data is never committed.

    python fetch.py --out DIR
"""

import argparse
import array
import hashlib
import json
import struct
import sys
import urllib.request
from pathlib import Path

RATE = 16_000
REVISION = "ae834af9e9bddf73d1f550c190aaeb99bf31f523"
BASE = f"https://huggingface.co/datasets/livekit/eot-bench-data/resolve/{REVISION}/"
# The English split's files and their SHA-256, as the repository's LFS pointers give them at REVISION.
FILES = {
    "data/en/validation-00000-of-00002.parquet": "52bf7ff71e83d0214d744693839f8a6b14e78e0f26db20dfdb7f589453a50103",
    "data/en/validation-00001-of-00002.parquet": "9737b395ee1ee3479cbbc9ee58490e9526b82412d8e1827b5084c4d876f04a8b",
}


def verify(path: Path, sha256: str) -> None:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    if h.hexdigest() != sha256:
        raise ValueError(f"{path}: SHA-256 {h.hexdigest()}, not the pinned {sha256}")


def get(url: str, dest: Path, sha256: str) -> None:
    """`url` to `dest`, checked; a `dest` already there is checked and kept."""
    if dest.exists():
        verify(dest, sha256)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    verify(tmp, sha256)
    tmp.rename(dest)


def _chunks(data: bytes, row_id: str) -> dict[bytes, bytes]:
    """A RIFF/WAVE file's chunks by id."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{row_id}: not a RIFF/WAVE file")
    out, at = {}, 12
    while at + 8 <= len(data):
        cid, size = data[at: at + 4], struct.unpack_from("<I", data, at + 4)[0]
        out.setdefault(cid, data[at + 8: at + 8 + size])
        at += 8 + size + (size & 1)
    return out


def samples(data: bytes, row_id: str) -> bytes:
    """A row's 16 kHz mono WAV as linear16: 16-bit PCM as it is, 32-bit float rounded half to even and clipped,
    as numpy's round and clip make it."""
    chunks = _chunks(data, row_id)
    if b"fmt " not in chunks or b"data" not in chunks:
        raise ValueError(f"{row_id}: a WAV with no fmt or data chunk")
    fmt, frames = chunks[b"fmt "], chunks[b"data"]
    tag, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == 0xFFFE and len(fmt) >= 26:
        tag = struct.unpack_from("<H", fmt, 24)[0]
    if (channels, rate) == (1, RATE) and (tag, bits) == (1, 16):
        return frames
    if (channels, rate) == (1, RATE) and (tag, bits) == (3, 32):
        x = array.array("f", frames)
        if sys.byteorder == "big":
            x.byteswap()
        out = array.array("h", (max(-32768, min(32767, round(v * 32768.0))) for v in x))
        if sys.byteorder == "big":
            out.byteswap()
        return out.tobytes()
    raise ValueError(f"{row_id}: {channels} channels, {rate} Hz, format {tag} at {bits} bits: "
                     "not 16 kHz mono 16-bit PCM or 32-bit float")


def record(row: dict, nbytes: int) -> dict:
    """What score.py reads of a row whose audio is `nbytes` of linear16."""
    return {"id": row["id"], "cohort": row["cohort"], "duration_ms": nbytes // 2 * 1000 // RATE,
            "silence_spans": row["silence_spans"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import pyarrow.parquet as pq

    out = Path(args.out)
    (out / "parquet").mkdir(parents=True, exist_ok=True)
    (out / "audio").mkdir(exist_ok=True)
    records = []
    for name, sha256 in FILES.items():
        path = out / "parquet" / Path(name).name
        get(BASE + name, path, sha256)
        for row in pq.read_table(path, columns=["id", "audio", "silence_spans", "cohort"]).to_pylist():
            pcm = samples(row["audio"]["bytes"], row["id"])
            (out / "audio" / f"{row['id']}.s16").write_bytes(pcm)
            records.append(record(row, len(pcm)))
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    labels = [s["label"] for r in records for s in r["silence_spans"]]
    print(json.dumps({"rows": len(records), "holds": labels.count("hold"), "eot": labels.count("eot")}))


if __name__ == "__main__":
    main()
