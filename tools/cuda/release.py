"""Fetch NVIDIA's release at the revision the
package was built from, for the release reader's test on a GPU machine
(crates/backend-cuda/tests/gpu/release.rs, VOXASR_RELEASE=DIR).

Each of its four files is checked against the hash Hugging Face's tree API
gives at that revision: the LFS object's SHA-256 for a file in LFS, the git
blob SHA-1 for the rest. A file is fetched to DIR/<name>.part and renamed
into place once its hash checks; a file already in DIR whose hash checks is
kept. Standard library only.

    python3 -I tools/cuda/release.py DIR
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO = "nvidia/nemotron-speech-streaming-en-0.6b"
REVISION = "ebe59e5a817142986528bbbee5dba8db7b38ed50"
FILES = ["config.json", "processor_config.json", "tokenizer.json", "model.safetensors"]
HOST = "https://huggingface.co"


def published() -> dict:
    """Each of FILES' size, and its hash as (algorithm, hex)."""
    with urllib.request.urlopen(f"{HOST}/api/models/{REPO}/tree/{REVISION}", timeout=60) as r:
        tree = {e["path"]: e for e in json.load(r)}
    out = {}
    for name in FILES:
        e = tree.get(name)
        if e is None:
            raise SystemExit(f"{REPO}@{REVISION} has no {name}")
        lfs = e.get("lfs")
        out[name] = (lfs["size"], ("sha256", lfs["oid"])) if lfs else (e["size"], ("blob-sha1", e["oid"]))
    return out


def digest(path: Path, algorithm: str) -> str:
    size = path.stat().st_size
    h = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, (size, (algorithm, want)) in published().items():
        path = out / name
        if path.is_file() and path.stat().st_size == size and digest(path, algorithm) == want:
            print(f"{name}: kept, {algorithm} {want}", flush=True)
            continue
        part = out / f"{name}.part"
        with urllib.request.urlopen(f"{HOST}/{REPO}/resolve/{REVISION}/{name}", timeout=60) as r, part.open("wb") as f:
            while chunk := r.read(1 << 24):
                f.write(chunk)
        got = digest(part, algorithm)
        if part.stat().st_size != size or got != want:
            part.unlink()
            raise SystemExit(f"{name}: {algorithm} {got}, where {REPO}@{REVISION} publishes {want}")
        part.rename(path)
        print(f"{name}: fetched, {size} bytes, {algorithm} {want}", flush=True)


if __name__ == "__main__":
    main()
