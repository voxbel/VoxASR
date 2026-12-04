"""The package's manifest: every file's size and SHA-256 and the
package's own precision, written last. The standard library only, so tools
in any venv can seal a package."""

import hashlib
import json
from pathlib import Path

MODEL = "nvidia/nemotron-speech-streaming-en-0.6b@ebe59e5a817142986528bbbee5dba8db7b38ed50"
LICENCE = "NVIDIA Open Model License"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def precision(meta: dict) -> str:
    """The precision every lookahead runs: fp8 where each has a calibrated
    FP8 encoder, else fp16."""
    return "fp8" if all("encoder_fp8" in look for look in meta["lookaheads"]) else "fp16"


def seal(out: Path) -> None:
    files = {}
    for path in sorted(out.iterdir()):
        if path.name == "manifest.json":
            continue
        # onnx writes external data owner-only; the container's server reads the package as another user.
        path.chmod(0o644)
        files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    meta = json.loads((out / "meta.json").read_text())
    manifest = {"format": 1, "model": MODEL, "licence": LICENCE, "precision": precision(meta), "files": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
