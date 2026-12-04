"""A package with other activation scales in its FP8 runtime file, for
measuring a calibration rule on its own:
SCALES, `r<R>.<role>` to fp16 bits (tools/cuda/rule_maxima.py's
scales.json), in place of the file's own, every other array byte for byte,
every other file a copy of the package's, the manifest sealed again so the
variant's key is its own. Copies, not links: onnx refuses a graph's weights
with a second hard link, the package's own included. It holds the model's
statistics: it stays on the GPU machine.

    python -I tools/cuda/scales_variant.py PACKAGE SCALES OUT
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

pkg, scales_path, out = map(Path, sys.argv[1:4])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))
import numpy as np  # noqa: E402

import runtime  # noqa: E402
import seal  # noqa: E402


def is_scale(name):
    r, _, rest = name.partition(".")
    return rest and len(r) > 1 and r[0] == "r" and r[1:].isdigit()


if out.exists():
    sys.exit(f"{out} exists")
out.mkdir(parents=True)
for f in pkg.iterdir():
    if f.name not in ("runtime.fp8.safetensors", "manifest.json"):
        shutil.copyfile(f, out / f.name)
arrays, meta = runtime.load(pkg / "runtime.fp8.safetensors")
scales = json.loads(scales_path.read_text())
names = {k for k in arrays if is_scale(k)}
if set(scales) != names:
    sys.exit(f"roles differ: {len(set(scales) ^ names)}")
new = {k: np.asarray(v).copy() for k, v in arrays.items()}
for k, bits in scales.items():
    new[k] = np.array(bits, np.uint16).view(np.float16).reshape(())
runtime.save(out / "runtime.fp8.safetensors", new, meta)
got, gmeta = runtime.load(out / "runtime.fp8.safetensors")
assert gmeta == meta and set(got) == set(arrays)
same = [k for k in arrays if not is_scale(k) and got[k].tobytes() == arrays[k].tobytes()]
assert len(same) == len(arrays) - len(names), "an array other than the scales moved"
assert all(int(np.asarray(got[k]).view(np.uint16)) == scales[k] for k in names)
moved = sum(got[k].tobytes() != arrays[k].tobytes() for k in names)
seal.seal(out)
print(f"{len(arrays)} arrays: {len(same)} byte for byte, {len(names)} scales from {scales_path.name}, {moved} of them moved")
print("manifest sha256", hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()[:12])
