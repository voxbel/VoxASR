"""A directory of raw little-endian arrays the host reads without a numpy
reader: one file per array and index.json naming each array's dtype,
shape and file, plus free-form attributes under "attrs"."""

import json
from pathlib import Path

import numpy as np

DTYPES = {"f16": np.float16, "f32": np.float32, "i32": np.int32, "u8": np.uint8}


def save(d: Path, arrays: dict[str, np.ndarray], attrs: dict | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    index = {"arrays": {}, "attrs": attrs or {}}
    names = {v: k for k, v in DTYPES.items()}
    for key, a in arrays.items():
        a = np.ascontiguousarray(a)
        if a.dtype == np.bool_:
            a = a.astype(np.uint8)
        dtype = names[a.dtype.type]
        (d / f"{key}.bin").write_bytes(a.astype(a.dtype.newbyteorder("<")).tobytes())
        index["arrays"][key] = {"dtype": dtype, "shape": list(a.shape), "file": f"{key}.bin"}
    (d / "index.json").write_text(json.dumps(index, indent=1) + "\n")


def load(d: Path) -> tuple[dict[str, np.ndarray], dict]:
    index = json.loads((d / "index.json").read_text())
    out = {}
    for key, a in index["arrays"].items():
        raw = (d / a["file"]).read_bytes()
        out[key] = np.frombuffer(raw, dtype=np.dtype(DTYPES[a["dtype"]]).newbyteorder("<")).reshape(a["shape"])
    return out, index["attrs"]
