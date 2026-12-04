"""A references directory at ROWS rows: every array whose first dimension
is the references' row count (`x`'s in a layer's, `enc`'s in a greedy
feed, `audio`'s in pre_refs.py's) is cut to its first ROWS rows, or, for
more rows than it has, its rows repeated in order; the others are kept.
Rows are independent and the quantisers' scales are constants, so each cut
row's references are still exact. Repeated rows are for timing only: their
references are their originals'.

    python -I tools/cuda/slice_refs.py REFS OUT ROWS
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402

src, dst, rows = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
arrays, attrs = blob.load(src)
by = next(k for k in ("x", "enc", "audio") if k in arrays)
n = arrays[by].shape[0]
if rows < 1:
    raise SystemExit("ROWS must be at least 1")
# A parameter with as many rows as the references would be cut with them.
clash = [k for k, a in arrays.items() if k.endswith((".weight", ".bias")) and a.ndim and a.shape[0] == n]
if clash:
    raise SystemExit(f"{clash} have {n} rows, as {by} does: which arrays are per-row is ambiguous")
pick = np.arange(rows) % n
cut = {k: a[pick] if a.ndim and a.shape[0] == n else a for k, a in arrays.items()}
how = f"the first {rows} of {src}'s {n}" if rows <= n else f"{src}'s {n} rows repeated to {rows}, for timing only"
blob.save(dst, cut, {**attrs, "rows": how})
print(f"wrote {dst}: {sorted(k for k, a in arrays.items() if a.ndim and a.shape[0] == n)} at {rows} rows ({how})")
