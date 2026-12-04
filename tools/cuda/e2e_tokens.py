"""Our whole step (our encoder's output, then our greedy search; the host's
encoder-run with greedy search) against the reference step (the FP8
encoder's output on ONNX Runtime's CPU provider, encoder_refs.py's, then
the package's greedy graph on it, tools/greedy_today.py) on capture.py's
feed: each row's tokens, and for a row whose tokens differ, the logit
margin at the first differing decision, read by tools/greedy_ref.py in
float64 on each side's encoder output along the shared tokens before it.
No pass mark: it shows whether the encoder's distance reaches the
transcripts.

    python -I tools/e2e_tokens.py feed --greedy GREEDY.npz --ref-enc RUN/layers/encoder --out REF_FEED.npz
    python -I tools/e2e_tokens.py compare --params DIR --greedy GREEDY.npz --ours ENCODER_OUT \\
        --ref-enc RUN/layers/encoder --today TODAY.npz
    python -I tools/e2e_tokens.py rows A.npz B.npz

`rows` counts the rows whose tokens differ between two greedy_today.py
outputs: the greedy graph on two encoders' outputs, the FP8 encoder's
own spread beside ours.

GREEDY is capture.py's --greedy-feed (the state each row enters with);
RUN/layers/encoder is encoder_refs.py's, the encoder's `outputs`; `feed`
makes greedy_today.py's feed from it, and TODAY is greedy_today.py's
output on that feed.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402
from greedy_ref import Reading, first_difference, outputs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("feed")
    f.add_argument("--greedy", type=Path, required=True)
    f.add_argument("--ref-enc", type=Path, required=True, help="encoder_refs.py's RUN/layers/encoder")
    f.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--params", type=Path, required=True)
    c.add_argument("--greedy", type=Path, required=True)
    c.add_argument("--ours", type=Path, required=True)
    c.add_argument("--ref-enc", type=Path, required=True, help="encoder_refs.py's RUN/layers/encoder")
    c.add_argument("--today", type=Path, required=True)
    r = sub.add_parser("rows")
    r.add_argument("a", type=Path)
    r.add_argument("b", type=Path)
    a = ap.parse_args()
    if a.cmd == "rows":
        ta, tb = np.load(a.a)["tokens"], np.load(a.b)["tokens"]
        differ = int((ta != tb).any(axis=(1, 2)).sum())
        print(f"{differ} of {ta.shape[0]} rows' tokens differ between {a.a.name} and {a.b.name}")
        return
    g = np.load(a.greedy)
    ref_enc = blob.load(a.ref_enc)[0]["outputs"].astype(np.float32)
    if a.cmd == "feed":
        np.savez(a.out, enc=ref_enc, g=g["g"], h=g["h"], c=g["c"])
        return
    enc_out, attrs = blob.load(a.ours)
    our_enc = enc_out[f"out{int(attrs['layers']) - 1}"].astype(np.float32).transpose(0, 2, 1)
    ours = outputs(a.ours / "greedy")
    today = outputs(a.today)
    reading = Reading(a.params, False)
    state = {k: g[k] for k in ("g", "h", "c")}
    blank = reading.attrs["blank"]
    rows = our_enc.shape[0]
    same, lines = 0, []
    for r in range(rows):
        d = first_difference(ours["tokens"][r], today["tokens"][r])
        if d is None:
            same += 1
            continue
        t, s = d
        o, w = int(ours["tokens"][r, t, s]), int(today["tokens"][r, t, s])
        one = {k: v[r:r + 1] for k, v in state.items()}
        _, lo = reading.run(our_enc[r:r + 1], **one, force=ours["tokens"][r:r + 1])
        _, lt = reading.run(ref_enc[r:r + 1], **one, force=today["tokens"][r:r + 1])
        emitted = lambda x: (x != blank).sum()  # noqa: E731
        lines.append(f"row {r}: first difference at frame {t}, symbol {s}: ours {o}, the reference's {w}; margin for ours on our "
                     f"encoder {lo[0, t, s, o] - lo[0, t, s, w]:.3f}, for the reference's on its own {lt[0, t, s, w] - lt[0, t, s, o]:.3f}; "
                     f"tokens emitted ours {emitted(ours['tokens'][r])}, the reference's {emitted(today['tokens'][r])}")
    print(f"{same} of {rows} rows' tokens equal the reference step's; "
          f"emitted tokens ours {int((ours['tokens'] != blank).sum())}, the reference's {int((today['tokens'] != blank).sum())}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
