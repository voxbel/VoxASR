"""A NumPy reading of the package's greedy graph (tools/export/package.py's
Greedy) from greedy_weights.py's parameters: in float64, or with every
product's operands rounded to TF32 as cuBLASLt's and TensorRT's TF32
products take them. It can follow a given token sequence instead of its
own argmax, to read the logits at a decision another implementation made.

    python -I tools/greedy_ref.py blob --feed GREEDY.npz --out DIR
    python -I tools/greedy_ref.py run --params DIR --feed GREEDY.npz --out OUT.npz [--tf32]
    python -I tools/greedy_ref.py ties --params DIR --feed GREEDY.npz
    python -I tools/greedy_ref.py check --params DIR --feed GREEDY.npz --today TODAY.npz --got GOT.npz
    python -I tools/greedy_ref.py stages --params DIR --feed GREEDY.npz --out STAGES
    python -I tools/greedy_ref.py stages-check --stages STAGES --got DIR

FEED is capture.py's --greedy-feed; `blob` writes it as the host reads it.
TODAY and GOT, an npz or a tools/blob.py directory, hold `tokens`, `g`,
`h`, `c` and `saturated`. `ties` measures how far
TF32's products move a decision's margin from float64's over the feed.
`check` holds GOT to TODAY by the criterion below and exits 1 if a row
breaks it.

The criterion, set from `ties` before any of our kernels ran: every row's
tokens equal today's, or the first decision at which they differ is a near
tie. A decision is a near tie when the float64 reading, following the two
implementations' shared tokens up to it, puts the two chosen tokens' logits
within TIE of each other. The next state is held only where the tokens are
equal: there `g`, `h` and `c` must be within STATE of today's, of the
largest value, and `saturated` equal.

`stages` writes each of cuda/greedy.cu's kernels' inputs at two decisions
(frame 0's first symbol and frame 1's last, frame 0's at 80 ms) as the reading has them, and
what the kernel must give: the transpose, the joint, the decision and the
embedding exactly; each LSTM cell within CELL of the largest value, against
the cell in float64 on the same fp32 inputs. Rows 0 and 1 at the first
decision carry an exact tie between two tokens, where ONNX's ArgMax takes
the first: 256 apart, which one thread of the argmax meets, and 4 apart,
which two threads do. Row 2 there is silent with a non-blank argmax: in a
search a silent row's logits repeat the blank that silenced it, so only
this row shows a kernel emitting where it must not, or embedding its
argmax rather than its token. Row 4 there has every logit NaN, which a
search should never meet, and must give the blank. Row 3 at the last
symbol is still emitting, and saturates: no row of the feed does. `stages-check` holds the host's `greedy-stages` output to it.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blob  # noqa: E402

# Four times what TF32's products moved over greedy-184.npz's 3,680 decisions (`ties`): a top-two
# logit gap by 5.0e-3, the next state by 4.9e-3 of its largest value. The smallest float64 gap there is 4.3e-2.
TIE = 0.02
STATE = 0.02
# fp32 expf and tanhf are within a few ulps of float64's.
CELL = 1e-5
def decisions(frames: int) -> dict[int, tuple[int, int]]:
    """The two decisions `stages` takes, (frame, symbol): at 80 ms a step has one frame."""
    return {0: (0, 0), 1: (min(1, frames - 1), -1)}
TIE_TOKENS = {0: (3, 259), 1: (5, 9)}
SILENT_ROW, SILENT_TOKEN = 2, 11
NAN_ROW = 4
SATURATED_ROW, SATURATED_TOKEN = 3, 13


def tf32(x: np.ndarray) -> np.ndarray:
    """fp32 values rounded to TF32's 10 mantissa bits, to nearest even."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    b = (b + 0xFFF + ((b >> 13) & 1)) & ~np.uint64(0x1FFF)
    return (b & 0xFFFFFFFF).astype(np.uint32).view(np.float32)


class Reading:
    def __init__(self, params: Path, round_tf32: bool):
        p, self.attrs = blob.load(params)
        self.tf32 = round_tf32
        self.p = {k: v.astype(np.float64) for k, v in p.items()}
        self.w = {k: (tf32(v) if round_tf32 else v).astype(np.float64) for k, v in p.items()}

    def mm(self, x: np.ndarray, w: str) -> np.ndarray:
        """x [n, in] times the [out][in] weight `w`, operands as the precision takes them."""
        if self.tf32:
            x = tf32(x.astype(np.float32)).astype(np.float64)
        return x @ self.w[w].T

    def lstm(self, layer: str, x: np.ndarray, h: np.ndarray, c: np.ndarray):
        gates = self.mm(x, f"{layer}_w") + self.mm(h, f"{layer}_r")
        return (*cell(gates, self.p[f"{layer}_b"], c), gates)

    def run(self, enc, g, h, c, force=None, at=None):
        """Greedy search over enc's frames, as the graph does it. Returns the
        graph's outputs and, per row, each decision's logits. `at` maps
        (frame, symbol) to a dict that takes that decision's values."""
        a = self.attrs
        blank, symbols, frames = a["blank"], a["symbols"], a["frames"]
        n = enc.shape[0]
        g, h, c = (np.asarray(v, dtype=np.float64).copy() for v in (g, h, c))
        f = self.mm(np.asarray(enc, dtype=np.float64).transpose(0, 2, 1).reshape(n * frames, -1), "enc_w")
        f = (f + self.p["enc_b"]).reshape(n, frames, -1)
        tokens = np.full((n, frames, symbols), blank, dtype=np.int32)
        saturated = np.zeros(n, dtype=bool)
        logits = np.zeros((n, frames, symbols, a["vocab"]))
        for t in range(frames):
            active = np.ones(n, dtype=bool)
            for s in range(symbols):
                pp = self.mm(g, "pred_w") + self.p["pred_b"]
                z = np.maximum(f[:, t] + pp, 0)
                lg = self.mm(z, "out_w") + self.p["out_b"]
                logits[:, t, s] = lg
                y = lg.argmax(1) if force is None else force[:, t, s].astype(np.int64)
                emit = active & (y != blank)
                y = np.where(emit, y, blank)
                x = self.p["embed"][y]
                h1, c1, gates1 = self.lstm("lstm1", x, h[:, 0], c[:, 0])
                h2, c2, gates2 = self.lstm("lstm2", h1, h[:, 1], c[:, 1])
                if at is not None and (t, s) in at:
                    at[t, s].update(f=f[:, t].copy(), p=pp, logits=lg, active=active.copy(), emit=emit,
                                    gates1=gates1, h1=h[:, 0].copy(), c1=c[:, 0].copy(), h_new1=h1,
                                    gates2=gates2, h2=h[:, 1].copy(), c2=c[:, 1].copy(), h_new2=h2, g=g.copy())
                e = emit[:, None]
                g = np.where(e, h2, g)
                h = np.where(e[:, None], np.stack([h1, h2], 1), h)
                c = np.where(e[:, None], np.stack([c1, c2], 1), c)
                tokens[:, t, s] = y
                active = emit
            saturated |= active
        return {"tokens": tokens, "g": g, "h": h, "c": c, "saturated": saturated}, logits


def cell(gates: np.ndarray, b: np.ndarray, c: np.ndarray):
    """An LSTM cell from its gates short of their bias, in ONNX's order i, o, f, c."""
    i, o, f, cc = np.split(gates + b, 4, axis=1)
    sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    c = sig(f) * c + sig(i) * np.tanh(cc)
    return sig(o) * np.tanh(c), c


def feed(path: Path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in ("enc", "g", "h", "c")}


def outputs(path: Path) -> dict:
    if path.is_dir():
        return blob.load(path)[0]
    d = np.load(path)
    return {k: d[k] for k in d.files}


def first_difference(a: np.ndarray, b: np.ndarray):
    """The first (frame, symbol) at which two rows' tokens differ, or None."""
    diff = np.argwhere(a != b)
    return tuple(diff[0]) if len(diff) else None


def ties(params: Path, feed_path: Path) -> None:
    x = feed(feed_path)
    exact, lg64 = Reading(params, False).run(**x)
    _, lg32 = Reading(params, True).run(**x, force=exact["tokens"])
    top = np.argsort(lg64, axis=-1)[..., -2:]
    a, b = top[..., 1], top[..., 0]
    gap64 = np.take_along_axis(lg64, a[..., None], -1)[..., 0] - np.take_along_axis(lg64, b[..., None], -1)[..., 0]
    gap32 = np.take_along_axis(lg32, a[..., None], -1)[..., 0] - np.take_along_axis(lg32, b[..., None], -1)[..., 0]
    moved = np.abs(gap32 - gap64)
    print(f"{gap64.size} decisions; TF32 moves the top two logits' gap by at most {moved.max():.3e}, "
          f"p99.9 {np.quantile(moved, 0.999):.3e}; the smallest float64 gap is {gap64.min():.3e}; "
          f"the largest |logit| {np.abs(lg64).max():.3f}")
    state = max(np.abs(Reading(params, True).run(**x)[0][k] - exact[k]).max() / np.abs(exact[k]).max()
                for k in ("g", "h", "c"))
    print(f"TF32's next state against float64's: largest error {state:.3e} of the largest value")


def check(params: Path, feed_path: Path, today_path: Path, got_path: Path) -> None:
    if TIE is None or STATE is None:
        raise SystemExit("TIE and STATE are not set: run `ties` and commit them first")
    x = feed(feed_path)
    today, got = outputs(today_path), outputs(got_path)
    reading = Reading(params, False)
    bad, ties_seen, equal_rows = [], [], []
    for r in range(x["enc"].shape[0]):
        d = first_difference(got["tokens"][r], today["tokens"][r])
        if d is None:
            equal_rows.append(r)
            continue
        t, s = d
        _, lg = reading.run(**{k: v[r:r + 1] for k, v in x.items()}, force=today["tokens"][r:r + 1])
        a, b = int(today["tokens"][r, t, s]), int(got["tokens"][r, t, s])
        gap = abs(lg[0, t, s, a] - lg[0, t, s, b])
        (ties_seen if gap <= TIE else bad).append((r, t, s, a, b, gap))
    rows = np.array(equal_rows, dtype=np.int64)
    for k in ("g", "h", "c") if len(rows) else ():
        err = np.abs(got[k][rows].astype(np.float64) - today[k][rows]).max() / np.abs(today[k][rows]).max()
        print(f"{k} in the {len(rows)} rows with equal tokens: largest error {err:.3e} of the largest")
        if err > STATE:
            bad.append((k, err))
    if not np.array_equal(got["saturated"][rows], today["saturated"][rows]):
        bad.append(("saturated",))
    print(f"{len(equal_rows)} of {x['enc'].shape[0]} rows' tokens equal today's; near ties: {ties_seen}")
    print(f"criterion (TIE {TIE}, STATE {STATE}): {'broken: ' + str(bad) if bad else 'held'}")
    sys.exit(1 if bad else 0)


def stages(params: Path, feed_path: Path, out: Path) -> None:
    x = feed(feed_path)
    r = Reading(params, False)
    symbols = r.attrs["symbols"]
    chosen = decisions(x["enc"].shape[2])
    at = {(t, s % symbols): {} for t, s in chosen.values()}
    r.run(**x, at=at)
    f32 = lambda v: np.asarray(v, dtype=np.float32)  # noqa: E731
    arrays = {k: f32(v) for k, v in x.items()}
    arrays["enc_frames.out"] = np.ascontiguousarray(f32(x["enc"]).transpose(2, 0, 1))
    enc16 = np.ascontiguousarray(x["enc"].astype(np.float16).transpose(0, 2, 1))
    arrays["enc_frames16.in"] = enc16
    arrays["enc_frames16.out"] = np.ascontiguousarray(enc16.astype(np.float32).transpose(1, 0, 2))
    a0 = at[chosen[0]]
    arrays["joint.f"], arrays["joint.p"] = f32(a0["f"]), f32(a0["p"])
    arrays["joint.z"] = np.maximum(arrays["joint.f"] + arrays["joint.p"], np.float32(0))
    attrs = {}
    for d, (t, s) in chosen.items():
        v = at[t, s % symbols]
        logits, active = f32(v["logits"]).copy(), v["active"].astype(np.uint8)
        if d == 0:
            for row, pair in TIE_TOKENS.items():
                logits[row, list(pair)] = logits[row].max() + 1
                active[row] = 1
            logits[SILENT_ROW, SILENT_TOKEN] = logits[SILENT_ROW].max() + 1
            active[SILENT_ROW] = 0
            logits[NAN_ROW] = np.nan
            active[NAN_ROW] = 1
        else:
            logits[SATURATED_ROW, SATURATED_TOKEN] = logits[SATURATED_ROW].max() + 1
            active[SATURATED_ROW] = 1
        nan = np.isnan(logits).all(1)
        y = np.where(nan, r.attrs["blank"], np.where(nan[:, None], 0, logits).argmax(1))
        emit = active.astype(bool) & (y != r.attrs["blank"])
        tok = np.where(emit, y, r.attrs["blank"]).astype(np.int32)
        arrays.update({f"decide{d}.logits": logits, f"decide{d}.active": active, f"decide{d}.token": tok,
                       f"decide{d}.emitted": emit.astype(np.uint8),
                       f"decide{d}.saturated": (emit & (s % symbols == symbols - 1)).astype(np.uint8),
                       f"decide{d}.x": f32(r.p["embed"][tok])})
        attrs[f"decide{d}"] = {"t": t, "s": s % symbols}
    for layer in (1, 2):
        gates, h, c = f32(a0[f"gates{layer}"]), f32(a0[f"h{layer}"]), f32(a0[f"c{layer}"])
        emit = a0["emit"]
        hn, cn = cell(gates.astype(np.float64), r.p[f"lstm{layer}_b"], c.astype(np.float64))
        e = emit[:, None]
        arrays.update({f"cell{layer}.gates": gates, f"cell{layer}.emitted": emit.astype(np.uint8),
                       f"cell{layer}.h": h, f"cell{layer}.c": c, f"cell{layer}.g": f32(a0["g"]),
                       f"cell{layer}.h_new": f32(hn), f"cell{layer}.h_out": f32(np.where(e, hn, h)),
                       f"cell{layer}.c_out": f32(np.where(e, cn, c)),
                       f"cell{layer}.g_out": f32(np.where(e, hn, a0["g"]) if layer == 2 else a0["g"])})
    blob.save(out, arrays, attrs)
    print(f"{out}: decisions {chosen}; rows emitting at the first: {int(a0['emit'].sum())} of {len(a0['emit'])}")


def stages_check(stages_dir: Path, got_dir: Path) -> None:
    want, _ = blob.load(stages_dir)
    got, _ = blob.load(got_dir)
    bad = []
    exact = ["enc_frames.out", "enc_frames16.out", "joint.z"] + [f"decide{d}.{k}" for d in decisions(1)
                                             for k in ("token", "emitted", "active", "saturated", "x")]
    for k in exact:
        w = want["decide" + k[6:7] + ".emitted"] if k.endswith(".active") else want[k]
        ok = np.array_equal(got[k], w)
        print(f"{k}: {'equal' if ok else 'NOT equal, ' + str(int((got[k] != w).sum())) + ' elements differ'}")
        bad += [] if ok else [k]
    for layer in (1, 2):
        for k in ("h_new", "h_out", "c_out", "g_out"):
            key = f"cell{layer}.{k}"
            err = np.abs(got[key].astype(np.float64) - want[key]).max() / np.abs(want[key]).max()
            print(f"{key}: largest error {err:.3e} of the largest")
            bad += [key] if err > CELL else []
    print(f"each kernel against the reading: {'failed: ' + ', '.join(bad) if bad else 'held'}")
    sys.exit(1 if bad else 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("blob")
    b.add_argument("--feed", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    st = sub.add_parser("stages")
    st.add_argument("--params", type=Path, required=True)
    st.add_argument("--feed", type=Path, required=True)
    st.add_argument("--out", type=Path, required=True)
    sc = sub.add_parser("stages-check")
    sc.add_argument("--stages", type=Path, required=True)
    sc.add_argument("--got", type=Path, required=True)
    for name in ("run", "ties", "check"):
        c = sub.add_parser(name)
        c.add_argument("--params", type=Path, required=True)
        c.add_argument("--feed", type=Path, required=True)
        if name == "run":
            c.add_argument("--out", type=Path, required=True)
            c.add_argument("--tf32", action="store_true")
        if name == "check":
            c.add_argument("--today", type=Path, required=True)
            c.add_argument("--got", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "stages":
        stages(a.params, a.feed, a.out)
    elif a.cmd == "stages-check":
        stages_check(a.stages, a.got)
    elif a.cmd == "blob":
        blob.save(a.out, {k: v.astype(np.float32) for k, v in feed(a.feed).items()})
    elif a.cmd == "run":
        out, _ = Reading(a.params, a.tf32).run(**feed(a.feed))
        np.savez(a.out, **out)
    elif a.cmd == "ties":
        ties(a.params, a.feed)
    else:
        check(a.params, a.feed, a.today, a.got)


if __name__ == "__main__":
    main()
