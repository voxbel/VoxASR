"""eot-bench's labelled silences as items at fixed decision points, and their scores without a threshold.

An item is a labelled silence of at least d ms (d = 0, 200 or 500), decided d ms after its speech ends. It hears
its turn: from the first speech after the row's previous shift, or the row's start, to the decision point.

    python -I tools/eot/auc.py items --dir <fetch.py's output> --out items.jsonl
    cargo run --release -p voxasr-turn --features gpu --example eot_items -- \\
        --dir <fetch.py's output> --items items.jsonl --out probs.jsonl
    python -I tools/eot/auc.py score --items items.jsonl --probs probs.jsonl

`items` writes one JSON object a line: `id`, `row`, `d_ms`, `label` ("shift" or "hold"), `start_ms` (the turn's
start) and `at_ms` (the decision point). The example (crates/turn/examples/eot_items.rs) writes one a line for each
item: `id`, `smart_turn` (Smart Turn's probability of a shift) and `silero` (Silero's probability for each whole
frame before the decision point, at most the last 5 s of them, oldest first).

`score` reports, at each point: the items, shifts and holds; the AUC of shifts against holds, ties counted half,
with a 95% interval from draws of the rows, for Smart Turn, the time since the turn's start (a longer turn scoring
as a shift; under 0.5, shorter turns are the shifts), and a logistic
regression on Silero's mean probability over the last 0.5 s and 5 s, fitted on other rows (folds by row); and
Smart Turn's balanced accuracy at a threshold chosen on other rows, beside its balanced accuracy at 0.7.
"""

import argparse
import bisect
import json
import math
import random
import sys
from pathlib import Path
from typing import Callable, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import turn  # noqa: E402

POINTS_MS = (0, 200, 500)
DRAWS = 1000
SEED = 20261207
FOLDS = 5
DEFAULT_THRESHOLD = 0.7
# Silero's frames: 512 samples at 16 kHz.
FRAME_MS = 32
SHORT_FRAMES = 500 // FRAME_MS
LONG_FRAMES = 5000 // FRAME_MS
RIDGE = 1e-3


class Item(NamedTuple):
    id: str
    row: str
    d: int
    label: str
    start_ms: int
    at_ms: int


def items(row: str, spans: list[turn.Span], duration_ms: int, d: int) -> list[Item]:
    """A row's items at d ms: each labelled silence at least d ms long, at its start plus d, hearing from its turn's
    start. A silence whose turn has no speech before it gives none."""
    speech = [s for s, _ in turn.speech_between(spans, duration_ms)]
    out, after = [], 0
    for k, sp in enumerate(sorted(spans)):
        i = bisect.bisect_left(speech, after)
        if sp.end - sp.start >= d and i < len(speech) and speech[i] < sp.start:
            out.append(Item(f"{row}/{d}/{k}", row, d, sp.label, speech[i], sp.start + d))
        if sp.label == "shift":
            after = sp.end
    return out


def auc(pos: list[float], neg: list[float]) -> float | None:
    """The share of (shift, hold) pairs the shift scores higher in, a tie counted half; None without both."""
    if not pos or not neg:
        return None
    ns = sorted(neg)
    wins = 0.0
    for p in pos:
        lo = bisect.bisect_left(ns, p)
        hi = bisect.bisect_right(ns, p)
        wins += lo + 0.5 * (hi - lo)
    return wins / (len(pos) * len(neg))


def auc_of(scored: list[tuple[str, bool, float]]) -> float | None:
    return auc([s for _, y, s in scored if y], [s for _, y, s in scored if not y])


def auc_interval(scored: list[tuple[str, bool, float]], draws: int = DRAWS, seed: int = SEED) -> tuple:
    """A 95% interval for the AUC of (row, is a shift, score) items: `draws` resamples of the rows with replacement,
    each row with all its items; the 2.5th and 97.5th percentiles by nearest rank, as turn.bootstrap's."""
    by_row: dict[str, list] = {}
    for x in scored:
        by_row.setdefault(x[0], []).append(x)
    rows = [by_row[r] for r in sorted(by_row)]
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        drawn = [x for _ in rows for x in rows[rng.randrange(len(rows))]]
        a = auc_of(drawn)
        if a is not None:
            values.append(a)
    return turn.interval(values)


def folds(rows: list[str], k: int, seed: int) -> dict[str, int]:
    """Each row's fold, 0 to k - 1: the rows in sorted order, shuffled by `seed`, dealt round."""
    order = sorted(set(rows))
    random.Random(seed).shuffle(order)
    return {r: n % k for n, r in enumerate(order)}


def held_out(items: list, row: Callable, k: int, seed: int, train: Callable, apply: Callable) -> list:
    """Each item scored by `apply(model, item)`, `model` being `train` on the items of the other folds' rows: folds
    keep a row's items together. The scores in the items' order."""
    fold = folds([row(i) for i in items], k, seed)
    out = [None] * len(items)
    for f in range(k):
        test = [n for n, i in enumerate(items) if fold[row(i)] == f]
        if not test:
            continue
        model = train([i for i in items if fold[row(i)] != f])
        for n in test:
            out[n] = apply(model, items[n])
    return out


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """x with a x = b, by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c and m[c][c]:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def predict(w: list[float], x: list[float]) -> float:
    z = w[0] + sum(a * b for a, b in zip(w[1:], x))
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def fit(xs: list[list[float]], ys: list[bool], ridge: float = RIDGE, steps: int = 50) -> list[float]:
    """Logistic regression by Newton's method: the bias, then a weight a feature; `ridge` times the weights' squared
    sum penalised, not the bias's."""
    n = len(xs[0]) + 1
    w = [0.0] * n
    for _ in range(steps):
        g = [0.0] * n
        h = [[0.0] * n for _ in range(n)]
        for x, y in zip(xs, ys):
            v = [1.0, *x]
            p = predict(w, x)
            for i in range(n):
                g[i] += (p - y) * v[i]
                for j in range(n):
                    h[i][j] += p * (1 - p) * v[i] * v[j]
        for i in range(1, n):
            g[i] += 2 * ridge * w[i]
            h[i][i] += 2 * ridge
        step = solve(h, g)
        w = [a - b for a, b in zip(w, step)]
        if max(abs(s) for s in step) < 1e-10:
            break
    return w


def silero_features(frames: list[float]) -> list[float]:
    """The mean probability over the last 0.5 s of frames and the last 5 s: as many as there are, 0 with none."""
    def mean(v):
        return sum(v) / len(v) if v else 0.0

    return [mean(frames[-SHORT_FRAMES:]), mean(frames[-LONG_FRAMES:])]


def balanced_accuracy(scores: list[float], labels: list[bool], threshold: float) -> float | None:
    """The mean of the shifts' and the holds' recall, a shift being a score at or over `threshold`."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    return (sum(s >= threshold for s in pos) / len(pos) + sum(s < threshold for s in neg) / len(neg)) / 2


def best_threshold(scores: list[float], labels: list[bool]) -> float:
    """The lowest score that, as the threshold, gives the most balanced accuracy."""
    best, at = -1.0, None
    for t in sorted(set(scores)):
        ba = balanced_accuracy(scores, labels, t)
        if ba is not None and ba > best:
            best, at = ba, t
    return at


def point(its: list[Item], probs: dict[str, dict], draws: int, seed: int, k: int) -> dict:
    """One decision point's report."""
    shift = [i.label == "shift" for i in its]

    def scored(scores):
        return {"auc": auc_of(list(zip((i.row for i in its), shift, scores))),
                "ci95": list(auc_interval(list(zip((i.row for i in its), shift, scores)), draws, seed))}

    st = [probs[i.id]["smart_turn"] for i in its]
    feats = {i.id: silero_features(probs[i.id]["silero"]) for i in its}
    lr = held_out(its, row=lambda i: i.row, k=k, seed=seed,
                  train=lambda tr: fit([feats[i.id] for i in tr], [i.label == "shift" for i in tr]),
                  apply=lambda w, i: predict(w, feats[i.id]))
    chosen = []

    def train_threshold(tr):
        t = best_threshold([probs[i.id]["smart_turn"] for i in tr], [i.label == "shift" for i in tr])
        chosen.append(t)
        return t

    calls = held_out(its, row=lambda i: i.row, k=k, seed=seed, train=train_threshold,
                     apply=lambda t, i: probs[i.id]["smart_turn"] >= t)
    held = (sum(c and y for c, y in zip(calls, shift)) / max(1, sum(shift)),
            sum(not c and not y for c, y in zip(calls, shift)) / max(1, len(shift) - sum(shift)))
    return {
        "d_ms": its[0].d if its else None,
        "items": len(its),
        "shifts": sum(shift),
        "holds": len(its) - sum(shift),
        "smart_turn": scored(st),
        "since_start": scored([i.at_ms - i.start_ms for i in its]),
        "silero": scored(lr),
        "calibration": {
            "thresholds": chosen,
            "held_out_balanced_accuracy": sum(held) / 2,
            "balanced_accuracy_at_0_7": balanced_accuracy(st, shift, DEFAULT_THRESHOLD),
        },
    }


def read_items(path: str) -> list[Item]:
    out = []
    with open(path) as f:
        lines = f.readlines()
    for line in lines:
        o = json.loads(line)
        out.append(Item(o["id"], o["row"], o["d_ms"], o["label"], o["start_ms"], o["at_ms"]))
    return out


def read_probs(path: str, its: list[Item]) -> dict[str, dict]:
    """The example's output by item; every item has exactly one line and every line an item."""
    probs: dict[str, dict] = {}
    with open(path) as f:
        lines = f.readlines()
    for line in lines:
        o = json.loads(line)
        if o["id"] in probs:
            raise ValueError(f"{o['id']}: twice")
        probs[o["id"]] = o
    ids = {i.id for i in its}
    extra = sorted(set(probs) - ids)
    if extra:
        raise ValueError(f"probabilities of no item: {', '.join(extra[:5])}")
    missing = [i.id for i in its if i.id not in probs]
    if missing:
        raise ValueError(f"items with no probability: {', '.join(missing[:5])}")
    return probs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("items", help="write the items")
    a.add_argument("--dir", required=True, help="fetch.py's output")
    a.add_argument("--out", required=True)
    s = sub.add_parser("score", help="score the example's output")
    s.add_argument("--items", required=True)
    s.add_argument("--probs", required=True, help="the example's output")
    s.add_argument("--draws", type=int, default=DRAWS)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--folds", type=int, default=FOLDS)
    args = ap.parse_args()
    if args.cmd == "items":
        with open(Path(args.dir) / "rows.jsonl") as f:
            rows = [json.loads(line) for line in f]
        with open(args.out, "w") as f:
            for r in rows:
                for d in POINTS_MS:
                    for i in items(r["id"], turn.labelled(r), r["duration_ms"], d):
                        f.write(json.dumps({"id": i.id, "row": i.row, "d_ms": i.d, "label": i.label,
                                            "start_ms": i.start_ms, "at_ms": i.at_ms}) + "\n")
        return
    its = read_items(args.items)
    probs = read_probs(args.probs, its)
    points = [point([i for i in its if i.d == d], probs, args.draws, args.seed, args.folds)
              for d in sorted({i.d for i in its})]
    print(json.dumps({"points": points}))


if __name__ == "__main__":
    main()
