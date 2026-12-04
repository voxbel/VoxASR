"""Paired bootstrap of a WER difference between two systems on one set,
one cell at a time.

    python3 -I tools/wer/bootstrap.py MANIFEST SET A.jsonl B.jsonl [--resamples 2000] [--seed 1] [--chars]

MANIFEST: prepare.py's manifest.jsonl (id, set, text). A and B: transcripts as
voxasr-wer stream writes them (id, finals) or nemo.py does (id, text).
Prints WER(A) - WER(B) in points over SET, its 95% interval, and the share of
resamples above --margin (default 0.3).

Method: normalise as wer::normalise does; per utterance, the fewest word
edits against the reference for A and for B (with --chars, character edits
over the normalised text with spaces dropped, as wer's CER); resample utterances with
replacement, the same draw for A and B (paired); each resample's difference
is the sum of A's edits minus B's over the sum of reference words, times 100.
The interval is the 2.5th and 97.5th percentiles. Only utterance sampling is
in it, not calibration or run-to-run variation.
"""

import argparse
import json
import random
import unicodedata


def norm(text):
    t = unicodedata.normalize("NFC", text).lower().replace("‘", "'").replace("’", "'")
    t = "".join(c if (c.isalnum() or unicodedata.category(c).startswith("M") or c == "'") else " " for c in t)
    return [w.strip("'") for w in t.split() if w.strip("'")]


def chars(words):
    return [c for w in words for c in w]


def dist(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def hyps(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            h = json.loads(line)
            out[h["id"]] = " ".join(f for f in h["finals"] if f.strip()) if h.get("finals") is not None else (h.get("text") or "")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("set")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--chars", action="store_true", help="CER: characters of the normalised text, spaces dropped")
    args = ap.parse_args()
    unit = (lambda t: chars(norm(t))) if args.chars else norm
    refs = {u["id"]: unit(u["text"]) for u in map(json.loads, open(args.manifest, encoding="utf-8")) if u["set"] == args.set}
    a, b = hyps(args.a), hyps(args.b)
    missing = [i for i in refs if i not in a or i not in b]
    if missing:
        raise SystemExit(f"{len(missing)} utterances missing, e.g. {missing[:3]}")
    rows = [(dist(r, unit(a[i])) - dist(r, unit(b[i])), len(r)) for i, r in refs.items()]
    point = 100 * sum(d for d, _ in rows) / sum(w for _, w in rows)
    rng = random.Random(args.seed)
    n = len(rows)
    boots = []
    for _ in range(args.resamples):
        s = [rows[rng.randrange(n)] for _ in range(n)]
        boots.append(100 * sum(d for d, _ in s) / sum(w for _, w in s))
    boots.sort()
    lo, hi = boots[int(0.025 * args.resamples) - 1], boots[int(0.975 * args.resamples) - 1]
    above = sum(x > args.margin for x in boots) / args.resamples
    print(json.dumps({"set": args.set, "utterances": n, "difference": round(point, 3),
                      "ci95": [round(lo, 3), round(hi, 3)], f"share_above_{args.margin}": round(above, 3)}))


if __name__ == "__main__":
    main()
