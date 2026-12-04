"""eot-bench's rows through `/v2` scored: each row's EndOfTurns
against its labelled silences, the measures over every row, and a 95% interval for each from draws of the rows.

    python score.py --dir <fetch.py's output> --streams <stream.py's output>
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import turn  # noqa: E402

DRAWS = 1000
SEED = 20261115


def scores(rows: list[dict], streams: list[dict]) -> list[turn.Score]:
    """Each row scored by its own stream's ends, in the rows' order. Every row has exactly one stream and every
    stream a row: a row left out would read as one with no ends, and a failed stream as one with none either."""
    by_id: dict[str, dict] = {}
    for s in streams:
        if "error" in s:
            raise ValueError(f"{s['id']}: the stream failed: {s['error']}")
        if s["id"] in by_id:
            raise ValueError(f"{s['id']}: streamed twice")
        by_id[s["id"]] = s
    extra = sorted(set(by_id) - {r["id"] for r in rows})
    if extra:
        raise ValueError(f"streams of no row: {', '.join(extra[:5])}")
    missing = [r["id"] for r in rows if r["id"] not in by_id]
    if missing:
        raise ValueError(f"rows not streamed: {', '.join(missing[:5])}")
    out = []
    for r in rows:
        spans = turn.labelled(r)
        ends = turn.fires(by_id[r["id"]]["messages"])
        out.append(turn.score(spans, ends, turn.speech_between(spans, r["duration_ms"])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="fetch.py's output")
    ap.add_argument("--streams", required=True, help="stream.py's output")
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(Path(args.dir) / "rows.jsonl")]
    streams = [json.loads(line) for line in open(args.streams)]
    per = scores(rows, streams)
    summary = turn.combine(per).summary()
    print(json.dumps({"rows": len(per), **summary, "ci95": turn.bootstrap(per, args.draws, args.seed)}))


if __name__ == "__main__":
    main()
