"""A decider's ends of turn scored against eot-bench's labelled silences. Times are integer milliseconds from the
start of a row; speech is a sorted list of (start, end)."""

import bisect
import math
import random
from dataclasses import dataclass, field
from typing import NamedTuple

Interval = tuple[int, int]

# A cut-in this soon after a hold ends lands in the speech that ended it: the hold tripped the decider, and the
# decider's lag put the end after the speaker went on.
RESUMED_MS = 600


class Span(NamedTuple):
    """A labelled silence: "shift", the turn was over; "hold", the speaker went on."""

    start: int
    end: int
    label: str


def labelled(row: dict) -> list[Span]:
    """A row's labelled silences (seconds): `eot` is a shift, `hold` a hold."""
    names = {"eot": "shift", "hold": "hold"}
    spans = []
    for s in row["silence_spans"]:
        if s["label"] not in names:
            raise ValueError(f"silence label {s['label']!r}")
        spans.append(Span(round(s["start"] * 1000), round(s["end"] * 1000), names[s["label"]]))
    return spans


def speech_between(spans: list[Span], duration_ms: int) -> list[Interval]:
    """The speech a row's labelled silences leave: everything else of its audio."""
    out, at = [], 0
    for sp in sorted(spans):
        if sp.start > at:
            out.append((at, sp.start))
        at = max(at, sp.end)
    if duration_ms > at:
        out.append((at, duration_ms))
    return out


def fires(messages: list[dict]) -> list[int]:
    """Where in the audio each `/v2` EndOfTurn decided, in ms: the end of its audio window."""
    return [round(m["audio_window_end"] * 1000) for m in messages
            if m.get("type") == "TurnInfo" and m.get("event") == "EndOfTurn"]


def percentile(values: list[int], p: int) -> int | None:
    """Nearest rank: the smallest value with at least p% of values at or below it."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, (p * len(s) + 99) // 100 - 1)]


@dataclass
class Score:
    holds: int = 0
    false_ends: int = 0
    shifts: int = 0
    hits: int = 0
    misses: int = 0
    latencies: list[int] = field(default_factory=list)
    outside: int = 0  # ends in no span and not in the speaker's speech: past the end of a row's audio
    ends: int = 0
    cut_ins: int = 0  # ends while the speaker speaks
    cut_ins_resumed: int = 0  # of those, in the first RESUMED_MS of speech after a hold
    cut_ins_first: int = 0  # of those, before the row's first span
    speech_ms: int = 0  # the speaker's speech
    shift_ends: int = 0  # every end inside a shift, its first and any after it
    hold_ends: int = 0  # every end inside a hold

    def __add__(self, o: "Score") -> "Score":
        return combine([self, o])

    def summary(self) -> dict:
        return {
            "holds": self.holds,
            "false_ends": self.false_ends,
            "false_end_rate": self.false_ends / self.holds if self.holds else None,
            "shifts": self.shifts,
            "hits": self.hits,
            "misses": self.misses,
            "miss_rate": self.misses / self.shifts if self.shifts else None,
            "latency_p50_ms": percentile(self.latencies, 50),
            "latency_p90_ms": percentile(self.latencies, 90),
            "outside": self.outside,
            "ends": self.ends,
            "cut_ins": self.cut_ins,
            "cut_ins_resumed": self.cut_ins_resumed,
            "cut_ins_first": self.cut_ins_first,
            "cut_in_share": self.cut_ins / self.ends if self.ends else None,
            "cut_ins_per_min": self.cut_ins / (self.speech_ms / 60_000) if self.speech_ms else None,
            "ends_per_shift": self.shift_ends / self.shifts if self.shifts else None,
            "ends_per_hold": self.hold_ends / self.holds if self.holds else None,
        }


def combine(scores: list[Score]) -> Score:
    """Scores added together, in one pass: `+` copies the latencies at every step."""
    out = Score()
    for sc in scores:
        out.holds += sc.holds
        out.false_ends += sc.false_ends
        out.shifts += sc.shifts
        out.hits += sc.hits
        out.misses += sc.misses
        out.latencies.extend(sc.latencies)
        out.outside += sc.outside
        out.ends += sc.ends
        out.cut_ins += sc.cut_ins
        out.cut_ins_resumed += sc.cut_ins_resumed
        out.cut_ins_first += sc.cut_ins_first
        out.speech_ms += sc.speech_ms
        out.shift_ends += sc.shift_ends
        out.hold_ends += sc.hold_ends
    return out


def score(spans: list[Span], decisions: list[int], speech: list[Interval]) -> Score:
    """One row: a hold with an end of turn inside it is a false end; a shift's first end inside it is a hit at
    that latency from the end of speech, and a shift with none is a miss. A span runs from the end of speech up
    to, not including, the next speech. An end while the speaker speaks (`speech`) is a cut-in."""
    out = Score(ends=len(decisions), speech_ms=sum(e - s for s, e in speech))
    inside = [False] * len(decisions)
    ds = sorted(decisions)
    for sp in spans:
        i = bisect.bisect_left(ds, sp.start)
        j = bisect.bisect_left(ds, sp.end)
        for k in range(i, j):
            inside[k] = True
        if sp.label == "hold":
            out.holds += 1
            out.false_ends += int(j > i)
            out.hold_ends += j - i
        elif sp.label == "shift":
            out.shifts += 1
            out.shift_ends += j - i
            if j > i:
                out.hits += 1
                out.latencies.append(ds[i] - sp.start)
            else:
                out.misses += 1
        else:
            raise ValueError(f"span label {sp.label!r}")
    starts = [s for s, _ in speech]
    resumed = sorted(sp.end for sp in spans if sp.label == "hold")
    first = min((sp.start for sp in spans), default=None)
    for d, judged in zip(ds, inside):
        if judged:
            continue
        at = bisect.bisect_right(starts, d) - 1
        if at < 0 or d >= speech[at][1]:
            out.outside += 1
            continue
        out.cut_ins += 1
        if first is None or d < first:
            out.cut_ins_first += 1
        else:
            k = bisect.bisect_right(resumed, d) - 1
            out.cut_ins_resumed += int(k >= 0 and d - resumed[k] < RESUMED_MS)
    return out


BOOTSTRAP_METRICS = ("false_end_rate", "miss_rate", "latency_p50_ms", "latency_p90_ms", "cut_ins_per_min",
                     "cut_in_share")


def bootstrap(rows: list[Score], draws: int = 1000, seed: int = 0) -> dict[str, tuple]:
    """A 95% interval for each summary measure: `draws` resamples of the rows with replacement, each scored as
    one set; the 2.5th and 97.5th percentiles by nearest rank."""
    rng = random.Random(seed)
    values: dict[str, list] = {m: [] for m in BOOTSTRAP_METRICS}
    for _ in range(draws):
        drawn = combine([rows[rng.randrange(len(rows))] for _ in rows]).summary()
        for m in BOOTSTRAP_METRICS:
            if drawn[m] is not None:
                values[m].append(drawn[m])
    return {m: interval(v) for m, v in values.items()}


def interval(values: list) -> tuple:
    """The 2.5th and 97.5th percentiles by nearest rank; (None, None) for no values."""
    v = sorted(values)
    return (v[max(0, math.ceil(0.025 * len(v)) - 1)], v[math.ceil(0.975 * len(v)) - 1]) if v else (None, None)
