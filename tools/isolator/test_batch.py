"""batch.py's schedules: the join-and-leave run never holds more streams than its rows, at 48 kHz's 960-sample ticks
and 16 kHz's 320, without a card.

    python3 -I -m unittest discover -s tools/isolator -p "test_batch.py"
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import batch as B


class Schedules(unittest.TestCase):
    def occupancy(self, tick: int) -> int:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rng = np.random.default_rng(1)
            inputs = []
            for i in range(12):
                f = d / f"in{i}.f32"
                np.zeros(int(rng.integers(5, 70)) * 16000, np.float32).tofile(f)
                inputs.append(f)
            B.schedules(inputs, d / "out", 20261121, tick)
            doc = json.loads((d / "out" / "join-leave.json").read_text())
            spans = []
            for s in doc["streams"]:
                n = Path(s["input"]).stat().st_size // 4
                end = min(s["join"] + -(-n // tick), s["leave"] if s["leave"] is not None else 1 << 60)
                spans.append((s["join"], end + 1))
            return max(sum(1 for a, b in spans if a <= t < b) for t in range(max(b for _, b in spans))), doc["capacity"]

    def test_the_join_and_leave_run_holds_at_most_its_rows_at_either_tick(self):
        for tick in (960, 320):
            most, rows = self.occupancy(tick)
            self.assertLessEqual(most, rows, f"tick {tick}")


class Phases(unittest.TestCase):
    """At 4 frames a step a stream shifted in a batch is held to its item run alone shifted: schedules writes each
    item alone in both phases, and compare reads the run stream's own phase."""

    def test_a_shifted_stream_is_compared_with_its_item_alone_shifted(self):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cuda"))
        import blob

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            f = d / "in0.f32"
            np.zeros(16000, np.float32).tofile(f)
            names = B.schedules([f], d / "sched", 1, 320)
            self.assertIn("alone-0-shifted", names)
            alone = json.loads((d / "sched" / "alone-0-shifted.json").read_text())
            self.assertTrue(alone["streams"][0]["shifted"])
            matched, shifted = np.arange(8, dtype=np.float32), np.arange(8, dtype=np.float32) + 1
            blob.save(d / "alone" / "alone-0" / "s0", {"out": matched}, {"shifted": False})
            blob.save(d / "alone" / "alone-0-shifted" / "s0", {"out": shifted}, {"shifted": True})
            sched = d / "one.json"
            sched.write_text(json.dumps({"capacity": 2, "streams": [{"input": str(f), "join": 0, "leave": None,
                                                                      "item": 0}] * 2}))
            blob.save(d / "run" / "s0", {"out": matched}, {"shifted": False})
            blob.save(d / "run" / "s1", {"out": shifted}, {"shifted": True})
            self.assertTrue(B.compare(d / "alone", d / "run", sched)["pass"])
            blob.save(d / "run" / "s1", {"out": matched}, {"shifted": True})
            self.assertFalse(B.compare(d / "alone", d / "run", sched)["pass"])
