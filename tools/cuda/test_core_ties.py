"""core_ties.py's constructed rows, read back independently of it: each
constructed ac and bd an exact sum on or next to an fp16 midpoint, each big
row's largest score past 100, every other row as it was.

    python3 -B -I -m unittest discover -s tools/cuda -p "test_core_*.py"
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core_ref  # noqa: E402
import core_ties  # noqa: E402

ROWS, FRAMES, D = 24, 20, 1024
FP8 = {"q_u": 0.08, "q_v": 0.087, "k": 0.261, "v": 0.178, "p": 1.0732, "ac": 1.536, "prob": 0.0195, "ctx": 0.1207}


def refs(seed: int = 3):
    rng = np.random.default_rng(seed)
    mask = np.zeros((ROWS, 1, FRAMES), np.uint8)
    mask[0, 0, :FRAMES - 3] = 1  # three keys: too few to construct on
    mask[5, 0, :4] = 1
    r = {
        "ref8_q": rng.normal(0, 2, (ROWS, 1, D)).astype(np.float16),
        "ref8_k": rng.normal(0, 2, (ROWS, FRAMES, D)).astype(np.float16),
        "ref8_v": rng.normal(0, 1, (ROWS, FRAMES, D)).astype(np.float16),
        "ref8_pos": rng.normal(0, 1, (1, 2 * FRAMES - 1, D)).astype(np.float16),
        "mask": mask,
    }
    p = {"bias_u": rng.normal(0, 0.5, (8, 128)).astype(np.float32),
         "bias_v": rng.normal(0, 0.5, (8, 128)).astype(np.float32)}
    return r, p


def attrs(scales):
    return {"scales": scales, "div": 11.3125, "fill": -10000.0, "fill_after": 0.0}


def midpoint_ulps(x: float) -> float:
    a = np.float16(x)
    lo, hi = np.nextafter(a, np.float16(-np.inf)), np.nextafter(a, np.float16(np.inf))
    m = min(((float(a) + float(lo)) / 2, (float(a) + float(hi)) / 2), key=lambda m: abs(x - m))
    return abs(x - m) / float(np.spacing(np.float32(abs(m))))


def unmasked(r, row):
    return np.nonzero(~r["mask"][row, 0].astype(bool))[0]


class Fp16Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r, cls.p = refs()
        cls.a = attrs({"ctx": 0.1207})
        cls.out, cls.picked = core_ties.construct(cls.r, cls.p, cls.a)

    def test_rows_without_enough_keys_are_not_picked(self):
        rows = [row for kind in self.picked.values() for row in kind]
        self.assertNotIn(0, rows)
        self.assertEqual(len(rows), len(set(rows)))
        self.assertEqual({k: len(v) for k, v in self.picked.items()}, core_ties.ROWS)

    def test_each_ac_lies_on_or_next_to_an_fp16_midpoint(self):
        bu = self.p["bias_u"].reshape(-1)
        far, on = [], 0
        for row in self.picked["ac"]:
            qu = core_ref.h(self.out["ref8_q"][row, 0].astype(np.float32) + bu).astype(np.float64)
            for hd in range(8):
                c = slice(hd * 128, hd * 128 + 128)
                for key, off in zip(unmasked(self.r, row)[:core_ties.KEYS], core_ties.OFFSETS):
                    d = midpoint_ulps(math.fsum(qu[c] * self.out["ref8_k"][row, key, c].astype(np.float64)))
                    on += off == 0 and d < 0.5
                    if d > abs(off) + 0.5:
                        far.append((row, hd, key, off, d))
        self.assertEqual(far, [])
        self.assertEqual(on, 8 * 8)

    def test_each_bd_lies_on_or_next_to_an_fp16_midpoint(self):
        bv = self.p["bias_v"].reshape(-1)
        pos = self.r["ref8_pos"][0].astype(np.float64)
        far = []
        for i, row in enumerate(self.picked["bd"]):
            qv = core_ref.h(self.out["ref8_q"][row, 0].astype(np.float32) + bv).astype(np.float64)
            j = unmasked(self.r, row)[0]
            off = core_ties.OFFSETS[i % len(core_ties.OFFSETS)]
            for hd in range(8):
                c = slice(hd * 128, hd * 128 + 128)
                d = midpoint_ulps(math.fsum(qv[c] * pos[j, c]))
                if d > abs(off) + 0.5:
                    far.append((row, hd, off, d))
        self.assertEqual(far, [])

    def test_each_big_rows_largest_score_is_past_100_in_every_head(self):
        st = {}
        core_ref.core(self.out, self.p, self.a, st)
        for row in self.picked["big"]:
            top = st["score"][row, :, 0][:, unmasked(self.r, row)].max(axis=-1)
            self.assertTrue((top > 100).all() and np.isfinite(top).all(), (row, top))

    def test_nothing_else_moves(self):
        made = set(self.picked["ac"])
        for key in ("ref8_v", "ref8_pos", "mask"):
            self.assertTrue(np.array_equal(self.out[key], self.r[key]), key)
        for row in range(ROWS):
            if row not in made:
                self.assertTrue(np.array_equal(self.out["ref8_k"][row], self.r["ref8_k"][row]), row)
            if row not in set(self.picked["bd"]) | set(self.picked["big"]):
                self.assertTrue(np.array_equal(self.out["ref8_q"][row], self.r["ref8_q"][row]), row)

    def test_the_reading_confirms_them(self):
        self.assertEqual(len(core_ties.verify(self.out, self.p, self.a, self.picked)), 3)


class Fp8Core(unittest.TestCase):
    def test_only_big_rows_and_each_past_100_through_the_quantisers(self):
        r, p = refs(4)
        a = attrs(FP8)
        out, picked = core_ties.construct(r, p, a)
        self.assertEqual(list(picked), ["big"])
        st = {}
        core_ref.core(out, p, a, st)
        for row in picked["big"]:
            top = st["score"][row, :, 0][:, unmasked(r, row)].max(axis=-1)
            self.assertTrue((top > 100).all() and np.isfinite(top).all(), (row, top))
        self.assertTrue(np.array_equal(out["ref8_k"], r["ref8_k"]))


if __name__ == "__main__":
    unittest.main()
