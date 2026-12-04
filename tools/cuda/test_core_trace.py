"""core_trace.py's tie rule: a kernel's fp16
rounding that differs from the exact sum's is placed only when the exact sum
lies within TERMS x 2^-24 x sum|terms| of the fp16 midpoint between them;
and check16, the fp16 core's check, places each differing rounding under its
site's own bound and fails what it cannot place.

    python3 -I -m unittest discover -s tools/cuda -p "test_core_*.py"
"""

import io
import re
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core_ref  # noqa: E402
import core_trace  # noqa: E402

# fp16 1 and the next fp16 up, and the midpoint between them.
LOW, HIGH = 1.0, 1.0 + 2.0 ** -10
MID = (LOW + HIGH) / 2
# The kernel's fp32 sum just above the midpoint: fp16 rounds it up, to HIGH.
ABOVE = np.float32(MID + 2.0 ** -20)


def below(times: float, abs_sum: float = 1.0, terms: int = 128) -> float:
    """An exact sum `times` of the bound below the midpoint, which fp16 rounds down, to LOW."""
    return MID - times * terms * 2.0 ** -24 * abs_sum


class TieRule(unittest.TestCase):
    def test_the_terms_are_a_heads_channels(self):
        self.assertEqual(core_trace.TERMS, core_ref.DK)

    def test_the_constructed_sums_round_apart(self):
        self.assertEqual(np.float16(below(0.99)), np.float16(LOW))
        self.assertEqual(np.float16(below(1.01)), np.float16(LOW))
        self.assertEqual(np.float16(ABOVE), np.float16(HIGH))

    def test_an_exact_sum_within_the_bound_of_the_midpoint_is_a_tie(self):
        ok, dist, bound = core_trace.fp16_tie(below(0.99), ABOVE, 1.0)
        self.assertTrue(ok)
        # 128 x 2^-24 is 64 fp32 ulps at 1.
        self.assertAlmostEqual(bound, 64.0)
        self.assertAlmostEqual(dist, 0.99 * 64.0, places=6)

    def test_an_exact_sum_past_the_bound_is_not(self):
        ok, dist, bound = core_trace.fp16_tie(below(1.01), ABOVE, 1.0)
        self.assertFalse(ok)
        self.assertAlmostEqual(dist, 1.01 * 64.0, places=6)
        self.assertAlmostEqual(bound, 64.0)

    def test_the_same_fp16_either_way_is_no_difference(self):
        self.assertEqual(core_trace.fp16_tie(below(1.01), np.float32(below(0.5)), 1.0), (True, 0.0, 0.0))

    def test_the_exact_sum_is_rounded_to_fp16_once(self):
        # 154.1874964 is fp16 154.125 from float64 and 154.25 through float32,
        # whose nearest value is the midpoint 154.1875 (test_core_ref.py's case).
        exact = 154.1874964
        ok, dist, bound = core_trace.fp16_tie(exact, np.float32(154.25), 1.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(dist, (154.1875 - exact) / 2.0 ** -16, places=6)
        self.assertGreater(bound, dist)
        self.assertEqual(core_trace.fp16_tie(exact, np.float32(154.125), 1.0), (True, 0.0, 0.0))

    def test_the_bound_grows_with_the_terms_magnitudes(self):
        ok, _, bound = core_trace.fp16_tie(below(1.01), ABOVE, 2.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(bound, 128.0)
        self.assertFalse(core_trace.fp16_tie(below(1.01, abs_sum=2.0), ABOVE, 2.0)[0])

    def test_the_bound_grows_with_the_number_of_terms(self):
        with mock.patch.object(core_trace, "TERMS", 256):
            ok, _, bound = core_trace.fp16_tie(below(1.01), ABOVE, 1.0)
            self.assertTrue(ok)
            self.assertAlmostEqual(bound, 128.0)
            self.assertFalse(core_trace.fp16_tie(below(1.01, terms=256), ABOVE, 1.0)[0])

    def test_a_computations_own_count_of_roundings_sets_its_bound(self):
        ok, _, bound = core_trace.fp16_tie(below(1.01), ABOVE, 1.0, 256)
        self.assertTrue(ok)
        self.assertAlmostEqual(bound, 128.0)
        self.assertFalse(core_trace.fp16_tie(below(1.01, terms=256), ABOVE, 1.0, 256)[0])


def neighbours(low: float) -> tuple[float, float, float]:
    """fp16 `low`, the next fp16 up, and the midpoint between them."""
    a = np.float16(low)
    b = np.nextafter(a, np.float16(np.inf))
    return float(a), float(b), (float(a) + float(b)) / 2


class Fp16Check(unittest.TestCase):
    """check16 on one synthetic layer of the 80 ms shape (T = 1, FRAMES = 20): the kernel's trace the
    reading's own values, then one rounding moved, its exact value placed against the fp16 midpoint."""

    ROWS, FRAMES = 4, 20
    # An unmasked key of a head, and a context channel of it.
    ROW, HEAD, KEY, CH = 2, 3, 7, 5

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        rows, frames, d = cls.ROWS, cls.FRAMES, core_ref.HEADS * core_ref.DK
        mask = np.zeros((rows, 1, frames), np.uint8)
        mask[0, 0, :frames - 3] = 1
        cls.r = {
            "ref8_q": rng.normal(0, 2, (rows, 1, d)).astype(np.float16),
            "ref8_k": rng.normal(0, 2, (rows, frames, d)).astype(np.float16),
            "ref8_v": rng.normal(0, 1, (rows, frames, d)).astype(np.float16),
            "ref8_pos": rng.normal(0, 1, (1, 2 * frames - 1, d)).astype(np.float16),
            "mask": mask,
        }
        cls.p = {"bias_u": rng.normal(0, 0.5, (8, 128)).astype(np.float32),
                 "bias_v": rng.normal(0, 0.5, (8, 128)).astype(np.float32)}
        cls.a = {"scales": {"ctx": 0.1207}, "div": 11.3125, "fill": -10000.0, "fill_after": 0.0}
        st = {}
        ctx, _ = core_ref.core(cls.r, cls.p, cls.a, st)
        trace = np.zeros((rows, core_ref.HEADS, 1, frames, core_trace.SLOTS), np.float32)
        trace[..., 0] = st["score"]
        trace[..., 1] = st["softmax"]
        trace[..., 2] = core_ref.hd(st["ac_exact"])
        trace[..., 3] = core_ref.hd(st["bd_exact"])[..., :frames]
        trace[..., 4] = st["softmax"]
        cls.got = {"core_trace": trace, "core_ctx": core_ref.hd(st["ctx_exact"]), "att_ctx": ctx}

    def kernel(self):
        return {k: v.copy() for k, v in self.got.items()}

    def check(self, got=None, edits=()):
        """check16's exit code, its placed differences by site, and its output; `edits` set values of the
        reading's stages (key, index, value) after core_ref computes them."""
        real = core_ref.core

        def edited(r, p, a, st):
            out = real(r, p, a, st)
            for key, idx, value in edits:
                st[key] = np.array(st[key])
                st[key][idx] = value
            return out

        text = io.StringIO()
        with mock.patch.object(core_ref, "core", edited), redirect_stdout(text), self.assertRaises(SystemExit) as e:
            core_trace.check16(self.r, {"layer": 0}, self.p, self.a, got or self.got)
        text = text.getvalue()
        line = next(x for x in text.splitlines() if "placed by site: " in x).split("placed by site: ")[1]
        sites = {s: int(n) for s, n in re.findall(r"(?:^|; )(ac|bd|score|probability|context) (\d+)", line)}
        return e.exception.code, sites, text

    def counts(self, **placed):
        return {s: placed.get(s, 0) for s in ("ac", "bd", "score", "probability", "context")}

    # A sum of 128 products and its kernel's fp32 value, just above the midpoint: fp16 rounds them apart.
    def sum_tie(self, units: float):
        low, high, mid = neighbours(1.0)
        return mid - units * 2.0 ** -24, np.float32(mid + 2.0 ** -20)

    def test_the_reading_as_the_kernel_places_nothing_and_passes(self):
        code, sites, text = self.check()
        self.assertEqual((code, sites), (0, self.counts()), text)
        self.assertIn("each an fp16 tie within its bound", text)

    def test_an_ac_tie_within_its_bound_is_placed_under_ac(self):
        exact, k32 = self.sum_tie(0.99 * core_trace.TERMS)
        got = self.kernel()
        got["core_trace"][self.ROW, self.HEAD, 0, self.KEY, 2] = k32
        i = (self.ROW, self.HEAD, 0, self.KEY)
        code, sites, text = self.check(got, [("ac_exact", i, exact), ("ac_abs", i, 1.0)])
        self.assertEqual((code, sites), (0, self.counts(ac=1)), text)

    def test_an_ac_past_its_bound_fails(self):
        exact, k32 = self.sum_tie(1.01 * core_trace.TERMS)
        got = self.kernel()
        got["core_trace"][self.ROW, self.HEAD, 0, self.KEY, 2] = k32
        i = (self.ROW, self.HEAD, 0, self.KEY)
        code, _, text = self.check(got, [("ac_exact", i, exact), ("ac_abs", i, 1.0)])
        self.assertEqual(code, 1, text)
        self.assertIn(f"NOT placed: ac at {i}", text)

    def test_a_bd_tie_within_its_bound_is_placed_under_bd(self):
        exact, k32 = self.sum_tie(0.99 * core_trace.TERMS)
        got = self.kernel()
        got["core_trace"][self.ROW, self.HEAD, 0, self.KEY, 3] = k32
        # T = 1: key j reads the position row j.
        i = (self.ROW, self.HEAD, 0, self.KEY)
        code, sites, text = self.check(got, [("bd_exact", i, exact), ("bd_abs", i, 1.0)])
        self.assertEqual((code, sites), (0, self.counts(bd=1)), text)

    def test_a_bd_past_its_bound_fails(self):
        exact, k32 = self.sum_tie(1.01 * core_trace.TERMS)
        got = self.kernel()
        got["core_trace"][self.ROW, self.HEAD, 0, self.KEY, 3] = k32
        i = (self.ROW, self.HEAD, 0, self.KEY)
        code, _, text = self.check(got, [("bd_exact", i, exact), ("bd_abs", i, 1.0)])
        self.assertEqual(code, 1, text)
        self.assertIn(f"NOT placed: bd at {i}", text)

    def test_a_score_that_differs_is_placed_by_its_ac_and_fails_without_it(self):
        exact, k32 = self.sum_tie(0.99 * core_trace.TERMS)
        got = self.kernel()
        got["core_trace"][self.ROW, self.HEAD, 0, self.KEY, 0] += 1.0
        i = (self.ROW, self.HEAD, 0, self.KEY)
        code, _, text = self.check(got)
        self.assertEqual(code, 1, text)
        self.assertIn(f"NOT placed: score at {i} differs with its ac and bd equal", text)
        got["core_trace"][self.ROW, self.HEAD, 0, self.KEY, 2] = k32
        code, sites, text = self.check(got, [("ac_exact", i, exact), ("ac_abs", i, 1.0)])
        self.assertEqual((code, sites), (0, self.counts(ac=1, score=1)), text)

    # The softmax's quotient: n is FRAMES + EXP_EXTRA, relative to the probability.
    def probability(self, units: float):
        low, high, mid = neighbours(0.25)
        got = self.kernel()
        got["core_trace"][self.ROW, self.HEAD, 0, self.KEY, 1] = high
        got["core_trace"][self.ROW, self.HEAD, 0, self.KEY, 4] = np.float32(mid * (1 + 2.0 ** -20))
        i = (self.ROW, self.HEAD, 0, self.KEY)
        return self.check(got, [("softmax_exact", i, mid * (1 - units * 2.0 ** -24)), ("softmax", i, low)])

    def test_the_probabilitys_n_is_frames_and_its_extra_roundings(self):
        self.assertEqual(core_trace.EXP_EXTRA, 8)
        # 24 of 2^-24: inside FRAMES + 8 (28), outside FRAMES (20).
        code, sites, text = self.probability(24)
        self.assertEqual((code, sites), (0, self.counts(probability=1)), text)

    def test_a_probability_past_its_bound_fails(self):
        code, _, text = self.probability(self.FRAMES + core_trace.EXP_EXTRA + 1)
        self.assertEqual(code, 1, text)
        self.assertIn(f"NOT placed: probability at {(self.ROW, self.HEAD, 0, self.KEY)}", text)

    # The context's sum: n is FRAMES, its terms' magnitudes summed.
    def context(self, units: float, att_moved: bool = False):
        exact, k32 = self.sum_tie(units)
        got = self.kernel()
        i = (self.ROW, 0, self.HEAD, self.CH)
        got["core_ctx"][i] = k32
        if att_moved:
            out = got["att_ctx"]
            j = (self.ROW, 0, self.HEAD * core_ref.DK + self.CH)
            out[j] = np.nextafter(out[j], np.float16(np.inf))
        return self.check(got, [("ctx_exact", i, exact), ("ctx_abs", i, 1.0)])

    def test_a_context_tie_within_its_bound_is_placed_under_context(self):
        code, sites, text = self.context(0.99 * self.FRAMES, att_moved=True)
        self.assertEqual((code, sites), (0, self.counts(context=1)), text)

    def test_a_context_past_frames_fails_though_within_the_probabilitys_n(self):
        code, _, text = self.context(24)
        self.assertEqual(code, 1, text)
        self.assertIn(f"NOT placed: context at {(self.ROW, 0, self.HEAD, self.CH)}", text)

    def test_an_output_element_that_differs_with_nothing_moved_upstream_fails(self):
        got = self.kernel()
        j = (self.ROW, 0, self.HEAD * core_ref.DK + self.CH)
        got["att_ctx"][j] = np.nextafter(got["att_ctx"][j], np.float16(np.inf))
        code, _, text = self.check(got)
        self.assertEqual(code, 1, text)
        self.assertIn(f"NOT placed: context element at {(self.ROW, 0, self.HEAD, self.CH)} differs with no rounding "
                      "moved upstream", text)


if __name__ == "__main__":
    unittest.main()
