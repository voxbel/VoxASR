"""compare.py's rules on constructed values, without the package or a card.

    python3 -I -m unittest discover -s tools/isolator -p "test_*.py"
"""

import math
import unittest

import numpy as np

import compare
import reading


def nearest_bf16(x: float) -> float:
    """By the format's definition: the bfloat16s around x (8 significant bits), the nearer, a tie to the even."""
    if x == 0:
        return 0.0
    e = math.floor(math.log2(abs(x)))
    step = 2.0 ** (e - 7)
    q = abs(x) / step
    lo = math.floor(q)
    r = q - lo
    n = lo + (1 if r > 0.5 or (r == 0.5 and lo % 2) else 0)
    return math.copysign(n * step, x)


class Bf16(unittest.TestCase):
    def test_rounding_is_the_formats_including_values_a_hair_off_a_tie(self):
        rng = np.random.default_rng(0)
        x = list(rng.normal(0, 10, 2000)) + list(rng.normal(0, 1e-3, 500))
        # ties, and float64 values a hair either side of a tie, which float32 would round onto it
        for m in (1.0078125, 1.0234375, -3.0546875, 0.75 + 2 ** -9):
            x += [m, m * (1 + 1e-12), m * (1 - 1e-12)]
        got = compare.bf16(np.array(x))
        want = np.array([nearest_bf16(v) for v in x])
        np.testing.assert_array_equal(got, want)

    def test_one_step_is_the_spacing_at_the_value(self):
        self.assertEqual(compare.ulp_bf16(1.0), 2 ** -7)
        self.assertEqual(compare.ulp_bf16(-3.0), 2 ** -6)


class Rules(unittest.TestCase):
    def test_bf16_rule_allows_a_thousandth_one_step_away_and_nothing_further(self):
        exact = np.linspace(1, 2, 10_000) + 1e-6
        got = compare.bf16(exact)
        self.assertTrue(compare.bf16_rule(got, exact)["pass"])
        g = got.copy()
        g[:10] += compare.ulp_bf16(g[:10])
        self.assertTrue(compare.bf16_rule(g, exact)["pass"])
        g[:11] = got[:11] + compare.ulp_bf16(got[:11])
        self.assertFalse(compare.bf16_rule(g, exact)["pass"])
        g = got.copy()
        g[0] += 2 * compare.ulp_bf16(g[0])
        self.assertFalse(compare.bf16_rule(g, exact)["pass"])

    def test_a_product_within_fp32_accumulation_passes_and_one_off_by_a_step_does_not(self):
        rng = np.random.default_rng(1)
        x = compare.bf16(rng.normal(0, 1, (8, 64)))
        w = compare.bf16(rng.normal(0, 0.1, (16, 64)))
        b = rng.normal(0, 0.1, 16).astype(np.float32)
        exact = x @ w.T + b
        got = compare.bf16(exact)
        self.assertTrue(compare.product_rule(got, x, w, b)["pass"])
        bad = got.copy()
        bad[0, 0] += 2 * compare.ulp_bf16(bad[0, 0])
        self.assertFalse(compare.product_rule(bad, x, w, b)["pass"])
        # the bias counts: a product read without it fails
        self.assertFalse(compare.product_rule(got, x, w)["pass"])

    def test_a_product_rounded_the_wrong_way_on_nonnegative_operands_fails(self):
        # 1.5 + 2^-9 rounds to 1.5; the bf16 a step up is three quarters of a step away, inside one step.
        x = np.array([[1.5, 2.0 ** -9]])
        w = np.array([[1.0, 1.0]])
        self.assertTrue(compare.product_rule(np.array([[1.5]]), x, w)["pass"])
        self.assertFalse(compare.product_rule(np.array([[1.5 + 2.0 ** -7]]), x, w)["pass"])

    def test_a_cancelling_product_may_be_off_by_its_accumulation_bound_and_no_more(self):
        # 512 terms of magnitude 1 summing to 0: fp32 accumulation may be off by 512 x 2^-24 x 512.
        k = 512
        x = np.ones((1, k))
        w = np.where(np.arange(k) % 2 == 0, 1.0, -1.0)[None, :]
        bound = k * compare.U * k
        self.assertTrue(compare.product_rule(np.array([[0.9 * bound]]), x, w)["pass"])
        self.assertFalse(compare.product_rule(np.array([[1.5 * bound]]), x, w)["pass"])

    def test_an_fp32_add_must_be_the_exact_sum_rounded(self):
        a = np.float32(1.0)
        b = np.float32(2 ** -30)
        self.assertTrue(compare.add_rule(np.array([a + b]), np.array([float(a) + float(b)]))["pass"])
        self.assertFalse(compare.add_rule(np.array([np.nextafter(a, 2)]), np.array([1.0]))["pass"])

    def test_fp32_within_k(self):
        e = np.ones(100)
        self.assertTrue(compare.fp32_rule(e * (1 + 7 * 2 ** -24), e, 4)["pass"])
        self.assertFalse(compare.fp32_rule(e * (1 + 9 * 2 ** -24), e, 4)["pass"])

    def test_a_block_may_be_as_far_as_the_package_and_a_128th_of_rms_more(self):
        e = np.ones(1000)
        pkg = e + 0.01
        self.assertTrue(compare.block_rule(e + 0.01 + 1 / 129, pkg, e)["pass"])
        self.assertFalse(compare.block_rule(e + 0.01 + 1 / 127, pkg, e)["pass"])



class SumRule(unittest.TestCase):
    def test_a_cancelled_sum_may_be_off_by_its_own_bound_and_no_more(self):
        exact = np.array([1e-4, 1.0])
        bound = np.array([3e-6, 0.0])
        got = compare.bf16(exact) + np.array([2e-6, 0.0])
        self.assertTrue(compare.sum_rule(got, exact, bound, "x")["pass"])
        got[0] = compare.bf16(exact[0]) + 1e-5
        self.assertFalse(compare.sum_rule(got, exact, bound, "x")["pass"])

    def test_the_exclusive_bound_grows_as_output_and_value_align(self):
        v = np.ones((1, 64))
        apart = compare.exclusive_bound(np.ones((1, 64)) * np.r_[1, -1].repeat(32), v)
        along = compare.exclusive_bound(np.ones((1, 64)) * 1.0, v)
        self.assertGreater(along.max(), 0)
        self.assertTrue((compare.exclusive_bound(np.zeros((1, 64)), v) == 0).all())
        self.assertEqual(apart.shape, (1, 64))

    def test_a_sum_rounded_the_wrong_way_fails_when_its_bound_is_0(self):
        # 1.5 + 0.3 steps rounds to 1.5; the bf16 a step up is 0.7 of a step away, inside one step.
        exact = np.array([1.5 + 0.3 * 2.0 ** -7])
        self.assertTrue(compare.sum_rule(np.array([1.5]), exact, np.zeros(1), "x")["pass"])
        self.assertFalse(compare.sum_rule(np.array([1.5 + 2.0 ** -7]), exact, np.zeros(1), "x")["pass"])

    def test_the_convolutions_bound_is_its_five_term_sum_through_silu(self):
        # Across the bands from zeros, every input 1, every tap 1, the bias -4: from the fourth band on the sum is
        # 0, of 5 terms of total magnitude 8. Five fp32 adds, 1.1 SiLU's largest slope, and 4 steps of SiLU itself.
        R = compare.reading
        xz = np.ones((R.BANDS, 2 * R.INNER))
        w, bias = np.ones((R.INNER, R.CONV)), np.full(R.INNER, -4.0)
        bound = compare.conv_bound(xz, w, bias, 1, across=True)
        want = (5 * 1.1 + 4) * compare.U * 8
        self.assertAlmostEqual(bound[3:].max() / want, 1.0, places=12)
        self.assertAlmostEqual(bound[3:].min() / want, 1.0, places=12)
        for scale, passes in ((0.9, True), (1.5, False)):
            got = np.full(R.INNER, scale * want)
            self.assertEqual(compare.sum_rule(got, np.zeros(R.INNER), bound[3], "conv")["pass"], passes, scale)

    def test_the_exclusive_bound_is_its_coefficients_two_sums_and_the_subtraction(self):
        # Output and value both all ones: the coefficient is 1 and the result 0. Each of the coefficient's two
        # 64-term sums may be off by 64 x 2^-24 of its 64, over the value's square, 64: 128 x 2^-24 times |v|;
        # the subtraction 2 x 2^-24 (|o| + c |v|).
        o, v = np.ones((1, 64)), np.ones((1, 64))
        bound = compare.exclusive_bound(o, v)
        want = (128 + 4) * compare.U
        np.testing.assert_allclose(bound, want, rtol=1e-12)
        for scale, passes in ((0.9, True), (1.5, False)):
            got = np.full((1, 64), scale * want)
            self.assertEqual(compare.sum_rule(got, np.zeros((1, 64)), bound, "exclusive")["pass"], passes, scale)


if __name__ == "__main__":
    unittest.main()


class StoreRule(unittest.TestCase):
    """An FP8 write's codes and scales against the reading's store: equal passes; one code or one scale's last bit
    off fails."""

    def test_only_an_equal_store_passes(self):
        x = np.random.default_rng(3).normal(size=(10, 64)).astype(np.float32)
        codes, scales = reading.fp8_store(x)
        self.assertTrue(compare.store_rule(codes.astype(np.float32), scales, codes, scales)["pass"])
        off = codes.astype(np.float32)
        off[4, 7] += 1
        self.assertFalse(compare.store_rule(off, scales, codes, scales)["pass"])
        nudged = scales.copy()
        nudged[2] = np.nextafter(nudged[2], np.float32(1))
        self.assertFalse(compare.store_rule(codes.astype(np.float32), nudged, codes, scales)["pass"])


class AttentionRule(unittest.TestCase):
    """An attention output is an fp32 sum of weighted values that can cancel: held within 64 x 2^-24 of its terms
    (sum_j p_j |v_j|) plus half a bf16 step, as compare.py's rule has it. A uniform softmax over 46 bands of
    values +1 and -1 cancels to 0 exactly."""

    def setUp(self):
        frames, heads, dim = 2, reading.HEADS, reading.HEAD
        qkv = np.zeros((reading.BANDS * frames, 3, heads, dim))
        qkv[:, 2] = np.where(np.arange(reading.BANDS * frames)[:, None, None] // frames % 2 == 0, 1.0, -1.0)
        self.qkv = qkv.reshape(reading.BANDS * frames, -1)
        self.exact = reading.band_attention(self.qkv, frames)
        self.terms = reading.band_attention(self.qkv, frames, magnitudes=True)

    def test_the_readings_terms_are_the_weighted_magnitudes(self):
        np.testing.assert_allclose(self.terms, 1.0, rtol=1e-12)
        np.testing.assert_allclose(self.exact, 0.0, atol=1e-12)

    def test_one_fp32_rounding_of_the_terms_off_a_cancelled_output_passes_and_a_share_of_them_fails(self):
        near = self.exact + 2.0 ** -24
        self.assertFalse(compare.bf16_rule(near, self.exact)["pass"], "the bf16 rule fails a cancelled output")
        self.assertTrue(compare.attention_rule(near, self.exact, self.terms)["pass"])
        self.assertFalse(compare.attention_rule(self.exact + 1e-3, self.exact, self.terms)["pass"])
        self.assertFalse(compare.attention_rule(self.exact + 65 * 2.0 ** -24, self.exact, self.terms)["pass"])


class CancellingKernels(unittest.TestCase):
    """The norms, the rope and the scans' outputs are fp32 sums that can cancel: each element within K 2^-24 of its
    terms plus half a bf16 step, K 8, 4 and 64 (compare.py's rule). Each case below cancels to 0 exactly."""

    def check_k(self, rule, k, terms, *args):
        """At 0.99 of K 2^-24 times its terms the cancelled output passes, at 1.01 it fails."""
        for scale, passes in ((0.99, True), (1.01, False)):
            got = rule(scale * k * compare.U * terms, *args)
            self.assertEqual(got["pass"], passes, f"{scale} of K {k}: {got}")

    def norm_case(self):
        # Alternating +1 and -1: mean 0, variance 1, so each value normalises to +-1/s, s = sqrt(1 + eps); a bias
        # of -1/s cancels the +1s to 0. Terms: |g c / s| + |b| + |g| mean|x| / s, each 1/s.
        x = np.where(np.arange(reading.WIDTH) % 2 == 0, 1.0, -1.0)[None, :]
        s = math.sqrt(1 + reading.EPS)
        return x, np.ones(reading.WIDTH), np.full(reading.WIDTH, -1 / s), 3 / s

    def test_a_norms_terms_are_its_values_its_bias_and_its_mean_over_its_deviation(self):
        x, g, b, want = self.norm_case()
        np.testing.assert_allclose(reading.layer_norm(x, g, b)[0, 0::2], 0.0, atol=1e-15)
        np.testing.assert_allclose(reading.layer_norm(x, g, b, magnitudes=True)[0, 0::2], want, rtol=1e-12)

    def test_a_norm_may_be_off_by_8_times_2_to_the_minus_24_of_its_terms(self):
        x, g, b, want = self.norm_case()
        self.assertEqual(compare.NORM_K, 8)

        def rule(off, x, g, b):
            got = compare.bf16(reading.layer_norm(x, g, b))
            got[0, 0] = off
            return compare.norm_rule(got, x, g, b)
        self.check_k(rule, 8, want, x, g, b)

    def test_a_norm_that_does_not_cancel_fails_a_bf16_step_off(self):
        x, g, _, _ = self.norm_case()
        b = np.zeros(reading.WIDTH)
        got = compare.bf16(reading.layer_norm(x, g, b))
        self.assertTrue(compare.norm_rule(got, x, g, b)["pass"])
        got[0, 0] += compare.ulp_bf16(got[0, 0])
        self.assertFalse(compare.norm_rule(got, x, g, b)["pass"])

    def rope_case(self):
        # At position 1 the first pair's angle is 1 radian: (sin 1, cos 1) rotates to sin 1 cos 1 - cos 1 sin 1 = 0
        # in the first half, of terms 2 sin 1 cos 1 = sin 2.
        x = np.zeros((1, reading.HEAD))
        x[0, 0], x[0, reading.HEAD // 2] = math.sin(1.0), math.cos(1.0)
        return x, np.array([1]), math.sin(2.0)

    def test_the_ropes_terms_are_its_two_products(self):
        x, pos, want = self.rope_case()
        self.assertEqual(reading.rope(x, pos)[0, 0], 0.0)
        self.assertAlmostEqual(reading.rope(x, pos, magnitudes=True)[0, 0], want, places=15)

    def test_the_rope_may_be_off_by_4_times_2_to_the_minus_24_of_its_terms(self):
        x, pos, want = self.rope_case()
        self.assertEqual(compare.ROPE_K, 4)

        def rule(off, x, pos):
            got = compare.bf16(reading.rope(x, pos))
            got[0, 0] = off
            return compare.rope_rule(got, x, pos)
        self.check_k(rule, 4, want, x, pos)

    def scan_case(self):
        # Across the bands from a zero state, one frame: at band 0 channel 0, delta 1, u 1, b and c 1 on state 0 and D
        # -1 give c . h + D u = 1 - 1 = 0; z 1 gates it by SiLU(1). Terms: (|c h| + |D u|) SiLU(1) = 2 SiLU(1).
        R = reading
        u, delta = np.zeros((R.BANDS, R.INNER)), np.zeros((R.BANDS, R.INNER))
        bc, xz = np.zeros((R.BANDS, 2 * R.STATE)), np.zeros((R.BANDS, 2 * R.INNER))
        u[0, 0] = delta[0, 0] = bc[0, 0] = bc[0, R.STATE] = 1.0
        xz[:, R.INNER:] = 1.0
        a_log, d = np.zeros((R.INNER, R.STATE)), np.zeros(R.INNER)
        d[0] = -1.0
        return (u, delta, bc, xz, a_log, d, 1), 2 / (1 + math.exp(-1))

    def test_the_scans_terms_are_the_scan_of_its_magnitudes_through_the_gate(self):
        args, want = self.scan_case()
        y, _ = reading.scan(*args, across=True)
        terms, _ = reading.scan(*args, across=True, magnitudes=True)
        self.assertEqual(y[0, 0], 0.0)
        self.assertAlmostEqual(terms[0, 0], want, places=15)

    def test_a_scans_output_may_be_off_by_64_times_2_to_the_minus_24_of_its_terms(self):
        args, want = self.scan_case()
        self.assertEqual(compare.SCAN_K, 64)

        def rule(off, args):
            got = compare.bf16(reading.scan(*args, across=True)[0])
            got[0, 0] = off
            return compare.scan_rule(got, *args, across=True)
        self.check_k(rule, 64, want, args)
