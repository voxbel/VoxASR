"""reading.py's elementwise readings against the standard library's own functions, without the package or a card.

    python3 -I -m unittest discover -s tools/isolator -p "test_*.py"
"""

import math
import unittest

import numpy as np

import reading


class Gelu(unittest.TestCase):
    def test_gelu_keeps_its_relative_accuracy_where_one_plus_erf_cancels(self):
        # Below about -5, 1 + erf(x / sqrt 2) loses the output's digits in float64, and from about -8.3 it is 0.
        xs = [-12.0, -10.0, -9.0, -8.0, -7.0, -6.0, -5.0, -3.0, -1.0, -1e-3, 0.0, 1e-3, 1.0, 3.0, 8.0]
        got = reading.gelu(np.array(xs))
        for x, g in zip(xs, got):
            want = 0.5 * x * math.erfc(-x / math.sqrt(2))
            self.assertLessEqual(abs(g - want), 1e-13 * abs(want), f"gelu({x}) = {g!r}, want {want!r}")


if __name__ == "__main__":
    unittest.main()


class Fp8(unittest.TestCase):
    """reading.py's E4M3 and variants.py's FP8 store against the OCP FP8 spec's E4M3 and torch's float8_e4m3fn (the same
    golden values as src/isolator/fp8/tests.rs)."""

    def test_codes_have_the_specs_values_and_round_to_themselves(self):
        for c, v in [(0x00, 0.0), (0x01, 2 ** -9), (0x07, 7 * 2 ** -9), (0x08, 2 ** -6), (0x38, 1.0), (0x3f, 1.875),
                     (0x7e, 448.0), (0xb8, -1.0), (0xfe, -448.0)]:
            self.assertEqual(reading.e4m3_value(np.uint8(c)), v, hex(c))
        self.assertTrue(np.isnan(reading.e4m3_value(np.uint8(0x7f))))
        finite = np.array([c for c in range(256) if c & 0x7f != 0x7f], np.uint8)
        np.testing.assert_array_equal(reading.e4m3(reading.e4m3_value(finite)), finite)

    def test_a_midpoint_goes_to_the_even_code_and_either_side_to_the_nearer(self):
        c = np.arange(0x7e, dtype=np.uint8)
        mid = ((reading.e4m3_value(c) + reading.e4m3_value(c + 1)) / 2).astype(np.float32)
        np.testing.assert_array_equal(reading.e4m3(mid), np.where(c % 2 == 0, c, c + 1))
        np.testing.assert_array_equal(reading.e4m3(-mid), 0x80 | np.where(c % 2 == 0, c, c + 1))
        np.testing.assert_array_equal(reading.e4m3(np.nextafter(mid, np.float32(0))), c)
        np.testing.assert_array_equal(reading.e4m3(np.nextafter(mid, np.float32(1000))), c + 1)

    def test_codes_equal_torchs_on_its_edge_values(self):
        golden = [(0.0, 0x00), (-0.0, 0x80), (2 ** -10, 0x00), (3 * 2 ** -10, 0x02), (2 ** -11, 0x00),
                  (0.0146484375, 0x08), (1.0625, 0x38), (1.1875, 0x3a), (1.0625 + 2 ** -20, 0x39),
                  (1.0625 - 2 ** -20, 0x38), (272.0, 0x78), (448.0, 0x7e), (464.0, 0x7e), (-464.0, 0xfe), (0.3, 0x2a),
                  (-2.7, 0xc3), (3.2, 0x45), (0.001, 0x01), (100.0, 0x6c), (1e30, 0x7e)]
        x = np.array([g[0] for g in golden], np.float32)
        self.assertEqual([hex(c) for c in reading.e4m3(x)], [hex(g[1]) for g in golden])

    def test_a_heads_store_equals_step_ones_variant_on_the_gpu(self):
        heads = [([1.0, -3.5, 0.25, 7.0, 0.0, -0.0078125, 6.5, 2 ** -12], 0x3c800000,
                  [0x68, 0xf6, 0x58, 0x7e, 0x00, 0xb0, 0x7d, 0x08]),
                 ([0.123046875, -0.4140625, 0.98046875, -1.7578125, 3.3125, 2 ** -13, -2.25, 0.7109375], 0x3bf24925,
                  [0x58, 0xe6, 0x70, 0xf7, 0x7e, 0x08, 0xfa, 0x6c]),
                 ([12.5, 1.0], 0x3ce4924a, [0x7e, 0x61]), ([31.0, 2.90625], 0x3d8db6dc, [0x7e, 0x62]),
                 ([13.5625, -1.3359375], 0x3cf80001, [0x7e, 0xe3]), ([0.0] * 4, 0x3f800000, [0] * 4)]
        for head, scale, codes in heads:
            c, s = reading.fp8_store(np.array([head], np.float32))
            self.assertEqual(int(s.view(np.uint32)[0]), scale, head)
            self.assertEqual(c[0].tolist(), codes, head)
        c, s = reading.fp8_store(np.array([[31.0, 2.90625], [13.5625, -1.3359375]], np.float32))
        self.assertEqual(reading.fp8_load(c, s).tolist(), [[31.0, 2.765625], [13.5625, -1.3359375]])
