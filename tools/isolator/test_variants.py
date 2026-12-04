"""variants.py's FP8 store against the format's definition and its distance, without Inworld's package.

    python3 -I -m unittest discover -s tools/isolator -p "test_variants.py"
"""

import math
import unittest

import numpy as np
import torch

import variants


def e4m3(x: float) -> float:
    """The nearest FP8 E4M3 value (OCP's E4M3: 4 exponent bits, bias 7, 3 mantissa bits, largest 448, subnormals
    in steps of 2**-9), ties to even. Values beyond 448 are not asked for."""
    a = abs(x)
    if a == 0:
        return 0.0
    exponent = max(math.floor(math.log2(a)), -6)
    step = 2.0 ** (exponent - 3)
    q = a / step
    lower = math.floor(q)
    r = q - lower
    n = lower + (1 if r > 0.5 or (r == 0.5 and lower % 2) else 0)
    return math.copysign(n * step, x)


class Fp8(unittest.TestCase):
    def test_a_vector_scaled_to_448_rounds_as_the_format_defines(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, (3, 2, 5, 64)).astype(np.float32)
        x[0, 0, 0, :8] = [448, -448, 1e-3, 2.0 ** -9, 3 * 2.0 ** -10, 0, 1.0625, 1.1875]
        got = variants.fp8(torch.from_numpy(x)).numpy()
        amax = np.abs(x).max(-1, keepdims=True)
        scale = np.float32(amax / np.float32(448))
        want = np.vectorize(e4m3)(np.float32(x / scale)) * scale
        np.testing.assert_allclose(got, want.astype(np.float32), rtol=0, atol=1e-7 * float(np.abs(x).max()))

    def test_ties_round_to_even_and_the_largest_maps_to_itself(self):
        # One scale of 1: 1.0625 sits between 1 and 1.125 and goes to 1; 1.1875 between 1.125 and 1.25 to 1.25.
        x = torch.tensor([[448.0, 1.0625, 1.1875, -1.0625, 0.0]])
        self.assertEqual(variants.fp8(x).tolist(), [[448.0, 1.0, 1.25, -1.0, 0.0]])

    def test_each_head_and_frame_has_its_own_scale(self):
        # The same small vector at another frame of the same head, at another head, and in another row: each
        # scaled by its own largest value, where one scale for the head (448's) would put 4.48 on 4.5.
        x = torch.zeros(2, 2, 2, 4)
        x[0, 0, 0] = torch.tensor([448.0, 1.0625, 0, 0])
        for at in ((0, 0, 1), (0, 1, 1), (1, 0, 0)):
            x[at] = torch.tensor([4.48, 0.010625, 0, 0])
        got = variants.fp8(x)
        self.assertEqual(got[0, 0, 0].tolist(), [448.0, 1.0, 0, 0])
        for at in ((0, 0, 1), (0, 1, 1), (1, 0, 0)):
            np.testing.assert_allclose(got[at].numpy(), [4.48, 0.01, 0, 0], rtol=1e-6)
        self.assertEqual(got[0, 1, 0].tolist(), [0, 0, 0, 0])

    def test_the_rounded_history_keeps_its_dtype(self):
        x = torch.randn(2, 2, 3, 8, dtype=torch.bfloat16)
        self.assertEqual(variants.fp8(x).dtype, torch.bfloat16)


class Distance(unittest.TestCase):
    def test_signal_to_difference(self):
        r = np.sin(np.arange(1000) / 7).astype(np.float32)
        self.assertAlmostEqual(variants.sdr_db(r, 0.9 * r), 20.0, places=4)
        self.assertEqual(variants.sdr_db(r, r), math.inf)
        with self.assertRaises(ValueError):
            variants.sdr_db(r, r[:-1])
