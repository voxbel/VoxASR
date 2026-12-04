"""core_ref.py's reading rounds each float64 sum to fp16 once.

    python3 -I -m unittest discover -s tools/cuda -p "test_core_ref.py"
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core_ref  # noqa: E402


class SingleRounding(unittest.TestCase):
    def test_a_value_just_below_an_fp16_midpoint_rounds_down(self):
        # 154.1874964 is below the midpoint of 154.125 and 154.25; through
        # float32 it becomes the midpoint, which rounds to even, 154.25.
        self.assertEqual(core_ref.hd(np.float64(154.1874964)), np.float32(154.125))
        self.assertEqual(core_ref.h(np.float64(154.1874964)), np.float32(154.25))

    def test_the_cores_fp16_terms_are_its_exact_sums_rounded_once(self):
        rng = np.random.default_rng(5)
        rows, t, frames, d = 4, 7, 77, 1024
        r = {
            "ref8_q": rng.normal(0, 2, (rows, t, d)).astype(np.float16),
            "ref8_k": rng.normal(0, 2, (rows, frames, d)).astype(np.float16),
            "ref8_v": rng.normal(0, 1, (rows, frames, d)).astype(np.float16),
            "ref8_pos": rng.normal(0, 8, (1, 2 * frames - 1, d)).astype(np.float16),
            "mask": np.zeros((rows, t, frames), np.uint8),
        }
        p = {"bias_u": rng.normal(0, 0.5, (8, 128)).astype(np.float32),
             "bias_v": rng.normal(0, 0.5, (8, 128)).astype(np.float32)}
        scales = {"q_u": 0.08, "q_v": 0.087, "k": 0.261, "v": 0.178, "p": 1.0732, "ac": 1.536, "prob": 0.0195,
                  "ctx": 0.1207}
        attrs = {"scales": scales, "div": 11.3125, "fill": -10000.0, "fill_after": 0.0}
        stages = {}
        core_ref.core(r, p, attrs, stages)
        for name in ("ac", "bd"):
            once = core_ref.hd(stages[f"{name}_exact"])
            off = int((stages[name] != once).sum())
            self.assertEqual(off, 0, f"{off} of {once.size} {name} values are not their exact sum rounded once")


if __name__ == "__main__":
    unittest.main()
