"""reading.py's FP8 store against the FP8 history variant itself (variants.py's fp8) on the card,
where the variant was measured: random bf16 heads of every scale, a head of zeros and heads with subnormal elements, their
scales, codes and stored values bit for bit. torch on the GPU divides a tensor by a number as times the number's
float reciprocal, which reading.py's scale follows; on the CPU it divides (with_package.py).

Needs torch with a CUDA device, so CI's discover does not pick it up:

    python -I -m unittest discover -s tools/isolator -p with_card.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

import reading
import variants


class Fp8StoreOnTheCard(unittest.TestCase):
    def test_the_reading_is_the_variant_on_the_card(self):
        self.assertTrue(torch.cuda.is_available(), "no card")
        g = torch.Generator().manual_seed(20261123)
        x = torch.randn(200_000, 64, generator=g) * torch.exp2(
            torch.randint(-20, 12, (200_000, 1), generator=g).float())
        x[0] = 0
        x[1, 1:] *= 2 ** -14
        x = x.to(torch.bfloat16)
        codes, scales = reading.fp8_store(x.float().numpy())
        f = x.cuda().float()
        amax = f.abs().amax(-1, keepdim=True)
        scale = torch.where(amax > 0, amax / variants.E4M3_MAX, torch.ones_like(amax))
        np.testing.assert_array_equal(scales.view(np.uint32), scale[:, 0].cpu().numpy().view(np.uint32))
        np.testing.assert_array_equal(codes, (f / scale).to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy())
        np.testing.assert_array_equal(reading.fp8_load(codes, scales), variants.fp8(x.cuda()).float().cpu().numpy())


if __name__ == "__main__":
    unittest.main()
