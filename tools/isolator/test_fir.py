"""fir.py's FIRs (16 to 48 kHz before the model, 48 to 16 kHz after it) against scipy's Kaiser-windowed
sinc and against soxr's very-high-quality resampler, the reference's chain, without the package or a card.

    python -I -m unittest discover -s tools/isolator -p "test_fir.py"
"""

import unittest

import numpy as np

import fir as F


def telephone_band(seconds: float, seed: int) -> np.ndarray:
    """Noise as a G.711 mix reaches 16 kHz: drawn at 8 kHz, then soxr's 8 to 16 kHz (VoxASR's upsampling)."""
    import soxr

    rng = np.random.default_rng(seed)
    x8 = rng.normal(0, 0.1, int(8000 * seconds)).astype(np.float32)
    return soxr.resample(x8, 8000, 16000, quality="VHQ").astype(np.float64)


class Taps(unittest.TestCase):
    def test_the_taps_are_scipys_kaiser_windowed_sinc(self):
        from scipy.signal import firwin

        want = firwin(F.N_TAPS, F.CUTOFF_HZ, fs=F.RATE_OUT, window=("kaiser", F.BETA))
        np.testing.assert_allclose(F.taps(), want, rtol=0, atol=1e-15)

    def test_the_taps_are_symmetric_with_unit_gain_at_dc(self):
        h = F.taps()
        np.testing.assert_array_equal(h, h[::-1])
        self.assertAlmostEqual(float(h.sum()), 1.0, places=14)


class Streaming(unittest.TestCase):
    def pieces(self, n: int, seed: int) -> list[int]:
        rng, cuts, at = np.random.default_rng(seed), [], 0
        while at < n:
            cuts.append(min(n - at, int(rng.integers(1, 700))))
            at += cuts[-1]
        return cuts

    def test_a_stream_pushed_in_any_pieces_equals_it_pushed_whole_up_and_down(self):
        x = telephone_band(2.0, 1)
        whole_up = F.Up().push(x)
        up, got, at = F.Up(), [], 0
        for n in self.pieces(len(x), 2):
            got.append(up.push(x[at:at + n]))
            at += n
        np.testing.assert_array_equal(np.concatenate(got), whole_up)
        whole_down = F.Down().push(whole_up)
        down, got, at = F.Down(), [], 0
        for n in self.pieces(len(whole_up), 3):
            got.append(down.push(whole_up[at:at + n]))
            at += n
        np.testing.assert_array_equal(np.concatenate(got), whole_down)

    def test_each_way_delays_by_half_the_filter(self):
        x = np.zeros(400)
        x[100] = 1.0
        y = F.Up().push(x)
        self.assertEqual(len(y), 3 * len(x))
        self.assertEqual(int(np.argmax(y)), 3 * 100 + F.DELAY_OUT)
        z = np.zeros(1200)
        z[300] = 1.0
        d = F.Down().push(z)
        self.assertEqual(len(d), 400)
        self.assertEqual(int(np.argmax(d)), 100 + F.DELAY_OUT // 3)


class AgainstSoxr(unittest.TestCase):
    """The bound, named before any mix ran: 100 dB both ways on telephone-band input, less half a second at each end
    where soxr's one-shot start and flush differ from a stream's. Both filters pass that band flat; the gap left is
    the transition bands' and the arithmetic's."""

    def test_up_and_down_are_within_100_db_of_soxr_on_telephone_band_noise(self):
        for seed in (4, 5, 6):
            x = telephone_band(20.0, seed)
            up = F.sdr_up(x)
            down = F.sdr_down(F.soxr_up(x))
            self.assertGreaterEqual(up, F.BOUND_DB, f"seed {seed}: up {up:.1f} dB")
            self.assertGreaterEqual(down, F.BOUND_DB, f"seed {seed}: down {down:.1f} dB")

    def test_a_phase_out_of_order_is_far_outside_the_bound(self):
        x = telephone_band(5.0, 7)
        h = F.taps()
        bad = F.Up(h[np.r_[1:F.N_TAPS, 0]])
        self.assertLess(F.sdr_up(x, bad.push(x)), 40.0)

    def test_the_whole_item_is_held_less_its_ends_and_the_ends_alone_are_farther(self):
        x = telephone_band(5.0, 8)
        self.assertLess(F.sdr_up(x, edge_s=0), F.sdr_up(x))


FAKE = '''import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import numpy as np
import blob
import fir as F
a = dict(zip(sys.argv[4::2], sys.argv[5::2]))
assert sys.argv[3] == "isolator-fir", sys.argv
for line in Path(a["--list"]).read_text().splitlines():
    if not line.strip():
        continue
    i16, i48, out = line.split()
    x16, x48 = np.fromfile(i16, np.float32), np.fromfile(i48, np.float32)
    up, down = F.Up().push(x16), F.Down().push(x48)
    if "ZEROS" in sys.argv[0]:
        down = np.zeros_like(down)
    blob.save(Path(out), {"up": up.astype(np.float32), "down": down.astype(np.float32)})
'''


class Gpu(unittest.TestCase):
    """fir.py gpu over a set, `voxasr-cuda-check isolator-fir` faked by the float64 reading itself."""

    def setUp(self):
        import sys
        import tempfile
        from pathlib import Path

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        here = Path(F.__file__).resolve().parent
        audio = d / "set" / "audio"
        audio.mkdir(parents=True)
        sys.path.insert(0, str(here.parent / "fixtures"))
        from audio import mulaw_encode

        rng = np.random.default_rng(9)
        rows = []
        for i in range(2):
            (audio / f"item-{i}.ulaw").write_bytes(mulaw_encode(rng.normal(0, 0.1, 8000 * 3).astype(np.float32)))
            rows.append(f'{{"id": "item-{i}"}}')
        (d / "set" / "rows.jsonl").write_text("\n".join(rows) + "\n")
        self.set = d / "set"
        for name in ("fake.py", "ZEROS.py"):
            (d / name).write_text(FAKE)
            b = d / name.replace(".py", "")
            b.write_text(f"#!/bin/sh\nexec {sys.executable} -I {d / name} {here.parent / 'cuda'} {here} \"$@\"\n")
            b.chmod(0o755)
        self.d = d

    def test_the_readings_own_output_passes_and_a_silent_down_fir_fails(self):
        good = F.gpu_report(self.d / "fake", "eotbench", self.set, None, self.d / "work")
        self.assertTrue(good["pass"], good)
        self.assertEqual(good["items"], 2)
        bad = F.gpu_report(self.d / "ZEROS", "eotbench", self.set, None, self.d / "work2")
        self.assertFalse(bad["pass"], bad)
        self.assertGreaterEqual(bad["up_min_db"], F.BOUND_DB)
