"""stream.py's rules over a set and stream_compare.py's bounds, on constructed values, without the package or a card.

    python3 -I -m unittest discover -s tools/isolator -p "test_*.py"
"""

import math
import sys
import unittest

import numpy as np

import items
import reading as R
import stream as S
import stream_compare as SC

U = 2.0 ** -24


def run(item: str, plain: bool, margin: float, decoder_pass: bool = True, fades=(1.0,), shifted=False) -> dict:
    """One compare row: ours `margin` dB from the fp32 run's 60, its decoder gate, its crossfades' margins."""
    r = {"ours_db": 60.0 + margin, "fp32_db": 60.0, "pass": margin >= 0,
         "decoder": {"ours_median": 0.001, "fp32_median": 0.002, "pass": decoder_pass, "frame_pass": True}}
    if not plain:
        r["crossfade"] = {"whole": [{"at": 400 + 600 * i, "ours_db": 60.0 + m, "fp32_db": 60.0}
                                    for i, m in enumerate(fades)], "share_pass": True}
    return {"item": item, "plain": plain, "shifted": shifted, "ours": r}


def rows() -> list[dict]:
    """12 items, each plain (margin 1) and windowed (margin 1), every gate passing."""
    out = []
    for i in range(12):
        for plain in (True, False):
            out.append(run(f"item-{i}", plain, 1.0))
    return out


class Summary(unittest.TestCase):
    def test_every_rule_passes_on_a_passing_set_and_the_gate_counts_every_run(self):
        s = S.summary(rows(), "ours")
        self.assertTrue(s["pass"], s)
        self.assertEqual(s["decoder"]["items"], 24)
        self.assertEqual(s["output"]["items"], 12)

    def test_the_output_median_at_0_passes_and_just_under_fails(self):
        for margins, passes in (([-1.0, 0.0, 1.0], True), ([-1.0, -1e-9, 1.0], False)):
            r = [run(f"w{i}", False, m) for i, m in enumerate(margins)]
            self.assertEqual(S.summary(r, "ours")["output"]["pass"], passes, margins)

    def test_one_failing_decoder_run_of_24_fails_the_gate_plain_or_windowed(self):
        for plain in (True, False):
            r = rows()
            bad = next(x for x in r if x["item"] == "item-5" and x["plain"] == plain)
            bad["ours"]["decoder"]["pass"] = False
            s = S.summary(r, "ours")
            self.assertFalse(s["decoder"]["pass"], f"plain {plain}")
            self.assertEqual(s["decoder"]["failing"], [["item-5", "plain" if plain else "windows", False]])

    def test_the_crossfades_median_at_0_passes_and_just_under_fails(self):
        for fades, passes in (((-2.0, 0.0, 3.0), True), ((-2.0, -1e-9, 3.0), False)):
            r = [run("w", False, 1.0, fades=fades)]
            self.assertEqual(S.summary(r, "ours")["crossfades"]["pass"], passes, fades)

    def test_the_plain_median_at_0_passes_and_just_under_fails_and_the_worst_is_stated(self):
        for margins, passes in (([-1.0, 0.0, 1.0], True), ([-1.0, -1e-9, 1.0], False)):
            r = [run(f"p{i}", True, m) for i, m in enumerate(margins)]
            plain = S.summary(r, "ours")["plain"]
            self.assertEqual(plain["pass"], passes, margins)
            self.assertEqual(plain["worst"], ["p0", False, -1.0])

    def test_a_failing_shifted_run_listed_before_its_items_passing_matched_run_fails_the_gates(self):
        # The decoder gate and rule 2b by item alone would keep the later, passing row of each item.
        for plain in (True, False):
            bad = run("a", plain, 1.0, decoder_pass=False, shifted=True)
            bad["ours"]["decoder"]["frame_pass"] = False
            bad["ours"]["decoder"]["largest_over_bound"] = 1.2
            good = run("a", plain, 1.0)
            good["ours"]["decoder"]["largest_over_bound"] = 0.5
            s = S.summary([bad, good, run("b", not plain, 1.0)], "ours")
            kind = "plain" if plain else "windows"
            self.assertEqual((s["decoder"]["items"], s["decoder"]["pass"]), (3, False), f"plain {plain}")
            self.assertEqual(s["decoder"]["failing"], [["a", kind, True]], f"plain {plain}")
            self.assertEqual((s["decoder_frames"]["pass"], s["decoder_frames"]["failing"]), (False, [["a", kind, True]]))
            self.assertEqual(s["decoder_frames"]["worst"], [["a", kind, True], 1.2])
            self.assertFalse(s["pass"])

    def test_an_items_two_phases_are_two_runs_of_the_output_and_the_plain_rules(self):
        # By item alone the later phase would stand for both: +1 and -1, a median of 0. By item and phase: -3, +1
        # and -1, a median of -1.
        for plain in (True, False):
            r = [run("a", plain, -3.0), run("a", plain, 1.0, shifted=True), run("b", plain, -1.0)]
            s = S.summary(r, "ours")["plain" if plain else "output"]
            self.assertEqual((s["median_db"], s["pass"]), (-1.0, False), f"plain {plain}")
            self.assertEqual(s["worst"], ["a", False, -3.0], f"plain {plain}")


class Verdicts(unittest.TestCase):
    def test_a_runs_output_passes_at_the_fp32_runs_ratio_and_fails_just_under(self):
        self.assertTrue(S.output_pass(60.0, 60.0))
        self.assertFalse(S.output_pass(60.0 - 1e-9, 60.0))

    def test_the_decoder_gate_passes_at_an_equal_median_frame_and_fails_just_over(self):
        fp32 = np.array([1.0, 2.0, 3.0])
        self.assertTrue(S.decoder_gate(np.array([0.5, 2.0, 9.0]), fp32)["pass"])
        g = S.decoder_gate(np.array([0.5, 2.0 + 1e-9, 9.0]), fp32)
        self.assertFalse(g["pass"])
        self.assertAlmostEqual(g["farther_share"], 2 / 3)


class FrameBound(unittest.TestCase):
    def test_every_frame_may_be_three_times_the_fp32_runs_largest_and_no_more(self):
        fp32 = np.array([1.0, 2.0, 3.0])
        self.assertTrue(S.decoder_gate(np.array([0.5, 1.0, 9.0]), fp32)["frame_pass"])
        g = S.decoder_gate(np.array([0.5, 1.0, 9.0 + 1e-9]), fp32)
        self.assertFalse(g["frame_pass"])
        self.assertAlmostEqual(g["largest_over_bound"], (9.0 + 1e-9) / 9.0)

    def test_the_worst_frame_is_named_by_its_own_number_when_silent_frames_are_left_out(self):
        g = S.decoder_gate(np.array([0.1, 0.9, 0.2]), np.array([1.0, 1.0, 1.0]), np.array([4, 7, 9]))
        self.assertEqual(g["largest_frame"], 7)

    def test_one_run_past_the_frame_bound_fails_the_set_plain_or_windowed(self):
        for plain in (True, False):
            r = rows()
            for x in r:
                x["ours"]["decoder"]["frame_pass"] = True
            bad = next(x for x in r if x["item"] == "item-3" and x["plain"] == plain)
            bad["ours"]["decoder"]["frame_pass"] = False
            s = S.summary(r, "ours")
            self.assertFalse(s["decoder_frames"]["pass"], f"plain {plain}")
            self.assertEqual(s["decoder_frames"]["failing"], [["item-3", "plain" if plain else "windows", False]])
            self.assertEqual(s["decoder_frames"]["runs"], 24)


class PerFrame(unittest.TestCase):
    def test_a_frame_is_its_160_samples_and_a_silent_one_is_left_out(self):
        ref = np.concatenate([np.ones(160), np.zeros(160), 2 * np.ones(160)])
        other = ref + 0.01
        got = S.per_frame(ref, other, [0, 1, 2])
        self.assertEqual(len(got), 2)
        self.assertAlmostEqual(got[0], 10 * math.log10(1 / 1e-4))
        self.assertAlmostEqual(got[1], 10 * math.log10(4 / 1e-4))


class Bounds(unittest.TestCase):
    """Each bound at a value worked by hand: an error of 0.9 of it passes, 1.5 of it fails."""

    def edges(self, rule, exact, bound):
        self.assertTrue(rule(exact + 0.9 * bound)["pass"])
        self.assertFalse(rule(exact + 1.5 * bound)["pass"])

    def test_an_fp32_product_of_cancelling_terms_holds_k_plus_1_roundings_of_them(self):
        # 64 terms of magnitude 1 summing to 0: (k + 1) (2^-24 64 + 2^-126).
        k = 64
        x, m = np.ones((1, k)), np.where(np.arange(k) % 2 == 0, 1.0, -1.0)[None, :]
        bound = (k + 1) * (U * k + SC.TINY)
        self.edges(lambda g: SC.fp32_product(np.array([[g]]), x, m), 0.0, bound)

    def test_the_correction_holds_16_roundings_of_its_terms(self):
        # S = 1, r0 = atanh(0.5): the mask's real part is 1, everything else 0; the real part's terms are 1.
        spec = np.array([[1.0, 0.0]])
        raw = np.array([[math.atanh(0.5), 0.0, 0.0, 0.0]])
        exact = R.correction(spec, raw)
        np.testing.assert_allclose(SC.correction_terms(spec, raw), [[1.0, 0.0]], atol=1e-15)
        bound = 16 * U * 1.0 + SC.TINY

        def rule(g):
            got = exact.copy()
            got[0, 0] = g
            return SC.correction_rule(got, spec, raw)

        self.edges(rule, exact[0, 0], bound)

    def test_the_decoder_input_holds_2048_roundings_of_its_terms_where_it_cancels(self):
        # x alternating +1 and -1 (mean 0, variance 1), scale 1, shift 0, g 1; b cancels element 0's output.
        x = np.where(np.arange(512) % 2 == 0, 1.0, -1.0)[None, :]
        inv = 1 / math.sqrt(1 + R.EPS)
        g, b = np.ones(512), np.zeros(512)
        b[0] = -inv
        exact = R.decoder_in(x, np.ones(512), np.zeros(512), g, b)
        terms = SC.dec_in_terms(x, np.ones(512), np.zeros(512), g, b)
        # |x| + the mean |y|, through the norm, plus |b|: 3 inv at element 0.
        self.assertAlmostEqual(terms[0, 0], 3 * inv, places=12)
        self.assertLess(abs(exact[0, 0]), 1e-15)
        bound = 2048 * U * 3 * inv

        def rule(v):
            got = exact.copy()
            got[0, 0] = v
            return SC.dec_in_rule(got, exact, terms)

        self.edges(rule, exact[0, 0], bound)

    def test_the_release_holds_2_roundings_of_its_terms_where_input_and_change_cancel(self):
        # One frame at the stream's start: output sample 0 is the frame's sample 1024, where the window is 1. An
        # input of 1 and a change of -1 cancel; the terms are |x| + 2 |q| + 5 |frame| / env + 5 |q| = 13.
        frame = np.zeros(R.N_FFT)
        frame[R.N_FFT // 2] = -1.0
        audio = np.ones(4)
        want, terms = SC.released_exact(audio, {0: frame}, 0, 1)
        self.assertAlmostEqual(want[0], 0.0, places=15)
        self.assertAlmostEqual(terms[0], 13.0, places=12)
        bound = 2 * U * 13 + SC.TINY
        self.edges(lambda v: SC.release_rule(np.array([v]), audio, {0: frame}, 0), 0.0, bound)


if __name__ == "__main__":
    unittest.main()


class SwapCopy(unittest.TestCase):
    """The swap's history copy alone (the records at a step whose window ends): the main lane's first 200 slots,
    keys and values, hold the crossfade lane's 200 slot for slot."""

    def records(self, shift: int) -> dict:
        rng = np.random.default_rng(5)
        fade = {kv: rng.normal(size=(2, 3, 200, 4)).astype(np.float32) for kv in ("k", "v")}
        main = {}
        for kv, f in fade.items():
            m = rng.normal(size=(2, 3, 200, 4)).astype(np.float32)
            m[:, :, shift:] = f[:, :, : 200 - shift]
            main[kv] = m
        return {f"f598.swap.fade_{kv}": fade[kv] for kv in fade} | {f"f598.swap.main_{kv}": main[kv] for kv in main}

    def test_a_copy_slot_for_slot_passes(self):
        got = SC.swap_stages(self.records(0))
        self.assertEqual(sorted(got), ["f598.swap.k", "f598.swap.v"])
        self.assertTrue(all(v["pass"] for v in got.values()), got)

    def test_a_copy_one_slot_off_fails_both(self):
        got = SC.swap_stages(self.records(1))
        self.assertFalse(any(v["pass"] for v in got.values()), got)


class SwapCopyFp8(unittest.TestCase):
    """The swap's copy of an FP8 history: codes and each slot's scale, both held slot for slot, and an FP8 run's
    records without the scales fail rather than pass unchecked."""

    def records(self, scales_moved: bool) -> dict:
        rng = np.random.default_rng(7)
        out = {}
        for kv in ("k", "v"):
            codes = rng.integers(0, 127, size=(2, 3, 200, 4)).astype(np.float32)
            scales = rng.uniform(0.01, 1, size=(2, 3, 200)).astype(np.float32)
            out[f"f598.swap.fade_{kv}"], out[f"f598.swap.main_{kv}"] = codes, codes.copy()
            out[f"f598.swap.fade_{kv}_scale"] = scales
            out[f"f598.swap.main_{kv}_scale"] = scales.copy() if scales_moved else rng.uniform(0.01, 1, (2, 3, 200))
        return out

    def test_codes_and_scales_moved_pass(self):
        got = SC.swap_stages(self.records(True), "fp8")
        self.assertEqual(sorted(got), ["f598.swap.k", "f598.swap.k_scale", "f598.swap.v", "f598.swap.v_scale"])
        self.assertTrue(all(v["pass"] for v in got.values()), got)

    def test_codes_moved_without_their_scales_fail(self):
        got = SC.swap_stages(self.records(False), "fp8")
        self.assertTrue(got["f598.swap.k"]["pass"])
        self.assertFalse(got["f598.swap.k_scale"]["pass"] or got["f598.swap.v_scale"]["pass"], got)

    def test_an_fp8_run_without_scale_records_fails(self):
        rec = {k: v for k, v in self.records(True).items() if not k.endswith("_scale")}
        got = SC.swap_stages(rec, "fp8")
        self.assertFalse(all(v["pass"] for v in got.values()), got)


class PackageCommand(unittest.TestCase):
    """stream.py package reads its clip through this directory's capture.py, not tools/cuda's: the clip is written as the item's input before the model loads
    (here it cannot, its checkpoint missing)."""

    def test_the_clip_is_read_and_written_before_the_model_loads(self):
        import subprocess
        import tempfile
        from pathlib import Path

        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as d:
            clip = Path(d) / "x.ulaw"
            clip.write_bytes(bytes(range(256)) * 32)
            r = subprocess.run([sys.executable, "-I", str(here / "stream.py"), "package", "--clip", str(clip), "--out",
                                str(Path(d) / "item"), "--checkpoint", str(Path(d) / "missing"), "--device", "cpu"],
                               capture_output=True, text=True, timeout=300)
            self.assertNotIn("cannot import name", r.stderr)
            self.assertTrue((Path(d) / "item" / "input.f32").exists(), r.stderr[-2000:])


class Pushes(unittest.TestCase):
    """The pushes stream.py hands the package: a tick's 960 samples at 2 frames a step; at 4, two ticks' a push,
    the matched phase's first push a tick longer."""

    def test_each_pattern_and_its_sum(self):
        self.assertEqual(S.pushes(5000, 2, False), [960] * 5 + [200])
        self.assertEqual(S.pushes(9000, 4, False), [2880, 1920, 1920, 1920, 360])
        self.assertEqual(S.pushes(5000, 4, True), [1920, 1920, 1160])
        for args in ((123457, 2, False), (123457, 4, False), (123457, 4, True)):
            self.assertEqual(sum(S.pushes(*args)), args[0])


class OursOnAnItem(unittest.TestCase):
    """A run of ours on an item takes the item's own history, frames a step and phase, whatever the runtime's
    defaults."""

    def test_an_items_flags_are_its_history_block_and_phase(self):
        self.assertEqual(items.ours_flags({}), ["--history", "bf16", "--frames", "2"])
        self.assertEqual(items.ours_flags({"history": "fp8", "block": 4, "shifted": True}),
                         ["--history", "fp8", "--frames", "4", "--shifted"])
        self.assertEqual(items.ours_flags({"history": "bf16", "block": 4, "shifted": False}),
                         ["--history", "bf16", "--frames", "4"])


class Scripts(unittest.TestCase):
    """capture.py and stream.py start under python -I from another directory, where neither's own directory is on
    the path: each puts it there before importing its neighbours."""

    def test_each_script_starts(self):
        import subprocess
        from pathlib import Path

        here = Path(__file__).resolve().parent
        for script in ("capture.py", "stream.py"):
            r = subprocess.run([sys.executable, "-I", str(here / script), "--help"], capture_output=True, text=True,
                               timeout=120, cwd="/")
            self.assertEqual(r.returncode, 0, f"{script}: {r.stderr[-1500:]}")
