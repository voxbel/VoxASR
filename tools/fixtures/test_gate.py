"""The level gate's offline rule: frames well under the caller's learnt level
count as silence for the detector's speech state. Frame sequences built here, so the levels are known. numpy
only.

    python3 -I -m unittest discover -s tools/fixtures -p "test_*.py"
"""

import json
import math
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import gate

FIXTURE = Path(__file__).resolve().parents[2] / "crates/engine/tests/fixtures/gate.json"

RULE = gate.Rule(margin_db=10.0, percentile=90.0, window_ms=5_000)


def frames(*runs: tuple[int, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """(probabilities, levels) from runs of (frames, probability, dBov)."""
    probs = np.concatenate([np.full(n, p) for n, p, _ in runs])
    levels = np.concatenate([np.full(n, db) for n, _, db in runs])
    return probs, levels


# Frames a run's smoothed level takes to settle at the run's own: the mean power of the last SMOOTH frames.
SETTLE = gate.SMOOTH


def gated_run(got: np.ndarray, start: int, n: int) -> np.ndarray:
    """Which frames of a run were silenced."""
    return got[start: start + n] == 0.0


class Rule(unittest.TestCase):
    def test_a_quieter_second_voice_counts_as_silence(self):
        probs, levels = frames((60, 0.9, -26.0), (20, 0.1, -60.0), (40, 0.9, -40.0))
        got = gate.gated(probs, levels, RULE)
        np.testing.assert_array_equal(got[:60], probs[:60])
        self.assertTrue(gated_run(got, 80, 40).all(), "the voice 14 dB under the caller was heard")

    def test_the_callers_own_speech_never_does(self):
        rng = np.random.default_rng(3)
        levels = -26.0 + rng.uniform(-7.0, 3.0, 400)
        probs = np.full(400, 0.9)
        np.testing.assert_array_equal(gate.gated(probs, levels, RULE), probs)

    def test_a_gap_between_words_shorter_than_the_smoothing_is_not_silenced(self):
        # 256 ms nearly silent between two words, Silero holding speech through it at 0.4: the level over the
        # last 512 ms stays within the margin, so the hold stands.
        probs, levels = frames((60, 0.9, -26.0), (8, 0.4, -60.0), (20, 0.9, -26.0))
        np.testing.assert_array_equal(gate.gated(probs, levels, RULE), probs)

    def test_a_voice_is_judged_on_its_level_over_the_last_512_ms(self):
        # Straight after the caller, the smoothed level still holds the caller's power: the quieter voice is
        # silenced only once its own frames fill most of the 16.
        probs, levels = frames((60, 0.9, -26.0), (40, 0.9, -45.0))
        got = gate.gated(probs, levels, RULE)
        quiet = gated_run(got, 60, 40)
        self.assertFalse(quiet[:SETTLE // 2].any(), "silenced before its frames could set the level")
        self.assertTrue(quiet[SETTLE:].all())

    def test_no_gate_before_the_caller_has_spoken(self):
        probs, levels = frames((gate.MIN_FRAMES - 1, 0.9, -45.0), (30, 0.9, -26.0), (30, 0.9, -45.0))
        got = gate.gated(probs, levels, RULE)
        np.testing.assert_array_equal(got[:gate.MIN_FRAMES - 1], probs[:gate.MIN_FRAMES - 1])
        self.assertTrue((got[-10:] == 0.0).all())

    def test_a_voice_just_inside_the_margin_is_heard_and_just_outside_is_not(self):
        inside = frames((60, 0.9, -26.0), (40, 0.9, -35.9))
        np.testing.assert_array_equal(gate.gated(*inside, RULE), inside[0])
        outside = frames((60, 0.9, -26.0), (40, 0.9, -36.1))
        self.assertTrue(gated_run(gate.gated(*outside, RULE), 60 + SETTLE, 40 - SETTLE).all())

    def test_the_level_is_learnt_from_the_window_only(self):
        window = RULE.window_ms // gate.FRAME_MS
        probs, levels = frames((60, 0.9, -26.0), (window + 1, 0.1, -70.0), (40, 0.9, -40.0))
        got = gate.gated(probs, levels, RULE)
        # Nothing heard for longer than the window: no level, no gate, until the quieter voice teaches one.
        np.testing.assert_array_equal(got[-40:], probs[-40:])

    def test_gated_frames_do_not_teach_the_level(self):
        probs, levels = frames((30, 0.9, -26.0), (100, 0.9, -45.0), (40, 0.9, -34.0))
        got = gate.gated(probs, levels, RULE)
        self.assertTrue(gated_run(got, 30 + SETTLE, 100 - SETTLE).all())
        np.testing.assert_array_equal(got[-20:], probs[-20:])

    def test_a_high_percentile_follows_the_louder_voice(self):
        # Caller and colleague take turns within the window, a pause between; the 90th percentile stays at the
        # caller's level. The caller's first frame after a pause carries the pause's power in its 512 ms, 12 dB
        # under its own, so under a 10 dB margin it may go; from the second on it is heard.
        runs = []
        for _ in range(4):
            runs += [(30, 0.9, -26.0), (20, 0.1, -70.0), (40, 0.9, -42.0), (20, 0.1, -70.0)]
        probs, levels = frames(*runs)
        got = gate.gated(probs, levels, RULE)
        for k in range(4):
            caller, colleague = 110 * k, 110 * k + 50
            np.testing.assert_array_equal(got[caller + 1: caller + 30], probs[caller + 1: caller + 30],
                                          f"caller run {k}")
            self.assertTrue(gated_run(got, colleague, 40).all(), f"colleague run {k}")

    def test_the_level_is_the_rules_percentile_of_the_frames_heard(self):
        # 20 frames at -20 dBov, then 120 at -29.5, all heard, a pause before each run so the window holds the
        # two levels alone. Its 90th percentile is -20 and its 80th -29.5, so a voice at -37 is silenced under
        # the first and heard under the second.
        rule = gate.Rule(10.0, 90.0, 10_000)
        runs = [(20, 0.9, -20.0), (20, 0.1, -80.0), (SETTLE + 120, 0.9, -29.5), (20, 0.1, -80.0), (40, 0.9, -37.0)]
        probs, levels = frames(*runs)
        at_90 = gate.gated(probs, levels, rule)
        at_80 = gate.gated(probs, levels, gate.Rule(10.0, 80.0, 10_000))
        low = 40 + SETTLE
        for got in (at_90, at_80):
            np.testing.assert_array_equal(got[low: low + 120], probs[low: low + 120], "the run at -29.5")
        self.assertTrue(gated_run(at_90, len(probs) - 20, 20).all(), "under the 90th percentile")
        np.testing.assert_array_equal(at_80[-20:], probs[-20:], "under the 80th percentile")

    def test_silenced_frames_stay_out_of_a_low_percentile(self):
        # Under a median, frames the gate silenced would pull the level down to theirs if they were learnt.
        rule = gate.Rule(10.0, 50.0, 5_000)
        probs, levels = frames((30, 0.9, -26.0), (60, 0.9, -45.0), (30, 0.9, -40.0))
        got = gate.gated(probs, levels, rule)
        self.assertTrue(gated_run(got, 90 + SETTLE, 30 - SETTLE).all(), "the median learnt from silenced frames")

    def test_a_caller_who_drops_12_db_is_silenced_for_at_most_the_window_then_heard(self):
        # The gate learns only from frames it passes, so it relearns by forgetting: once the learnt frames leave
        # the window, it has no level and no gate.
        window = RULE.window_ms // gate.FRAME_MS
        probs, levels = frames((60, 0.9, -26.0), (2 * window, 0.9, -38.0))
        got = gate.gated(probs, levels, RULE)
        silenced = np.flatnonzero(got[60:] == 0.0)
        self.assertGreater(len(silenced), 0, "the drop was never gated")
        self.assertLessEqual(len(silenced), window)
        self.assertEqual(silenced[-1] - silenced[0] + 1, len(silenced), "heard, silenced and heard again")
        np.testing.assert_array_equal(got[60 + silenced[-1] + 1:], probs[60 + silenced[-1] + 1:])

    def test_the_smoothed_level_is_the_mean_power_of_the_last_frames(self):
        levels = np.array([-20.0, -30.0, -40.0] + [-50.0] * 20)
        got = gate.smoothed(levels)
        power = 10 ** (levels / 10)
        for f in (0, 2, 10, 22):
            want = 10 * math.log10(np.mean(power[max(0, f - gate.SMOOTH + 1): f + 1]))
            self.assertAlmostEqual(got[f], want, places=9, msg=f"frame {f}")

    def test_frame_levels_are_mean_square_in_dbov(self):
        t = np.arange(gate.FRAME * 3) / 16_000
        x = 0.1 * np.sin(2 * math.pi * 500 * t)
        x[gate.FRAME:2 * gate.FRAME] = 0.0
        got = gate.frame_levels(x)
        self.assertEqual(len(got), 3)
        self.assertAlmostEqual(got[0], 10 * math.log10(0.1 ** 2 / 2), delta=0.05)
        self.assertLess(got[1], -100.0)

    def test_the_percentile_is_numpys_linear_one(self):
        rng = np.random.default_rng(5)
        for n in (1, 2, 8, 37, 312):
            x = rng.uniform(-40.0, -20.0, n)
            for p in (0.0, 50.0, 80.0, 90.0, 95.0, 100.0):
                self.assertAlmostEqual(gate._percentile(sorted(x.tolist()), p), float(np.percentile(x, p)),
                                       places=12, msg=f"{n} levels, percentile {p}")

    def test_speech_off_counts_the_truth_speech_the_state_left_off(self):
        on = [(0, 500), (1_000, 1_200)]
        truth = [(100, 600), (900, 1_300)]
        self.assertEqual(gate.speech_off(on, truth, 1_500), (100 + 100 + 100, 500 + 400))



def lower_rank(sorted_levels: list[float], p: float) -> float:
    return sorted_levels[math.floor((len(sorted_levels) - 1) * p / 100.0)]


class Fixture(unittest.TestCase):
    """crates/engine/tests/fixtures/gate.json, which the engine's gate must match frame by frame."""

    def setUp(self):
        self.cases = json.loads(FIXTURE.read_text())

    @staticmethod
    def run_case(case: dict) -> list[bool]:
        amps = np.array(case["amplitudes"], dtype=np.float64)
        levels = 20.0 * np.log10(np.maximum(amps / 32_768.0, 10 ** (gate.FLOOR_DB / 20)))
        return gate.speaking(gate.gated(np.array(case["probs"]), levels, gate.Rule(**case["rule"])))

    def test_it_is_the_rules_output(self):
        for c, case in enumerate(self.cases):
            got = self.run_case(case)
            parted = [f for f, (g, w) in enumerate(zip(got, case["speaking"])) if g != w]
            self.assertEqual((len(got), parted), (len(case["speaking"]), []),
                             f"case {c}: frames that part; regenerate with gate.py fixture")

    def test_its_rank_cases_turn_on_interpolating_between_ranks(self):
        # Under the percentile's lower rank alone the speech state must part from the fixture's in every rank
        # case, or the engine could drop the interpolation and still match.
        ranks = [c for c, case in enumerate(self.cases) if case.get("ranks")]
        self.assertEqual(len(ranks), 3)
        with mock.patch.object(gate, "_percentile", lower_rank):
            for c in ranks:
                got = self.run_case(self.cases[c])
                self.assertTrue(any(g != w for g, w in zip(got, self.cases[c]["speaking"])),
                                f"case {c}: the lower rank gives the same speech state at every frame")


if __name__ == "__main__":
    unittest.main()
