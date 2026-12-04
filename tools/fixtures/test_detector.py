"""How often the detector hears speech where the caller has none. Standard library only.

    python3 -I -m unittest discover -s tools/fixtures -p "test_*.py"
"""

import unittest

import detector


class FalseOn(unittest.TestCase):
    def test_detected_speech_outside_the_callers_counts_against_the_silence_it_falls_in(self):
        truth = [(1_000, 2_000), (5_000, 6_000)]
        detected = [(500, 2_200), (3_000, 3_400), (5_000, 6_000)]
        # On outside the truth: 500 to 1,000, 2,000 to 2,200 and 3,000 to 3,400; the silence is 10 s less 2 s.
        self.assertEqual(detector.false_on(detected, truth, 10_000), (1_100, 8_000))

    def test_speech_past_the_end_counts_only_up_to_it(self):
        self.assertEqual(detector.false_on([(9_500, 11_000)], [], 10_000), (500, 10_000))

    def test_overlapping_truth_stretches_are_one_silence(self):
        self.assertEqual(detector.false_on([], [(0, 1_000), (500, 2_000)], 4_000), (0, 2_000))

    def test_the_live_state_is_on_from_a_frame_at_half_until_one_under_0_35_however_short(self):
        # 32 ms frames: on at frame 1 (0.5), held through 0.35, off at frame 4 (0.3); a lone 0.9 at frame 6 is on
        # for one frame; 0.49 never starts speech.
        probs = [0.1, 0.5, 0.9, 0.35, 0.3, 0.49, 0.9, 0.2, 0.6]
        self.assertEqual(detector.live(probs), [(32, 128), (192, 224), (256, 288)])

    def test_rates_add_over_items_by_their_time(self):
        self.assertEqual(detector.rate([(100, 1_000), (900, 3_000)]), 0.25)
        self.assertIsNone(detector.rate([]))


class Items(unittest.TestCase):
    def test_a_list_keeps_only_its_eot_bench_rows(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "audio").mkdir()
            rows = []
            for i in range(3):
                (root / "audio" / f"r{i}.ulaw").write_bytes(bytes(800))
                rows.append({"id": f"r{i}", "duration_ms": 100, "silence_spans": []})
            (root / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual([i[0] for i in detector.items("eotbench", root, None)], ["r0", "r1", "r2"])
            self.assertEqual([i[0] for i in detector.items("eotbench", root, {"r2", "r0"})], ["r0", "r2"])


class EotBenchRows(unittest.TestCase):
    """An eot-bench row's labelled silences (seconds) and the speech they leave, in ms."""

    def test_the_speech_between_labelled_silences_is_the_rest_of_the_row(self):
        silent = [(1200, 1500), (2000, 2310)]
        self.assertEqual(detector.speech_between(silent, 2310), [(0, 1200), (1500, 2000)])
        self.assertEqual(detector.speech_between(silent, 3000), [(0, 1200), (1500, 2000), (2310, 3000)])
        self.assertEqual(detector.speech_between([(0, 100)], 500), [(100, 500)])
        # Out of order and overlapping, one inside another: one silence from 1,000 to 1,600.
        self.assertEqual(detector.speech_between([(1300, 1600), (1000, 1400)], 2000), [(0, 1000), (1600, 2000)])
        self.assertEqual(detector.speech_between([(1200, 1400), (1000, 1600)], 2000), [(0, 1000), (1600, 2000)])

    def test_silences_are_the_rows_spans_in_ms_of_either_label(self):
        row = {"silence_spans": [{"start": 1.2, "end": 1.5, "label": "hold"}, {"start": 2.0, "end": 2.31, "label": "eot"}]}
        self.assertEqual(detector.silences(row), [(1200, 1500), (2000, 2310)])
        with self.assertRaises(ValueError):
            detector.silences({"silence_spans": [{"start": 0.0, "end": 1.0, "label": "maybe"}]})


if __name__ == "__main__":
    unittest.main()
