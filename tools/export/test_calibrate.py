"""calibrate.py takes LibriSpeech's dev sets only, never a set the word error rates are scored on: a manifest
naming any other set is refused before anything is read from it. Its draw
is the shipped one unless --seed moves it, and --lookahead takes one of the
package's lookaheads.

    python -m unittest discover -s tools/export
"""

import json
import random
import tempfile
import unittest
from pathlib import Path

import calibrate


class Refusal(unittest.TestCase):
    def run_with(self, sets, *extra):
        with tempfile.TemporaryDirectory() as d:
            manifest = Path(d) / "manifest.jsonl"
            manifest.write_text("".join(json.dumps({"id": f"u{i}", "set": s, "text": "", "samples": 1,
                                                    "s16": "x.s16", "ulaw": "x.ulaw"}) + "\n"
                                        for i, s in enumerate(sets)))
            (Path(d) / "meta.json").write_text(json.dumps({"lookaheads": [{"lookahead_ms": 160, "right": 1}]}))
            calibrate.main(["--package", d, "--manifest", str(manifest), "--decoded", d, "--out", d,
                            "--checkpoint", str(Path(d) / "none.nemo"), *extra])

    def test_a_test_set_utterance_is_refused(self):
        for other in ("test-clean", "test-other", "other-set"):
            with self.assertRaises(SystemExit) as e:
                self.run_with(["dev-clean", other, "dev-other"])
            self.assertIn("dev-clean, dev-other only", str(e.exception), other)

    def test_a_lookahead_the_package_lacks_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            self.run_with(["dev-clean", "dev-other"], "--lookahead", "80")
        self.assertIn("no 80 ms lookahead", str(e.exception))


class Draw(unittest.TestCase):
    def test_seed_0_is_the_shipped_draw(self):
        a, b = calibrate.draw(160, 0), random.Random(160)
        self.assertEqual([a.random() for _ in range(5)], [b.random() for _ in range(5)])

    def test_another_seed_draws_otherwise_and_the_same_again(self):
        self.assertNotEqual(calibrate.draw(160, 1).random(), calibrate.draw(160, 0).random())
        self.assertEqual(calibrate.draw(160, 1).random(), calibrate.draw(160, 1).random())


class Fleurs(unittest.TestCase):
    """--fleurs draws FLEURS_PER windows of each configuration in each encoding
    per lookahead the release lists, each a dev.tsv recording by file name and
    a window its length holds."""

    def windows(self, seed=0):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "config.json").write_text(json.dumps({"encoder_config": {
                "subsampling_factor": 8, "supported_num_lookahead_tokens": [3, 0, 6, 13]}}))
            (d / "processor_config.json").write_text(json.dumps({"feature_extractor": {
                "hop_length": 160, "sampling_rate": 16000}}))
            self.lengths = {}
            for c in calibrate.FLEURS:
                (d / c).mkdir()
                rows = []
                for i in range(30):
                    file, n = f"{c}{i}.wav", 16000 * (1 + i % 7)
                    self.lengths[file] = n
                    rows.append("\t".join([str(i), file, "raw", "text", "w o r d s", str(n), "FEMALE"]))
                (d / c / "dev.tsv").write_text("\n".join(rows) + "\n")
            out = d / "windows.json"
            calibrate.main(["--fleurs", str(d), "--release", str(d), "--out", str(out), "--seed", str(seed)])
            return json.loads(out.read_text())

    def test_each_lookahead_has_12_of_each_configuration_and_encoding(self):
        w = self.windows()
        self.assertEqual(sorted(w["lookaheads"], key=int), ["80", "320", "560", "1120"])
        for ms, records in w["lookaheads"].items():
            for c in calibrate.FLEURS:
                for audio in calibrate.AUDIO:
                    got = [r for r in records if r["set"] == c and r["audio"] == audio]
                    self.assertEqual(len(got), 12, (ms, c, audio))
                    self.assertEqual(len({r["id"] for r in got}), 12, (ms, c, audio))
                    self.assertTrue(all(r["id"].startswith(c) for r in got), (ms, c, audio))

    def test_each_window_is_inside_its_recording(self):
        w = self.windows()
        for ms, records in w["lookaheads"].items():
            right = {80: 0, 320: 3, 560: 6, 1120: 13}[int(ms)]
            shift = 8 * (right + 1)
            framing = calibrate.streaming.Framing(first=shift, window=shift + 9, shift=shift, frames=right + 1)
            for r in records:
                n = framing.windows_for(framing.cut(self.lengths[r["id"]], 160))
                self.assertTrue(0 <= r["window"] < max(1, n), (ms, r, n))

    def test_the_draw_is_the_seeds(self):
        self.assertEqual(self.windows(0), self.windows(0))
        self.assertNotEqual(self.windows(0)["lookaheads"], self.windows(1)["lookaheads"])


if __name__ == "__main__":
    unittest.main()
