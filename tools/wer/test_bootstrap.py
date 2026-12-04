"""bootstrap.py's paired WER difference.

    python -I -m unittest discover -s tools/wer -p "test_bootstrap.py"
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "bootstrap.py"
REFS = ["the cat sat on the mat", "a dog ran far away", "it rained all day long", "we went home early"]


def run(a: list[str], b: list[str], *extra: str) -> dict:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "m.jsonl").write_text("".join(json.dumps({"id": f"u{i}", "set": "s", "text": t}) + "\n"
                                           for i, t in enumerate(REFS)))
        for name, hyp in (("a", a), ("b", b)):
            (d / f"{name}.jsonl").write_text("".join(json.dumps({"id": f"u{i}", "finals": [h]}) + "\n"
                                                     for i, h in enumerate(hyp) if h is not None))
        out = subprocess.run([sys.executable, "-I", str(SCRIPT), str(d / "m.jsonl"), "s", str(d / "a.jsonl"),
                              str(d / "b.jsonl"), "--resamples", "500", *extra],
                             capture_output=True, text=True)
        if out.returncode:
            raise SystemExit(out.stderr.strip().splitlines()[-1])
        return json.loads(out.stdout)


class Paired(unittest.TestCase):
    words = sum(len(t.split()) for t in REFS)

    def test_the_same_transcripts_differ_by_nothing(self):
        r = run(REFS, REFS)
        self.assertEqual((r["difference"], r["ci95"]), (0.0, [0.0, 0.0]))

    def test_case_and_punctuation_are_not_errors(self):
        r = run(["The cat, sat on the mat.", *REFS[1:]], REFS)
        self.assertEqual(r["difference"], 0.0)

    def test_one_more_substitution_in_a_is_one_word_over_the_set(self):
        r = run(["the cat sat on the hat", *REFS[1:]], REFS)
        self.assertEqual(r["difference"], round(100 / self.words, 3))
        lo, hi = r["ci95"]
        self.assertTrue(0.0 <= lo <= r["difference"] <= hi, r)

    def test_the_difference_is_signed_a_minus_b(self):
        r = run(REFS, ["the cat sat on the hat", *REFS[1:]])
        self.assertEqual(r["difference"], -round(100 / self.words, 3))

    def test_an_utterance_missing_from_either_run_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            run([*REFS[:3], None], REFS)
        self.assertIn("missing", str(e.exception))


FIXTURE = json.loads((Path(__file__).resolve().parent / "fixtures" / "normalise.json").read_text(encoding="utf-8"))


class Normalise(unittest.TestCase):
    """norm is wer::normalise: the fixture crates/loadgen's tests read too."""

    def test_a_combining_mark_stays_inside_its_word(self):
        sys.path.insert(0, str(SCRIPT.parent))
        import bootstrap
        for case in FIXTURE["normalise"]:
            self.assertEqual(bootstrap.norm(case["text"]), case["words"], case["script"])

    def test_cer_counts_characters_with_spaces_dropped(self):
        sys.path.insert(0, str(SCRIPT.parent))
        import bootstrap
        f = FIXTURE["cer"]
        r, h = bootstrap.chars(bootstrap.norm(f["reference"])), bootstrap.chars(bootstrap.norm(f["hypothesis"]))
        self.assertEqual((len(r), bootstrap.dist(r, h)),
                         (f["characters"], f["substitutions"] + f["deletions"] + f["insertions"]))


class Characters(unittest.TestCase):
    def test_chars_gives_cer_differences(self):
        refs = ["今日は良い天気です", "雨が降る"]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "m.jsonl").write_text("".join(json.dumps({"id": f"u{i}", "set": "s", "text": t}) + "\n"
                                               for i, t in enumerate(refs)))
            for name, hyp in (("a", ["今日はいい天気でした", refs[1]]), ("b", refs)):
                (d / f"{name}.jsonl").write_text("".join(json.dumps({"id": f"u{i}", "finals": [h]}) + "\n"
                                                         for i, h in enumerate(hyp)))
            out = subprocess.run([sys.executable, "-I", str(SCRIPT), str(d / "m.jsonl"), "s", str(d / "a.jsonl"),
                                  str(d / "b.jsonl"), "--resamples", "100", "--chars"],
                                 capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(out.stdout)["difference"], round(100 * 3 / 13, 3))


if __name__ == "__main__":
    unittest.main()
