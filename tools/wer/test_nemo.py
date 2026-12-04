"""nemo.py's parts that need no model: the prompt a run takes, the parity
check's batches and wanted tokens, and the text a tag leaves.

    python -I -m unittest discover -s tools/wer -p "test_nemo.py"

The parity check itself runs on the card, on the FLEURS clips and their
references (crates/backend-cuda/tests/fixtures/fleurs).
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemo  # noqa: E402

FLEURS = Path(__file__).resolve().parents[2] / "crates/backend-cuda/tests/fixtures/fleurs"


class Language(unittest.TestCase):
    def test_a_prompted_release_needs_a_language_and_takes_auto(self):
        self.assertEqual(nemo.language("de-DE", True), "de-DE")
        self.assertEqual(nemo.language("auto", True), "auto")
        with self.assertRaises(SystemExit):
            nemo.language(None, True)

    def test_the_english_release_refuses_one(self):
        self.assertIsNone(nemo.language(None, False))
        with self.assertRaises(SystemExit):
            nemo.language("en-US", False)


class Parity(unittest.TestCase):
    index = json.loads((FLEURS / "clips.json").read_text())

    def test_each_clip_runs_at_its_language_then_every_clip_at_auto(self):
        runs = nemo.parity_runs(self.index, True)
        self.assertEqual(runs[-1], ("auto", [c["id"] for c in self.index]))
        own = {i: at for at, ids in runs[:-1] for i in ids}
        self.assertEqual(own, {c["id"]: c["language"] for c in self.index})
        self.assertEqual(len({at for at, _ in runs[:-1]}), len(runs) - 1)

    def test_without_the_prompt_one_batch(self):
        self.assertEqual(nemo.parity_runs(self.index, False), [(None, [c["id"] for c in self.index])])

    def test_wanted_reads_both_reference_layouts(self):
        ref = json.loads((FLEURS / "reference-320ms.json").read_text())
        c = self.index[0]
        self.assertEqual(nemo.wanted(ref, c["id"], c["language"]), [t[0] for t in ref["clips"][c["id"]][c["language"]]])
        self.assertNotEqual(nemo.wanted(ref, c["id"], "auto"), [])
        flat = {"clips": {"a": [[5, 0], [7, 2]]}}
        self.assertEqual(nemo.wanted(flat, "a", None), [5, 7])


class Reference(unittest.TestCase):
    CARD = {"card": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "driver": "580.178.04"}

    def test_each_device_reads_its_own_references(self):
        self.assertEqual(nemo.reference_file(320, "cpu"), "reference-320ms.json")
        self.assertEqual(nemo.reference_file(80, "cuda"), "reference-80ms-cuda.json")

    def test_the_cards_references_are_refused_on_another_card(self):
        nemo.same_card({"device": self.CARD}, "cuda", self.CARD["card"])
        nemo.same_card({}, "cpu", self.CARD["card"])
        with self.assertRaises(SystemExit):
            nemo.same_card({"device": self.CARD}, "cuda", "NVIDIA L4")
        with self.assertRaises(SystemExit):
            nemo.same_card({}, "cuda", self.CARD["card"])


class Untagged(unittest.TestCase):
    def test_a_tag_is_never_text(self):
        self.assertEqual(nemo.untagged("Guten Tag.<de-DE>"), "Guten Tag.")
        self.assertEqual(nemo.untagged("<es-US> ¿Qué tal? <es-US>"), "¿Qué tal?")
        self.assertEqual(nemo.untagged("a <b> c"), "a <b> c")


if __name__ == "__main__":
    unittest.main()
