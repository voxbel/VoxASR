"""reference.py's choices that need no NeMo: the language each clip runs
at, the file a run writes, and how a run joins the references already
written. The standard library only.

    python3 -I -m unittest discover -s tools/fixtures -p "test_*.py"
"""

import unittest

import reference

ENGLISH = "nvidia/nemotron-speech-streaming-en-0.6b@ebe59e5a817142986528bbbee5dba8db7b38ed50"
PROMPTED = "nvidia/nemotron-3.5-asr-streaming-0.6b@ea30d66debe3740a08b573244286791d423d6b3e"
FRAMING = {"first": 8, "window": 17, "shift": 8, "frames": 1}
INDEX = [{"id": "de-1", "language": "de-DE"}, {"id": "ja-1", "language": "ja-JP"}]


def written(model=PROMPTED, ms=80, framing=FRAMING, clips=None, precision=None, device=None):
    out = {"model": model, "lookahead_ms": ms, "framing": framing, "clips": clips or {}}
    if precision is not None:
        out["precision"] = precision
    if device is not None:
        out["device"] = device
    return out


class Languages(unittest.TestCase):
    def test_a_release_without_the_prompt_runs_each_clip_once_and_takes_no_language(self):
        self.assertEqual(reference.languages(None, False, INDEX), {"de-1": [None], "ja-1": [None]})
        with self.assertRaises(SystemExit) as e:
            reference.languages("de-DE", False, INDEX)
        self.assertEqual(str(e.exception), "--language de-DE: the release has no language prompt")

    def test_a_prompted_release_runs_the_language_given_or_each_clips_own(self):
        self.assertEqual(reference.languages("auto", True, INDEX), {"de-1": ["auto"], "ja-1": ["auto"]})
        self.assertEqual(reference.languages("fr-FR", True, INDEX), {"de-1": ["fr-FR"], "ja-1": ["fr-FR"]})
        self.assertEqual(reference.languages("clips", True, INDEX), {"de-1": ["de-DE"], "ja-1": ["ja-JP"]})

    def test_a_prompted_release_needs_a_language_and_each_clip_its_own_under_clips(self):
        with self.assertRaises(SystemExit) as e:
            reference.languages(None, True, INDEX)
        self.assertEqual(str(e.exception), "the release has a language prompt: give --language, a locale, auto or clips")
        with self.assertRaises(SystemExit) as e:
            reference.languages("clips", True, [{"id": "de-1", "language": "de-DE"}, {"id": "x"}])
        self.assertEqual(str(e.exception), "--language clips: clips.json gives x no language")


class Files(unittest.TestCase):
    def test_fp32_writes_the_english_references_names_and_fp16_and_the_cards_fp32_their_own(self):
        self.assertEqual(reference.file_name(80, "fp32", "cpu"), "reference-80ms.json")
        self.assertEqual(reference.file_name(320, "fp32", "cuda"), "reference-320ms-cuda.json")
        self.assertEqual(reference.file_name(1120, "fp16", "cuda"), "reference-1120ms-fp16.json")


class Joined(unittest.TestCase):
    def test_a_release_without_the_prompt_replaces_what_was_written(self):
        old = written(ENGLISH, clips={"a": [[1, 0]], "b": [[2, 3]]})
        new = written(ENGLISH, clips={"a": [[5, 1]]})
        self.assertEqual(reference.joined(old, new, False), new)
        self.assertEqual(reference.joined(None, new, False), new)

    def test_a_prompted_run_adds_its_languages_to_each_clips_others(self):
        old = written(clips={"de-1": {"auto": [[1, 0]], "de-DE": [[2, 0]]}, "ja-1": {"auto": [[3, 1]]}})
        new = written(clips={"de-1": {"de-DE": [[4, 2]]}, "fr-1": {"auto": [[5, 0]]}})
        self.assertEqual(
            reference.joined(old, new, True)["clips"],
            {"de-1": {"auto": [[1, 0]], "de-DE": [[4, 2]]}, "ja-1": {"auto": [[3, 1]]}, "fr-1": {"auto": [[5, 0]]}})

    def test_a_prompted_run_adds_its_languages_prompt_indices_to_the_others(self):
        old = {**written(clips={"de-1": {"auto": [[1, 0]]}}), "prompts": {"auto": 101, "de-DE": 9}}
        new = {**written(clips={"ja-1": {"ja-JP": [[2, 0]]}}), "prompts": {"ja-JP": 10}}
        self.assertEqual(reference.joined(old, new, True)["prompts"], {"auto": 101, "de-DE": 9, "ja-JP": 10})

    def test_a_prompted_run_is_refused_beside_another_models_framings_or_precisions_references(self):
        new = written(clips={"de-1": {"auto": [[1, 0]]}})
        for key, old in [("model", written(ENGLISH)), ("lookahead_ms", written(ms=160)),
                         ("framing", written(framing={**FRAMING, "frames": 2})), ("precision", written(precision="fp16")),
                         ("device", written(device={"card": "NVIDIA L4", "driver": "580.178.04"}))]:
            with self.subTest(key=key), self.assertRaises(SystemExit) as e:
                reference.joined(old, new, True)
            self.assertEqual(str(e.exception), f"the references written have another {key}: {old.get(key)!r}, not {new.get(key)!r}")


if __name__ == "__main__":
    unittest.main()
