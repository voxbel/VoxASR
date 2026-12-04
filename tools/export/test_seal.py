"""seal.py's manifest names the package's own precision, the
one every lookahead runs: fp8 where each has a calibrated FP8 encoder, else
fp16.

    python -m unittest discover -s tools/export
"""

import json
import tempfile
import unittest
from pathlib import Path

import seal


def sealed(lookaheads) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "meta.json").write_text(json.dumps({"lookaheads": lookaheads}))
        (out / "tokens.txt").write_text("a\n")
        seal.seal(out)
        return json.loads((out / "manifest.json").read_text())


def look(right, fp8):
    return {"right": right, "encoder": f"encoder-r{right}.onnx", **({"encoder_fp8": f"encoder-r{right}.fp8.onnx"} if fp8 else {})}


class Seal(unittest.TestCase):
    def test_a_package_whose_lookaheads_all_have_fp8_encoders_is_fp8(self):
        manifest = sealed([look(1, True), look(0, True)])
        self.assertEqual(manifest["precision"], "fp8")
        self.assertEqual(manifest["files"].keys(), {"meta.json", "tokens.txt"})

    def test_a_package_with_no_fp8_encoder_is_fp16(self):
        self.assertEqual(sealed([look(1, False), look(0, False)])["precision"], "fp16")

    def test_a_package_with_fp8_encoders_at_some_lookaheads_alone_is_fp16(self):
        self.assertEqual(sealed([look(1, True), look(0, False)])["precision"], "fp16")


if __name__ == "__main__":
    unittest.main()
