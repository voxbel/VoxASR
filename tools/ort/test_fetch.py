"""fetch.sh on a stand-in wheel: a copy of the script pinned to the stand-in's SHA-256, run on a DIR that already
holds files of its own. Needs bash and sha256sum.

    python3 -I -m unittest discover -s tools/ort -p "test_*.py"
"""

import hashlib
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WHEEL = "onnxruntime_gpu-1.31.1.whl"


def stand_in(path: Path) -> str:
    """A wheel holding the files fetch.sh lays out, and one it leaves; its SHA-256."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("onnxruntime/capi/libonnxruntime.so.1.31.1", b"lib")
        z.writestr("onnxruntime/capi/libonnxruntime_providers_tensorrt.so", b"trt")
        z.writestr("onnxruntime/LICENSE", b"licence")
        z.writestr("onnxruntime/ThirdPartyNotices.txt", b"notices")
        z.writestr("onnxruntime/__init__.py", b"")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Fetch(unittest.TestCase):
    def run_on(self, out: Path) -> subprocess.CompletedProcess:
        sha = stand_in(out / WHEEL)
        script = out.parent / "fetch.sh"
        text = (HERE / "fetch.sh").read_text()
        pinned = [line for line in text.splitlines() if line.startswith("SHA256=")]
        self.assertEqual(len(pinned), 1, "fetch.sh pins one SHA256")
        script.write_text(text.replace(pinned[0], f"SHA256={sha}"))
        return subprocess.run(["bash", str(script), str(out)], capture_output=True, text=True)

    def test_files_already_in_dir_stay_and_the_libraries_are_laid_out(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "prefix"
            (out / "lib").mkdir(parents=True)
            (out / "lib" / "mine.so").write_bytes(b"mine")
            (out / "LICENSE").write_text("mine")
            r = self.run_on(out)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((out / "lib" / "mine.so").read_bytes(), b"mine")
            self.assertEqual((out / "LICENSE").read_text(), "mine")
            path = r.stdout.strip().removeprefix("ORT_DYLIB_PATH=")
            self.assertTrue(r.stdout.startswith("ORT_DYLIB_PATH="), r.stdout)
            self.assertEqual(Path(path).read_bytes(), b"lib")
            laid = Path(path).parent
            self.assertFalse((laid / "libonnxruntime_providers_tensorrt.so").exists())

    def test_a_second_run_lays_the_same_out(self):
        def laid(out: Path) -> dict:
            root = out / "onnxruntime-gpu-1.31.1"
            return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}

        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "prefix"
            out.mkdir()
            first = self.run_on(out)
            self.assertEqual(first.returncode, 0, first.stderr)
            after_first = laid(out)
            second = self.run_on(out)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(first.stdout, second.stdout)
            self.assertEqual(laid(out), after_first)

    def test_another_wheel_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "prefix"
            out.mkdir()
            (out / WHEEL).write_bytes(b"junk")
            text = (HERE / "fetch.sh").read_text()
            script = Path(t) / "fetch.sh"
            script.write_text(text)
            r = subprocess.run(["bash", str(script), str(out)], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not the SHA-256 pinned here", r.stderr)


if __name__ == "__main__":
    unittest.main()
