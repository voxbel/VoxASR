"""fleurs.py's pick: per configuration, the first two ids of its test split
between 5 and 15 s long, each id's first recording; and its WAVE reader.
numpy only.

    python3 -I -m unittest discover -s tools/fixtures -p "test_*.py"
"""

import struct
import unittest

import numpy as np

import fleurs

RATE = 16000


def row(id_, file, samples, raw="Ein Satz.", gender="FEMALE"):
    return "\t".join([str(id_), file, raw, raw.lower(), "p h o n", str(samples), gender])


class Pick(unittest.TestCase):
    def test_the_first_two_ids_in_length_each_ids_first_recording(self):
        tsv = "\n".join([
            row(1907, "a.wav", 4 * RATE),          # too short
            row(1520, "b.wav", 10 * RATE),
            row(1520, "c.wav", 9 * RATE),          # the id's second recording
            row(2001, "d.wav", 16 * RATE),         # too long
            row(1600, "e.wav", 15 * RATE),         # 15 s holds
            row(1580, "f.wav", 5 * RATE, gender="MALE"),  # 5 s holds
            row(1700, "g.wav", 12 * RATE),
        ]) + "\n"
        got = fleurs.pick(tsv)
        self.assertEqual([(r.id, r.file) for r in got], [(1520, "b.wav"), (1580, "f.wav")])
        self.assertEqual(got[1], fleurs.Row(1580, "f.wav", "Ein Satz.", 5 * RATE, "MALE"))

    def test_fewer_than_two_in_length_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            fleurs.pick(row(1, "a.wav", 10 * RATE) + "\n" + row(2, "b.wav", 20 * RATE) + "\n")
        self.assertEqual(str(e.exception), "1 id of 5 to 15 s in the test split, not 2")

    def test_each_configuration_names_its_prompt(self):
        self.assertEqual(fleurs.CONFIGURATIONS, {"en_us": "en-US", "de_de": "de-DE", "es_419": "es-US",
                                                 "fr_fr": "fr-FR", "ja_jp": "ja-JP", "cmn_hans_cn": "zh-CN"})


def wav(tag, bits, data: bytes, channels=1, rate=RATE) -> bytes:
    fmt = struct.pack("<HHIIHH", tag, channels, rate, rate * channels * bits // 8, channels * bits // 8, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


class Samples(unittest.TestCase):
    def test_16_bit_pcm_is_read_as_it_is(self):
        x = np.array([0, 1, -1, 32767, -32768], dtype="<i2")
        np.testing.assert_array_equal(fleurs.samples(wav(1, 16, x.tobytes()), "a.wav"), x)

    def test_32_bit_float_is_rounded_to_16_bits_and_held_in_range(self):
        x = np.array([0.0, 0.5 / 32768, 1.5 / 32768, -1.0, 1.0, 2.0, -2.0], dtype="<f4")
        got = fleurs.samples(wav(3, 32, x.tobytes()), "a.wav")
        self.assertEqual(got.dtype, np.dtype("<i2"))
        np.testing.assert_array_equal(got, [0, 0, 2, -32768, 32767, 32767, -32768])

    def test_another_rate_channel_count_or_format_is_refused(self):
        for name, data, said in [
            ("stereo", wav(1, 16, b"\0" * 8, channels=2), "a.wav: 2 channels at 16000 Hz, not mono at 16000"),
            ("8 kHz", wav(1, 16, b"\0" * 8, rate=8000), "a.wav: 1 channels at 8000 Hz, not mono at 16000"),
            ("24-bit", wav(1, 24, b"\0" * 6), "a.wav: format 1 at 24 bits, not 16-bit PCM or 32-bit float"),
        ]:
            with self.subTest(name), self.assertRaises(SystemExit) as e:
                fleurs.samples(data, "a.wav")
            self.assertEqual(str(e.exception), said)


if __name__ == "__main__":
    unittest.main()
