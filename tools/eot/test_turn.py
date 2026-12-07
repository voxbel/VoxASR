"""tools/eot's end-of-turn scoring on eot-bench: the labelled silences as spans, a decider's
ends of turn scored against them, the bootstrap, and the fetch, stream and score steps around them. Times are
integer milliseconds."""

import asyncio
import hashlib
import io
import json
import random
import tempfile
import unittest
import wave
from pathlib import Path

import turn as T


class Labels(unittest.TestCase):
    def test_spans_from_labelled_silences_map_eot_to_shift(self):
        row = {"silence_spans": [{"start": 1.2, "end": 1.5, "label": "hold"},
                                 {"start": 2.0, "end": 2.31, "label": "eot"}]}
        self.assertEqual(T.labelled(row), [T.Span(1200, 1500, "hold"), T.Span(2000, 2310, "shift")])
        with self.assertRaises(ValueError):
            T.labelled({"silence_spans": [{"start": 0.0, "end": 1.0, "label": "maybe"}]})

    def test_the_speech_between_labelled_silences_is_the_rest_of_the_row(self):
        spans = [T.Span(1200, 1500, "hold"), T.Span(2000, 2310, "shift")]
        self.assertEqual(T.speech_between(spans, 2310), [(0, 1200), (1500, 2000)])
        self.assertEqual(T.speech_between(spans, 3000), [(0, 1200), (1500, 2000), (2310, 3000)])
        self.assertEqual(T.speech_between([T.Span(0, 100, "hold")], 500), [(100, 500)])


class Score(unittest.TestCase):
    """False ends (an end of turn on a hold), latency on shifts from the end of speech to the end of turn, and
    misses (no end of turn before the next speech)."""

    SPANS = [T.Span(1000, 1500, "hold"), T.Span(2000, 2600, "shift"), T.Span(3000, 3400, "hold"),
             T.Span(4000, 4300, "shift")]

    def test_each_span_is_judged_by_the_first_end_inside_it(self):
        got = T.score(self.SPANS, [1499, 2400, 2500, 3400, 4300, 5000], [])
        # 1499 ends the first hold; 2400 hits the first shift (2500 is a second end in it, not counted);
        # 3400 is at the second hold's end, when the speaker is back: outside; 4300 is at the next speech: a miss.
        self.assertEqual(got.false_ends, 1)
        self.assertEqual(got.holds, 2)
        self.assertEqual((got.shifts, got.hits, got.misses), (2, 1, 1))
        self.assertEqual(got.latencies, [400])
        self.assertEqual(got.outside, 3)

    def test_a_hold_with_two_ends_inside_it_is_one_false_end(self):
        got = T.score([T.Span(1000, 1500, "hold")], [1100, 1400], [])
        self.assertEqual((got.holds, got.false_ends, got.outside), (1, 1, 0))

    def test_no_ends_misses_every_shift_and_false_ends_nothing(self):
        got = T.score(self.SPANS, [], [])
        self.assertEqual((got.false_ends, got.hits, got.misses, got.outside), (0, 0, 2, 0))

    def test_an_end_at_the_first_moment_of_a_span_counts(self):
        got = T.score([T.Span(2000, 2600, "shift")], [2000], [])
        self.assertEqual(got.latencies, [0])

    def test_an_empty_shift_is_always_missed(self):
        got = T.score([T.Span(1000, 1000, "shift")], [1000], [])
        self.assertEqual((got.hits, got.misses, got.outside), (0, 1, 1))

    def test_percentiles_are_nearest_rank(self):
        self.assertEqual(T.percentile([300, 100, 200, 400], 50), 200)
        self.assertEqual(T.percentile([300, 100, 200, 400], 90), 400)
        self.assertEqual(T.percentile(list(range(1, 11)), 90), 9)
        self.assertIsNone(T.percentile([], 50))

    def test_a_summary_states_rates_and_percentiles(self):
        got = T.score(self.SPANS, [1499, 2400, 4100], []).summary()
        self.assertEqual(got, {"holds": 2, "false_ends": 1, "false_end_rate": 0.5, "shifts": 2, "hits": 2,
                               "misses": 0, "miss_rate": 0.0, "latency_p50_ms": 100, "latency_p90_ms": 400,
                               "outside": 0, "ends": 3, "cut_ins": 0, "cut_ins_resumed": 0, "cut_ins_first": 0,
                               "cut_in_share": 0.0, "cut_ins_per_min": None, "ends_per_shift": 1.0,
                               "ends_per_hold": 0.5})

    def test_ends_per_silence_count_every_end_inside_each_kind(self):
        got = T.score(self.SPANS, [1100, 1400, 2100, 2200, 2300, 4100, 5000], [])
        # the first hold has two ends, the second none; the first shift three, the second one; 5000 is in neither
        self.assertEqual((got.hold_ends, got.shift_ends), (2, 4))
        s = got.summary()
        self.assertEqual((s["ends_per_hold"], s["ends_per_shift"]), (1.0, 2.0))
        self.assertEqual(T.Score().summary()["ends_per_hold"], None)
        both = T.combine([got, T.score(self.SPANS, [1200], [])])
        self.assertEqual((both.hold_ends, both.shift_ends), (3, 4))
        self.assertEqual((both + T.Score()).hold_ends, 3)

    def test_scores_over_several_rows_add_up(self):
        one = T.score(self.SPANS, [1499, 2400, 5000], [])
        two = T.score(self.SPANS, [4100], [])
        for got in (one + two, T.combine([one, two])):
            self.assertEqual((got.holds, got.false_ends, got.shifts, got.hits, got.misses, got.outside),
                             (4, 1, 4, 2, 2, 1))
            self.assertEqual(sorted(got.latencies), [100, 400])


class CutIns(unittest.TestCase):
    """An end of turn while the speaker speaks: neither a false end nor a hit, counted apart, and split by where in
    the speech it lands."""

    SPANS = [T.Span(1000, 1500, "hold"), T.Span(3000, 3600, "shift")]
    SPEECH = [(0, 1000), (1500, 3000)]

    def test_an_end_while_the_speaker_speaks_is_a_cut_in(self):
        got = T.score(self.SPANS, [500, 1200, 1700, 2500, 3100, 3800], self.SPEECH)
        self.assertEqual((got.false_ends, got.hits), (1, 1))
        # 500: before the first span; 1700: 200 ms into the speech that ended the hold; 2500: deeper.
        self.assertEqual((got.cut_ins, got.cut_ins_first, got.cut_ins_resumed), (3, 1, 1))
        # 3800: after the shift, in no span and no speech.
        self.assertEqual(got.outside, 1)
        self.assertEqual((got.ends, got.speech_ms), (6, 2500))

    def test_resumed_speech_is_the_first_600_ms_after_a_hold(self):
        near = T.score(self.SPANS, [1500 + 599], self.SPEECH)
        far = T.score(self.SPANS, [1500 + 600], self.SPEECH)
        self.assertEqual((near.cut_ins, near.cut_ins_resumed), (1, 1))
        self.assertEqual((far.cut_ins, far.cut_ins_resumed), (1, 0))

    def test_an_end_where_speech_starts_is_a_cut_in_and_where_it_stops_is_not(self):
        got = T.score(self.SPANS, [1500, 3000], self.SPEECH)
        self.assertEqual((got.cut_ins, got.hits), (1, 1))

    def test_cut_ins_are_a_rate_per_minute_of_speech_and_a_share_of_ends(self):
        got = T.score(self.SPANS, [500, 1200, 1700, 2500, 3100, 3800], self.SPEECH).summary()
        self.assertEqual(got["cut_ins_per_min"], 3 / (2500 / 60_000))
        self.assertEqual(got["cut_in_share"], 0.5)

    def test_cut_ins_add_up_over_rows(self):
        one = T.score(self.SPANS, [500, 1700], self.SPEECH)
        two = T.score(self.SPANS, [2500], self.SPEECH)
        for got in (one + two, T.combine([one, two])):
            self.assertEqual((got.cut_ins, got.cut_ins_first, got.cut_ins_resumed, got.ends, got.speech_ms),
                             (3, 1, 1, 3, 5000))


class Bootstrap(unittest.TestCase):
    """A 95% interval over rows: rows drawn with replacement, each draw's rows scored together."""

    def test_the_interval_is_the_nearest_rank_percentiles(self):
        values = list(range(1000, 0, -1))
        self.assertEqual(T.interval(values), (25, 975), "ranks ceil(25) and ceil(975) of 1..1000")
        self.assertEqual(T.interval(list(range(1, 41))), (1, 39), "ranks ceil(1) and ceil(39) of 1..40")
        self.assertEqual(T.interval([]), (None, None))

    def test_identical_rows_give_an_interval_of_one_point(self):
        row = T.score([T.Span(0, 500, "hold"), T.Span(1000, 1600, "shift")], [100, 1300, 700], [(500, 1000)])
        got = T.bootstrap([row] * 20, draws=200, seed=3)
        self.assertEqual(got["false_end_rate"], (1.0, 1.0))
        self.assertEqual(got["latency_p50_ms"], (300, 300))
        # One cut-in in 500 ms of speech, one of three ends.
        self.assertEqual(got["cut_ins_per_min"], (120.0, 120.0))
        self.assertEqual(got["cut_in_share"], (1 / 3, 1 / 3))

    def test_the_interval_brackets_the_whole_and_narrows_with_more_rows(self):
        rng = random.Random(5)
        rows = []
        for _ in range(400):
            holds = rng.randint(5, 15)
            spans = [T.Span(i * 1000, i * 1000 + 500, "hold") for i in range(holds)]
            rows.append(T.score(spans, [i * 1000 + 100 for i in range(holds) if rng.random() < 0.3], []))
        whole = sum(rows, T.Score()).summary()["false_end_rate"]
        lo, hi = T.bootstrap(rows, draws=400, seed=1)["false_end_rate"]
        self.assertLess(lo, whole)
        self.assertGreater(hi, whole)
        lo40, hi40 = T.bootstrap(rows[:40], draws=400, seed=1)["false_end_rate"]
        self.assertGreater(hi40 - lo40, hi - lo)

    def test_the_seed_decides_the_draws(self):
        rows = [T.score([T.Span(0, 500, "hold")], [100] if i % 3 else [], []) for i in range(30)]
        self.assertEqual(T.bootstrap(rows, draws=100, seed=9), T.bootstrap(rows, draws=100, seed=9))
        self.assertNotEqual(T.bootstrap(rows, draws=100, seed=9), T.bootstrap(rows, draws=100, seed=10))


class Ends(unittest.TestCase):
    def test_an_end_of_turn_decides_at_its_audio_windows_end(self):
        msgs = [{"type": "TurnInfo", "event": "Update", "audio_window_end": 1.0},
                {"type": "TurnInfo", "event": "EndOfTurn", "audio_window_end": 2.4801},
                {"type": "TurnInfo", "event": "EagerEndOfTurn", "audio_window_end": 3.0},
                {"type": "Connected"}]
        self.assertEqual(T.fires(msgs), [2480])


class Scores(unittest.TestCase):
    """score.py's rows: every row of the data streamed once, each stream scored against its row."""

    ROWS = [{"id": "a", "duration_ms": 3000,
             "silence_spans": [{"start": 1.0, "end": 1.5, "label": "hold"},
                               {"start": 2.5, "end": 3.0, "label": "eot"}]},
            {"id": "b", "duration_ms": 2000, "silence_spans": [{"start": 1.5, "end": 2.0, "label": "eot"}]}]

    @staticmethod
    def stream(row_id, ends_s):
        return {"id": row_id, "request_id": "r", "messages": [
            {"type": "TurnInfo", "event": "EndOfTurn", "audio_window_end": e} for e in ends_s]}

    def test_each_row_is_scored_by_its_own_streams_ends(self):
        import score as S
        got = S.scores(self.ROWS, [self.stream("b", [1.7]), self.stream("a", [1.2, 2.9])])
        self.assertEqual([(s.false_ends, s.hits, s.latencies) for s in got], [(1, 1, [400]), (0, 1, [200])])

    def test_a_row_not_streamed_or_a_stream_of_no_row_is_refused(self):
        import score as S
        with self.assertRaisesRegex(ValueError, "b"):
            S.scores(self.ROWS, [self.stream("a", [])])
        with self.assertRaisesRegex(ValueError, "c"):
            S.scores(self.ROWS, [self.stream("a", []), self.stream("b", []), self.stream("c", [])])
        with self.assertRaisesRegex(ValueError, "a"):
            S.scores(self.ROWS, [self.stream("a", []), self.stream("a", []), self.stream("b", [])])

    def test_a_stream_that_failed_is_refused(self):
        import score as S
        failed = {"id": "a", "error": "connection reset"}
        with self.assertRaisesRegex(ValueError, "connection reset"):
            S.scores(self.ROWS, [failed, self.stream("b", [])])


def wav(rate=16_000, channels=1, width=2, frames=b"\x01\x00\x02\x00\xff\xff"):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(frames)
    return out.getvalue()


class Fetch(unittest.TestCase):
    def test_a_16_khz_mono_16_bit_rows_samples_are_kept_byte_for_byte(self):
        import fetch as F
        self.assertEqual(F.samples(wav(), "r"), b"\x01\x00\x02\x00\xff\xff")

    def test_a_float_rows_samples_are_rounded_to_16_bit_as_numpy_would_and_clipped(self):
        import struct

        import fetch as F
        x = [0.5, -1.0, 1.5, -1.5, 0.5 / 32768, 1.5 / 32768, -0.75 / 32768]
        data = struct.pack(f"<{len(x)}f", *x)
        # RIFF, a 16-byte IEEE float fmt chunk, the data chunk.
        fmt = struct.pack("<HHIIHH", 3, 1, 16_000, 64_000, 4, 32)
        riff = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
        got = F.samples(b"RIFF" + struct.pack("<I", len(riff)) + riff, "r")
        # Round half to even, then clipped to 16 bits: 16384, -32768, 32767, -32768, 0, 2, -1.
        self.assertEqual(got, struct.pack("<7h", 16384, -32768, 32767, -32768, 0, 2, -1))

    def test_any_other_format_is_refused_naming_the_row(self):
        import fetch as F
        for bad in (wav(rate=8_000), wav(channels=2, frames=b"\x00" * 8), wav(width=1, frames=b"\x80\x80")):
            with self.assertRaisesRegex(ValueError, "row-7"):
                F.samples(bad, "row-7")

    def test_a_row_keeps_its_id_cohort_length_and_labelled_silences(self):
        import fetch as F
        row = {"id": "en__1", "cohort": "general", "duration": 3.7, "language": "en", "words": [],
               "messages": [{"role": "user", "content": "hi"}],
               "silence_spans": [{"start": 2.2, "end": 3.7, "label": "eot"}]}
        self.assertEqual(F.record(row, 59_200 * 2),
                         {"id": "en__1", "cohort": "general", "duration_ms": 3700,
                          "silence_spans": [{"start": 2.2, "end": 3.7, "label": "eot"}]})

    def test_a_file_already_at_dest_is_checked_and_kept_without_a_fetch(self):
        import fetch as F
        nowhere = "http://127.0.0.1:1/eot"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f"
            p.write_bytes(b"eot")
            F.get(nowhere, p, hashlib.sha256(b"eot").hexdigest())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                F.get(nowhere, p, hashlib.sha256(b"other").hexdigest())
            self.assertEqual(p.read_bytes(), b"eot")

    def test_a_file_whose_sha256_is_not_the_pinned_one_is_refused(self):
        import fetch as F
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f"
            p.write_bytes(b"eot")
            F.verify(p, hashlib.sha256(b"eot").hexdigest())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                F.verify(p, hashlib.sha256(b"other").hexdigest())


class Stream(unittest.TestCase):
    """stream.py against a local WebSocket server standing in for /v2/listen."""

    def test_audio_goes_in_20_ms_messages_at_the_asked_speed_then_closestream(self):
        import stream as St
        import websockets

        got: list = []
        heard = {"query": None}

        async def server(ws):
            heard["query"] = ws.request.path
            await ws.send(json.dumps({"type": "Connected"}))
            async for m in ws:
                got.append(m)
                if isinstance(m, str):
                    await ws.send(json.dumps({"type": "TurnInfo", "event": "EndOfTurn", "audio_window_end": 1.0}))
                    await ws.close()

        async def run():
            async with websockets.serve(server, "127.0.0.1", 0) as s:
                port = s.sockets[0].getsockname()[1]
                loop = asyncio.get_running_loop()
                t0 = loop.time()
                # 1 s of audio at 10 times real time.
                r = await St.one(f"ws://127.0.0.1:{port}", St.query("eot_threshold=0.5"), b"\x00" * 32_000, 10.0)
                return r, loop.time() - t0

        r, took = asyncio.run(asyncio.wait_for(run(), 30))
        audio = [m for m in got if isinstance(m, bytes)]
        self.assertEqual([len(m) for m in audio], [640] * 50)
        self.assertEqual(json.loads(got[-1]), {"type": "CloseStream"})
        self.assertGreaterEqual(took, 0.1, "paced: 1 s of audio at 10 times real time")
        self.assertIn("encoding=linear16&sample_rate=16000", heard["query"])
        self.assertIn("eot_threshold=0.5", heard["query"])
        self.assertEqual([m["type"] for m in r["messages"]], ["Connected", "TurnInfo"])
        self.assertTrue(all(m["at_ms"] >= 0 for m in r["messages"]))


class Isolated(unittest.TestCase):
    """Each script runs as `python -I tools/eot/<script>.py`, which leaves the script's folder
    off sys.path."""

    def test_each_script_starts_under_python_minus_i(self):
        import subprocess
        import sys

        here = Path(__file__).resolve().parent
        for script in ("fetch.py", "stream.py", "score.py"):
            with self.subTest(script=script):
                r = subprocess.run([sys.executable, "-I", str(here / script), "--help"], capture_output=True,
                                   text=True, timeout=60, cwd=tempfile.gettempdir())
                self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
