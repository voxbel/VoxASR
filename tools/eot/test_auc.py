"""auc.py: eot-bench's labelled silences as items at fixed decision points, scored by AUC with intervals over
rows, the baselines on the same items, and the threshold chosen on held-out rows. Times are integer
milliseconds."""

import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import auc as A
import turn as T

HERE = Path(__file__).resolve().parent

# speech 0-1000, a 150 ms hold, speech to 2000, a 600 ms shift, speech 2600-3000, a 500 ms hold, speech to 4000,
# a 200 ms shift to the row's end
SPANS = [T.Span(1000, 1150, "hold"), T.Span(2000, 2600, "shift"), T.Span(3000, 3500, "hold"),
         T.Span(4000, 4200, "shift")]


def row_json(rid: str, spans: list[T.Span], duration_ms: int) -> dict:
    names = {"shift": "eot", "hold": "hold"}
    return {"id": rid, "duration_ms": duration_ms,
            "silence_spans": [{"start": s.start / 1000, "end": s.end / 1000, "label": names[s.label]}
                              for s in spans]}


class Items(unittest.TestCase):
    """An item is a labelled silence of at least d ms, decided at its start plus d; its audio runs from its
    turn's start, the first speech after the row's previous shift."""

    def got(self, d, spans=SPANS, duration=4200):
        return [(i.label, i.start_ms, i.at_ms) for i in A.items("r", spans, duration, d)]

    def test_at_0_every_silence_is_an_item_at_the_end_of_speech(self):
        self.assertEqual(self.got(0), [("hold", 0, 1000), ("shift", 0, 2000), ("hold", 2600, 3000),
                                       ("shift", 2600, 4000)])

    def test_a_silence_shorter_than_d_gives_no_item_and_one_of_exactly_d_does(self):
        # the 150 ms hold is under 200; the 200 ms shift is exactly 200, and under 500; the 500 ms hold exactly 500
        self.assertEqual(self.got(200), [("shift", 0, 2200), ("hold", 2600, 3200), ("shift", 2600, 4200)])
        self.assertEqual(self.got(500), [("shift", 0, 2500), ("hold", 2600, 3500)])

    def test_the_turn_starts_after_the_previous_shift_not_after_a_hold(self):
        starts = [i.start_ms for i in A.items("r", SPANS, 4200, 0)]
        self.assertEqual(starts, [0, 0, 2600, 2600])

    def test_a_turn_starts_at_its_first_speech_when_silences_touch(self):
        # a shift then a hold with no speech between: the hold's turn has no speech, so no item; the next shift's
        # turn starts where speech does, at 1400
        spans = [T.Span(500, 1200, "shift"), T.Span(1200, 1400, "hold"), T.Span(2000, 2300, "shift")]
        self.assertEqual(self.got(0, spans, 2300), [("shift", 0, 500), ("shift", 1400, 2000)])

    def test_a_silence_at_the_rows_start_has_no_speech_and_no_item(self):
        spans = [T.Span(0, 300, "hold"), T.Span(1000, 1500, "shift")]
        self.assertEqual(self.got(0, spans, 1500), [("shift", 300, 1000)])

    def test_each_item_names_its_row_its_point_and_its_silence(self):
        got = A.items("r7", SPANS, 4200, 200)
        self.assertEqual([i.id for i in got], ["r7/200/1", "r7/200/2", "r7/200/3"])
        self.assertEqual({i.row for i in got}, {"r7"})
        self.assertEqual({i.d for i in got}, {200})


class Auc(unittest.TestCase):
    def test_auc_counts_ties_half(self):
        # pairs: 0.9 over both; each 0.5 ties the 0.5 and beats 0.1: (2 + 1.5 + 1.5) / 6
        self.assertAlmostEqual(A.auc([0.9, 0.5, 0.5], [0.5, 0.1]), 5 / 6)
        self.assertEqual(A.auc([0.5, 0.5], [0.5]), 0.5)
        self.assertEqual(A.auc([1.0], [0.0, 0.5]), 1.0)
        self.assertEqual(A.auc([0.0], [0.0, 0.5]), 0.25)

    def test_auc_is_the_pairwise_count_on_random_scores(self):
        import random

        rng = random.Random(4)
        for _ in range(20):
            pos = [rng.randrange(10) / 10 for _ in range(rng.randrange(1, 30))]
            neg = [rng.randrange(10) / 10 for _ in range(rng.randrange(1, 30))]
            want = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
            self.assertAlmostEqual(A.auc(pos, neg), want)

    def test_no_auc_without_both_kinds(self):
        self.assertIsNone(A.auc([], [0.5]))
        self.assertIsNone(A.auc([0.5], []))


class Bootstrap(unittest.TestCase):
    """Intervals over rows: a draw takes whole rows, each with all its items."""

    def scored(self, rid, pos, neg):
        return [(rid, True, p) for p in pos] + [(rid, False, n) for n in neg]

    def test_identical_rows_give_an_interval_of_one_point(self):
        items = [x for k in range(10) for x in self.scored(f"r{k}", [0.9, 0.2], [0.5])]
        self.assertEqual(A.auc_interval(items, draws=200, seed=3), (0.5, 0.5))

    def test_draws_take_whole_rows(self):
        # each row alone has an AUC of 1, but row a's negatives beat row b's positives: a draw splitting a row's
        # items would mix them otherwise
        items = self.scored("a", [0.9], [0.8]) + self.scored("b", [0.2], [0.1])
        whole = A.auc([0.9, 0.2], [0.8, 0.1])
        lo, hi = A.auc_interval(items, draws=400, seed=1)
        self.assertEqual((lo, hi), (whole, 1.0))

    def test_the_interval_brackets_the_whole_and_the_seed_decides_it(self):
        import random

        rng = random.Random(2)
        items = [x for k in range(60) for x in self.scored(f"r{k}", [rng.random() + 0.2], [rng.random()])]
        whole = A.auc([s for _, y, s in items if y], [s for _, y, s in items if not y])
        lo, hi = A.auc_interval(items, draws=400, seed=1)
        self.assertLess(lo, whole)
        self.assertGreater(hi, whole)
        self.assertEqual(A.auc_interval(items, draws=100, seed=9), A.auc_interval(items, draws=100, seed=9))
        self.assertNotEqual(A.auc_interval(items, draws=100, seed=9), A.auc_interval(items, draws=100, seed=10))


class Folds(unittest.TestCase):
    def test_every_row_is_in_one_fold_and_the_folds_are_near_equal(self):
        rows = [f"r{k}" for k in range(23)]
        got = A.folds(rows, 5, seed=1)
        self.assertEqual(sorted(got), sorted(rows))
        sizes = sorted(list(got.values()).count(f) for f in range(5))
        self.assertEqual(sizes, [4, 4, 5, 5, 5])
        self.assertEqual(got, A.folds(list(reversed(rows)), 5, seed=1), "the order rows come in does not matter")
        self.assertNotEqual(got, A.folds(rows, 5, seed=2))

    def test_held_out_scores_come_from_a_fit_on_other_rows_only(self):
        items = [(f"r{k % 7}", k) for k in range(40)]
        trained_on = []

        def train(fit_items):
            rows = {r for r, _ in fit_items}
            trained_on.append(rows)
            return rows

        def apply(rows, item):
            self.assertNotIn(item[0], rows, "an item scored by a fit on its own row")
            return float(item[1])

        got = A.held_out(items, row=lambda i: i[0], k=3, seed=5, train=train, apply=apply)
        self.assertEqual(got, [float(k) for k in range(40)], "each item's held-out score, in the items' order")
        self.assertEqual(len(trained_on), 3)
        self.assertEqual(set.union(*trained_on), {f"r{k}" for k in range(7)})


class Regression(unittest.TestCase):
    def test_one_binary_feature_fits_the_log_odds_known_by_hand(self):
        # x = 0: one shift in four, log odds log(1/3); x = 1: three in four, log 3
        xs = [[0.0]] * 4 + [[1.0]] * 4
        ys = [True, False, False, False, True, True, True, False]
        w = A.fit(xs, ys, ridge=0.0)
        self.assertAlmostEqual(w[0], math.log(1 / 3), places=6)
        self.assertAlmostEqual(w[1], 2 * math.log(3), places=6)
        self.assertAlmostEqual(A.predict(w, [1.0]), 0.75, places=6)

    def test_two_features_separating_the_items_rank_them_perfectly(self):
        xs = [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.8, 0.1], [0.9, 0.3], [0.7, 0.2]]
        ys = [False, False, False, True, True, True]
        w = A.fit(xs, ys)
        p = [A.predict(w, x) for x in xs]
        self.assertEqual(A.auc(p[3:], p[:3]), 1.0)
        self.assertTrue(all(math.isfinite(v) for v in w))

    def test_silero_features_are_the_means_over_the_last_half_second_and_five_seconds(self):
        frames = [0.0] * 100 + [1.0] * 56 + [0.5] * 16
        short, long = A.silero_features(frames)
        self.assertEqual(short, 0.5)
        self.assertAlmostEqual(long, (84 * 0.0 + 56 * 1.0 + 16 * 0.5) / 156)
        self.assertEqual(A.silero_features([1.0, 0.0]), [0.5, 0.5])
        self.assertEqual(A.silero_features([]), [0.0, 0.0])

    def test_half_a_second_is_15_frames_and_five_seconds_156(self):
        short, long = A.silero_features([0.0] * 200 + [1.0] * 15)
        self.assertEqual(short, 1.0, "the last 0.5 s is 15 frames of 32 ms")
        self.assertAlmostEqual(long, 15 / 156)


class Point(unittest.TestCase):
    """One decision point's report: each figure from the right scores, the right direction and the right rows."""

    def items_and_probs(self):
        its, probs = [], {}
        for k in range(6):
            # a shift heard over a 2 s turn, a hold over 0.5 s; Smart Turn between 0.5 and 0.7 on both
            for label, at, st, sil in (("shift", 2000, 0.6, 0.1), ("hold", 500, 0.4, 0.9)):
                i = A.Item(f"r{k}/0/{label}", f"r{k}", 0, label, 0, at)
                its.append(i)
                probs[i.id] = {"id": i.id, "smart_turn": st, "silero": [sil] * 200}
        return its, probs

    def test_a_longer_turn_scores_as_a_shift(self):
        its, probs = self.items_and_probs()
        self.assertEqual(A.point(its, probs, 20, 1, 3)["since_start"]["auc"], 1.0)

    def test_the_default_threshold_is_0_7(self):
        its, probs = self.items_and_probs()
        cal = A.point(its, probs, 20, 1, 3)["calibration"]
        self.assertEqual(cal["balanced_accuracy_at_0_7"], 0.5, "0.6 and 0.4 are both under 0.7")
        self.assertEqual(cal["held_out_balanced_accuracy"], 1.0)

    def test_the_regression_is_fitted_on_other_rows_only(self):
        its, probs = self.items_and_probs()
        sizes = []
        fit = A.fit

        def spy(xs, ys, *a, **k):
            sizes.append(len(xs))
            return fit(xs, ys, *a, **k)

        A.fit = spy
        try:
            got = A.point(its, probs, 20, 1, 3)
        finally:
            A.fit = fit
        self.assertEqual(sizes, [8, 8, 8], "3 folds of 2 rows: each fit on the other 4 rows' 8 items")
        self.assertEqual(got["silero"]["auc"], 1.0)


class Calibration(unittest.TestCase):
    def test_balanced_accuracy_is_the_mean_of_the_two_recalls(self):
        scores, labels = [0.8, 0.6, 0.7, 0.2], [True, True, False, False]
        self.assertEqual(A.balanced_accuracy(scores, labels, 0.7), 0.5)
        self.assertEqual(A.balanced_accuracy(scores, labels, 0.6), 0.75)
        self.assertEqual(A.balanced_accuracy(scores, labels, 0.9), 0.5)
        self.assertIsNone(A.balanced_accuracy([0.5], [True], 0.5))

    def test_the_best_threshold_is_the_lowest_score_with_the_most_balanced_accuracy(self):
        # 0.6 and 0.8 both give 0.75; a shift is a score at or over the threshold
        self.assertEqual(A.best_threshold([0.8, 0.6, 0.7, 0.2], [True, True, False, False]), 0.6)
        self.assertEqual(A.best_threshold([0.9, 0.1], [True, False]), 0.9)


class Script(unittest.TestCase):
    """`auc.py items` writes the items the example reads; `auc.py score` reads them with the example's output."""

    def run_main(self, *argv):
        out = io.StringIO()
        old = sys.argv
        sys.argv = ["auc.py", *argv]
        try:
            with redirect_stdout(out):
                A.main()
        finally:
            sys.argv = old
        return out.getvalue()

    def test_items_then_scores_by_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows = [row_json(f"r{k}", SPANS, 4200) for k in range(6)]
            (tmp / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.run_main("items", "--dir", str(tmp), "--out", str(tmp / "items.jsonl"))
            items = [json.loads(line) for line in (tmp / "items.jsonl").read_text().splitlines()]
            self.assertEqual(len(items), 6 * (4 + 3 + 2))
            self.assertEqual(set(items[0]), {"id", "row", "d_ms", "label", "start_ms", "at_ms"})
            with open(tmp / "probs.jsonl", "w") as f:
                for i in items:
                    p = 0.9 if i["label"] == "shift" else 0.1
                    f.write(json.dumps({"id": i["id"], "smart_turn": p, "silero": [1.0 - p] * 200}) + "\n")
            got = json.loads(self.run_main("score", "--items", str(tmp / "items.jsonl"), "--probs",
                                           str(tmp / "probs.jsonl"), "--draws", "50"))
        self.assertEqual([p["d_ms"] for p in got["points"]], [0, 200, 500])
        at200 = got["points"][1]
        self.assertEqual((at200["items"], at200["shifts"], at200["holds"]), (18, 12, 6))
        self.assertEqual(at200["smart_turn"]["auc"], 1.0)
        self.assertEqual(at200["smart_turn"]["ci95"], [1.0, 1.0])
        self.assertEqual(at200["silero"]["auc"], 1.0)
        self.assertIn("auc", at200["since_start"])
        cal = at200["calibration"]
        self.assertEqual(cal["held_out_balanced_accuracy"], 1.0)
        self.assertEqual(cal["balanced_accuracy_at_0_7"], 1.0)

    def test_an_item_with_no_probability_or_a_probability_of_no_item_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            item = {"id": "r/0/0", "row": "r", "d_ms": 0, "label": "hold", "start_ms": 0, "at_ms": 1000}
            (tmp / "items.jsonl").write_text(json.dumps(item) + "\n")
            (tmp / "probs.jsonl").write_text(json.dumps({"id": "x", "smart_turn": 0.5, "silero": []}) + "\n")
            with self.assertRaisesRegex(ValueError, "x"):
                self.run_main("score", "--items", str(tmp / "items.jsonl"), "--probs", str(tmp / "probs.jsonl"))
            (tmp / "probs.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "r/0/0"):
                self.run_main("score", "--items", str(tmp / "items.jsonl"), "--probs", str(tmp / "probs.jsonl"))
            line = json.dumps({"id": "r/0/0", "smart_turn": 0.5, "silero": []}) + "\n"
            (tmp / "probs.jsonl").write_text(line * 2)
            with self.assertRaisesRegex(ValueError, "r/0/0: twice"):
                self.run_main("score", "--items", str(tmp / "items.jsonl"), "--probs", str(tmp / "probs.jsonl"))

    def test_the_script_starts_under_python_minus_i(self):
        r = subprocess.run([sys.executable, "-I", str(HERE / "auc.py"), "--help"], capture_output=True, text=True,
                           timeout=60, cwd=tempfile.gettempdir())
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
