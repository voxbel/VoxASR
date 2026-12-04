"""layer16.py's kernel check on a kernel emulated in float32 at ROUNDS's points: it passes, and fails a
kernel that rounds one point the wrong way, rounds where the list names nothing, or stores other than
its last point.

    python3 -I -m unittest discover -s tools/cuda -p "test_*.py"
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layer16  # noqa: E402

D, FF, T, ROWS = layer16.D, layer16.FF, 2, 2
f32 = np.float32


def h(x):
    return np.asarray(x, f32).astype(np.float16).astype(f32)


def ln32(x, g, b, eps):
    x = np.asarray(x, f32)
    mu = x.mean(-1, keepdims=True, dtype=f32)
    var = ((x - mu) ** 2).mean(-1, keepdims=True, dtype=f32)
    return ((x - mu) * (f32(1) / np.sqrt(var + f32(eps))) * g + b).astype(f32)


def inputs(seed=0):
    rng = np.random.default_rng(seed)
    n = lambda *s: rng.standard_normal(s).astype(f32)  # noqa: E731
    r = {"x": n(ROWS, T, D), "ref32_x8": n(ROWS, T, D), "ref32_ff1_h": n(ROWS, T, FF), "ref32_ff2_h": n(ROWS, T, FF),
         "ref32_ff1_out": n(ROWS, T, D), "ref32_att_out": n(ROWS, T, D), "ref32_add": n(ROWS, T, D),
         "ref32_pw2_out": n(ROWS, D, T), "ref32_res2": n(ROWS, T, D), "ref32_ff2_out": n(ROWS, T, D),
         "ref32_res3": n(ROWS, T, D), "ref32_pw1_out": n(ROWS, 2 * D, T), "conv_cache": n(ROWS, D, 8),
         "conv_mask": np.array([[False, True], [False, False]])}
    norms = ["norm_feed_forward1", "norm_self_att", "norm_conv", "conv_batch_norm", "norm_feed_forward2", "norm_out"]
    p = {}
    for k in norms:
        p["g_" + k] = h(1 + 0.1 * n(D))
        p["b_" + k] = h(0.1 * n(D))
    p["wdw"] = h(0.3 * n(D, 9))
    a = {"eps": {k: 1e-5 for k in norms}, "conv_fill": 0.0}
    return r, p, a


def kernels(r, p, a, mutate=None):
    """The fp16 kernels in float32 at the listed points: their outputs and traces."""
    mutate = mutate or {}
    got = {}
    rd = lambda v: h(v)  # noqa: E731
    eps = 0.0 if mutate.get("eps_dropped") else 1e-5

    x = h(r["ref32_x8"])
    y = ln32(x, p["g_norm_feed_forward1"], p["b_norm_feed_forward1"], eps)
    got["t_ln_in16"], got["ff1_in"] = y[None], rd(y)
    for ff in ("ff1", "ff2"):
        v = h(r[f"ref32_{ff}_h"])
        sig = (f32(1) / (f32(1) + np.exp(-v))).astype(f32)
        sig_r = sig if mutate.get("unrounded_sigmoid") else rd(sig)
        m = (v * sig_r).astype(f32)
        got[f"t_{ff}_swish16"], got[f"{ff}_act"] = np.stack([sig, m]), rd(m)
    places = [("ff1", "ref32_ff1_out", "ref32_x8", "norm_self_att", "add", "att_in"),
              ("att", "ref32_att_out", "ref32_add", "norm_conv", "res2", "pw1_in"),
              ("conv", "ref32_pw2_out", "ref32_res2", "norm_feed_forward2", "res3", "ff2_in"),
              ("ff2", "ref32_ff2_out", "ref32_res3", "norm_out", None, "out")]
    for place, o_key, res_key, nk, sum_key, norm_key in places:
        o = h(r[o_key])
        if place == "conv":
            o = o.transpose(0, 2, 1)
        hv = (o * f32(0.5)).astype(f32)
        if place in ("ff1", "ff2"):
            o = rd(hv)
        s = (h(r[res_key]) + o).astype(f32)
        if mutate.get("sum_flipped") and place == "att":
            s = s.copy()
            s.flat[7] = np.nextafter(s.astype(np.float16).flat[7], np.float16(np.inf)).astype(f32)
        y = ln32(rd(s), p["g_" + nk], p["b_" + nk], eps)
        got[f"t_res_ln16_{place}"] = np.stack([hv, s, y])
        if sum_key:
            got[sum_key] = rd(s)
        got[norm_key] = rd(y)
        if mutate.get("stored_off") and place == "ff2":
            got[norm_key] = got[norm_key].copy()
            got[norm_key].flat[3] = np.nextafter(got[norm_key].flat[3].astype(np.float16), np.float16(np.inf))
    pw1 = h(r["ref32_pw1_out"]).transpose(0, 2, 1)
    a_, b_ = pw1[..., :D], pw1[..., D:]
    sig = (f32(1) / (f32(1) + np.exp(-b_))).astype(f32)
    m = (a_ * rd(sig)).astype(f32)
    masked = np.asarray(r["conv_mask"], bool)[:, :, None]
    glu = np.where(masked, f32(a["conv_fill"]), rd(m))
    frames = np.concatenate([h(r["conv_cache"]).transpose(0, 2, 1), glu], axis=1)
    w = p["wdw"]
    dw = np.stack([(frames[:, t:t + 9, :] * w.T[None]).sum(1, dtype=f32) for t in range(T)], axis=1).astype(f32)
    if mutate.get("dw_extra_rounding"):
        dw = rd(np.stack([sum(rd(frames[:, t + j, :] * w[:, j]) for j in range(9)) for t in range(T)], axis=1))
    y = ln32(rd(dw), p["g_conv_batch_norm"], p["b_conv_batch_norm"], eps)
    v = rd(y)
    sig2 = (f32(1) / (f32(1) + np.exp(-v))).astype(f32)
    m2 = (v * rd(sig2)).astype(f32)
    got["t_conv_module16"] = np.stack([sig, m, dw, y, sig2, m2])
    got["pw2_in"] = rd(m2)
    return got


class Check(unittest.TestCase):
    def test_a_kernel_rounding_at_the_listed_points_passes(self):
        r, p, a = inputs()
        bad, counts = layer16.check_kernels(r, p, a, kernels(r, p, a))
        self.assertEqual(bad, [])
        self.assertIn("ln_in16 ln", counts)

    def test_a_kernel_that_rounds_otherwise_than_the_list_fails(self):
        r, p, a = inputs()
        for mutant, site in [("unrounded_sigmoid", "swish16 mul"), ("sum_flipped", "res_ln16_att add"),
                             ("stored_off", "res_ln16_ff2 norm"), ("dw_extra_rounding", "conv_module16 dw")]:
            bad, _ = layer16.check_kernels(r, p, a, kernels(r, p, a, {mutant: True}))
            self.assertTrue(any(site in b for b in bad), f"{mutant}: {bad[:3]}")


class NormRows(unittest.TestCase):
    """norm_rows.py's constructed rows: each norm's input at the eps rows has a variance near eps, at the
    small rows near eps / 100; other rows are as they were; a kernel that drops eps fails at every norm on
    them, where on the drawn rows alone it passes."""

    def rows(self):
        import norm_rows
        r, p, a = inputs()
        r = {k: np.concatenate([v, v]) for k, v in r.items()}
        r["conv_mask"][:] = False
        return r, p, a, norm_rows.construct(r, p, a, eps_rows=[2], small_rows=[3])

    def test_the_norm_inputs_variance_is_eps_and_a_hundredth_of_it(self):
        import norm_rows
        r, p, a, (r2, info) = self.rows()
        eps = 1e-5
        for place, var in norm_rows.input_variances(r2, p, a).items():
            self.assertTrue(0.5 * eps <= var[2] <= 2 * eps, (place, var[2]))
            self.assertTrue(0.5 * eps / 100 <= var[3] <= 2 * eps / 100, (place, var[3]))
            self.assertGreater(var[0], 100 * eps, place)
        for k, v in r.items():
            np.testing.assert_array_equal(np.asarray(r2[k])[:2], np.asarray(v)[:2], k)
        self.assertEqual(info, {"eps": [2], "small": [3]})

    def test_a_kernel_that_drops_eps_fails_at_every_norm_on_the_rows_alone(self):
        r, p, a, (r2, _) = self.rows()
        self.assertEqual(layer16.check_kernels(r2, p, a, kernels(r2, p, a))[0], [])
        bad, _ = layer16.check_kernels(r2, p, a, kernels(r2, p, a, {"eps_dropped": True}))
        for site in ["ln_in16 ln", "res_ln16_ff1 ln", "res_ln16_att ln", "res_ln16_conv ln", "res_ln16_ff2 ln",
                     "conv_module16 ln"]:
            self.assertTrue(any(b.startswith(site + " at (2,") or b.startswith(site + " at (3,") for b in bad), site)
        drawn = {k: np.asarray(v)[:2] for k, v in r.items()}
        bad, _ = layer16.check_kernels(drawn, p, a, kernels(drawn, p, a, {"eps_dropped": True}))
        self.assertEqual([b for b in bad if " ln at " in b], [], "the drawn rows alone cannot see eps")


class Tie(unittest.TestCase):
    def test_every_moved_rounding_is_read_past_the_first_2000(self):
        # Exact values just past an fp16 midpoint, each traced just short of it: a tie where the bound covers
        # the gap, which it does everywhere but at element 2500.
        n = 3000
        lo = np.float16(1.0)
        mid = (np.float64(lo) + np.float64(np.nextafter(lo, np.float16(2)))) / 2
        exact = np.full(n, mid + 1e-9)
        traced = np.full(n, np.float32(mid - 1e-9), np.float32)
        bound = np.full(n, 1e-7)
        bound[2500] = 1e-12
        bad, counts = [], {}
        layer16.tie("site", exact, traced, bound, bad, counts)
        self.assertEqual(counts["site"], n)
        self.assertEqual(len(bad), 1, bad[:3])
        self.assertIn("site at (2500,)", bad[0])

    def test_it_fails_where_core_traces_fp16_tie_does(self):
        from core_trace import fp16_tie

        rng = np.random.default_rng(5)
        n = 4000
        # Values a few fp32 ulps either side of fp16 midpoints, across exponents and signs, and bounds that
        # cover some gaps and not others.
        lo = rng.uniform(-6, 6, n).astype(np.float16)
        up = np.nextafter(lo, np.float16(np.inf))
        mid = (lo.astype(np.float64) + up.astype(np.float64)) / 2
        ulp = np.spacing(np.abs(mid).astype(np.float32)).astype(np.float64)
        exact = mid + rng.integers(-3, 4, n) * ulp
        traced = (mid + rng.integers(-3, 4, n) * ulp).astype(np.float32)
        bound = rng.integers(0, 4, n) * ulp
        bad, counts = [], {}
        layer16.tie("site", exact.reshape(40, 100), traced.reshape(40, 100), bound.reshape(40, 100), bad, counts)
        want = []
        for k in range(n):
            if np.float16(exact[k]) != np.float16(traced[k]):
                ok, d, b = fp16_tie(exact[k], traced[k], bound[k] / layer16.U, 1)
                if not ok:
                    want.append(f"({k // 100}, {k % 100}): {d:.1f} ulps, bound {b:.1f}")
        got = [f"{x.split(' at ')[1].split(':')[0]}: {x.split(', ')[-2].split(' from')[0]}, {x.split(', ')[-1]}"
               for x in bad]
        self.assertGreater(len(want), 100)
        self.assertLess(len(want), counts["site"])
        self.assertEqual(got, want)


class LayerBar(unittest.TestCase):
    def test_a_layer_passes_to_the_worst_build_plus_1_1024_of_rms_and_fails_past_it(self):
        worst = 2.534e-3
        for ours, want in [(0.5 * worst, True), (worst, True), (worst + 0.99 / 1024, True),
                           (worst + 1.01 / 1024, False), (worst + 1 / 128, False)]:
            self.assertEqual(layer16.within(ours, [1e-4, worst, 2e-3]), want, ours)


class Unplaced(unittest.TestCase):
    def test_the_summary_counts_each_site_and_its_largest_ratio_to_its_bound(self):
        import core_trace
        bad = ["conv_module16 ln at (0, 1, 67): exact 0.0657513194, traced 0.0657657683, "
               "1887.3 ulps from the fp16 midpoint, bound 1836.3",
               "conv_module16 ln at (0, 1, 83): exact -0.0787887449, traced -0.0787652507, "
               "3070.3 ulps from the fp16 midpoint, bound 2633.8",
               "res_ln16_ff1 sum: 371271 stored elements are not their last point's traced value rounded",
               "ac at (0, 0, 0, 21): exact -6.56241395, 3915.6 ulps from the fp16 midpoint, bound 715.3"]
        self.assertEqual(core_trace.unplaced_by_site(bad),
                         "conv_module16 ln 2 (largest 1.166 of its bound); res_ln16_ff1 sum 1; "
                         "ac 1 (largest 5.474 of its bound)")
        self.assertEqual(core_trace.unplaced_by_site([]), "none")


if __name__ == "__main__":
    unittest.main()
