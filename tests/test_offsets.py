"""Tests of the T023 estimator, null, localisation, checks and outcome rules (synthetic data only)."""
import math
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from faultline import offsets as off  # noqa: E402

CUT = 58484


def series(t0=54000, n=3000, step=(10.0, -5.0), at=55500, rate=(3.0, 2.0), seasonal=(2.0, 1.0), noise=1.0,
           seed=0, ramp=0, gaps=0.0, extra_steps=()):
    rng = np.random.default_rng(seed)
    t = np.arange(t0, t0 + n)
    y = np.zeros((n, 2))
    for c in range(2):
        y[:, c] = rate[c] * (t - t0) / 365.25 + seasonal[c] * np.sin(2 * np.pi * t / 365.25)
        if ramp:
            y[:, c] += step[c] * np.clip((t - at) / ramp, 0.0, 1.0)
        else:
            y[:, c] += step[c] * (t >= at)
        for s, v in extra_steps:
            y[:, c] += v * (t >= s)
        y[:, c] += rng.normal(0, noise, n)
    valid = rng.uniform(size=n) >= gaps
    return t, y, valid


class TestHuber(unittest.TestCase):
    def test_recovers_line_with_outliers(self):
        rng = np.random.default_rng(1)
        x = np.linspace(0, 1, 400)
        y = 2.0 + 3.0 * x + rng.normal(0, 0.1, 400)
        y[::20] += 50.0
        beta, ok = off.huber_irls(np.column_stack([np.ones_like(x), x]), y)
        self.assertTrue(ok)
        self.assertAlmostEqual(beta[0], 2.0, delta=0.1)
        self.assertAlmostEqual(beta[1], 3.0, delta=0.15)


class TestStationOffset(unittest.TestCase):
    def test_known_step_rate_seasonal(self):
        t, y, v = series()
        f = off.station_offset(t, y, v, (55480, 55520), CUT)
        self.assertTrue(f["seasonal"])
        self.assertAlmostEqual(f["step"][0], 10.0, delta=0.8)
        self.assertAlmostEqual(f["step"][1], -5.0, delta=0.8)

    def test_ramp_inside_mask(self):
        t, y, v = series(ramp=7, at=55495)
        f = off.station_offset(t, y, v, (55480, 55530), CUT)
        self.assertAlmostEqual(f["step"][0], 10.0, delta=0.4)

    def test_side_rule(self):
        t, y, v = series()
        # 200 days after the mask: no seasonal terms
        f = off.station_offset(t, y, v, (55480, 55520), 55521 + 200)
        self.assertFalse(f["seasonal"])
        # 80 days after: no estimate
        self.assertIsNone(off.station_offset(t, y, v, (55480, 55520), 55521 + 80))

    def test_nuisance_step_outside_mask(self):
        t, y, v = series(extra_steps=((55300, 20.0),))
        f = off.station_offset(t, y, v, (55480, 55520), CUT, steps=[55300])
        self.assertAlmostEqual(f["step"][0], 10.0, delta=0.5)
        g = off.station_offset(t, y, v, (55480, 55520), CUT)
        self.assertGreater(abs(g["step"][0] - 10.0), abs(f["step"][0] - 10.0) + 1.0)

    def test_gaps(self):
        t, y, v = series(gaps=0.2, seed=3)
        f = off.station_offset(t, y, v, (55480, 55520), CUT)
        self.assertTrue(f["seasonal"])
        self.assertAlmostEqual(f["step"][0], 10.0, delta=0.8)
        # with fewer than 250 valid days a side the seasonal terms are left out (registered rule)
        t, y, v = series(gaps=0.5, seed=3, seasonal=(0.0, 0.0))
        g = off.station_offset(t, y, v, (55480, 55520), CUT)
        self.assertFalse(g["seasonal"])
        self.assertAlmostEqual(g["step"][0], 10.0, delta=0.8)

    def test_loading_corrected(self):
        t, y, v = series()
        load = np.zeros_like(y)
        load[t >= 55500, 0] = 4.0
        f = off.station_offset(t, y + load, v, (55480, 55520), CUT, load_mm=load)
        self.assertAlmostEqual(off.corrected(f)[0], 10.0, delta=0.4)
        nan = load.copy()
        nan[:] = np.nan
        g = off.station_offset(t, y, v, (55480, 55520), CUT, load_mm=nan)
        self.assertIsNone(g["load"])

    def test_matched_pattern_and_terms(self):
        t, y, v = series(gaps=0.3, seed=5)
        f = off.station_offset(t, y, v, (55480, 55520), CUT)
        g = off.station_offset(t, y, np.ones(len(t), bool), (54900, 54940), CUT, seasonal=f["seasonal"],
                               pattern=f["pattern"])
        self.assertEqual(g["n_before"], f["n_before"])
        self.assertEqual(g["seasonal"], f["seasonal"])

    def test_mask_widening(self):
        self.assertEqual(off.episode_mask(1000, 1100), (970, 1130))
        self.assertEqual(off.episode_mask(1000, 1100, steps=[950]), (950, 1130))
        self.assertEqual(off.episode_mask(1000, 1100, steps=[950, 925]), (925, 1130))
        self.assertEqual(off.episode_mask(1000, 1100, steps=[1170]), (970, 1130))


class TestSites(unittest.TestCase):
    def test_d3_and_deciding(self):
        sites = {0: (30.0, 0.0), 1: (0.0, 20.0), 2: (12.0, 0.0), 3: (5.0, 0.0)}
        d3, dec = off.d3_of(sites)
        self.assertEqual(d3, 12.0)
        self.assertEqual(dec, [0, 1, 2])
        self.assertEqual(off.d3_of({0: (1.0, 0.0)}), (None, []))

    def test_residual_missing_third_rank_is_zero(self):
        sites = {0: (30.0, 0.0), 1: (20.0, 0.0), 2: (12.0, 0.0)}
        r, rest = off.residual_d3(sites, drop=[2])
        self.assertEqual(r, 0.0)
        self.assertEqual(len(rest), 2)

    def test_explain_rule(self):
        self.assertTrue(off.explains(9.0, 20.0, 20.0))
        self.assertFalse(off.explains(10.0, 30.0, 20.0))     # not below X/2
        self.assertFalse(off.explains(9.0, 15.0, 20.0))      # above 0.5 d3_hat

    def test_selection_and_removal_threshold(self):
        self.assertTrue(off.is_selected(12.0, 20.0, {"share": 0.95, "measurable": True}))
        self.assertFalse(off.is_selected(9.0, 20.0, {"share": 1.0, "measurable": True}))     # below X/2
        self.assertFalse(off.is_selected(30.0, 20.0, {"share": 0.94, "measurable": True}))   # not exceeded enough
        self.assertFalse(off.is_selected(30.0, 20.0, {"share": 1.0, "measurable": False}))
        self.assertEqual(off.removal_threshold(20.0, {"q95": 4.0}), 10.0)
        self.assertEqual(off.removal_threshold(20.0, {"q95": 14.0}), 14.0)
        self.assertEqual(off.removal_threshold(20.0, {"q95": None}), 10.0)


class TestNull(unittest.TestCase):
    def test_usable_part_excludes_own_reach_and_limit(self):
        mask = (55000, 55100)
        lo = 55030
        win = [[52000, 58000]]
        u = off.usable_null_starts(win, lo, mask, CUT)
        er = off.fit_reach(mask)
        pre = lo - mask[0]
        for a, b in u:
            for s in (a, b):
                m0 = s - pre
                r = off.fit_reach((m0, m0 + 100))
                self.assertFalse(off.reaches_intersect(r, er))
                self.assertGreaterEqual(r[0], 52000)
                self.assertLess(r[1], CUT)

    def test_short_usable_part_not_measurable(self):
        mask = (55000, 55100)
        u = off.usable_null_starts([[54500, 55600]], 55030, mask, CUT)
        self.assertLess(off.window_days(u), off.NULL_MIN_USABLE_D)

    def test_null_summary_rules(self):
        rng = np.random.default_rng(0)
        sites = {k: (10, 0) for k in range(6)}
        null = [{k: tuple(rng.normal(0, 2, 2)) for k in sites} for _ in range(100)]
        s = off.null_summary(null, sites)
        self.assertTrue(s["measurable"])
        self.assertEqual(s["n_valid"], 100)
        self.assertEqual(s["share"], 1.0)
        self.assertEqual(set(s["sigma"]), set(range(6)))
        self.assertTrue(off.is_selected(10.0, 20.0, s))
        # dates with fewer than 3 sites or under half the sites are invalid and are left out
        part = [dict(x) for x in null]
        for x in part[:10]:
            x.pop(3), x.pop(4), x.pop(5)
        p = off.null_summary(part, sites)
        self.assertEqual(p["n_valid"], 100)            # 3 of 6: half and 3 sites, valid
        for x in part[:10]:
            x.pop(2)
        p = off.null_summary(part, sites)
        self.assertEqual(p["n_valid"], 90)
        self.assertEqual(p["share"], 1.0)
        self.assertTrue(off.is_selected(10.0, 20.0, p))
        self.assertEqual(p["sigma_filled"], [])
        # no null estimates at all: not measurable, never selected
        e = off.null_summary([{} for _ in range(100)], sites)
        self.assertFalse(e["measurable"])
        self.assertEqual((e["share"], e["q95"], e["sigma"]), (0.0, None, {}))

    def test_beating_every_valid_date_with_many_invalid_dates(self):
        # 60 valid dates, all beaten; 40 dates with too few sites are left out, not counted against it
        sites = {k: (20.0, 0.0) for k in range(8)}
        valid = [{k: (2.0, 0.0) for k in range(8)} for _ in range(60)]
        thin = [{k: (2.0, 0.0) for k in range(3)} for _ in range(40)]
        s = off.null_summary(valid + thin, sites)
        self.assertEqual((s["n_valid"], s["n_exceed"], s["share"]), (60, 60, 1.0))
        self.assertTrue(s["measurable"])
        self.assertTrue(off.is_selected(20.0, 20.0, s))
        # 49 valid dates: not measurable (reported as such, not as "no net offset")
        s = off.null_summary(valid[:49] + thin, sites)
        self.assertFalse(s["measurable"])
        self.assertFalse(off.is_selected(20.0, 20.0, s))

    def test_paired_null_compares_on_the_same_sites(self):
        # the episode is large at sites 0-2 and small at 3-5; null dates that hold only sites 3-5 compare the
        # episode's small values there with the null, not its large third rank over all six sites
        sites = {0: (50.0, 0.0), 1: (50.0, 0.0), 2: (50.0, 0.0), 3: (1.0, 0.0), 4: (1.0, 0.0), 5: (1.0, 0.0)}
        full = [{k: (2.0, 0.0) for k in range(6)} for _ in range(60)]
        low = [{k: (2.0, 0.0) for k in (3, 4, 5)} for _ in range(40)]
        s = off.null_summary(full + low, sites)
        self.assertEqual(s["n_valid"], 100)
        self.assertEqual(s["n_exceed"], 60)
        self.assertAlmostEqual(s["share"], 0.6)
        self.assertFalse(off.is_selected(50.0, 20.0, s))
        s = off.null_summary(full, sites)
        self.assertEqual(s["share"], 1.0)

    def test_draw_days_inside(self):
        rng = np.random.default_rng(1)
        d = off.draw_days([[10, 20], [100, 105]], rng, 500)
        self.assertTrue(all((10 <= x <= 20) or (100 <= x <= 105) for x in d))


class TestLocalisation(unittest.TestCase):
    def test_step_is_localised_rate_change_is_not(self):
        t = np.arange(0, 1000)
        jump = off.station_jump(t, np.column_stack([10.0 * (t >= 500), np.zeros(1000)]), 495, 505)
        self.assertAlmostEqual(jump[0], 10.0)
        sites = {0: (10.0, 0.0), 1: (10.0, 0.0), 2: (10.0, 0.0)}
        self.assertTrue(off.localised({0: jump, 1: jump, 2: jump}, sites, [0, 1, 2]))
        slow = off.station_jump(t, np.column_stack([0.02 * np.clip(t - 200, 0, None), np.zeros(1000)]), 495, 505)
        self.assertFalse(off.localised({0: slow, 1: jump, 2: jump}, sites, [0, 1, 2]))
        self.assertFalse(off.localised({0: None, 1: jump, 2: jump}, sites, [0, 1, 2]))

    def test_missing_days(self):
        t = np.arange(0, 1000)
        keep = (t < 480) | (t > 540)
        self.assertIsNone(off.station_jump(t[keep], np.zeros((keep.sum(), 2)), 495, 505))


class TestChecks(unittest.TestCase):
    def test_incoherence(self):
        sites = {0: (10.0, 0.0), 1: (-10.0, 0.0), 2: (10.0, 0.0)}
        sig = {s: (1.0, 1.0) for s in sites}
        self.assertTrue(off.incoherent(sites, sig, lambda a, b: 20.0))
        self.assertFalse(off.incoherent(sites, sig, lambda a, b: 80.0))
        self.assertFalse(off.incoherent(sites, {s: (10.0, 10.0) for s in sites}, lambda a, b: 20.0))

    def test_campaign(self):
        self.assertTrue(off.campaign(3, 20, [0] * 100))
        self.assertFalse(off.campaign(2, 20, [0] * 100))
        self.assertTrue(off.campaign(2, 5, [0] * 100))
        self.assertFalse(off.campaign(3, 20, [3] * 100))

    def test_recurrence(self):
        sites = {0: (20.0, 0.0), 1: (15.0, 0.0), 2: (12.0, 0.0)}
        same = [dict(sites) for _ in range(3)]
        r = off.recurrence(sites, [0, 1, 2], 12.0, same)
        self.assertTrue(r["computable"] and r["vectors"] and r["size"])
        other = [{5: (20.0, 0.0), 6: (15.0, 0.0), 7: (8.0, 0.0)} for _ in range(3)]
        r = off.recurrence(sites, [0, 1, 2], 12.0, other)
        self.assertFalse(r["vectors"])
        self.assertTrue(r["size"])
        self.assertFalse(off.recurrence(sites, [0, 1, 2], 12.0, same[:2])["computable"])
        # a deciding site estimated in fewer than 3 shifts cannot carry "same vectors"
        sparse = [dict(sites), {0: (20.0, 0.0), 1: (15.0, 0.0), 5: (12.0, 0.0)},
                  {0: (20.0, 0.0), 1: (15.0, 0.0), 6: (12.0, 0.0)}]
        r = off.recurrence(sites, [0, 1, 2], 12.0, sparse)
        self.assertTrue(r["computable"])
        self.assertFalse(r["vectors"])

    def test_combination_needs_a_real_share_from_the_prediction(self):
        # 4 (a) leaves 10.1 mm; a prediction that takes it to 9.9 mm explains by the rule but removes 2 %
        self.assertFalse(off.combination_explains(9.9, 10.1, 5, 30.0, 20.0))
        self.assertTrue(off.combination_explains(4.0, 12.0, 5, 30.0, 20.0))
        self.assertFalse(off.combination_explains(4.0, 12.0, 2, 30.0, 20.0))     # fewer than 3 sites remain
        self.assertFalse(off.combination_explains(4.0, 9.0, 5, 30.0, 20.0))      # 4 (a) alone explains


def base(**kw):
    r = {"known": False, "quake_strong": False, "quake_strong_combo": False, "quake_weak": False, "post": False,
         "equip_a": False, "equip_b": False, "equip_c": False, "volcanic": False,
         "recur": {"computable": True, "vectors": False, "size": False}, "volcanic_available": True,
         "volcanic_computable": True, "localised": True, "n_sig_sites": 3, "resid_all": 20.0, "threshold": 10.0}
    r.update(kw)
    return r


class TestOutcomes(unittest.TestCase):
    def test_each_outcome(self):
        cases = [
            (base(known=True), "explained_strong"),
            (base(quake_strong=True), "explained_strong"),
            (base(recur={"computable": True, "vectors": True, "size": True}), "explained_strong"),
            (base(quake_strong_combo=True), "explained_strong_combination"),
            (base(quake_weak=True), "explained_weak"),
            (base(post=True), "explained_weak"),
            (base(equip_a=True), "explained_weak"),
            (base(equip_b=True), "explained_weak"),
            (base(equip_c=True), "explained_weak"),
            (base(recur={"computable": True, "vectors": False, "size": True}), "explained_weak"),
            (base(volcanic=True), "explained_weak"),
            (base(localised=False), "not_localised"),
            (base(n_sig_sites=2), "not_significant"),
            (base(resid_all=9.0), "below_threshold_after_removals"),
            (base(recur={"computable": False, "vectors": False, "size": False}), "untestable"),
            (base(volcanic_computable=False), "untestable"),
            (base(volcanic_available=False), "untestable"),
            (base(), "unexplained"),
        ]
        for r, want in cases:
            self.assertEqual(off.decide_outcome(r)[0], want, r)

    def test_order(self):
        self.assertEqual(off.decide_outcome(base(known=True, localised=False))[0], "explained_strong")
        self.assertEqual(off.decide_outcome(base(quake_weak=True, localised=False))[0], "explained_weak")
        self.assertEqual(off.decide_outcome(base(localised=False, n_sig_sites=0))[0], "not_localised")
        self.assertEqual(off.decide_outcome(base(n_sig_sites=0, resid_all=0.0))[0], "not_significant")

    def test_recurrence_gate_turns_vectors_weak(self):
        r = base(recur={"computable": True, "vectors": True, "size": False})
        self.assertEqual(off.decide_outcome(r, {"recurrence_strong": False}), ("explained_weak", "recurrence_vectors"))

    def test_incoherence_gate_drops_check_4c(self):
        r = base(equip_c=True)
        self.assertEqual(off.decide_outcome(r, {"incoherence": False})[0], "unexplained")

    def test_n_open(self):
        self.assertFalse(off.in_n_open("explained_strong"))
        self.assertFalse(off.in_n_open("explained_strong_combination"))
        for o in off.OUTCOMES[2:]:
            self.assertTrue(off.in_n_open(o))


class TestGates(unittest.TestCase):
    def test_gate_share(self):
        self.assertEqual(off.gate_share(1, 10, 0.1), (0.1, False))
        self.assertEqual(off.gate_share(2, 10, 0.1), (0.2, True))
        self.assertEqual(off.gate_share(0, 0, 0.1), (None, None))

    def test_rate_statement(self):
        s = off.rate_statement(0, 0.8, 1000.0)
        self.assertAlmostEqual(s["n95"], 2.9957, places=3)
        self.assertAlmostEqual(s["R95"], 2.9957 / 800.0, places=6)
        self.assertEqual(s["label"], "rate limit")
        self.assertEqual(off.rate_statement(0, 0.4, 1000.0)["label"], "not informative")
        self.assertEqual(off.rate_statement(0, 0.8, 50.0)["label"], "beyond validated density")
        self.assertEqual(off.rate_statement(3, None, 100.0)["label"], "not informative")


if __name__ == "__main__":
    unittest.main()
