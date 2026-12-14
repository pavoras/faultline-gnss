"""Tests for the seasonal noise scale of the site fields (faultline.seasonal), on synthetic data."""
import datetime as dt
import os
import sys
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from faultline import seasonal as se  # noqa: E402
from faultline.io_ngl import date_to_mjd  # noqa: E402


def mjd(s):
    return date_to_mjd(dt.date.fromisoformat(s))


def rsd(a):
    a = a[np.isfinite(a)]
    return 1.4826 * np.median(np.abs(a - np.median(a)))


class TestPhase(unittest.TestCase):
    def test_year_and_phase(self):
        y, ph = se.year_and_phase([mjd("2004-01-01"), mjd("2004-12-31"), mjd("2005-12-31"), mjd("2005-07-02")])
        self.assertEqual(y.tolist(), [2004, 2004, 2005, 2005])
        self.assertAlmostEqual(ph[0], 0.5 * 365.25 / 366)
        self.assertAlmostEqual(ph[1], 365.5 * 365.25 / 366)
        self.assertAlmostEqual(ph[2], 364.5 * 365.25 / 365)
        self.assertTrue(np.all((ph >= 0) & (ph < se.YEAR_DAYS)))

    def test_bins_are_two_months_and_circular(self):
        ph = np.linspace(0, se.YEAR_DAYS, 2000, endpoint=False)
        m = se.bin_membership(ph)
        self.assertTrue(np.all(m.sum(axis=0) >= 2))          # every value in (at least) two bins
        self.assertTrue(m[0, 0] and m[-1, 0])                 # 1 January: in the January and December bins
        # knots: bin centres in season time, consecutive across the turn of the year
        k = se.knot_coordinate([mjd("2004-01-16"), mjd("2004-12-16"), mjd("2005-01-16")])
        self.assertAlmostEqual(k[1] - k[0], 11.0, delta=0.05)
        self.assertAlmostEqual(k[2] - k[1], 1.0, delta=0.05)
        self.assertAlmostEqual(k[0] % se.N_BINS, 0.0, delta=0.05)


class TestFactors(unittest.TestCase):
    def setUp(self):
        self.grid = np.arange(mjd("2004-01-01"), mjd("2016-01-01"), dtype=np.int64)
        self.months = (self.grid.astype("timedelta64[D]") + np.datetime64("1858-11-17")).astype(
            "datetime64[M]").astype(np.int64) % 12 + 1
        self.winter = np.isin(self.months, (12, 1, 2))
        rng = np.random.default_rng(1)
        phase = se.year_and_phase(self.grid)[1]
        self.sd = np.exp(0.4 * np.cos(2 * np.pi * (phase - 15.0) / se.YEAR_DAYS))     # largest in mid January
        self.row = rng.standard_normal(len(self.grid)) * self.sd

    def test_winter_noise_is_scaled_to_the_rest(self):
        before = rsd(self.row[self.winter]) / rsd(self.row[~self.winter])
        self.assertGreater(before, 1.6)
        out, summary = se.apply(self.row[None, :], self.grid)
        after = rsd(out[0][self.winter]) / rsd(out[0][~self.winter])
        self.assertLess(abs(after - 1.0), 0.1)
        for m in (1, 4, 7, 10):                                # every month near the whole-year spread
            self.assertLess(abs(rsd(out[0][self.months == m]) / rsd(out[0]) - 1.0), 0.12)
        # a step at the turn of a month is smoothed over about a month on either side
        step = np.random.default_rng(4).standard_normal(len(self.grid)) * np.where(self.winter, 2.0, 1.0)
        out, _ = se.apply(step[None, :], self.grid)
        self.assertLess(rsd(out[0][self.months == 1]) / rsd(out[0][self.months == 7]), 1.15)
        self.assertGreater(rsd(out[0][self.months == 12]) / rsd(out[0][self.months == 7]), 1.15)
        self.assertEqual((summary["rows_scaled"], summary["rows_too_few_years"]), (1, 0))
        self.assertEqual(out.dtype, np.float32)

    def test_stationary_noise_is_left_nearly_unchanged(self):
        rng = np.random.default_rng(2)
        row = rng.standard_normal(len(self.grid))
        f, info = se.seasonal_factors(row, self.grid)
        self.assertTrue(info["applied"])
        self.assertEqual(info["knots_set"], info["knots"])
        self.assertLess(np.abs(np.log(f)).max(), 0.2)
        self.assertTrue(np.all(np.abs(np.diff(np.log(f))) < 0.02))         # continuous, no jump at New Year

    def test_a_transient_does_not_scale_itself(self):
        # leave-out by time distance: the factors within about half a year of a transient do not
        # depend on it, also across New Year; further away they see it a little
        for centre in ("2009-07-15", "2010-01-01"):
            c = mjd(centre)
            y = np.abs(self.grid - c) < 30
            bumped = self.row.copy()
            bumped[y] += 6.0 * np.cos(np.linspace(-np.pi / 2, np.pi / 2, int(y.sum())))
            f0, _ = se.seasonal_factors(self.row, self.grid)
            f1, _ = se.seasonal_factors(bumped, self.grid)
            near = np.abs(self.grid - c) + 30 <= 183          # every value of the transient within 183 days
            np.testing.assert_array_equal(f0[near], f1[near], err_msg=centre)
            self.assertFalse(np.array_equal(f0[~near], f1[~near]), centre)
            self.assertLess(np.abs(np.log(f1[~near] / f0[~near])).max(), 0.3)

    def test_gaps_short_records_and_clipping(self):
        row = self.row.copy()
        row[100:400] = np.nan
        row[5] = 50.0
        out, _ = se.apply(row[None, :], self.grid)
        self.assertTrue(np.isnan(out[0, 100:400]).all())
        self.assertTrue(np.isfinite(out[0, :100]).all())
        self.assertEqual(float(out[0, 5]), se.Z_CLIP)
        short = np.full(len(self.grid), np.nan)
        short[:3 * 365] = self.row[:3 * 365]                  # three calendar years: unchanged
        out, summary = se.apply(short[None, :], self.grid)
        np.testing.assert_array_equal(out[0], short.astype(np.float32))
        self.assertEqual(summary["rows_too_few_years"], 1)
        empty = np.full((2, len(self.grid)), np.nan)
        mask = np.array([False, True])
        out, summary = se.apply(np.vstack([self.row, self.row]), self.grid, row_mask=mask)
        np.testing.assert_array_equal(out[0], self.row.astype(np.float32))
        self.assertEqual(summary["rows_scaled"], 1)
        out, _ = se.apply(empty, self.grid)
        self.assertTrue(np.isnan(out).all())
        # accumulation over blocks
        acc = se.new_summary()
        se.apply(self.row[None, :], self.grid, acc=acc)
        _, summary = se.apply(self.row[None, :], self.grid, acc=acc)
        self.assertEqual(summary["rows_scaled"], 2)
        self.assertEqual(len(summary["factor_p01_p05_p50_p95_p99"]), 5)

    def test_factor_limits_and_thin_knots(self):
        rng = np.random.default_rng(3)
        row = rng.standard_normal(len(self.grid))
        row[self.months == 1] *= 50.0                          # huge in January
        f, info = se.seasonal_factors(row, self.grid)
        self.assertGreater(info["clip_high"], 0)
        self.assertTrue(np.all((f >= se.FACTOR_LIMITS[0]) & (f <= se.FACTOR_LIMITS[1])))
        thin = np.full(len(self.grid), np.nan)
        thin[::40] = row[::40]                                 # about 9 values a year: no knot has 30 in its bin
        f, info = se.seasonal_factors(thin, self.grid)
        self.assertEqual((info["knots_set"], info["knots_too_few"]), (0, info["knots"]))
        np.testing.assert_array_equal(f[np.isfinite(thin)], 1.0)


class TestPooled(unittest.TestCase):
    def setUp(self):
        self.grid = np.arange(mjd("2002-01-01"), mjd("2016-01-01"), 2, dtype=np.int64)
        months = (self.grid.astype("timedelta64[D]") + np.datetime64("1858-11-17")).astype(
            "datetime64[M]").astype(np.int64) % 12 + 1
        self.jan, self.jul = months == 1, months == 7
        phase = se.year_and_phase(self.grid)[1]
        self.level = np.exp(0.5 * np.cos(2 * np.pi * (phase - 15.0) / se.YEAR_DAYS))
        rng = np.random.default_rng(5)
        self.V = (rng.chisquare(2, (60, len(self.grid))) * self.level[None, :]).astype(np.float32)
        self.V[rng.random(self.V.shape) < 0.1] = np.nan

    def test_quantile_excluding_is_exact(self):
        rng = np.random.default_rng(1)
        a = np.round(rng.random(500), 2)                       # with ties
        ex = [np.sort(a[50:120]), np.sort(a[300:310])]
        rest = np.concatenate([a[:50], a[120:300], a[310:]])
        for q in (0.1, 0.5, 0.9, 1.0):
            self.assertEqual(se._quantile_excluding(np.sort(a), ex, q),
                             float(np.quantile(rest, q, method="inverted_cdf")))
        self.assertIsNone(se._quantile_excluding(np.sort(a[:10]), [np.sort(a[:10])], 0.9))

    def test_regional_season_is_removed(self):
        G, summary = se.pooled_factor(self.V, self.grid)
        q = lambda X, m: np.nanquantile(X[:, m], 0.9)
        self.assertGreater(q(self.V, self.jan) / q(self.V, self.jul), 2.0)
        S = self.V / G[None, :]
        self.assertLess(abs(q(S, self.jan) / q(S, self.jul) - 1.0), 0.15)
        self.assertEqual(summary["knots_set"], summary["knots"])
        self.assertEqual(summary["clip_low"] + summary["clip_high"], 0)
        self.assertEqual(summary["pooled_values"], int(np.isfinite(self.V).sum()))
        self.assertTrue(np.all(np.abs(np.diff(np.log(G))) < 0.05))

    def test_a_local_transient_does_not_scale_itself_or_others_much(self):
        G0, _ = se.pooled_factor(self.V, self.grid)
        for centre in ("2008-07-15", "2009-01-01"):
            c = mjd(centre)
            ev = np.abs(self.grid - c) < 20
            V = self.V.copy()
            V[:5, ev] += 200.0                                # a large episode in 5 of 60 neighbourhoods
            G1, _ = se.pooled_factor(V, self.grid)
            near = np.abs(self.grid - c) + 20 <= 183
            np.testing.assert_array_equal(G0[near], G1[near], err_msg=centre)
            self.assertLess(np.abs(np.log(G1 / G0)).max(), 0.1, centre)

    def test_thin_bins_and_clip_are_counted(self):
        few = self.V[:2, ::10]                                 # a few values per bin: no knot set
        G, summary = se.pooled_factor(few, self.grid[::10])
        self.assertEqual(summary["knots_set"], 0)
        self.assertEqual(summary["knots_too_few"], summary["knots"])
        np.testing.assert_array_equal(G, 1.0)
        V = self.V.copy()
        V[:, self.jan] *= 100.0
        G, summary = se.pooled_factor(V, self.grid)
        self.assertGreater(summary["clip_high"], 0)
        self.assertLessEqual(G.max(), se.STAT_FACTOR_LIMITS[1] + 1e-9)
        G, summary = se.pooled_factor(np.full((3, len(self.grid)), np.nan), self.grid)
        np.testing.assert_array_equal(G, 1.0)
        self.assertEqual(se.check_stat_variant("region"), "region")
        with self.assertRaises(ValueError):
            se.check_stat_variant("neighbourhood")

    def test_variant_check(self):
        self.assertEqual(se.check_variant("site"), "site")
        with self.assertRaises(ValueError):
            se.check_variant("pooled")


if __name__ == "__main__":
    unittest.main()
