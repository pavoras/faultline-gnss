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
        f = np.exp(np.linspace(-0.5, 0.5, se.N_BINS))
        np.testing.assert_allclose(se.interpolate(f, se.bin_centres()), f)
        # continuous across the turn of the year
        a, b = se.interpolate(f, [se.YEAR_DAYS - 1e-6]), se.interpolate(f, [0.0])
        self.assertAlmostEqual(float(a[0]), float(b[0]), places=5)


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
        self.assertLess(np.abs(np.log(f)).max(), 0.15)

    def test_a_transient_does_not_scale_itself(self):
        # the factors of the year that holds a transient do not depend on it
        y = (self.grid >= mjd("2009-06-15")) & (self.grid < mjd("2009-08-15"))
        bumped = self.row.copy()
        bumped[y] += 6.0 * np.sin(np.linspace(0, np.pi, int(y.sum())))
        f0, _ = se.seasonal_factors(self.row, self.grid)
        f1, _ = se.seasonal_factors(bumped, self.grid)
        in_2009 = (self.grid >= mjd("2009-01-01")) & (self.grid < mjd("2010-01-01"))
        np.testing.assert_array_equal(f0[in_2009], f1[in_2009])
        self.assertFalse(np.array_equal(f0[~in_2009], f1[~in_2009]))      # other years see it a little
        self.assertLess(np.abs(np.log(f1[~in_2009] / f0[~in_2009])).max(), 0.3)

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

    def test_factor_limits_and_thin_bins(self):
        rng = np.random.default_rng(3)
        n = 400
        values = rng.standard_normal(n)
        years = np.repeat(np.arange(2000, 2010), n // 10)
        phase = np.tile(np.linspace(0, se.YEAR_DAYS, n // 10, endpoint=False), 10)
        values[phase < 20] *= 50.0                             # huge in early January
        F = se.bin_factors(values, years, se.bin_membership(phase))
        self.assertTrue(np.all((F >= se.FACTOR_LIMITS[0]) & (F <= se.FACTOR_LIMITS[1])))
        thin = se.bin_factors(values[:40], years[:40], se.bin_membership(phase[:40]))
        np.testing.assert_array_equal(thin, np.ones(se.N_BINS))   # one year only: no factor

    def test_statistic_factors_follow_the_upper_tail(self):
        # same bulk all year, heavier upper tail in winter: the spread factor barely moves, the
        # quantile factor does, and the scaled statistic has the same 0.99 quantile in winter and summer
        rng = np.random.default_rng(6)
        stat = rng.chisquare(2, len(self.grid))
        heavy = self.winter & (rng.random(len(self.grid)) < 0.03)
        stat[heavy] *= 6.0
        f_site, _ = se.seasonal_factors(stat, self.grid)
        G, summary = se.scale_statistic(stat[None, :], self.grid)
        self.assertEqual(summary, {"rows_scaled": 1, "rows_too_few_years": 0})
        jan, jul = self.months == 1, self.months == 7
        self.assertLess(f_site[jan].mean() / f_site[jul].mean(), 1.2)
        self.assertGreater(G[0][jan].mean() / G[0][jul].mean(), 1.8)
        s = stat / G[0]
        q = lambda m: np.quantile(s[m], 0.99)
        self.assertLess(abs(q(jan) / q(jul) - 1.0), 0.35)
        self.assertTrue(np.all((G >= se.STAT_FACTOR_LIMITS[0]) & (G <= se.STAT_FACTOR_LIMITS[1])))
        G, summary = se.scale_statistic(np.vstack([np.full(len(self.grid), np.nan), stat[:]]), self.grid)
        np.testing.assert_array_equal(G[0], 1.0)
        self.assertEqual(se.check_stat_variant("neighbourhood"), "neighbourhood")
        with self.assertRaises(ValueError):
            se.check_stat_variant("site")

    def test_variant_check(self):
        self.assertEqual(se.check_variant("site"), "site")
        with self.assertRaises(ValueError):
            se.check_variant("pooled")


if __name__ == "__main__":
    unittest.main()
