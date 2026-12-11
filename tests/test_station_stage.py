"""Synthetic tests of the Line A per-station stage (docs/lineA_design.md, 1 and 5.1).

All series are built here; no real data are read. Positions are generated in
millimetres and passed to the stage in metres.

Where a property holds only within limits, the test asserts the limit and its
docstring gives the measured numbers.
"""
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import station_stage as ss  # noqa: E402

O = ss.GRID_ORIGIN_MJD      # 49353 = 1994-01-01
END = 58484                 # 2019-01-01, exclusive
T0 = O + 2100               # event day used in the lobe tests; on the grid of lags 7, 30, 120


def rsd(a):
    """Robust standard deviation of the finite values."""
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return 1.4826 * np.median(np.abs(a - np.median(a)))


def rms(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return math.sqrt(np.mean(a ** 2))


def white(rng, n, sd=1.0):
    return sd * rng.standard_normal((n, 3))


def flicker(rng, n, sd=1.0):
    """Noise with a 1/f power spectrum; day-to-day scatter as white noise of `sd`."""
    out = np.empty((n, 3))
    f = np.fft.rfftfreq(n)
    amp = np.zeros_like(f)
    amp[1:] = f[1:] ** -0.5
    for c in range(3):
        spec = amp * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
        x = np.fft.irfft(spec, n)
        out[:, c] = x / np.std(np.diff(x)) * math.sqrt(2.0) * sd
    return out


def run(mjd, x_mm, kernel, lags=ss.LAGS, end=END, bad=None, origin=O):
    x_mm = np.asarray(x_mm, dtype=np.float64)
    if x_mm.ndim == 1:
        x_mm = np.stack([x_mm] * 3, axis=1)
    return ss.compute_station(mjd, x_mm * 1e-3, bad, kernel, lags, origin, end)


def col(res, tau, name, c=0):
    return res["per_lag"][tau][name][:, c].astype(np.float64)


def corrected(res, mjd, x, c=0):
    """The positions that enter the windows: x minus the rate and seasonal terms
    that the stage reports as subtracted (component c, mm)."""
    mjd = np.asarray(mjd)
    out = np.asarray(x, dtype=np.float64) - res["rate"][c] / 365.25 * (mjd - res["first_mjd"])
    if res["seasonal_applied"]:
        out = out - ss.seasonal_model(res["seasonal_coef"], mjd)[c]
    return out


def reference_D(mjd, x, tau, kernel, grid):
    """Slow, literal reading of design 1.3 and 1.4 for one component.

    Windows are the real intervals of the design text; a window holds the
    integer days d with a <= d < b. A median needs at least half of the days
    and the mean date of the days present within 0.1 tau of the middle of the
    window (the middle of the days a .. b - 1 is at a + (tau - 1) / 2).
    """
    have = dict(zip(np.asarray(mjd).tolist(), np.asarray(x, dtype=np.float64).tolist()))

    def med(a, b):
        days = range(math.ceil(a), math.ceil(b))
        assert len(days) == tau
        there = [d for d in days if d in have]
        if 2 * len(there) < tau:
            return float("nan")
        if abs(sum(there) / len(there) - (days[0] + (tau - 1) / 2.0)) > 0.1 * tau + 1e-9:
            return float("nan")
        return float(np.median([have[d] for d in there]))

    out = []
    for t in np.asarray(grid).tolist():
        if kernel == "d2":
            out.append(med(t + 0.5 * tau, t + 1.5 * tau) - 2.0 * med(t - 0.5 * tau, t + 0.5 * tau)
                       + med(t - 1.5 * tau, t - 0.5 * tau))
        else:
            out.append(med(t, t + tau) - med(t - tau, t))
    return np.array(out)


def seasonal3(mjd, amp=3.0):
    """Annual, semi-annual and draconitic sinusoids of the same amplitude (mm)."""
    t = np.asarray(mjd) - 51544.0
    return (amp * np.sin(2 * np.pi * t / 365.25 + 0.3) + amp * np.sin(2 * np.pi * t / 182.625 + 1.1)
            + amp * np.sin(2 * np.pi * t / 351.6 + 2.0))


def raw_D(mjd, x, tau, kernel, end=END):
    """Kernel values of a series as it is: no cleaning, no rate, no seasonal step."""
    mjd = np.asarray(mjd)
    dense = ss._dense(mjd, np.stack([np.asarray(x, dtype=np.float64)] * 3, axis=1),
                      int(mjd[0]), int(mjd[-1]) + 1)
    return ss.kernel_values(dense, int(mjd[0]), ss.grid_times(tau, O, end), tau, kernel)[:, 0]


class TestHelpers(unittest.TestCase):
    def test_years(self):
        self.assertEqual(int(ss.mjd_to_year(49353)), 1994)
        self.assertEqual(int(ss.mjd_to_year(49352)), 1993)
        self.assertEqual(int(ss.mjd_to_year(58483)), 2018)
        self.assertEqual(int(ss.mjd_to_year(58484)), 2019)
        self.assertEqual(int(ss.year_start_mjd(1994)), 49353)
        self.assertEqual(int(ss.year_start_mjd(2019)), 58484)
        self.assertEqual(int(ss.year_start_mjd(2000)), 51544)
        y = ss.mjd_to_year(np.arange(40000, 62000))
        self.assertTrue((np.diff(y) >= 0).all())
        for year in range(1970, 2030):   # leap years included
            self.assertEqual(int(ss.mjd_to_year(ss.year_start_mjd(year))), year)
            self.assertEqual(int(ss.mjd_to_year(ss.year_start_mjd(year) - 1)), year - 1)

    def test_masked_median(self):
        rng = np.random.default_rng(0)
        a = rng.standard_normal((200, 9))
        a[rng.random(a.shape) < 0.4] = np.nan
        a[0] = np.nan                                   # an all-NaN row
        med, count = ss.masked_median(a, 1)
        for i in range(len(a)):
            v = a[i][np.isfinite(a[i])]
            self.assertEqual(count[i], len(v))
            if len(v) == 0:
                self.assertTrue(np.isnan(med[i]))
            else:
                self.assertAlmostEqual(med[i], float(np.median(v)), places=12)
        med5, _ = ss.masked_median(a, 5)
        self.assertTrue(np.isnan(med5[count < 5]).all())
        self.assertTrue(np.isfinite(med5[count >= 5]).all())

    def test_grid(self):
        steps = {3: 1, 7: 1, 14: 3, 30: 7, 60: 15, 120: 30, 240: 60, 480: 120, 960: 240}
        sizes = {3: 9131, 7: 9131, 14: 3044, 30: 1305, 60: 609, 120: 305, 240: 153, 480: 77, 960: 39}
        for tau in ss.LAGS:
            g = ss.grid_times(tau, O, END)
            self.assertEqual(ss.grid_step(tau), steps[tau])
            self.assertEqual(g.dtype, np.int32)
            self.assertEqual(int(g[0]), O)
            self.assertEqual(len(g), sizes[tau])
            self.assertTrue((np.diff(g) == steps[tau]).all())
            self.assertLess(int(g[-1]), END)
            self.assertGreaterEqual(int(g[-1]) + steps[tau], END)
        self.assertEqual([ss.min_valid_days(t) for t in (3, 7, 14, 30)], [2, 4, 7, 15])


class TestLastTimeBefore(unittest.TestCase):
    """The time convention: the value at grid time t rests on days on both sides of t."""

    def test_definition(self):
        """The last grid time whose windows end before the event day: at it and
        before it D is untouched by anything from the event day on; at the next
        grid time it is not. Checked on a strictly falling series with a large step
        up on day E, where one moved day changes a window median."""
        n = 4000
        days = np.arange(n, dtype=np.float64)
        plain = np.stack([-days, -2.0 * days, -0.5 * days])
        for E in (O + 2003, O + 2040, O + 2100):
            stepped = plain + 1e4 * (O + np.arange(n) >= E)
            for kernel in ss.KERNELS:
                for tau in ss.LAGS:
                    last = ss.last_time_before(E, tau, kernel)
                    grid = ss.grid_times(tau, O, O + n)
                    self.assertIn(last, grid.tolist())
                    # the last day used at grid time t
                    reach = last - tau // 2 + 2 * tau - 1 if kernel == "d2" else last + tau - 1
                    self.assertLess(reach, E)
                    self.assertGreaterEqual(reach + ss.grid_step(tau), E)
                    a = ss.kernel_values(plain, O, grid, tau, kernel)
                    b = ss.kernel_values(stepped, O, grid, tau, kernel)
                    before = grid <= last
                    np.testing.assert_array_equal(a[before], b[before])
                    nxt = np.flatnonzero(grid == last + ss.grid_step(tau))[0]
                    self.assertTrue((a[nxt] != b[nxt]).all(), "%s lag %d" % (kernel, tau))
        self.assertEqual(ss.last_time_before(O + 100, 30), O + 49)       # 100 - 60 + 15 = 55, grid step 7
        self.assertEqual(ss.last_time_before(O + 100, 30, "d1"), O + 70)
        self.assertEqual(ss.last_time_before(O + 100, 3), O + 95)
        self.assertEqual(ss.last_time_before(O + 100, 30, "d2", O + 6), O + 55)
        self.assertIsNone(ss.last_time_before(O + 44, 30))               # no grid time early enough
        self.assertEqual(ss.last_time_before(O + 45, 30), O)
        with self.assertRaises(ValueError):
            ss.last_time_before(O + 100, 30, "d3")

    def test_values_before_an_event(self):
        """A 10 mm step on day E in a 16-year record (1 mm white noise, 3 mm seasonal
        signals, 20 mm/yr), E after 11 years.

        Run with end_mjd = E: the step cannot enter anything, so the output is
        bitwise the same with and without the step, at all grid times.

        Run over the whole record: R at the grid times up to last_time_before(E)
        differs from the run that ends at E, because rate, seasonal terms and
        centring median come from the whole record. Measured, largest difference
        over all lags (root mean square in brackets): d2 0.34 mm (0.10), d1 0.22 mm
        (0.08); without the step, from the five additional years alone, 0.23 and
        0.12 mm. Bound 0.6 mm, against 10 mm of the step. z differs by up to 2.0
        (d2) and 2.4 (d1), because the step also raises the scale of the years
        before it (at lag 60, last year before the step: 1.3 to 1.6 times for d2,
        1.2 to 1.3 times for d1): pre-event statistics need the run that ends at E."""
        mjd = np.arange(O, O + 6000)
        E = O + 4003
        x = white(np.random.default_rng(60), len(mjd)) + (seasonal3(mjd) + 20.0 / 365.25 * (mjd - mjd[0]))[:, None]
        stepped = x + 10.0 * (mjd >= E)[:, None]
        for kernel in ss.KERNELS:
            full = run(mjd, stepped, kernel, end=O + 6000)
            cut_step = run(mjd, stepped, kernel, end=E)
            cut_plain = run(mjd, x, kernel, end=E)
            for name in ("rate", "seasonal_coef", "seasonal_passes"):
                np.testing.assert_array_equal(cut_step[name], cut_plain[name])
            for tau in ss.LAGS:
                a, b, c = (r["per_lag"][tau] for r in (full, cut_step, cut_plain))
                for name in ("grid", "D", "R", "z", "scale", "center"):
                    np.testing.assert_array_equal(b[name], c[name])
                last = ss.last_time_before(E, tau, kernel)
                n = int(np.searchsorted(b["grid"], last, side="right"))
                self.assertEqual(int(b["grid"][n - 1]), last)
                self.assertTrue(np.isfinite(b["R"][n - 1]).all())            # valid in the run that ends at E
                np.testing.assert_array_equal(a["grid"][:n], b["grid"][:n])
                np.testing.assert_array_equal(np.isnan(a["R"][:n]), np.isnan(b["R"][:n]))
                diff = a["R"][:n].astype(np.float64) - b["R"][:n]
                self.assertLess(np.nanmax(np.abs(diff)), 0.6, "%s lag %d" % (kernel, tau))
                if tau == 60:
                    # the scale of the last year before the step is raised by the step
                    year = int(ss.mjd_to_year(last)) - int(a["scale_years"][0])
                    self.assertTrue((a["scale"][year] > 1.15 * b["scale"][year]).all(), kernel)


class TestCleaning(unittest.TestCase):
    def test_bad_sigma_and_outlier_counts(self):
        rng = np.random.default_rng(1)
        mjd = np.arange(O, O + 1500)
        x = white(rng, len(mjd))
        bad = np.zeros(len(mjd), dtype=bool)
        bad[[10, 500]] = True
        x[10] = 9e5                                     # flagged day with a wild value
        x[700, 1] += 40.0                               # gross outlier in north only
        x[900, 2] += 17.0                               # 17 mm in up: below 6 x 3 mm floor
        x[1000, 0] = np.nan
        keep, counts, outliers = ss.clean(mjd, x, bad)
        self.assertEqual(counts, dict(n_days=1500, n_nonfinite=1, n_bad_sigma=2, n_outliers=1,
                                      n_flagged_kept=0, n_used=1496))
        self.assertFalse(keep[[10, 500, 700, 1000]].any())
        self.assertTrue(keep[900])
        self.assertEqual(int(keep.sum()), 1496)
        # the dropped day and its deviation from the running median are returned
        self.assertEqual(outliers["mjd"].dtype, np.int32)
        self.assertEqual(outliers["dev"].dtype, np.float32)
        self.assertEqual(outliers["mjd"].tolist(), [O + 700])
        self.assertEqual(outliers["dev"].shape, (1, 3))
        self.assertAlmostEqual(float(outliers["dev"][0, 1]), 40.0, delta=4.0)
        self.assertLess(abs(float(outliers["dev"][0, 0])), 4.0)

    def test_floor_and_per_year_scale(self):
        mjd = np.arange(O, O + 730)                     # 1994 and 1995
        rng = np.random.default_rng(2)
        x = np.zeros((730, 3))
        x[365:] = 4.0 * rng.standard_normal((365, 3))   # 1995 is noisy
        x[100, 0] = 6.5                                 # quiet year: floor 1 mm, limit 6 mm
        x[200, 0] = 5.5
        x[150, 2] = 17.0                                # up: floor 3 mm, limit 18 mm
        x[160, 2] = 19.0
        x[500] = 0.0
        x[500, 0] = 12.0                                # 3 sigma of the noisy year: kept
        keep, counts, outliers = ss.clean(mjd, x)
        self.assertEqual(np.flatnonzero(~keep).tolist(), [100, 160])
        self.assertEqual(counts["n_outliers"], 2)
        self.assertEqual(outliers["mjd"].tolist(), [O + 100, O + 160])
        np.testing.assert_allclose(outliers["dev"], [[6.5, 0, 0], [0, 0, 19.0]], atol=1e-6)

    def test_step_is_kept(self):
        rng = np.random.default_rng(3)
        mjd = np.arange(O, O + 1000)
        x = white(rng, 1000)
        x[500:] += 80.0
        keep, counts, _ = ss.clean(mjd, x)
        self.assertEqual(counts["n_outliers"], 0)
        self.assertEqual(counts["n_flagged_kept"], 0)
        self.assertTrue(keep.all())

    def test_only_isolated_outliers_are_dropped(self):
        """A run of up to 3 flagged days is dropped, a run of more than 3 is kept.
        Flagged days form one run if no usable day lies between them and they are at
        most 3 calendar days apart."""
        n = 2000

        def dropped(flag_idx, missing=()):
            x = np.zeros((n, 3))
            x[list(flag_idx), 0] = 50.0
            sel = np.ones(n, dtype=bool)
            sel[list(missing)] = False
            mjd = np.arange(O, O + n)[sel]
            keep, counts, outliers = ss.clean(mjd, x[sel])
            self.assertEqual(counts["n_outliers"] + counts["n_flagged_kept"], len(flag_idx))
            self.assertEqual(counts["n_outliers"], int((~keep).sum()))
            self.assertEqual(outliers["mjd"].tolist(), mjd[~keep].tolist())
            if len(outliers["mjd"]):
                np.testing.assert_allclose(outliers["dev"][:, 0], 50.0, atol=1e-6)
            return (mjd[~keep] - O).tolist()

        self.assertEqual(dropped([500]), [500])
        self.assertEqual(dropped([500, 501, 502]), [500, 501, 502])
        self.assertEqual(dropped([500, 501, 502, 503]), [])
        self.assertEqual(dropped(range(500, 512)), [])
        # two runs with a good day between them are judged separately
        self.assertEqual(dropped([500, 501, 503, 504, 505]), [500, 501, 503, 504, 505])
        self.assertEqual(dropped([500, 502, 503, 504, 505, 900]), [500, 900])
        # one or two missing days inside a run do not split it ...
        self.assertEqual(dropped([500, 501, 503, 504], missing=[502]), [])
        self.assertEqual(dropped([500, 501, 504, 505], missing=[502, 503]), [])
        # ... a gap of three missing days does (the flagged days are 4 days apart)
        self.assertEqual(dropped([500, 501, 505, 506], missing=[502, 503, 504]), [500, 501, 505, 506])

    def test_single_outlier_leaves_no_trace(self):
        """(g) A 500 mm day is treated exactly like a missing day, and it is listed."""
        rng = np.random.default_rng(4)
        mjd = np.arange(O + 100, O + 100 + 4000)
        x = white(rng, len(mjd))
        k = 2222
        x_out = x.copy()
        x_out[k, 1] += 500.0
        for kernel in ss.KERNELS:
            lags = (3, 7, 14, 30, 60, 120)
            with_outlier = run(mjd, x_out, kernel, lags, end=O + 4200)
            removed = run(np.delete(mjd, k), np.delete(x, k, axis=0), kernel, lags, end=O + 4200)
            self.assertEqual(with_outlier["n_outliers"], 1)
            self.assertEqual(removed["n_outliers"], 0)
            self.assertEqual(with_outlier["n_used"], len(mjd) - 1)
            self.assertEqual(with_outlier["outlier_mjd"].tolist(), [int(mjd[k])])
            self.assertAlmostEqual(float(with_outlier["outlier_dev"][0, 1]), 500.0, delta=4.0)
            self.assertEqual(len(removed["outlier_mjd"]), 0)
            for tau in lags:
                for name in ("D", "R", "z"):
                    np.testing.assert_array_equal(with_outlier["per_lag"][tau][name],
                                                  removed["per_lag"][tau][name])
                z = with_outlier["per_lag"][tau]["z"]
                g = with_outlier["per_lag"][tau]["grid"]
                near = np.abs(g - int(mjd[k])) <= 2 * tau
                self.assertLess(np.nanmax(np.abs(z[near])), 4.5)

    def test_short_transient_survives_and_outlier_is_listed(self):
        """A transient of 20 mm lasting 6 days (all six days exceed the outlier limit)
        is kept as a run of more than 3 flagged days and is seen at lags 3 and 7
        (|z| at the clip value of 8). A single day of 500 mm in the same series is
        dropped and appears in the outlier list with its deviation."""
        rng = np.random.default_rng(15)
        mjd = np.arange(O, O + 4200)
        signal = np.where((mjd >= T0) & (mjd <= T0 + 5), 20.0, 0.0)
        x = signal[:, None] + white(rng, len(mjd))
        k = 3000
        x[k, 0] += 500.0
        for kernel in ss.KERNELS:
            res = run(mjd, x, kernel, (3, 7, 30), end=O + 4200)
            self.assertEqual(res["n_outliers"], 1)
            self.assertEqual(res["n_flagged_kept"], 6)
            self.assertEqual(res["n_used"], len(mjd) - 1)
            self.assertEqual(res["outlier_mjd"].tolist(), [O + k])
            self.assertAlmostEqual(float(res["outlier_dev"][0, 0]), 500.0, delta=4.0)
            self.assertLess(np.abs(res["outlier_dev"][0, 1:]).max(), 4.0)
            for tau in (3, 7):
                g = res["per_lag"][tau]["grid"].astype(np.int64)
                near = (g >= T0 - 2 * tau) & (g <= T0 + 5 + 2 * tau)
                for c in range(3):
                    D, z = col(res, tau, "D", c), col(res, tau, "z", c)
                    self.assertTrue(np.isfinite(D[near]).all())
                    self.assertGreater(np.nanmax(np.abs(D[near])), 15.0, "%s lag %d" % (kernel, tau))
                    self.assertEqual(np.nanmax(np.abs(z[near])), 8.0, "%s lag %d" % (kernel, tau))
                    # nothing of the 500 mm day is left
                    self.assertLess(np.nanmax(np.abs(z[np.abs(g - (O + k)) <= 2 * tau])), 4.5)
            # the six days are a minority of a 30-day window: nothing at lag 30
            self.assertLess(np.nanmax(np.abs(col(res, 30, "z"))), 5.0)


class TestWindowsAndKernels(unittest.TestCase):
    def test_against_literal_reference(self):
        """Window edges, alignment, even and odd lags, validity: equal to a slow literal
        version applied to the positions minus the reported rate and seasonal terms."""
        rng = np.random.default_rng(5)
        cases = [(O, 1100, (3, 4, 7, 14, 30, 60, 120), False), (O + 1, 1100, (3, 4, 7, 14, 30, 60, 120), False),
                 (O, 2600, (3, 7, 30), True)]
        for origin, n, lags, seasonal in cases:
            mjd = np.arange(O + 37, O + 37 + n)
            keep = rng.random(len(mjd)) > 0.35
            keep[300:420] = False                        # a long gap
            keep[700:715] = False
            mjd = mjd[keep]
            x = 5.0 * rng.standard_normal(len(mjd)) + 0.01 * (mjd - mjd[0])
            x3 = np.stack([x, -x, 0.5 * x], axis=1)
            end = O + 200 + n
            for kernel in ss.KERNELS:
                res = run(mjd, x3, kernel, lags, end=end, origin=origin)
                self.assertEqual(res["n_outliers"], 0)
                self.assertEqual(res["seasonal_applied"], seasonal)
                self.assertEqual(res["rate_flag"], 0)
                xc = [corrected(res, mjd, x3[:, c], c) for c in range(3)]
                for tau in lags:
                    p = res["per_lag"][tau]
                    np.testing.assert_array_equal(p["grid"], ss.grid_times(tau, origin, end))
                    D = p["D"].astype(np.float64)
                    for c in range(3):
                        ref = reference_D(mjd, xc[c], tau, kernel, p["grid"])
                        self.assertTrue(np.array_equal(np.isnan(D[:, c]), np.isnan(ref)),
                                        "validity differs: %s lag %d" % (kernel, tau))
                        self.assertGreater(int(np.isfinite(ref).sum()), 5)
                        self.assertGreater(int(np.isnan(ref).sum()), 5)
                        v = np.isfinite(ref)
                        np.testing.assert_allclose(D[v, c], ref[v], rtol=0, atol=2e-5)
                    # R and z exist exactly where D exists
                    self.assertTrue(np.array_equal(np.isnan(p["R"]), np.isnan(p["D"])))

    def test_window_validity(self):
        """(f) A window median is valid if at least half of its days are present and
        their mean date lies within 0.1 tau of the middle of the window (inclusive)."""
        full = np.arange(O, O + 400)
        x = np.zeros(len(full))
        t = O + 210                                      # on the grid of lags 3, 7, 14, 30
        cases = {
            3: [((0, 1, 2), True), ((0, 2), True), ((0, 1), False), ((1, 2), False), ((1,), False)],
            7: [(range(7), True), (range(1, 7), True), (range(0, 6), True), (range(2, 7), False),
                ((0, 1, 2, 4, 5, 6), True), ((0, 2, 4, 6), True), ((0, 3, 6), False),
                ((0, 1, 2, 3), False), ((1, 2, 3, 4), True), ((2, 3, 4, 5), True)],
            14: [(range(0, 14, 2), True), (range(1, 14, 2), True), (range(0, 7), False),
                 ((0, 2, 4, 9, 11, 13), False), (range(2, 14), True), (range(3, 14), False)],
            # 30 days: tolerance 3.0; without the first k days the mean is k / 2 off
            30: [(range(6, 30), True), (range(7, 30), False), (range(0, 24), True), (range(0, 23), False),
                 (range(0, 15), False), (range(0, 30, 2), True), (range(8, 23), True), (range(8, 22), False)],
        }
        for tau, patterns in cases.items():
            c = t - tau // 2                             # first day of the centre window of d2
            for kernel, first in (("d2", c), ("d1", t)):
                for present, valid in patterns:
                    present = list(present)
                    window = np.arange(first, first + tau)
                    sel = ~np.isin(full, np.delete(window, present))
                    res = run(full[sel], x[sel], kernel, (tau,), end=O + 400)
                    g = res["per_lag"][tau]["grid"]
                    D = col(res, tau, "D")
                    self.assertEqual(bool(np.isfinite(D[g == t][0])), valid,
                                     "%s lag %d days %s" % (kernel, tau, present))
                    expect = (2 * len(present) >= tau
                              and abs(np.mean(present) - (tau - 1) / 2.0) <= 0.1 * tau + 1e-9)
                    self.assertEqual(expect, valid)

    def test_nothing_is_interpolated(self):
        """(f) Inside a long gap every value is NaN at every lag."""
        rng = np.random.default_rng(6)
        mjd = np.concatenate([np.arange(O, O + 3000), np.arange(O + 6500, END)])
        x = white(rng, len(mjd))
        for kernel in ss.KERNELS:
            res = run(mjd, x, kernel)
            for tau in ss.LAGS:
                p = res["per_lag"][tau]
                g = p["grid"].astype(np.int64)
                # all windows lie in the gap or have less than half of their days
                inside = (g >= O + 3000 + tau) & (g <= O + 6500 - tau)
                self.assertGreater(int(inside.sum()), 0)
                for name in ("D", "R", "z"):
                    self.assertTrue(np.isnan(p[name][inside]).all(), "%s lag %d" % (name, tau))
                if tau <= 240:
                    self.assertTrue(np.isfinite(p["z"][g < O + 3000 - 2 * tau]).any())
                    self.assertTrue(np.isfinite(p["z"][g > O + 6500 + 2 * tau]).any())

    def test_grids_coincide(self):
        """(j) Stations with different first days share grid times, and values up to
        the small difference between the rate and seasonal terms estimated from the
        two records (here below 0.3 mm, noise 1 mm)."""
        rng = np.random.default_rng(7)
        mjd = np.arange(O - 400, O + 5000)               # starts before the grid origin
        x = white(rng, len(mjd)) + 0.02 * (mjd - mjd[0])[:, None]
        late = mjd >= O + 1234                           # second station: later, off-grid start
        for kernel in ss.KERNELS:
            a = run(mjd, x, kernel, end=O + 5200)
            b = run(mjd[late], x[late], kernel, end=O + 5200)
            for tau in ss.LAGS:
                pa, pb = a["per_lag"][tau], b["per_lag"][tau]
                np.testing.assert_array_equal(pa["grid"], pb["grid"])
                np.testing.assert_array_equal(pa["grid"], O + ss.grid_step(tau) * np.arange(len(pa["grid"])))
                self.assertEqual(pa["D"].shape, (len(pa["grid"]), 3))
                # where all windows of the late station are complete, D agrees
                g = pa["grid"].astype(np.int64)
                complete = (g >= O + 1234 + 2 * tau) & (g <= O + 5000 - 2 * tau)
                if tau <= 480:
                    self.assertGreater(int(complete.sum()), 0)
                self.assertTrue(np.isfinite(pb["D"][complete]).all())
                np.testing.assert_allclose(pa["D"][complete], pb["D"][complete], rtol=0, atol=0.3)
                # the early station has values before the late one starts
                if tau <= 240:
                    self.assertTrue(np.isfinite(pa["D"][g < O + 1234 - 2 * tau]).any())
                self.assertTrue(np.isnan(pb["D"][g < O + 1234 - 2 * tau]).all())

    def test_data_before_origin_are_used(self):
        mjd = np.arange(O - 50, O + 300)
        x = np.zeros(len(mjd))
        x[mjd >= O] = 10.0                               # step on the first grid day
        res = run(mjd, x, "d1", (7,), end=O + 300)
        # needs the 7 days before the origin. The record is shorter than a year, so the
        # rate comes from the fall-back and is spoilt by the step; D holds what is left
        self.assertEqual(res["rate_flag"], 1)
        self.assertAlmostEqual(col(res, 7, "D")[0], 10.0 - res["rate"][0] / 365.25 * 7, places=4)
        self.assertGreater(col(res, 7, "D")[0], 9.5)
        res = run(mjd[mjd >= O], x[mjd >= O], "d1", (7,), end=O + 300)
        self.assertTrue(np.isnan(col(res, 7, "D")[0]))

    def test_end_is_exclusive(self):
        rng = np.random.default_rng(8)
        mjd = np.arange(O, O + 3000)
        x = white(rng, len(mjd))
        x2 = x.copy()
        x2[2000:] += 1e4 * rng.standard_normal((1000, 3))  # garbage from day O + 2000 on
        for kernel in ss.KERNELS:
            a = run(mjd[:2000], x[:2000], kernel, (3, 30, 120), end=O + 2000)
            b = run(mjd, x2, kernel, (3, 30, 120), end=O + 2000)
            self.assertEqual(b["n_days"], 2000)
            self.assertEqual(b["last_mjd"], O + 1999)
            for tau in (3, 30, 120):
                self.assertLess(int(b["per_lag"][tau]["grid"][-1]), O + 2000)
                for name in ("grid", "D", "R", "z"):
                    np.testing.assert_array_equal(a["per_lag"][tau][name], b["per_lag"][tau][name])


class TestKernelResponses(unittest.TestCase):
    """Design 1.4: what a line, a step, a ramp, a return and a rate change look like."""

    def setUp(self):
        self.mjd = np.arange(O, O + 4200)
        self.end = O + 4200

    def test_line_exact(self):
        """(b) Complete record, no noise: the rate is found and removed, D = 0 for both kernels."""
        rate = 30.0 / 365.25                             # mm per day
        x = 7.0 + rate * (self.mjd - self.mjd[0])
        for kernel in ss.KERNELS:
            res = run(self.mjd, x, kernel, end=self.end)
            for tau in ss.LAGS:
                D, R, g = col(res, tau, "D"), col(res, tau, "R"), res["per_lag"][tau]["grid"]
                # grid times all of whose windows are complete
                full = (g >= self.mjd[0] + 2 * tau) & (g <= self.mjd[-1] - 2 * tau)
                self.assertGreater(int(full.sum()), 0)
                np.testing.assert_allclose(D[full], 0.0, rtol=0, atol=1e-6)
                np.testing.assert_allclose(R[full], 0.0, rtol=0, atol=1e-6)
            np.testing.assert_allclose(res["rate"], 30.0, rtol=0, atol=1e-9)
            self.assertEqual(res["rate_flag"], 0)
            self.assertLess(np.abs(res["seasonal_coef"][:, 1:]).max(), 1e-9)

    def test_line_with_noise(self):
        """(b) Line plus 1 mm noise: the median of D is zero within its error for both
        kernels (the rate is removed from the positions), and the rate is recovered."""
        rng = np.random.default_rng(9)
        mjd = np.arange(O, END)
        x = 30.0 / 365.25 * (mjd - mjd[0])[:, None] + white(rng, len(mjd))
        for kernel, name in (("d2", "D"), ("d1", "D")):
            res = run(mjd, x, kernel)
            np.testing.assert_allclose(res["rate"], 30.0, rtol=0, atol=0.1)
            for tau in ss.LAGS:
                span = (3 if kernel == "d2" else 2) * tau
                for c in range(3):
                    v = col(res, tau, name, c)
                    n_ind = max(1.0, np.isfinite(v).sum() * ss.grid_step(tau) / span)
                    tol = 4.0 * 1.2533 * rsd(v) / math.sqrt(n_ind) + 1e-3
                    self.assertLess(abs(np.nanmedian(v)), tol, "%s lag %d" % (kernel, tau))

    def test_step_exact_edges(self):
        """Noise-free step: every grid day of the lobes, for an even and an odd lag."""
        s = 10.0
        x = np.where(self.mjd >= T0, s, 0.0)             # first displaced day is T0
        res2 = run(self.mjd, x, "d2", (4, 7), end=self.end)
        res1 = run(self.mjd, x, "d1", (4, 7), end=self.end)
        for tau in (4, 7):
            g = res2["per_lag"][tau]["grid"].astype(np.int64)
            dt = g - T0
            inner = np.abs(dt) < 100
            if tau % 2:                                  # odd
                e2 = np.where((dt >= -tau) & (dt <= -1), s, 0.0) - np.where((dt >= 0) & (dt <= tau - 1), s, 0.0)
                h = (tau - 1) // 2
                e1 = np.where((dt >= -h) & (dt <= h), s, 0.0)
            else:                                        # even: half values where a window is split evenly
                e2 = (np.where((dt > -tau) & (dt < 0), s, 0.0) - np.where((dt > 0) & (dt < tau), s, 0.0)
                      + np.where(dt == -tau, 0.5 * s, 0.0) - np.where(dt == tau, 0.5 * s, 0.0))
                h = tau // 2
                e1 = np.where((dt > -h) & (dt < h), s, 0.0) + np.where(np.abs(dt) == h, 0.5 * s, 0.0)
            np.testing.assert_allclose(col(res2, tau, "D")[inner], e2[inner], rtol=0, atol=1e-5)
            np.testing.assert_allclose(col(res1, tau, "D")[inner], e1[inner], rtol=0, atol=1e-5)

    def _noisy(self, signal, seed, sd=1.0):
        rng = np.random.default_rng(seed)
        return signal[:, None] + white(rng, len(self.mjd), sd)

    def _far_sd(self, D, g, tau):
        return rsd(D[np.abs(g - T0) > 4 * tau])

    def test_step_in_noise(self):
        """(c) 10 mm step in 1 mm white noise at lags 7, 30, 120: sign, width, height.
        The height is met within 3 standard deviations of D plus 5 % of the step; the
        5 % cover what the seasonal terms fitted to this record take away (measured
        at lag 120: 0.3 mm of 10)."""
        s = 10.0
        x = self._noisy(np.where(self.mjd >= T0, s, 0.0), 10)
        lags = (7, 30, 120)
        res2 = run(self.mjd, x, "d2", lags, end=self.end)
        res1 = run(self.mjd, x, "d1", lags, end=self.end)
        for tau in lags:
            g = res2["per_lag"][tau]["grid"].astype(np.int64)
            dt = g - T0
            for c in range(3):
                # d2: +s on the tau days before the step, -s on the tau days from the step on
                D = col(res2, tau, "D", c)
                sd = self._far_sd(D, g, tau)
                self.assertLess(sd, 1.3)
                plus = (dt >= -tau + 1) & (dt <= -1)
                minus = (dt >= 1) & (dt <= tau - 1)
                outside = (np.abs(dt) >= tau + 2) & (np.abs(dt) <= 6 * tau)
                self.assertGreaterEqual(int(plus.sum()), 3)
                self.assertTrue((D[plus] > 0.5 * s).all(), "d2 lag %d plus lobe" % tau)
                self.assertTrue((D[minus] < -0.5 * s).all(), "d2 lag %d minus lobe" % tau)
                self.assertTrue((np.abs(D[outside]) < 0.5 * s).all(), "d2 lag %d outside" % tau)
                core_p = (dt >= -0.75 * tau) & (dt <= -0.25 * tau)
                core_m = (dt >= 0.25 * tau) & (dt <= 0.75 * tau)
                self.assertAlmostEqual(D[core_p].mean(), s, delta=3 * sd + 0.05 * s)
                self.assertAlmostEqual(D[core_m].mean(), -s, delta=3 * sd + 0.05 * s)
                # d1: one lobe +s, tau days wide, centred on the step
                D = col(res1, tau, "D", c)
                sd = self._far_sd(D, g, tau)
                lobe = np.abs(dt) <= tau // 2 - 1
                outside = (np.abs(dt) >= tau // 2 + 2) & (np.abs(dt) <= 6 * tau)
                self.assertTrue((D[lobe] > 0.5 * s).all(), "d1 lag %d lobe" % tau)
                self.assertTrue((np.abs(D[outside]) < 0.5 * s).all(), "d1 lag %d outside" % tau)
                core = np.abs(dt) <= 0.25 * tau
                self.assertAlmostEqual(D[core].mean(), s, delta=3 * sd + 0.05 * s)
            # in z the lobes are far outside the noise
            z = col(res2, tau, "z")
            self.assertGreater(np.nanmax(z[(dt >= -tau + 1) & (dt <= -1)]), 5.0)
            self.assertLess(np.nanmin(z[(dt >= 1) & (dt <= tau - 1)]), -5.0)

    def test_ramp(self):
        """(d) Total displacement s over a duration <= lag. d2: +s at its start, -s at its
        end (exact without noise; the flat parts of the two lobes lie before the start
        and after the end). d1: one lobe of height s around the middle of the ramp."""
        s = 10.0
        for tau, dur in ((7, 3), (30, 14), (120, 60)):
            signal = s * np.clip((self.mjd - T0) / dur, 0.0, 1.0)
            # without noise
            res2 = run(self.mjd, signal, "d2", (tau,), end=self.end)
            g = res2["per_lag"][tau]["grid"].astype(np.int64)
            D = col(res2, tau, "D")
            self.assertAlmostEqual(D[g == T0][0], s, delta=1e-5)
            # even lag: the centre window is symmetric about t - 1/2, which costs s / dur
            self.assertAlmostEqual(D[g == T0 + dur][0], -s, delta=1e-5 if tau % 2 else s / dur + 1e-5)
            flat_p = (g >= T0 - tau + dur + (0 if tau % 2 else 1)) & (g <= T0)
            flat_m = (g >= T0 + dur + 1) & (g <= T0 + tau - 1)
            np.testing.assert_allclose(D[flat_p], s, rtol=0, atol=1e-5)
            np.testing.assert_allclose(D[flat_m], -s, rtol=0, atol=1e-5)
            np.testing.assert_allclose(D[(np.abs(g - T0) > tau + dur) & np.isfinite(D)], 0.0, atol=1e-5)
            # with 1 mm noise: a window that holds days of both levels has its median
            # pulled towards the level of the majority by up to about one daily standard
            # deviation (a quantile of the noise), so the flat parts are met within
            # 4 standard deviations of D plus 1.5 mm, and the start and end days
            # themselves, where the centre window is split evenly, within 0.4 s
            x = self._noisy(signal, 11)
            res2 = run(self.mjd, x, "d2", (tau,), end=self.end)
            res1 = run(self.mjd, x, "d1", (tau,), end=self.end)
            D = col(res2, tau, "D")
            tol = 4 * self._far_sd(D, g, tau) + 1.5
            inner_p = (g >= T0 - tau + dur + 1) & (g <= T0 - 1)
            inner_m = (g >= T0 + dur + 1) & (g <= T0 + tau - 1)
            self.assertGreaterEqual(int(inner_p.sum()), 1)
            self.assertGreaterEqual(int(inner_m.sum()), 1)
            self.assertLess(np.abs(D[inner_p] - s).max(), tol)
            self.assertLess(np.abs(D[inner_m] + s).max(), tol)
            self.assertAlmostEqual(D[g == T0][0], s, delta=0.4 * s)
            self.assertAlmostEqual(D[g == T0 + dur][0], -s, delta=0.4 * s)
            far = np.abs(g - T0) > 2 * tau + dur
            self.assertLess(np.nanmax(np.abs(D[far])), 0.5 * s)
            D = col(res1, tau, "D")
            tol = 4 * self._far_sd(D, g, tau) + 1.5 + s / dur
            mid = g[np.argmin(np.abs(g - (T0 + dur / 2.0)))]
            self.assertAlmostEqual(D[g == mid][0], s, delta=tol)
            self.assertLess(np.nanmax(np.abs(D[far])), 0.5 * s)

    def test_rate_change(self):
        """(d) Rate change r: d2 gives one lobe of height r x lag; d1 a lasting offset r x lag."""
        for tau in (7, 30, 120):
            h = 10.0                                     # r x tau in mm
            x = self._noisy(h / tau * np.clip(self.mjd - T0, 0, None), 12)
            res2 = run(self.mjd, x, "d2", (tau,), end=self.end)
            res1 = run(self.mjd, x, "d1", (tau,), end=self.end)
            g = res2["per_lag"][tau]["grid"].astype(np.int64)
            dt = g - T0
            D = col(res2, tau, "D")
            # on a steep slope a median averages less, so the noise of D is larger after T0
            sd_b, sd_a = rsd(D[dt < -4 * tau]), rsd(D[dt > 4 * tau])
            sd = max(sd_b, sd_a)
            self.assertAlmostEqual(D[dt == 0][0], h, delta=4 * sd + 0.05 * h)
            lobe = np.abs(dt) <= tau // 2
            self.assertTrue((D[lobe] > 0.5 * h - 4 * sd).all())
            self.assertTrue((D[np.abs(dt) < tau] > -4 * sd).all())      # one sign only
            self.assertLess(np.nanmax(np.abs(D[dt <= -tau - 2])), 5 * sd_b)
            self.assertLess(np.nanmax(np.abs(D[dt >= tau + 2])), 5 * sd_a)
            # d1: the level of D changes by r x lag. (The rate removed from the positions
            # is one value for the record, so the two levels are -a and h - a.)
            D = col(res1, tau, "D")
            sd = max(rsd(D[dt < -4 * tau]), rsd(D[dt > 4 * tau]))
            n_ind = (dt < -tau).sum() * ss.grid_step(tau) / (2.0 * tau)
            # the last half year is left out: there the seasonal step works on half-filled
            # windows of its running median
            late = (dt > tau) & (g < self.end - 400)
            self.assertAlmostEqual(np.nanmedian(D[late]) - np.nanmedian(D[dt < -tau]), h,
                                   delta=8 * sd / math.sqrt(n_ind) + 0.02 * h)

    def test_ramp_and_return(self):
        """(d) A transient that returns (4 mm in 0.3 mm noise, below the outlier limit
        of the cleaning). The window medians are not linear, so the answer depends on
        its duration relative to the lag:

        * plateau as long as the lag (rise and fall of lag // 4 days): d2 gives
          +s, -2s, +s at one lag before, at, and one lag after its centre;
          d1 gives +s where the plateau starts and -s where it ends;
        * shorter than half the lag: (almost) nothing at that lag - a median
          ignores a minority of its days - but it is seen at a shorter lag.
        """
        s = 4.0
        for tau in (7, 30, 120):
            ramp = max(1, tau // 4)
            p0 = T0 - tau // 2                           # plateau = days p0 .. p0 + tau - 1
            rise = np.clip((self.mjd - (p0 - ramp)) / ramp, 0.0, 1.0)
            fall = 1.0 - np.clip((self.mjd - (p0 + tau - 1)) / ramp, 0.0, 1.0)
            x = self._noisy(s * np.minimum(rise, fall), 13, 0.3)
            res2 = run(self.mjd, x, "d2", (tau,), end=self.end)
            res1 = run(self.mjd, x, "d1", (tau,), end=self.end)
            self.assertEqual(res2["n_outliers"], 0)
            g = res2["per_lag"][tau]["grid"].astype(np.int64)

            def at(D, day):
                return D[np.argmin(np.abs(g - day))]

            D = col(res2, tau, "D")
            tol = 4 * self._far_sd(D, g, tau) + 0.05 * s
            self.assertAlmostEqual(at(D, T0), -2 * s, delta=2 * tol)
            self.assertAlmostEqual(at(D, T0 - tau), s, delta=tol)
            self.assertAlmostEqual(at(D, T0 + tau), s, delta=tol)
            D = col(res1, tau, "D")
            tol = 4 * self._far_sd(D, g, tau) + 0.05 * s
            self.assertAlmostEqual(at(D, p0), s, delta=tol)
            self.assertAlmostEqual(at(D, p0 + tau), -s, delta=tol)
        # short return: a triangle of 10 days in total
        tri = s * np.clip(1.0 - np.abs(self.mjd - T0) / 5.0, 0.0, None)
        x = self._noisy(tri, 14, 0.3)
        for kernel in ss.KERNELS:
            res = run(self.mjd, x, kernel, (7, 30, 120), end=self.end)
            self.assertEqual(res["n_outliers"], 0)
            for tau in (30, 120):
                self.assertLess(np.nanmax(np.abs(col(res, tau, "D"))), 0.25 * s,
                                "%s lag %d" % (kernel, tau))
            self.assertGreater(np.nanmax(np.abs(col(res, 7, "D"))), 0.5 * s)

    def test_line_does_not_leak_at_gaps(self):
        """Design 1.1a (i) and 1.3: a line of 20 mm/yr must not show where windows have
        gaps or lie at the ends of the record. Record with 5 % of the days missing at
        random, 25 gaps of 3 to 40 days, one gap of 200 days, starting 300 days after
        the grid origin and ending 200 days before the end.

        Without noise |D| stays below 1e-6 mm at every lag (before the rate was removed
        and the windows had to be centred: up to 13 mm at lag 960).

        With 1 mm white noise z is, by construction, noise of unit spread, so its
        largest values over several thousand grid times lie near 4 with or without the
        line (measured: 4.4 at lag 7 in both cases); "|z| < 3 everywhere" cannot hold
        for any series with noise. What can be tested is that the line adds nothing:
        z with the line differs from z without it by less than 0.02 everywhere, the
        valid grid times are the same, and the share of |z| > 3 is that of the noise.
        """
        full = np.arange(O + 300, END - 200)
        g = np.random.default_rng(5)
        keep = g.random(len(full)) > 0.05
        for s0 in g.integers(0, len(full) - 40, 25):
            keep[s0:s0 + g.integers(3, 40)] = False
        keep[4000:4200] = False
        mjd = full[keep]
        line = 20.0 / 365.25 * (mjd - mjd[0])
        noise = white(np.random.default_rng(6), len(mjd))
        for kernel in ss.KERNELS:
            clean = run(mjd, line, kernel)
            self.assertAlmostEqual(clean["rate"][0], 20.0, places=9)
            with_line = run(mjd, line[:, None] + noise, kernel)
            without = run(mjd, noise, kernel)
            np.testing.assert_allclose(with_line["rate"], 20.0, rtol=0, atol=0.1)
            for tau in ss.LAGS:
                D = col(clean, tau, "D")
                self.assertGreater(int(np.isfinite(D).sum()), 10)
                self.assertLess(np.nanmax(np.abs(D)), 1e-6, "%s lag %d" % (kernel, tau))
                za = with_line["per_lag"][tau]["z"].astype(np.float64)
                zb = without["per_lag"][tau]["z"].astype(np.float64)
                self.assertTrue(np.array_equal(np.isnan(za), np.isnan(zb)))
                self.assertLess(np.nanmax(np.abs(za - zb)), 0.02, "%s lag %d" % (kernel, tau))
                self.assertLess(np.nanmax(np.abs(za)), 5.0, "%s lag %d" % (kernel, tau))
                v = np.isfinite(za)
                self.assertLess((np.abs(za[v]) > 3).mean(), 0.015, "%s lag %d" % (kernel, tau))


class TestRate(unittest.TestCase):
    """Design 1.1a (i)."""

    def _dense(self, mjd, x):
        return ss._dense(mjd, np.stack([x, 2.0 * x, -x], axis=1), int(mjd[0]), int(mjd[-1]) + 1)

    def test_pair_counts(self):
        rng = np.random.default_rng(40)
        present = rng.random(700) > 0.4
        counts = ss._pair_counts(present)
        self.assertEqual(len(counts), 700)
        for sep in (0, 1, 2, 17, 365, 600, 699):
            self.assertEqual(int(counts[sep]), int((present[sep:] & present[:700 - sep]).sum()))

    def test_median_of_one_year_differences(self):
        """Flag 0: the median of all x(d + 365) - x(d), divided by 365."""
        rng = np.random.default_rng(41)
        mjd = np.arange(O, O + 3000)
        mjd = mjd[rng.random(len(mjd)) > 0.2]
        x = 0.05 * (mjd - mjd[0]) + rng.standard_normal(len(mjd))
        dense = self._dense(mjd, x)
        rate, flag, n_pairs, sep = ss.robust_rate(dense)
        have = dict(zip(mjd.tolist(), x.tolist()))
        diffs = [have[d + 365] - have[d] for d in mjd.tolist() if d + 365 in have]
        self.assertEqual((flag, sep, n_pairs), (0, 365, len(diffs)))
        self.assertAlmostEqual(rate[0], np.median(diffs) / 365.0, places=12)
        self.assertAlmostEqual(rate[1], 2.0 * rate[0], places=12)
        self.assertAlmostEqual(rate[2], -rate[0], places=12)
        self.assertAlmostEqual(rate[0], 0.05, delta=0.001)

    def test_steps_and_outliers_do_not_spoil_the_rate(self):
        """20 mm/yr with 1 mm noise, two steps of +15 mm and 2 % wild days: within 0.3 mm/yr
        (a least-squares line would be off by more than 1 mm/yr)."""
        rng = np.random.default_rng(42)
        mjd = np.arange(O, END)
        x = 20.0 / 365.25 * (mjd - mjd[0]) + rng.standard_normal(len(mjd))
        x += 15.0 * (mjd >= O + 2000) + 15.0 * (mjd >= O + 3000)
        x[rng.random(len(mjd)) < 0.02] += 100.0
        rate, flag, _, _ = ss.robust_rate(self._dense(mjd, x))
        self.assertEqual(flag, 0)
        self.assertAlmostEqual(rate[0] * 365.25, 20.0, delta=0.3)
        self.assertGreater(abs(np.polyfit(mjd - mjd[0], x, 1)[0] * 365.25 - 20.0), 1.0)

    def test_separation_and_flags(self):
        """Span = number of days from the first to the last day, both counted. Span of
        at least 3 x 365 days: pairs 365 days apart (flag 0), so a record of exactly
        1095 days does not fall back. Shorter span: separation span // 4 (flag 1). Too few pairs at
        that separation: the longest shorter separation with at least 30 pairs
        (flag 1); none: rate zero (flag 2)."""
        slope = 0.03                                     # mm per day
        for n, flag, sep in ((1096, 0, 365), (1095, 0, 365), (1094, 1, 273), (701, 1, 175), (700, 1, 175),
                             (699, 1, 174), (465, 1, 116), (300, 1, 75), (45, 1, 11), (41, 1, 10), (40, 1, 10),
                             (39, 1, 9), (38, 1, 8), (37, 1, 7), (31, 1, 1), (30, 2, 0), (5, 2, 0), (2, 2, 0),
                             (1, 2, 0)):
            mjd = np.arange(O, O + n)
            rate, got_flag, n_pairs, got_sep = ss.robust_rate(self._dense(mjd, slope * (mjd - mjd[0])))
            self.assertEqual((got_flag, got_sep), (flag, sep), "n = %d" % n)
            if flag == 2:
                self.assertEqual(rate.tolist(), [0.0, 0.0, 0.0])
                self.assertEqual(n_pairs, 0)
            else:
                self.assertEqual(n_pairs, n - sep)
                np.testing.assert_allclose(rate, [slope, 2 * slope, -slope], rtol=0, atol=1e-12)
        # missing days inside do not change the span: 1095 days from first to last
        mjd = np.arange(O, O + 1095)
        mjd = mjd[(mjd < O + 400) | (mjd >= O + 600)]
        n_pairs = int(np.isin(mjd + 365, mjd).sum())
        self.assertEqual(n_pairs, 330)
        self.assertEqual(ss.robust_rate(self._dense(mjd, slope * (mjd - mjd[0])))[1:], (0, n_pairs, 365))
        # a long span with few pairs one year apart: two blocks of data 2000 days apart
        for block, flag, sep, n_pairs in ((500, 0, 365, 270), (400, 1, 365, 70), (380, 1, 365, 30),
                                          (371, 1, 356, 30)):
            mjd = np.concatenate([np.arange(O, O + block), np.arange(O + 2000, O + 2000 + block)])
            rate, got_flag, got_pairs, got_sep = ss.robust_rate(self._dense(mjd, slope * (mjd - mjd[0])))
            self.assertEqual((got_flag, got_sep, got_pairs), (flag, sep, n_pairs), "block %d" % block)
            np.testing.assert_allclose(rate, [slope, 2 * slope, -slope], rtol=0, atol=1e-12)
        # through compute_station: flag and value are reported, the line is removed
        mjd = np.arange(O + 5, O + 305)
        res = run(mjd, slope * (mjd - mjd[0]), "d1", (7, 30), end=O + 400)
        self.assertEqual((res["rate_flag"], res["rate_separation"], res["rate_n_pairs"]), (1, 75, 225))
        np.testing.assert_allclose(res["rate"], slope * 365.25, rtol=0, atol=1e-9)
        self.assertLess(np.nanmax(np.abs(res["per_lag"][30]["D"])), 1e-6)
        self.assertFalse(res["seasonal_applied"])

    def test_short_record_with_one_step(self):
        """Records shorter than 3 x 365 days, 20 mm/yr, one step of 10 mm. The
        separation is k = span // 4, so there are about 3 k pairs, and the step lies
        between the two days of at most k of them: a third, wherever the step is.

        Without noise the rate is therefore exact for a step anywhere (with
        k = span // 3 a step in mid-record sat in half of the pairs and the rate was
        off by half the step per k days, 7.8 mm/yr at a span of 699 days).

        In 1 mm white noise the third of the differences that contain the step lies
        far above the others, so the median of all is the upper quartile of the
        others: 0.67 standard deviations of a difference, 0.95 mm per k days. Error
        of the rate in mm/yr, measured (spans 700, 900, 1094; step at the given
        fraction of the span; three draws each):
          step at 0.10 (an eighth of the pairs): 0.3 to 0.7
          step at 0.25, 0.40 or 0.50: 1.1 to 2.2 (expected 2.0, 1.5, 1.3)
          span 400: 1.8 to 3.7
        For comparison, on the same series: k = span // 3 gave 3.7 to 7.6 for a step
        in mid-record and 1.1 to 2.1 at 0.25.

        The price of the shorter separation is paid elsewhere: the rate of a short
        record is not protected against the seasonal signal. With the 3 mm signals
        at three periods and no step, root mean square error 15 mm/yr at a span of
        400 days, 11 at 700 and 2.4 at 1094 (k = span // 3: 16, 2.0 and 0.06, since
        a third of 1094 days is nearly a year). In the kernels this error is
        harmless: d2 is blind to a line and d1 turns it into a constant that the
        centring removes; it matters where the rate itself is read.

        Just above the limit the one-year pairs are no better protected against a
        step than span // 3 was: in a record of exactly 1095 days a step in the
        middle lies in 365 of the 730 pairs, half of them, and the rate is off by
        half the step per year (exactly 5.0 mm/yr without noise, 4.5 to 6.0 in
        noise). The share falls to a third only at a span of 4 x 365 days."""
        f = 365.25

        def err(span, frac, noise, want=None):
            mjd = np.arange(O, O + span)
            t = (mjd - mjd[0]).astype(np.float64)
            x = 20.0 / f * t + 10.0 * (t >= int(frac * span))
            if noise is not None:
                x = x + noise.standard_normal(len(mjd))
            rate, flag, n_pairs, sep = ss.robust_rate(self._dense(mjd, x))
            self.assertEqual((flag, sep, n_pairs), want or (1, span // 4, span - span // 4))
            return rate[0] * f - 20.0

        for span in (399, 400, 699, 700, 1094):
            for frac in (0.1, 0.25, 0.4, 0.5, 0.75, 0.9):
                self.assertAlmostEqual(err(span, frac, None), 0.0, places=9)
        # exactly 3 x 365 days: one-year pairs, half of them contain a step in the middle
        self.assertAlmostEqual(err(1095, 0.5, None, (0, 365, 730)), 5.0 / 365 * f, places=9)
        self.assertAlmostEqual(err(1095, 0.25, None, (0, 365, 730)), 0.0, places=9)
        rng = np.random.default_rng(50)
        for span in (700, 900, 1094):
            expected = 0.6745 * math.sqrt(2.0) / (span // 4) * f
            half_step = 5.0 / (span // 4) * f
            for _ in range(3):
                self.assertLess(abs(err(span, 0.10, rng)), 1.0)
                for frac in (0.25, 0.4, 0.5):
                    e = err(span, frac, rng)
                    self.assertTrue(0.5 * expected < e < 1.4 * expected, "span %d: %.2f" % (span, e))
                    self.assertLess(e, 0.3 * half_step)


class TestSeasonal(unittest.TestCase):
    """Design 1.1a (ii) and 1.5."""

    def test_high_pass(self):
        """Running median over 365 days, valid with at least 183 days present; a step,
        a line and a slow ramp pass the running median and vanish from the result."""
        n = 3000
        days = np.arange(n, dtype=np.float64)
        x = np.stack([10.0 * (days >= 1500), 0.01 * days, 10.0 * np.clip((days - 1500) / 30.0, 0, 1)])
        h = ss.high_pass(x)
        self.assertEqual(h.shape, x.shape)
        np.testing.assert_allclose(h[0], 0.0, atol=1e-12)                 # step, also at the ends
        np.testing.assert_allclose(h[2], 0.0, atol=1e-12)                 # monotone ramp
        np.testing.assert_allclose(h[1, 182:-182], 0.0, atol=1e-12)       # line, full windows
        self.assertAlmostEqual(h[1, 0], -0.91, places=9)                  # half window: 91 days off
        # literal check with missing days
        rng = np.random.default_rng(43)
        y = rng.standard_normal(1200)
        y[rng.random(1200) < 0.3] = np.nan
        y[400:700] = np.nan
        h = ss.high_pass(np.stack([y, y, y]))
        for d in (0, 50, 181, 182, 183, 300, 399, 430, 517, 518, 550, 581, 582, 700, 900, 1199):
            w = y[max(0, d - 182):d + 183]
            w = w[np.isfinite(w)]
            if np.isfinite(y[d]) and len(w) >= 183:
                self.assertAlmostEqual(h[0, d], y[d] - np.median(w), places=12)
            else:
                self.assertTrue(np.isnan(h[0, d]), "day %d" % d)
        self.assertTrue(np.isnan(h[0, 518:582]).all())                    # fewer than 183 days there
        self.assertTrue(np.isfinite(h[0, 300:400]).any())

    def test_coefficients_recovered(self):
        """25 years, 3 mm at the annual, semi-annual and draconitic periods, 20 mm/yr:
        each coefficient within 0.01 mm without noise (measured 0.0004) and within
        0.1 mm in 1 mm noise (measured 0.03); the harmonic that is absent stays below
        0.1 mm. Three estimates are made in both cases, and the last one changes no
        coefficient by 0.02 mm or more (converged)."""
        mjd = np.arange(O, END)
        truth = np.zeros(9)
        for k, phase in enumerate((0.3, 1.1, 2.0)):
            truth[1 + 2 * k] = 3.0 * math.cos(phase)
            truth[2 + 2 * k] = 3.0 * math.sin(phase)
        np.testing.assert_allclose(ss.seasonal_design(mjd)[:, 1:] @ truth[1:], seasonal3(mjd), atol=1e-9)
        base = seasonal3(mjd) + 20.0 / 365.25 * (mjd - mjd[0])
        res = run(mjd, base, "d2", (30,))
        self.assertTrue(res["seasonal_applied"])
        self.assertEqual(res["n_seasonal_days"], len(mjd))
        self.assertEqual(res["seasonal_coef"].shape, (3, 9))
        np.testing.assert_allclose(res["seasonal_coef"][:, 1:], np.tile(truth[1:], (3, 1)), rtol=0, atol=0.01)
        self.assertEqual(res["seasonal_passes"].tolist(), [3, 3, 3])
        self.assertTrue(res["seasonal_converged"].all())
        rng = np.random.default_rng(44)
        res = run(mjd, base[:, None] + white(rng, len(mjd)), "d2", (30,))
        np.testing.assert_allclose(res["seasonal_coef"][:, 1:], np.tile(truth[1:], (3, 1)), rtol=0, atol=0.1)
        self.assertLess(np.abs(res["seasonal_coef"][:, 7:]).max(), 0.1)
        self.assertEqual(res["seasonal_passes"].tolist(), [3, 3, 3])
        self.assertTrue(res["seasonal_converged"].all())
        self.assertLess(res["seasonal_last_change"].max(), 0.02)

    def test_backfitting(self):
        """What the repeated estimate is: a literal version of the loop gives the same
        coefficients, the same number of estimates and the same flag. The first
        estimate rejects far days on its own residuals; the second rejects anew, and
        the days it uses are the days of every later estimate. The loop stops as
        specified (change of every periodic coefficient below 0.02 mm:
        converged; or 12 estimates)."""
        rng = np.random.default_rng(48)
        mjd = np.arange(O, O + 2400)
        t = (mjd - mjd[0]).astype(np.float64)
        x = seasonal3(mjd) + 15.0 * (t >= 800) - 15.0 * (t >= 1600) + 0.3 * rng.standard_normal(len(mjd))
        x[rng.random(len(mjd)) < 0.1] = np.nan
        dense = np.stack([x, 0.01 * x, x + 0.01 * t])
        coef, applied, n_days, n_passes, converged, last_change = ss.seasonal_terms(dense, O)
        self.assertTrue(applied)
        self.assertEqual((n_passes.shape, converged.shape, last_change.shape), ((3,), (3,), (3,)))
        self.assertEqual((n_passes.dtype, converged.dtype), (np.int64, np.bool_))
        M_all = ss.seasonal_design(mjd)
        n_rejected = []
        for c in range(3):
            h = ss.high_pass(dense)[c]
            v = np.isfinite(h)
            self.assertEqual(int(v.sum()), n_days)
            M = M_all[v]
            b = np.linalg.lstsq(M, h[v], rcond=None)[0]
            r = h[v] - M @ b
            ok = np.abs(r - np.median(r)) <= 3.0 * rsd(r)
            n_rejected.append(int((~ok).sum()))
            est = [np.linalg.lstsq(M[ok], h[v][ok], rcond=None)[0]]
            change = float("nan")
            while len(est) < 12:
                deseasoned = dense[c] - M_all[:, 1:] @ est[-1][1:]
                y = (dense[c] - ss.running_median(deseasoned))[v]
                if len(est) == 1:                        # the second estimate fixes the days
                    b = np.linalg.lstsq(M, y, rcond=None)[0]
                    r = y - M @ b
                    ok = np.abs(r - np.median(r)) <= 3.0 * rsd(r)
                    n_rejected.append(int((~ok).sum()))
                est.append(np.linalg.lstsq(M[ok], y[ok], rcond=None)[0])
                change = np.abs(est[-1][1:] - est[-2][1:]).max()
                if change < 0.02:
                    break
            self.assertEqual(int(n_passes[c]), len(est))
            self.assertEqual(bool(converged[c]), bool(change < 0.02))
            self.assertAlmostEqual(float(last_change[c]), float(change), places=9)
            np.testing.assert_allclose(coef[c], est[-1], rtol=0, atol=1e-9)
        self.assertEqual(len(n_rejected), 6)
        self.assertGreater(min(n_rejected), 0)           # both rejections are exercised
        self.assertNotEqual(n_rejected[0], n_rejected[1])    # and they differ (stepped component)
        # the small component is settled after two estimates, the others need more
        # (measured: 4, 2 and 10 estimates)
        self.assertEqual(int(n_passes[1]), 2)
        self.assertGreater(int(n_passes[0]), 2)
        self.assertTrue(converged.all())
        self.assertLess(int(n_passes.max()), 12)
        # the repeated estimate is closer to the truth than the first one
        # (root mean square error of the model 0.29 mm after one estimate, 0.05 at the end)
        truth = seasonal3(mjd)
        first = ss.seasonal_terms(dense, O, max_passes=1)[0]
        err_first = rms(M_all[:, 1:] @ first[0, 1:] - truth)
        err_last = rms(M_all[:, 1:] @ coef[0, 1:] - truth)
        self.assertLess(err_last, 0.25 * err_first)

    def test_convergence_flag(self):
        """`converged` says whether the last estimate still moved a coefficient by
        0.02 mm or more. True on a clean series (25 years, seasonal signals, a line,
        1 mm noise); False when the number of estimates is limited to 1 (nothing to
        compare with) or stops the loop early; False where nothing is fitted."""
        mjd = np.arange(O, END)
        x = (seasonal3(mjd) + 20.0 / 365.25 * (mjd - mjd[0]))[:, None] + white(np.random.default_rng(49), len(mjd))
        res = run(mjd, x, "d2", (30,))
        self.assertEqual((res["seasonal_converged"].shape, res["seasonal_converged"].dtype), ((3,), np.bool_))
        self.assertTrue(res["seasonal_converged"].all())
        self.assertTrue((res["seasonal_passes"] < ss.SEASONAL_MAX_PASSES).all())
        self.assertTrue((res["seasonal_last_change"] < ss.SEASONAL_TOL_MM).all())
        self.assertEqual(ss.SEASONAL_MAX_PASSES, 12)
        with mock.patch.object(ss, "SEASONAL_MAX_PASSES", 1):
            one = run(mjd, x, "d2", (30,))
        self.assertTrue(one["seasonal_applied"])
        self.assertEqual(one["seasonal_passes"].tolist(), [1, 1, 1])
        self.assertEqual(one["seasonal_converged"].tolist(), [False, False, False])
        self.assertTrue(np.isnan(one["seasonal_last_change"]).all())
        self.assertGreater(np.abs(one["seasonal_coef"] - res["seasonal_coef"]).max(), 0.0)
        # a limit that stops the loop before the criterion is met (rate removed first,
        # as in compute_station)
        dense = ss._dense(mjd, x - (20.0 / 365.25 * (mjd - mjd[0]))[:, None], O, END)
        coef, _, _, n_passes, converged, last_change = ss.seasonal_terms(dense, O, max_passes=2)
        full = ss.seasonal_terms(dense, O)
        self.assertEqual(full[3].tolist(), [3, 3, 3])
        self.assertEqual((n_passes.tolist(), converged.tolist()), ([2, 2, 2], [False, False, False]))
        self.assertTrue((last_change >= ss.SEASONAL_TOL_MM).all())
        # too short for seasonal terms
        short = run(mjd[:1000], x[:1000], "d2", (30,), end=O + 1000)
        self.assertFalse(short["seasonal_applied"])
        self.assertEqual(short["seasonal_converged"].tolist(), [False, False, False])

    def test_second_pass_ignores_far_points(self):
        rng = np.random.default_rng(45)
        mjd = np.arange(O, O + 5000)
        x = seasonal3(mjd) + 0.5 * rng.standard_normal(len(mjd))
        wild = rng.random(len(mjd)) < 0.03
        x[wild] += 30.0                                  # one-sided
        dense = ss._dense(mjd, np.stack([x] * 3, axis=1), O, O + 5000)
        coef, applied = ss.seasonal_terms(dense, O)[:2]
        self.assertTrue(applied)
        clean_dense = ss._dense(mjd, np.stack([x - 30.0 * wild] * 3, axis=1), O, O + 5000)
        coef_clean = ss.seasonal_terms(clean_dense, O)[0]
        np.testing.assert_allclose(coef[:, 1:], coef_clean[:, 1:], rtol=0, atol=0.05)

    def _left(self, mjd, base, kernel, noise=None, end=END, lags=ss.LAGS):
        """Share of what the seasonal signal puts into R that remains: root mean square
        of R(base + seasonal) - R(base), over that of the kernel applied to the
        seasonal signal alone (median removed)."""
        sea = seasonal3(mjd)
        nz = np.zeros((len(mjd), 3)) if noise is None else noise
        a = run(mjd, (base + sea)[:, None] + nz, kernel, lags, end=end)
        b = run(mjd, base[:, None] + nz, kernel, lags, end=end)
        out = {}
        for tau in lags:
            raw = raw_D(mjd, sea, tau, kernel, end)
            diff = col(a, tau, "R") - col(b, tau, "R")
            v = np.isfinite(diff) & np.isfinite(raw)
            out[tau] = rms(diff[v]) / rms(raw[v] - np.median(raw[v]))
        return out

    def test_seasonal_removed(self):
        """(e) Annual + semi-annual + draconitic of 3 mm each: share remaining in R.

        25-year record, alone, on a 20 mm/yr line, and on the line with two 15 mm
        steps, both kernels, every lag including 960: at most 0.13 % (bound 1 %).
        6-year record on a 20 mm/yr line with two 15 mm steps (the case in which a
        single estimate left 15 to 32 %), d2, lags 30, 120, 240, 480: 0.2, 0.3, 1.1,
        1.2 % without noise and 0.4, 0.4, 1.5, 1.9 % in 1 mm white noise (0.4 to
        1.9 % over three draws of the noise); bound 3 %. On the line alone 0.1 to
        0.7 %. Five estimates are made there, and they have converged."""
        mjd = np.arange(O, END)
        line = 20.0 / 365.25 * (mjd - mjd[0])
        steps = 15.0 * (mjd >= O + 3000) - 15.0 * (mjd >= O + 6100)
        for kernel in ss.KERNELS:
            for name, base in (("alone", 0.0 * line), ("line", line), ("line and steps", line + steps)):
                left = self._left(mjd, base, kernel)
                for tau in ss.LAGS:
                    self.assertLess(left[tau], 0.01, "%s %s lag %d" % (kernel, name, tau))
        lags = (30, 120, 240, 480)
        mjd = np.arange(O + 2000, O + 2000 + 2200)
        t = (mjd - mjd[0]).astype(np.float64)
        end = int(mjd[-1]) + 1
        line = 20.0 / 365.25 * t
        steps = 15.0 * (t >= 733) - 15.0 * (t >= 1516)
        noise = white(np.random.default_rng(47), len(mjd))
        for name, base, nz, bound in (("short", line, None, 0.02), ("short with steps", line + steps, None, 0.03),
                                      ("short with steps in noise", line + steps, noise, 0.03)):
            left = self._left(mjd, base, "d2", nz, end, lags)
            for tau in lags:
                self.assertLess(left[tau], bound, "%s lag %d: %.3f" % (name, tau, left[tau]))
        res = run(mjd, line + steps + seasonal3(mjd), "d2", (30,), end=end)
        self.assertEqual(res["seasonal_passes"].tolist(), [5, 5, 5])
        self.assertTrue(res["seasonal_converged"].all())

    def test_seasonal_removed_limits(self):
        """The case in which 90 % is not reached: a change of rate by 5 mm/yr in the
        middle of a 25-year record, without any noise. Share remaining in R (d2, lags
        30, 120, 240, 480), measured: 3.7, 6.3, 16, 26 %; in 1 mm white noise 0.1,
        0.1, 0.1, 0.3 %. (Two 15 mm steps at one and two thirds of the record:
        at most 0.1 % without noise, at most 0.3 % in noise.)

        Cause. After the rate is removed the series slopes by 2.5 mm/yr on both
        sides of the change. (1) The running median of a monotone series is its
        centre value. Once the seasonal estimate is good enough for the de-seasoned
        series to be monotone, "positions minus running median" returns exactly the
        current estimate, so repeating the estimate gains little: the largest error
        of a coefficient is 0.19 mm after the first estimate (from the
        non-additivity of the median) and still 0.19 mm at the end. In noise the
        running median averages over the noise: 0.15 mm after the first estimate,
        0.04 to 0.05 mm at the end.
        (2) On such a slope the long window medians of the kernel likewise pick the
        remaining error at single days instead of averaging it, while the reference
        of the share (the kernel on the seasonal signal alone) is averaged over the
        window. Real series are never noise-free; the case is kept because it shows
        what the running median does. Bounds for this case: 1.3 x the measured
        values; for the others 1 %.
        """
        lags = (30, 120, 240, 480)

        def check(name, left, bounds):
            for tau, bound in zip(lags, bounds):
                self.assertLess(left[tau], bound, "%s lag %d: %.3f" % (name, tau, left[tau]))

        one = (0.01, 0.01, 0.01, 0.01)
        mjd = np.arange(O, END)
        n = len(mjd)
        t = (mjd - mjd[0]).astype(np.float64)
        line = 20.0 / 365.25 * t
        steps = 15.0 * (t >= n // 3) - 15.0 * (t >= 2 * n // 3 + 50)
        kink = 5.0 / 365.25 * np.clip(t - n / 2, 0, None)
        noise = white(np.random.default_rng(46), n)
        check("steps", self._left(mjd, line + steps, "d2", None, lags=lags), one)
        check("steps in noise", self._left(mjd, line + steps, "d2", noise, lags=lags), one)
        left = self._left(mjd, kink, "d2", None, lags=lags)
        check("rate change", left, (0.05, 0.085, 0.214, 0.335))
        self.assertGreater(left[480], 0.10)              # the limit is real
        check("rate change in noise", self._left(mjd, kink, "d2", noise, lags=lags), one)

    def test_step_does_not_bias_the_seasonal_estimate(self):
        """A 10 mm step in mid-record changes the seasonal terms by less than 10 % of
        the seasonal amplitude (3 mm each): every coefficient and the whole model
        (the sum of the terms, at any day) move by less than 0.3 mm. Records of 12 and
        25 years, step at four times of the year, without and with 1 mm noise.
        Measured: coefficients up to 0.04 mm, model up to 0.14 mm, for a 10 mm and
        for a 100 mm step alike: the bias is limited by the size of the seasonal
        signal and of the noise, not by the size of the step."""
        for n in (4383, 9131):
            mjd = np.arange(O, O + n)
            sea = seasonal3(mjd)
            noise = white(np.random.default_rng(7), n)
            for off in (0, 91, 182, 273):
                step = 10.0 * (mjd >= O + n // 2 + off)
                for nz in (np.zeros((n, 3)), noise):
                    r0 = run(mjd, sea[:, None] + nz, "d2", (30,), end=O + n)
                    for size, bound in ((1.0, 0.3), (10.0, 0.3)):
                        r1 = run(mjd, (sea + size * step)[:, None] + nz, "d2", (30,), end=O + n)
                        diff = r1["seasonal_coef"] - r0["seasonal_coef"]
                        msg = "n %d offset %d step %g" % (n, off, 10 * size)
                        self.assertLess(np.abs(diff[:, 1:]).max(), bound, msg)
                        self.assertLess(np.abs(ss.seasonal_model(diff, mjd)).max(), bound, msg)

    def test_slow_transient_survives_the_seasonal_step(self):
        """A ramp of 10 mm over 30 days loses less than 10 % of its amplitude through
        the seasonal step. Records of 12 and 25 years with the 3 mm seasonal signals,
        ramp at four times of the year. The seasonal model moves by less than 0.5 mm
        at any day (measured: up to 0.15 mm), and the response of d2 at lags 30 and
        60 - D with the ramp minus D without it - stays within 0.5 mm of the response
        of the kernel to the ramp alone at every grid time (measured: up to 0.07 mm;
        the largest value of the response is at least 99 % of the kernel's)."""
        for n in (4383, 9131):
            mjd = np.arange(O, O + n)
            sea = seasonal3(mjd)
            noise = white(np.random.default_rng(8), n)
            for off in (0, 91, 182, 273):
                t0 = O + n // 2 + off
                ramp = 10.0 * np.clip((mjd - t0) / 30.0, 0.0, 1.0)
                # the seasonal estimate, with noise
                r0 = run(mjd, sea[:, None] + noise, "d2", (30, 60), end=O + n)
                r1 = run(mjd, (sea + ramp)[:, None] + noise, "d2", (30, 60), end=O + n)
                change = ss.seasonal_model(r1["seasonal_coef"] - r0["seasonal_coef"], mjd)
                self.assertLess(np.abs(change).max(), 0.5)
                # the response, without noise (with noise the medians of mixed windows
                # differ by more than the effect that is tested)
                r0 = run(mjd, sea, "d2", (30, 60), end=O + n)
                r1 = run(mjd, sea + ramp, "d2", (30, 60), end=O + n)
                for tau in (30, 60):
                    got = col(r1, tau, "D") - col(r0, tau, "D")
                    want = raw_D(mjd, ramp, tau, "d2", O + n)
                    v = np.isfinite(got) & np.isfinite(want)
                    self.assertGreater(np.abs(want[v]).max(), 9.0)
                    self.assertLess(np.abs(got[v] - want[v]).max(), 0.5, "n %d offset %d lag %d" % (n, off, tau))
                    self.assertGreater(np.abs(got[v]).max(), 0.9 * np.abs(want[v]).max())

    def test_short_record_gets_no_seasonal_correction(self):
        """Fewer than 3 years (1096 days) that have a valid running median: flagged, and
        the positions enter the windows with the rate removed only."""
        rng = np.random.default_rng(16)
        for n, applied in ((1095, False), (1096, True)):
            mjd = np.arange(O + 500, O + 500 + n)
            x = seasonal3(mjd)[:, None] + white(rng, n, 0.2)
            res = run(mjd, x, "d2", (7, 30), end=O + 2000)
            self.assertEqual(res["seasonal_applied"], applied)
            self.assertEqual(res["n_seasonal_days"], n)
            if not applied:
                self.assertTrue((res["seasonal_coef"] == 0).all())
                for tau in (7, 30):
                    xc = corrected(res, mjd, x[:, 0])
                    want = raw_D(mjd, xc, tau, "d2", O + 2000)
                    np.testing.assert_allclose(col(res, tau, "D"), want, rtol=0, atol=2e-5)
            else:
                self.assertGreater(np.abs(res["seasonal_coef"][:, 1:]).max(), 1.0)
        # missing days count: 1500 days with a hole of 500 leave fewer than 1096
        mjd = np.arange(O, O + 1500)
        mjd = mjd[(mjd < O + 500) | (mjd >= O + 1000)]
        res = run(mjd, seasonal3(mjd), "d2", (30,), end=O + 1500)
        self.assertFalse(res["seasonal_applied"])
        self.assertLess(res["n_seasonal_days"], 1096)

    def test_centring(self):
        """Design 1.5: R = D minus the median of D over the record, nothing else."""
        rng = np.random.default_rng(17)
        D = rng.standard_normal((500, 3)) + np.array([5.0, -2.0, 0.0])
        D[40:60] = np.nan
        R, center = ss.centre(D)
        for c in range(3):
            self.assertEqual(center[c], np.nanmedian(D[:, c]))
            np.testing.assert_array_equal(R[:, c][np.isfinite(D[:, c])],
                                          (D[:, c] - center[c])[np.isfinite(D[:, c])])
        self.assertTrue(np.isnan(R[40:60]).all())
        R, center = ss.centre(np.full((10, 3), np.nan))
        self.assertTrue(np.isnan(center).all() and np.isnan(R).all())
        # through compute_station, for both kernels
        mjd = np.arange(O + 500, O + 2500)
        x = white(rng, len(mjd)) + 0.02 * (mjd - mjd[0])[:, None] ** 1.3
        for kernel in ss.KERNELS:
            res = run(mjd, x, kernel, end=O + 2600)
            for tau in ss.LAGS:
                p = res["per_lag"][tau]
                self.assertEqual(p["center"].shape, (3,))
                for c in range(3):
                    D = col(res, tau, "D", c)
                    if not np.isfinite(D).any():
                        self.assertTrue(np.isnan(p["center"][c]))
                        continue
                    self.assertAlmostEqual(p["center"][c], np.nanmedian(D), places=5)
                    v = np.isfinite(D)
                    np.testing.assert_allclose(col(res, tau, "R", c)[v], D[v] - np.nanmedian(D), atol=1e-5)
                    self.assertAlmostEqual(np.nanmedian(col(res, tau, "R", c)), 0.0, places=5)


class TestScaling(unittest.TestCase):
    def test_unit_spread_all_lags(self):
        """(a) White and flicker-like noise, 25-year records: robust spread of z within
        10 % of 1 at every lag whose scale comes from the record itself (3 .. 480).
        Lag 960 is `descriptive` for a 25-year record (see test_lag_960...); its
        power-law scale is held to 25 %."""
        mjd = np.arange(O, END)
        for kind, gen in (("white", white), ("flicker", flicker)):
            for kernel in ss.KERNELS:
                rng = np.random.default_rng(20)
                pool = {tau: [] for tau in ss.LAGS}
                for _ in range(5):
                    res = run(mjd, gen(rng, len(mjd)), kernel)
                    for tau in ss.LAGS:
                        pool[tau].append(res["per_lag"][tau]["z"].ravel())
                        self.assertEqual(bool(res["per_lag"][tau]["descriptive"].any()), tau == 960)
                for tau in ss.LAGS:
                    spread = rsd(np.concatenate(pool[tau]))
                    tol = 0.25 if tau == 960 else 0.10
                    self.assertAlmostEqual(spread, 1.0, delta=tol,
                                           msg="%s %s lag %d: %.3f" % (kind, kernel, tau, spread))

    def test_unit_spread_long_lags_long_record(self):
        """(a) Lags 240, 480, 960 on 34-year records, where lag 960 is scaled from the
        record itself: within 10 % of 1."""
        mjd = np.arange(O, O + 12500)
        lags = (240, 480, 960)
        for kind, gen in (("white", white), ("flicker", flicker)):
            for kernel in ss.KERNELS:
                rng = np.random.default_rng(21)
                pool = {tau: [] for tau in lags}
                for _ in range(40):
                    res = run(mjd, gen(rng, len(mjd)), kernel, lags, end=O + 12500)
                    for tau in lags:
                        self.assertFalse(res["per_lag"][tau]["descriptive"].any())
                        pool[tau].append(res["per_lag"][tau]["z"].ravel())
                for tau in lags:
                    spread = rsd(np.concatenate(pool[tau]))
                    self.assertAlmostEqual(spread, 1.0, delta=0.10,
                                           msg="%s %s lag %d: %.3f" % (kind, kernel, tau, spread))

    def test_scale_definition(self):
        """s is one value per calendar year, from a window of max(5 years, 20 lags)
        around the middle of the year, cut at the ends of the record."""
        rng = np.random.default_rng(22)
        mjd = np.arange(O + 200, O + 200 + 6000)         # 1994-07 .. 2010-12
        res = run(mjd, white(rng, len(mjd)), "d2", (30, 120), end=O + 6500)
        for tau in (30, 120):
            p = res["per_lag"][tau]
            g = p["grid"].astype(np.int64)
            years = ss.mjd_to_year(g)
            self.assertEqual(p["scale_years"].tolist(), list(range(1994, 2012)))
            half = 0.5 * max(5 * 365.25, 20 * tau)
            for c in range(3):
                R = col(res, tau, "R", c)
                z = col(res, tau, "z", c)
                v = np.isfinite(R)
                s_t = p["scale"][years - 1994, c].astype(np.float64)
                np.testing.assert_allclose(z[v], R[v] / s_t[v], rtol=2e-5, atol=1e-6)
                self.assertTrue(np.isnan(z[~v]).all())
                for year in (1994, 1995, 2003, 2010):    # first years, middle, last year
                    mid = 0.5 * (ss.year_start_mjd(year) + ss.year_start_mjd(year + 1))
                    w = v & (g >= mid - half) & (g < mid + half)
                    self.assertGreaterEqual(int(w.sum()), 20)
                    self.assertAlmostEqual(float(p["scale"][year - 1994, c]), rsd(R[w]), places=4)
                self.assertTrue(np.isnan(p["scale"][2011 - 1994, c]))    # no valid R in 2011

    def test_scale_window_edges(self):
        """The window of a year is [m - L/2, m + L/2): a grid time exactly on the left
        edge belongs to it, one exactly on the right edge does not. Lag 100
        (L = 2000 days) and the leap year 2000, whose middle is a whole day."""
        tau = 100
        mid = 0.5 * (ss.year_start_mjd(2000) + ss.year_start_mjd(2001))
        self.assertEqual(mid, 51727.0)
        grid = np.arange(49727, 53752, 25)               # holds 50727 and 52727
        self.assertTrue(50727 in grid and 52727 in grid)
        rng = np.random.default_rng(23)
        R = rng.standard_normal((len(grid), 3))
        R[grid == 50727] = 50.0                          # the two values on the edges stand out
        R[grid == 52727] = -70.0
        years, s_year, _, descriptive, _ = ss.yearly_scale(grid, R, tau)
        self.assertFalse(descriptive.any())
        j = int(np.flatnonzero(years == 2000)[0])
        inside = (grid > 50727) & (grid < 52727)
        left = grid == 50727
        right = grid == 52727
        for c in range(3):
            want = rsd(R[inside | left, c])
            self.assertAlmostEqual(float(s_year[j, c]), want, places=12)
            for other in (inside, inside | right, inside | left | right):
                self.assertGreater(abs(rsd(R[other, c]) - want), 1e-6)

    def test_floor_and_clip(self):
        mjd = np.arange(O, O + 3000)
        x = np.zeros((3000, 3))
        res = run(mjd, x, "d2", (7, 30), end=O + 3000)   # constant series: R = 0, s = floor
        for tau in (7, 30):
            p = res["per_lag"][tau]
            v = np.isfinite(p["R"])
            self.assertTrue((p["z"][v] == 0).all())
            self.assertTrue(np.allclose(p["scale"][np.isfinite(p["scale"])], 0.05))
        rng = np.random.default_rng(23)
        x = white(rng, 3000)
        x[1500:] += 100.0
        res = run(mjd, x, "d2", (7, 30), end=O + 3000)
        for tau in (7, 30):
            z = res["per_lag"][tau]["z"]
            self.assertEqual(float(np.nanmax(z)), 8.0)
            self.assertEqual(float(np.nanmin(z)), -8.0)

    def _era_spreads(self, kernel, lags):
        mjd = np.arange(O, END)
        third = len(mjd) // 3
        boundary = O + third
        rng = np.random.default_rng(24)
        early = {tau: [] for tau in lags}
        late = {tau: [] for tau in lags}
        for _ in range(6):
            x = white(rng, len(mjd))
            x[:third] *= 3.0
            res = run(mjd, x, kernel, lags)
            for tau in lags:
                p = res["per_lag"][tau]
                g = p["grid"].astype(np.int64)
                # years whose scaling window lies in one era only
                margin = 0.5 * ss.scale_window_days(tau) + 366
                early[tau].append(p["z"][g < boundary - margin].ravel())
                late[tau].append(p["z"][g >= boundary + margin].ravel())
        return ({tau: rsd(np.concatenate(early[tau])) for tau in lags},
                {tau: rsd(np.concatenate(late[tau])) for tau in lags})

    def test_noisy_early_era(self):
        """(h) Noise 3 x larger in the first third: unit spread in both eras at lags
        3 to 120, away from the change (more than half a scaling window)."""
        lags = (3, 7, 14, 30, 60, 120)
        for kernel in ss.KERNELS:
            early, late = self._era_spreads(kernel, lags)
            for tau in lags:
                self.assertAlmostEqual(early[tau], 1.0, delta=0.10, msg="%s early lag %d" % (kernel, tau))
                self.assertAlmostEqual(late[tau], 1.0, delta=0.10, msg="%s late lag %d" % (kernel, tau))

    def test_noisy_early_era_long_lags(self):
        """(h) Limit stated in design 1.6: at lags of 240 days and more the scaling
        window (20 lags = 13 and 26 years) is longer than an era of 8 years, so the
        scale cannot follow the change of noise level. Spread of z over the whole
        noisy era / the quiet era, measured: d2: lag 240: 1.28 / 0.97, lag 480:
        1.68 / 0.83; d1: 1.21 / 0.93 and 1.82 / 0.84. The test holds the direction
        and rough size of the effect, so that a change of the scaling rule shows up
        here."""
        mjd = np.arange(O, END)
        third = len(mjd) // 3
        rng = np.random.default_rng(25)
        for kernel in ss.KERNELS:
            pool = {tau: ([], []) for tau in (240, 480)}
            for _ in range(6):
                x = white(rng, len(mjd))
                x[:third] *= 3.0
                res = run(mjd, x, kernel, (60, 120, 240, 480))
                for tau in (240, 480):
                    p = res["per_lag"][tau]
                    g = p["grid"].astype(np.int64)
                    pool[tau][0].append(p["z"][g < O + third - 2 * tau].ravel())
                    pool[tau][1].append(p["z"][g >= O + third + 2 * tau].ravel())
            for tau in (240, 480):
                early = rsd(np.concatenate(pool[tau][0]))
                late = rsd(np.concatenate(pool[tau][1]))
                self.assertTrue(1.10 < early < 2.2, "%s lag %d early %.2f" % (kernel, tau, early))
                self.assertTrue(0.60 < late < 1.05, "%s lag %d late %.2f" % (kernel, tau, late))
                self.assertGreater(early / late, 1.15)

    def test_short_record_is_descriptive(self):
        """(i) A 4.2-year record: lags up to 120 are scaled from the record, lags from
        240 on are `descriptive` and scaled by the power law of the shorter lags."""
        rng = np.random.default_rng(26)
        mjd = np.arange(O + 4000, O + 4000 + 1540)
        for kernel in ss.KERNELS:
            pool = {240: [], 480: []}
            for i in range(12):
                res = run(mjd, white(rng, len(mjd)), kernel)
                for tau in ss.LAGS:
                    p = res["per_lag"][tau]
                    n_days = int(p["n_valid"][0]) * ss.grid_step(tau)
                    self.assertEqual(p["descriptive"].tolist(), [n_days < 10 * tau] * 3)
                    self.assertEqual(bool(p["descriptive"][0]), tau >= 240, "lag %d" % tau)
                    # z exists wherever R exists, also at descriptive lags
                    self.assertTrue(np.array_equal(np.isnan(p["z"]), np.isnan(p["R"])))
                for tau in (240, 480):
                    pool[tau].append(res["per_lag"][tau]["z"].ravel())
                    # the power-law scale is one value for the whole record
                    s = res["per_lag"][tau]["scale"]
                    s = s[np.isfinite(s[:, 0]), 0]
                    self.assertTrue(len(s) > 0 and (s == s[0]).all())
                if i == 0:                               # the value is the stated power law
                    taus = [t for t in ss.LAGS if t < 240]
                    sds = [res["per_lag"][t]["record_sd"][0] for t in taus]
                    b, a = np.polyfit(np.log(taus), np.log(sds), 1)
                    s240 = res["per_lag"][240]["scale"]
                    s240 = float(s240[np.isfinite(s240[:, 0]), 0][0])
                    self.assertAlmostEqual(s240, math.exp(a + b * math.log(240)), places=4)
                    self.assertTrue(-0.7 < b < -0.3)     # white noise: about -1/2
            spread = rsd(np.concatenate(pool[240]))
            self.assertTrue(0.6 < spread < 1.6, "%s lag 240: %.2f" % (kernel, spread))

    def test_descriptive_without_shorter_lags(self):
        """Fewer than two shorter non-descriptive lags: no scale, z is NaN, R is kept."""
        rng = np.random.default_rng(27)
        mjd = np.arange(O + 100, O + 100 + 60)           # 60 days
        res = run(mjd, white(rng, 60), "d1", end=O + 400)
        self.assertFalse(res["per_lag"][3]["descriptive"].any())      # 30 valid days needed
        self.assertTrue(res["per_lag"][7]["descriptive"].all())       # 70 valid days needed
        self.assertTrue(np.isfinite(res["per_lag"][3]["z"]).any())
        self.assertTrue(np.isfinite(res["per_lag"][7]["R"]).any())
        self.assertTrue(np.isnan(res["per_lag"][7]["z"]).all())

    def test_lag_960_is_descriptive_before_2019(self):
        """With the grid starting in 1994 and data before 2019, lag 960 has at most about
        7,200 days of valid D (d2), below the 9,600 the design asks for: every station is
        `descriptive` at lag 960 in the tuning period."""
        mjd = np.arange(O - 2000, END)                   # a record longer than the grid
        for kernel in ss.KERNELS:
            res = run(mjd, np.zeros(len(mjd)), kernel, (480, 960))
            p = res["per_lag"][960]
            self.assertLess(int(p["n_valid"][0]) * 240, 9600)
            self.assertTrue(p["descriptive"].all())
            self.assertFalse(res["per_lag"][480]["descriptive"].any())


class TestInterface(unittest.TestCase):
    def test_output_layout(self):
        rng = np.random.default_rng(30)
        mjd = np.arange(O + 10, O + 10 + 2500)
        res = run(mjd, white(rng, len(mjd)), "d2", end=O + 2600)
        self.assertEqual(res["kernel"], "d2")
        self.assertEqual(res["lags"], ss.LAGS)
        self.assertEqual((res["grid_origin"], res["end_mjd"]), (O, O + 2600))
        self.assertEqual((res["first_mjd"], res["last_mjd"]), (O + 10, O + 2509))
        self.assertEqual(res["rate"].shape, (3,))
        self.assertEqual((res["rate_flag"], res["rate_separation"], res["rate_n_pairs"]), (0, 365, 2135))
        self.assertEqual(res["seasonal_coef"].shape, (3, 9))
        self.assertIs(res["seasonal_applied"], True)
        self.assertEqual(res["n_seasonal_days"], 2500)
        self.assertEqual((res["seasonal_passes"].shape, res["seasonal_passes"].dtype), ((3,), np.int64))
        self.assertTrue(((res["seasonal_passes"] >= 2) & (res["seasonal_passes"] <= 12)).all())
        self.assertEqual((res["seasonal_converged"].shape, res["seasonal_converged"].dtype), ((3,), np.bool_))
        self.assertTrue(res["seasonal_converged"].all())
        self.assertEqual((res["seasonal_last_change"].shape, res["seasonal_last_change"].dtype),
                         ((3,), np.float64))
        self.assertEqual((res["outlier_mjd"].shape, res["outlier_dev"].shape), ((0,), (0, 3)))
        self.assertEqual((res["outlier_mjd"].dtype, res["outlier_dev"].dtype), (np.int32, np.float32))
        self.assertEqual((res["n_outliers"], res["n_flagged_kept"], res["n_used"]), (0, 0, 2500))
        for tau in ss.LAGS:
            p = res["per_lag"][tau]
            n = len(ss.grid_times(tau, O, O + 2600))
            for name in ("D", "R", "z"):
                self.assertEqual(p[name].dtype, np.float32)
                self.assertEqual(p[name].shape, (n, 3))
            self.assertEqual(p["grid"].dtype, np.int32)
            self.assertEqual(p["center"].shape, (3,))
            self.assertEqual(p["scale"].shape, (len(p["scale_years"]), 3))
            self.assertEqual(p["descriptive"].shape, (3,))

    def test_empty_and_tiny_input(self):
        for mjd in (np.zeros(0, dtype=np.int64), np.array([O + 5]), np.array([END + 5])):
            for kernel in ss.KERNELS:
                res = ss.compute_station(mjd, np.zeros((len(mjd), 3)), None, kernel, ss.LAGS, O, END)
                self.assertEqual((res["rate_flag"], res["rate"].tolist()), (2, [0.0, 0.0, 0.0]))
                self.assertFalse(res["seasonal_applied"])
                self.assertEqual(res["seasonal_coef"].shape, (3, 9))
                self.assertEqual(res["seasonal_passes"].tolist(), [0, 0, 0])
                self.assertEqual(res["seasonal_converged"].tolist(), [False, False, False])
                self.assertTrue(np.isnan(res["seasonal_last_change"]).all())
                self.assertEqual((len(res["outlier_mjd"]), res["outlier_dev"].shape), (0, (0, 3)))
                for tau in ss.LAGS:
                    p = res["per_lag"][tau]
                    self.assertEqual(p["z"].shape, (len(ss.grid_times(tau, O, END)), 3))
                    self.assertTrue(np.isnan(p["z"]).all())
                    self.assertTrue(np.isnan(p["R"]).all())
                    self.assertTrue(p["descriptive"].all())
                    self.assertTrue(np.isnan(p["center"]).all())

    def test_input_checks(self):
        mjd = np.arange(O, O + 10)
        x = np.zeros((10, 3))
        with self.assertRaises(ValueError):
            ss.compute_station(mjd, x, None, "d3", ss.LAGS, O, END)
        with self.assertRaises(ValueError):
            ss.compute_station(mjd, x, None, "d2", ss.LAGS, O, None)
        with self.assertRaises(ValueError):
            ss.compute_station(mjd[::-1], x, None, "d2", ss.LAGS, O, END)
        with self.assertRaises(ValueError):
            ss.compute_station(mjd, x[:, :2], None, "d2", ss.LAGS, O, END)
        with self.assertRaises(ValueError):
            ss.compute_station(mjd, x, None, "d2", (7, 3), O, END)
        with self.assertRaises(ValueError):
            ss.compute_station(mjd.astype(float), x, None, "d2", ss.LAGS, O, END)

    def test_added_displacement_changes_only_its_neighbourhood(self):
        """The use made by injections: a displacement added to the positions shows up
        around its time. D is not strictly local, though: elsewhere it changes through
        the rate and the seasonal terms, which are estimated from the record with the
        displacement in it. For a 5 mm step in 1 mm white noise, largest change of D
        further than 2 lags from the step, measured:
          11.5-year record: 0.05 mm at lag 7, 0.16 to 0.18 at lag 30, 0.27 to 0.32 at
          lag 120 (about one standard deviation of D there);
          25-year record: lag 120: 0.18 mm (d2), 0.14 (d1), root mean square 0.07 and
          0.05; lag 480: 0.09 (d2), 0.16 (d1), root mean square 0.04 and 0.11. For d1
          most of this is a constant (the rate changes by 0.08 mm/yr), which the
          centring removes: R changes by up to 0.07 mm at lag 480.
        The bound is 0.4 mm, against 5 mm at the step. In units of z these changes
        are not small at so quiet a station: up to about 1 (root mean square 0.3 to
        0.4), because the scale at these lags is itself only 0.1 to 0.3 mm."""
        rng = np.random.default_rng(31)
        mjd = np.arange(O, O + 4200)
        x = white(rng, len(mjd))
        extra = np.where(mjd >= T0, 5.0, 0.0)[:, None] * np.array([1.0, -1.0, 0.0])
        for kernel in ss.KERNELS:
            a = run(mjd, x, kernel, (7, 30, 120), end=O + 4200)
            b = run(mjd, x + extra, kernel, (7, 30, 120), end=O + 4200)
            np.testing.assert_array_equal(a["seasonal_coef"][2], b["seasonal_coef"][2])
            for tau in (7, 30, 120):
                g = a["per_lag"][tau]["grid"].astype(np.int64)
                far = np.abs(g - T0) > 2 * tau
                np.testing.assert_allclose(a["per_lag"][tau]["D"][far, :2], b["per_lag"][tau]["D"][far, :2],
                                           rtol=0, atol=0.4)
                near = np.abs(g - T0) < tau // 2
                diff = b["per_lag"][tau]["D"][near].astype(np.float64) - a["per_lag"][tau]["D"][near]
                self.assertGreater(np.abs(diff[:, 0]).max(), 2.5)
                self.assertGreater(np.abs(diff[:, 1]).max(), 2.5)
                # a component without displacement is not touched at all
                np.testing.assert_array_equal(a["per_lag"][tau]["D"][:, 2], b["per_lag"][tau]["D"][:, 2])
        mjd = np.arange(O, END)
        mid = O + len(mjd) // 2
        x = white(np.random.default_rng(31), len(mjd))
        extra = np.where(mjd >= mid, 5.0, 0.0)[:, None] * np.array([1.0, -1.0, 0.0])
        for kernel in ss.KERNELS:
            a = run(mjd, x, kernel, (120, 480))
            b = run(mjd, x + extra, kernel, (120, 480))
            self.assertGreater(np.abs(b["rate"] - a["rate"])[:2].min(), 0.01)     # the rate has moved
            for tau in (120, 480):
                far = np.abs(a["per_lag"][tau]["grid"].astype(np.int64) - mid) > 2 * tau
                diff = (b["per_lag"][tau]["D"][far, :2].astype(np.float64) - a["per_lag"][tau]["D"][far, :2])
                self.assertLess(np.nanmax(np.abs(diff)), 0.4, "%s lag %d" % (kernel, tau))
                self.assertGreater(np.nanmax(np.abs(diff)), 0.02, "%s lag %d" % (kernel, tau))   # not local


if __name__ == "__main__":
    unittest.main()
