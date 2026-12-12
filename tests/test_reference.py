"""Tests for the reference levels N1 and N2 (faultline.reference), on synthetic fields."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import network_stage as ns  # noqa: E402
from faultline import reference as ref  # noqa: E402


def lattice(n_lat, n_lon, spacing_km=20.0, lat0=40.0, lon0=-110.0):
    dlat = spacing_km / 111.19
    dlon = spacing_km / (111.19 * math.cos(math.radians(lat0 + 0.5 * n_lat * dlat)))
    la, lo = np.meshgrid(lat0 + dlat * np.arange(n_lat), lon0 + dlon * np.arange(n_lon), indexing="ij")
    return la.ravel(), lo.ravel()


def correlation(a, b, offset=0):
    """Pearson correlation of a(t) with b(t + offset) over the times where both are valid."""
    if offset:
        a, b = a[:-offset], b[offset:]
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def circular_products(x, y, offset):
    """sum over t of x(t) y(t + offset), circular, for every pair of rows of x and y."""
    return x @ np.roll(y, -offset, axis=1).T


class TestHelpers(unittest.TestCase):
    def test_robust_sd_rows(self):
        nan = np.nan
        a = np.array([[1.0, 2.0, 3.0, 4.0, 100.0],
                      [nan, 5.0, nan, 7.0, 9.0],
                      [nan, nan, nan, nan, nan],
                      [2.0, 2.0, 2.0, 2.0, nan]])
        sd = ref.robust_sd_rows(a)
        self.assertAlmostEqual(sd[0], 1.4826 * 1.0)
        self.assertAlmostEqual(sd[1], 1.4826 * 2.0)
        self.assertTrue(np.isnan(sd[2]))
        self.assertEqual(sd[3], 0.0)
        rng = np.random.default_rng(0)
        self.assertAlmostEqual(float(ref.robust_sd_rows(3.0 * rng.standard_normal((1, 200000)))[0]), 3.0, delta=0.03)

    def test_field_spans(self):
        rng = np.random.default_rng(1)
        z = rng.standard_normal((3, 40, 300)).astype(np.float32)
        first = rng.integers(0, 200, 40)
        last = first + rng.integers(0, 100, 40)
        for i in range(40):
            z[:, i, :first[i]] = np.nan
            z[:, i, last[i] + 1:] = np.nan
        z[:, 7] = np.nan
        z[0, 3, first[3]] = np.nan                    # east starts later than north: north decides
        z[rng.random(z.shape) < 0.2] = np.nan
        ok = np.isfinite(z).any(axis=0)
        f, l = ref.field_spans(ns.ArrayField(*z), chunk=64)
        for i in range(40):
            idx = np.flatnonzero(ok[i])
            if len(idx):
                self.assertEqual((f[i], l[i]), (idx[0], idx[-1]))
            else:
                self.assertEqual((f[i], l[i]), (-1, -1))
        self.assertEqual((f[7], l[7]), (-1, -1))
        f2, l2 = ref.field_spans(ns.ArrayField(*z), chunk=1000)
        np.testing.assert_array_equal(f, f2)
        np.testing.assert_array_equal(l, l2)


class TestYearShifts(unittest.TestCase):
    def test_year_steps(self):
        self.assertEqual(ref.year_steps([1, 2, 4, 10], 1).tolist(), [365, 730, 1461, 3652])
        self.assertEqual(ref.year_steps([1, 3], 7).tolist(), [52, 157])
        self.assertEqual(ref.year_steps([1, 2], 240).tolist(), [2, 3])

    def test_max_year_shift_against_brute_force(self):
        for step in (1, 3, 7, 30, 60, 240):
            length = np.r_[0, 1, 2, np.arange(1, 9500 // step + 3)]
            first = np.where(length > 0, 5, -1)
            last = np.where(length > 0, 5 + length - 1, -1)
            got = ref.max_year_shift(first, last, step)
            for n, k in zip(length, got):
                want = 0
                for kk in range(1, 40):
                    if 1 <= ref.year_steps(kk, step) <= n - 1:
                        want = kk
                self.assertEqual(int(k), want, (step, int(n)))

    def test_draw_year_shifts(self):
        kmax = np.array([0, 1, 5, 24, 24, 3, 0, 12] * 25)
        k, info = ref.draw_year_shifts(kmax, [3, 1, 0])
        self.assertTrue((k[kmax == 0] == 0).all())
        self.assertTrue(((k >= 1) & (k <= kmax))[kmax > 0].all())
        self.assertEqual(info["sites_not_shifted"], 50)
        k2, _ = ref.draw_year_shifts(kmax, [3, 1, 0])
        np.testing.assert_array_equal(k, k2)
        k3, _ = ref.draw_year_shifts(kmax, [3, 1, 1])
        self.assertFalse(np.array_equal(k, k3))
        # uniform over 1 .. kmax
        k, _ = ref.draw_year_shifts(np.full(60000, 6), 5)
        np.testing.assert_allclose(np.bincount(k, minlength=7)[1:] / 60000, 1 / 6, atol=0.01)

    def test_neighbours_get_different_shifts(self):
        lat, lon = lattice(20, 20)
        members = ns.neighbourhood_members(ns.unit_vectors(lat, lon), 75.0, 8)
        kmax = np.full(400, 24)
        kmax[::17] = 0
        kmax[5] = 1
        k, info = ref.draw_year_shifts(kmax, 11, members)
        self.assertGreater(info["pairs_same_shift_first_draw"], 20)
        self.assertEqual(info["pairs_same_shift"], 0)
        n_pairs = 0
        for i in range(400):
            for j in members[i, 1:]:
                if j >= 0 and kmax[i] > 0 and kmax[j] > 0:
                    self.assertNotEqual(k[i], k[j])
                    n_pairs += 1
        self.assertGreaterEqual(n_pairs, info["neighbour_pairs"])
        self.assertTrue(((k >= 1) & (k <= kmax))[kmax > 0].all() and (k[kmax == 0] == 0).all())
        k_plain, _ = ref.draw_year_shifts(kmax, 11)
        self.assertEqual(float(np.mean(k != k_plain)) < 0.5, True)             # most sites keep the first draw

    def make_field(self, seed=2, n_sites=30, n_t=4000):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((3, n_sites, n_t)).astype(np.float32)
        first = rng.integers(0, 1500, n_sites)
        last = n_t - 1 - rng.integers(0, 1500, n_sites)
        first[0], last[0] = 0, n_t - 1
        first[1], last[1] = 100, 100 + 300                # 301 times: too short for one year
        for i in range(n_sites):
            z[:, i, :first[i]] = np.nan
            z[:, i, last[i] + 1:] = np.nan
            g0 = rng.integers(first[i] + 1, last[i] - 60)
            z[:, i, g0:g0 + 50] = np.nan                  # a gap inside the span
        z[:, 2] = np.nan                                  # no data
        return z, first, last

    def test_shift_keeps_values_and_span(self):
        z, first, last = self.make_field()
        n_sites, n_t = z.shape[1:]
        field = ns.ArrayField(*z)
        f, l = ref.field_spans(field)
        np.testing.assert_array_equal(f[[0, 1]], first[[0, 1]])
        kmax = ref.max_year_shift(f, l, 1)
        self.assertEqual((kmax[1], kmax[2]), (0, 0))
        self.assertEqual(kmax[0], 10)
        k, _ = ref.draw_year_shifts(kmax, 4)
        steps = np.where(k > 0, ref.year_steps(k, 1), 0)
        plain = ref.ShiftedField(field, f, l, steps, 0).get(0, n_t)
        wrap = 7
        masked = ref.ShiftedField(field, f, l, steps, wrap).get(0, n_t)
        for i in range(n_sites):
            if k[i] == 0:
                for c in range(3):
                    self.assertTrue(np.isnan(plain[c][i]).all())
                continue
            length = l[i] - f[i] + 1
            s = steps[i]
            self.assertTrue(1 <= s <= length - 1)
            for c in range(3):
                orig = z[c, i]
                copy = plain[c][i]
                # the same values (as a multiset), all inside the site's span
                np.testing.assert_array_equal(np.sort(copy[np.isfinite(copy)]), np.sort(orig[np.isfinite(orig)]))
                self.assertTrue(np.isnan(copy[:f[i]]).all() and np.isnan(copy[l[i] + 1:]).all())
                # value at position j of the span moves to position (j + s) mod L
                j = np.arange(length)
                np.testing.assert_array_equal(copy[f[i] + (j + s) % length], orig[f[i] + j])
                # wrap region: the 2 x 7 positions around the wrap point are NaN, the rest is unchanged
                m = masked[c][i]
                region = np.zeros(n_t, dtype=bool)
                region[f[i] + s - wrap:f[i] + s + wrap] = True
                self.assertEqual(int(region.sum()), 2 * wrap)
                self.assertTrue(np.isnan(m[region]).all())
                np.testing.assert_array_equal(m[~region], copy[~region])
            # the three components move together
            ok = np.isfinite(plain[0][i])
            np.testing.assert_array_equal(ok, np.isfinite(plain[1][i]))
        # the old end of the record now meets the old start at the wrap point
        i = 0
        self.assertEqual(plain[0][i][steps[i]], z[0, i, 0])
        self.assertEqual(plain[0][i][steps[i] - 1], z[0, i, n_t - 1])

    def test_shifted_field_in_chunks(self):
        z, _, _ = self.make_field(seed=5, n_sites=12, n_t=3000)
        field = ns.ArrayField(*z)
        f, l = ref.field_spans(field)
        k, _ = ref.draw_year_shifts(ref.max_year_shift(f, l, 1), 6)
        sf = ref.ShiftedField(field, f, l, ref.year_steps(k, 1) * (k > 0), 28)
        whole = sf.get(0, 3000)
        for t0, t1 in ((0, 1), (0, 777), (777, 2100), (2100, 3000), (2999, 3000)):
            part = sf.get(t0, t1)
            for c in range(3):
                np.testing.assert_array_equal(part[c], whole[c][:, t0:t1])
        with self.assertRaises(ValueError):
            ref.ShiftedField(field, f, l, np.where(k > 0, l - f + 1, 0), 0)

    def test_wrap_mask_at_the_edges_of_the_span(self):
        # a shift of one step: the mask would reach beyond the start of the span and must stop there
        z = np.arange(3 * 2 * 50, dtype=np.float32).reshape(3, 2, 50)
        z[:, 1, :10] = np.nan
        z[:, 1, 45:] = np.nan
        field = ns.ArrayField(*z)
        f, l = ref.field_spans(field)
        self.assertEqual((f[1], l[1]), (10, 44))
        e = ref.ShiftedField(field, f, l, np.array([49, 1]), 3).get(0, 50)[0]
        self.assertTrue(np.isnan(e[1, :10]).all() and np.isnan(e[1, 45:]).all())
        self.assertTrue(np.isnan(e[1, 10:14]).all())            # span positions 0 .. 3 (s - 3 .. s + 2, cut at 0)
        np.testing.assert_array_equal(e[1, 14:45], z[0, 1, 13:44])
        self.assertTrue(np.isnan(e[0, 46:]).all())              # positions 46 .. 49 (cut at the end)
        np.testing.assert_array_equal(e[0, :46], z[0, 0, 1:47])

    def test_co_located_stations_shift_together(self):
        # stations 0 and 1 are 500 m apart: one site, hence one series and one shift
        lat = np.r_[40.0, 40.0 + 0.5 / 111.19, 40.0 + 0.3 * np.arange(1, 6)]
        sites = ns.Sites(lat, np.zeros(7))
        self.assertEqual(sites.n_sites, 6)
        rng = np.random.default_rng(7)
        station = rng.standard_normal((3, 7, 2000)).astype(np.float32)
        station[:, 1, :700] = np.nan
        site = [sites.reduce(station[c]) for c in range(3)]
        field = ns.ArrayField(*site)
        f, l = ref.field_spans(field)
        k, _ = ref.draw_year_shifts(ref.max_year_shift(f, l, 1), 8)
        steps = ref.year_steps(k, 1)
        copy = ref.ShiftedField(field, f, l, steps, 0).get(0, 2000)
        self.assertEqual(copy[0].shape, (6, 2000))
        self.assertEqual(site[0][0, 100], station[0, 0, 100])
        self.assertAlmostEqual(float(site[0][0, 900]), 0.5 * float(station[0, 0, 900] + station[0, 1, 900]), places=6)
        self.assertGreaterEqual(int(steps[0]), 365)
        np.testing.assert_array_equal(copy[0][0], np.roll(site[0][0], steps[0]))

    def test_coherent_event_disappears_in_shifted_copies(self):
        lat, lon = lattice(8, 8)
        nbs = ns.build_neighbourhoods(ns.unit_vectors(lat, lon))
        members = nbs["regional"].members
        n_t = 7305                                        # twenty years of daily grid times
        rng = np.random.default_rng(9)
        z = rng.standard_normal((3, 64, n_t)).astype(np.float32)
        centre = 3 * 8 + 4
        event = members[centre][:8]
        z[0][event, 1500:1505] += np.float32(6.0)
        field = ns.ArrayField(*z)
        real = ns.coherence_dense(z[0], z[1], z[2], members)["C1H"]
        self.assertGreater(float(real[centre, 1500:1505].max()), 100.0)
        f, l = ref.field_spans(field)
        kmax = ref.max_year_shift(f, l, 1)
        self.assertTrue((kmax == 19).all())
        valid_real = np.full(n_t, 64)
        for copy in range(4):
            k, info = ref.draw_year_shifts(kmax, [1, ref.N1_KIND, copy], members)
            self.assertEqual(info["pairs_same_shift"], 0)
            sf = ref.ShiftedField(field, f, l, ref.year_steps(k, 1), 7)
            e, n, u = sf.get(0, n_t)
            out = ns.coherence_dense(e, n, u, members)["C1H"]
            self.assertLess(float(np.nanmax(out)), 45.0)
            # the number of valid sites per time is the real one minus the wrap masks
            valid = np.isfinite(e).sum(axis=0)
            rep = ref.compare_valid_counts(valid_real, valid)
            self.assertAlmostEqual(rep["mean_copy"], 64 * (1 - 14 / n_t), places=6)
            self.assertAlmostEqual(rep["mean_diff_relative"], -14 / n_t, places=9)
            self.assertLessEqual(rep["max_abs_diff"], 64)
        # without shifts of different size the event survives: same k everywhere moves it as a whole
        sf = ref.ShiftedField(field, f, l, ref.year_steps(np.full(64, 2), 1), 7)
        e, n, u = sf.get(0, n_t)
        self.assertGreater(float(np.nanmax(ns.coherence_dense(e, n, u, members)["C1H"])), 100.0)

    def test_compare_valid_counts(self):
        rep = ref.compare_valid_counts([10, 10, 20, 20], [10, 8, 20, 16])
        self.assertEqual(rep, {"mean_real": 15.0, "mean_copy": 13.5, "mean_abs_diff": 1.5, "max_abs_diff": 4.0,
                               "mean_diff_relative": -0.1})


class TestCommonPhases(unittest.TestCase):
    def test_phase_factors(self):
        for n in (1000, 1001):
            f = ref.draw_phases(n, [1, 2, 0, 7])
            self.assertEqual(f.shape, (n // 2 + 1,))
            np.testing.assert_allclose(np.abs(f), 1.0, atol=1e-12)
            self.assertEqual(f[0], 1.0)
            if n % 2 == 0:
                self.assertEqual(f[-1], 1.0)
            else:
                self.assertNotEqual(f[-1], 1.0)
            ph = np.angle(f[1:n // 2])
            self.assertGreater(float(np.std(ph)), 1.5)                  # uniform on the circle: sd 1.81
            self.assertLess(float(abs(np.mean(np.exp(1j * ph)))), 0.1)
        np.testing.assert_array_equal(ref.draw_phases(500, [1, 2, 0, 7]), ref.draw_phases(500, [1, 2, 0, 7]))
        self.assertFalse(np.array_equal(ref.draw_phases(500, [1, 2, 0, 7]), ref.draw_phases(500, [1, 2, 1, 7])))
        self.assertFalse(np.array_equal(ref.draw_phases(500, [1, 2, 0, 7]), ref.draw_phases(500, [1, 2, 0, 14])))
        with self.assertRaises(ValueError):
            ref.fourier_surrogate(np.zeros((2, 100)), ref.draw_phases(103, 0))

    def test_exact_invariants_without_gaps(self):
        rng = np.random.default_rng(10)
        for n_t in (1024, 1001):
            common = rng.standard_normal(n_t)
            x = rng.standard_normal((9, n_t)) + 0.8 * common
            x = np.cumsum(x, axis=1) * 0.05 + x                         # some low-frequency power
            f = ref.draw_phases(n_t, n_t)
            y = ref.fourier_surrogate(x, f, rescale=None).astype(np.float64)
            y64 = np.fft.irfft(np.fft.rfft(x, axis=1) * f, n=n_t, axis=1)
            np.testing.assert_allclose(y, y64, atol=1e-4)
            self.assertFalse(np.allclose(y64, x, atol=0.1))
            # each row's power spectrum is unchanged
            np.testing.assert_allclose(np.abs(np.fft.rfft(y64, axis=1)), np.abs(np.fft.rfft(x, axis=1)),
                                       rtol=1e-9, atol=1e-9)
            # all circular cross products between rows are unchanged, at offset 0 and at other offsets
            for offset in (0, 1, 3, 10):
                np.testing.assert_allclose(circular_products(y64, y64, offset), circular_products(x, x, offset),
                                           rtol=1e-9, atol=1e-7)
            # mean (zero frequency) unchanged
            np.testing.assert_allclose(y64.mean(axis=1), x.mean(axis=1), atol=1e-10)
            # the transform is linear with the same phases for every row
            z = ref.fourier_surrogate(np.vstack([x[0] + x[1], x[0], x[0]]), f, rescale=None)
            np.testing.assert_allclose(z[0], y[0] + y[1], atol=1e-4)
            np.testing.assert_array_equal(z[1], z[2])

    def test_zero_frequency_and_nyquist_stay_real(self):
        n_t = 512
        f = ref.draw_phases(n_t, 3)
        const = np.full((1, n_t), 2.5)
        alt = np.tile([1.0, -1.0], n_t // 2)[None, :]
        np.testing.assert_allclose(ref.fourier_surrogate(const, f, rescale=None), const, atol=1e-6)
        np.testing.assert_allclose(ref.fourier_surrogate(alt, f, rescale=None), alt, atol=1e-6)
        # a phase on the Nyquist term would lose power: with the term kept real the total power is exact
        x = np.random.default_rng(4).standard_normal((1, n_t)) + 3 * alt
        y = ref.fourier_surrogate(x, f, rescale=None).astype(np.float64)
        self.assertAlmostEqual(float((y ** 2).sum()), float((x ** 2).sum()), delta=1e-2)

    def test_same_phases_for_all_components(self):
        rng = np.random.default_rng(11)
        n_t = 2000
        common = rng.standard_normal(n_t)
        arrays = [(rng.standard_normal((40, n_t)) + a * common).astype(np.float32) for a in (1.0, -1.0, 0.5)]
        f = ref.draw_phases(n_t, 12)
        out = [np.empty((40, n_t), dtype=np.float32) for _ in range(3)]
        ref.surrogate_arrays(arrays, f, out, rescale=None, rows=7)
        for c in range(3):
            np.testing.assert_array_equal(out[c], ref.fourier_surrogate(arrays[c], f, rescale=None))
        # cross products between components of different sites are kept
        for a, b in ((0, 1), (0, 2), (1, 2)):
            for offset in (0, 2):
                got = circular_products(out[a].astype(np.float64), out[b].astype(np.float64), offset)
                want = circular_products(arrays[a].astype(np.float64), arrays[b].astype(np.float64), offset)
                np.testing.assert_allclose(got, want, rtol=1e-3, atol=0.5)
        self.assertLess(correlation(out[0][0], out[1][1]), -0.4)

    def correlated_field(self, seed, n_sites=12, n_t=6000):
        """Unit-variance series with a common part (pair correlation 0.5) and a 4-step moving average."""
        rng = np.random.default_rng(seed)
        common = rng.standard_normal(n_t + 3)
        raw = math.sqrt(0.5) * rng.standard_normal((n_sites, n_t + 3)) + math.sqrt(0.5) * common
        x = (raw[:, 3:] + raw[:, 2:-1] + raw[:, 1:-2] + raw[:, :-3]) / 2.0
        return x

    def test_pair_correlations_with_gaps(self):
        x = self.correlated_field(13)
        n_sites, n_t = x.shape
        rng = np.random.default_rng(14)
        for t0 in rng.integers(0, n_t - 60, 10):
            x[:, t0:t0 + 60] = np.nan                         # blocks missing at all sites
        x[:6, 1000:1400] = np.nan                             # a gap shared by half of the sites
        for i in range(n_sites):
            t0 = rng.integers(0, n_t - 100)
            x[i, t0:t0 + 100] = np.nan                        # a gap of its own for every site
        f = ref.draw_phases(n_t, [5, 2, 0, 30])
        y = ref.fourier_surrogate(x, f)
        np.testing.assert_array_equal(np.isnan(y), np.isnan(x))
        np.testing.assert_allclose(ref.robust_sd_rows(y), 1.0, atol=1e-5)
        self.assertEqual(y.dtype, np.float32)
        # expected sampling error of one pair correlation here: about 0.03 (moving average: ~1500 independent values)
        for offset, expect in ((0, 0.5), (2, 0.25), (3, 0.125), (6, 0.0)):
            d = []
            for i in range(n_sites):
                for j in range(i + 1, n_sites):
                    a, b = correlation(x[i], x[j], offset), correlation(y[i], y[j], offset)
                    self.assertLess(abs(a - b), 0.12, (offset, i, j))
                    d.append((a, b))
            d = np.array(d)
            self.assertAlmostEqual(float(d[:, 0].mean()), expect, delta=0.04)
            self.assertAlmostEqual(float(d[:, 1].mean()), expect, delta=0.04)
        # a site's own correlation in time
        for i in range(n_sites):
            self.assertAlmostEqual(correlation(y[i], y[i], 1), correlation(x[i], x[i], 1), delta=0.06)

    def test_scattered_gaps_lower_the_correlation_in_time(self):
        # a known limit: with 20 % of the values missing at random, one in five partners at any
        # offset is a zero in the zero-filled series, and correlations in time shrink by that share
        x = self.correlated_field(23, n_sites=4, n_t=20000)
        x[np.random.default_rng(24).random(x.shape) < 0.2] = np.nan
        y = ref.fourier_surrogate(x, ref.draw_phases(20000, 25))
        for i in range(4):
            self.assertAlmostEqual(correlation(x[i], x[i], 1), 0.75, delta=0.03)
            self.assertAlmostEqual(correlation(y[i], y[i], 1), 0.75 * 0.8, delta=0.03)
        # pairs at offset 0: 0.5 * f_ij / sqrt(f_i f_j) = 0.5 * 0.8
        self.assertAlmostEqual(correlation(y[0], y[1]), 0.5 * 0.8, delta=0.04)

    def test_power_spectrum_of_each_site_with_gaps(self):
        x = self.correlated_field(15, n_sites=6, n_t=4096)
        x[:, 500:600] = np.nan
        f = ref.draw_phases(4096, 16)
        raw = ref.fourier_surrogate(x, f, rescale=None).astype(np.float64)
        # before the gaps are put back the spectrum of the zero-filled series is exact
        y0 = np.fft.irfft(np.fft.rfft(np.where(np.isnan(x), 0.0, x), axis=1) * f, n=4096, axis=1)
        np.testing.assert_allclose(np.abs(np.fft.rfft(y0, axis=1)), np.abs(np.fft.rfft(np.nan_to_num(x), axis=1)),
                                   rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(raw[:, :500], y0[:, :500], atol=1e-4)
        # after the gaps are put back and the series is rescaled: the same spectral shape in broad bands
        y = ref.fourier_surrogate(x, f).astype(np.float64)
        px = np.abs(np.fft.rfft(np.nan_to_num(x), axis=1)) ** 2
        py = np.abs(np.fft.rfft(np.nan_to_num(y), axis=1)) ** 2
        bands = [(1, 100), (100, 400), (400, 800), (800, 1200), (1200, 2000)]
        for i in range(6):
            sx = np.array([px[i, a:b].mean() for a, b in bands])
            sy = np.array([py[i, a:b].mean() for a, b in bands])
            np.testing.assert_allclose(sy / sy.sum(), sx / sx.sum(), atol=0.03)
            self.assertGreater(sx[0] / sx[-1], 5.0)             # the spectrum is far from flat

    def test_rescaling(self):
        rng = np.random.default_rng(17)
        x = rng.standard_normal((5, 3000)) * np.array([0.3, 1.0, 2.0, 5.0, 1.0])[:, None]
        x[4] = np.nan
        x[0, :1000] = np.nan
        f = ref.draw_phases(3000, 18)
        unit = ref.fourier_surrogate(x, f, "unit")
        np.testing.assert_allclose(ref.robust_sd_rows(unit)[:4], 1.0, atol=1e-5)
        same = ref.fourier_surrogate(x, f, "original")
        np.testing.assert_allclose(ref.robust_sd_rows(same)[:4], ref.robust_sd_rows(x)[:4], rtol=1e-5)
        self.assertTrue(np.isnan(unit[4]).all() and np.isnan(same[4]).all())
        np.testing.assert_array_equal(np.isnan(unit), np.isnan(x))
        with self.assertRaises(ValueError):
            ref.fourier_surrogate(x, f, "other")
        # a row of zeros stays as it is
        z = ref.fourier_surrogate(np.zeros((1, 3000)), f)
        self.assertTrue((z == 0).all())

    def test_burst_is_spread_out(self):
        lat, lon = lattice(8, 8)
        members = ns.build_neighbourhoods(ns.unit_vectors(lat, lon))["regional"].members
        n_t = 4000
        rng = np.random.default_rng(19)
        z = rng.standard_normal((3, 64, n_t)).astype(np.float32)
        centre = 3 * 8 + 4
        event = members[centre][:8]
        z[0][event, 2000:2020] += np.float32(6.0)
        real = ns.coherence_dense(z[0], z[1], z[2], members)["C1H"]
        self.assertGreater(float(real[centre, 2000:2020].min()), 80.0)
        f = ref.draw_phases(n_t, 20)
        out = [np.empty((64, n_t), dtype=np.float32) for _ in range(3)]
        ref.surrogate_arrays(z, f, out)
        sur = ns.coherence_dense(out[0], out[1], out[2], members)["C1H"]
        self.assertLess(float(np.nanmax(sur)), 40.0)
        # the energy of the burst is still there, spread over the whole series
        e_real = z[0][event].astype(np.float64)
        e_sur = out[0][event].astype(np.float64)
        share_real = (e_real[:, 2000:2020] ** 2).sum() / (e_real ** 2).sum()
        share_sur = (e_sur[:, 2000:2020] ** 2).sum() / (e_sur ** 2).sum()
        self.assertGreater(share_real, 0.12)
        self.assertLess(share_sur, 0.012)
        raw = ref.fourier_surrogate(z[0][event], f, rescale=None).astype(np.float64)
        self.assertAlmostEqual(float((raw ** 2).sum() / (e_real ** 2).sum()), 1.0, places=4)
        # ... and it still raises the coherence of the neighbourhood a little at all times (conservative)
        self.assertGreater(float(np.nanmean(sur[centre])), float(np.nanmean(sur[0])) + 0.1)

    def test_unequal_coverage_lowers_the_correlation(self):
        # a known limit: correlation rho between a site that covers the whole grid and one that covers
        # the last fifth becomes rho * f_ij / sqrt(f_i f_j) = rho * sqrt(0.2) in the surrogate
        rng = np.random.default_rng(21)
        n_t = 20000
        common = rng.standard_normal(n_t)
        x = math.sqrt(0.2) * rng.standard_normal((4, n_t)) + math.sqrt(0.8) * common
        x[2:, :16000] = np.nan
        y = ref.fourier_surrogate(x, ref.draw_phases(n_t, 22))
        self.assertAlmostEqual(correlation(x[0], x[2]), 0.8, delta=0.02)
        self.assertAlmostEqual(correlation(y[0], y[1]), 0.8, delta=0.02)            # same coverage: kept
        self.assertAlmostEqual(correlation(y[2], y[3]), 0.8, delta=0.03)            # same coverage: kept
        self.assertAlmostEqual(correlation(y[0], y[2]), 0.8 * math.sqrt(0.2), delta=0.05)


def correlated_field(rng, n_sites, n_t, rho, smooth=1):
    """Three components, every pair of sites correlated with rho at the same time."""
    out = []
    for _ in range(3):
        x = math.sqrt(1 - rho) * rng.standard_normal((n_sites, n_t)) + math.sqrt(rho) * rng.standard_normal(n_t)
        if smooth > 1:
            x = np.cumsum(x, axis=1)
            x = (x[:, smooth:] - x[:, :-smooth]) / math.sqrt(smooth)
        out.append(x.astype(np.float32))
    return out


def mean_pair_correlation(a, rows_a, rows_b):
    return float(np.mean([correlation(a[i], a[j]) for i in rows_a for j in rows_b if i != j]))


class TestN1SitePhases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(31)
        cls.n_t = 2048
        cls.arrays = correlated_field(rng, 30, cls.n_t, 0.7)
        cls.arrays[0][5] = cls.arrays[0][6]                       # two sites with the same series
        cls.arrays[1] = 2.0 * cls.arrays[0]                       # north = 2 x east: shows the shared phases
        for a in cls.arrays:
            a[3, :500] = np.nan
            a[4, 700:900] = np.nan
        cls.out = [np.empty_like(a) for a in cls.arrays]
        ref.site_phase_arrays(cls.arrays, [5, 1, 0, 7], cls.out, rescale=None)

    def test_cross_site_correlation_is_destroyed(self):
        rows = [0, 1, 2, 7, 8, 9, 10, 11]
        self.assertAlmostEqual(mean_pair_correlation(self.arrays[2], rows, rows), 0.7, delta=0.03)
        pairs = [abs(correlation(self.out[2][i], self.out[2][j])) for i in rows for j in rows if i < j]
        self.assertLess(max(pairs), 0.1)                           # 1 / sqrt(2048) = 0.022
        self.assertLess(abs(float(np.mean([correlation(self.out[2][i], self.out[2][j])
                                           for i in rows for j in rows if i < j]))), 0.02)
        # the same series at two sites comes out as two unrelated series
        self.assertLess(abs(correlation(self.out[0][5], self.out[0][6])), 0.1)

    def test_spectrum_of_each_site_is_kept(self):
        for c in range(3):
            x = np.where(np.isnan(self.arrays[c]), 0.0, self.arrays[c]).astype(np.float64)
            for i in (0, 1, 2, 7):                                # sites without gaps: identical amplitudes
                np.testing.assert_allclose(np.abs(np.fft.rfft(self.out[c][i].astype(np.float64))),
                                           np.abs(np.fft.rfft(x[i])), rtol=2e-3, atol=2e-2)
                self.assertFalse(np.allclose(self.out[c][i], x[i], atol=0.1))
        # a site with gaps: the pattern of missing values is kept, and so is the variance per valid value
        for i in (3, 4):
            np.testing.assert_array_equal(np.isnan(self.out[2][i]), np.isnan(self.arrays[2][i]))
        full = np.nanvar(self.arrays[2][4])
        self.assertAlmostEqual(float(np.nanvar(self.out[2][4])) / (full * (1 - 200 / 2048)), 1.0, delta=0.15)

    def test_components_of_a_site_share_the_phases(self):
        np.testing.assert_allclose(self.out[1], 2.0 * self.out[0], rtol=1e-5, atol=1e-5, equal_nan=True)

    def test_blocks_and_seed(self):
        other = [np.empty_like(a) for a in self.arrays]
        ref.site_phase_arrays(self.arrays, [5, 1, 0, 7], other, rescale=None, rows=7)
        for c in range(3):
            np.testing.assert_allclose(other[c], self.out[c], rtol=1e-6, atol=1e-6, equal_nan=True)
        ref.site_phase_arrays(self.arrays, [5, 1, 1, 7], other, rescale=None)
        self.assertFalse(np.allclose(other[2][0], self.out[2][0], atol=0.1))

    def test_rescaling(self):
        unit = [np.empty_like(a) for a in self.arrays]
        ref.site_phase_arrays(self.arrays, 3, unit)
        np.testing.assert_allclose(ref.robust_sd_rows(unit[1]), 1.0, rtol=1e-5)


class TestN2Completion(unittest.TestCase):
    def test_neighbour_matrix(self):
        members = np.array([[0, 1, 2], [1, 0, -1], [2, -1, -1], [3, 3, 0]])
        m = ref.neighbour_matrix(members).toarray()
        np.testing.assert_array_equal(m, [[0, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]])

    def test_gap_model_against_direct_regression(self):
        rng = np.random.default_rng(41)
        n, n_t = 12, 400
        arrays = correlated_field(rng, n, n_t, 0.5)
        for a in arrays:
            a[rng.random(a.shape) < 0.2] = np.nan
            a[2, :300] = np.nan
            a[7, :390] = np.nan                                   # fewer than 30 values: no regression
        members = np.column_stack([np.arange(n), (np.arange(n) + 1) % n, (np.arange(n) + 5) % n,
                                   np.full(n, -1)])
        model = ref.fit_gap_model(arrays, members, cols=64)
        for c in range(3):
            x = arrays[c].astype(np.float64)
            for i in range(n):
                nb = members[i, 1:3]
                sxm = smm = 0.0
                count = 0
                for t in range(n_t):
                    vals = [x[j, t] for j in nb if np.isfinite(x[j, t])]
                    if np.isfinite(x[i, t]) and vals:
                        m = sum(vals) / len(vals)
                        sxm += x[i, t] * m
                        smm += m * m
                        count += 1
                want = sxm / smm if count >= 30 else 0.0
                self.assertAlmostEqual(float(model.beta[c, i]), want, places=4)
                self.assertAlmostEqual(float(model.rms[c, i]), float(np.sqrt(np.nanmean(x[i] ** 2))), places=4)
        self.assertEqual(float(model.beta[0, 7]), 0.0)

    def test_completion_keeps_measured_values_and_is_reproducible(self):
        rng = np.random.default_rng(42)
        n, n_t = 25, 600
        arrays = correlated_field(rng, n, n_t, 0.5)
        for a in arrays:
            a[rng.random(a.shape) < 0.1] = np.nan
            a[:8, :400] = np.nan
            a[24] = np.nan                                        # a site without values
        members = np.column_stack([np.arange(n)] + [(np.arange(n) + k) % n for k in range(1, 9)])
        model = ref.fit_gap_model(arrays, members)
        out = [np.empty_like(a) for a in arrays]
        ref.complete_arrays(arrays, model, [9, 2, 0, 60], out)
        for c in range(3):
            ok = np.isfinite(arrays[c])
            self.assertTrue(np.isfinite(out[c]).all())
            np.testing.assert_array_equal(out[c][ok], arrays[c][ok])
            self.assertTrue((out[c][24] == 0).all())
            # filled values have the size of the measured ones
            self.assertAlmostEqual(float(out[c][:8, :400].std()), float(np.nanstd(arrays[c][:8])), delta=0.15)
        again = [np.empty_like(a) for a in arrays]
        ref.complete_arrays(arrays, model, [9, 2, 0, 60], again, rows=4, cols=37,
                            scratch=np.empty_like(arrays[0]))
        for c in range(3):
            np.testing.assert_allclose(again[c], out[c], rtol=1e-4, atol=1e-4)
        ref.complete_arrays(arrays, model, [9, 2, 1, 60], again)
        self.assertGreater(float(np.abs(again[0][:8, :400] - out[0][:8, :400]).mean()), 0.3)
        # the copy: gaps restored, unit robust spread; no rounds = the surrogate of the zero-filled field
        copy = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, model, [9, 2, 0, 60], copy)
        for c in range(3):
            np.testing.assert_array_equal(np.isnan(copy[c]), np.isnan(arrays[c]))
            np.testing.assert_allclose(ref.robust_sd_rows(copy[c][:24]), 1.0, rtol=1e-5)
        ref.n2_copy(arrays, None, [9, 2, 0, 60], copy, rounds=0)
        plain = ref.fourier_surrogate(arrays[1], ref.draw_phases(n_t, [9, 2, 0, 60]))
        np.testing.assert_allclose(copy[1], plain, rtol=1e-6, atol=1e-6, equal_nan=True)

    def test_completion_against_a_plain_computation(self):
        # Two rounds written out with dense arrays: round r uses the phases of seed + [r] (not
        # those of the final transform), the surrogate Y is brought to the root mean square of
        # each site's measured values, and a missing value is Y plus the regression on the
        # neighbours' mean difference between measurement and Y.
        rng = np.random.default_rng(45)
        n, n_t = 14, 300
        arrays = correlated_field(rng, n, n_t, 0.5)
        for a in arrays:
            a[rng.random(a.shape) < 0.15] = np.nan
            a[:5, :200] = np.nan
        members = np.column_stack([np.arange(n)] + [(np.arange(n) + k) % n for k in (1, 2, 5)])
        model = ref.fit_gap_model(arrays, members)
        seed = [3, 2, 1, 60]
        nb = ref.neighbour_matrix(members).toarray() > 0

        def plain(rounds, phases_of_round, scale_y=True):
            done = []
            for c in range(3):
                x = arrays[c].astype(np.float64)
                valid = np.isfinite(x)
                cur = np.where(valid, x, 0.0)
                for r in range(rounds):
                    y = np.fft.irfft(np.fft.rfft(cur, axis=1) * phases_of_round(r)[None, :], n=n_t, axis=1)
                    if scale_y:
                        y *= (model.rms[c] / np.sqrt((y * y).mean(axis=1)))[:, None]
                    new = cur.copy()
                    for i in range(n):
                        for t in np.nonzero(~valid[i])[0]:
                            use = nb[i] & valid[:, t]
                            d = (x[use, t] - y[use, t]).mean() if use.any() else 0.0
                            new[i, t] = y[i, t] + model.beta[c, i] * d
                    cur = new
                done.append(cur)
            return done

        for rounds in (1, 2):
            out = [np.empty_like(a) for a in arrays]
            ref.complete_arrays(arrays, model, seed, out, rounds=rounds, rows=5, cols=64)
            want = plain(rounds, lambda r: ref.draw_phases(n_t, seed + [r + 1]))
            for c in range(3):
                np.testing.assert_allclose(out[c], want[c], rtol=2e-4, atol=2e-4)
        # the two things this pins change the result by much more than the tolerance
        gaps = ~np.isfinite(arrays[0])
        same_phases = plain(2, lambda r: ref.draw_phases(n_t, seed))
        no_scale = plain(2, lambda r: ref.draw_phases(n_t, seed + [r + 1]), scale_y=False)
        self.assertGreater(float(np.abs(same_phases[0] - want[0])[gaps].mean()), 0.3)
        self.assertGreater(float(np.abs(no_scale[0] - want[0])[gaps].mean()), 0.05)
        # and the copy changes with the phases of the completion alone
        copy = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, model, seed, copy)
        ref.complete_arrays(arrays, model, [3, 2, 2, 60], out)       # completion of another copy
        ref.surrogate_arrays(out, ref.draw_phases(n_t, seed), out, like=arrays)
        self.assertGreater(float(np.nanmean(np.abs(out[0] - copy[0]))), 0.02)

    def test_seed_integers_must_fit_32_bits(self):
        # numpy's SeedSequence does not keep such seeds apart
        a = np.random.default_rng([2 ** 32 + 1, 2, 3, 7]).random(4)
        b = np.random.default_rng([1, 1, 2, 3, 7]).random(4)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(ref.check_seed([7, 1, 0, 60]), [7, 1, 0, 60])
        self.assertEqual(ref.check_seed(2 ** 32 - 1), 2 ** 32 - 1)
        for bad in (2 ** 32, [1, 2 ** 32 + 1], -1, [3, 1.5]):
            with self.assertRaises(ValueError):
                ref.check_seed(bad)

    def test_like_gives_pattern_and_spread(self):
        rng = np.random.default_rng(43)
        full = rng.standard_normal((3, 500))
        gappy = 3.0 * rng.standard_normal((3, 500))
        gappy[1, 100:300] = np.nan
        y = ref.fourier_surrogate(full, ref.draw_phases(500, 1), "original", like=gappy)
        np.testing.assert_array_equal(np.isnan(y), np.isnan(gappy))
        np.testing.assert_allclose(ref.robust_sd_rows(y), ref.robust_sd_rows(gappy), rtol=1e-5)
        with self.assertRaises(ValueError):
            ref.fourier_surrogate(full, np.ones((2, 251), dtype=complex))

    def test_correlation_between_sites_with_different_coverage_is_restored(self):
        # 15 sites cover the whole grid, 15 only the last fifth; every pair is correlated with 0.5.
        # Zeros in the gaps: the correlation between the two groups drops to 0.5 * sqrt(0.2) = 0.22
        # (test_unequal_coverage_lowers_the_correlation). With completed gaps it is kept. The
        # correlation among the 15 sites that are missing together for four fifths of the span
        # converges more slowly: too high after the default number of rounds, right after 16.
        rng = np.random.default_rng(44)
        n, n_t = 30, 3000
        arrays = correlated_field(rng, n, n_t, 0.5, smooth=4)
        for a in arrays:
            a[15:, :2400] = np.nan
            a[rng.random(a.shape) < 0.05] = np.nan
        members = np.column_stack([np.arange(n)] + [(np.arange(n) + k) % n for k in range(1, n)])
        model = ref.fit_gap_model(arrays, members)
        long_rows, short_rows = range(0, 15), range(15, 30)
        real = mean_pair_correlation(arrays[0], long_rows, short_rows)
        self.assertAlmostEqual(real, 0.5, delta=0.05)
        real_within = mean_pair_correlation(arrays[0], short_rows, short_rows)
        plain, completed, within, within_16 = [], [], [], []
        copy = [np.empty_like(a) for a in arrays]
        for k in range(3):
            ref.n2_copy(arrays, None, [44, 2, k], copy, rounds=0)
            plain.append(mean_pair_correlation(copy[0], long_rows, short_rows))
            ref.n2_copy(arrays, model, [44, 2, k], copy)
            completed.append(mean_pair_correlation(copy[0], long_rows, short_rows))
            within.append(mean_pair_correlation(copy[0], short_rows, short_rows))
            ref.n2_copy(arrays, model, [44, 2, k], copy, rounds=16)
            within_16.append(mean_pair_correlation(copy[0], short_rows, short_rows))
        self.assertAlmostEqual(float(np.mean(plain)), 0.5 * math.sqrt(0.2), delta=0.05)
        self.assertAlmostEqual(float(np.mean(completed)), real, delta=0.06)
        self.assertLess(abs(float(np.mean(within)) - real_within), 0.16)     # measured: 0.10 too high
        self.assertAlmostEqual(float(np.mean(within_16)), real_within, delta=0.05)

    def test_detection_counts_with_unequal_coverage(self):
        # A small version of the check described in the module text: a stationary field without
        # events, with a part common to all sites and a part shared by neighbours, records that
        # start and end at different times and scattered gaps. The number of detections of the
        # regional statistic above its 99th percentile in the copies, relative to the real field:
        # far too low with zeros in the gaps (0.5 to 0.6), near one with completed gaps. On fields
        # of this size the completed copies gave 1.04 to 1.19 where copies made with the true
        # values in the gaps gave 0.97 to 1.09 (a known limit, see the module text).
        rng = np.random.default_rng(45)
        lat, lon = lattice(12, 20, spacing_km=40.0)
        n, n_t, w = len(lat), 1200, 4
        nbs = ns.build_neighbourhoods(ns.unit_vectors(lat, lon), {"regional": ns.NEIGHBOURHOODS["regional"]})
        nb = nbs["regional"]
        smooth = ref.neighbour_matrix(nb.members[:, :7]).toarray() + np.eye(n)

        def noise(rows):
            x = np.cumsum(rng.standard_normal((rows, n_t + w)), axis=1)
            return (x[:, w:] - x[:, :-w]) / math.sqrt(w)

        start = np.where(rng.random(n) < 0.3, rng.integers(700, 950, n), rng.integers(0, 700, n))
        end = np.where(rng.random(n) < 0.3, start + rng.integers(250, 500, n), n_t)
        t = np.arange(n_t)[None, :]
        missing = (t < start[:, None]) | (t >= end[:, None]) | (rng.random((n, n_t)) < 0.04)
        arrays = []
        for _ in range(3):
            shared = smooth @ noise(n)
            x = math.sqrt(0.1) * noise(1) + math.sqrt(0.3) * shared / shared.std() + math.sqrt(0.6) * noise(n)
            x[missing] = np.nan
            arrays.append((x / ref.robust_sd_rows(x)[:, None]).astype(np.float32))

        def values(a):
            d = ns.coherence_dense(a[0], a[1], a[2], nb.members)
            return {s: d[s][np.isfinite(d[s])] for s in ("C1H", "C1U")}

        real = values(arrays)
        level = {s: np.percentile(v, 99.0) for s, v in real.items()}
        n_real = sum(int((real[s] > level[s]).sum()) for s in real)
        model = ref.fit_gap_model(arrays, nb.members)
        copy = [np.empty_like(a) for a in arrays]
        ratio = {0: [], ref.COMPLETION_ROUNDS: []}
        for rounds in ratio:
            for k in range(4):
                ref.n2_copy(arrays, model, [45, 2, k], copy, rounds=rounds)
                v = values(copy)
                ratio[rounds].append(sum(int((v[s] > level[s]).sum()) for s in v) / n_real)
        self.assertLess(float(np.mean(ratio[0])), 0.7)
        completed = float(np.mean(ratio[ref.COMPLETION_ROUNDS]))
        self.assertGreater(completed, 0.9)
        self.assertLess(completed, 1.3)


def heavy_field(seed, n_sites, n_t, df=3.0, rho=0.5):
    """Three complete components as a z field: a 4-step moving average of a part common to all
    sites (variance share rho) and a part of each site's own, which has a Student distribution
    with `df` degrees of freedom (Gaussian if df is 0); unit robust spread, clipped at the z limit."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(3):
        own = rng.standard_normal((n_sites, n_t + 3))
        if df:
            own *= np.sqrt(df / rng.chisquare(df, own.shape)) * math.sqrt((df - 2.0) / df)
        raw = math.sqrt(1 - rho) * own + math.sqrt(rho) * rng.standard_normal(n_t + 3)
        x = (raw[:, 3:] + raw[:, 2:-1] + raw[:, 1:-2] + raw[:, :-3]) / 2.0
        x /= ref.robust_sd_rows(x)[:, None]
        out.append(np.clip(x, -ns.Z_CLIP, ns.Z_CLIP).astype(np.float32))
    return out


def with_gaps(arrays, seed):
    """The arrays with late starts, an early end, scattered gaps, a row without values and a row
    with a single value; the same pattern in every component."""
    rng = np.random.default_rng(seed)
    n, n_t = arrays[0].shape
    missing = rng.random((n, n_t)) < 0.08
    start = np.where(rng.random(n) < 0.4, rng.integers(0, n_t // 2, n), 0)
    missing |= np.arange(n_t)[None, :] < start[:, None]
    missing[1, 2 * n_t // 3:] = True
    missing[2] = True
    missing[3] = True
    missing[3, n_t // 2] = False
    out = []
    for a in arrays:
        a = a.copy()
        a[missing] = np.nan
        out.append(a)
    return out


class TestRankCopies(unittest.TestCase):
    """rescale="rank": every site and component keeps its valid values exactly."""

    def assert_same_values(self, copy, original):
        """The same pattern of missing values and, row by row, exactly the same values."""
        self.assertEqual(copy.dtype, np.float32)
        np.testing.assert_array_equal(np.isnan(copy), np.isnan(original))
        np.testing.assert_array_equal(np.sort(copy, axis=1), np.sort(original, axis=1))

    def test_values_by_rank(self):
        nan = np.nan
        y = np.array([[0.3, nan, -1.0, 0.3, 2.0],        # two equal values: the earlier one gets the smaller
                      [nan, nan, nan, nan, nan],
                      [1.0, 1.0, 1.0, nan, 1.0],         # all equal: the reference values in the order of time
                      [5.0, 4.0, 3.0, 2.0, 1.0]])
        reference = np.array([[5.0, nan, 8.0, 8.0, -8.0],
                              [nan, nan, nan, nan, nan],
                              [0.5, -8.0, 8.0, nan, -8.0],
                              [-8.0, 8.0, 8.0, 0.1, 8.0]], dtype=np.float32)
        got = ref.values_by_rank(y, reference)
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_array_equal(got, np.array([[5.0, nan, -8.0, 8.0, 8.0],
                                                     [nan, nan, nan, nan, nan],
                                                     [-8.0, -8.0, 0.5, nan, 8.0],
                                                     [8.0, 8.0, 8.0, 0.1, -8.0]], dtype=np.float32))

    def test_each_row_keeps_its_values_exactly(self):
        n, n_t = 24, 1001
        full = heavy_field(61, n, n_t)
        for a in full:
            a[5:9] = np.clip(4.0 * a[5:9], -ns.Z_CLIP, ns.Z_CLIP)                   # rows with many values at the limit
        arrays = with_gaps(full, 62)
        self.assertGreater(int((np.abs(arrays[0]) == ns.Z_CLIP).sum()), 0)          # values at the limit
        f = ref.draw_phases(n_t, [5, 2, 0, 7])
        rows = np.exp(2j * np.pi * np.random.default_rng(63).random((n, n_t // 2 + 1)))
        rows[:, 0] = 1.0
        for c in range(3):
            for factors in (f, rows):
                y = ref.fourier_surrogate(arrays[c], factors, "rank")
                self.assert_same_values(y, arrays[c])
                self.assertTrue(np.isnan(y[2]).all())
                self.assertEqual(y[3, n_t // 2], arrays[c][3, n_t // 2])     # a single value stays where it is
                # ... and it is another series: uncorrelated with the original
                self.assertLess(abs(correlation(y[0], arrays[c][0])), 0.15)
                self.assertFalse(np.array_equal(y[0], arrays[c][0]))
            # the values and the gaps come from `like` when the transformed field is a completed one
            y = ref.fourier_surrogate(full[c], f, "rank", like=arrays[c])
            self.assert_same_values(y, arrays[c])
        # float64 input with float32 values gives the same
        np.testing.assert_array_equal(ref.fourier_surrogate(arrays[0].astype(np.float64), f, "rank"),
                                      ref.fourier_surrogate(arrays[0], f, "rank"))

    def test_ties_at_the_clip_limit(self):
        # at long lags several per cent of z sit at the limit: every row keeps exactly as many
        rng = np.random.default_rng(64)
        n_t = 600
        x = np.clip(4.0 * rng.standard_t(3, (8, n_t)), -ns.Z_CLIP, ns.Z_CLIP).astype(np.float32)
        x[1] = np.where(x[1] > 0, ns.Z_CLIP, -ns.Z_CLIP)        # only the two limits
        x[2] = 1.5                                              # constant
        x[3] = 0.0
        x[4, :300] = np.nan
        self.assertGreater(float((np.abs(x[0]) == ns.Z_CLIP).mean()), 0.1)
        y = ref.fourier_surrogate(x, ref.draw_phases(n_t, 65), "rank")
        self.assert_same_values(y, x)
        for limit in (ns.Z_CLIP, -ns.Z_CLIP):
            np.testing.assert_array_equal((y == limit).sum(axis=1), (x == limit).sum(axis=1))
        self.assertTrue((y[2] == 1.5).all() and (y[3] == 0.0).all())
        self.assertFalse(np.array_equal(y[1], x[1]))

    def test_other_modes_follow_the_plain_formulas_exactly(self):
        # "unit", "original" and None are untouched by the rank mode: the same bits as the
        # transform, the gap handling and the rescaling written out here
        from scipy import fft

        def plain(z, factors, rescale, like=None):
            z = np.asarray(z, dtype=np.float64)
            reference = z if like is None else np.asarray(like, dtype=np.float64)
            y = fft.irfft(fft.rfft(np.where(np.isnan(z), 0.0, z), axis=1) * factors, n=z.shape[1], axis=1)
            y[np.isnan(reference)] = np.nan
            if rescale is not None:
                sd = ref.robust_sd_rows(y)
                target = np.ones(len(sd)) if rescale == "unit" else ref.robust_sd_rows(reference)
                ok = np.isfinite(sd) & (sd > 0) & np.isfinite(target)
                y[ok] *= (target[ok] / sd[ok])[:, None]
            return y.astype(np.float32)

        n, n_t, rows = 24, 301, 7
        full = heavy_field(66, n, n_t)
        arrays = with_gaps(full, 67)
        lat, lon = lattice(4, 6)
        members = ns.build_neighbourhoods(ns.unit_vectors(lat, lon))["regional"].members
        model = ref.fit_gap_model(arrays, members)
        seed = [3, 2, 1, 7]
        f = ref.draw_phases(n_t, seed)
        rng = np.random.default_rng([3, 1, 1, 7])
        site = []
        for r0 in range(0, n, rows):                              # the phases of an N1 copy, block by block
            block = np.exp(2j * np.pi * rng.random((min(rows, n - r0), n_t // 2 + 1)))
            block[:, 0] = 1.0
            site.append(block)
        completed = [np.empty_like(a) for a in arrays]
        ref.complete_arrays(arrays, model, seed, completed, rows=rows)
        out = [np.empty_like(a) for a in arrays]
        for mode in ("unit", "original", None):
            for c in range(3):
                np.testing.assert_array_equal(ref.fourier_surrogate(arrays[c], f, mode),
                                              plain(arrays[c], f[None, :], mode))
                np.testing.assert_array_equal(ref.fourier_surrogate(full[c], f, mode, like=arrays[c]),
                                              plain(full[c], f[None, :], mode, arrays[c]))
            ref.site_phase_arrays(arrays, [3, 1, 1, 7], out, mode, rows=rows)
            for c in range(3):
                for k, r0 in enumerate(range(0, n, rows)):
                    np.testing.assert_array_equal(out[c][r0:r0 + rows], plain(arrays[c][r0:r0 + rows], site[k], mode))
            ref.n2_copy(arrays, model, seed, out, rescale=mode, rows=rows)
            for c in range(3):
                for r0 in range(0, n, rows):
                    np.testing.assert_array_equal(out[c][r0:r0 + rows],
                                                  plain(completed[c][r0:r0 + rows], f[None, :], mode,
                                                        arrays[c][r0:r0 + rows]))
        self.assertEqual(ref.RESCALE_MODES, ("unit", "original", "rank"))

    def test_spectrum_and_cross_correlation_of_a_complete_field(self):
        # What the rank step costs, on complete fields of 40 sites and 4096 times with a pair
        # correlation near 0.5. Measured (three fields each): shares of the power in five broad
        # bands off by at most 0.005 (Gaussian) and 0.016 (Student own noise, kurtosis about 5);
        # correlation of a pair of sites off by at most 0.005 and 0.024, on average 0.001 and
        # 0.005 to 0.007 too low; correlation of a site with itself one step on off by at most
        # 0.006 and 0.031. The tolerances are about twice the measured values. Without the rank
        # step ("unit") the pair correlations are exact.
        bands = [(1, 100), (100, 400), (400, 800), (800, 1200), (1200, 2000)]
        n, n_t = 40, 4096
        for df, tol_band, tol_pair, tol_mean in ((0, 0.01, 0.012, 0.003), (3.0, 0.03, 0.05, 0.015)):
            arrays = heavy_field(68, n, n_t, df=df)
            out = [np.empty_like(a) for a in arrays]
            ref.surrogate_arrays(arrays, ref.draw_phases(n_t, [68, 2, 0, 7]), out, "rank", rows=16)
            diffs = []
            for c in range(3):
                self.assert_same_values(out[c], arrays[c])
                px = np.abs(np.fft.rfft(arrays[c].astype(np.float64), axis=1)) ** 2
                py = np.abs(np.fft.rfft(out[c].astype(np.float64), axis=1)) ** 2
                sx = np.array([px[:, a:b].mean(axis=1) for a, b in bands]).T
                sy = np.array([py[:, a:b].mean(axis=1) for a, b in bands]).T
                np.testing.assert_allclose(sy / sy.sum(axis=1, keepdims=True), sx / sx.sum(axis=1, keepdims=True),
                                           atol=tol_band)
                self.assertGreater(float((sx[:, 0] / sx[:, -1]).min()), 5.0)       # far from flat
                for i in range(0, n, 3):
                    self.assertAlmostEqual(correlation(out[c][i], out[c][i], 1),
                                           correlation(arrays[c][i], arrays[c][i], 1), delta=tol_pair)
                    for j in range(i + 1, n, 5):
                        for offset in (0, 2):
                            a = correlation(arrays[c][i], arrays[c][j], offset)
                            b = correlation(out[c][i], out[c][j], offset)
                            self.assertAlmostEqual(a, b, delta=tol_pair, msg=str((df, c, i, j, offset)))
                            if offset == 0:
                                diffs.append(b - a)
                                self.assertGreater(a, 0.25)
            self.assertLess(abs(float(np.mean(diffs))), tol_mean)
            # between components of different sites too (the phases are common to the components)
            mixed = [np.empty_like(a) for a in arrays]
            ref.surrogate_arrays([arrays[0], -arrays[0], arrays[2]], ref.draw_phases(n_t, [68, 2, 0, 7]), mixed,
                                 "rank")
            self.assertAlmostEqual(correlation(mixed[0][0], mixed[1][1]), -correlation(arrays[0][0], arrays[0][1]),
                                   delta=tol_pair)

    def test_n1_copy(self):
        n, n_t = 24, 1001
        arrays = with_gaps(heavy_field(69, n, n_t), 70)
        arrays[1] = 2.0 * arrays[0]                               # north = 2 x east: shows the shared phases
        out = [np.empty_like(a) for a in arrays]
        ref.site_phase_arrays(arrays, [5, 1, 0, 7], out, "rank")
        for c in range(3):
            self.assert_same_values(out[c], arrays[c])
        np.testing.assert_array_equal(out[1], 2.0 * out[0])      # the same ranks in both components
        # relations between sites are removed
        rows = [0, 4, 5, 6, 7, 8, 9, 10]
        self.assertGreater(mean_pair_correlation(arrays[2], rows, rows), 0.25)
        self.assertLess(abs(mean_pair_correlation(out[2], rows, rows)), 0.05)
        # seeded, and independent of the block size
        again = [np.empty_like(a) for a in arrays]
        ref.site_phase_arrays(arrays, [5, 1, 0, 7], again, "rank", rows=5)
        for c in range(3):
            np.testing.assert_array_equal(again[c], out[c])
        ref.site_phase_arrays(arrays, [5, 1, 1, 7], again, "rank")
        self.assertFalse(np.array_equal(again[2][0], out[2][0]))
        for c in range(3):
            self.assert_same_values(again[c], arrays[c])
        # with `like`: the copy of a complete field with the gaps and the values of the field with gaps
        full = heavy_field(69, n, n_t)
        ref.site_phase_arrays(full, [5, 1, 0, 7], again, "rank", like=arrays)
        for c in range(3):
            self.assert_same_values(again[c], arrays[c])

    def test_n2_copy_with_gaps(self):
        # 15 sites cover the whole grid, 15 only the last fifth; every pair is correlated. The
        # rank form keeps every value and, like the unit form, the correlation between the two
        # groups (the gap completion is the same)
        n, n_t = 30, 3000
        arrays = heavy_field(71, n, n_t)
        rng = np.random.default_rng(72)
        for a in arrays:
            a[15:, :2400] = np.nan
            a[rng.random(a.shape) < 0.05] = np.nan
        members = np.column_stack([np.arange(n)] + [(np.arange(n) + k) % n for k in range(1, n)])
        model = ref.fit_gap_model(arrays, members)
        long_rows, short_rows = range(0, 15), range(15, 30)
        real = mean_pair_correlation(arrays[0], long_rows, short_rows)
        self.assertGreater(real, 0.3)
        got = {"unit": [], "rank": []}
        copy = [np.empty_like(a) for a in arrays]
        for mode in got:
            for k in range(3):
                ref.n2_copy(arrays, model, [71, 2, k, 7], copy, rescale=mode)
                got[mode].append(mean_pair_correlation(copy[0], long_rows, short_rows))
                if mode == "rank":
                    for c in range(3):
                        self.assert_same_values(copy[c], arrays[c])
        self.assertAlmostEqual(float(np.mean(got["unit"])), real, delta=0.06)
        self.assertAlmostEqual(float(np.mean(got["rank"])), real, delta=0.06)
        # seeded: the same copy again, another copy with another seed, the same with other block sizes
        again = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, model, [71, 2, 2, 7], again, rescale="rank", rows=7, cols=100,
                    scratch=np.empty_like(arrays[0]))
        valid = np.isfinite(arrays[0])
        self.assert_same_values(again[0], arrays[0])
        self.assertGreater(float(np.mean(again[0][valid] == copy[0][valid])), 0.99)
        ref.n2_copy(arrays, model, [71, 2, 2, 7], again, rescale="rank")
        for c in range(3):
            np.testing.assert_array_equal(again[c], copy[c])
        ref.n2_copy(arrays, model, [71, 2, 3, 7], again, rescale="rank")
        self.assertFalse(np.array_equal(again[0][0], copy[0][0]))
        # no rounds: the plain surrogate of the zero-filled field, by rank
        ref.n2_copy(arrays, None, [71, 2, 2, 7], again, rounds=0, rescale="rank")
        np.testing.assert_array_equal(again[1], ref.fourier_surrogate(arrays[1], ref.draw_phases(n_t, [71, 2, 2, 7]),
                                                                      "rank"))


if __name__ == "__main__":
    unittest.main()
