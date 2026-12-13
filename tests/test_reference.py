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


class TestGapMembers(unittest.TestCase):
    """Predictor sites of the gap model (decision D020)."""

    def test_regional_is_unchanged(self):
        rng = np.random.default_rng(3)
        xyz = ns.unit_vectors(rng.uniform(30, 40, 50), rng.uniform(-120, -110, 50))
        regional = ns.neighbourhood_members(xyz, 300.0, 12)
        np.testing.assert_array_equal(ref.gap_members(xyz, regional), regional)
        np.testing.assert_array_equal(ref.gap_members(xyz, regional, "regional"), regional)
        with self.assertRaises(ValueError):
            ref.gap_members(xyz, regional, "all")

    def test_radius_against_brute_force(self):
        self.assertEqual((ref.GAP_RADIUS_KM, ref.GAP_MAX_MEMBERS), (300.0, 60))
        rng = np.random.default_rng(4)
        n = 400                                                     # dense part and sparse outliers
        lat = np.r_[rng.uniform(34, 37, 300), rng.uniform(20, 60, 100)]
        lon = np.r_[rng.uniform(-119, -116, 300), rng.uniform(-150, -60, 100)]
        xyz = ns.unit_vectors(lat, lon)
        regional = ns.neighbourhood_members(xyz, 300.0, 12)
        got = ref.gap_members(xyz, regional, "radius")
        self.assertEqual(got.shape, (n, 60))
        dist = 6371.0 * np.arccos(np.clip(xyz @ xyz.T, -1, 1))     # great-circle distance, km
        full, short = 0, 0
        for i in range(n):
            row = got[i]
            self.assertEqual(row[0], i)
            others = row[1:][row[1:] >= 0]
            self.assertTrue(np.all(row[1 + len(others):] == -1))   # padding only at the end
            within = np.flatnonzero((dist[i] <= 300.0) & (np.arange(n) != i))
            self.assertEqual(len(others), min(len(within), 59))
            self.assertTrue(set(others) <= set(within))
            self.assertTrue(np.all(np.diff(dist[i, others]) >= -1e-6))   # nearest first
            if len(within) > 59:                                    # the nearest 59 are taken
                full += 1
                self.assertLessEqual(dist[i, others].max(), np.sort(dist[i, within])[59] + 1e-6)
            else:
                short += 1
            # the regional members are the first of these
            reg = regional[i][regional[i] >= 0]
            np.testing.assert_array_equal(row[:len(reg)], reg)
        self.assertGreater(full, 100)
        self.assertGreater(short, 20)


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

    def test_equal_values_on_a_long_row_keep_the_order_of_time(self):
        # many equal values of y on a row long enough that an unstable sort would reorder them
        n_t = 5000
        y = np.tile(np.array([2.0, 1.0, 1.0, 1.0, 3.0]), n_t // 5)[None, :]
        reference = np.random.default_rng(60).standard_normal((1, n_t)).astype(np.float32)
        got = ref.values_by_rank(y, reference)[0]
        values = np.sort(reference[0])
        ones = np.flatnonzero(y[0] == 1.0)
        np.testing.assert_array_equal(got[ones], values[:len(ones)])            # in the order of time
        np.testing.assert_array_equal(got[y[0] == 2.0], values[len(ones):len(ones) + n_t // 5])
        np.testing.assert_array_equal(got[y[0] == 3.0], values[len(ones) + n_t // 5:])

    def test_rows_with_other_gaps_are_refused(self):
        y = np.array([[1.0, np.nan, 2.0], [1.0, 2.0, 3.0]])
        reference = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "same number of valid values"):
            ref.values_by_rank(y, reference)
        with self.assertRaisesRegex(ValueError, "same number of valid values"):
            ref.values_by_rank(reference, y)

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
        self.assertEqual(ref.RESCALE_MODES, ("unit", "original", "rank", "split", "split_censor",
                                             "split_residual"))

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


def with_excess(arrays, seed, rate=0.01):
    """The arrays with large values put in: at about `rate` of the cells of every component a
    value of 3.5 to 13 with a random sign is added, and short runs of them at a few sites; clipped
    at the z limit again. NaN stays NaN."""
    rng = np.random.default_rng(seed)
    out = []
    for a in arrays:
        a = a.copy()
        hit = rng.random(a.shape) < rate
        a[hit] += (rng.uniform(3.5, 13.0, a.shape) * rng.choice([-1.0, 1.0], a.shape))[hit].astype(np.float32)
        for row in range(0, a.shape[0], 5):
            t0 = int(rng.integers(0, a.shape[1] - 12))
            a[row, t0:t0 + 12] += np.float32(6.0)
        out.append(np.clip(a, -ns.Z_CLIP, ns.Z_CLIP).astype(np.float32))
    return out


def ring_move(row, steps, limit):
    """The values of one row beyond the limit moved whole by `steps` places within its valid
    times, written out plainly: NaN except at the times the values land on."""
    out = np.full(row.shape, np.nan, dtype=np.float32)
    valid = np.flatnonzero(~np.isnan(row))
    if len(valid):
        values = row[valid]
        out[valid] = np.roll(np.where(np.abs(values) > limit, values, np.nan), steps)
    return out


def landed_values(z, moves):
    """`ref.moved_large` and the mask of the times on which a value lands."""
    m = ref.moved_large(z, moves)
    return m, ~np.isnan(m)


def large_part(a, limit=None):
    """The values of every row beyond the limit, sorted, NaN after them (to compare rows)."""
    limit = ref.SPLIT_LIMIT if limit is None else limit
    return np.sort(np.where(np.abs(a) > limit, a, np.nan), axis=1)


class TestSplitCopies(unittest.TestCase):
    """The split forms: values beyond the limit move whole per site; the bulk goes through the phases."""

    def test_constants(self):
        self.assertEqual(ref.COPY_CLIP, ns.Z_CLIP)
        self.assertEqual(ref.SPLIT_LIMIT, 3.0)
        self.assertLess(ref.SPLIT_LIMIT, ref.COPY_CLIP)
        self.assertEqual(ref.SPLIT_FORMS, ("split", "split_censor", "split_residual"))
        self.assertEqual(ref.WHOLE_FORMS, ("split", "split_censor"))
        self.assertEqual(ref.N2_ONLY_FORMS, ("split_censor", "split_residual"))
        self.assertEqual(ref.SPLIT_MOVE, "whole")
        self.assertEqual(ref.SPLIT_MOVES, {"split": "whole", "split_censor": "whole", "split_residual": "residual"})
        self.assertEqual(ref.gap_model_settings("split_residual"), {"limit": 3.0, "censor": True, "residual": True})
        self.assertEqual(ref.gap_model_settings("split"), {"limit": 3.0, "censor": False})
        self.assertEqual(ref.gap_model_settings("split_censor"), {"limit": 3.0, "censor": True})
        for mode in ("unit", "original", "rank", None):
            self.assertEqual(ref.gap_model_settings(mode), {"limit": None, "censor": False})

    def test_move_steps(self):
        np.testing.assert_array_equal(ref.move_steps([0.0, 0.24, 0.25, 0.5, 0.999999], 5), [1, 1, 2, 3, 4])
        np.testing.assert_array_equal(ref.move_steps([0.0, 0.7, 0.999999], [0, 1, 2]), [0, 0, 1])
        # uniform over 1 .. count - 1: never the identity, never a full turn
        steps = ref.move_steps(ref.draw_moves(60000, 81), 7)
        np.testing.assert_array_equal(np.unique(steps), np.arange(1, 7))
        np.testing.assert_allclose(np.bincount(steps)[1:] / 60000.0, 1.0 / 6.0, atol=0.006)
        # the number of a site depends on the seed and the index only
        np.testing.assert_array_equal(ref.draw_moves(10, [3, 7, 2, 0, 14]), ref.draw_moves(40, [3, 7, 2, 0, 14])[:10])
        self.assertFalse(np.array_equal(ref.draw_moves(10, [3, 7, 2, 0, 14]), ref.draw_moves(10, [3, 7, 2, 1, 14])))

    def test_moved_large_by_hand(self):
        nan = np.nan
        z = np.array([[4.0, nan, 1.0, -5.0, 0.0, nan, 2.0],       # five valid times: a ring of five
                      [4.0, nan, 1.0, -5.0, 0.0, nan, 2.0],
                      [nan, nan, nan, 8.0, nan, nan, nan],        # a single value stays where it is
                      [nan, nan, nan, nan, nan, nan, nan],
                      [3.0, -3.0, 2.5, nan, 0.0, 1.0, -1.0],      # nothing beyond the limit (3 is not)
                      [nan, 7.0, nan, nan, nan, -3.5, nan]],      # two values: they change places
                     dtype=np.float32)
        moves = np.array([0.3, 0.9, 0.5, 0.5, 0.5, 0.0])          # steps 2, 4, 0, 0, ., 1
        got = ref.moved_large(z, moves)
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_array_equal(got, np.array([[nan, nan, nan, 4.0, nan, nan, -5.0],
                                                     [nan, nan, -5.0, nan, nan, nan, 4.0],
                                                     [nan, nan, nan, 8.0, nan, nan, nan],
                                                     [nan, nan, nan, nan, nan, nan, nan],
                                                     [nan, nan, nan, nan, nan, nan, nan],
                                                     [nan, -3.5, nan, nan, nan, 7.0, nan]], dtype=np.float32))
        np.testing.assert_array_equal(ref.moved_large(z[:1], moves[:1], limit=4.5),
                                      np.array([[nan, nan, nan, nan, nan, nan, -5.0]], dtype=np.float32))

    def test_large_values_are_kept_per_row_and_moved_around_the_ring(self):
        n, n_t = 24, 1001
        arrays = with_gaps(with_excess(heavy_field(82, n, n_t), 83), 84)
        moves = ref.draw_moves(n, [82, 7, 2, 0, 7])
        for c in range(3):
            z = arrays[c]
            got = ref.moved_large(z, moves)
            self.assertTrue((np.isnan(got) | np.isfinite(z)).all())          # lands on valid times only
            large = np.abs(np.nan_to_num(z)) > ref.SPLIT_LIMIT
            self.assertGreater(int(large.sum()), 150)
            # every row keeps its values beyond the limit: their number and each value
            np.testing.assert_array_equal(np.isfinite(got).sum(axis=1), large.sum(axis=1))
            np.testing.assert_array_equal(np.sort(got, axis=1), large_part(z))
            # the move is a rotation of the ring of valid times: the order in time is kept
            steps = ref.move_steps(moves, np.isfinite(z).sum(axis=1))
            for i in range(n):
                np.testing.assert_array_equal(got[i], ring_move(z[i], int(steps[i]), ref.SPLIT_LIMIT))
                v = np.flatnonzero(np.isfinite(z[i]))
                if large[i].any():
                    back = np.roll(got[i][v], -int(steps[i]))
                    np.testing.assert_array_equal(back[np.isfinite(back)], z[i][v][np.abs(z[i][v]) > ref.SPLIT_LIMIT])
            # hardly any value lands where a large value was
            moved = np.isfinite(got)
            self.assertLess(int((moved & large).sum()), 0.1 * int(moved.sum()))
            # a block of rows gives the rows of the whole
            np.testing.assert_array_equal(ref.moved_large(z[5:11], moves[5:11]), got[5:11])

    def test_components_of_a_site_move_together(self):
        n, n_t = 12, 800
        arrays = with_gaps(heavy_field(85, n, n_t, df=0), 86)
        rng = np.random.default_rng(87)
        marks = rng.random((n, n_t)) < 0.02                       # large values at the same times in E, N and U
        for c, a in enumerate(arrays):
            a[~marks & (np.abs(a) > ref.SPLIT_LIMIT)] = np.float32(1.0)
            a[marks & np.isfinite(a)] = np.float32(5.0 + c)
        moves = ref.draw_moves(n, [85, 7, 2, 0, 7])
        landed = [ref.moved_large(a, moves) for a in arrays]
        self.assertGreater(int(np.isfinite(landed[0]).sum()), 80)
        for c in (1, 2):
            np.testing.assert_array_equal(np.isfinite(landed[c]), np.isfinite(landed[0]))   # the same times
            np.testing.assert_array_equal(landed[c][np.isfinite(landed[c])], np.float32(5.0 + c))
        # ... and every site by its own amount
        steps = ref.move_steps(moves, np.isfinite(arrays[0]).sum(axis=1))
        self.assertGreater(len(set(steps.tolist())), n // 2)
        # in the copies of both forms the three components carry the values at the same times
        for form in ref.WHOLE_FORMS:
            out = [np.empty_like(a) for a in arrays]
            bulk = ref.bulk_arrays(arrays, censor=form == "split_censor")
            ref.surrogate_arrays(bulk, ref.draw_phases(n_t, [85, 2, 0, 7]), out, form, like=arrays, moves=moves)
            for c in range(3):
                np.testing.assert_array_equal(out[c] == np.float32(5.0 + c), np.isfinite(landed[0]))
        # components with other gaps: each keeps its own values exactly
        other = [a.copy() for a in arrays]
        other[2][:, ::7] = np.nan
        for c in range(3):
            got = ref.moved_large(other[c], ref.draw_moves(n, 5))
            np.testing.assert_array_equal(np.sort(got, axis=1), large_part(other[c]))

    def test_copy_of_the_split_form(self):
        n, n_t = 24, 1001
        full = with_excess(heavy_field(88, n, n_t), 89)
        arrays = with_gaps(full, 90)
        f = ref.draw_phases(n_t, [5, 2, 0, 7])
        rows = np.exp(2j * np.pi * np.random.default_rng(91).random((n, n_t // 2 + 1)))
        rows[:, 0] = 1.0
        moves = ref.draw_moves(n, [5, 7, 2, 0, 7])
        for c in range(3):
            z = arrays[c]
            bulk = np.clip(z, -ref.SPLIT_LIMIT, ref.SPLIT_LIMIT)
            landed, put = landed_values(z, moves)
            for factors in (f, rows):
                y = ref.fourier_surrogate(z, factors, "split", moves=moves)
                self.assertEqual(y.dtype, np.float32)
                np.testing.assert_array_equal(np.isnan(y), np.isnan(z))
                self.assertTrue(np.isnan(y[2]).all())
                # the bulk goes the path of the first form and is not touched elsewhere
                first = ref.fourier_surrogate(bulk, factors, "unit")
                np.testing.assert_array_equal(y[~put], np.clip(first[~put], -ns.Z_CLIP, ns.Z_CLIP))
                # where a value lands, the copy is that value, exactly
                np.testing.assert_array_equal(y[put], landed[put])
                np.testing.assert_array_equal(np.sort(np.where(put, y, np.nan), axis=1), large_part(z))
                self.assertLessEqual(float(np.nanmax(np.abs(y))), ns.Z_CLIP)
            # the gaps and the moved values come from `like` when a completed field is transformed
            y = ref.fourier_surrogate(np.clip(full[c], -ref.SPLIT_LIMIT, ref.SPLIT_LIMIT), f, "split", like=z,
                                      moves=moves)
            first = ref.fourier_surrogate(np.clip(full[c], -ref.SPLIT_LIMIT, ref.SPLIT_LIMIT), f, "unit", like=z)
            np.testing.assert_array_equal(y, np.clip(np.where(put, landed, first), -ns.Z_CLIP, ns.Z_CLIP))
            # values beyond the limit in the transformed field do not enter: it is clipped first
            np.testing.assert_array_equal(ref.fourier_surrogate(full[c], f, "split", like=z, moves=moves), y)
        np.testing.assert_array_equal(ref.fourier_surrogate(arrays[0].astype(np.float64), f, "split", moves=moves),
                                      ref.fourier_surrogate(arrays[0], f, "split", moves=moves))
        with self.assertRaisesRegex(ValueError, "one move per row"):
            ref.fourier_surrogate(arrays[0], f, "split")
        with self.assertRaisesRegex(ValueError, "needs `like`"):
            ref.fourier_surrogate(arrays[0], f, "split_censor", moves=moves)
        with self.assertRaisesRegex(ValueError, "rescale must be"):
            ref.fourier_surrogate(arrays[0], f, "other")

    def test_bulk_arrays(self):
        nan = np.nan
        a = np.array([[4.0, nan, -3.0, 3.5, -8.0, 2.0]], dtype=np.float32)
        np.testing.assert_array_equal(ref.BulkArray(a)[:, :], [[3.0, nan, -3.0, 3.0, -3.0, 2.0]])
        np.testing.assert_array_equal(ref.BulkArray(a, censor=True)[:, :], [[nan, nan, -3.0, nan, nan, 2.0]])
        np.testing.assert_array_equal(ref.BulkArray(a, censor=True)[0, 2:4], [-3.0, nan])
        self.assertEqual(ref.BulkArray(a).shape, (1, 6))
        self.assertEqual(ref.BulkArray(a)[:, :].dtype, np.float32)

    def test_short_records_keep_their_values(self):
        n_t = 300
        z = np.full((4, n_t), np.nan, dtype=np.float32)
        z[0, [10, 150, 290]] = [8.0, 0.5, -1.0]                   # three values, one beyond the limit
        z[1, 100:104] = [0.0, 6.0, 7.0, 1.0]                      # four values, a run of two
        z[2, 7] = -8.0
        z[3] = np.random.default_rng(92).standard_normal(n_t)
        for seed in range(6):
            moves = ref.draw_moves(4, seed)
            y = ref.fourier_surrogate(z, ref.draw_phases(n_t, seed + 1), "split", moves=moves)
            np.testing.assert_array_equal(np.isnan(y), np.isnan(z))
            landed = ref.moved_large(z, moves)
            self.assertEqual(int(np.isfinite(landed[0]).sum()), 1)
            self.assertTrue(np.isnan(landed[0, 10]))              # it never stays where it was
            self.assertEqual(float(np.nanmax(landed[0])), 8.0)
            self.assertIn(8.0, y[0].tolist())
            run = tuple(np.flatnonzero(np.isfinite(landed[1, 100:104])).tolist())
            self.assertIn(run, ((0, 1), (1, 2), (2, 3), (0, 3)))  # the run stays a run on the ring
            self.assertEqual(landed[1, 100:104][list(run)].tolist(), [7.0, 6.0] if run == (0, 3) else [6.0, 7.0])
            self.assertEqual(landed[2, 7], -8.0)
            self.assertEqual(y[2, 7], -8.0)

    def test_arrays_in_blocks_and_seeds(self):
        n, n_t = 24, 1001
        arrays = with_gaps(with_excess(heavy_field(93, n, n_t), 94), 95)
        f = ref.draw_phases(n_t, [5, 2, 0, 7])
        moves = ref.draw_moves(n, [5, 7, 2, 0, 7])
        other = ref.draw_moves(n, [5, 7, 2, 1, 7])
        for form in ref.WHOLE_FORMS:
            bulk = ref.bulk_arrays(arrays, censor=form == "split_censor")
            out = [np.empty_like(a) for a in arrays]
            ref.surrogate_arrays(bulk, f, out, form, like=arrays, moves=moves)
            again = [np.empty_like(a) for a in arrays]
            ref.surrogate_arrays(bulk, f, again, form, rows=5, like=arrays, moves=moves)
            for c in range(3):
                np.testing.assert_array_equal(again[c], out[c])
                np.testing.assert_array_equal(out[c], ref.fourier_surrogate(bulk[c][:, :], f, form, like=arrays[c],
                                                                            moves=moves))
            # other moves change the copy only where values land
            ref.surrogate_arrays(bulk, f, again, form, like=arrays, moves=other)
            for c in range(3):
                touched = np.isfinite(ref.moved_large(arrays[c], moves)) | \
                    np.isfinite(ref.moved_large(arrays[c], other))
                self.assertFalse(np.array_equal(again[c], out[c], equal_nan=True))
                np.testing.assert_array_equal(again[c][~touched], out[c][~touched])
        # the moves are not used by the other forms
        unit = [np.empty_like(a) for a in arrays]
        ref.surrogate_arrays(arrays, f, unit, "unit")
        again = [np.empty_like(a) for a in arrays]
        ref.surrogate_arrays(arrays, f, again, "unit", moves=moves)
        for c in range(3):
            np.testing.assert_array_equal(again[c], unit[c])

    def test_n1_copy(self):
        n, n_t = 24, 1001
        arrays = with_gaps(with_excess(heavy_field(96, n, n_t), 97), 98)
        out = [np.empty_like(a) for a in arrays]
        ref.site_phase_arrays(arrays, [5, 1, 0, 7], out, "split", move_seed=[5, 7, 1, 0, 7])
        first = [np.empty_like(a) for a in arrays]
        ref.site_phase_arrays([np.clip(a, -ref.SPLIT_LIMIT, ref.SPLIT_LIMIT) for a in arrays], [5, 1, 0, 7], first,
                              "unit")
        moves = ref.draw_moves(n, [5, 7, 1, 0, 7])
        for c in range(3):
            landed, put = landed_values(arrays[c], moves)
            np.testing.assert_array_equal(out[c], np.clip(np.where(put, landed, first[c]), -ns.Z_CLIP, ns.Z_CLIP))
            np.testing.assert_array_equal(np.sort(np.where(put, out[c], np.nan), axis=1), large_part(arrays[c]))
        # relations between sites are removed
        rows = [0, 4, 5, 6, 7, 8, 9, 10]
        self.assertGreater(mean_pair_correlation(arrays[2], rows, rows), 0.2)
        self.assertLess(abs(mean_pair_correlation(out[2], rows, rows)), 0.05)
        # seeded, and independent of the block size; another seed of the moves moves the large values only
        again = [np.empty_like(a) for a in arrays]
        ref.site_phase_arrays(arrays, [5, 1, 0, 7], again, "split", rows=5, move_seed=[5, 7, 1, 0, 7])
        for c in range(3):
            np.testing.assert_array_equal(again[c], out[c])
        ref.site_phase_arrays(arrays, [5, 1, 0, 7], again, "split", move_seed=[5, 7, 1, 1, 7])
        self.assertFalse(np.array_equal(again[0], out[0], equal_nan=True))
        self.assertGreater(float(np.mean((again[0] == out[0]) | np.isnan(out[0]))), 0.95)
        with self.assertRaisesRegex(ValueError, "move_seed"):
            ref.site_phase_arrays(arrays, [5, 1, 0, 7], again, "split")
        with self.assertRaisesRegex(ValueError, "'split' only"):
            ref.site_phase_arrays(arrays, [5, 1, 0, 7], again, "split_censor", move_seed=[5, 7, 1, 0, 7])
        # with `like`: the copy of a complete field with the gaps and the large values of the field with gaps
        full = heavy_field(96, n, n_t)
        ref.site_phase_arrays(full, [5, 1, 0, 7], again, "split", like=arrays, move_seed=[5, 7, 1, 0, 7])
        ref.site_phase_arrays([np.clip(a, -ref.SPLIT_LIMIT, ref.SPLIT_LIMIT) for a in full], [5, 1, 0, 7], first,
                              "unit", like=arrays)
        for c in range(3):
            landed, put = landed_values(arrays[c], moves)
            np.testing.assert_array_equal(again[c], np.clip(np.where(put, landed, first[c]), -ns.Z_CLIP, ns.Z_CLIP))

    def gappy_field(self):
        # as for the rank form: 15 sites cover the whole grid, 15 only the last fifth
        n, n_t = 30, 3000
        arrays = with_excess(heavy_field(99, n, n_t), 100)
        rng = np.random.default_rng(101)
        for a in arrays:
            a[15:, :2400] = np.nan
            a[rng.random(a.shape) < 0.05] = np.nan
        members = np.column_stack([np.arange(n)] + [(np.arange(n) + k) % n for k in range(1, n)])
        return arrays, members

    def test_n2_copy_split(self):
        arrays, members = self.gappy_field()
        n, n_t = arrays[0].shape
        bulk = [np.clip(a, -ref.SPLIT_LIMIT, ref.SPLIT_LIMIT) for a in arrays]
        model = ref.fit_gap_model(arrays, members, **ref.gap_model_settings("split"))
        self.assertEqual((model.limit, model.censor), (ref.SPLIT_LIMIT, False))
        plain = ref.fit_gap_model(bulk, members)                  # the model of the bulk, fitted plainly
        self.assertEqual((plain.limit, plain.censor), (None, False))
        np.testing.assert_array_equal(model.beta, plain.beta)
        np.testing.assert_array_equal(model.rms, plain.rms)
        self.assertFalse(np.array_equal(model.beta, ref.fit_gap_model(arrays, members).beta))
        seed, move_seed = [99, 2, 1, 7], [99, 7, 2, 1, 7]
        copy = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, model, seed, copy, rescale="split", move_seed=move_seed)
        # the bulk goes the way of the first form: the clipped field is completed and transformed
        # with the common phases at unit spread; the values filled into the gaps are clipped to the
        # limit as well, so that the bulk is within the limit everywhere
        completed = [np.empty_like(a) for a in arrays]
        ref.complete_arrays(bulk, plain, seed, completed)
        self.assertGreater(float(np.abs(completed[0]).max()), ref.SPLIT_LIMIT)
        first = [ref.fourier_surrogate(np.clip(completed[c], -ref.SPLIT_LIMIT, ref.SPLIT_LIMIT),
                                       ref.draw_phases(n_t, seed), "unit", like=arrays[c]) for c in range(3)]
        moves = ref.draw_moves(n, move_seed)
        for c in range(3):
            self.assertEqual(copy[c].dtype, np.float32)
            np.testing.assert_array_equal(np.isnan(copy[c]), np.isnan(arrays[c]))
            landed, put = landed_values(arrays[c], moves)
            np.testing.assert_array_equal(np.sort(np.where(put, copy[c], np.nan), axis=1), large_part(arrays[c]))
            np.testing.assert_array_equal(copy[c], np.clip(np.where(put, landed, first[c]), -ns.Z_CLIP, ns.Z_CLIP))
        # the correlation between the two groups of sites, within the limit, is that of the bulk
        long_rows, short_rows = range(0, 15), range(15, 30)
        real = mean_pair_correlation(bulk[0], long_rows, short_rows)
        self.assertGreater(real, 0.3)
        got = []
        again = [np.empty_like(a) for a in arrays]
        for k in range(3):
            ref.n2_copy(arrays, model, [99, 2, k, 7], again, rescale="split", move_seed=[99, 7, 2, k, 7])
            got.append(mean_pair_correlation(np.where(np.abs(again[0]) <= ref.SPLIT_LIMIT, again[0], np.nan),
                                             long_rows, short_rows))
        self.assertAlmostEqual(float(np.mean(got)), real, delta=0.06)
        # seeded: the same copy again, also with other block sizes (up to the rounding of the completion)
        ref.n2_copy(arrays, model, seed, again, rescale="split", move_seed=move_seed)
        for c in range(3):
            np.testing.assert_array_equal(again[c], copy[c])
        ref.n2_copy(arrays, model, seed, again, rescale="split", rows=7, cols=100,
                    scratch=np.empty_like(arrays[0]), move_seed=move_seed)
        np.testing.assert_allclose(again[0], copy[0], atol=2e-4)
        landed, put = landed_values(arrays[0], moves)
        np.testing.assert_array_equal(again[0][put], copy[0][put])   # the moved values exactly
        ref.n2_copy(arrays, model, [99, 2, 2, 7], again, rescale="split", move_seed=move_seed)
        self.assertFalse(np.array_equal(again[0][0], copy[0][0]))
        # no rounds: the plain split surrogate of the zero-filled field; no model needed
        ref.n2_copy(arrays, None, seed, again, rounds=0, rescale="split", move_seed=move_seed)
        np.testing.assert_array_equal(again[1], ref.fourier_surrogate(arrays[1], ref.draw_phases(n_t, seed), "split",
                                                                      moves=moves))
        # refused: no seed for the moves, a gap model that does not fit the form, a copy with
        # completion written into the field itself
        with self.assertRaisesRegex(ValueError, "move_seed"):
            ref.n2_copy(arrays, model, seed, again, rescale="split")
        censored = ref.fit_gap_model(arrays, members, **ref.gap_model_settings("split_censor"))
        for m in (ref.fit_gap_model(arrays, members), censored):
            with self.assertRaisesRegex(ValueError, "gap model does not fit"):
                ref.n2_copy(arrays, m, seed, again, rescale="split", move_seed=move_seed)
        for mode in ("unit", "original", "rank", None):
            for m in (model, censored):
                with self.assertRaisesRegex(ValueError, "gap model does not fit"):
                    ref.n2_copy(arrays, m, seed, again, rescale=mode)
        keep = [a.copy() for a in arrays]
        for mode, m in (("unit", ref.fit_gap_model(arrays, members)), ("split", model), ("split_censor", censored)):
            with self.assertRaisesRegex(ValueError, "cannot be written into the arrays of the field"):
                ref.n2_copy(arrays, m, seed, arrays, rescale=mode, move_seed=move_seed)
            with self.assertRaisesRegex(ValueError, "cannot be written into the arrays of the field"):
                ref.n2_copy(arrays, m, seed, [arrays[0][:], again[1], again[2]], rescale=mode, move_seed=move_seed)
        for c in range(3):
            np.testing.assert_array_equal(arrays[c], keep[c])     # nothing was written
        with self.assertRaisesRegex(ValueError, "censor=True needs"):
            ref.fit_gap_model(arrays, members, censor=True)

    def test_n2_copy_split_censor(self):
        arrays, members = self.gappy_field()
        n, n_t = arrays[0].shape
        large = [np.abs(np.nan_to_num(a)) > ref.SPLIT_LIMIT for a in arrays]
        censored = [np.where(lg, np.float32(np.nan), a) for a, lg in zip(arrays, large)]
        model = ref.fit_gap_model(arrays, members, **ref.gap_model_settings("split_censor"))
        self.assertEqual((model.limit, model.censor), (ref.SPLIT_LIMIT, True))
        plain = ref.fit_gap_model(censored, members)              # the large values as gaps, fitted plainly
        np.testing.assert_array_equal(model.beta, plain.beta)
        np.testing.assert_array_equal(model.rms, plain.rms)
        clipped = ref.fit_gap_model(arrays, members, **ref.gap_model_settings("split"))
        self.assertFalse(np.array_equal(model.rms, clipped.rms))
        seed, move_seed = [99, 2, 1, 7], [99, 7, 2, 1, 7]
        copy = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, model, seed, copy, rescale="split_censor", move_seed=move_seed)
        # the field with its large values missing is completed like a field with gaps, then
        # transformed as the bulk of "split"; the moved values replace the copy where they land
        completed = [np.empty_like(a) for a in arrays]
        ref.complete_arrays(censored, plain, seed, completed)
        first = [ref.fourier_surrogate(np.clip(completed[c], -ref.SPLIT_LIMIT, ref.SPLIT_LIMIT),
                                       ref.draw_phases(n_t, seed), "unit", like=arrays[c]) for c in range(3)]
        moves = ref.draw_moves(n, move_seed)
        for c in range(3):
            self.assertGreater(int(large[c].sum()), 500)
            np.testing.assert_array_equal(np.isnan(copy[c]), np.isnan(arrays[c]))
            landed, put = landed_values(arrays[c], moves)
            np.testing.assert_array_equal(np.isfinite(landed).sum(axis=1), large[c].sum(axis=1))
            np.testing.assert_array_equal(np.sort(np.where(put, copy[c], np.nan), axis=1), large_part(arrays[c]))
            np.testing.assert_array_equal(copy[c], np.clip(np.where(put, landed, first[c]), -ns.Z_CLIP, ns.Z_CLIP))
        # the bulk never sees a value beyond the limit: other large values at the same times (other
        # heights, other signs) give the same model and the same copy except where they land
        other = [np.where(lg, np.float32(-7.5) * np.sign(a), a).astype(np.float32) for a, lg in zip(arrays, large)]
        model2 = ref.fit_gap_model(other, members, **ref.gap_model_settings("split_censor"))
        np.testing.assert_array_equal(model2.beta, model.beta)
        np.testing.assert_array_equal(model2.rms, model.rms)
        copy2 = [np.empty_like(a) for a in arrays]
        ref.n2_copy(other, model2, seed, copy2, rescale="split_censor", move_seed=move_seed)
        for c in range(3):
            landed, put = landed_values(arrays[c], moves)
            np.testing.assert_array_equal(copy2[c][~put], copy[c][~put])
            np.testing.assert_array_equal(np.sort(np.where(put, copy2[c], np.nan), axis=1), large_part(other[c]))
        # ... which "split" does not do: there the clipped part stays, and its sign matters
        copy3 = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, clipped, seed, copy3, rescale="split", move_seed=move_seed)
        ref.n2_copy(other, ref.fit_gap_model(other, members, **ref.gap_model_settings("split")), seed, copy2,
                    rescale="split", move_seed=move_seed)
        landed, put = landed_values(arrays[0], moves)
        self.assertFalse(np.array_equal(copy2[0][~put], copy3[0][~put]))
        # seeded, also with other block sizes (up to the rounding of the completion)
        again = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, model, seed, again, rescale="split_censor", move_seed=move_seed)
        for c in range(3):
            np.testing.assert_array_equal(again[c], copy[c])
        ref.n2_copy(arrays, model, seed, again, rescale="split_censor", rows=7, cols=100,
                    scratch=np.empty_like(arrays[0]), move_seed=move_seed)
        np.testing.assert_allclose(again[0], copy[0], atol=2e-4)
        np.testing.assert_array_equal(again[0][put], copy[0][put])
        # no rounds: the large values are treated like the gaps (set to zero before the transform)
        ref.n2_copy(arrays, None, seed, again, rounds=0, rescale="split_censor", move_seed=move_seed)
        bulk1 = ref.fourier_surrogate(censored[1], ref.draw_phases(n_t, seed), "unit", like=arrays[1])
        landed, put = landed_values(arrays[1], moves)
        np.testing.assert_array_equal(again[1], np.clip(np.where(put, landed, bulk1), -ns.Z_CLIP, ns.Z_CLIP))
        # refused: a model of another bulk
        for m in (clipped, ref.fit_gap_model(arrays, members)):
            with self.assertRaisesRegex(ValueError, "gap model does not fit"):
                ref.n2_copy(arrays, m, seed, again, rescale="split_censor", move_seed=move_seed)
        # the correlation between the two groups of sites, within the limit, is kept
        long_rows, short_rows = range(0, 15), range(15, 30)
        real = mean_pair_correlation(censored[0], long_rows, short_rows)
        got = []
        for k in range(3):
            ref.n2_copy(arrays, model, [99, 2, k, 7], again, rescale="split_censor", move_seed=[99, 7, 2, k, 7])
            got.append(mean_pair_correlation(np.where(np.abs(again[0]) <= ref.SPLIT_LIMIT, again[0], np.nan),
                                             long_rows, short_rows))
        self.assertAlmostEqual(float(np.mean(got)), real, delta=0.06)

    def test_level_under_gaussian_noise(self):
        # Gaussian fields have next to nothing beyond the limit: the copies of both split forms
        # keep the spread and about the pair correlations; "split" is the unit copy up to a few values
        n, n_t = 40, 4096
        arrays = heavy_field(102, n, n_t, df=0)
        f = ref.draw_phases(n_t, [102, 2, 0, 7])
        unit = [np.empty_like(a) for a in arrays]
        ref.surrogate_arrays(arrays, f, unit, "unit")
        moves = ref.draw_moves(n, [102, 7, 2, 0, 7])
        for form in ref.WHOLE_FORMS:
            split = [np.empty_like(a) for a in arrays]
            ref.surrogate_arrays(ref.bulk_arrays(arrays, censor=form == "split_censor"), f, split, form,
                                 like=arrays, moves=moves)
            for c in range(3):
                if form == "split":
                    # clipping changes the few large values by little; with "split_censor" (here
                    # without completion, so the large values are set to zero) the change spreads
                    # over all times like that of any gap
                    self.assertLess(float(np.mean(np.abs(split[c] - unit[c]))), 0.04)
                    self.assertLess(float(np.mean(np.abs(split[c] - unit[c]) > 0.25)), 0.01)
                beyond = [float(np.mean(np.abs(a[c]) > ref.SPLIT_LIMIT)) for a in (arrays, unit, split)]
                # the moved values plus the few values of the bulk copy beyond the limit
                self.assertAlmostEqual(beyond[2], beyond[0] + beyond[1], delta=0.3 * beyond[1])
                np.testing.assert_allclose(ref.robust_sd_rows(split[c]), 1.0, atol=0.015)
                # pair correlations: slightly lower, because the moved values (about 3 % of the
                # variance) no longer meet at the same times (with "split_censor" without completion
                # also because the large values are set to zero in the bulk)
                diffs = [correlation(split[c][i], split[c][j]) - correlation(arrays[c][i], arrays[c][j])
                         for i in range(0, n, 7) for j in range(i + 1, n, 9)]
                self.assertLess(max(np.abs(diffs)), 0.05)
                self.assertLess(float(np.mean(diffs)), 0.0)
                self.assertGreater(float(np.mean(diffs)), -0.045)

    def test_large_values_of_different_sites_are_not_kept_together(self):
        # an event: the same large values at the same times at every site. In the copy every site
        # carries it at another time
        n, n_t = 30, 2000
        arrays = [np.clip(a, -2.9, 2.9) for a in heavy_field(103, n, n_t, df=0, rho=0.0)]
        for a in arrays:
            a[:, 700:720] = np.float32(7.0)
        moves = ref.draw_moves(n, [103, 7, 2, 0, 7])
        f = ref.draw_phases(n_t, [103, 2, 0, 7])
        landed = ref.moved_large(arrays[0], moves)
        np.testing.assert_array_equal(np.isfinite(landed).sum(axis=1), 20)
        starts = np.argmax(np.isfinite(landed), axis=1)
        self.assertGreater(len(set(starts.tolist())), n - 3)      # nearly every site at its own time
        self.assertLessEqual(int(np.isfinite(landed).sum(axis=0).max()), 4)
        # the field has a correlation near 0.33 from the event. In "split" the sites still share
        # the clipped part of the event (20 values of 3 in 2000, a correlation near 0.06 in the
        # copy), which goes through the common phases with the bulk; in "split_censor" (here
        # without completion: set to zero) nothing of it is left
        self.assertGreater(mean_pair_correlation(arrays[0], range(0, 15), range(15, 30)), 0.25)
        corr = {}
        for form in ref.WHOLE_FORMS:
            y = ref.fourier_surrogate(ref.BulkArray(arrays[0], censor=form == "split_censor")[:, :], f, form,
                                      like=arrays[0], moves=moves)
            corr[form] = mean_pair_correlation(y, range(0, 15), range(15, 30))
        self.assertLess(corr["split"], 0.13)
        self.assertGreater(corr["split"], 0.03)
        self.assertLess(abs(corr["split_censor"]), 0.03)


def plain_neighbour_mean(matrix, z):
    """Mean over the valid neighbours of every site and time (0 where there is none), and their number."""
    v = np.isfinite(z)
    count = matrix @ v.astype(np.float64)
    return (matrix @ np.where(v, z, 0.0).astype(np.float64)) / np.maximum(count, 1), count


def plain_regression(matrix, z, min_values=30):
    """beta of every site on the mean of its valid neighbours (the rule of `fit_gap_model`)."""
    m, count = plain_neighbour_mean(matrix, z)
    v = np.isfinite(z)
    m = np.where(v, m, 0.0)
    sxm, smm = (np.where(v, z, 0.0) * m).sum(axis=1), (m * m).sum(axis=1)
    ok = ((v & (count > 0.5)).sum(axis=1) >= min_values) & (smm > 0)
    return np.where(ok, sxm / np.where(ok, smm, 1.0), 0.0)


def plain_landing(valid, flags, moves):
    """For every flagged cell (row, col) the column it lands on: `move_steps` places on, around
    the ring of the row's valid times. Returns the list of (row, col, landing col)."""
    out = []
    for i in range(valid.shape[0]):
        times = np.flatnonzero(valid[i])
        if len(times) == 0:
            continue
        step = int(ref.move_steps(moves[i:i + 1], np.array([len(times)]))[0])
        place = {int(t): k for k, t in enumerate(times)}
        for t in np.flatnonzero(flags[i]):
            out.append((i, int(t), int(times[(place[int(t)] + step) % len(times)])))
    return out


class TestResidualSplit(unittest.TestCase):
    """The form "split_residual": what the neighbours do not explain moves, where it is large."""

    @classmethod
    def setUpClass(cls):
        n, n_t = 24, 3000
        arrays = heavy_field(310, n, n_t, df=3.0, rho=0.6)
        rng = np.random.default_rng(311)
        for a in arrays:
            a[rng.random(a.shape) < 0.05] = np.nan
            a[12:, :1200] = np.nan                                # half of the sites start late
            a[5, 40] = np.float32(ns.Z_CLIP)                      # two values at the clip limit
            a[7, 2000] = np.float32(-ns.Z_CLIP)
        arrays[0][3] = np.nan                                     # a site without values in one component
        missing = np.isnan(arrays[0][6]) | np.isnan(arrays[1][6]) | np.isnan(arrays[2][6])
        for a in arrays:
            a[6, missing] = np.nan                                # a site with the same valid times in all three
        members = np.column_stack([np.arange(n)] + [(np.arange(n) + k) % n for k in (1, 2, 3, n - 3, n - 2, n - 1)])
        members[20, 1:] = -1                                      # a site without neighbours
        cls.arrays, cls.members, cls.n, cls.n_t = arrays, members, n, n_t
        cls.matrix = ref.neighbour_matrix(members).toarray().astype(np.float64)
        cls.model = ref.fit_gap_model(arrays, members, **ref.gap_model_settings("split_residual"))
        cls.seed, cls.move_seed = [310, 2, 1, 7], [310, 7, 2, 1, 7]
        cls.copy = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, cls.model, cls.seed, cls.copy, rescale="split_residual", move_seed=cls.move_seed)

    def test_what_is_moved_against_a_plain_computation(self):
        model, split = self.model, self.model.residual
        self.assertEqual((model.limit, model.censor, split.limit), (ref.SPLIT_LIMIT, True, ref.SPLIT_LIMIT))
        for c, z in enumerate(self.arrays):
            z = z.astype(np.float64)
            censored = np.where(np.abs(z) > ref.SPLIT_LIMIT, np.nan, z)
            beta0 = plain_regression(self.matrix, censored)
            e0 = z - beta0[:, None] * plain_neighbour_mean(self.matrix, censored)[0]
            sd = ref.robust_sd_rows(e0)
            sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
            flags = np.abs(e0) > ref.SPLIT_LIMIT * sd[:, None]
            np.testing.assert_array_equal(split.flags[c].toarray(), flags)
            np.testing.assert_allclose(split.spread[c], sd, rtol=1e-5)
            self.assertGreater(int(flags.sum()), 300)
            rows, cols = np.nonzero(flags)                          # ordered by site, then time
            np.testing.assert_array_equal(split.rows[c], rows)
            np.testing.assert_array_equal(split.cols[c], cols)
            np.testing.assert_array_equal(split.values[c], self.arrays[c][rows, cols])
            bulk = np.where(flags, np.nan, z)
            beta = plain_regression(self.matrix, bulk)
            np.testing.assert_allclose(model.beta[c], beta, rtol=2e-5, atol=1e-6)
            e = z - beta[:, None] * plain_neighbour_mean(self.matrix, bulk)[0]
            np.testing.assert_allclose(split.residual[c], e[rows, cols], rtol=2e-4, atol=2e-5)
            np.testing.assert_allclose(model.rms[c], np.sqrt(np.nansum(bulk ** 2, axis=1)
                                                             / np.maximum(np.isfinite(bulk).sum(axis=1), 1)), rtol=1e-5)
            # the bulk as the module reads it: the field with the moved values missing
            got = split.bulk(self.arrays)[c]
            np.testing.assert_array_equal(got[:, 100:900], np.where(flags, np.nan, self.arrays[c])[:, 100:900])
            np.testing.assert_array_equal(got[3:11], np.where(flags, np.nan, self.arrays[c])[3:11])
            with self.assertRaises(IndexError):
                got[3, 4]
        # the site without neighbours: its own values decide (the rule of "split_censor", in units of
        # its own spread); the site without values has nothing to move
        self.assertEqual(float(model.beta[1][20]), 0.0)
        z = self.arrays[1][20].astype(np.float64)
        np.testing.assert_array_equal(split.flags[1].toarray()[20], np.abs(z) > 3.0 * ref.robust_sd_rows(z[None])[0])
        self.assertEqual(int(split.flags[0].toarray()[3].sum()), 0)
        # a large value that the neighbours explain stays in the bulk; one they do not explain moves
        # although it is within the limit
        flags, z = split.flags[2].toarray(), self.arrays[2]
        self.assertGreater(int((~flags & (np.abs(z) > ref.SPLIT_LIMIT)).sum()), 20)
        self.assertGreater(int((flags & (np.abs(z) <= ref.SPLIT_LIMIT)).sum()), 20)

    def test_copy_against_a_plain_computation(self):
        model, split = self.model, self.model.residual
        bulk = split.bulk(self.arrays)
        completed = [np.empty_like(a) for a in self.arrays]
        ref.complete_arrays(bulk, model, self.seed, completed)
        factors = ref.draw_phases(self.n_t, self.seed)
        moves = ref.draw_moves(self.n, self.move_seed)
        for c in range(3):
            first = ref.fourier_surrogate(completed[c], factors, "unit", like=self.arrays[c])
            want = first.astype(np.float64).copy()
            mean = plain_neighbour_mean(self.matrix, first)[0]
            flags = split.flags[c].toarray()
            landing = plain_landing(np.isfinite(self.arrays[c]), flags, moves)
            self.assertEqual(len(landing), int(flags.sum()))
            self.assertEqual(len({(i, t) for i, _, t in landing}), len(landing))     # one value per place
            resid = dict(zip(zip(split.rows[c].tolist(), split.cols[c].tolist()), split.residual[c].tolist()))
            n_whole = 0
            for i, t0, t1 in landing:
                value = float(self.arrays[c][i, t0])
                if abs(value) >= ref.COPY_CLIP:                    # at the clip limit: lands whole
                    want[i, t1] = value
                    n_whole += 1
                else:
                    want[i, t1] = float(model.beta[c][i]) * mean[i, t1] + resid[i, t0]
            self.assertGreaterEqual(n_whole, 2)
            want = np.clip(want, -ref.COPY_CLIP, ref.COPY_CLIP)
            np.testing.assert_array_equal(np.isnan(self.copy[c]), np.isnan(self.arrays[c]))
            np.testing.assert_allclose(self.copy[c], want, atol=3e-5)
            self.assertEqual(self.copy[c].dtype, np.float32)
            # every series keeps the number of values it moves, and no moved value stays in place
            put = np.zeros(flags.shape, dtype=bool)
            put[[i for i, _, _ in landing], [t for _, _, t in landing]] = True
            np.testing.assert_array_equal(put.sum(axis=1), flags.sum(axis=1))
            self.assertTrue(all(t0 != t1 for _, t0, t1 in landing))
        # the three components of a site move by the same number of places where their valid times agree
        valid = [np.isfinite(a[6]) for a in self.arrays]
        self.assertTrue(np.array_equal(valid[0], valid[1]) and np.array_equal(valid[1], valid[2]))
        steps = set()
        for c in range(3):
            times = np.flatnonzero(valid[c])
            place = {int(t): k for k, t in enumerate(times)}
            steps |= {(place[t1] - place[t0]) % len(times)
                      for i, t0, t1 in plain_landing(np.isfinite(self.arrays[c]),
                                                     self.model.residual.flags[c].toarray(), moves) if i == 6}
        self.assertEqual(len(steps), 1)

    def test_copy_with_the_pattern_of_another_field(self):
        # the iterated reference: a field with some valid values masked, copied with the pattern of the
        # field; without a masked value the copy is the plain copy
        for form in ("split_residual", "unit"):
            model = ref.fit_gap_model(self.arrays, self.members, **ref.gap_model_settings(form))
            plain = [np.empty_like(a) for a in self.arrays]
            ref.n2_copy(self.arrays, model, self.seed, plain, rescale=form, move_seed=self.move_seed)
            same = [np.empty_like(a) for a in self.arrays]
            ref.n2_copy(self.arrays, model, self.seed, same, rescale=form, move_seed=self.move_seed, like=self.arrays)
            for a, b in zip(plain, same):
                np.testing.assert_array_equal(a, b)
            masked = [a.copy() for a in self.arrays]
            for a in masked:
                a[0:6, 500:530] = np.nan
            model2 = ref.fit_gap_model(masked, self.members, **ref.gap_model_settings(form))
            got = [np.empty_like(a) for a in self.arrays]
            ref.n2_copy(masked, model2, self.seed, got, rescale=form, move_seed=self.move_seed, like=self.arrays)
            for c in range(3):
                np.testing.assert_array_equal(np.isnan(got[c]), np.isnan(self.arrays[c]))
                self.assertGreater(int((np.isnan(masked[c]) & ~np.isnan(got[c])).sum()), 100)   # the masked values
            if form == "split_residual":
                # no moved value lands on a masked time: there the copy is the copy of the bulk
                bulk = [np.empty_like(a) for a in self.arrays]
                ref.complete_arrays(model2.residual.bulk(masked), model2, self.seed, bulk)
                ref.surrogate_arrays(bulk, ref.draw_phases(self.n_t, self.seed), bulk, "unit", like=self.arrays)
                for c in range(3):
                    np.testing.assert_array_equal(got[c][0:6, 500:530], np.clip(bulk[c][0:6, 500:530], -8, 8))
        with self.assertRaises(ValueError):                        # the pattern must cover the field
            ref.n2_copy(self.arrays, self.model, self.seed, [np.empty_like(a) for a in self.arrays],
                        rescale="split_residual", move_seed=self.move_seed, like=masked)
        for form in ("split_censor", "rank", "original"):
            with self.assertRaises(ValueError):
                ref.n2_copy(self.arrays, ref.fit_gap_model(self.arrays, self.members, **ref.gap_model_settings(form)),
                            self.seed, [np.empty_like(a) for a in self.arrays], rescale=form,
                            move_seed=self.move_seed, like=self.arrays)
        with self.assertRaises(ValueError):
            ref.n2_copy(self.arrays, None, self.seed, [np.empty_like(a) for a in self.arrays], rounds=0,
                        like=self.arrays)

    def test_seeds_blocks_and_refusals(self):
        arrays, members, model = self.arrays, self.members, self.model
        again = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, model, self.seed, again, rescale="split_residual", move_seed=self.move_seed)
        for c in range(3):
            np.testing.assert_array_equal(again[c], self.copy[c])
        # other blocks: the same moved values and landings, the copy up to the rounding of the completion
        model2 = ref.fit_gap_model(arrays, members, cols=97, rows=5, scratch=np.empty_like(arrays[0]),
                                   **ref.gap_model_settings("split_residual"))
        for c in range(3):
            np.testing.assert_array_equal(model2.residual.rows[c], model.residual.rows[c])
            np.testing.assert_array_equal(model2.residual.cols[c], model.residual.cols[c])
            np.testing.assert_allclose(model2.residual.residual[c], model.residual.residual[c], atol=2e-5)
        np.testing.assert_allclose(model2.beta, model.beta, rtol=1e-5, atol=1e-7)
        ref.n2_copy(arrays, model2, self.seed, again, rescale="split_residual", rows=7, cols=100,
                    scratch=np.empty_like(arrays[0]), move_seed=self.move_seed)
        for c in range(3):
            np.testing.assert_allclose(again[c], self.copy[c], atol=5e-4)
        # other moves: other landings, the same bulk
        ref.n2_copy(arrays, model, self.seed, again, rescale="split_residual", move_seed=[310, 7, 2, 2, 7])
        differs = again[1] != self.copy[1]
        self.assertGreater(int((differs & np.isfinite(again[1])).sum()), 300)
        self.assertLess(float(differs[np.isfinite(again[1])].mean()), 0.06)
        # without rounds: the moved values are treated like the gaps (zero before the transform)
        ref.n2_copy(arrays, model, self.seed, again, rounds=0, rescale="split_residual", move_seed=self.move_seed)
        np.testing.assert_array_equal(np.isnan(again[2]), np.isnan(arrays[2]))
        self.assertFalse(np.array_equal(again[2], self.copy[2]))
        # refused: the model of another form, no model, no moves, the arrays of the field as output,
        # the form anywhere but in n2_copy
        for m in (ref.fit_gap_model(arrays, members, **ref.gap_model_settings("split_censor")),
                  ref.fit_gap_model(arrays, members), None):
            for rounds in (ref.COMPLETION_ROUNDS, 0):
                with self.assertRaisesRegex(ValueError, "needs the gap model of that form"):
                    ref.n2_copy(arrays, m, self.seed, again, rounds, "split_residual", move_seed=self.move_seed)
        with self.assertRaisesRegex(ValueError, "gap model does not fit"):
            ref.n2_copy(arrays, model, self.seed, again, rescale="split_censor", move_seed=self.move_seed)
        with self.assertRaisesRegex(ValueError, "cannot be written into the arrays of the field"):
            ref.n2_copy(arrays, model, self.seed, arrays, rescale="split_residual", move_seed=self.move_seed)
        with self.assertRaises(ValueError):
            ref.n2_copy(arrays, model, self.seed, again, rescale="split_residual")
        with self.assertRaisesRegex(ValueError, "made by n2_copy only"):
            ref.surrogate_arrays(arrays, ref.draw_phases(self.n_t, self.seed), again, "split_residual",
                                 moves=ref.draw_moves(self.n, self.move_seed))
        with self.assertRaisesRegex(ValueError, "N1 copies use the split form 'split' only"):
            ref.site_phase_arrays(arrays, self.seed, again, "split_residual", move_seed=self.move_seed)
        with self.assertRaisesRegex(ValueError, "residual=True needs"):
            ref.fit_gap_model(arrays, members, limit=3.0, residual=True)

    def test_event_beyond_the_limit_at_all_sites_moves_site_by_site(self):
        # the same large values at the same times at every site of the neighbourhoods: no neighbour
        # within the limit is left to explain them, so every site moves them on its own (an event that
        # stays within the limit of the residual is not covered by this test: it remains in the bulk)
        n, n_t = 30, 2000
        arrays = [np.clip(a, -2.9, 2.9) for a in heavy_field(103, n, n_t, df=0, rho=0.0)]
        for a in arrays:
            a[:, 700:720] = np.float32(7.0)
        members = np.column_stack([np.arange(n)] + [(np.arange(n) + k) % n for k in range(1, 9)])
        model = ref.fit_gap_model(arrays, members, **ref.gap_model_settings("split_residual"))
        for c in range(3):
            flags = model.residual.flags[c].toarray()
            self.assertTrue(flags[:, 700:720].all())
            np.testing.assert_allclose(model.residual.residual[c][np.isin(model.residual.cols[c], np.arange(700, 720))],
                                       7.0)
        copy = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, model, [103, 2, 0, 7], copy, rescale="split_residual", move_seed=[103, 7, 2, 0, 7])
        self.assertGreater(mean_pair_correlation(arrays[0], range(0, 15), range(15, 30)), 0.25)
        self.assertLess(abs(mean_pair_correlation(copy[0], range(0, 15), range(15, 30))), 0.03)
        large = copy[0] > 5.0
        np.testing.assert_array_equal(large.sum(axis=1) >= 18, True)       # every site still has its values ...
        self.assertLessEqual(int(large.sum(axis=0).max()), 5)             # ... but not at the same times

    def test_level_under_gaussian_noise(self):
        # Gaussian noise: few values move, and the copy is close to the first form in spread and in
        # the correlation between sites
        n, n_t = 40, 4096
        arrays = heavy_field(102, n, n_t, df=0)
        members = np.column_stack([np.arange(n)] + [(np.arange(n) + k) % n for k in range(1, 9)])
        model = ref.fit_gap_model(arrays, members, **ref.gap_model_settings("split_residual"))
        copy = [np.empty_like(a) for a in arrays]
        ref.n2_copy(arrays, model, [102, 2, 0, 7], copy, rescale="split_residual", move_seed=[102, 7, 2, 0, 7])
        for c in range(3):
            self.assertLess(len(model.residual.rows[c]) / (n * n_t), 0.006)
            np.testing.assert_allclose(ref.robust_sd_rows(copy[c]), 1.0, atol=0.03)
            diffs = [correlation(copy[c][i], copy[c][j]) - correlation(arrays[c][i], arrays[c][j])
                     for i in range(0, n, 7) for j in range(i + 1, n, 9)]
            self.assertLess(max(np.abs(diffs)), 0.05)


if __name__ == "__main__":
    unittest.main()
