"""Tests for the check of the N2 reference level (scripts/lineA_reference_check.py),
on a small synthetic station-stage output."""
import csv
import importlib
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from faultline import network_stage as ns  # noqa: E402
from faultline import reference as ref  # noqa: E402
from faultline.lock import LOCK_MJD  # noqa: E402


def lattice(n_lat, n_lon, spacing_km=20.0, lat0=40.0, lon0=-110.0):
    dlat = spacing_km / 111.19
    dlon = spacing_km / (111.19 * math.cos(math.radians(lat0 + 0.5 * n_lat * dlat)))
    la, lo = np.meshgrid(lat0 + dlat * np.arange(n_lat), lon0 + dlon * np.arange(n_lon), indexing="ij")
    return la.ravel(), lo.ravel()


def write_run(run, lat, lon, grids, pattern, values, descriptive=()):
    """A station-stage output with only what the check may read: stations.csv and, per
    lag, grid.npy, descriptive.npy and z_<c>.npy (no R files).

    pattern(lag, grid) -> bool (n_stations, n_times), True = value present
    values(lag, comp, shape) -> float array
    descriptive : (station, component index) pairs flagged at every lag
    """
    os.makedirs(run)
    with open(os.path.join(run, "stations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "station", "lat", "lon", "height"])
        for i in range(len(lat)):
            w.writerow([i, "S%03d" % i, "%.6f" % lat[i], "%.6f" % lon[i], "100.0"])
    for lag, grid in grids.items():
        d = os.path.join(run, "lag%d" % lag)
        os.makedirs(d)
        np.save(os.path.join(d, "grid.npy"), np.asarray(grid, dtype=np.int32))
        desc = np.zeros((len(lat), 3), dtype=bool)
        for st, c in descriptive:
            desc[st, c] = True
        np.save(os.path.join(d, "descriptive.npy"), desc)
        present = pattern(lag, grid)
        for comp in "ENU":
            z = np.where(present, values(lag, comp, present.shape), np.nan).astype(np.float32)
            np.save(os.path.join(d, "z_%s.npy" % comp), z)


def strict_json(path):
    def refuse(name):
        raise ValueError("not JSON: %s" % name)
    with open(path, encoding="utf-8") as f:
        return json.load(f, parse_constant=refuse)


class TestNoise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = os.path.abspath(os.path.join(ROOT, "scripts"))
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        cls.script = importlib.import_module("lineA_reference_check")
        lat, lon = lattice(8, 8)
        cls.lat, cls.lon = lat, lon
        cls.xyz = ns.unit_vectors(lat, lon)
        cls.d = ns.great_circle_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])

    def test_nodes_are_evenly_spread(self):
        nodes = self.script.sphere_nodes(500.0)
        np.testing.assert_allclose(np.linalg.norm(nodes, axis=1), 1.0, atol=1e-12)
        self.assertAlmostEqual(len(nodes) * 500.0 ** 2 / (4 * math.pi * ns.EARTH_RADIUS_KM ** 2), 1.0, delta=0.01)
        chord = np.linalg.norm(nodes[:, None, :] - nodes[None, :, :], axis=2)
        np.fill_diagonal(chord, np.inf)
        nearest = ns.km_of_chord(chord.min(axis=1))
        self.assertGreater(float(nearest.min()), 0.6 * 500.0)
        self.assertLess(float(nearest.max()), 1.3 * 500.0)
        np.testing.assert_allclose(nodes.mean(axis=0), 0.0, atol=0.01)

    def test_kernel_weights(self):
        W = self.script.kernel_weights(self.xyz, 130.0)
        self.assertEqual(W.shape[0], len(self.xyz))
        np.testing.assert_allclose(np.asarray(W.multiply(W).sum(axis=1)).ravel(), 1.0, rtol=1e-5)
        self.assertTrue((np.diff(W.tocsc().indptr) > 0).all())          # no unused node
        # the built-in correlation between two sites follows exp(-d^2 / (4 L^2))
        c = (W @ W.T).toarray()
        want = np.exp(-self.d ** 2 / (4 * 130.0 ** 2))
        self.assertLess(float(np.abs(c - want).max()), 0.05)

    def test_coloured_noise(self):
        rng = np.random.default_rng(3)
        x = self.script.coloured(40, 6000, 4, rng)
        self.assertEqual(x.shape, (40, 6000))
        self.assertAlmostEqual(float(x.var()), 1.0, delta=0.05)
        r1 = float((x[:, 1:] * x[:, :-1]).mean())
        r4 = float((x[:, 4:] * x[:, :-4]).mean())
        r40 = float((x[:, 40:] * x[:, :-40]).mean())
        # moving average over 4 points: 0.7 * (1 - k/4); autoregressive part: 0.3 * exp(-k/8)
        self.assertAlmostEqual(r1, 0.7 * 0.75 + 0.3 * math.exp(-1 / 8), delta=0.03)
        self.assertAlmostEqual(r4, 0.3 * math.exp(-4 / 8), delta=0.03)
        self.assertAlmostEqual(r40, 0.0, delta=0.03)

    def test_field_has_the_shares_and_unit_spread(self):
        model = self.script.NoiseModel(self.xyz, [130.0, 30.0], [0.20, 0.15], 0.10)
        self.assertAlmostEqual(model.own_share, 0.55)
        x = model.component(4000, 2, np.random.default_rng([1, 4, 0, 7]))
        self.assertEqual((x.shape, x.dtype), ((64, 4000), np.float32))
        np.testing.assert_allclose(ref.robust_sd_rows(x), 1.0, rtol=1e-4)
        self.assertLessEqual(float(np.abs(x).max()), ns.Z_CLIP)
        c = np.corrcoef(x)
        for lo, hi in ((15.0, 25.0), (55.0, 65.0), (135.0, 145.0)):
            pairs = (self.d > lo) & (self.d < hi)
            dist = float(self.d[pairs].mean())
            want = 0.10 + 0.20 * math.exp(-dist ** 2 / (4 * 130.0 ** 2)) + 0.15 * math.exp(-dist ** 2 / (4 * 30.0 ** 2))
            self.assertAlmostEqual(float(c[pairs].mean()), want, delta=0.05, msg=str(dist))
        again = model.component(4000, 2, np.random.default_rng([1, 4, 0, 7]), cols=333)
        np.testing.assert_array_equal(again, x)
        other = model.component(4000, 2, np.random.default_rng([1, 4, 1, 7]))
        self.assertLess(abs(float(np.corrcoef(other[5], x[5])[0, 1])), 0.2)

    def test_student_noise_has_heavy_tails(self):
        def kurtosis(v):
            v = v - v.mean()
            return float((v ** 4).mean() / (v ** 2).mean() ** 2) - 3.0

        gauss = self.script.NoiseModel(self.xyz, [130.0], [0.2], 0.1)
        heavy = self.script.NoiseModel(self.xyz, [130.0], [0.2], 0.1, noise="student", student_df=3.0)
        kg = kurtosis(gauss.component(4000, 2, np.random.default_rng(1)).ravel())
        kh = kurtosis(heavy.component(4000, 2, np.random.default_rng(1)).ravel())
        self.assertLess(abs(kg), 0.2)
        self.assertGreater(kh, 1.0)

    def test_offsets_at_single_series(self):
        width, rate, n_series, n_times = 4, 0.003, 2000, 300
        x = np.zeros((n_series, n_times), dtype=np.float32)
        self.assertEqual(self.script.add_offsets(x, width, 0.0, (3.0, 13.0), np.random.default_rng(1)), 0)
        self.assertFalse(x.any())
        n = self.script.add_offsets(x, width, rate, (3.0, 13.0), np.random.default_rng([5, 6, 0, 60]))
        # a Poisson process over the n_times + 2 * width - 1 indices at which a lobe touches the grid
        expected = rate * (n_times + 2 * width - 1) * n_series
        self.assertAlmostEqual(n, expected, delta=4 * math.sqrt(expected))
        # every grid time lies in the lobes of 2 * width possible offset times, the first and the last too
        hit = x != 0
        want = 1.0 - math.exp(-2 * width * rate)
        self.assertAlmostEqual(float(hit.mean()), want, delta=0.002)
        self.assertAlmostEqual(float(hit[:, :width].mean()), want, delta=0.006)
        self.assertAlmostEqual(float(hit[:, -width:].mean()), want, delta=0.006)
        # ... sharply, on many short series: the first and the last grid time alone (offset times
        # only from the first grid time on would give 5/8 of the rate there)
        short = np.zeros((60000, 3 * width), dtype=np.float32)
        self.script.add_offsets(short, width, rate, (3.0, 13.0), np.random.default_rng(3))
        for column in (0, -1):
            self.assertAlmostEqual(float((short[:, column] != 0).mean()), want, delta=0.12 * want)
        # a series with one offset away from the ends: one lag of +h, then one lag of -h
        signs, heights = [], []
        for row in x[hit.sum(axis=1) == 2 * width]:
            t = np.flatnonzero(row)
            if t[0] == 0 or t[-1] == n_times - 1:
                continue                                      # may be cut by an end, or two cut lobes
            if t[-1] - t[0] != 2 * width - 1:
                continue                                      # two offsets that overlap
            first, second = row[t[:width]], row[t[width:]]
            self.assertTrue((first == first[0]).all() and (second == -first[0]).all())
            signs.append(first[0] > 0)
            heights.append(abs(float(first[0])))
        self.assertGreater(len(signs), 300)
        self.assertAlmostEqual(float(np.mean(signs)), 0.5, delta=0.1)          # either sign first
        low, high = np.percentile(heights, [1, 99])           # (two offsets at the same time are among them)
        self.assertTrue(3.0 <= low < 3.5 and 12.5 < high <= 13.0)
        self.assertAlmostEqual(float(np.mean(heights)), 8.0, delta=0.5)        # uniform between the limits
        # the lobes of an offset cancel over the series unless an end cuts them
        inner = ~hit[:, :2 * width].any(axis=1) & ~hit[:, -2 * width:].any(axis=1) & hit.any(axis=1)
        self.assertGreater(int(inner.sum()), 500)
        np.testing.assert_allclose(x[inner].sum(axis=1), 0.0, atol=1e-4)
        # seeded; the series are independent of each other
        again = np.zeros_like(x)
        self.script.add_offsets(again, width, rate, (3.0, 13.0), np.random.default_rng([5, 6, 0, 60]))
        np.testing.assert_array_equal(again, x)
        self.script.add_offsets(again, width, rate, (3.0, 13.0), np.random.default_rng([5, 6, 1, 60]))
        self.assertFalse(np.array_equal(again, 2 * x))
        self.assertAlmostEqual(float((hit[0::2] & hit[1::2]).mean()), want ** 2, delta=0.001)
        # a fixed height; lobes are added to what is there
        y = np.ones((50, 100), dtype=np.float32)
        self.script.add_offsets(y, 1, 0.05, (5.0, 5.0), np.random.default_rng(2))
        self.assertTrue(set(np.unique(y)) >= {-4.0, 1.0, 6.0})
        self.assertTrue(set(np.unique(y)) <= {-9.0, -4.0, 1.0, 6.0, 11.0})

    def test_field_with_offsets(self):
        model = self.script.NoiseModel(self.xyz, [130.0, 30.0], [0.20, 0.15], 0.10)
        width, n_times, rate = 4, 3000, 0.002
        rng = np.random.default_rng([1, 4, 0, 60])
        x = model.component(n_times, width, rng)
        after = rng.random()
        # no offsets: the same field, whether the option is left out or the rate is zero
        for offsets in (None, (0.0, (3.0, 13.0), np.random.default_rng([1, 6, 0, 60]))):
            rng = np.random.default_rng([1, 4, 0, 60])
            np.testing.assert_array_equal(model.component(n_times, width, rng, offsets=offsets), x)
            self.assertEqual(rng.random(), after)
        # with offsets: the same noise (they have their own random numbers) plus the lobes,
        # added to the scaled field and clipped with it
        rng = np.random.default_rng([1, 4, 0, 60])
        y = model.component(n_times, width, rng, offsets=(rate, (3.0, 13.0), np.random.default_rng([1, 6, 0, 60])))
        self.assertEqual(rng.random(), after)
        lobes = np.zeros(x.shape, dtype=np.float32)
        self.script.add_offsets(lobes, width, rate, (3.0, 13.0), np.random.default_rng([1, 6, 0, 60]))
        self.assertAlmostEqual(float((lobes != 0).mean()), 1.0 - math.exp(-2 * width * rate), delta=0.003)
        np.testing.assert_array_equal(y[lobes == 0], x[lobes == 0])
        inside = np.abs(x) < 7.0                                 # away from the clip of the field without offsets
        np.testing.assert_allclose(y[inside], np.clip(x + lobes, -ns.Z_CLIP, ns.Z_CLIP)[inside], atol=1e-5)
        self.assertLessEqual(float(np.abs(y).max()), ns.Z_CLIP)
        self.assertGreater(float((np.abs(y) == ns.Z_CLIP).mean()), 0.003)      # lobes above the limit are clipped
        self.assertLess(float((np.abs(x) == ns.Z_CLIP).mean()), 1e-5)

    def test_heavy_tails_shared_by_a_region(self):
        script = self.script
        lat, lon = lattice(8, 10)
        xyz = ns.unit_vectors(lat, lon)
        region = script.site_regions(xyz)
        want = 2 * (lat > np.median(lat)) + (lon > np.median(lon))
        np.testing.assert_array_equal(region, want)
        np.testing.assert_array_equal(np.bincount(region), [20, 20, 20, 20])
        plain = script.NoiseModel(xyz, [100.0], [0.3], 0.0)
        model = script.NoiseModel(xyz, [100.0], [0.3], 0.0, regional_tail_df=3.0)
        self.assertIsNone(plain.regional_scale(500, np.random.default_rng(1)))
        scale = model.regional_scale(4000, np.random.default_rng(1))
        self.assertEqual((scale.shape, scale.dtype), ((script.N_REGIONS, 4000), np.float32))
        np.testing.assert_array_equal(scale, model.regional_scale(4000, np.random.default_rng(1)))
        self.assertTrue((scale > 0).all())
        np.testing.assert_allclose(np.median(scale ** -2.0, axis=1), 0.789, atol=0.05)   # chi-square(3) / 3
        self.assertLess(abs(float(np.corrcoef(scale[0], scale[1])[0, 1])), 0.1)
        # the field: the series at unit spread times the factor of its region, at unit spread again
        base = plain.component(4000, 4, np.random.default_rng(2))
        same = model.component(4000, 4, np.random.default_rng(2))            # without factors: the plain field
        np.testing.assert_array_equal(same, base)
        x = model.component(4000, 4, np.random.default_rng(2), regional=scale)
        raw = base * scale[region]
        raw = np.clip(raw / script.ref.robust_sd_rows(raw)[:, None], -ns.Z_CLIP, ns.Z_CLIP)
        np.testing.assert_allclose(x, raw, atol=2e-5)
        np.testing.assert_allclose(script.ref.robust_sd_rows(x), 1.0, atol=1e-4)
        # large values come at the same times at the sites of a region, not across regions
        big = np.abs(x) > 3.0
        self.assertGreater(float(big.mean()), 3.0 * float((np.abs(base) > 3.0).mean()))
        a, b, other = (np.flatnonzero(region == 0)[[0, -1]].tolist() + [int(np.flatnonzero(region == 3)[-1])])
        together = float((big[a] & big[b]).sum()) / float(big[a].sum())
        apart = float((big[a] & big[other]).sum()) / float(big[a].sum())
        self.assertGreater(together, 0.15)
        self.assertLess(apart, 0.5 * together)
        with self.assertRaises(ValueError):
            script.NoiseModel(xyz, [100.0], [0.3], 0.0, regional_tail_df=-1.0)

    def test_mixture_with_model_b(self):
        # M7: the sites of model B have Gaussian own noise, and their whole series is multiplied by
        # sqrt(8 / chi-square(8)) per grid time before the scaling; the other sites are those of M2
        script = self.script
        model = script.NoiseModel(self.xyz, [130.0], [0.3], 0.0, noise="student", student_df=3.0)
        self.assertEqual(model.b_df, 8.0)
        m2 = model.component(3000, 2, np.random.default_rng(5))
        none = model.component(3000, 2, np.random.default_rng(5), b_rows=np.zeros(64, bool),
                               b_rng=np.random.default_rng(9))
        np.testing.assert_array_equal(none, m2)                              # no B site: M2 bit for bit
        b = np.zeros(64, bool)
        b[[3, 17, 40]] = True
        x = model.component(3000, 2, np.random.default_rng(5), b_rows=b, b_rng=np.random.default_rng(9))
        # the same field by hand: own noise, shared part, B scale, unit spread, clip
        rng, b_rng = np.random.default_rng(5), np.random.default_rng(9)
        g = script.coloured(64, 3000, 2, rng)
        scale = np.sqrt(3.0 / rng.chisquare(3.0, size=g.shape)) * np.sqrt(1.0 / 3.0)
        scale[b] = 1.0
        raw = (np.sqrt(model.own_share) * g * scale).astype(np.float32)
        W = model.weights[0]
        shared = np.sqrt(0.3) * script.coloured(W.shape[1], 3000, 2, rng)
        raw += (W @ shared).astype(np.float32)
        raw[b] *= np.sqrt(8.0 / b_rng.chisquare(8.0, size=(3, 3000))).astype(np.float32)
        raw = np.clip(raw / ref.robust_sd_rows(raw)[:, None], -ns.Z_CLIP, ns.Z_CLIP)
        np.testing.assert_allclose(x, raw, atol=1e-4)
        np.testing.assert_array_equal(x[~b], m2[~b])                          # the other sites unchanged
        v = x[b].astype(np.float64).ravel() - float(x[b].mean())
        self.assertGreater(float((v ** 4).mean() / (v ** 2).mean() ** 2) - 3.0, 0.5)   # Student 8 d.f.: 1.5
        # the B sites have the shared part as well: still correlated with their neighbours
        near = int(np.argsort(self.d[3])[1])
        self.assertGreater(float(np.corrcoef(x[3], x[near])[0, 1]), 0.1)
        # the sites of a realisation: one uniform number per site for both classes, nested
        sites = model.b_sites({"H": 0.34, "U": 0.19}, np.random.default_rng([1, 11, 0, 120]))
        u = np.random.default_rng([1, 11, 0, 120]).random(64)
        np.testing.assert_array_equal(sites["H"], u < 0.34)
        np.testing.assert_array_equal(sites["U"], u < 0.19)
        self.assertTrue((sites["H"] | ~sites["U"]).all())
        with self.assertRaises(ValueError):
            script.NoiseModel(self.xyz, [130.0], [0.3], 0.0, b_df=2.0)

    def test_fractions_of_model_b_from_the_diagnostic(self):
        script = self.script
        result = {"7": {"class": {"H": {"class": "additive"}, "U": {"class": "additive"}}},
                  "30": {"class": {"H": {"class": "mixed"}, "U": {"class": "additive"}}},
                  "120": {"class": {"H": {"class": "mixed", "mix_fraction_upper": 0.3427, "mix_fraction_point": 0.23},
                                    "U": {"class": "mixed", "mix_fraction_upper": 0.1857}}},
                  "240": {"class": {"H": {"class": "multiplicative"}, "U": {"class": "mixed",
                                                                             "mix_fraction_upper": 1.4}}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "T010_result.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(result, f)
            got = script.b_fractions_from_file(path, [7, 120, 240])
            self.assertEqual(got, {7: {"H": 0.0, "U": 0.0}, 120: {"H": 0.3427, "U": 0.1857},
                                   240: {"H": 1.0, "U": 1.0}})
            for lags in ([30], [60]):                    # mixed without a fraction; a lag not judged
                with self.assertRaises(ValueError):
                    script.b_fractions_from_file(path, lags)

    def test_bad_settings_are_refused(self):
        for args in (([130.0], [0.6], 0.5), ([130.0, 30.0], [0.2], 0.1), ([130.0], [-0.1], 0.1)):
            with self.assertRaises(ValueError):
                self.script.NoiseModel(self.xyz, *args)
        with self.assertRaises(ValueError):
            self.script.NoiseModel(self.xyz, [130.0], [0.2], 0.1, noise="student", student_df=2.0)
        with self.assertRaises(ValueError):
            self.script.NoiseModel(self.xyz, [130.0], [0.2], 0.1, noise="cauchy")


class TestTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = os.path.abspath(os.path.join(ROOT, "scripts"))
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        cls.script = importlib.import_module("lineA_reference_check")

    def test_jackknife_ratio(self):
        ratio, se = self.script.jackknife_ratio([2, 4, 6], [4, 4, 4])
        self.assertAlmostEqual(ratio, 1.0)
        # leaving one out: 10/8, 8/8, 6/8
        self.assertAlmostEqual(se, math.sqrt(2.0 / 3.0 * (0.0625 + 0.0625)))
        ratio, se = self.script.jackknife_ratio([3], [4])
        self.assertTrue(ratio == 0.75 and math.isnan(se))
        ratio, se = self.script.jackknife_ratio([3, 1], [0, 0])
        self.assertTrue(math.isnan(ratio) and math.isnan(se))
        ratio, se = self.script.jackknife_ratio([3, 1], [4, 0])
        self.assertTrue(ratio == 1.0 and math.isnan(se))
        # a negative sum (a gain from injected events can be negative): no ratio, no error
        ratio, se = self.script.jackknife_ratio([3, 1, 2], [-2, 1, -1])
        self.assertTrue(math.isnan(ratio) and math.isnan(se))
        # a positive sum with a realisation whose removal leaves a sum that is not positive
        ratio, se = self.script.jackknife_ratio([3, 1, 2], [5, -1, -1])
        self.assertTrue(ratio == 2.0 and math.isnan(se))

    def test_rows_and_verdicts(self):
        def block(events_low, events_high):
            # (realisations, [events, detections], levels)
            return np.array([[[e_lo, e_hi], [3 * e_lo, 3 * e_hi]] for e_lo, e_hi in zip(events_low, events_high)],
                            dtype=float)

        counts = {"real": {"local_C1H": block([100, 100, 100], [5, 5, 5]),
                           "regional_C1H": block([100, 120, 80], [20, 20, 20])},
                  "n2": {"local_C1H": block([60, 60, 60], [5, 5, 5]),
                         "regional_C1H": block([90, 108, 72], [18, 16, 20])},
                  "oracle": {"local_C1H": block([100, 100, 100], [5, 5, 5]),
                             "regional_C1H": block([100, 100, 100], [20, 20, 20])}}
        rows = self.script.table_rows(60, counts, [99.0, 99.9], 0.7, 30.0)
        by = {(r["neighbourhood"], r["statistic"], r["percentile"]): r for r in rows}
        self.assertEqual(len(rows), 8)                                   # 2 kinds x (C1H, all) x 2 levels
        low = by["local", "C1H", 99.0]
        self.assertEqual((low["lag"], low["real_events"], low["verdict"]), (60, 300.0, "no_reference"))
        self.assertAlmostEqual(low["n2_over_real"], 0.6)
        self.assertAlmostEqual(low["n2_over_oracle"], 0.6)
        self.assertAlmostEqual(low["n2_over_real_se"], 0.0)
        self.assertTrue(math.isnan(low["correction"]))
        self.assertEqual(by["local", "C1H", 99.9]["verdict"], "undetermined")     # 15 real events
        ok = by["regional", "C1H", 99.0]
        self.assertEqual(ok["verdict"], "ok")
        self.assertAlmostEqual(ok["n2_over_real"], 0.9)
        self.assertAlmostEqual(ok["correction"], 1.0 / 0.9)
        self.assertAlmostEqual(ok["n2_over_oracle"], 0.9)
        self.assertAlmostEqual(ok["oracle_over_real"], 1.0)
        self.assertAlmostEqual(ok["n2_over_real_detections"], 0.9)
        # the same rule on the detections (here three per event), with their own count and spread
        self.assertEqual((low["real_detections"], low["verdict_detections"]), (900.0, "no_reference"))
        self.assertTrue(math.isnan(low["correction_detections"]))
        self.assertEqual((ok["verdict_detections"], ok["real_detections"]), ("ok", 900.0))
        self.assertAlmostEqual(ok["correction_detections"], 1.0 / 0.9)
        self.assertAlmostEqual(ok["n2_over_real_detections_se"], ok["n2_over_real_se"])
        few = by["local", "C1H", 99.9]                                   # 15 events, but 45 detections
        self.assertEqual((few["verdict"], few["verdict_detections"], few["correction_detections"]),
                         ("undetermined", "ok", 1.0))
        self.assertEqual(self.script.verdict_of(0.69, 100.0, 3, 0.7, 30.0)[0], "no_reference")
        self.assertEqual(self.script.verdict_of(0.7, 100.0, 3, 0.7, 30.0), ("ok", 1.0 / 0.7))
        self.assertEqual(self.script.verdict_of(0.0, 100.0, 3, 0.7, 30.0)[0], "undetermined")
        self.assertEqual(self.script.verdict_of(1.0, 100.0, 1, 0.7, 30.0)[0], "undetermined")
        high = by["regional", "C1H", 99.9]
        self.assertAlmostEqual(high["n2_over_real"], 0.9)
        self.assertGreater(high["n2_over_real_se"], 0.05)
        self.assertEqual(by["regional", "all", 99.0]["n2_over_real"], ok["n2_over_real"])
        # the written table: four digits, empty where not defined, the percentile in full
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.csv")
            far = self.script.table_rows(60, counts, [99.99, 99.999], 0.7, 30.0)
            self.script.write_table(path, far)
            with open(path, newline="") as f:
                written = list(csv.DictReader(f))
        self.assertEqual(tuple(written[0].keys()), self.script.COLUMNS)
        self.assertEqual(sorted({r["percentile"] for r in written}), ["99.99", "99.999"])
        self.assertEqual((written[0]["n2_over_real"], written[0]["correction"], written[0]["real_events"]),
                         ("0.6", "", "300"))
        # one realisation: no spread, no verdict
        single = {k: {s: v[:1] for s, v in a.items()} for k, a in counts.items()}
        self.assertEqual({r["verdict"] for r in self.script.table_rows(60, single, [99.0, 99.9], 0.7, 30.0)},
                         {"undetermined"})


class TestInjectedEvents(unittest.TestCase):
    """Coherent events added to a field, and the table of the gain from them."""

    @classmethod
    def setUpClass(cls):
        scripts = os.path.abspath(os.path.join(ROOT, "scripts"))
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        cls.script = importlib.import_module("lineA_reference_check")
        lat, lon = lattice(5, 5)                                  # 20 km apart; site 12 is the middle
        cls.xyz = ns.unit_vectors(lat, lon)

    def test_draw_events(self):
        site, start = self.script.draw_events(4000, 25, 100, 7, np.random.default_rng(1))
        self.assertEqual((len(site), len(start)), (4000, 4000))
        self.assertEqual((int(site.min()), int(site.max())), (0, 24))
        self.assertEqual((int(start.min()), int(start.max())), (0, 93))        # the whole duration fits
        np.testing.assert_allclose(np.bincount(site) / 4000.0, 1.0 / 25.0, atol=0.015)
        again = self.script.draw_events(4000, 25, 100, 7, np.random.default_rng(1))
        np.testing.assert_array_equal(again[0], site)
        np.testing.assert_array_equal(again[1], start)
        # a duration longer than the grid: the event starts at the first time
        self.assertEqual(set(self.script.draw_events(50, 25, 5, 9, np.random.default_rng(2))[1].tolist()), {0})
        self.assertEqual(len(self.script.draw_events(0, 25, 100, 7, np.random.default_rng(1))[0]), 0)

    def field(self, n_times=40):
        rng = np.random.default_rng(3)
        field = [rng.standard_normal((25, n_times)).astype(np.float32) for _ in range(3)]
        field[0][12, 10:13] = np.nan                              # gaps inside the first event
        field[2][7] = np.nan
        field[1][11, 11] = 7.5                                    # near the limit
        return field

    def test_one_event(self):
        field = self.field()
        before = [a.copy() for a in field]
        changed = self.script.inject_events(field, self.xyz, [12], [10], 4, 25.0, 5.0)
        rows = [7, 11, 12, 13, 17]                                # the middle and its four neighbours
        expected = [a.copy() for a in before]
        for c in range(3):
            expected[c][rows, 10:14] += np.float32(5.0)
            np.clip(expected[c], -ns.Z_CLIP, ns.Z_CLIP, out=expected[c])
            np.testing.assert_array_equal(field[c], expected[c])
            np.testing.assert_array_equal(np.isnan(field[c]), np.isnan(before[c]))
        self.assertEqual(field[1][11, 11], ns.Z_CLIP)
        self.assertEqual(changed, [5 * 4 - 3, 5 * 4, 4 * 4])
        # the radius decides the sites: none but the centre, or the diagonal neighbours too
        for radius, n_rows in ((0.0, 1), (19.0, 1), (30.0, 9), (1000.0, 25)):
            field = [np.zeros((25, 40), dtype=np.float32) for _ in range(3)]
            self.script.inject_events(field, self.xyz, [12], [10], 4, radius, 3.0)
            for c in range(3):
                self.assertEqual(int((field[c] != 0).any(axis=1).sum()), n_rows)
                self.assertTrue((field[c][12, 10:14] == 3.0).all())
                self.assertFalse(field[c][:, :10].any() or field[c][:, 14:].any())

    def test_events_that_overlap_and_the_end_of_the_grid(self):
        field = [np.zeros((25, 40), dtype=np.float32) for _ in range(3)]
        changed = self.script.inject_events(field, self.xyz, [12, 13, 0], [10, 12, 38], 4, 25.0, 3.0)
        for c in range(3):
            self.assertEqual(field[c][12, 11], 3.0)
            self.assertEqual(field[c][12, 13], 6.0)               # both events: the heights add
            self.assertEqual(field[c][13, 15], 3.0)
            self.assertEqual(field[c][14, 13], 3.0)               # neighbour of site 13 only
            np.testing.assert_array_equal(field[c][0, 36:], [0.0, 0.0, 3.0, 3.0])     # cut by the end of the grid
            # two events of five sites and four times that share four cells; site 0 has two neighbours
            self.assertEqual(int((field[c] != 0).sum()), 5 * 4 + 5 * 4 - 4 + 3 * 2)
        self.assertEqual(changed, [46, 46, 46])
        # a negative height, and heights beyond the limit are clipped
        self.script.inject_events(field, self.xyz, [12], [10], 4, 0.0, -20.0)
        self.assertEqual(float(field[0][12, 13]), -ns.Z_CLIP)

    def test_gain_rows(self):
        def block(events):
            # (realisations, [events, detections], levels)
            return np.array([[[lo, hi], [2 * lo, 2 * hi]] for lo, hi in events], dtype=float)

        plain = {"real": {"local_C1H": block([(100, 10), (120, 12), (80, 8)]),
                          "local_C1U": block([(50, 5), (50, 5), (50, 5)])},
                 "n2": {"local_C1H": block([(90, 9), (110, 11), (70, 7)]),
                        "local_C1U": block([(40, 4), (40, 4), (40, 4)])},
                 "oracle": {}}
        injected = {"real": {"local_C1H": block([(140, 30), (160, 32), (120, 28)]),
                             "local_C1U": block([(60, 5), (60, 5), (60, 5)])},
                    "n2": {"local_C1H": block([(110, 9), (130, 13), (90, 9)]),
                           "local_C1U": block([(45, 4), (45, 4), (45, 4)])}}
        rows = self.script.gain_rows(60, plain, injected, [99.0, 99.9])
        self.assertEqual(len(rows), 6)                            # (C1H, C1U, all) x 2 levels, one neighbourhood
        for r in rows:
            self.assertEqual(tuple(r.keys()), self.script.GAIN_COLUMNS)
        by = {(r["neighbourhood"], r["statistic"], r["percentile"]): r for r in rows}
        r = by["local", "C1H", 99.0]
        self.assertEqual((r["lag"], r["field_events"], r["field_events_injected"]), (60, 300.0, 420.0))
        self.assertEqual((r["copy_events"], r["copy_events_injected"]), (270.0, 330.0))
        self.assertEqual((r["gain_field"], r["gain_copies"]), (120.0, 60.0))
        self.assertAlmostEqual(r["gain_copies_over_gain_field"], 0.5)
        self.assertAlmostEqual(r["gain_ratio_se"], 0.0)           # the same ratio in every realisation
        r = by["local", "C1H", 99.9]
        self.assertEqual((r["gain_field"], r["gain_copies"]), (60.0, 4.0))
        self.assertAlmostEqual(r["gain_copies_over_gain_field"], 4.0 / 60.0)
        self.assertGreater(r["gain_ratio_se"], 0.01)
        r = by["local", "all", 99.0]
        self.assertEqual((r["field_events"], r["gain_field"], r["gain_copies"]), (450.0, 150.0, 75.0))
        self.assertAlmostEqual(r["gain_copies_over_gain_field"], 0.5)
        r = by["local", "C1U", 99.9]                              # no gain of the field: no ratio
        self.assertEqual(r["gain_field"], 0.0)
        self.assertTrue(math.isnan(r["gain_copies_over_gain_field"]))
        # a gain of the field that is negative in a realisation (the events can join noise events
        # into fewer linked events): the ratio of the sums stands, its error is not defined ...
        injected["real"]["local_C1U"] = block([(35, 5), (60, 5), (60, 5)])
        rows = self.script.gain_rows(60, plain, injected, [99.0, 99.9])
        r = {(r["neighbourhood"], r["statistic"], r["percentile"]): r for r in rows}["local", "C1U", 99.0]
        self.assertEqual(r["gain_field"], 5.0)
        self.assertTrue(r["gain_copies_over_gain_field"] == 3.0 and math.isnan(r["gain_ratio_se"]))
        injected["real"]["local_C1U"] = block([(45, 5), (45, 5), (50, 5)])
        rows = self.script.gain_rows(60, plain, injected, [99.0, 99.9])
        r = {(r["neighbourhood"], r["statistic"], r["percentile"]): r for r in rows}["local", "C1U", 99.0]
        # ... and a negative sum gives no ratio either; written as null in the JSON file
        self.assertEqual(r["gain_field"], -10.0)
        self.assertTrue(math.isnan(r["gain_copies_over_gain_field"]) and math.isnan(r["gain_ratio_se"]))
        self.assertIsNone(self.script.json_ready(r)["gain_copies_over_gain_field"])


class TestScript(unittest.TestCase):
    """The command-line script on a network of 63 sites with unequal coverage."""

    @classmethod
    def setUpClass(cls):
        scripts = os.path.abspath(os.path.join(ROOT, "scripts"))
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        cls.script = importlib.import_module("lineA_reference_check")
        cls.tmp = tempfile.TemporaryDirectory()
        lat, lon = lattice(7, 9)
        cls.lat = np.r_[lat, lat[0] + 0.3 / 111.19]             # a second station at the first site
        cls.lon = np.r_[lon, lon[0]]
        cls.n_st = len(cls.lat)
        cls.grids = {14: 49353 + 3 * np.arange(1460), 60: 49353 + 15 * np.arange(292)}

        def pattern(lag, grid):
            rng = np.random.default_rng([11, lag])
            n_t = len(grid)
            p = rng.random((cls.n_st, n_t)) > 0.05
            p[1::3, :n_t // 2] = False                           # every third station starts late
            p[5, n_t // 3:] = False                              # an early leaver
            p[9, :] = False                                      # no data
            p[0, :n_t // 2] = False                              # first station of the double site
            p[-1, n_t // 4:] = False                             # second station of the double site
            return p

        cls.pattern = staticmethod(pattern)
        cls.run_dir = os.path.join(cls.tmp.name, "d2")
        write_run(cls.run_dir, cls.lat, cls.lon, cls.grids, pattern,
                  lambda lag, comp, shape: np.random.default_rng([12, lag, ord(comp)]).standard_normal(shape),
                  descriptive=[(7, 2)])
        cls.args = ["--run", cls.run_dir, "--realisations", "3", "--copies", "2", "--percentiles", "99,99.9",
                    "--seed", "5"]
        with mock.patch("sys.stdout"):
            cls.summary = cls.script.main(cls.args)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_quiet(self, args):
        with mock.patch("sys.stdout"):
            return self.script.main(args)

    def test_site_mask(self):
        sites = ns.Sites(self.lat, self.lon)
        self.assertEqual(sites.n_sites, self.n_st - 1)
        work = self.script.Workspace(os.path.join(self.tmp.name, "unused"))
        for lag, grid in self.grids.items():
            p = self.pattern(lag, grid)
            masks = self.script.site_mask(self.run_dir, lag, sites, work, cols=100)
            for c in range(3):
                self.assertEqual(masks[c].dtype, np.bool_)
                np.testing.assert_array_equal(masks[c][0], p[0] | p[-1])        # either station
                np.testing.assert_array_equal(masks[c][1:7], p[1:7])
                self.assertFalse(masks[c][9].any())
            np.testing.assert_array_equal(masks[0][7], p[7])
            self.assertFalse(masks[2][7].any())                              # flagged descriptive in U
        self.assertEqual(work.paths, [])

    def test_outputs(self):
        out = os.path.join(self.run_dir, "reference_check")
        stored = strict_json(os.path.join(out, "reference_check.json"))        # no NaN in the file
        s = stored["settings"]
        self.assertEqual((s["seed"], s["realisations"], s["copies"], s["rounds"]), (5, 3, 2, ref.COMPLETION_ROUNDS))
        self.assertEqual((s["noise"], s["corr_length_km"], s["corr_share"], s["common_share"]),
                         ("gaussian", [130.0, 30.0], [0.2, 0.15], 0.1))
        self.assertAlmostEqual(s["own_share"], 0.55)
        self.assertEqual(s["percentiles"], [99.0, 99.9])
        self.assertEqual(s["seed_lists"]["field"], "[seed, 4, realisation, lag]")
        self.assertEqual(s["seed_lists"]["copy"], "[seed, 5, realisation, copy, lag]")
        self.assertEqual((stored["n_stations"], stored["n_sites"]), (self.n_st, self.n_st - 1))
        self.assertEqual(sorted(stored["lags"]), ["14", "60"])
        rows = stored["rows"]
        self.assertEqual(len(rows), 2 * 2 * 5 * 2)             # lags x kinds x (4 statistics + all) x levels
        with open(os.path.join(out, "reference_check.csv"), newline="") as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), len(rows))
        self.assertEqual(tuple(table[0].keys()), self.script.COLUMNS)
        for r, line in zip(rows, table):
            self.assertIn(r["verdict"], ("ok", "no_reference", "undetermined"))
            self.assertEqual((str(r["lag"]), r["neighbourhood"], r["statistic"], r["verdict"]),
                             (line["lag"], line["neighbourhood"], line["statistic"], line["verdict"]))
            if r["verdict"] == "ok":
                self.assertGreaterEqual(r["n2_over_real"], 0.7)
                self.assertAlmostEqual(r["correction"], 1.0 / r["n2_over_real"])
                self.assertAlmostEqual(float(line["n2_over_real"]), r["n2_over_real"], delta=1e-3 * r["n2_over_real"])
            else:
                self.assertIsNone(r["correction"])
                self.assertEqual(line["correction"], "")
        for lag in ("14", "60"):
            e = stored["lags"][lag]
            cov = e["coverage"]
            self.assertEqual(cov["E"]["sites_with_data"], self.n_st - 2)
            self.assertEqual(cov["U"]["sites_with_data"], self.n_st - 3)      # one site is descriptive in U
            self.assertGreater(cov["E"]["sites_below_half_coverage"], 15)
            self.assertEqual(e["noise_width_grid_times"], {"14": 5, "60": 4}[lag])
            for kind in ns.NEIGHBOURHOODS:
                for stat in ns.STATISTICS:
                    thr = e["thresholds"][kind][stat]
                    self.assertTrue(len(thr) == 2 and thr[0] < thr[1])
                    for field, copies in (("real", 1), ("n2", 2), ("oracle", 2)):
                        c = np.array(e["counts"][field]["%s_%s" % (kind, stat)])
                        self.assertEqual(c.shape, (3, copies, 2, 2))
                        self.assertTrue((c[:, :, 0] <= c[:, :, 1]).all())   # events <= detections
                        self.assertTrue((c[:, :, :, 1] <= c[:, :, :, 0]).all())
        # the thresholds are the percentiles of the first field: about 1 % and 0.1 % of the cells
        e = stored["lags"]["14"]
        d = np.array(e["counts"]["real"]["regional_C1H"])[:, 0, 1, :].mean(axis=0)
        cells = (self.n_st - 2) * e["n_times"]
        self.assertLess(d[0] / cells, 0.02)
        self.assertGreater(d[0] / cells, 0.003)
        self.assertFalse(os.path.isdir(os.path.join(out, "tmp")) and os.listdir(os.path.join(out, "tmp")))

    def test_the_levels_are_about_right_on_this_network(self):
        # pooled over the statistics at the 99th percentile the copies have about as many
        # events as the fields they are made from; the oracle too
        by = {(r["lag"], r["neighbourhood"], r["statistic"], r["percentile"]): r for r in self.summary["rows"]}
        r = by[14, "regional", "all", 99.0]
        self.assertEqual(r["verdict"], "ok")
        self.assertGreater(r["real_events"], 300)
        self.assertGreater(r["n2_over_real"], 0.75)
        self.assertLess(r["n2_over_real"], 1.35)
        self.assertGreater(r["oracle_over_real"], 0.8)
        self.assertLess(r["oracle_over_real"], 1.25)

    def test_only_the_pattern_of_missing_values_is_read(self):
        # other z values with the same gaps give the same result; R files are not needed
        other = os.path.join(self.tmp.name, "other")
        write_run(other, self.lat, self.lon, self.grids, self.pattern,
                  lambda lag, comp, shape: 1000.0 + np.zeros(shape), descriptive=[(7, 2)])
        got = self.run_quiet(["--run", other] + self.args[2:])
        for lag in ("14", "60"):
            self.assertEqual(got["lags"][lag]["counts"], self.summary["lags"][lag]["counts"])
            self.assertEqual(got["lags"][lag]["thresholds"], self.summary["lags"][lag]["thresholds"])

    def test_reproducible_and_seeded(self):
        out2 = os.path.join(self.tmp.name, "again")
        again = self.run_quiet(self.args + ["--out", out2, "--lags", "60"])
        self.assertEqual(sorted(again["lags"]), ["60"])
        self.assertEqual(again["lags"]["60"]["counts"], self.summary["lags"]["60"]["counts"])
        other = self.run_quiet(self.args[:-1] + ["6", "--out", out2, "--lags", "60", "--force"])
        self.assertNotEqual(other["lags"]["60"]["counts"]["real"], self.summary["lags"]["60"]["counts"]["real"])
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(self.args[:-1] + [str(2 ** 32)])

    def test_arrays_in_temporary_files(self):
        out3 = os.path.join(self.tmp.name, "files")
        limit = self.script.IN_MEMORY_BYTES
        self.script.IN_MEMORY_BYTES = 0
        try:
            got = self.run_quiet(self.args + ["--out", out3, "--lags", "60"])
        finally:
            self.script.IN_MEMORY_BYTES = limit
        self.assertEqual(got["lags"]["60"]["counts"], self.summary["lags"]["60"]["counts"])
        self.assertEqual(os.listdir(os.path.join(out3, "tmp")), [])

    def test_zeros_in_the_gaps_give_too_few_events(self):
        # without the completion (rounds 0) the copies of this network with late starters lose
        # the correlation between sites of different coverage: clearly fewer events than with it
        out4 = os.path.join(self.tmp.name, "plain")
        plain = self.run_quiet(self.args + ["--out", out4, "--lags", "14", "--rounds", "0"])
        key = lambda r: (r["lag"], r["neighbourhood"], r["statistic"], r["percentile"])   # noqa: E731
        a = {key(r): r for r in plain["rows"]}[14, "regional", "all", 99.0]
        b = {key(r): r for r in self.summary["rows"]}[14, "regional", "all", 99.0]
        self.assertEqual(a["real_events"], b["real_events"])                 # the same fields
        self.assertLess(a["n2_over_real"], b["n2_over_real"] - 0.15)
        self.assertLess(a["n2_over_oracle"], 0.9)

    def test_complete_coverage_gives_the_oracle(self):
        # without gaps there is nothing to complete: the N2 copy is the oracle copy
        full = os.path.join(self.tmp.name, "full")
        lat, lon = lattice(6, 6)
        grids = {60: 49353 + 15 * np.arange(292)}
        write_run(full, lat, lon, grids, lambda lag, grid: np.ones((len(lat), len(grid)), dtype=bool),
                  lambda lag, comp, shape: np.zeros(shape))
        got = self.run_quiet(["--run", full, "--realisations", "2", "--copies", "2", "--noise", "student",
                              "--corr-length-km", "100", "--corr-share", "0.3", "--common-share", "0.2"])
        self.assertEqual(got["settings"]["noise"], "student")
        self.assertAlmostEqual(got["settings"]["own_share"], 0.5)
        e = got["lags"]["60"]
        self.assertEqual(e["counts"]["n2"], e["counts"]["oracle"])
        self.assertEqual(e["coverage"]["E"]["valid_fraction_of_cells"], 1.0)
        for r in got["rows"]:
            if r["n2_over_oracle"] is not None:
                self.assertEqual(r["n2_over_oracle"], 1.0)

    def test_mask_from_a_network_output(self):
        # pass B has its own coverage: the mask is then read from the site fields of a network output
        network = os.path.join(self.tmp.name, "network")
        grid = self.grids[60]
        n_sites = self.n_st - 1
        os.makedirs(os.path.join(network, "lag60"))
        present = np.ones((n_sites, len(grid)), dtype=bool)
        present[:20, :100] = False
        present[30] = False
        for comp in "ENU":
            np.save(os.path.join(network, "lag60", "zB_%s.npy" % comp),
                    np.where(present, 0.0, np.nan).astype(np.float32))
        work = self.script.Workspace(os.path.join(self.tmp.name, "unused"))
        masks = self.script.network_mask(network, 60, "B", n_sites, work, cols=50)
        for m in masks:
            np.testing.assert_array_equal(m, present)
        with self.assertRaises(ValueError):
            self.script.network_mask(network, 60, "B", n_sites + 1, work)
        got = self.run_quiet(self.args + ["--out", os.path.join(self.tmp.name, "passB"), "--lags", "60",
                                          "--network", network, "--pass", "B"])
        self.assertEqual(got["settings"]["pass"], "B")
        cov = got["lags"]["60"]["coverage"]["U"]
        self.assertEqual(cov["sites_with_data"], n_sites - 1)
        self.assertAlmostEqual(cov["valid_fraction_of_cells"], float(present.mean()))
        self.assertNotEqual(got["lags"]["60"]["counts"]["real"], self.summary["lags"]["60"]["counts"]["real"])

    def test_statistic_without_values_has_no_row(self):
        # no vertical values at all, and at lag 240 no site with data: the other rows are still made
        run = os.path.join(self.tmp.name, "sparse")
        lat, lon = lattice(5, 5)
        grids = {60: 49353 + 15 * np.arange(292), 240: 49353 + 60 * np.arange(73)}
        write_run(run, lat, lon, grids, lambda lag, g: np.full((len(lat), len(g)), lag == 60),
                  lambda lag, comp, shape: np.zeros(shape), descriptive=[(i, 2) for i in range(len(lat))])
        got = self.run_quiet(["--run", run, "--realisations", "2", "--copies", "1"])
        self.assertEqual(got["lags"]["60"]["streams_without_values"],
                         ["local_C1U", "local_C2U", "regional_C1U", "regional_C2U"])
        self.assertEqual(len(got["lags"]["240"]["streams_without_values"]), 8)
        self.assertEqual(got["lags"]["240"]["counts"], {"real": {}, "n2": {}, "oracle": {}})
        self.assertEqual({(r["lag"], r["statistic"]) for r in got["rows"]}, {(60, "C1H"), (60, "C2H"), (60, "all")})
        self.assertEqual(strict_json(os.path.join(run, "reference_check", "reference_check.json"))["rows"],
                         got["rows"])

    def test_grid_that_reaches_the_lock_is_refused(self):
        for last, refused in ((LOCK_MJD, True), (LOCK_MJD - 15, False)):
            run = os.path.join(self.tmp.name, "lock%d" % refused)
            lat, lon = lattice(4, 4)
            grid = last - 15 * np.arange(200)[::-1]
            self.assertEqual(int(grid.max()), last)
            write_run(run, lat, lon, {60: grid}, lambda lag, g: np.ones((len(lat), len(g)), dtype=bool),
                      lambda lag, comp, shape: np.zeros(shape))
            args = ["--run", run, "--realisations", "2", "--copies", "1"]
            if refused:
                with self.assertRaisesRegex(RuntimeError, "data lock"):
                    self.run_quiet(args)
                self.assertFalse(os.path.exists(os.path.join(run, "reference_check", "reference_check.csv")))
            else:
                self.run_quiet(args)
                self.assertTrue(os.path.isfile(os.path.join(run, "reference_check", "reference_check.csv")))

    def by_row(self, got):
        return {(r["lag"], r["neighbourhood"], r["statistic"], r["percentile"]): r for r in got["rows"]}

    def test_offsets_option(self):
        e0 = self.summary["lags"]["60"]
        self.assertEqual(self.summary["settings"]["offset_rate_per_year"], 0.0)
        self.assertEqual(self.summary["settings"]["offset_height"], [3.0, 13.0])
        self.assertEqual(self.summary["settings"]["seed_lists"]["offsets"], "[seed, 6, realisation, lag]")
        self.assertEqual(e0["offsets_per_site_and_grid_time"], 0.0)
        # rate 0, whatever the heights: the same fields and copies as without the option
        out = os.path.join(self.tmp.name, "offsets0")
        got = self.run_quiet(self.args + ["--out", out, "--lags", "60", "--offset-rate-per-year", "0",
                                          "--offset-height", "5,6"])
        self.assertEqual(got["lags"]["60"]["counts"], e0["counts"])
        self.assertEqual(got["lags"]["60"]["thresholds"], e0["thresholds"])
        # with offsets: other fields with higher thresholds, the settings are stored
        out = os.path.join(self.tmp.name, "offsets")
        got = self.run_quiet(self.args + ["--out", out, "--lags", "60", "--offset-rate-per-year", "0.5"])
        stored = strict_json(os.path.join(out, "reference_check.json"))
        self.assertEqual(stored["settings"]["offset_rate_per_year"], 0.5)
        self.assertEqual(stored["settings"]["offset_height"], [3.0, 13.0])
        self.assertIn("opposite sign", stored["settings"]["offset_lobes"])
        e = stored["lags"]["60"]
        self.assertAlmostEqual(e["offsets_per_site_and_grid_time"], 0.5 * 15 / 365.25)
        self.assertNotEqual(e["counts"]["real"], e0["counts"]["real"])
        for kind in ns.NEIGHBOURHOODS:
            self.assertGreater(e["thresholds"][kind]["C1H"][0], 1.3 * e0["thresholds"][kind]["C1H"][0])
        # copies with unit spread have next to none of the events of such fields; copies that
        # keep each site's values have at least as many
        row = self.by_row(got)[60, "regional", "all", 99.0]
        self.assertGreater(row["real_events"], 100)
        self.assertLess(row["n2_over_real"] or 0.0, 0.2)
        self.assertNotEqual(row["verdict"], "ok")
        out = os.path.join(self.tmp.name, "offsets_rank")
        rank = self.run_quiet(self.args + ["--out", out, "--lags", "60", "--offset-rate-per-year", "0.5",
                                           "--rescale", "rank"])
        self.assertEqual(rank["lags"]["60"]["counts"]["real"], got["lags"]["60"]["counts"]["real"])
        self.assertGreater(self.by_row(rank)[60, "regional", "all", 99.0]["n2_over_real"], 0.9)
        for bad in (["--offset-rate-per-year", "-1"], ["--offset-height", "5"], ["--offset-height", "5,3"],
                    ["--offset-height", "-1,3"], ["--offset-height", "a,b"]):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                self.script.main(self.args + ["--out", out] + bad)

    def test_copies_that_keep_the_values(self):
        self.assertEqual(self.summary["settings"]["rescale"], "unit")
        out = os.path.join(self.tmp.name, "rank")
        got = self.run_quiet(self.args + ["--out", out, "--lags", "14", "--rescale", "rank"])
        self.assertEqual(got["settings"]["rescale"], "rank")
        e, e0 = got["lags"]["14"], self.summary["lags"]["14"]
        self.assertEqual(e["counts"]["real"], e0["counts"]["real"])            # the same fields
        self.assertEqual(e["thresholds"], e0["thresholds"])
        self.assertNotEqual(e["counts"]["n2"], e0["counts"]["n2"])             # other copies
        # under Gaussian noise the two forms agree: about as many events as the fields
        r = self.by_row(got)[14, "regional", "all", 99.0]
        self.assertGreater(r["n2_over_real"], 0.75)
        self.assertLess(r["n2_over_real"], 1.35)
        self.assertGreater(r["n2_over_oracle"], 0.85)
        self.assertLess(r["n2_over_oracle"], 1.2)
        # complete coverage: the copy is the oracle copy in this form too
        full = os.path.join(self.tmp.name, "full_rank")
        lat, lon = lattice(6, 6)
        write_run(full, lat, lon, {60: 49353 + 15 * np.arange(292)},
                  lambda lag, grid: np.ones((len(lat), len(grid)), dtype=bool),
                  lambda lag, comp, shape: np.zeros(shape))
        got = self.run_quiet(["--run", full, "--realisations", "2", "--copies", "2", "--noise", "student",
                              "--rescale", "rank"])
        self.assertEqual(got["lags"]["60"]["counts"]["n2"], got["lags"]["60"]["counts"]["oracle"])
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(self.args + ["--out", out, "--rescale", "other"])

    def test_copies_with_phases_per_site(self):
        self.assertEqual(self.summary["settings"]["reference"], "n2")
        # noise without a part shared between sites, heavy-tailed: copies with independent phases
        # per site that keep each site's values have the events of the field; the oracle (the copy
        # of the complete field, with the gaps of the field) too. --rounds has no effect
        independent = ["--corr-length-km", "100", "--corr-share", "0", "--common-share", "0", "--noise", "student",
                       "--lags", "14", "--reference", "n1"]
        out = os.path.join(self.tmp.name, "n1")
        got = self.run_quiet(self.args + ["--out", out, "--rescale", "rank"] + independent)
        self.assertEqual(strict_json(os.path.join(out, "reference_check.json"))["settings"]["reference"], "n1")
        self.assertEqual(got["settings"]["own_share"], 1.0)
        for kind in ns.NEIGHBOURHOODS:
            r = self.by_row(got)[14, kind, "all", 99.0]
            self.assertGreater(r["real_events"], 1000)
            self.assertAlmostEqual(r["n2_over_real"], 1.0, delta=0.12)
            self.assertAlmostEqual(r["oracle_over_real"], 1.0, delta=0.12)
        again = self.run_quiet(self.args + ["--out", out, "--rescale", "rank", "--rounds", "0", "--force"]
                               + independent)
        self.assertEqual(again["lags"]["14"]["counts"], got["lags"]["14"]["counts"])
        # with unit spread the copies lose the tails of the sites: far too few events
        unit = self.run_quiet(self.args + ["--out", out + "_unit"] + independent)
        self.assertEqual(unit["lags"]["14"]["counts"]["real"], got["lags"]["14"]["counts"]["real"])
        self.assertLess(self.by_row(unit)[14, "regional", "all", 99.0]["n2_over_real"], 0.4)
        # noise shared between sites is not kept by these copies
        shared = self.run_quiet(self.args + ["--out", out + "_shared", "--lags", "14", "--reference", "n1",
                                             "--rescale", "rank"])
        self.assertEqual(shared["lags"]["14"]["counts"]["real"], self.summary["lags"]["14"]["counts"]["real"])
        self.assertLess(self.by_row(shared)[14, "regional", "all", 99.0]["n2_over_real"], 0.3)
        self.assertNotEqual(shared["lags"]["14"]["counts"]["n2"], self.summary["lags"]["14"]["counts"]["n2"])
        # ... nor by their oracle copies, which have phases per site too (an oracle with common
        # phases would have the events of the field)
        self.assertLess(self.by_row(shared)[14, "regional", "all", 99.0]["oracle_over_real"], 0.3)
        self.assertGreater(self.by_row(self.summary)[14, "regional", "all", 99.0]["oracle_over_real"], 0.8)

    def test_split_copies(self):
        out = os.path.join(self.tmp.name, "split")
        got = self.run_quiet(self.args + ["--out", out, "--lags", "14", "--rescale", "split"])
        stored = strict_json(os.path.join(out, "reference_check.json"))
        s = stored["settings"]
        self.assertEqual((s["rescale"], s["split_limit"], s["split_move"]), ("split", ref.SPLIT_LIMIT, "whole"))
        self.assertEqual(stored["settings"]["seed_lists"]["moves"], "[seed, 8, realisation, copy, lag]")
        self.assertIsNone(self.summary["settings"]["split_limit"])
        self.assertIsNone(self.summary["settings"]["split_move"])
        e, e0 = got["lags"]["14"], self.summary["lags"]["14"]
        self.assertEqual(e["counts"]["real"], e0["counts"]["real"])            # the same fields
        self.assertEqual(e["thresholds"], e0["thresholds"])
        self.assertNotEqual(e["counts"]["n2"], e0["counts"]["n2"])             # other copies
        # Gaussian noise has next to nothing beyond the limit: the level of the first form
        r, r0 = self.by_row(got)[14, "regional", "all", 99.0], self.by_row(self.summary)[14, "regional", "all", 99.0]
        self.assertAlmostEqual(r["n2_over_real"], r0["n2_over_real"], delta=0.06)
        self.assertAlmostEqual(r["oracle_over_real"], r0["oracle_over_real"], delta=0.06)
        # reproducible
        again = self.run_quiet(self.args + ["--out", out + "_again", "--lags", "14", "--rescale", "split"])
        self.assertEqual(again["lags"]["14"]["counts"], e["counts"])
        # the second treatment of the bulk: the same fields, other copies, the oracle copies of "split"
        censor = self.run_quiet(self.args + ["--out", out + "_censor", "--lags", "14", "--rescale", "split_censor"])
        s = censor["settings"]
        self.assertEqual((s["rescale"], s["split_limit"], s["split_move"]), ("split_censor", ref.SPLIT_LIMIT, "whole"))
        e2 = censor["lags"]["14"]
        self.assertEqual(e2["counts"]["real"], e["counts"]["real"])
        self.assertEqual(e2["counts"]["oracle"], e["counts"]["oracle"])
        self.assertNotEqual(e2["counts"]["n2"], e["counts"]["n2"])
        r2 = self.by_row(censor)[14, "regional", "all", 99.0]
        self.assertAlmostEqual(r2["n2_over_real"], r0["n2_over_real"], delta=0.06)
        # N1 has no gap completion: the second treatment is refused there
        with self.assertRaises(SystemExit), mock.patch("sys.stderr") as err:
            self.script.main(self.args + ["--out", out + "_n1c", "--lags", "14", "--rescale", "split_censor",
                                          "--reference", "n1"])
        self.assertIn("is for N2 copies only", "".join(c.args[0] for c in err.write.call_args_list))
        self.assertFalse(os.path.exists(out + "_n1c"))
        # complete coverage: the copy is the oracle copy in this form too
        full = os.path.join(self.tmp.name, "full_split")
        lat, lon = lattice(6, 6)
        write_run(full, lat, lon, {60: 49353 + 15 * np.arange(292)},
                  lambda lag, grid: np.ones((len(lat), len(grid)), dtype=bool),
                  lambda lag, comp, shape: np.zeros(shape))
        got = self.run_quiet(["--run", full, "--realisations", "2", "--copies", "2", "--noise", "student",
                              "--rescale", "split"])
        self.assertEqual(got["lags"]["60"]["counts"]["n2"], got["lags"]["60"]["counts"]["oracle"])
        # heavy-tailed noise without a shared part, phases per site: the split form runs
        independent = ["--corr-length-km", "100", "--corr-share", "0", "--common-share", "0", "--noise", "student",
                       "--lags", "14", "--reference", "n1"]
        ratio = {}
        for mode in ("unit", "split"):
            n1 = self.run_quiet(self.args + ["--out", os.path.join(self.tmp.name, "n1_" + mode), "--rescale", mode]
                                + independent)
            ratio[mode] = self.by_row(n1)[14, "regional", "all", 99.0]["n2_over_real"]
        self.assertTrue(0.0 < ratio["split"] < 1.5 and 0.0 < ratio["unit"] < 1.5)

    def test_one_form_of_copies_per_output_directory(self):
        out = os.path.join(self.tmp.name, "forms")
        args = self.args + ["--out", out, "--lags", "60"]
        first = self.run_quiet(args + ["--rescale", "rank"])
        stored = os.path.join(out, "reference_check.json")
        before = os.path.getmtime(stored)
        for other in (["--rescale", "unit"], ["--rescale", "split"], ["--rescale", "split_censor"],
                      ["--rescale", "split_residual"], ["--rescale", "rank", "--reference", "n1"], [],
                      # ... and every other setting: copies, seed, noise, levels, rule, lags, events
                      ["--rescale", "rank", "--copies", "3"], ["--rescale", "rank", "--seed", "6"],
                      ["--rescale", "rank", "--noise", "student"], ["--rescale", "rank", "--percentiles", "99,99.5"],
                      ["--rescale", "rank", "--min-ratio", "0.8"], ["--rescale", "rank", "--lags", "14,60"],
                      ["--rescale", "rank", "--regional-tail-df", "3"],
                      ["--rescale", "rank", "--inject-events", "2"]):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr") as err:
                self.script.main(args + other)
            self.assertIn("holds a check made with other settings",
                          "".join(c.args[0] for c in err.write.call_args_list))
        self.assertEqual(os.path.getmtime(stored), before)        # nothing was written
        self.assertEqual(self.script.settings_changed({"a": 1, "b": [1.0, 2.0], "own_share": 0.3, "c": None},
                                                      {"a": 1, "b": (1, 2), "own_share": 0.4, "d": None}), ["c", "d"])
        self.assertEqual(strict_json(stored)["settings"]["rescale"], "rank")
        # the same form again is no problem; another form needs --force
        again = self.run_quiet(args + ["--rescale", "rank"])
        self.assertEqual(again["lags"]["60"]["counts"], first["lags"]["60"]["counts"])
        forced = self.run_quiet(args + ["--force"])
        self.assertEqual(forced["settings"]["rescale"], "unit")
        self.assertEqual(forced["lags"]["60"]["counts"], self.summary["lags"]["60"]["counts"])
        self.assertEqual(strict_json(stored)["settings"]["rescale"], "unit")
        # a split form stored with another kind of move (as before whole moves) counts as another form
        self.run_quiet(args + ["--rescale", "split", "--force"])
        with open(stored, encoding="utf-8") as f:
            old = json.load(f)
        del old["settings"]["split_move"]
        with open(stored, "w", encoding="utf-8") as f:
            json.dump(old, f)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr") as err:
            self.script.main(args + ["--rescale", "split"])
        self.assertIn("holds a check made with other settings", "".join(c.args[0] for c in err.write.call_args_list))

    def test_injected_events_option(self):
        e0 = self.summary["lags"]["60"]
        self.assertEqual(self.summary["settings"]["inject_events"], 0)
        self.assertEqual(self.summary["settings"]["seed_lists"]["injected_events"], "[seed, 9, realisation, lag]")
        self.assertNotIn("injected", e0)
        self.assertNotIn("gain_rows", self.summary)
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "reference_check", "event_gain.csv")))
        # with events: the part without them is what it is without the option
        out = os.path.join(self.tmp.name, "inject")
        args = self.args + ["--out", out, "--lags", "60"]
        got = self.run_quiet(args + ["--inject-events", "4", "--inject-height", "5", "--inject-radius-km", "50",
                                     "--inject-duration-lags", "2"])
        stored = strict_json(os.path.join(out, "reference_check.json"))
        s = stored["settings"]
        self.assertEqual((s["inject_events"], s["inject_height"], s["inject_radius_km"], s["inject_duration_lags"]),
                         (4, 5.0, 50.0, 2.0))
        e = stored["lags"]["60"]
        self.assertEqual(e["counts"], e0["counts"])
        self.assertEqual(e["thresholds"], e0["thresholds"])
        plain_rows = [r for r in self.summary["rows"] if r["lag"] == 60]
        self.assertEqual(stored["rows"], json.loads(json.dumps(plain_rows)))
        inj = e["injected"]
        self.assertEqual((inj["events_per_realisation"], inj["duration_grid_times"]), (4, 8))
        changed = np.array(inj["valid_values_changed_per_realisation_and_component"])
        self.assertEqual(changed.shape, (3, 3))
        self.assertTrue((changed > 4 * 8).all())                   # more than the centre sites alone
        self.assertEqual(sorted(inj["counts"]), ["n2", "real"])
        for field, copies in (("real", 1), ("n2", 2)):
            for stream, c in inj["counts"][field].items():
                self.assertEqual(np.array(c).shape, (3, copies, 2, 2))
                self.assertNotEqual(c, e["counts"][field][stream])
        # the table of the gain
        with open(os.path.join(out, "event_gain.csv"), newline="") as f:
            table = list(csv.DictReader(f))
        self.assertEqual(tuple(table[0].keys()), self.script.GAIN_COLUMNS)
        self.assertEqual(len(table), 2 * 5 * 2)                    # kinds x (4 statistics + all) x levels
        self.assertEqual(len(stored["gain_rows"]), len(table))
        by = {(r["lag"], r["neighbourhood"], r["statistic"], r["percentile"]): r for r in got["gain_rows"]}
        plain = self.by_row(self.summary)
        for key, r in by.items():
            self.assertEqual(r["field_events"], plain[key]["real_events"])
            self.assertAlmostEqual(r["gain_field"], r["field_events_injected"] - r["field_events"])
            self.assertAlmostEqual(r["gain_copies"], r["copy_events_injected"] - r["copy_events"])
        r = by[60, "regional", "all", 99.0]
        self.assertNotEqual(r["field_events_injected"], r["field_events"])
        if r["gain_copies_over_gain_field"] is not None:
            self.assertAlmostEqual(r["gain_copies_over_gain_field"], r["gain_copies"] / r["gain_field"])
        self.assertAlmostEqual(r["copy_events"], plain[60, "regional", "all", 99.0]["n2_over_real"] * r["field_events"])
        # reproducible; no events: no table, an earlier one is removed, the result is that without the option
        again = self.run_quiet(args + ["--inject-events", "4", "--inject-height", "5", "--inject-radius-km", "50",
                                       "--inject-duration-lags", "2"])
        self.assertEqual(again["lags"]["60"]["injected"], got["lags"]["60"]["injected"])
        none = self.run_quiet(args + ["--inject-events", "0", "--inject-height", "7", "--inject-radius-km", "10",
                                      "--force"])
        self.assertFalse(os.path.exists(os.path.join(out, "event_gain.csv")))
        self.assertNotIn("injected", none["lags"]["60"])
        self.assertEqual(none["lags"]["60"]["counts"], e0["counts"])
        self.assertEqual(none["rows"], got["rows"])
        for bad in (["--inject-events", "-1"], ["--inject-radius-km", "-1"], ["--inject-duration-lags", "0"]):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                self.script.main(args + bad)

    def test_split_residual_copies(self):
        out = os.path.join(self.tmp.name, "residual")
        args = self.args + ["--out", out, "--lags", "60"]
        seen = []
        n2_copy = self.script.ref.n2_copy

        def recording(arrays, model, seed, out_arrays, rounds=self.script.ref.COMPLETION_ROUNDS, rescale="unit",
                      **kwargs):
            seen.append((rescale, model.residual is not None, list(kwargs["move_seed"])))
            return n2_copy(arrays, model, seed, out_arrays, rounds, rescale, **kwargs)

        with mock.patch.object(self.script.ref, "n2_copy", recording):
            got = self.run_quiet(args + ["--rescale", "split_residual"])
        self.assertEqual([x[:2] for x in seen], [("split_residual", True)] * 6)
        self.assertEqual([x[2] for x in seen], [[5, 8, r, k, 60] for r in range(3) for k in range(2)])
        s = strict_json(os.path.join(out, "reference_check.json"))["settings"]
        self.assertEqual((s["rescale"], s["split_move"], s["split_limit"]), ("split_residual", "residual", 3.0))
        censor = self.run_quiet(args + ["--rescale", "split_censor", "--force"])
        self.assertEqual(censor["settings"]["split_move"], "whole")
        e, c = got["lags"]["60"]["counts"], censor["lags"]["60"]["counts"]
        self.assertEqual((e["real"], e["oracle"]), (c["real"], c["oracle"]))     # the oracle is "split" for both
        self.assertNotEqual(e["n2"], c["n2"])
        for kind in ns.NEIGHBOURHOODS:
            self.assertAlmostEqual(self.by_row(got)[60, kind, "all", 99.0]["n2_over_real"], 1.0, delta=0.3)
        # without rounds of completion the form still has its gap model
        zero = self.run_quiet(args + ["--rescale", "split_residual", "--rounds", "0", "--force"])
        self.assertNotEqual(zero["lags"]["60"]["counts"]["n2"], e["n2"])
        with self.assertRaises(SystemExit), mock.patch("sys.stderr") as err:
            self.script.main(args + ["--rescale", "split_residual", "--reference", "n1", "--force"])
        self.assertIn("is for N2 copies only", "".join(c.args[0] for c in err.write.call_args_list))

    def test_limit_model_option(self):
        s0 = self.summary["settings"]
        self.assertEqual((s0["regional_tail_df"], s0["limit_model"], s0["regional_tail_regions"]), (0.0, False, None))
        self.assertEqual(s0["seed_lists"]["regional_scale"], "[seed, 10, realisation, lag]")
        out = os.path.join(self.tmp.name, "limit")
        got = self.run_quiet(self.args + ["--out", out, "--lags", "60", "--regional-tail-df", "3"])
        s = strict_json(os.path.join(out, "reference_check.json"))["settings"]
        self.assertEqual((s["regional_tail_df"], s["limit_model"], s["regional_tail_regions"]),
                         (3.0, True, "quadrants"))
        self.assertNotEqual(got["lags"]["60"]["counts"]["real"], self.summary["lags"]["60"]["counts"]["real"])
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(self.args + ["--out", out, "--regional-tail-df", "-1"])

    def test_copies_of_the_field_with_events_are_paired(self):
        # events of height zero change nothing: the copies of the field "with events" are made with
        # the phases and moves of the copies of the field without them, and give the same counts
        out = os.path.join(self.tmp.name, "paired")
        args = self.args + ["--out", out, "--lags", "60", "--rescale", "split_censor", "--inject-events", "4"]
        seen = []
        n2_copy = self.script.ref.n2_copy

        def recording(arrays, model, seed, out_arrays, *a, **kwargs):
            seen.append((tuple(seed), tuple(kwargs["move_seed"])))
            return n2_copy(arrays, model, seed, out_arrays, *a, **kwargs)

        with mock.patch.object(self.script.ref, "n2_copy", recording):
            got = self.run_quiet(args + ["--inject-height", "0"])
        e = got["lags"]["60"]
        self.assertEqual(e["injected"]["counts"]["real"], e["counts"]["real"])
        self.assertEqual(e["injected"]["counts"]["n2"], e["counts"]["n2"])
        for r in got["gain_rows"]:
            self.assertEqual((r["gain_field"], r["gain_copies"]), (0.0, 0.0))
        # per realisation: the copies without events, then the same seeds for those with events;
        # moves from their own stream, one list per realisation and copy
        want = [((5, 5, r, k, 60), (5, 8, r, k, 60)) for r in range(3) for _ in range(2) for k in range(2)]
        self.assertEqual(seen, want)
        self.assertEqual(len(set(seen)), 6)
        self.assertEqual(self.script.MOVE_STREAM, 8)
        self.assertNotEqual(self.script.MOVE_STREAM, self.script.ref.MOVE_KIND)   # not those of the network stage

    def test_recall_option(self):
        script = self.script
        for bad in (["--recall"], ["--recall", "--recall-events-series", "2"],
                    ["--inject-events", "4", "--recall-events-series", "2"],
                    ["--inject-events", "4", "--recall", "--recall-events-series", "4"],
                    ["--inject-events", "4", "--recall", "--recall-events-series", "0"],
                    ["--inject-events", "4", "--recall", "--percentiles", "99"]):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                script.main(self.args + ["--out", os.path.join(self.tmp.name, "bad")] + bad)
        self.assertEqual((self.summary["settings"]["recall"], self.summary["settings"]["recall_min_sites"],
                          self.summary["settings"]["recall_drop_allowed"]), (False, 3, 0.02))
        self.assertNotIn("recall_rows", self.summary)
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "reference_check", "event_recall.csv")))
        inject = ["--lags", "60", "--inject-events", "6", "--inject-height", "5", "--inject-radius-km", "50",
                  "--inject-duration-lags", "2"]
        out0, out = os.path.join(self.tmp.name, "recall0"), os.path.join(self.tmp.name, "recall")
        plain = self.run_quiet(self.args + ["--out", out0] + inject)
        self.assertFalse(os.path.exists(os.path.join(out0, "event_recall.csv")))
        # the run with the option, with everything it looks at recorded
        seen = {"fields": [], "sites": [], "draws": []}
        count_field, event_sites, draw_events = script.count_field, script.event_sites, script.draw_events

        def counting(field, neighbourhoods, levels, grid, lag, chunk=None, tables_out=None):
            got = count_field(field, neighbourhoods, levels, grid, lag, chunk, tables_out)
            if tables_out is not None:
                seen["fields"].append((np.isfinite(np.asarray(field[0])),
                                       {k: {name: np.array(t[name]) for name in ("site", "t", "value")}
                                        for k, t in tables_out.items()}))
            return got

        def sites_of(xyz, site, radius_km):
            seen["sites"].append(event_sites(xyz, site, radius_km))
            return seen["sites"][-1]

        def drawing(*a):
            seen["draws"].append(draw_events(*a))
            return seen["draws"][-1]

        with mock.patch.object(script, "count_field", counting), mock.patch.object(script, "event_sites", sites_of), \
                mock.patch.object(script, "draw_events", drawing):
            got = self.run_quiet(self.args + ["--out", out, "--recall"] + inject)
        # nothing else changes
        for key in ("rows", "gain_rows"):
            self.assertEqual(got[key], plain[key])
        self.assertEqual({k: v for k, v in got["lags"]["60"].items() if k not in ("seconds", "recall_events_used")},
                         {k: v for k, v in plain["lags"]["60"].items() if k != "seconds"})
        with open(os.path.join(out, "event_recall.csv"), newline="") as f:
            table = list(csv.DictReader(f))
        self.assertEqual(tuple(table[0].keys()), script.RECALL_COLUMNS)
        self.assertEqual(len(table), 2 * 5)                        # kinds x (4 statistics + all), one level
        self.assertEqual(len(strict_json(os.path.join(out, "reference_check.json"))["recall_rows"]), len(table))
        # the same numbers from a plain computation on the recorded detections
        n_real, n_copies, duration = 3, 2, got["lags"]["60"]["injected"]["duration_grid_times"]
        self.assertEqual(len(seen["fields"]), n_real * 2 * (1 + n_copies))
        # inject_events and the recall both ask for the sites: one list per realisation is enough
        sites = seen["sites"][1::2]
        self.assertEqual((len(sites), len(seen["draws"])), (n_real, n_real))
        hits, used = {}, []
        fields = [seen["fields"][6 * r:6 * r + 6] for r in range(n_real)]
        for r in range(n_real):
            centre, start = seen["draws"][r]
            valid_e = fields[r][3][0]
            used.append([int(valid_e[rows, t0].sum()) >= 3 for rows, t0 in zip(sites[r], start.tolist())])
            for stream, t in fields[r][3][1].items():
                best = []
                for rows, t0 in zip(sites[r], start.tolist()):
                    values = [float(v) for i, tt, v in zip(t["site"], t["t"], t["value"])
                              if i in set(rows.tolist()) and t0 <= tt < t0 + duration]
                    best.append(max(values) if values else -np.inf)
                hits.setdefault(stream, []).append(best)
        self.assertEqual(got["lags"]["60"]["recall_events_used"], {"6": int(np.sum(used))})
        self.assertGreater(int(np.sum(used)), 12)
        by = {(r["neighbourhood"], r["statistic"]): r for r in got["recall_rows"]}
        n_defined = 0
        for (kind, stat), row in by.items():
            self.assertEqual((row["lag"], row["percentile"], row["events_per_field"], row["events_used"]),
                             (60, 99.9, 6, int(np.sum(used))))
            if stat == "all":
                continue
            stream = "%s_%s" % (kind, stat)
            level = got["lags"]["60"]["thresholds"][kind][stat][1]
            K = np.mean([(fields[r][0][1][stream]["value"] > level).sum() for r in range(n_real)])
            self.assertAlmostEqual(row["false_alarms_per_field"], K)
            maxima = np.array([h for r in range(n_real) for h, u in zip(hits[stream][r], used[r]) if u])
            self.assertAlmostEqual(row["recall_field_level"], float((maxima > level).mean()))
            for tag, first in (("plain", 1), ("with_events", 4)):
                pool = np.sort(np.concatenate([fields[r][first + k][1][stream]["value"]
                                               for r in range(n_real) for k in range(n_copies)]))[::-1]
                k = int(np.floor(K * n_real * n_copies))
                if k >= len(pool):
                    self.assertIsNone(row["level_" + tag])
                    continue
                self.assertAlmostEqual(row["level_" + tag], float(pool[k]), places=6)
                self.assertLessEqual(float((pool > pool[k]).sum()) / (n_real * n_copies), K)
                self.assertAlmostEqual(row["recall_" + tag], float((maxima > pool[k]).mean()))
                self.assertAlmostEqual(row["false_alarm_factor_" + tag],
                                       np.mean([(fields[r][0][1][stream]["value"] > pool[k]).sum()
                                                for r in range(n_real)]) / K)
                n_defined += 1
            if row["recall_drop"] is not None:
                self.assertAlmostEqual(row["recall_drop"], row["recall_plain"] - row["recall_with_events"])
                self.assertIn(row["criterion"], ("met", "fail", "not_determined"))
                self.assertEqual(row["criterion"], script.recall_criterion(
                    row["recall_drop"], row["recall_drop_se"], row["false_alarm_factor_plain"],
                    row["false_alarm_factor_with_events"], row["events_used"]))
        self.assertGreaterEqual(n_defined, 12)
        # a series of event densities: the first rows are those of the run without it
        series = self.run_quiet(self.args + ["--out", out, "--recall", "--recall-events-series", "2,12", "--force"]
                                + inject)
        self.assertEqual(series["gain_rows"], got["gain_rows"])
        self.assertEqual(series["lags"]["60"]["injected"], got["lags"]["60"]["injected"])
        self.assertEqual([r["events_per_field"] for r in series["recall_rows"]], [6] * 10 + [2] * 10 + [12] * 10)
        self.assertEqual(series["recall_rows"][:10], got["recall_rows"])
        self.assertEqual(sorted(series["lags"]["60"]["recall_events_used"]), ["12", "2", "6"])
        self.assertEqual(series["rows"], plain["rows"])


    def test_mixture_option(self):
        script = self.script
        base = self.args + ["--lags", "60"]
        s0 = self.summary["settings"]
        self.assertEqual((s0["b_fraction"], s0["b_df"], s0["threshold_fields"], s0["iterate"]), (None, None, 1, False))
        self.assertEqual(s0["seed_lists"]["b_sites_and_scales"], "[seed, 11, realisation, lag]")
        zero = self.run_quiet(base + ["--out", os.path.join(self.tmp.name, "b0"), "--b-fraction-h", "0"])
        self.assertEqual(zero["lags"]["60"]["counts"], self.summary["lags"]["60"]["counts"])
        out = os.path.join(self.tmp.name, "b1")
        mixed = self.run_quiet(base + ["--out", out, "--b-fraction-h", "0.5", "--b-fraction-u", "0.25"])
        s = strict_json(os.path.join(out, "reference_check.json"))["settings"]
        self.assertEqual((s["b_fraction"], s["b_df"], s["limit_model"]), ({"60": {"H": 0.5, "U": 0.25}}, 8.0, False))
        self.assertNotEqual(mixed["lags"]["60"]["counts"]["real"], self.summary["lags"]["60"]["counts"]["real"])
        pure = self.run_quiet(base + ["--out", os.path.join(self.tmp.name, "b2"), "--b-fraction-h", "1",
                                      "--b-fraction-u", "1"])
        self.assertTrue(pure["settings"]["limit_model"])
        # the fractions from the result file of the additivity diagnostic, per lag
        path = os.path.join(self.tmp.name, "T010_result.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"14": {"class": {"H": {"class": "additive"}, "U": {"class": "additive"}}},
                       "60": {"class": {"H": {"class": "mixed", "mix_fraction_upper": 0.5},
                                        "U": {"class": "mixed", "mix_fraction_upper": 0.25}}}}, f)
        from_file = self.run_quiet(self.args + ["--out", os.path.join(self.tmp.name, "b3"), "--b-fraction-file", path])
        self.assertEqual(from_file["settings"]["b_fraction"], {"14": {"H": 0.0, "U": 0.0}, "60": {"H": 0.5, "U": 0.25}})
        self.assertEqual(from_file["lags"]["60"]["counts"], mixed["lags"]["60"]["counts"])
        self.assertEqual(from_file["lags"]["14"]["counts"], self.summary["lags"]["14"]["counts"])
        for bad in (["--b-fraction-h", "1.5"], ["--b-fraction-file", path, "--b-fraction-u", "0.1"],
                    ["--b-fraction-file", os.path.join(self.tmp.name, "missing.json")], ["--b-df", "2"]):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                script.main(base + ["--out", os.path.join(self.tmp.name, "bad")] + bad)

    def test_thresholds_from_several_fields(self):
        script = self.script
        seen = []
        percentile_values = script.percentile_values

        def recording(*a, **kw):
            seen.append(percentile_values(*a, **kw))
            return seen[-1]

        with mock.patch.object(script, "percentile_values", recording):
            got = self.run_quiet(self.args + ["--out", os.path.join(self.tmp.name, "thr"), "--lags", "60",
                                              "--threshold-fields", "3", "--percentiles", "99,99.9"])
        self.assertEqual(len(seen), 3)
        for kind in ns.NEIGHBOURHOODS:
            for stat, thr in got["lags"]["60"]["thresholds"][kind].items():
                want = np.percentile(np.concatenate([d[kind][stat] for d in seen]).astype(np.float64), [99, 99.9])
                np.testing.assert_allclose(thr, want, rtol=1e-6)
        # the first field is the one of the single-field thresholds, and the fields are made again
        self.assertEqual(self.summary["lags"]["60"]["thresholds"],
                         {k: {st: script.levels_of_values(seen[:1], [99, 99.9])[k][st].tolist() for st in d}
                          for k, d in self.summary["lags"]["60"]["thresholds"].items()})
        levels = {k: {st: np.array(v) for st, v in d.items()} for k, d in got["lags"]["60"]["thresholds"].items()}
        with mock.patch.object(script, "percentile_levels", lambda *a, **kw: levels):
            same = self.run_quiet(self.args + ["--out", os.path.join(self.tmp.name, "thr1"), "--lags", "60"])
        self.assertEqual(same["lags"]["60"]["counts"], got["lags"]["60"]["counts"])
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            script.main(self.args + ["--out", os.path.join(self.tmp.name, "bad"), "--threshold-fields", "0"])

    def test_iterated_reference(self):
        script = self.script
        base = self.args + ["--lags", "60"]
        for bad in (["--rescale", "split_censor"], ["--reference", "n1"], ["--rounds", "0"],
                    ["--iterate-percentile", "100"], ["--iterate-percentile", "99"], ["--iterate-margin-lags", "-1"]):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                script.main(base + ["--out", os.path.join(self.tmp.name, "bad"), "--iterate"] + bad)
        # without detections above the first-pass level nothing is masked, and the copies are those of
        # the single pass
        with mock.patch.object(script, "first_pass_levels",
                               lambda values, cells, p, n, floors: {s: np.inf for s in floors}):
            none = self.run_quiet(base + ["--out", os.path.join(self.tmp.name, "it0"), "--iterate"])
        self.assertEqual(none["lags"]["60"]["counts"], self.summary["lags"]["60"]["counts"])
        self.assertEqual(none["lags"]["60"]["iterate"]["masked_fraction"]["plain"], [0.0, 0.0, 0.0])
        # with them: what is masked is the stated set, the copies keep the pattern of the field
        seen = {"levels": [], "masks": [], "copies": []}
        first_pass_levels, detection_mask, n2_copy = script.first_pass_levels, script.detection_mask, script.ref.n2_copy

        def levels_of(values, cells, p, n, floors):
            seen["levels"].append((values, cells, p, n, floors, first_pass_levels(values, cells, p, n, floors)))
            return seen["levels"][-1][-1]

        def mask_of(tables, levels, neighbourhoods, margin, shape):
            hit = detection_mask(tables, levels, neighbourhoods, margin, shape)
            seen["masks"].append(({k: {n: np.array(t[n]) for n in ("site", "t", "value")} for k, t in tables.items()},
                                  dict(levels), margin, hit, neighbourhoods))
            return hit

        def copying(arrays, model, seed, out, *a, **kw):
            got = n2_copy(arrays, model, seed, out, *a, **kw)
            seen["copies"].append((np.isnan(np.asarray(arrays[0])), None if kw.get("like") is None
                                   else np.isnan(np.asarray(kw["like"][0])), np.isnan(np.asarray(out[0]))))
            return got

        out = os.path.join(self.tmp.name, "it")
        with mock.patch.object(script, "first_pass_levels", levels_of), \
                mock.patch.object(script, "detection_mask", mask_of), mock.patch.object(script.ref, "n2_copy", copying):
            got = self.run_quiet(base + ["--out", out, "--iterate", "--iterate-percentile", "99.5",
                                         "--iterate-margin-lags", "1"])
        s = strict_json(os.path.join(out, "reference_check.json"))
        self.assertEqual((s["settings"]["iterate"], s["settings"]["iterate_percentile"],
                          s["settings"]["iterate_margin_lags"]), (True, 99.5, 1.0))
        e = got["lags"]["60"]
        self.assertEqual(e["counts"]["real"], self.summary["lags"]["60"]["counts"]["real"])
        self.assertEqual(e["counts"]["oracle"], self.summary["lags"]["60"]["counts"]["oracle"])
        self.assertNotEqual(e["counts"]["n2"], self.summary["lags"]["60"]["counts"]["n2"])
        margin = e["iterate"]["margin_grid_times"]
        self.assertEqual(margin, e["noise_width_grid_times"])
        fractions = e["iterate"]["masked_fraction"]["plain"]
        self.assertEqual(len(fractions), 3)
        self.assertTrue(all(0 < f < 0.5 for f in fractions))
        self.assertLess(e["iterate"]["first_pass_levels_at_the_floor"][0], e["iterate"]["first_pass_levels_at_the_floor"][1])
        # per realisation: two first-pass copies (no pattern), then two copies of the masked field with
        # the pattern of the field
        self.assertEqual(len(seen["copies"]), 3 * 4)
        for r in range(3):
            first, second = seen["copies"][4 * r:4 * r + 2], seen["copies"][4 * r + 2:4 * r + 4]
            for nan_in, like, nan_out in first:
                self.assertIsNone(like)
                np.testing.assert_array_equal(nan_out, nan_in)
            for nan_in, like, nan_out in second:
                np.testing.assert_array_equal(nan_out, like)               # the pattern of the field
                self.assertGreater(int((nan_in & ~like).sum()), 0)         # the masked values
            values, cells, p, n, floors, levels = seen["levels"][r]
            self.assertEqual((p, n), (99.5, 2))
            self.assertEqual(cells, e["iterate"]["statistic_cells"])
            for stream, lst in values.items():
                self.assertEqual(len(lst), 2)
                v = np.sort(np.concatenate(lst))[::-1]
                k = int(np.floor(0.5 * cells[stream] * 2 / 100.0 + 1e-9))
                self.assertEqual(levels[stream], float(v[k]) if k < len(v) else floors[stream])
            tables, used, m, hit, neighbourhoods = seen["masks"][r]
            self.assertEqual((used, m), (levels, margin))
            want = np.zeros_like(hit)
            for stream, t in tables.items():
                kind = stream.split("_")[0]
                members = neighbourhoods[kind].members
                for site, tt, value in zip(t["site"], t["t"], t["value"]):
                    if value > levels[stream]:
                        rows = [int(site)] + [int(j) for j in members[site] if j >= 0]
                        want[rows, max(0, tt - margin):tt + margin + 1] = True
            np.testing.assert_array_equal(hit, want)
            masked_in = seen["copies"][4 * r + 2][0]
            valid = ~seen["copies"][4 * r + 2][1]
            np.testing.assert_array_equal(masked_in, ~valid | hit)


    def test_normal_scores_option(self):
        script = self.script
        base = self.args + ["--lags", "14"]
        for bad in (["--score", "site", "--iterate"], ["--score", "rank"]):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                script.main(base + ["--out", os.path.join(self.tmp.name, "bad")] + bad)
        self.assertNotIn("score", self.summary["settings"])          # absent without scores
        # with the identity in place of the scores the run is the run without them: the scores
        # enter only through the one transform, applied to every field and copy that is counted
        seen = []

        def identity(arrays, variant, out=None, **kw):
            seen.append(variant)
            for a, o in zip(arrays, out):
                o[...] = a
            return out

        with mock.patch.object(script.sc, "normal_scores", identity):
            same = self.run_quiet(base + ["--out", os.path.join(self.tmp.name, "score_id"), "--score", "site"])
        self.assertEqual(set(seen), {"site"})
        self.assertGreaterEqual(len(seen), 3 * (1 + 2 + 2))             # per realisation: field, copies, oracle
        for key in ("counts", "thresholds"):
            self.assertEqual(same["lags"]["14"][key], self.summary["lags"]["14"][key])
        # the scores themselves: settings recorded, other counts, copies at about the level of the field
        for variant, clip in (("site", 3.0), ("pooled", 4.0)):
            out = os.path.join(self.tmp.name, "score_" + variant)
            got = self.run_quiet(base + ["--out", out, "--score", variant])
            s = strict_json(os.path.join(out, "reference_check.json"))["settings"]
            self.assertEqual((s["score"], s["score_clip"], s["score_min_values"]), (variant, clip, 30))
            self.assertNotEqual(got["lags"]["14"]["counts"]["real"], self.summary["lags"]["14"]["counts"]["real"])
            by = {(r["lag"], r["neighbourhood"], r["statistic"], r["percentile"]): r for r in got["rows"]}
            r = by[14, "regional", "all", 99.0]
            self.assertEqual(r["verdict"], "ok", msg=variant)
            self.assertGreater(r["n2_over_real"], 0.6, msg=variant)
            self.assertLess(r["n2_over_real"], 1.6, msg=variant)
        # with injected events and their recall
        got = self.run_quiet(self.args + ["--lags", "60", "--out", os.path.join(self.tmp.name, "score_recall"),
                                          "--score", "pooled", "--inject-events", "6", "--inject-height", "5",
                                          "--inject-radius-km", "50", "--inject-duration-lags", "2", "--recall"])
        self.assertTrue(got["recall_rows"])


    def test_gap_members_option(self):
        script = self.script
        base = self.args + ["--lags", "14"]
        self.assertNotIn("gap_members", self.summary["settings"])    # absent by default
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            script.main(base + ["--out", os.path.join(self.tmp.name, "gap_bad"), "--gap-members", "all"])
        # the members handed to the gap model are those of reference.gap_members, and with the
        # regional lists in their place the run is the default run
        seen = []
        real_fit = script.ref.fit_gap_model

        def spy(arrays, members, **kw):
            seen.append(np.array(members))
            return real_fit(arrays, members, **kw)

        def regional(xyz, regional_members, mode="regional"):
            self.assertEqual(mode, "radius")
            return np.asarray(regional_members)

        with mock.patch.object(script.ref, "fit_gap_model", spy),                 mock.patch.object(script.ref, "gap_members", regional):
            same = self.run_quiet(base + ["--out", os.path.join(self.tmp.name, "gap_id"), "--gap-members", "radius"])
        self.assertTrue(seen)
        for key in ("counts", "thresholds"):
            self.assertEqual(same["lags"]["14"][key], self.summary["lags"]["14"][key])
        seen.clear()
        out = os.path.join(self.tmp.name, "gap_radius")
        with mock.patch.object(script.ref, "fit_gap_model", spy):
            got = self.run_quiet(base + ["--out", out, "--gap-members", "radius"])
        s = strict_json(os.path.join(out, "reference_check.json"))["settings"]
        self.assertEqual((s["gap_members"], s["gap_radius_km"], s["gap_max_members"]), ("radius", 300.0, 60))
        self.assertTrue(seen)
        self.assertEqual(seen[0].shape[1], 60)
        self.assertEqual(got["lags"]["14"]["counts"]["real"], self.summary["lags"]["14"]["counts"]["real"])


class TestRecall(unittest.TestCase):
    """The recall of injected events at the level of the copies, on numbers small enough to follow."""

    @classmethod
    def setUpClass(cls):
        scripts = os.path.abspath(os.path.join(ROOT, "scripts"))
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        cls.script = importlib.import_module("lineA_reference_check")

    def test_event_sites_and_maxima(self):
        lat, lon = lattice(5, 5)                                  # 20 km apart; site 12 is the middle
        xyz = ns.unit_vectors(lat, lon)
        rows = self.script.event_sites(xyz, [12, 0], 25.0)
        np.testing.assert_array_equal(rows[0], [7, 11, 12, 13, 17])
        np.testing.assert_array_equal(rows[1], [0, 1, 5])
        self.assertEqual(self.script.event_sites(xyz, [], 25.0), [])
        table = {"site": np.array([12, 7, 3, 12, 0, 5, 5]), "t": np.array([10, 12, 11, 13, 4, 30, 33]),
                 "value": np.array([4.0, 6.0, 9.0, 8.0, 5.0, 2.0, 7.0])}
        best = self.script.event_maxima({"a": table, "b": {k: v[:0] for k, v in table.items()}}, rows, [10, 30], 3)
        # event 0: sites 7..17 at times 10..12 (the 9 is at another site, the 8 too late);
        # event 1: sites 0, 1, 5 at times 30..32 (the 7 is too late)
        np.testing.assert_array_equal(best["a"], [6.0, 2.0])
        np.testing.assert_array_equal(best["b"], [-np.inf, -np.inf])

    def test_level_of_copies(self):
        values, owner = self.script.pooled([[np.array([5.0, 1.0]), np.array([4.0])],
                                            [np.array([3.0, 6.0]), np.zeros(0)]])
        np.testing.assert_array_equal(values, [6.0, 5.0, 4.0, 3.0, 1.0])
        np.testing.assert_array_equal(owner, [1, 0, 0, 1, 0])
        level = self.script.level_of_copies
        # 4 copies: at most 0.5 per copy = at most 2 above the level -> the third largest value
        self.assertEqual(level(values, owner, 0.5, 4), 4.0)
        self.assertEqual(level(values, owner, 0.0, 4), 6.0)
        self.assertEqual(level(values, owner, 0.74, 4), 4.0)
        self.assertEqual(level(values, owner, 0.75, 4), 3.0)
        self.assertTrue(math.isnan(level(values, owner, 1.25, 4)))          # the copies have too few values
        self.assertEqual(level(values, owner, 0.5, 2, leave_out=1), 4.0)   # of 5, 4, 1: the second
        self.assertEqual(level(values, owner, 0.5, 2, leave_out=0), 3.0)
        self.assertEqual(self.script.pooled([])[0].shape, (0,))

    def test_recall_of_a_stream(self):
        plain = [np.array([1.0, 2.0, 9.0, 9.5]), np.array([1.5, 8.0, 3.0])]          # above 7: 2 and 1 -> K = 1.5
        copies_plain = self.script.pooled([[np.array([7.5, 6.0, 2.0])], [np.array([5.0, 4.0])]])
        copies_events = self.script.pooled([[np.array([9.0, 8.5, 2.0])], [np.array([8.2, 4.0])]])
        maxima = [np.array([5.5, 8.4, 20.0]), np.array([6.5, -np.inf])]
        used = [np.array([True, True, False]), np.array([True, True])]
        res = self.script.recall_of_stream(7.0, plain, copies_plain, copies_events, maxima, used, 1)
        self.assertEqual((res["K"], res["events_used"]), (1.5, 4))
        self.assertEqual(res["recall_field_level"], 0.25)
        # 2 copies x 1.5 = 3 allowed above the level: the fourth largest value of the copies
        self.assertEqual((res["level_plain"], res["level_with_events"]), (4.0, 4.0))
        self.assertEqual((res["recall_plain"], res["recall_with_events"], res["drop"]), (0.75, 0.75, 0.0))
        self.assertAlmostEqual(res["factor_plain"], 1.5 / 1.5)             # above 4: 2 and 1 of the plain fields
        # with one realisation left out: K = 1 (2), one copy -> the second (third) largest of its copy
        first, second = res["parts"]
        self.assertEqual((first["K"], first["level_plain"], first["level_with_events"]), (1.0, 4.0, 4.0))
        self.assertEqual((second["K"], second["level_plain"], second["level_with_events"]), (2.0, 2.0, 2.0))
        self.assertEqual((first["recall_plain"], second["recall_plain"]), (0.5, 1.0))
        self.assertAlmostEqual(res["recall_plain_se"], math.sqrt(0.5 * 2 * 0.25 ** 2))
        self.assertEqual(res["drop_se"], 0.0)
        # copies that carry the events: a higher level, and events are lost
        copies_events = self.script.pooled([[np.array([9.0, 8.5, 8.4, 8.3])], [np.array([8.2, 4.0])]])
        res = self.script.recall_of_stream(7.0, plain, copies_plain, copies_events, maxima, used, 1)
        self.assertEqual((res["level_with_events"], res["recall_with_events"], res["drop"]), (8.3, 0.25, 0.5))
        self.assertAlmostEqual(res["factor_with_events"], 1.0 / 1.5)      # above 8.3: 2 and 0
        # too few values in the copies: no level, no recall; one realisation: no spread
        res = self.script.recall_of_stream(0.5, plain, copies_plain, copies_events, maxima, used, 1)
        self.assertTrue(math.isnan(res["level_plain"]) and math.isnan(res["recall_plain"]) and math.isnan(res["drop"]))
        res = self.script.recall_of_stream(7.0, plain[:1], copies_plain, copies_events, maxima[:1], used[:1], 1)
        self.assertEqual(res["parts"], [])
        self.assertTrue(math.isnan(res["drop_se"]))

    def test_rows_and_criterion(self):
        row = self.script._recall_row
        base = {"K": 2.0, "events_used": 10, "recall_field_level": 0.5, "level_plain": 4.0, "level_with_events": 4.5,
                "factor_plain": 1.0, "factor_with_events": 0.8, "recall_plain": 0.6, "recall_plain_se": 0.1,
                "recall_with_events": 0.58, "recall_with_events_se": 0.1}
        def crit(**kw):
            return row(7, "local", "C1H", 99.9, 5, dict(base, **kw))["criterion"]

        # the drop: within the allowance met; beyond it by more than two standard errors fail; beyond
        # it but within two standard errors (or without a standard error) not determined
        self.assertEqual(crit(drop=0.02, drop_se=0.001), "met")
        self.assertEqual(crit(drop=0.02, drop_se=float("nan")), "met")
        self.assertEqual(crit(drop=0.03, drop_se=0.001), "fail")
        self.assertEqual(crit(drop=0.03, drop_se=0.015), "not_determined")
        self.assertEqual(crit(drop=0.03, drop_se=float("nan")), "not_determined")
        self.assertEqual(crit(drop=-0.2, drop_se=0.0), "met")
        self.assertEqual(crit(drop=float("nan"), drop_se=0.0), "undetermined")
        self.assertEqual(crit(drop=0.02, drop_se=0.0, events_used=0), "undetermined")
        # between two and three standard errors beyond the allowance: fail (two, not three)
        self.assertEqual(crit(drop=0.02 + 2.5 * 0.01, drop_se=0.01), "fail")
        self.assertEqual(crit(drop=0.02 + 1.9 * 0.01, drop_se=0.01), "not_determined")
        # the bound on the false-alarm factor: with events at least 0.8 of the factor without
        self.assertEqual(crit(drop=0.0, drop_se=0.001, factor_plain=1.0, factor_with_events=0.8), "met")
        self.assertEqual(crit(drop=0.0, drop_se=0.001, factor_plain=1.0, factor_with_events=0.79), "fail")
        self.assertEqual(crit(drop=0.0, drop_se=0.001, factor_plain=1.25, factor_with_events=0.99), "fail")
        self.assertEqual(crit(drop=0.0, drop_se=0.001, factor_plain=1.25, factor_with_events=1.0), "met")
        self.assertEqual(crit(drop=0.03, drop_se=0.015, factor_plain=1.0, factor_with_events=0.5), "fail")
        self.assertEqual(crit(drop=0.0, drop_se=0.001, factor_plain=float("nan"), factor_with_events=0.5), "met")
        got = row(7, "local", "C1H", 99.9, 5, dict(base, drop=0.02, drop_se=0.001))
        self.assertEqual(set(got), set(self.script.RECALL_COLUMNS))
        self.assertAlmostEqual(got["factor_ratio"], 0.8)
        self.assertEqual(self.script.RECALL_FACTOR, 0.8)
        self.assertEqual(self.script.RECALL_DROP, 0.02)
        # rows of two streams of a kind and their mean
        plain = [np.array([1.0, 2.0, 9.0, 9.5]), np.array([1.5, 8.0, 3.0])]
        kept = {"plain": {"local_C1H": plain, "local_C2H": plain},
                "copies_plain": {"local_C1H": [[np.array([7.5, 6.0, 2.0])], [np.array([5.0, 4.0])]],
                                 "local_C2H": [[np.array([7.5, 6.0, 2.0])], [np.array([5.0, 4.0])]]},
                "copies_events": {"local_C1H": [[np.array([9.0, 8.5, 2.0])], [np.array([8.2, 4.0])]],
                                  "local_C2H": [[np.array([9.0, 8.5, 8.4, 8.3])], [np.array([8.2, 4.0])]]},
                "maxima": {"local_C1H": [np.array([5.5, 8.4, 20.0]), np.array([6.5, -np.inf])],
                           "local_C2H": [np.array([5.5, 8.4, 20.0]), np.array([6.5, -np.inf])]},
                "valid": [np.array([3, 5, 2]), np.array([4, 3])]}
        levels = {"local": {"C1H": np.array([1.0, 7.0]), "C2H": np.array([1.0, 7.0])}}
        rows = self.script.recall_rows(7, levels, [99.0, 99.9], kept, 3, 1)
        self.assertEqual([(r["statistic"], r["percentile"]) for r in rows],
                         [("C1H", 99.9), ("C2H", 99.9), ("all", 99.9)])
        one, two, both = rows
        self.assertEqual((one["events_used"], one["recall_drop"], two["recall_drop"]), (4, 0.0, 0.5))
        self.assertEqual((both["recall_drop"], both["false_alarms_per_field"], both["recall_plain"]), (0.25, 3.0, 0.75))
        self.assertAlmostEqual(both["recall_with_events"], 0.5)
        self.assertTrue(math.isnan(both["level_plain"]))
        self.assertEqual(one["criterion"], "met")
        # the second stream loses half of the events; two realisations leave that within two standard
        # errors, but the level of its copies with events gives 2/3 of the false alarms of the copies without
        self.assertGreater(2.0 * two["recall_drop_se"], 0.5)
        self.assertAlmostEqual(two["factor_ratio"], 2.0 / 3.0)
        self.assertEqual(two["criterion"], "fail")

    def test_jackknife_standard_error_by_hand(self):
        # three estimates with one realisation left out: sqrt((n - 1) / n x sum of squared deviations)
        parts = [{"recall_plain": 0.5, "recall_with_events": 0.4, "drop": 0.1},
                 {"recall_plain": 0.7, "recall_with_events": 0.6, "drop": 0.1},
                 {"recall_plain": 0.9, "recall_with_events": 0.5, "drop": 0.4}]
        got = self.script._jackknife_se(parts)
        self.assertAlmostEqual(got["recall_plain_se"], math.sqrt(2.0 / 3.0 * 0.08))
        self.assertAlmostEqual(got["recall_with_events_se"], math.sqrt(2.0 / 3.0 * (0.01 + 0.01 + 0.0)))
        self.assertAlmostEqual(got["drop_se"], math.sqrt(2.0 / 3.0 * (0.01 + 0.01 + 0.04)))
        self.assertTrue(math.isnan(self.script._jackknife_se(parts[:1])["drop_se"]))
        self.assertTrue(math.isnan(self.script._jackknife_se(parts[:2] + [dict(parts[2], drop=float("nan"))])
                                   ["drop_se"]))

    def test_first_pass_levels(self):
        values = {"local_C1H": [np.array([9.0, 7.0, 5.0]), np.array([8.0, 6.0])], "local_C2H": []}
        cells = {"local_C1H": 1000, "local_C2H": 1000}
        floors = {"local_C1H": 4.0, "local_C2H": 4.5, "regional_C1H": 3.0}
        got = self.script.first_pass_levels(values, cells, 99.9, 2, floors)
        # 0.001 x 1000 x 2 = 2 values per two copies above the level: the third largest
        self.assertEqual(got, {"local_C1H": 7.0, "local_C2H": 4.5, "regional_C1H": 3.0})
        self.assertEqual(self.script.first_pass_levels(values, cells, 99.8, 2, floors)["local_C1H"], 5.0)
        self.assertEqual(self.script.first_pass_levels(values, cells, 99.7, 2, floors)["local_C1H"], 4.0)

    def test_detection_mask_and_masked_field(self):
        class Nb:
            members = np.array([[1, 3, -1], [0, 2, 3], [1, 3, -1], [0, 1, 2]])

        tables = {"local_C1H": {"site": np.array([2, 0, 3]), "t": np.array([5, 0, 9]), "value": np.array([4.0, 9.0, 6.0]),
                                "neighbourhood": "local"},
                  "local_C2H": {"site": np.array([1]), "t": np.array([3]), "value": np.array([5.0]),
                                "neighbourhood": "local"}}
        hit = self.script.detection_mask(tables, {"local_C1H": 5.0, "local_C2H": 5.0}, {"local": Nb}, 1, (4, 10))
        want = np.zeros((4, 10), bool)
        want[[0, 1, 3], 0:2] = True                     # site 0 at time 0: itself and its members, times 0..1
        want[[3, 0, 1, 2], 8:10] = True                 # site 3 at time 9: times 8..9 (cut at the end)
        np.testing.assert_array_equal(hit, want)        # the value 4 and the value 5 (not above 5) mask nothing
        self.assertFalse(self.script.detection_mask(tables, {"local_C1H": 9.0, "local_C2H": 5.0}, {"local": Nb}, 3,
                                                    (4, 10)).any())
        field = [np.arange(40, dtype=np.float32).reshape(4, 10) + c for c in range(3)]
        field[1][0, 0] = np.nan
        out = [np.empty_like(f) for f in field]
        n = self.script.mask_field(field, hit, out, rows=3)
        self.assertEqual(n, 3 * int(hit.sum()) - 1)
        for c in range(3):
            np.testing.assert_array_equal(np.isnan(out[c]), hit | np.isnan(field[c]))
            np.testing.assert_array_equal(out[c][~hit], field[c][~hit])


if __name__ == "__main__":
    unittest.main()
