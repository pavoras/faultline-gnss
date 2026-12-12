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
        high = by["regional", "C1H", 99.9]
        self.assertAlmostEqual(high["n2_over_real"], 0.9)
        self.assertGreater(high["n2_over_real_se"], 0.05)
        self.assertEqual(by["regional", "all", 99.0]["n2_over_real"], ok["n2_over_real"])
        # one realisation: no spread, no verdict
        single = {k: {s: v[:1] for s, v in a.items()} for k, a in counts.items()}
        self.assertEqual({r["verdict"] for r in self.script.table_rows(60, single, [99.0, 99.9], 0.7, 30.0)},
                         {"undetermined"})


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
        cls.args = ["--run", cls.run_dir, "--realisations", "3", "--copies", "2", "--seed", "5"]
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
        got = self.run_quiet(["--run", other, "--realisations", "3", "--copies", "2", "--seed", "5"])
        for lag in ("14", "60"):
            self.assertEqual(got["lags"][lag]["counts"], self.summary["lags"][lag]["counts"])
            self.assertEqual(got["lags"][lag]["thresholds"], self.summary["lags"][lag]["thresholds"])

    def test_reproducible_and_seeded(self):
        out2 = os.path.join(self.tmp.name, "again")
        again = self.run_quiet(self.args + ["--out", out2, "--lags", "60"])
        self.assertEqual(sorted(again["lags"]), ["60"])
        self.assertEqual(again["lags"]["60"]["counts"], self.summary["lags"]["60"]["counts"])
        other = self.run_quiet(self.args[:-1] + ["6", "--out", out2, "--lags", "60"])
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
        again = self.run_quiet(self.args + ["--out", out, "--rescale", "rank", "--rounds", "0"] + independent)
        self.assertEqual(again["lags"]["14"]["counts"], got["lags"]["14"]["counts"])
        # with unit spread the copies lose the tails of the sites: far too few events
        unit = self.run_quiet(self.args + ["--out", out] + independent)
        self.assertEqual(unit["lags"]["14"]["counts"]["real"], got["lags"]["14"]["counts"]["real"])
        self.assertLess(self.by_row(unit)[14, "regional", "all", 99.0]["n2_over_real"], 0.4)
        # noise shared between sites is not kept by these copies
        shared = self.run_quiet(self.args + ["--out", out, "--lags", "14", "--reference", "n1", "--rescale", "rank"])
        self.assertEqual(shared["lags"]["14"]["counts"]["real"], self.summary["lags"]["14"]["counts"]["real"])
        self.assertLess(self.by_row(shared)[14, "regional", "all", 99.0]["n2_over_real"], 0.3)
        self.assertNotEqual(shared["lags"]["14"]["counts"]["n2"], self.summary["lags"]["14"]["counts"]["n2"])


if __name__ == "__main__":
    unittest.main()
