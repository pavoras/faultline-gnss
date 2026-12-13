"""Tests for check (d) of D019 (scripts/lineA_check_d.py) on small synthetic networks."""
import csv
import importlib
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from faultline import network_stage as ns  # noqa: E402
from faultline import scores as sc  # noqa: E402
from faultline.lock import LockViolation  # noqa: E402
from test_reference_check import lattice  # noqa: E402

chk = importlib.import_module("lineA_check_d")


def write_stage(run, lat, lon, lags=(3,), n_times=400, end_mjd=chk.CUTOFF_MJD, first_mjd=None, seed=5,
                shared_scale=0.0):
    """A small station-stage output with z and R: a shared Gaussian part plus own noise, 10 % gaps.
    shared_scale > 0 multiplies the whole field at every time by a scale common to all stations."""
    rng = np.random.default_rng(seed)
    os.makedirs(run)
    with open(os.path.join(run, "stations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "station", "lat", "lon", "height"])
        for i in range(len(lat)):
            w.writerow([i, "S%03d" % i, "%.6f" % lat[i], "%.6f" % lon[i], "100.0"])
    first = end_mjd - n_times - 10 if first_mjd is None else first_mjd
    with open(os.path.join(run, "station_stage.json"), "w") as f:
        json.dump({"end_mjd": end_mjd}, f)
    n = len(lat)
    for lag in lags:
        d = os.path.join(run, "lag%d" % lag)
        os.makedirs(d)
        grid = np.arange(first, first + n_times, dtype=np.int32)
        np.save(os.path.join(d, "grid.npy"), grid)
        np.save(os.path.join(d, "descriptive.npy"), np.zeros((n, 3), dtype=bool))
        scale = np.exp(shared_scale * rng.standard_normal(n_times))[None, :] if shared_scale else 1.0
        for comp in "ENU":
            x = (0.7 * rng.standard_normal(n_times)[None, :] + 0.7 * rng.standard_normal((n, n_times))) * scale
            x = x.astype(np.float32)
            x[rng.random(x.shape) < 0.1] = np.nan
            np.save(os.path.join(d, "z_%s.npy" % comp), x)
            np.save(os.path.join(d, "R_%s.npy" % comp), x * 2.0)
    return run


class LockTests(unittest.TestCase):
    def test_check_run(self):
        lat, lon = lattice(3, 3)
        with tempfile.TemporaryDirectory() as tmp:
            ok = write_stage(os.path.join(tmp, "ok"), lat, lon, n_times=50)
            self.assertEqual(chk.check_run(ok, [3]), chk.CUTOFF_MJD)
            late = write_stage(os.path.join(tmp, "late"), lat, lon, n_times=50, end_mjd=chk.CUTOFF_MJD + 1)
            with self.assertRaises(LockViolation):
                chk.check_run(late, [3])
            reach = write_stage(os.path.join(tmp, "reach"), lat, lon, n_times=50, first_mjd=chk.CUTOFF_MJD - 20)
            with self.assertRaises(LockViolation):
                chk.check_run(reach, [3])
            os.remove(os.path.join(ok, "station_stage.json"))
            with self.assertRaises(LockViolation):
                chk.check_run(ok, [3])

    def test_tuning_stations(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "q.csv")
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["station", "lat", "lon", "pre_first", "last_date"])
                w.writerow(["A", 1, 2, "2017-12-31", "2026-01-01"])
                w.writerow(["B", 1, 2, "2018-01-01", "2018-05-01"])
                w.writerow(["C", 1, 2, "", "2024-01-01"])
            self.assertEqual(chk.tuning_stations(path), ["A"])


class GeometryTests(unittest.TestCase):
    def test_dense_and_regions(self):
        la1, lo1 = lattice(10, 10, spacing_km=20.0, lat0=40.0, lon0=-110.0)      # 100 sites, all within 300 km
        la2, lo2 = lattice(8, 8, spacing_km=20.0, lat0=40.0, lon0=-80.0)         # 64 sites: dense, small group
        la3, lo3 = lattice(3, 3, spacing_km=20.0, lat0=-30.0, lon0=20.0)         # 9 sites: not dense
        lat, lon = np.r_[la1, la2, la3], np.r_[lo1, lo2, lo3]
        xyz = ns.unit_vectors(lat, lon)
        members = {k: ns.neighbourhood_members(xyz, r, s) for k, (r, s) in ns.NEIGHBOURHOODS.items()}
        dense = chk.dense_sites(xyz, members["regional"])
        self.assertTrue(dense[:164].all())
        self.assertFalse(dense[164:].any())
        label, sizes = chk.regions_of(xyz, dense, min_sites=80)
        self.assertEqual(sizes, [100, 64])
        self.assertTrue((label[:100] == 0).all())
        self.assertTrue((label[100:] == -1).all())
        geo = chk.Geometry(xyz, members, min_sites=80)
        self.assertEqual(geo.n_regions, 1)
        self.assertEqual(len(geo.rows), 100)
        self.assertTrue((geo.pair_region == 0).all())
        self.assertTrue(np.isin(geo.pairs[:, 0], geo.rows).all())
        self.assertFalse((geo.pairs[:, 0] == geo.pairs[:, 1]).any())

    def test_windows(self):
        w = chk.windows(9000, 1)
        self.assertEqual(w[0][0], 0)
        self.assertEqual(w[-1][1], 9000)
        self.assertEqual(len(w), 9000 // 730)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(w, w[1:])))
        self.assertEqual(len(chk.windows(300, 30)), 5)       # at least 60 grid times
        self.assertEqual(chk.windows(40, 30), [(0, 40)])


class MeasureTests(unittest.TestCase):
    def setUp(self):
        lat, lon = lattice(10, 10, spacing_km=20.0)
        self.xyz = ns.unit_vectors(lat, lon)
        self.members = {k: ns.neighbourhood_members(self.xyz, r, s) for k, (r, s) in ns.NEIGHBOURHOODS.items()}
        self.geo = chk.Geometry(self.xyz, self.members, min_sites=50)

    def field(self, n_times=800, shared_scale=0.0, seed=2):
        rng = np.random.default_rng(seed)
        n = len(self.xyz)
        out = []
        scale = np.exp(shared_scale * rng.standard_normal(n_times))[None, :] if shared_scale else 1.0
        for _ in range(3):
            x = (0.7 * rng.standard_normal(n_times)[None, :] + 0.7 * rng.standard_normal((n, n_times))) * scale
            x[rng.random(x.shape) < 0.1] = np.nan
            out.append(x.astype(np.float32))
        return sc.normal_scores(out, "pooled")

    def test_neighbourhood_values_equal_dense(self):
        arrays = self.field(n_times=60)
        rows = np.array([0, 5, 17, 55, 99])
        cols = np.array([0, 3, 10, 59])
        for kind in ns.NEIGHBOURHOODS:
            got = chk.neighbourhood_values(arrays, self.members[kind], rows, cols, chunk=3)
            want = ns.coherence_dense(*[a[:, cols] for a in arrays], self.members[kind])
            for s in ns.STATISTICS:
                np.testing.assert_allclose(got[s], want[s][rows].astype(np.float32), rtol=1e-5, atol=1e-5,
                                           equal_nan=True)

    def test_e_measures(self):
        wins = chk.windows(800, 1, window_days=200, min_times=200)
        plain = chk.e_measures(self.field(), self.geo, wins)
        vol = chk.e_measures(self.field(shared_scale=0.5), self.geo, wins)
        for cls in chk.CLASSES:
            med, _, nw = chk.e_summary(plain["windows"][0][cls])
            self.assertEqual(nw, 4)
            self.assertLess(abs(med), 0.03)
            med_v, _, _ = chk.e_summary(vol["windows"][0][cls])
            self.assertGreater(med_v, 0.05)
        # the whole-period value is the mean of e over the pairs of the class
        arrays = self.field()
        res = chk.e_measures(arrays, self.geo, wins)
        e_u = sc.shared_volatility(arrays[2], self.geo.pairs, min_common=chk.MIN_COMMON)
        self.assertAlmostEqual(res["whole"][0]["U"][0], float(np.nanmean(e_u["e"])), places=6)
        e_h = np.r_[sc.shared_volatility(arrays[0], self.geo.pairs)["e"],
                    sc.shared_volatility(arrays[1], self.geo.pairs)["e"]]
        self.assertAlmostEqual(res["whole"][0]["H"][0], float(np.nanmean(e_h)), places=6)

    def test_levels_and_shares(self):
        arrays = self.field()
        cols = chk.bulk_columns(len(self.geo.rows), 800, max_cells=100 * 300)
        self.assertEqual(len(cols), 300)
        vals = chk.bulk_values(arrays, self.geo, cols)
        levels = chk.field_levels(vals, self.geo.row_region, 1)
        shares = chk.copy_shares(vals, self.geo.row_region, levels)
        for stream, rows in levels[0].items():
            for (xq, pf, n_valid, n_above), share in zip(rows, shares[0][stream]):
                self.assertAlmostEqual(pf, share)          # the field against its own levels
                self.assertAlmostEqual(pf, n_above / n_valid)
            self.assertAlmostEqual(rows[2][1], 0.01, delta=0.002)


class RuleTests(unittest.TestCase):
    def test_bulk(self):
        row = chk.bulk_row((1.0, 0.01, 10000, 100), [0.008, 0.0082, 0.0078, 0.008])
        self.assertAlmostEqual(row["ratio"], 0.8, places=3)
        self.assertEqual(chk.judge_bulk(row, 99.0), "fail")
        row = chk.bulk_row((1.0, 0.01, 10000, 100), [0.008, 0.011, 0.006, 0.010])  # within the scatter
        self.assertEqual(chk.judge_bulk(row, 90.0), "pass")
        row = chk.bulk_row((1.0, 0.01, 10000, 100), [0.03, 0.031, 0.029, 0.03])   # far stricter copies
        self.assertEqual(chk.judge_bulk(row, 99.0), "fail")
        self.assertEqual(chk.judge_bulk(row, 90.0), "pass")                       # no upper limit below 99
        row = chk.bulk_row((1.0, 0.01, 10000, 99), [0.01, 0.0101, 0.0099, 0.01])
        self.assertEqual(chk.judge_bulk(row, 99.0), "undetermined")               # too few field values above
        row = chk.bulk_row((1.0, 0.01, 10000, 500), [0.005, 0.02, 0.01, 0.006])
        self.assertGreater(row["se"], chk.BULK_SE_MAX)
        self.assertEqual(chk.judge_bulk(row, 99.0), "undetermined")
        self.assertAlmostEqual(row["se"], np.std([0.5, 2, 1, 0.6], ddof=1) * math.sqrt(1.25), places=9)

    def test_e(self):
        self.assertEqual(chk.judge_e(0.02, 5, [0.0, 0.001, -0.001])["verdict"], "fail")
        self.assertEqual(chk.judge_e(0.005, 5, [0.0, 0.001, -0.001])["verdict"], "pass")
        self.assertEqual(chk.judge_e(0.005, 5, [0.0, 0.02, -0.02])["verdict"], "undetermined")
        self.assertEqual(chk.judge_e(0.005, 2, [0.0, 0.001, -0.001])["verdict"], "undetermined")
        self.assertEqual(chk.judge_e(0.005, 5, [0.0, None, -0.001])["verdict"], "undetermined")
        r = chk.judge_e(0.01, 5, [0.0, 0.002])
        self.assertAlmostEqual(r["dE"], 0.009)
        self.assertAlmostEqual(r["se"], np.std([0.0, 0.002], ddof=1) * math.sqrt(1.5))

    def test_e_limit_table(self):
        rows = chk.e_limit_table(cs=(0.0, 0.5), rhos=(0.5,), sizes=(8,), n_draws=200_000)
        self.assertLess(abs(rows[0][3]), 0.01)                # no shared scale: E about 0, ratios about 1
        self.assertAlmostEqual(rows[0][4][0], 1.0, delta=0.1)
        self.assertGreater(rows[1][3], 0.05)                  # a shared scale: E > 0, copies too few exceedances
        self.assertLess(rows[1][4][1], 0.85)


class RunTests(unittest.TestCase):
    def test_run_and_judge(self):
        lat, lon = lattice(10, 10, spacing_km=20.0)
        with tempfile.TemporaryDirectory() as tmp:
            run = write_stage(os.path.join(tmp, "stage"), lat, lon, lags=(3, 7), n_times=500)
            out = os.path.join(tmp, "out")
            argv = ["run", "--run", run, "--out", out, "--lags", "3,7", "--passes", "A", "--copies", "3",
                    "--min-region-sites", "50", "--ring-config", "", "--threads", "1"]
            chk.main(argv)
            res = json.load(open(os.path.join(out, "lag3_A.json")))
            self.assertEqual(len(res["copies"]), 3)
            self.assertEqual(res["windows"], [[0, 500]])
            geo = json.load(open(os.path.join(out, "geometry.json")))
            self.assertEqual(geo["dense_sites_judged"], 100)
            # the copies are those of the network stage: a rerun into another directory gives the same numbers
            out2 = os.path.join(tmp, "out2")
            chk.main(["run", "--run", run, "--out", out2, "--lags", "3", "--passes", "A", "--copies", "3",
                      "--min-region-sites", "50", "--ring-config", "", "--threads", "1", "--processes", "2"])
            res2 = json.load(open(os.path.join(out2, "lag3_A.json")))
            self.assertEqual(res["copies"][1]["shares"], res2["copies"][1]["shares"])
            self.assertEqual(res["field"]["levels"], res2["field"]["levels"])
            chk.main(["judge", "--out", out])
            result = json.load(open(os.path.join(out, "T014_result.json")))
            self.assertEqual(len(result["rows"]), 4)          # 2 lags x 1 pass x 1 region x 2 classes
            for v in result["rows"]:
                self.assertEqual(len(v["bulk"]), 12)
                self.assertEqual(v["E"]["verdict"], "undetermined")   # one window only
                self.assertEqual(v["tier"], 2)
            late = write_stage(os.path.join(tmp, "late"), lat, lon, n_times=50, end_mjd=chk.CUTOFF_MJD + 1)
            with self.assertRaises(LockViolation):
                chk.main(["run", "--run", late, "--out", os.path.join(tmp, "out3"), "--lags", "3"])


if __name__ == "__main__":
    unittest.main()
