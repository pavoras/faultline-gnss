"""Tests for scripts/lineA_common_mode_scale.py (the rule of design 2.2 and the script)."""
import csv
import importlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
SCRIPTS = os.path.abspath(os.path.join(ROOT, "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
from faultline import network_stage as ns  # noqa: E402
from faultline.lock import LOCK_MJD  # noqa: E402

cm = importlib.import_module("lineA_common_mode_scale")
network_script = importlib.import_module("lineA_network_stage")

EDGES = np.array(cm.BINS_KM, dtype=float)
NB = len(EDGES) - 1


def curve(default=0.8, **overrides):
    """Median curve with `default` everywhere and overrides given by the bin's lower edge, e.g. e500=0.2."""
    med = np.full(NB, default)
    for k, v in overrides.items():
        med[int(np.flatnonzero(EDGES[:-1] == float(k[1:]))[0])] = v
    return med


def pairs(n=500, **overrides):
    p = np.full(NB, n)
    for k, v in overrides.items():
        p[int(np.flatnonzero(EDGES[:-1] == float(k[1:]))[0])] = v
    return p


def below_from(edge, level=0.1):
    """Median 0.8 below `edge`, `level` from the bin starting at `edge` on."""
    med = np.full(NB, 0.8)
    med[EDGES[:-1] >= edge] = level
    return med


class TestRule(unittest.TestCase):
    def test_below_level_at_400_disables(self):
        d = cm.decide_ring(EDGES, curve(e400=0.29), pairs())
        self.assertFalse(d["enabled"])
        self.assertIsNone(d["outer_km"])

    def test_exactly_at_level_stays(self):
        d = cm.decide_ring(EDGES, below_from(900), pairs())
        self.assertTrue(d["enabled"])
        d = cm.decide_ring(EDGES, curve(e400=0.3, e500=0.3), pairs())
        self.assertTrue(d["enabled"])                      # "below 0.3" is strict

    def test_first_bin_below_at_500_gives_800(self):
        d = cm.decide_ring(EDGES, below_from(500), pairs())
        self.assertTrue(d["enabled"])
        self.assertEqual(d["outer_km"], 800.0)
        self.assertIn("raised_to_floor", d["flags"])

    def test_first_bin_below_at_900_gives_900(self):
        d = cm.decide_ring(EDGES, below_from(900), pairs())
        self.assertEqual(d["outer_km"], 900.0)
        self.assertNotIn("raised_to_floor", d["flags"])
        self.assertEqual(d["flags"], [])

    def test_first_bin_below_not_a_later_one(self):
        med = below_from(1250)
        med[EDGES[:-1] == 1500] = 0.9                      # recovers later: the first one counts
        self.assertEqual(cm.decide_ring(EDGES, med, pairs())["outer_km"], 1250.0)

    def test_never_below_gives_3000(self):
        d = cm.decide_ring(EDGES, curve(0.6), pairs())
        self.assertTrue(d["enabled"])
        self.assertEqual(d["outer_km"], 3000.0)
        self.assertIn("never_below_level", d["flags"])

    def test_below_only_beyond_3000_gives_3000(self):
        med = below_from(3000)
        self.assertEqual(cm.decide_ring(EDGES, med, pairs())["outer_km"], 3000.0)

    def test_below_in_last_bin_before_3000(self):
        med = below_from(2500)
        self.assertEqual(cm.decide_ring(EDGES, med, pairs())["outer_km"], 2500.0)

    def test_deciding_bin_few_pairs_is_flagged(self):
        d = cm.decide_ring(EDGES, below_from(900), pairs(e900=199))
        self.assertTrue(d["enabled"])
        self.assertIn("deciding_bin_few_pairs", d["flags"])
        d = cm.decide_ring(EDGES, below_from(900), pairs(e900=200))
        self.assertNotIn("deciding_bin_few_pairs", d["flags"])
        d = cm.decide_ring(EDGES, below_from(900), pairs(e800=5))          # not the deciding bin
        self.assertNotIn("deciding_bin_few_pairs", d["flags"])

    def test_inner_bin_few_pairs_is_flagged(self):
        d = cm.decide_ring(EDGES, curve(e400=0.1), pairs(e400=50))
        self.assertFalse(d["enabled"])
        self.assertIn("deciding_bin_few_pairs", d["flags"])
        d = cm.decide_ring(EDGES, below_from(900), pairs(e400=50))
        self.assertIn("deciding_bin_few_pairs", d["flags"])

    def test_no_pairs_in_400_to_500_disables(self):
        med = curve(0.8)
        med[EDGES[:-1] == 400] = np.nan
        d = cm.decide_ring(EDGES, med, pairs(e400=0))
        self.assertFalse(d["enabled"])
        self.assertIn("no_pairs_at_inner_bin", d["flags"])
        d = cm.decide_ring(EDGES, curve(0.8), pairs(e400=0))            # zero pairs although a median is given
        self.assertFalse(d["enabled"])

    def test_empty_later_bins_are_skipped_and_flagged(self):
        med = below_from(1000)
        med[EDGES[:-1] == 900] = np.nan
        d = cm.decide_ring(EDGES, med, pairs(e900=0))
        self.assertEqual(d["outer_km"], 1000.0)
        self.assertIn("empty_bins_skipped", d["flags"])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            cm.decide_ring(EDGES, curve()[:-1], pairs())
        with self.assertRaises(ValueError):
            cm.decide_ring([0, 100, 200], [0.5, 0.5], [10, 10])        # no bin at 400

    def test_min_common(self):
        self.assertEqual(cm.min_common(1), 730)
        self.assertEqual(cm.min_common(3), 244)
        self.assertEqual(cm.min_common(7), 105)
        self.assertEqual(cm.min_common(240), 40)
        self.assertEqual(cm.min_common(30), 40)
        self.assertEqual(cm.min_common(10), 73)


def lattice_random(n, seed, lat_range=(25.0, 48.0), lon_range=(-122.0, -75.0)):
    rng = np.random.default_rng(seed)
    return rng.uniform(*lat_range, n), rng.uniform(*lon_range, n)


def gp_field(lat, lon, length_km, n_times, seed):
    """Independent-in-time Gaussian field with correlation exp(-distance / length)."""
    d = ns.great_circle_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    cov = np.exp(-d / length_km) + 1e-6 * np.eye(len(lat))
    chol = np.linalg.cholesky(cov)
    rng = np.random.default_rng(seed)
    return chol @ rng.standard_normal((len(lat), n_times))


def write_run(run, lat, lon, lag_fields, end_mjd=LOCK_MJD, version="lineA-station-test"):
    """Station-stage output with what the script reads. lag_fields: {lag: (grid, R E, R N, R U)}."""
    os.makedirs(run)
    with open(os.path.join(run, "stations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "station", "lat", "lon", "height"])
        for i in range(len(lat)):
            w.writerow([i, "S%04d" % i, "%.6f" % lat[i], "%.6f" % lon[i], "100.0"])
    with open(os.path.join(run, "station_stage.json"), "w") as f:
        json.dump({"stage_version": version, "end_mjd": end_mjd, "end_date": "2019-01-01"}, f)
    for lag, (grid, e, n, u) in lag_fields.items():
        d = os.path.join(run, "lag%d" % lag)
        os.makedirs(d)
        np.save(os.path.join(d, "grid.npy"), np.asarray(grid, dtype=np.int32))
        for c, a in zip("ENU", (e, n, u)):
            np.save(os.path.join(d, "R_%s.npy" % c), np.asarray(a, dtype=np.float32))


class TestScript(unittest.TestCase):
    LENGTH = 1500.0

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.n = 220
        cls.lat, cls.lon = lattice_random(cls.n, 5)
        n_t = 900
        e = gp_field(cls.lat, cls.lon, cls.LENGTH, n_t, 1)
        n = gp_field(cls.lat, cls.lon, cls.LENGTH, n_t, 2)
        u = gp_field(cls.lat, cls.lon, 300.0, n_t, 3)                 # vertical: short correlation length
        grid1 = 50000 + np.arange(n_t)
        grid7 = 50000 + 7 * np.arange(n_t // 7)
        cls.run_dir = os.path.join(cls.tmp.name, "d2")
        write_run(cls.run_dir, cls.lat, cls.lon, {3: (grid1, e, n, u),
                                              30: (grid7, e[:, ::7], n[:, ::7], u[:, ::7])})
        cls.out = os.path.join(cls.tmp.name, "out")
        cls.summary = cm.main(["--run", cls.run_dir, "--out", cls.out, "--seed", "4"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_known_correlation_length_recovered(self):
        with open(os.path.join(self.out, "cm_scale.csv"), newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["lag"] == "3" and r["group"] == "H"]
        for r in rows:
            if r["median"] and int(r["n_pairs"]) >= 200:
                mid = 0.5 * (float(r["bin_lo_km"]) + float(r["bin_hi_km"]))
                self.assertAlmostEqual(float(r["median"]), math.exp(-mid / self.LENGTH), delta=0.07,
                                       msg="bin %s-%s" % (r["bin_lo_km"], r["bin_hi_km"]))
        dec = self.summary["lags"]["3"]["decisions"]["H"]
        self.assertTrue(dec["enabled"])
        # correlation 0.3 at 1.20 * length = 1806 km: first bin below starts at 1750 or 2000
        self.assertIn(dec["outer_km"], (1750.0, 2000.0))

    def test_vertical_with_short_length_is_disabled(self):
        dec = self.summary["lags"]["3"]["decisions"]["U"]               # exp(-450/300) = 0.22 at 400 to 500 km
        self.assertFalse(dec["enabled"])

    def test_min_common_per_lag(self):
        self.assertEqual(self.summary["lags"]["3"]["min_common"], 730)
        self.assertEqual(self.summary["lags"]["30"]["min_common"], 105)
        self.assertEqual(self.summary["lags"]["30"]["step_days"], 7)

    def test_ring_config_accepted_by_network_stage(self):
        path = os.path.join(self.out, "ring_config.json")
        cfg = network_script.read_json(path)
        self.assertEqual(cfg["default"]["inner_km"], 400.0)
        self.assertEqual(cfg["default"]["min_sites"], 8)
        for lag in (3, 30):
            for g in ("H", "U"):
                s = ns.ring_settings(cfg, lag, g)
                dec = self.summary["lags"][str(lag)]["decisions"][g]
                self.assertEqual(s["enabled"], dec["enabled"])
                self.assertEqual(s["inner_km"], 400.0)
                self.assertEqual(s["min_sites"], 8)
                if dec["enabled"]:
                    self.assertEqual(s["outer_km"], dec["outer_km"])
                    ns.ring_lists(np.array([[1.0, 0.0, 0.0]]), s["inner_km"], s["outer_km"])

    def test_json_content_and_files(self):
        s = self.summary
        self.assertEqual(s["seed"], 4)
        self.assertEqual(s["station_stage_version"], "lineA-station-test")
        self.assertEqual(os.path.abspath(s["input"]), os.path.abspath(self.run_dir))
        with open(os.path.join(self.out, "cm_scale.json"), encoding="utf-8") as f:
            on_disk = json.load(f)
        self.assertEqual(on_disk["lags"]["3"]["decisions"]["H"]["outer_km"], s["lags"]["3"]["decisions"]["H"]["outer_km"])
        self.assertTrue(os.path.isfile(os.path.join(self.out, "cm_scale.png")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "tmp")))
        with open(os.path.join(self.out, "cm_scale.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2 * 2 * (len(cm.BINS_KM) - 1))
        self.assertEqual(list(rows[0]), ["lag", "group", "bin_lo_km", "bin_hi_km", "n_pairs_total", "n_pairs",
                                         "median", "q25", "q75"])

    def test_reproducible(self):
        out2 = os.path.join(self.tmp.name, "out2")
        cm.main(["--run", self.run_dir, "--out", out2, "--seed", "4", "--lags", "30", "--no-figure"])
        with open(os.path.join(out2, "cm_scale.csv")) as f:
            a = [r for r in f.read().splitlines()[1:]]
        with open(os.path.join(self.out, "cm_scale.csv")) as f:
            b = [r for r in f.read().splitlines()[1:] if r.startswith("30,")]
        self.assertEqual(a, b)

    def test_station_merging_to_sites(self):
        sites = ns.Sites(np.r_[self.lat, self.lat[0] + 0.1 / 111.19], np.r_[self.lon, self.lon[0]])
        self.assertEqual(sites.n_sites, self.n)


class TestRefusal(unittest.TestCase):
    def make(self, tmp, end_mjd, with_json=True):
        lat, lon = lattice_random(10, 1)
        r = np.random.default_rng(0).standard_normal((10, 100))
        run = os.path.join(tmp, "run")
        write_run(run, lat, lon, {7: (50000 + np.arange(100), r, r, r)}, end_mjd=end_mjd)
        if not with_json:
            os.remove(os.path.join(run, "station_stage.json"))
        return run

    def test_later_end_date_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.make(tmp, LOCK_MJD + 1)
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    cm.main(["--run", run])
            self.assertFalse(os.path.exists(os.path.join(run, "cm_scale")))
            with self.assertRaises(RuntimeError):
                cm.check_station_stage(run)

    def test_end_on_the_lock_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.make(tmp, LOCK_MJD)
            info, _ = cm.check_station_stage(run)
            self.assertEqual(info["end_mjd"], LOCK_MJD)

    def test_missing_json_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.make(tmp, LOCK_MJD, with_json=False)
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    cm.main(["--run", run])

    def test_grid_after_lock_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            lat, lon = lattice_random(10, 1)
            r = np.zeros((10, 100))
            run = os.path.join(tmp, "run")
            write_run(run, lat, lon, {7: (LOCK_MJD - 50 + np.arange(100), r, r, r)})
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    cm.main(["--run", run])


if __name__ == "__main__":
    unittest.main()
