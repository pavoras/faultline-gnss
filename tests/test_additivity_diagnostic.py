"""Tests for the additivity diagnostic (scripts/lineA_additivity_diagnostic.py) on small synthetic networks."""
import importlib
import json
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
from test_reference_check import lattice, write_run  # noqa: E402

diag = importlib.import_module("lineA_additivity_diagnostic")


def field_of(kind, n_lat=12, n_lon=12, n_times=600, seed=3):
    """A small field: a shared part common to all sites plus an own part with Student tails (3 d.f.),
    combined additively (shared + own x scale) or multiplicatively (model B: (shared + own) x scale)."""
    rng = np.random.default_rng(seed)
    lat, lon = lattice(n_lat, n_lon, spacing_km=25.0)
    n = len(lat)
    shared = 0.8 * rng.standard_normal(n_times)[None, :]
    own = 0.4 * rng.standard_normal((n, n_times))
    sc = np.sqrt(3.0 / rng.chisquare(3.0, size=(n, n_times)))
    x = shared + own * sc if kind == "additive" else (shared + own) * sc
    x = x / diag._safe(diag.ref.robust_sd_rows(x))[:, None]
    x = np.clip(x, -8, 8).astype(np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    xyz = ns.unit_vectors(lat, lon)
    members = ns.neighbourhood_members(xyz, *ns.NEIGHBOURHOODS["regional"])
    return [x.copy(), x.copy(), x.copy()], members, lat, lon


def slope(kind, seed=3):
    arrays, members, lat, lon = field_of(kind, seed=seed)
    _, pairs = diag.residual_pairs(arrays, members)
    sums = diag.block_sums(pairs, diag.site_blocks(lat, lon, 8), 8)
    return diag.slope_jackknife(sums["U"]["main"])


class TestSlope(unittest.TestCase):
    def test_additive_near_zero_and_B_clearly_positive(self):
        b_add, se_add, n_add, _ = slope("additive")
        b_mul, se_mul, n_mul, _ = slope("multiplicative")
        self.assertGreater(n_add, 200)
        self.assertGreater(n_mul, 200)
        self.assertLess(abs(b_add), 0.3)
        self.assertGreater(b_mul, 1.0)
        self.assertGreater(b_mul - b_add, 4 * np.hypot(se_add, se_mul))

    def test_slope_from_sums_and_jackknife(self):
        rng = np.random.default_rng(1)
        m = rng.standard_normal(4000)
        r = 0.7 * m + 2.0 + 0.1 * rng.standard_normal(4000)
        unit = np.arange(4000) % 10
        units = np.zeros((10, 6))
        for j, w in enumerate((np.ones_like(m), m, r, m * m, m * r, r * r)):
            units[:, j] = np.bincount(unit, weights=w, minlength=10)
        b, se, n, g = diag.slope_jackknife(units)
        self.assertAlmostEqual(b, np.polyfit(m, r, 1)[0], places=10)
        loo = [np.polyfit(m[unit != k], r[unit != k], 1)[0] for k in range(10)]
        self.assertAlmostEqual(se, np.sqrt(9 / 10 * ((np.array(loo) - np.mean(loo)) ** 2).sum()), places=10)
        self.assertEqual((n, g), (4000, 10))

    def test_rule(self):
        self.assertEqual(diag.classify(0.10, 0.0, 1.0), "additive")
        self.assertEqual(diag.classify(0.30, 0.0, 1.0), "mixed")
        self.assertEqual(diag.classify(0.51, 0.0, 1.0), "multiplicative")
        self.assertEqual(diag.classify(0.31, 0.2, 0.4), "multiplicative")

    def test_blocks(self):
        lat, lon = lattice(16, 16)
        b = diag.site_blocks(lat, lon, 16)
        self.assertEqual(sorted(np.bincount(b).tolist()), [16] * 16)
        with self.assertRaises(ValueError):
            diag.site_blocks(lat, lon, 12)


class TestSynthetic(unittest.TestCase):
    def test_models_deterministic_with_seed(self):
        lat, lon = lattice(6, 6, spacing_km=60.0)
        xyz = ns.unit_vectors(lat, lon)
        masks = [np.ones((36, 80), dtype=bool)] * 3
        work = diag.chk.Workspace(tempfile.mkdtemp())
        for model in ("M2", "M5", "A", "B8", "B3", "C", "D", "MIX0.5"):
            a = diag.synthetic_field(model, 2, 7, 120, 80, 4, 30, xyz, masks, work, {})
            b = diag.synthetic_field(model, 2, 7, 120, 80, 4, 30, xyz, masks, work, {})
            c = diag.synthetic_field(model, 3, 7, 120, 80, 4, 30, xyz, masks, work, {})
            for x, y, w in zip(a, b, c):
                np.testing.assert_array_equal(x, y)
                self.assertFalse(np.array_equal(x, w))
                self.assertTrue(np.all(np.abs(x) <= 8))


class TestDateFilter(unittest.TestCase):
    def test_kept_times(self):
        grid = np.arange(58000, 58200, 7)
        n = diag.kept_times(grid, 10)
        self.assertTrue(np.all(grid[:n] + 10 < diag.CUTOFF_MJD))
        self.assertTrue(np.all(grid[n:] + 10 >= diag.CUTOFF_MJD))
        self.assertEqual(diag.kept_times(grid, 0), int((grid < diag.CUTOFF_MJD).sum()))
        with self.assertRaises(ValueError):
            diag.kept_times(grid[::-1], 0)

    def test_run_drops_every_value_from_the_cutoff_on(self):
        lat, lon = lattice(4, 4)
        grid = np.arange(diag.CUTOFF_MJD - 60, diag.CUTOFF_MJD + 60, 7)
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "run")
            # values encode the grid time, so any value read from the cut-off on is visible
            write_run(run, lat, lon, {7: grid}, lambda lag, g: np.ones((16, len(g)), dtype=bool),
                      lambda lag, comp, shape: np.broadcast_to(np.arange(shape[1], dtype=np.float64), shape))
            with open(os.path.join(run, "station_stage.json"), "w") as f:
                json.dump({"time_convention": {"days_used_relative_to_grid_time": {"7": [-10, 10]}}}, f)
            r = diag.Run(run, 7)
            work = diag.chk.Workspace(os.path.join(tmp, "w"))
            vals = r.values(work)
            masks = r.masks(work)
            self.assertTrue(np.all(r.grid + 10 < diag.CUTOFF_MJD))
            self.assertEqual(vals[0].shape[1], r.n_keep)
            self.assertEqual(masks[0].shape[1], r.n_keep)
            first_dropped = int(np.searchsorted(grid + 10, diag.CUTOFF_MJD))
            self.assertEqual(r.n_keep, first_dropped)
            self.assertLess(float(np.nanmax(np.asarray(vals[0]))), first_dropped)


if __name__ == "__main__":
    unittest.main()
