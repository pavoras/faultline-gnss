"""Tests for the Line A network stage (faultline.network_stage), on synthetic fields."""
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
from faultline import station_stage as stage  # noqa: E402
from faultline.lock import LOCK_MJD  # noqa: E402


def lattice(n_lat, n_lon, spacing_km=20.0, lat0=40.0, lon0=-110.0):
    """Regular lattice of points with about `spacing_km` between neighbours."""
    dlat = spacing_km / 111.19
    dlon = spacing_km / (111.19 * math.cos(math.radians(lat0 + 0.5 * n_lat * dlat)))
    la, lo = np.meshgrid(lat0 + dlat * np.arange(n_lat), lon0 + dlon * np.arange(n_lon), indexing="ij")
    return la.ravel(), lo.ravel()


def distance_matrix(lat, lon):
    return ns.great_circle_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])


def canonical(labels):
    """Relabel a partition by order of first appearance."""
    seen = {}
    return [seen.setdefault(int(x), len(seen)) for x in labels]


def brute_statistics(E, N, U, members):
    """C1 and C2 written with plain loops: whole neighbourhood (`_full`),
    leave-one-out minimum (`_loo`) and the detection value (the smaller one)."""
    n_sites, n_t = E.shape
    out = {k + suffix: np.full((n_sites, n_t), np.nan) for k in ("C1H", "C1U", "C2H", "C2U")
           for suffix in ("", "_full", "_loo")}
    for i in range(n_sites):
        mem = [int(m) for m in members[i] if m >= 0]
        for t in range(n_t):
            h = [(float(E[m, t]), float(N[m, t])) for m in mem
                 if math.isfinite(E[m, t]) and math.isfinite(N[m, t])]
            u = [float(U[m, t]) for m in mem if math.isfinite(U[m, t])]
            if len(h) >= 3:
                n = len(h)
                se, sn = sum(a for a, _ in h), sum(b for _, b in h)
                en = sum(a * a + b * b for a, b in h)
                out["C1H_full"][i, t] = (se * se + sn * sn) / n
                out["C2H_full"][i, t] = (en - 2 * n) / math.sqrt(4 * n)
                out["C1H_loo"][i, t] = min(((se - a) ** 2 + (sn - b) ** 2) / (n - 1) for a, b in h)
                out["C2H_loo"][i, t] = min((en - a * a - b * b - 2 * (n - 1)) / math.sqrt(4 * (n - 1)) for a, b in h)
            if len(u) >= 3:
                n = len(u)
                su = sum(u)
                en = sum(a * a for a in u)
                out["C1U_full"][i, t] = su * su / n
                out["C2U_full"][i, t] = (en - n) / math.sqrt(2 * n)
                out["C1U_loo"][i, t] = min((su - a) ** 2 / (n - 1) for a in u)
                out["C2U_loo"][i, t] = min((en - a * a - (n - 1)) / math.sqrt(2 * (n - 1)) for a in u)
    for k in ("C1H", "C1U", "C2H", "C2U"):
        out[k] = np.minimum(out[k + "_loo"], out[k + "_full"])
    return out


class TestGeometry(unittest.TestCase):
    def test_distances(self):
        self.assertAlmostEqual(float(ns.great_circle_km(0, 0, 0, 90)), math.pi / 2 * ns.EARTH_RADIUS_KM, places=6)
        self.assertAlmostEqual(float(ns.great_circle_km(0, 179.5, 0, -179.5)), math.radians(1.0) * ns.EARTH_RADIUS_KM,
                               places=6)
        self.assertAlmostEqual(float(ns.great_circle_km(89.5, 0, 89.5, 180)), math.radians(1.0) * ns.EARTH_RADIUS_KM,
                               places=6)
        for d in (0.5, 2.0, 400.0, 1500.0, 9000.0):
            self.assertAlmostEqual(float(ns.km_of_chord(ns.chord_of_km(d))), d, places=6)
        # chord between unit vectors agrees with the haversine distance
        rng = np.random.default_rng(1)
        lat, lon = rng.uniform(-90, 90, 50), rng.uniform(-180, 180, 50)
        xyz = ns.unit_vectors(lat, lon)
        chord = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
        np.testing.assert_allclose(ns.km_of_chord(chord), distance_matrix(lat, lon), atol=1e-6)

    def test_two_stations_500_m_apart_are_one_site(self):
        lat = np.array([40.0, 40.0 + 0.5 / 111.19, 40.0 + 5.0 / 111.19])
        lon = np.array([10.0, 10.0, 10.0])
        s = ns.Sites(lat, lon)
        self.assertEqual(s.n_sites, 2)
        self.assertEqual(list(s.site_of_station), [0, 0, 1])
        self.assertEqual(list(s.n_stations), [2, 1])
        self.assertAlmostEqual(float(ns.great_circle_km(s.lat[0], s.lon[0], 40.0, 10.0)), 0.25, places=3)

    def test_sites_at_date_line_and_pole(self):
        # 220 m apart across the date line; 1.1 km apart across the pole; 4.4 km apart across the pole
        lat = np.array([10.0, 10.0, 89.995, 89.995, -89.98, -89.98])
        lon = np.array([179.999, -179.999, 0.0, 180.0, 0.0, 180.0])
        s = ns.Sites(lat, lon)
        self.assertEqual(list(s.site_of_station), [0, 0, 1, 1, 2, 3])
        self.assertAlmostEqual(abs(float(s.lon[0])), 180.0, places=6)
        self.assertAlmostEqual(float(s.lat[1]), 90.0, places=6)

    def test_merging_radius_is_2_km(self):
        # 1.9 km apart: one site; 2.1 km apart: two sites
        for km, n_sites in ((1.9, 1), (2.1, 2)):
            s = ns.Sites(np.array([40.0, 40.0 + km / 111.19]), np.array([10.0, 10.0]))
            self.assertAlmostEqual(float(ns.great_circle_km(40.0, 10.0, 40.0 + km / 111.19, 10.0)), km, places=2)
            self.assertEqual(s.n_sites, n_sites, km)
        east = 2.1 / (111.19 * math.cos(math.radians(40.0)))
        self.assertEqual(ns.Sites(np.array([40.0, 40.0]), np.array([10.0, 10.0 + east])).n_sites, 2)
        self.assertEqual(ns.Sites(np.array([40.0, 40.0]), np.array([10.0, 10.0 + east * 1.9 / 2.1])).n_sites, 1)

    def test_site_is_a_chain_of_close_stations(self):
        # single linkage: 1.5 km steps, ends 3 km apart
        lat = 40.0 + np.array([0.0, 1.5, 3.0, 10.0]) / 111.19
        s = ns.Sites(lat, np.zeros(4))
        self.assertEqual(list(s.site_of_station), [0, 0, 0, 1])

    def test_site_value_is_median_of_valid_stations(self):
        lat = 40.0 + np.array([0.0, 0.5, 1.0, 50.0, 50.4, 100.0]) / 111.19
        s = ns.Sites(lat, np.zeros(6))
        self.assertEqual(list(s.site_of_station), [0, 0, 0, 1, 1, 2])
        nan = np.nan
        v = np.array([[1.0, nan, nan, 5.0],
                      [9.0, 2.0, nan, 1.0],
                      [3.0, 4.0, nan, 3.0],
                      [1.0, nan, nan, 7.0],
                      [2.0, 6.0, nan, nan],
                      [8.0, nan, 4.0, 0.0]], dtype=np.float32)
        r = s.reduce(v)
        np.testing.assert_array_equal(r, np.array([[3.0, 3.0, nan, 3.0],
                                                   [1.5, 6.0, nan, 7.0],
                                                   [8.0, nan, 4.0, 0.0]], dtype=np.float32))

    def test_neighbourhood_members_against_brute_force(self):
        rng = np.random.default_rng(2)
        # clusters: mid-latitude, across the date line, around the north pole
        lat = np.r_[rng.uniform(35, 38, 80), rng.uniform(-2, 2, 80), rng.uniform(87.5, 90, 60)]
        lon = np.r_[rng.uniform(10, 14, 80), (rng.uniform(178, 182, 80) + 180) % 360 - 180, rng.uniform(-180, 180, 60)]
        xyz = ns.unit_vectors(lat, lon)
        d = distance_matrix(lat, lon)
        for radius, size in ((75.0, 8), (300.0, 12)):
            members = ns.neighbourhood_members(xyz, radius, size)
            for i in range(len(lat)):
                order = np.argsort(d[i], kind="stable")
                expect = [j for j in order if j != i and d[i, j] < radius][:size - 1]
                self.assertEqual(members[i, 0], i)
                got = [int(m) for m in members[i, 1:] if m >= 0]
                self.assertEqual(got, [int(j) for j in expect])
                self.assertTrue((members[i, 1 + len(got):] == -1).all())

    def test_box_centres_and_zone(self):
        lat = np.array([10.0, 10.0, 12.0, 9.0, 10.0, 10.0, 10.0])
        lon = np.array([5.0, 6.0, 5.0, 5.0, 179.5, -179.5, -175.0])
        box = (10.0, 12.0, 5.0, 6.0)                                 # edges included
        self.assertEqual(ns.in_box(lat, lon, box).tolist(), [True, True, True, False, False, False, False])
        self.assertEqual(ns.in_box(lat, lon + 360.0, box).tolist(), ns.in_box(lat, lon, box).tolist())
        across = (9.5, 10.5, 179.0, -179.0)                          # crosses the date line
        self.assertEqual(ns.in_box(lat, lon, across).tolist(), [False] * 4 + [True, True, False])
        self.assertEqual(ns.in_box(lat, lon, (9.5, 10.5, 179.0, 181.0)).tolist(),
                         ns.in_box(lat, lon, across).tolist())
        with self.assertRaises(ValueError):
            ns.in_box(lat, lon, (12.0, 10.0, 5.0, 6.0))
        members = {"local": np.array([[0, 1, -1], [1, 0, 2], [2, 1, -1], [3, -1, -1]]),
                   "regional": np.array([[0, 3, -1], [1, 0, -1], [2, -1, -1], [3, 2, 1]])}
        centres = np.array([False, True, False, False])
        self.assertEqual(ns.zone_of_centres(members, centres).tolist(), [True, True, True, False])
        m = ns.centre_members(members["local"], centres)
        self.assertEqual(m.tolist(), [[-1, -1, -1], [1, 0, 2], [-1, -1, -1], [-1, -1, -1]])
        self.assertEqual(members["local"][0].tolist(), [0, 1, -1])          # the input is not changed

    def test_ring_lists_against_brute_force(self):
        rng = np.random.default_rng(3)
        lat = np.r_[np.degrees(np.arcsin(rng.uniform(-1, 1, 300))), rng.uniform(-10, 10, 100), rng.uniform(80, 90, 60)]
        lon = np.r_[rng.uniform(-180, 180, 300), (rng.uniform(170, 190, 100) + 180) % 360 - 180,
                    rng.uniform(-180, 180, 60)]
        xyz = ns.unit_vectors(lat, lon)
        d = distance_matrix(lat, lon)
        for inner, outer in ((400.0, 1500.0), (0.0, 800.0)):
            indptr, indices = ns.ring_lists(xyz, inner, outer, block=64)
            total = 0
            for i in range(len(lat)):
                expect = np.flatnonzero((d[i] >= inner) & (d[i] <= outer) & (np.arange(len(lat)) != i))
                np.testing.assert_array_equal(indices[indptr[i]:indptr[i + 1]], expect)
                total += len(expect)
            self.assertEqual(total, len(indices))
        # the inner 400 km are excluded: no ring member is closer
        indptr, indices = ns.ring_lists(xyz, 400.0, 1500.0)
        src = np.repeat(np.arange(len(lat)), np.diff(indptr))
        self.assertGreaterEqual(d[src, indices].min(), 400.0)
        self.assertLessEqual(d[src, indices].max(), 1500.0)


class TestRingCommonMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 41 x 41 lattice with 55 km spacing: about 2200 km across
        cls.lat, cls.lon = lattice(41, 41, spacing_km=55.0, lat0=30.0, lon0=-20.0)
        cls.xyz = ns.unit_vectors(cls.lat, cls.lon)
        cls.rings = ns.ring_lists(cls.xyz)
        centre = 20 * 41 + 20
        cls.d_centre = ns.great_circle_km(cls.lat[centre], cls.lon[centre], cls.lat, cls.lon)

    def test_ring_median_against_brute_force(self):
        rng = np.random.default_rng(4)
        lat, lon = lattice(12, 12, spacing_km=150.0, lat0=20.0, lon0=170.0)
        lon = (lon + 180) % 360 - 180                       # crosses the date line
        xyz = ns.unit_vectors(lat, lon)
        d = distance_matrix(lat, lon)
        v = rng.standard_normal((len(lat), 9)).astype(np.float32)
        v[rng.random(v.shape) < 0.3] = np.nan
        v[:, 4] = np.nan
        v[5] = np.nan
        rings = ns.ring_lists(xyz)
        got = ns.ring_median(v, rings, 8)
        for threads, width in ((3, 64), (1, 2), (2, 1), (4, 1000)):
            np.testing.assert_array_equal(ns.ring_median(v, rings, 8, threads=threads, width=width), got)
        # only some rows wanted: those are unchanged (their rings still hold every site), the rest NaN
        rows = rng.random(len(lat)) < 0.4
        for threads, width in ((1, 64), (3, 2)):
            part = ns.ring_median(v, rings, 8, threads=threads, width=width, rows=rows)
            np.testing.assert_array_equal(part[rows], got[rows])
            self.assertTrue(np.isnan(part[~rows]).all())
        self.assertTrue(np.isnan(ns.ring_median(v, rings, 8, rows=np.zeros(len(lat), dtype=bool))).all())
        with self.assertRaises(ValueError):
            ns.ring_median(v, rings, 8, rows=np.ones(3, dtype=bool))
        for i in range(len(lat)):
            ring = (d[i] >= 400.0) & (d[i] <= 1500.0)
            for t in range(v.shape[1]):
                vals = v[ring, t]
                vals = vals[np.isfinite(vals)]
                if len(vals) >= 8 and np.isfinite(v[i, t]):
                    self.assertAlmostEqual(float(got[i, t]), float(np.median(vals.astype(np.float64))), places=6)
                else:
                    self.assertTrue(np.isnan(got[i, t]))

    def test_common_field_is_removed(self):
        rng = np.random.default_rng(5)
        common = rng.standard_normal(6).astype(np.float32) * 3
        field = np.tile(common, (len(self.lat), 1))
        med = ns.ring_median(field, self.rings)
        self.assertTrue(np.isfinite(med).all())
        np.testing.assert_array_equal(field - med, np.zeros_like(field))

    def test_local_signal_unchanged_and_no_halo(self):
        rng = np.random.default_rng(6)
        common = rng.standard_normal(4).astype(np.float32)
        signal_sites = self.d_centre <= 100.0
        self.assertGreaterEqual(int(signal_sites.sum()), 5)
        halo_sites = (self.d_centre >= 200.0) & (self.d_centre <= 400.0)
        # (1) without noise: the residual is the signal at its sites and exactly zero elsewhere
        field = np.tile(common, (len(self.lat), 1))
        field[signal_sites] += np.float32(10.0)
        res = field - ns.ring_median(field, self.rings)
        np.testing.assert_allclose(res[signal_sites], 10.0, atol=1e-5)
        np.testing.assert_array_equal(res[~signal_sites], 0.0)
        self.assertTrue((res[halo_sites] == 0.0).all())
        # (2) with unit noise: the ring median at the signal sites does not change at all
        # (no signal site lies in the ring of another), and it changes by very little elsewhere
        noise = rng.standard_normal((len(self.lat), 4)).astype(np.float32)
        with_signal = noise.copy()
        with_signal[signal_sites] += np.float32(10.0)
        m0 = ns.ring_median(noise, self.rings)
        m1 = ns.ring_median(with_signal, self.rings)
        np.testing.assert_array_equal(m0[signal_sites], m1[signal_sites])
        self.assertLess(float(np.abs(m1 - m0)[halo_sites].max()), 0.05)
        self.assertLess(float(np.abs(m1 - m0).max()), 0.05)

    def test_fewer_than_8_ring_sites_excludes_the_site(self):
        # a target with ring sites 500 km away (along a meridian and the equator), 8 or 7 of them
        def setup(n_ring):
            lat = np.r_[0.0, 500.0 / 111.19 + 0.3 * np.arange(n_ring)]
            lon = np.zeros(n_ring + 1)
            return ns.ring_lists(ns.unit_vectors(lat, lon))
        v8 = np.arange(9 * 3, dtype=np.float32).reshape(9, 3)
        m = ns.ring_median(v8, setup(8))
        np.testing.assert_allclose(m[0], np.median(v8[1:], axis=0))
        v7 = v8[:8]
        self.assertTrue(np.isnan(ns.ring_median(v7, setup(7))[0]).all())
        # 8 ring sites, one of them invalid at the second time only: excluded at that time only
        v = v8.copy()
        v[3, 1] = np.nan
        m = ns.ring_median(v, setup(8))
        self.assertTrue(np.isfinite(m[0, 0]) and np.isnan(m[0, 1]) and np.isfinite(m[0, 2]))
        # a lower minimum is honoured
        self.assertTrue(np.isfinite(ns.ring_median(v, setup(8), min_sites=7)[0]).all())

    def test_ring_settings_per_lag_and_group(self):
        self.assertEqual(ns.ring_settings(None, 30, "H"),
                         {"inner_km": 400.0, "outer_km": 1500.0, "min_sites": 8, "enabled": True})
        cfg = {"default": {"outer_km": 1200}, "lags": {"30": {"U": {"outer_km": 900, "min_sites": 5},
                                                              "H": {"enabled": False}}}}
        self.assertEqual(ns.ring_settings(cfg, 30, "U"),
                         {"inner_km": 400.0, "outer_km": 900.0, "min_sites": 5, "enabled": True})
        self.assertFalse(ns.ring_settings(cfg, 30, "H")["enabled"])
        self.assertEqual(ns.ring_settings(cfg, 7, "H")["outer_km"], 1200.0)
        self.assertTrue(ns.ring_settings(cfg, 7, "H")["enabled"])
        with self.assertRaises(ValueError):
            ns.ring_settings({"default": {"outer": 3}}, 7, "H")
        with self.assertRaises(ValueError):
            ns.ring_settings({"default": {"inner_km": 900, "outer_km": 800}}, 7, "H")
        with self.assertRaises(ValueError):
            ns.ring_settings(None, 7, "E")

    def test_scaling_of_ring_corrected_series(self):
        rng = np.random.default_rng(7)
        lag = 30
        grid = 49353 + 7 * np.arange(1200)                  # 23 years
        res = [np.full((3, len(grid)), np.nan) for _ in range(3)]
        for c, sd in enumerate((2.0, 3.0, 7.0)):
            res[c][0] = sd * rng.standard_normal(len(grid))
            res[c][1, 500:540] = sd * rng.standard_normal(40)     # 280 days < 10 lags: descriptive
        res[2][0, :] = np.nan                                     # no vertical at site 0
        z, desc = ns.scale_sites(grid, res, lag)
        self.assertEqual(z.shape, (3, 3, len(grid)))
        self.assertEqual(desc.tolist(), [[False, False, True], [True, True, True], [True, True, True]])
        for c in range(2):
            v = z[c, 0]
            sd = 1.4826 * np.median(np.abs(v - np.median(v)))
            self.assertAlmostEqual(float(sd), 1.0, delta=0.06)
        self.assertTrue(np.isnan(z[:, 1]).all() and np.isnan(z[:, 2]).all() and np.isnan(z[2, 0]).all())
        self.assertLessEqual(float(np.nanmax(np.abs(z))), ns.Z_CLIP)

    def test_descriptive_rule_of_pass_b(self):
        # A component with fewer than 10 lags of valid values gets no z in pass B, whatever
        # scale it is given: here the scaling rule is replaced by one that returns a scale
        # for such a component too (the per-station stage fills it from shorter lags).
        rng = np.random.default_rng(71)
        lag = 240
        grid = 49353 + 60 * np.arange(140)                   # 23 years
        res = [np.full((3, len(grid)), np.nan) for _ in range(3)]
        for c in range(3):
            res[c][0] = rng.standard_normal(len(grid))
            res[c][1, 30:69] = rng.standard_normal(39)       # 2340 days < 10 lags
            res[c][2, 30:70] = rng.standard_normal(40)       # 2400 days: counted
        real_rule = stage.yearly_scale

        def with_a_scale(grid_, r, tau):
            years, s_year, record_sd, desc, n_valid = real_rule(grid_, r, tau)
            return years, np.where(np.isfinite(s_year), s_year, 1.0), record_sd, desc, n_valid

        for rule in (real_rule, with_a_scale):
            with mock.patch.object(stage, "yearly_scale", rule):
                z, desc = ns.scale_sites(grid, res, lag)
            self.assertEqual(desc.tolist(), [[False] * 3, [True] * 3, [False] * 3])
            self.assertTrue(np.isnan(z[:, 1]).all())
            self.assertTrue(np.isfinite(z[:, 0]).all())
            self.assertEqual(int(np.isfinite(z[0, 2]).sum()), 40)

    def test_ring_corrected_series_is_centred_before_scaling(self):
        rng = np.random.default_rng(72)
        grid = 49353 + 7 * np.arange(1200)
        base = [rng.standard_normal((1, len(grid))) for _ in range(3)]
        z0, _ = ns.scale_sites(grid, base, 30)
        z1, _ = ns.scale_sites(grid, [b + 5.0 for b in base], 30)
        np.testing.assert_allclose(z1, z0, atol=1e-5)
        self.assertLess(abs(float(np.median(z1[0, 0]))), 1e-6)


class TestPairCorrelation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(8)
        n, n_t = 90, 3000
        cls.lat = rng.uniform(30, 43, n)
        cls.lon = rng.uniform(170, 186, n)                    # crosses the date line
        cls.lon = (cls.lon + 180) % 360 - 180
        cls.xyz = ns.unit_vectors(cls.lat, cls.lon)
        cls.d = distance_matrix(cls.lat, cls.lon)
        chol = np.linalg.cholesky(np.exp(-cls.d / 300.0) + 1e-9 * np.eye(n))
        cls.field = (chol @ rng.standard_normal((n, n_t))).astype(np.float32)
        cls.field2 = (chol @ rng.standard_normal((n, n_t))).astype(np.float32)
        cls.edges = [0.0, 100.0, 200.0, 400.0, 800.0, 1600.0]

    def brute(self, fields, min_common=100):
        n = len(self.lat)
        per_bin = [[] for _ in range(len(self.edges) - 1)]
        total = np.zeros(len(self.edges) - 1, dtype=int)
        for i in range(n):
            for j in range(i + 1, n):
                b = np.searchsorted(self.edges, self.d[i, j], side="right") - 1
                if b < 0 or b >= len(self.edges) - 1:
                    continue
                total[b] += 1
                rs = []
                for f in fields:
                    ok = np.isfinite(f[i]) & np.isfinite(f[j])
                    if ok.sum() >= min_common:
                        rs.append(np.corrcoef(f[i][ok].astype(float), f[j][ok].astype(float))[0, 1])
                if rs:
                    per_bin[b].append(np.mean(rs))
        return total, per_bin

    def test_all_pairs_against_brute_force(self):
        f = self.field.copy()
        f[np.random.default_rng(9).random(f.shape) < 0.2] = np.nan
        f[0, 50:] = np.nan                                    # site 0: only 50 times at most
        out = ns.pair_correlation_by_distance(f, self.xyz, self.edges, max_pairs_per_bin=10 ** 6, min_common=100)
        total, per_bin = self.brute([f])
        np.testing.assert_array_equal(out["n_pairs_total"], total)
        np.testing.assert_array_equal(out["n_pairs_sampled"], total)
        np.testing.assert_array_equal(out["n_pairs"], [len(x) for x in per_bin])
        self.assertLess(int(out["n_pairs"].sum()), int(total.sum()))          # pairs with site 0 dropped
        self.assertEqual(int(total.sum()) - int(out["n_pairs"].sum()),
                         int(((self.d[0, 1:] < self.edges[-1])).sum()))
        for b, vals in enumerate(per_bin):
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            self.assertAlmostEqual(float(out["median"][b]), med, places=6)
            self.assertAlmostEqual(float(out["q25"][b]), q25, places=6)
            self.assertAlmostEqual(float(out["q75"][b]), q75, places=6)

    def test_follows_the_built_in_decay(self):
        out = ns.pair_correlation_by_distance(self.field, self.xyz, self.edges, max_pairs_per_bin=10 ** 6)
        self.assertTrue((np.diff(out["median"]) < 0).all())
        self.assertTrue((out["q25"] <= out["median"]).all() and (out["median"] <= out["q75"]).all())
        for b in range(len(self.edges) - 1):
            lo, hi = math.exp(-self.edges[b + 1] / 300.0), math.exp(-self.edges[b] / 300.0)
            self.assertTrue(lo - 0.05 <= out["median"][b] <= hi + 0.05)

    def test_two_fields_give_the_mean_correlation(self):
        out = ns.pair_correlation_by_distance([self.field, self.field2], self.xyz, self.edges,
                                              max_pairs_per_bin=10 ** 6)
        _, per_bin = self.brute([self.field, self.field2])
        for b, vals in enumerate(per_bin):
            self.assertAlmostEqual(float(out["median"][b]), float(np.median(vals)), places=6)

    def test_random_sample_is_seeded_and_capped(self):
        full = ns.pair_correlation_by_distance(self.field, self.xyz, self.edges, max_pairs_per_bin=10 ** 6)
        a = ns.pair_correlation_by_distance(self.field, self.xyz, self.edges, max_pairs_per_bin=60, seed=5)
        b = ns.pair_correlation_by_distance(self.field, self.xyz, self.edges, max_pairs_per_bin=60, seed=5)
        c = ns.pair_correlation_by_distance(self.field, self.xyz, self.edges, max_pairs_per_bin=60, seed=6)
        np.testing.assert_array_equal(a["n_pairs_sampled"], np.minimum(full["n_pairs_total"], 60))
        np.testing.assert_array_equal(a["n_pairs_total"], full["n_pairs_total"])
        np.testing.assert_array_equal(a["median"], b["median"])
        self.assertFalse(np.array_equal(a["median"], c["median"]))
        big = full["n_pairs_total"] > 60
        self.assertTrue(big.any())
        self.assertLess(float(np.abs(a["median"] - full["median"])[big].max()), 0.12)
        small = ~big
        np.testing.assert_allclose(a["median"][small], full["median"][small])

    def test_bad_bins_are_refused(self):
        with self.assertRaises(ValueError):
            ns.pair_correlation_by_distance(self.field, self.xyz, [100.0, 50.0])


class TestCoherence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lat, cls.lon = lattice(12, 15)
        cls.xyz = ns.unit_vectors(cls.lat, cls.lon)
        cls.nbs = ns.build_neighbourhoods(cls.xyz)

    def noise(self, seed, n_t, missing=0.0):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((3, len(self.lat), n_t)).astype(np.float32)
        if missing:
            z[rng.random(z.shape) < missing] = np.nan
        return z

    def test_dense_statistics_and_seasonal_detection(self):
        # the dense values are those of coherence_dense; with factors 1 the seasonal route gives the
        # detections of detect_field, the floor raised alike; with winter noise shared by all sites
        # the factors move the large values out of winter
        from faultline import seasonal as se
        n_t = 8 * 365
        grid = np.arange(52000, 52000 + n_t, dtype=np.int64)
        z = self.noise(11, n_t, missing=0.02)
        months = (grid.astype("timedelta64[D]") + np.datetime64("1858-11-17")).astype(
            "datetime64[M]").astype(np.int64) % 12 + 1
        winter = np.isin(months, (11, 12, 1, 2, 3))
        shared = np.random.default_rng(12).standard_normal((3, 1, n_t)).astype(np.float32)
        z = z + np.where(winter, 0.4, 0.0).astype(np.float32) * shared          # neighbours share winter noise
        nbs = {"local": self.nbs["local"]}
        field = ns.ArrayField(*z)
        rows, dense, valid = ns.dense_statistics(field, nbs, chunk=500)
        ref_ = ns.coherence_dense(z[0][:, :50], z[1][:, :50], z[2][:, :50], nbs["local"].members)
        for stat in ns.STATISTICS:
            v, f, n = dense[("local", stat)]
            np.testing.assert_allclose(v[:, :50], ref_[stat][rows["local"]], rtol=2e-5, atol=1e-5)
            np.testing.assert_allclose(f[:, :50], ref_[stat + "_full"][rows["local"]], rtol=2e-5, atol=1e-5)
        thr = {k: np.asarray(v) for k, v in ns.DEFAULT_THRESHOLDS.items()}
        plain, pv = ns.detect_field(field, nbs, thr, chunk=500, max_detections=3000)
        with mock.patch.object(se, "pooled_factor", lambda v, g: (np.ones(v.shape[1]), {})):
            same, sv = ns.detect_field(field, nbs, thr, chunk=500, max_detections=3000, season_grid=grid)
        self.assertEqual(list(plain), list(same))
        for stream in plain:
            self.assertEqual(plain[stream]["floor"], same[stream]["floor"], stream)
            for k in ("site", "t", "value", "full", "n"):
                np.testing.assert_allclose(plain[stream][k], same[stream][k], rtol=2e-5, err_msg=stream + k)
        self.assertGreater(plain["local_C1H"]["floor"], thr["C1H"][0])           # the floor was raised
        np.testing.assert_array_equal(pv["H"], sv["H"])
        info = {}
        scaled, _ = ns.detect_field(field, nbs, thr, chunk=500, max_detections=10 ** 9, season_grid=grid,
                                    season_info=info)
        self.assertEqual(sorted(info), sorted(plain))
        self.assertEqual(info["local_C1H"]["knots_set"], info["local_C1H"]["knots"])
        raw, _ = ns.detect_field(field, nbs, thr, chunk=500, max_detections=10 ** 9)
        for stream in ("local_C1H", "local_C2U"):
            share = [winter[t[stream]["t"]].mean() for t in (raw, scaled)]
            self.assertGreater(share[0], 0.8, stream)
            self.assertLess(share[1], 0.65, stream)
        with self.assertRaises(ValueError):
            ns.detect_field(field, nbs, thr, season_grid=grid[:-1])
        with mock.patch.object(ns, "DENSE_MAX_BYTES", 1.0), self.assertRaises(MemoryError):
            ns.dense_statistics(field, nbs)

    def test_explicit_numbers_and_normalisation_by_valid_sites(self):
        # four sites within a few km of each other (but more than 2 km apart): one neighbourhood
        lat = 40.0 + np.array([0.0, 5.0, 10.0, 15.0]) / 111.19
        members = ns.neighbourhood_members(ns.unit_vectors(lat, np.zeros(4)), 75.0, 8)
        nan = np.nan
        E = np.array([[1.0], [2.0], [3.0], [nan]])
        N = np.array([[0.0], [0.0], [0.0], [5.0]])
        U = np.array([[2.0], [nan], [-1.0], [3.0]])
        out = ns.coherence_dense(E, N, U, members)
        for i in range(4):
            self.assertEqual(out["nH"][i, 0], 3)
            self.assertEqual(out["nU"][i, 0], 3)
            self.assertAlmostEqual(out["SE"][i, 0], 6 / math.sqrt(3))
            self.assertAlmostEqual(out["SN"][i, 0], 0.0)
            self.assertAlmostEqual(out["SU"][i, 0], 4 / math.sqrt(3))
            self.assertAlmostEqual(out["C1H_full"][i, 0], 12.0)
            self.assertAlmostEqual(out["C1H"][i, 0], 4.5)               # (1 + 2)^2 / 2
            self.assertAlmostEqual(out["C2H_full"][i, 0], (14 - 6) / math.sqrt(12))
            self.assertAlmostEqual(out["C2H"][i, 0], (5 - 4) / math.sqrt(8))
            self.assertAlmostEqual(out["C1U_full"][i, 0], 16 / 3)
            self.assertAlmostEqual(out["C1U"][i, 0], 0.5)               # (2 - 1)^2 / 2
            self.assertAlmostEqual(out["C2U_full"][i, 0], (14 - 3) / math.sqrt(6))
            self.assertAlmostEqual(out["C2U"][i, 0], (5 - 2) / math.sqrt(4))

    def test_leave_one_out_is_exact_for_mixed_signs(self):
        lat = 40.0 + np.array([0.0, 5.0, 10.0]) / 111.19
        members = ns.neighbourhood_members(ns.unit_vectors(lat, np.zeros(3)), 75.0, 8)
        U = np.array([[3.0], [3.0], [-8.0]])
        out = ns.coherence_dense(np.zeros((3, 1)), np.zeros((3, 1)), U, members)
        # leaving out the largest |z| gives 18, leaving out a +3 gives 12.5: the minimum is 12.5
        self.assertAlmostEqual(out["C1U_loo"][0, 0], 12.5)
        self.assertAlmostEqual(out["C1U_full"][0, 0], 4 / 3)
        self.assertAlmostEqual(out["C1U"][0, 0], 4 / 3)             # detection value: the smaller one
        # opposite signs: the leave-one-out minimum exceeds the whole-neighbourhood value,
        # the detection value is the whole-neighbourhood value
        lat = 40.0 + np.array([0.0, 5.0, 10.0, 15.0]) / 111.19
        members = ns.neighbourhood_members(ns.unit_vectors(lat, np.zeros(4)), 75.0, 8)
        U = np.array([[8.0], [8.0], [-8.0], [-8.0]])
        out = ns.coherence_dense(np.zeros((4, 1)), np.zeros((4, 1)), U, members)
        self.assertAlmostEqual(out["C1U_full"][0, 0], 0.0)
        self.assertAlmostEqual(out["C1U_loo"][0, 0], 64 / 3)
        self.assertAlmostEqual(out["C1U"][0, 0], 0.0)
        tables, _ = ns.detect_field(ns.ArrayField(np.zeros((4, 1)), np.zeros((4, 1)), U),
                                    {"local": ns.Neighbourhood("local", members)},
                                    thresholds={"C1U": np.array([0.5, 9.0]), "C2U": np.array([4.0, 8.0])})
        self.assertEqual(len(tables["local_C1U"]["site"]), 0)       # no detection from opposite signs
        self.assertEqual(len(tables["local_C2U"]["site"]), 4)       # the energy statistic still sees them
        np.testing.assert_allclose(tables["local_C2U"]["value"], (3 * 64 - 3) / math.sqrt(6), rtol=1e-6)
        # the energy statistic: a whole value below the leave-one-out minimum cannot occur for
        # n >= 3 unless all energies are small; the smaller one is used in every case
        U = np.array([[0.1], [0.1], [0.1], [0.1]])
        out = ns.coherence_dense(np.zeros((4, 1)), np.zeros((4, 1)), U, members)
        self.assertAlmostEqual(out["C2U"][0, 0], min(out["C2U_full"][0, 0], out["C2U_loo"][0, 0]))
        self.assertLess(out["C2U_full"][0, 0], out["C2U_loo"][0, 0])

    def test_dense_against_plain_loops(self):
        rng = np.random.default_rng(10)
        lat, lon = lattice(5, 6, spacing_km=30.0)
        members = ns.neighbourhood_members(ns.unit_vectors(lat, lon), 75.0, 8)
        z = 3.0 * rng.standard_normal((3, 30, 25))
        z[rng.random(z.shape) < 0.35] = np.nan
        z[:, :, 3] = np.nan
        got = ns.coherence_dense(z[0], z[1], z[2], members)
        want = brute_statistics(z[0], z[1], z[2], members)
        for k, w in want.items():
            np.testing.assert_allclose(got[k], w, rtol=1e-10, atol=1e-10, equal_nan=True, err_msg=k)
        self.assertTrue(np.isnan(got["C1H"]).any() and np.isfinite(got["C1H"]).any())

    def test_independent_unit_noise(self):
        z = self.noise(11, 600, missing=0.1)
        out = ns.coherence_dense(z[0], z[1], z[2], self.nbs["regional"].members)
        self.assertGreater(int(np.isfinite(out["SE"]).sum()), 100000)
        self.assertGreater(len(np.unique(out["nH"])), 4)             # the number of valid sites varies
        for s in ("SE", "SN", "SU"):
            self.assertAlmostEqual(float(np.nanvar(out[s])), 1.0, delta=0.03, msg=s)
            self.assertAlmostEqual(float(np.nanmean(out[s])), 0.0, delta=0.03, msg=s)
        self.assertAlmostEqual(float(np.nanmean(out["C1H_full"])), 2.0, delta=0.05)
        self.assertAlmostEqual(float(np.nanmean(out["C1U_full"])), 1.0, delta=0.03)
        for s in ("C2H_full", "C2U_full"):
            self.assertAlmostEqual(float(np.nanmean(out[s])), 0.0, delta=0.03, msg=s)
            self.assertAlmostEqual(float(np.nanvar(out[s])), 1.0, delta=0.05, msg=s)
        # same expectation for every number of valid sites (the normalisation uses the valid count)
        for n in (8, 10, 12):
            sel = out["nH"] == n
            self.assertGreater(int(sel.sum()), 5000)
            self.assertAlmostEqual(float(out["SE"][sel].var()), 1.0, delta=0.08)
            self.assertAlmostEqual(float(out["C2H_full"][sel].mean()), 0.0, delta=0.08)

    def test_fewer_than_three_valid_sites_give_nan(self):
        z = self.noise(12, 5)
        members = self.nbs["local"].members
        centre = 6 * 15 + 7
        mem = members[centre]
        self.assertEqual(int((mem >= 0).sum()), 8)
        z[:, mem[2:], 0] = np.nan              # two valid sites at time 0
        z[:, mem[3:], 1] = np.nan              # three valid sites at time 1
        z[0, mem[2:], 2] = np.nan              # east missing: horizontal invalid, vertical valid
        out = ns.coherence_dense(z[0], z[1], z[2], members)
        for k in ("C1H", "C1U", "C2H", "C2U", "C1H_full", "C2U_full", "SE", "SU"):
            self.assertTrue(np.isnan(out[k][centre, 0]), k)
            self.assertTrue(np.isfinite(out[k][centre, 1]), k)
        self.assertTrue(np.isnan(out["C1H"][centre, 2]) and np.isnan(out["C2H"][centre, 2]))
        self.assertTrue(np.isfinite(out["C1U"][centre, 2]) and np.isfinite(out["C2U"][centre, 2]))
        tables, _ = ns.detect_field(ns.ArrayField(*z), {"local": self.nbs["local"]},
                                    {s: np.array([-1e9]) for s in ns.STATISTICS})
        t = tables["local_C1H"]
        self.assertFalse(((t["site"] == centre) & (t["t"] == 0)).any())
        self.assertTrue(((t["site"] == centre) & (t["t"] == 1)).any())
        # an isolated site (no neighbours) never has a value
        lat = np.r_[self.lat, 0.0]
        lon = np.r_[self.lon, 0.0]
        members = ns.neighbourhood_members(ns.unit_vectors(lat, lon), 75.0, 8)
        zz = np.random.default_rng(1).standard_normal((3, len(lat), 4))
        out = ns.coherence_dense(zz[0], zz[1], zz[2], members)
        self.assertTrue(np.isnan(out["C1H"][-1]).all() and np.isnan(out["C2U"][-1]).all())

    def test_coherent_offset_is_found_by_c1_alternating_by_c2(self):
        n_t = 900
        members = self.nbs["local"].members
        centre = 6 * 15 + 7
        six = members[centre][:6]
        window = slice(300, 400)
        outside = np.r_[0:300, 400:n_t]

        def run(signs):
            z = self.noise(13, n_t)
            z[0][six, window] += (1.5 * np.asarray(signs, dtype=np.float32))[:, None]
            return ns.coherence_dense(z[0], z[1], z[2], members)

        same = run([1, 1, 1, 1, 1, 1])
        alt = run([1, -1, 1, -1, 1, -1])
        # coherent offset: C1 (leave-one-out) in the window lies far above its usual values
        c1 = same["C1H"][centre]
        self.assertGreater(float(np.median(c1[window])), float(np.percentile(c1[outside], 97)))
        self.assertGreater(float(np.mean(c1[window] > np.percentile(c1[outside], 99))), 0.3)
        # alternating signs: C1 does not respond, C2 does
        c1 = alt["C1H"][centre]
        self.assertLess(float(np.median(c1[window])), float(np.percentile(c1[outside], 75)))
        c2 = alt["C2H"][centre]
        self.assertGreater(float(np.median(c2[window])), float(np.percentile(c2[outside], 85)))
        blocks = c2[outside].reshape(-1, 100).mean(axis=1)
        self.assertGreater(float(c2[window].mean()), float(blocks.mean() + 6 * blocks.std(ddof=1)))
        # C2 also sees the coherent offset
        c2 = same["C2H"][centre]
        self.assertGreater(float(c2[window].mean()), float(blocks.mean() + 6 * blocks.std(ddof=1)))

    def test_single_wild_site_gives_no_detection(self):
        rng = np.random.default_rng(14)
        n_t = 50
        wild = 6 * 15 + 7
        quiet = (0.1 * rng.standard_normal((3, len(self.lat), n_t))).astype(np.float32)
        quiet[:, wild, :] = 8.0
        for name, nb in self.nbs.items():
            out = ns.coherence_dense(quiet[0], quiet[1], quiet[2], nb.members)
            contains = (nb.members == wild).any(axis=1)
            # the whole-neighbourhood values are large ...
            self.assertGreater(float(out["C1H_full"][contains].min()), 9.0)
            self.assertGreater(float(out["C2H_full"][contains].min()), 15.0)
            self.assertGreater(float(out["C2U_full"][contains].min()), 10.0)
            # ... the leave-one-out values are not
            for s in ("C1H", "C1U"):
                self.assertLess(float(np.nanmax(out[s])), 0.2, (name, s))
            for s in ("C2H", "C2U"):
                self.assertLess(float(np.nanmax(out[s])), 0.0, (name, s))
        tables, _ = ns.detect_field(ns.ArrayField(*quiet), self.nbs)
        for stream, t in tables.items():
            self.assertEqual(len(t["site"]), 0, stream)
        # with unit noise around it: the value used never exceeds the statistic of the other sites alone
        z = self.noise(15, n_t)
        z[:, wild, :] = 8.0
        without = z.copy()
        without[:, wild, :] = np.nan
        nb = self.nbs["local"]
        a = ns.coherence_dense(z[0], z[1], z[2], nb.members)
        b = ns.coherence_dense(without[0], without[1], without[2], nb.members)
        contains = (nb.members == wild).any(axis=1)
        for s in ns.STATISTICS:
            self.assertTrue((a[s][contains] <= b[s + "_full"][contains] + 1e-9).all(), s)

    def field_with_events(self, seed, n_t=260):
        z = self.noise(seed, n_t, missing=0.15)
        rng = np.random.default_rng(seed + 100)
        for _ in range(6):
            c = rng.integers(len(self.lat))
            mem = self.nbs["regional"].members[c]
            mem = mem[mem >= 0]
            t0 = rng.integers(n_t - 12)
            amp = rng.uniform(1.0, 5.0, 3) * rng.choice([-1, 1], 3)
            for comp in range(3):
                z[comp][mem, t0:t0 + rng.integers(1, 12)] += np.float32(amp[comp])
        return np.clip(z, -8, 8)

    def test_fast_detection_equals_thresholded_dense(self):
        z = self.field_with_events(16)
        prep = ns.prepare_chunk(z[0], z[1], z[2])
        for floors in ({"C1H": 3.0, "C1U": 2.0, "C2H": 0.5, "C2U": 0.5},
                       {"C1H": 12.0, "C1U": 9.0, "C2H": 4.0, "C2U": 4.0},
                       {"C1H": 0.0, "C1U": 0.0, "C2H": -1.0, "C2U": -1.0}):
            for nb in self.nbs.values():
                dense = ns.coherence_dense(z[0], z[1], z[2], nb.members)
                got = ns.detect_chunk(nb, prep, floors, batch=777)
                for stat, floor in floors.items():
                    site, col, value, full, n = got[stat]
                    want = dense[stat] > floor
                    near = np.abs(dense[stat] - floor) < 1e-5          # float32 input, float64 reference
                    have = np.zeros_like(want)
                    have[site, col] = True
                    self.assertTrue((have == want)[~near].all(), (nb.name, stat, floor))
                    self.assertGreater(int(want.sum()), 20)
                    np.testing.assert_allclose(value, dense[stat][site, col], rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(full, dense[stat + "_full"][site, col], rtol=1e-5, atol=1e-5)
                    np.testing.assert_array_equal(n, dense["n" + stat[-1]][site, col])
                    # sorted by time, then site
                    self.assertTrue((np.diff(col.astype(np.int64) * 100000 + site) > 0).all())

    def test_detect_field_chunking_and_floor_escalation(self):
        z = self.field_with_events(17)
        field = ns.ArrayField(*z)
        thr = {"C1H": np.array([3.0, 6.0, 12.0, 24.0]), "C1U": np.array([2.0, 4.0, 8.0, 16.0]),
               "C2H": np.array([0.5, 2.0, 4.0, 8.0]), "C2U": np.array([0.5, 2.0, 4.0, 8.0])}
        a, valid_a = ns.detect_field(field, self.nbs, thr, chunk=7)
        b, valid_b = ns.detect_field(field, self.nbs, thr, chunk=1000)
        self.assertEqual(sorted(a), sorted("%s_%s" % (n, s) for n in self.nbs for s in ns.STATISTICS))
        for stream in a:
            for k in ("site", "t", "value", "full", "n"):
                np.testing.assert_array_equal(a[stream][k], b[stream][k])
            self.assertEqual(a[stream]["floor"], thr[a[stream]["stat"]][0])
        np.testing.assert_array_equal(valid_a["H"], (np.isfinite(z[0]) & np.isfinite(z[1])).sum(axis=0))
        np.testing.assert_array_equal(valid_a["U"], np.isfinite(z[2]).sum(axis=0))
        np.testing.assert_array_equal(valid_a["H"], valid_b["H"])
        # a small cap raises the floor; what is left is exactly the table above the new floor
        stream = "regional_C1H"
        n_all = len(b[stream]["site"])
        n_6 = int((b[stream]["value"] > 6.0).sum())
        n_12 = int((b[stream]["value"] > 12.0).sum())
        self.assertTrue(n_all > n_6 > n_12 > 0)
        c, _ = ns.detect_field(field, self.nbs, thr, chunk=7, max_detections=n_6 - 1)
        self.assertEqual(c[stream]["floor"], 12.0)
        sel = b[stream]["value"] > 12.0
        for k in ("site", "t", "value"):
            np.testing.assert_array_equal(c[stream][k], b[stream][k][sel])
        grid = 50000 + 7 * np.arange(z.shape[2])
        members = self.nbs["regional"].members
        full_curve = ns.event_count_curve(b[stream], members, grid, 30, thr["C1H"])
        cut_curve = ns.event_count_curve(c[stream], members, grid, 30, thr["C1H"])
        self.assertTrue((full_curve >= 0).all())
        self.assertEqual(cut_curve.tolist(), [-1, -1] + full_curve[2:].tolist())


class TestEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # a line of sites 50 km apart: the local neighbourhood of site i is {i - 1, i, i + 1}
        lat = 30.0 + 50.0 * np.arange(20) / 111.19
        cls.members = ns.neighbourhood_members(ns.unit_vectors(lat, np.zeros(20)), 75.0, 8)

    def test_line_neighbourhoods(self):
        self.assertEqual(sorted(int(m) for m in self.members[5] if m >= 0), [4, 5, 6])

    def test_linking_within_a_lag(self):
        site = np.array([5, 6, 8, 5, 15, 9])
        mjd = np.array([100, 103, 109, 120, 101, 100])
        n, labels = ns.link_detections(site, mjd, self.members, 7)
        # (5,100)-(6,103)-(8,109) chain through shared sites and times <= 7 days apart;
        # (5,120) too late; (15,101) too far; (9,100) shares a site with (8,109) but 9 days apart
        self.assertEqual(n, 4)
        self.assertEqual(canonical(labels), [0, 0, 0, 1, 2, 3])
        n, labels = ns.link_detections(site, mjd, self.members, 9)
        self.assertEqual(canonical(labels), [0, 0, 0, 1, 2, 0])
        # exactly the window apart is linked, one day more is not
        self.assertEqual(ns.link_detections(np.array([3, 3]), np.array([10, 17]), self.members, 7)[0], 1)
        self.assertEqual(ns.link_detections(np.array([3, 3]), np.array([10, 18]), self.members, 7)[0], 2)
        # neighbourhoods {2,3,4} and {4,5,6} share site 4; {2,3,4} and {5,6,7} share none
        self.assertEqual(ns.link_detections(np.array([3, 5]), np.array([10, 10]), self.members, 7)[0], 1)
        self.assertEqual(ns.link_detections(np.array([3, 6]), np.array([10, 10]), self.members, 7)[0], 2)
        self.assertEqual(ns.link_detections(np.zeros(0, int), np.zeros(0, int), self.members, 7)[0], 0)

    def test_linking_across_adjacent_lags(self):
        ladder = (7, 14, 30)
        # lag 7 and lag 14: 12 days apart <= 14: linked; the lag 30 detection links to lag 14 only
        dets = {7: (np.array([5]), np.array([100])), 14: (np.array([6]), np.array([112])),
                30: (np.array([6]), np.array([120]))}
        n, labels = ns.link_across_lags(dets, self.members, ladder)
        self.assertEqual(n, 1)
        # lags 7 and 30 are not adjacent: not linked without the lag 14 detection
        n, _ = ns.link_across_lags({7: dets[7], 30: dets[30]}, self.members, ladder)
        self.assertEqual(n, 2)
        # 15 days apart: more than the larger lag
        n, _ = ns.link_across_lags({7: dets[7], 14: (np.array([6]), np.array([115]))}, self.members, ladder)
        self.assertEqual(n, 2)
        # within a lag the own lag is the window, also when a longer lag is present
        n, labels = ns.link_across_lags({7: (np.array([5, 5]), np.array([100, 110])),
                                         14: (np.array([12]), np.array([100]))}, self.members, ladder)
        self.assertEqual(n, 3)
        with self.assertRaises(ValueError):
            ns.link_across_lags({5: dets[7]}, self.members, ladder)

    def brute_link(self, dets, ladder):
        items = [(lag, int(s), int(t)) for lag in sorted(dets) for s, t in zip(*dets[lag])]
        parent = list(range(len(items)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        sets = [set(int(m) for m in self.members2[s] if m >= 0) for _, s, _ in items]
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                la, lb = items[a][0], items[b][0]
                if abs(ladder.index(la) - ladder.index(lb)) > 1:
                    continue
                if abs(items[a][2] - items[b][2]) <= max(la, lb) and sets[a] & sets[b]:
                    parent[find(a)] = find(b)
        return [find(x) for x in range(len(items))]

    def test_linking_against_brute_force(self):
        lat, lon = lattice(7, 8, spacing_km=40.0)
        type(self).members2 = ns.neighbourhood_members(ns.unit_vectors(lat, lon), 75.0, 8)
        ladder = (7, 14, 30, 60)
        for seed in range(6):
            rng = np.random.default_rng(seed)
            dets = {lag: (rng.integers(0, 56, n), rng.integers(0, 900, n))
                    for lag, n in zip(ladder, (150, 120, 60, 25))}
            if seed % 2:
                del dets[14]                         # a gap in the ladder: 7 and 30 are not adjacent
            n, labels = ns.link_across_lags(dets, self.members2, ladder)
            got = np.concatenate([labels[lag] for lag in sorted(dets)])
            want = self.brute_link(dets, ladder)
            self.assertEqual(canonical(got), canonical(want))
            self.assertEqual(n, len(set(want)))
            self.assertGreater(n, 5)
            self.assertLess(n, len(want))
            # one lag alone
            for lag in dets:
                n1, lab1 = ns.link_detections(dets[lag][0], dets[lag][1], self.members2, lag)
                self.assertEqual(canonical(lab1), canonical(self.brute_link({lag: dets[lag]}, ladder)))

    def test_event_count_curve_and_summary(self):
        site = np.array([5, 6, 8, 5, 15, 9], dtype=np.int32)
        t = np.array([0, 3, 9, 20, 1, 0], dtype=np.int32)
        loo = np.array([20.0, 50.0, 30.0, 14.0, 90.0, 25.0], dtype=np.float32)
        table = {"site": site, "t": t, "value": loo, "floor": 12.0}
        grid = 100 + np.arange(40)
        curve = ns.event_count_curve(table, self.members, grid, 7, [10.0, 12.0, 22.0, 40.0, 100.0])
        # above 22: (6,103), (8,109) linked, (15,101), (9,100) alone -> 3; above 40: two single ones
        self.assertEqual(curve.tolist(), [-1, 4, 3, 2, 0])
        # a value equal to the threshold does not exceed it
        self.assertEqual(ns.event_count_curve(table, self.members, grid, 7, [14.0, 50.0, 90.0]).tolist(), [3, 1, 0])
        n, labels = ns.link_detections(site, grid[t], self.members, 7)
        events = ns.summarise_events(n, labels, site, grid[t], 7, loo, self.members)
        self.assertEqual([e["peak_value"] for e in events], [90.0, 50.0, 25.0, 14.0])
        big = events[1]
        self.assertEqual((big["peak_mjd"], big["peak_lag"], big["peak_site"]), (103, 7, 6))
        self.assertEqual((big["first_mjd"], big["last_mjd"], big["n_detections"]), (100, 109, 3))
        self.assertEqual(big["sites"].tolist(), [4, 5, 6, 7, 8, 9])
        self.assertEqual(events[0]["sites"].tolist(), [14, 15, 16])
        self.assertEqual(ns.summarise_events(0, [], [], [], 7, [], self.members), [])


class TestScript(unittest.TestCase):
    """The command-line script on a small synthetic station-stage output."""

    @classmethod
    def setUpClass(cls):
        # imported by name, so that worker processes can import it too
        scripts = os.path.abspath(os.path.join(ROOT, "scripts"))
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        cls.script = importlib.import_module("lineA_network_stage")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir = os.path.join(cls.tmp.name, "d2")
        os.makedirs(cls.run_dir)
        rng = np.random.default_rng(20)
        lat, lon = lattice(6, 10)
        lat = np.r_[lat, lat[0] + 0.3 / 111.19]              # a second station at the first site
        lon = np.r_[lon, lon[0]]
        cls.n_st = len(lat)
        with open(os.path.join(cls.run_dir, "stations.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row", "station", "lat", "lon", "height"])
            for i in range(cls.n_st):
                w.writerow([i, "S%03d" % i, "%.6f" % lat[i], "%.6f" % lon[i], "100.0"])
        cls.event_sites = [23, 24, 25, 33, 34, 35, 43, 44]
        for lag, step in ((7, 1), (14, 3)):
            d = os.path.join(cls.run_dir, "lag%d" % lag)
            os.makedirs(d)
            grid = np.arange(49353, 49353 + 12 * 365, step, dtype=np.int32)
            np.save(os.path.join(d, "grid.npy"), grid)
            common = rng.standard_normal((3, len(grid)))
            desc = np.zeros((cls.n_st, 3), dtype=bool)
            desc[7, 2] = True
            np.save(os.path.join(d, "descriptive.npy"), desc)
            for c, comp in enumerate("ENU"):
                r = 2.0 * rng.standard_normal((cls.n_st, len(grid))) + 1.0 * common[c]
                r[3, :len(grid) // 2] = np.nan               # a late starter
                r[5, len(grid) // 3:] = np.nan               # an early leaver
                r[9, :] = np.nan                             # no data
                r[11, 20:] = np.nan                          # 20 grid times: fewer than 10 lags of data
                if comp == "E":
                    t0 = len(grid) // 2
                    r[cls.event_sites, t0:t0 + max(2, 6 // step)] += 16.0
                z = np.clip(r / math.sqrt(5.0), -8, 8)
                for name, a in (("R", r), ("z", z)):
                    m = np.lib.format.open_memmap(os.path.join(d, "%s_%s.npy" % (name, comp)), mode="w+",
                                                  dtype=np.float32, shape=r.shape)
                    m[:] = a
                    m.flush()
                    del m
        cls.ring_cfg = os.path.join(cls.tmp.name, "ring.json")
        with open(cls.ring_cfg, "w") as f:
            json.dump({"default": {"inner_km": 60, "outer_km": 500, "min_sites": 8},
                       "lags": {"14": {"U": {"enabled": False}}}}, f)
        cls.args = ["--run", cls.run_dir, "--n1", "3", "--n2", "3", "--n1-shift", "3", "--seed", "7",
                    "--ring-config", cls.ring_cfg,
                    "--event-thresholds", "C1H=120,C1U=80,C2H=30,C2U=30"]
        cls.summary = cls.script.main(cls.args)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs(self):
        out = os.path.join(self.run_dir, "network")
        s = self.summary
        self.assertEqual(s["n_stations"], self.n_st)
        self.assertEqual(s["n_sites"], self.n_st - 1)
        self.assertEqual(s["sites_with_several_stations"], 1)
        self.assertEqual(sorted(s["lags"]), ["14", "7"])
        with open(os.path.join(out, "network_stage.json")) as f:
            stored = json.load(f)
        self.assertEqual(stored["seed"], 7)
        site_of_station = np.load(os.path.join(out, "site_of_station.npy"))
        self.assertEqual(site_of_station[-1], site_of_station[0])
        for lag in (7, 14):
            d_in = os.path.join(self.run_dir, "lag%d" % lag)
            d = os.path.join(out, "lag%d" % lag)
            n_t = len(np.load(os.path.join(d_in, "grid.npy")))
            z_in = np.load(os.path.join(d_in, "z_U.npy"))
            z_a = np.load(os.path.join(d, "zA_U.npy"))
            self.assertEqual(z_a.shape, (self.n_st - 1, n_t))
            self.assertTrue(np.isnan(z_a[7]).all())                       # descriptive in U
            self.assertTrue(np.isfinite(np.load(os.path.join(d, "zA_E.npy"))[7]).all())
            np.testing.assert_allclose(z_a[0], 0.5 * (z_in[0] + z_in[-1]), rtol=1e-6)   # median of two
            np.testing.assert_array_equal(z_a[1], z_in[1])
            ring = np.load(os.path.join(d, "ring_E.npy"))
            res = np.load(os.path.join(d, "resB_E.npy"))
            z_b = np.load(os.path.join(d, "zB_E.npy"))
            self.assertTrue(np.isfinite(ring[1]).all() and np.isnan(ring[9]).all())
            # the common part is removed: the residual of a site is much less correlated with the ring median
            r_site = np.load(os.path.join(d_in, "R_E.npy"))[1]
            self.assertGreater(np.corrcoef(r_site, ring[1])[0, 1], 0.3)
            self.assertLess(abs(np.corrcoef(res[1], ring[1])[0, 1]), 0.15)
            sd = 1.4826 * np.median(np.abs(z_b[1] - np.median(z_b[1])))
            self.assertAlmostEqual(float(sd), 1.0, delta=0.1)
            # pass B applies the descriptive rule itself: the short record has residuals but no z;
            # pass A follows the flags of the station stage, which are not set for it here
            self.assertEqual(int(np.isfinite(res[11]).sum()), 20)
            self.assertTrue(np.isnan(z_b[11]).all())
            desc_b = np.load(os.path.join(d, "descriptiveB.npy"))
            self.assertTrue(desc_b[11, 0] and desc_b[11, 1] and not desc_b[1, 0])
            self.assertEqual(int(np.isfinite(np.load(os.path.join(d, "zA_E.npy"))[11]).sum()), 20)
            zu = np.load(os.path.join(d, "zB_U.npy"))
            if lag == 14:                                                 # vertical ring switched off
                self.assertTrue(np.isnan(zu).all())
                self.assertFalse(s["lags"]["14"]["fields"]["ring"]["U"]["enabled"])
            else:
                self.assertTrue(np.isfinite(zu[1]).all())
            for pas in ("A", "B"):
                self.assertTrue(os.path.isfile(os.path.join(d, "detections_real_%s.npz" % pas)))
                with np.load(os.path.join(d, "reference_%s.npz" % pas)) as f:
                    self.assertEqual(f["n1__regional_C1H"].shape, (3, 25))
                    self.assertEqual(f["n2__local_C2U"].shape, (3, 25))
                    self.assertEqual(f["n1_shift__local_C1U"].shape, (3, 25))
                    self.assertEqual(f["valid_H"].shape, (n_t,))

    def test_counts_match_the_module_and_the_event_is_seen(self):
        out = os.path.join(self.run_dir, "network")
        nbs = {name: ns.Neighbourhood(name, np.load(os.path.join(out, "members_%s.npy" % name)))
               for name in ns.NEIGHBOURHOODS}
        for lag in (7, 14):
            grid = np.load(os.path.join(self.run_dir, "lag%d" % lag, "grid.npy"))
            for pas in ("A", "B"):
                field = ns.ArrayField(*[np.load(os.path.join(out, "lag%d" % lag, "z%s_%s.npy" % (pas, c)))
                                        for c in "ENU"])
                tables, _ = ns.detect_field(field, nbs)
                streams = self.summary["lags"][str(lag)]["passes"][pas]["streams"]
                for stream, t in tables.items():
                    curve = ns.event_count_curve(t, nbs[t["neighbourhood"]].members, grid, lag,
                                                 ns.DEFAULT_THRESHOLDS[t["stat"]])
                    self.assertEqual(streams[stream]["real"], curve.tolist(), (lag, pas, stream))
                    self.assertEqual(streams[stream]["n_detections"], len(t["site"]))
                # the injected coherent event is one event at a threshold no reference copy reaches
                e = streams["regional_C1H"]
                i = int(np.searchsorted(e["thresholds"], 100.0))
                self.assertEqual(e["real"][i], 1, (lag, pas))
                for kind in ("n1", "n2", "n1_shift"):
                    self.assertEqual(e[kind]["max"][i], 0, kind)
                    self.assertEqual(e[kind]["copies_counted"][i], 3)
                # the field has a part common to all sites: at a low threshold the copies with
                # independent phases (N1) have fewer events than those that keep it (N2)
                low = int(np.searchsorted(e["thresholds"], ns.DEFAULT_THRESHOLDS["C1H"][2]))
                if pas == "A":
                    self.assertLess(e["n1"]["mean"][low], 0.5 * e["n2"]["mean"][low], (lag, pas))
        self.assertEqual(self.summary["n2_rounds"], ref.COMPLETION_ROUNDS)
        n1 = self.summary["lags"]["7"]["passes"]["A"]["n1_shift"]
        self.assertEqual(n1["sites_with_data"], self.n_st - 2)
        self.assertEqual(n1["sites_not_shifted"], 2)        # no data; a record shorter than a year
        self.assertLess(n1["pairs_same_shift_mean"], 0.2 * n1["pairs_same_shift_first_draw_mean"])
        self.assertLess(abs(n1["valid_sites_per_time"]["H"]["mean_diff_relative"]), 0.01)

    def test_events_file(self):
        with open(os.path.join(self.run_dir, "network", "events_A.json")) as f:
            ev = json.load(f)
        e = ev["regional_C1H"]
        self.assertEqual(e["n_events"], 1)                                 # lags 7 and 14 linked into one
        top = e["events"][0]
        t0 = 49353 + (12 * 365) // 2
        self.assertTrue(t0 - 14 <= top["peak_mjd"] <= t0 + 14)
        self.assertTrue(set(self.event_sites) <= set(top["sites"]))
        r = np.array(top["R_mm"])
        self.assertEqual(r.shape, (len(top["sites"]), 3))
        # the R vectors are those of the grid time of the peak
        d_in = os.path.join(self.run_dir, "lag%d" % top["peak_lag"])
        t = np.load(os.path.join(d_in, "grid.npy")).tolist().index(top["peak_mjd"])
        for c, comp in enumerate("ENU"):
            column = np.load(os.path.join(d_in, "R_%s.npy" % comp))[:, t]
            for k, site in enumerate(top["sites"]):
                if site == 0:                                  # two stations
                    continue
                if np.isfinite(column[site]):
                    self.assertAlmostEqual(r[k, c], float(column[site]), places=3)
                else:
                    self.assertIsNone(top["R_mm"][k][c])
        inside = [top["sites"].index(s) for s in self.event_sites]
        self.assertGreater(float(np.median(r[inside, 0])), 8.0)

    def test_rerun_reuses_results_and_seed_matters(self):
        again = self.script.main(self.args)
        a = json.loads(json.dumps(self.summary, default=self.script._json_default))
        b = json.loads(json.dumps(again, default=self.script._json_default))
        for lag in ("7", "14"):
            for pas in ("A", "B"):
                self.assertEqual(a["lags"][lag]["passes"][pas], b["lags"][lag]["passes"][pas])
        # two processes give the same numbers as one
        out2 = os.path.join(self.tmp.name, "net2")
        par = self.script.main(self.args + ["--out", out2, "--processes", "2", "--lags", "14"])
        par = json.loads(json.dumps(par, default=self.script._json_default))
        for pas in ("A", "B"):
            self.assertEqual(a["lags"]["14"]["passes"][pas]["streams"], par["lags"]["14"]["passes"][pas]["streams"])
        self.assertEqual(sorted(par["lags"]), ["14"])

    def test_copies_use_the_documented_seeds(self):
        # N1 copy i of a lag: [seed, 1, i, lag]; N2 copy i: [seed, 2, i, lag]
        self.assertEqual((ref.N1_KIND, ref.N2_KIND, ref.N1_SHIFT_KIND), (1, 2, 3))
        out = os.path.join(self.run_dir, "network")
        members = {name: np.load(os.path.join(out, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
        nbs = {name: ns.Neighbourhood(name, m) for name, m in members.items()}
        differ = 0
        for lag in (7, 14):
            grid = np.load(os.path.join(self.run_dir, "lag%d" % lag, "grid.npy"))
            arrays = [np.load(os.path.join(out, "lag%d" % lag, "zA_%s.npy" % c)) for c in "ENU"]
            model = ref.fit_gap_model(arrays, members["regional"])
            with np.load(os.path.join(out, "lag%d" % lag, "reference_A.npz")) as f:
                stored = {k: f[k] for k in f.files if "__" in k}
            for copy in (0, 2):
                curves = {}
                for kind, number in (("n1", 1), ("n2", 2)):
                    dst = [np.empty(arrays[0].shape, dtype=np.float32) for _ in range(3)]
                    if kind == "n1":
                        ref.site_phase_arrays(arrays, [7, number, copy, lag], dst)
                    else:
                        ref.n2_copy(arrays, model, [7, number, copy, lag], dst)
                    tables, _ = ns.detect_field(ns.ArrayField(*dst), nbs)
                    for stream, t in tables.items():
                        curve = ns.event_count_curve(t, members[t["neighbourhood"]], grid, lag,
                                                     ns.DEFAULT_THRESHOLDS[t["stat"]])
                        np.testing.assert_array_equal(stored["%s__%s" % (kind, stream)][copy], curve,
                                                      err_msg="%s %d %d %s" % (kind, lag, copy, stream))
                        curves[kind, stream] = curve
                    # another seed list gives other counts, so the comparison above pins the seeds
                    other = [np.empty(arrays[0].shape, dtype=np.float32) for _ in range(3)]
                    ref.site_phase_arrays(arrays, [7, number, copy], other)
                    tables, _ = ns.detect_field(ns.ArrayField(*other), nbs)
                    t = tables["regional_C1H"]
                    differ += int((ns.event_count_curve(t, members["regional"], grid, lag,
                                                        ns.DEFAULT_THRESHOLDS["C1H"])
                                   != stored["n1__regional_C1H"][copy]).any())
        self.assertEqual(differ, 8)

    def test_region_gives_the_detections_of_its_centres_unchanged(self):
        # a box over part of the lattice: the detections of the centres in the box and the pass-B
        # values at their member sites are those of the run without --region; nothing else is detected
        full = os.path.join(self.tmp.name, "net_full")
        part = os.path.join(self.tmp.name, "net_region")
        common = self.args[:2] + ["--ring-config", self.ring_cfg, "--lags", "7,14", "--threads", "2"]
        self.script.main(common + ["--out", full])
        box = "40.0,40.5,-110.0,-109.5"
        s = self.script.main(common + ["--out", part, "--region", box])
        _, lat, lon = self.script.read_stations(self.run_dir)
        sites = ns.Sites(lat, lon)
        centres = ns.in_box(sites.lat, sites.lon, [float(x) for x in box.split(",")])
        members = {name: np.load(os.path.join(full, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
        zone = ns.zone_of_centres(members, centres)
        self.assertTrue(0 < centres.sum() < zone.sum() < sites.n_sites)
        self.assertEqual((s["region_centre_sites"], s["region_pass_b_sites"]), (int(centres.sum()), int(zone.sum())))
        self.assertEqual(s["neighbourhoods"]["local"]["usable"], int(centres.sum()))
        n_compared = 0
        for lag in (7, 14):
            for c in "ENU":
                a = np.load(os.path.join(full, "lag%d" % lag, "zB_%s.npy" % c))
                b = np.load(os.path.join(part, "lag%d" % lag, "zB_%s.npy" % c))
                np.testing.assert_array_equal(b[zone], a[zone])
                self.assertTrue(np.isnan(b[~zone]).all())
                np.testing.assert_array_equal(np.load(os.path.join(part, "lag%d" % lag, "zA_%s.npy" % c)),
                                              np.load(os.path.join(full, "lag%d" % lag, "zA_%s.npy" % c)))
            for pas in ("A", "B"):
                ta = self.script.load_tables(os.path.join(full, "lag%d" % lag, "detections_real_%s.npz" % pas))
                tb = self.script.load_tables(os.path.join(part, "lag%d" % lag, "detections_real_%s.npz" % pas))
                self.assertEqual(sorted(ta), sorted(tb))
                for stream in ta:
                    keep = centres[ta[stream]["site"]]
                    self.assertTrue(centres[tb[stream]["site"]].all())
                    for k in ("site", "t", "value", "full", "n"):
                        np.testing.assert_array_equal(tb[stream][k], ta[stream][k][keep], err_msg=stream)
                    n_compared += int(keep.sum())
        self.assertGreater(n_compared, 100)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(common + ["--out", part, "--region", "41,40,-110,-109"])

    def test_statistics_over_copies_need_every_copy(self):
        # a copy that raised its floor has no count below it (-1); it is a copy with many
        # detections, so no mean is given there instead of one over the other copies
        st = self.script.copy_statistics(np.array([[5, 3, 1], [-1, 4, 2], [7, 5, 0]]))
        self.assertEqual(st["copies_counted"].tolist(), [2, 3, 3])
        np.testing.assert_array_equal(st["mean"], [np.nan, 4.0, 1.0])
        np.testing.assert_array_equal(st["sd"], [np.nan, 1.0, 1.0])
        np.testing.assert_array_equal(st["min"], [np.nan, 3.0, 0.0])
        np.testing.assert_array_equal(st["max"], [np.nan, 5.0, 2.0])
        as_json = json.loads(json.dumps(st, default=self.script._json_default))
        self.assertEqual(as_json["mean"], [None, 4.0, 1.0])
        one = self.script.copy_statistics(np.array([[5, -1]]))
        np.testing.assert_array_equal(one["mean"], [5.0, np.nan])
        self.assertTrue(np.isnan(one["sd"]).all())

    def test_raised_floor_of_a_copy_leaves_no_mean(self):
        # with a small limit on the number of detections the streams raise their floors
        out4 = os.path.join(self.tmp.name, "net4")
        low = self.script.main(self.args[:2] + ["--out", out4, "--lags", "14", "--passes", "A", "--n2", "3",
                                                "--seed", "7", "--max-detections", "300"])
        low = json.loads(json.dumps(low, default=self.script._json_default))
        full = json.loads(json.dumps(self.summary, default=self.script._json_default))
        with np.load(os.path.join(out4, "lag14", "reference_A.npz")) as f:
            counts = f["n2__regional_C1H"]
        e = low["lags"]["14"]["passes"]["A"]["streams"]["regional_C1H"]
        ref_e = full["lags"]["14"]["passes"]["A"]["streams"]["regional_C1H"]
        self.assertGreater(e["floor"], ref_e["floor"])
        for i in range(counts.shape[1]):
            if (counts[:, i] < 0).any():
                self.assertIsNone(e["n2"]["mean"][i])
            else:
                self.assertEqual(e["n2"]["mean"][i], ref_e["n2"]["mean"][i])     # same copies, same counts
        self.assertGreater(int((counts < 0).any(axis=0).sum()), 0)

    def test_seed_must_be_below_2_to_the_32(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(self.args[:2] + ["--seed", str(2 ** 32)])

    def test_grid_that_reaches_the_lock_is_refused(self):
        # a grid whose last time is the first locked day is refused; one day less runs
        for last, refused in ((LOCK_MJD, True), (LOCK_MJD - 1, False)):
            run = os.path.join(self.tmp.name, "lock%d" % refused)
            os.makedirs(os.path.join(run, "lag7"))
            lat, lon = lattice(3, 4)
            with open(os.path.join(run, "stations.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["row", "station", "lat", "lon", "height"])
                for i in range(len(lat)):
                    w.writerow([i, "L%03d" % i, "%.6f" % lat[i], "%.6f" % lon[i], "0.0"])
            grid = np.arange(last - 299, last + 1, dtype=np.int32)
            self.assertEqual(int(grid.max()), last)
            np.save(os.path.join(run, "lag7", "grid.npy"), grid)
            np.save(os.path.join(run, "lag7", "descriptive.npy"), np.zeros((len(lat), 3), dtype=bool))
            rng = np.random.default_rng(5)
            for comp in "ENU":
                a = rng.standard_normal((len(lat), len(grid))).astype(np.float32)
                np.save(os.path.join(run, "lag7", "R_%s.npy" % comp), a)
                np.save(os.path.join(run, "lag7", "z_%s.npy" % comp), a)
            if refused:
                with self.assertRaisesRegex(RuntimeError, "data lock"):
                    self.script.main(["--run", run, "--passes", "A"])
                self.assertFalse(os.path.exists(os.path.join(run, "network", "lag7", "zA_E.npy")))
            else:
                self.script.main(["--run", run, "--passes", "A"])
                self.assertTrue(os.path.isfile(os.path.join(run, "network", "lag7", "zA_E.npy")))

    def test_copies_in_temporary_files(self):
        # copies too large for memory are written to files under <out>/tmp: same numbers, files removed
        a = json.loads(json.dumps(self.summary, default=self.script._json_default))
        out3 = os.path.join(self.tmp.name, "net3")
        limit = self.script.IN_MEMORY_BYTES
        self.script.IN_MEMORY_BYTES = 0
        try:
            big = self.script.main(self.args + ["--out", out3, "--lags", "14", "--passes", "A"])
        finally:
            self.script.IN_MEMORY_BYTES = limit
        big = json.loads(json.dumps(big, default=self.script._json_default))
        self.assertEqual(a["lags"]["14"]["passes"]["A"]["streams"], big["lags"]["14"]["passes"]["A"]["streams"])
        self.assertEqual(os.listdir(os.path.join(out3, "tmp")), [])

    def test_form_of_the_copies(self):
        # --n2-rescale rank: N1 and N2 copies that keep each site's values; the stored counts
        # are those of the module's copies in that form, and stored parts are not reused
        # when the form changes
        def stored(out):
            with np.load(os.path.join(out, "lag14", "reference_A.npz")) as f:
                return json.loads(str(f["key"])), {k: f[k] for k in f.files if "__" in k}

        def same(a, b, kind):
            return all(np.array_equal(a[k], b[k]) for k in a if k.startswith(kind + "__"))

        self.assertEqual((self.summary["n1_rescale"], self.summary["n2_rescale"]), ("unit", "unit"))
        out = os.path.join(self.tmp.name, "net_rank")
        args = self.args + ["--out", out, "--lags", "14", "--passes", "A"]
        self.script.main(args)
        key0, unit = stored(out)
        self.assertEqual(key0["n2_rescale"], "unit")
        self.assertNotIn("n1_rescale", key0)                  # as before the form of N1 could be chosen
        # the other form in the same output folder: refused, and with --force computed anew
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + ["--n2-rescale", "rank"])
        self.assertEqual(stored(out)[0]["n2_rescale"], "unit")
        got = self.script.main(args + ["--n2-rescale", "rank", "--force"])
        self.assertEqual((got["n1_rescale"], got["n2_rescale"]), ("rank", "rank"))
        key, rank = stored(out)
        self.assertEqual(key["n2_rescale"], "rank")
        self.assertNotIn("n1_rescale", key)
        self.assertEqual({k: v for k, v in key.items() if k != "n2_rescale"},
                         {k: v for k, v in key0.items() if k != "n2_rescale"})
        self.assertTrue(same(rank, unit, "real") and same(rank, unit, "n1_shift"))
        self.assertFalse(same(rank, unit, "n1") or same(rank, unit, "n2"))
        grid = np.load(os.path.join(self.run_dir, "lag14", "grid.npy"))
        members = {name: np.load(os.path.join(out, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
        nbs = {name: ns.Neighbourhood(name, m) for name, m in members.items()}
        arrays = [np.load(os.path.join(out, "lag14", "zA_%s.npy" % c)) for c in "ENU"]
        model = ref.fit_gap_model(arrays, members["regional"])
        dst = [np.empty(arrays[0].shape, dtype=np.float32) for _ in range(3)]
        for copy in (0, 2):
            for kind in ("n1", "n2"):
                if kind == "n1":
                    ref.site_phase_arrays(arrays, [7, 1, copy, 14], dst, "rank")
                else:
                    ref.n2_copy(arrays, model, [7, 2, copy, 14], dst, rescale="rank")
                for c in range(3):                            # the copy has the values of the field, site by site
                    np.testing.assert_array_equal(np.sort(dst[c], axis=1), np.sort(arrays[c], axis=1))
                tables, _ = ns.detect_field(ns.ArrayField(*dst), nbs)
                for stream, t in tables.items():
                    curve = ns.event_count_curve(t, members[t["neighbourhood"]], grid, 14,
                                                 ns.DEFAULT_THRESHOLDS[t["stat"]])
                    np.testing.assert_array_equal(rank["%s__%s" % (kind, stream)][copy], curve,
                                                  err_msg="%s %d %s" % (kind, copy, stream))
        # the form of N1 alone: N1 as in the default run, N2 as in the rank run
        got = self.script.main(args + ["--n2-rescale", "rank", "--n1-rescale", "unit", "--force"])
        self.assertEqual((got["n1_rescale"], got["n2_rescale"]), ("unit", "rank"))
        key, mixed = stored(out)
        self.assertEqual((key["n1_rescale"], key["n2_rescale"]), ("unit", "rank"))
        self.assertTrue(same(mixed, unit, "n1") and same(mixed, rank, "n2"))
        # back to the defaults in the same output folder: computed anew, equal to the default run
        got = self.script.main(args + ["--force"])
        self.assertEqual((got["n1_rescale"], got["n2_rescale"]), ("unit", "unit"))
        key, back = stored(out)
        self.assertEqual(key, key0)
        self.assertTrue(same(back, unit, "n1") and same(back, unit, "n2"))
        # naming the default form of N1 is the same setting as leaving it out
        self.script.main(args + ["--n1-rescale", "unit", "--force"])
        self.assertEqual(stored(out)[0], key0)
        # ... and the full default run has the same counts
        with np.load(os.path.join(self.run_dir, "network", "lag14", "reference_A.npz")) as f:
            for k in back:
                np.testing.assert_array_equal(f[k], back[k])
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + ["--n1-rescale", "other"])

    def test_split_forms_of_the_copies(self):
        # the two split forms: N1 copies are "split" in both; the stored N2 counts are those of the
        # module's copies with the moves from [seed, 7, 2, copy, lag]
        def stored(out):
            with np.load(os.path.join(out, "lag14", "reference_A.npz")) as f:
                return json.loads(str(f["key"])), {k: f[k] for k in f.files if "__" in k}

        def same(a, b, kind):
            return all(np.array_equal(a[k], b[k]) for k in a if k.startswith(kind + "__"))

        out = os.path.join(self.tmp.name, "net_split")
        args = self.args + ["--out", out, "--lags", "14", "--passes", "A"]
        got = self.script.main(args + ["--n2-rescale", "split"])
        self.assertEqual((got["n1_rescale"], got["n2_rescale"], got["split_limit"], got["split_move"]),
                         ("split", "split", ref.SPLIT_LIMIT, "whole"))
        key, split = stored(out)
        self.assertEqual((key["n2_rescale"], key["split_limit"], key["split_move"]), ("split", ref.SPLIT_LIMIT, "whole"))
        self.assertIsNone(self.summary["split_move"])
        # the second form: refused in the same folder, computed anew with --force
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + ["--n2-rescale", "split_censor"])
        got = self.script.main(args + ["--n2-rescale", "split_censor", "--force"])
        self.assertEqual((got["n1_rescale"], got["n2_rescale"]), ("split", "split_censor"))
        key, censor = stored(out)
        self.assertEqual((key["n2_rescale"], key["n1_rescale"], key["split_move"]), ("split_censor", "split", "whole"))
        self.assertTrue(same(censor, split, "real") and same(censor, split, "n1"))
        self.assertFalse(same(censor, split, "n2"))
        grid = np.load(os.path.join(self.run_dir, "lag14", "grid.npy"))
        members = {name: np.load(os.path.join(out, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
        nbs = {name: ns.Neighbourhood(name, m) for name, m in members.items()}
        arrays = [np.load(os.path.join(out, "lag14", "zA_%s.npy" % c)) for c in "ENU"]
        model = ref.fit_gap_model(arrays, members["regional"], **ref.gap_model_settings("split_censor"))
        dst = [np.empty(arrays[0].shape, dtype=np.float32) for _ in range(3)]
        ref.n2_copy(arrays, model, [7, 2, 1, 14], dst, rescale="split_censor", move_seed=[7, ref.MOVE_KIND, 2, 1, 14])
        tables, _ = ns.detect_field(ns.ArrayField(*dst), nbs)
        for stream, t in tables.items():
            curve = ns.event_count_curve(t, members[t["neighbourhood"]], grid, 14, ns.DEFAULT_THRESHOLDS[t["stat"]])
            np.testing.assert_array_equal(censor["n2__%s" % stream][1], curve, err_msg=stream)
        # N1 copies cannot be "split_censor"
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + ["--n2-rescale", "split_censor", "--n1-rescale", "split_censor", "--force"])
        # a split form stored with the earlier kind of move (no split_move in its key) is another form
        path = os.path.join(out, "lag14", "reference_A.npz")
        with np.load(path) as f:
            parts = {k: f[k] for k in f.files}
        old = json.loads(str(parts["key"]))
        del old["split_move"]
        parts["key"] = np.array(json.dumps(old, sort_keys=True))
        np.savez(path, **parts)
        found = self.script.other_forms(out, {"n1": 1, "n2": 1, "n1_rescale": "split", "n2_rescale": "split_censor"})
        self.assertEqual(sorted((kind, form) for _, kind, form, _ in found),
                         [("n1", "split (move: excess)"), ("n2", "split_censor (move: excess)")])

    def test_residual_form_of_the_n2_copies(self):
        # "split_residual": N1 copies are "split"; the stored N2 counts are those of the module's
        # copies, with the gap model of the form (also without rounds of completion)
        def stored(out):
            with np.load(os.path.join(out, "lag14", "reference_A.npz")) as f:
                return json.loads(str(f["key"])), {k: f[k] for k in f.files if "__" in k}

        out = os.path.join(self.tmp.name, "net_residual")
        args = self.args + ["--out", out, "--lags", "14", "--passes", "A"]
        got = self.script.main(args + ["--n2-rescale", "split_residual"])
        self.assertEqual((got["n1_rescale"], got["n2_rescale"], got["split_move"], got["n2_split_move"]),
                         ("split", "split_residual", "whole", "residual"))
        self.assertEqual(self.summary["n2_split_move"], None)
        key, counts = stored(out)
        self.assertEqual((key["n2_rescale"], key["n1_rescale"], key["split_move"], key["n2_split_move"],
                          key["split_limit"]), ("split_residual", "split", "whole", "residual", ref.SPLIT_LIMIT))
        self.assertFalse(os.path.exists(os.path.join(out, "tmp", "gap_model_%d.npy" % os.getpid())))
        grid = np.load(os.path.join(self.run_dir, "lag14", "grid.npy"))
        members = {name: np.load(os.path.join(out, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
        nbs = {name: ns.Neighbourhood(name, m) for name, m in members.items()}
        arrays = [np.load(os.path.join(out, "lag14", "zA_%s.npy" % c)) for c in "ENU"]
        model = ref.fit_gap_model(arrays, members["regional"], **ref.gap_model_settings("split_residual"))
        dst = [np.empty(arrays[0].shape, dtype=np.float32) for _ in range(3)]

        def curves(rounds):
            ref.n2_copy(arrays, model, [7, 2, 1, 14], dst, rounds, "split_residual",
                        move_seed=[7, ref.MOVE_KIND, 2, 1, 14])
            tables, _ = ns.detect_field(ns.ArrayField(*dst), nbs)
            return {stream: ns.event_count_curve(t, members[t["neighbourhood"]], grid, 14,
                                                 ns.DEFAULT_THRESHOLDS[t["stat"]]) for stream, t in tables.items()}

        for stream, curve in curves(ref.COMPLETION_ROUNDS).items():
            np.testing.assert_array_equal(counts["n2__%s" % stream][1], curve, err_msg=stream)
        # the work array in a file (a large field) gives the same counts
        with mock.patch.object(self.script, "IN_MEMORY_BYTES", 0):
            self.script.main(args + ["--n2-rescale", "split_residual", "--force"])
        self.assertEqual(os.listdir(os.path.join(out, "tmp")) if os.path.isdir(os.path.join(out, "tmp")) else [], [])
        again = stored(out)[1]
        for k in counts:
            np.testing.assert_array_equal(again[k], counts[k], err_msg=k)
        # without rounds of completion
        self.script.main(args + ["--n2-rescale", "split_residual", "--n2-rounds", "0", "--force"])
        zero = stored(out)[1]
        for stream, curve in curves(0).items():
            np.testing.assert_array_equal(zero["n2__%s" % stream][1], curve, err_msg=stream)
        # N1 copies cannot have the form; another split form in the same folder is refused
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + ["--n2-rescale", "split_residual", "--n1-rescale", "split_residual", "--force"])
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + ["--n2-rescale", "split_censor", "--n2-rounds", "0"])


    def test_normal_scores_option(self):
        # --score: the scored fields are written next to the fields, the detections and all copies
        # use them, and an output folder holds one choice of scores
        from faultline import scores as sc

        def stored(out):
            with np.load(os.path.join(out, "lag14", "reference_A.npz")) as f:
                return json.loads(str(f["key"])), {k: f[k] for k in f.files if "__" in k}

        self.assertEqual(self.summary["score"], "none")
        out = os.path.join(self.tmp.name, "net_score")
        args = self.args + ["--out", out, "--lags", "14", "--passes", "A"]
        plain_key, plain = stored(self.script.main(args) and out)
        self.assertNotIn("score", plain_key)
        self.assertFalse(os.path.exists(os.path.join(out, "lag14", "sA_E.npy")))
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + ["--score", "site"])          # other scores in the same folder: refused
        # the identity in place of the scores gives the run without them
        with mock.patch.object(self.script.sc, "normal_scores",
                               lambda arrays, variant, out=None, **kw: [o.__setitem__(Ellipsis, a) or o
                                                                        for a, o in zip(arrays, out)]):
            got = self.script.main(args + ["--score", "site", "--force"])
        self.assertEqual(got["score"], "site")
        key, ident = stored(out)
        self.assertEqual(key["score"], "site")
        bare = {k: v for k, v in key.items() if k != "score"}
        bare["fields"] = {k: v for k, v in key["fields"].items() if k not in ("score", "score_rules")}
        self.assertEqual(key["fields"]["score"], "site")
        self.assertEqual(bare, plain_key)
        self.assertTrue(all(np.array_equal(ident[k], plain[k]) for k in plain))
        # the scores themselves
        for variant in ("site", "pooled"):
            got = self.script.main(args + ["--score", variant, "--force"])
            self.assertEqual(got["score"], variant)
            z = [np.load(os.path.join(out, "lag14", "zA_%s.npy" % c)) for c in "ENU"]
            s = [np.load(os.path.join(out, "lag14", "sA_%s.npy" % c)) for c in "ENU"]
            for a, b in zip(sc.normal_scores(z, variant), s):
                np.testing.assert_array_equal(a, b)
            key, scored = stored(out)
            self.assertEqual(key["score"], variant)
            self.assertFalse(np.array_equal(scored["real__regional_C1H"], plain["real__regional_C1H"]))
            members = {name: np.load(os.path.join(out, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
            nbs = {name: ns.Neighbourhood(name, m) for name, m in members.items()}
            grid = np.load(os.path.join(self.run_dir, "lag14", "grid.npy"))
            model = ref.fit_gap_model(s, members["regional"])
            dst = [np.empty(s[0].shape, dtype=np.float32) for _ in range(3)]
            for kind, copy in (("real", 0), ("n1", 1), ("n2", 2)):
                if kind == "real":
                    field = ns.ArrayField(*s)
                else:
                    if kind == "n1":
                        ref.site_phase_arrays(s, [7, 1, copy, 14], dst, "unit",
                                              move_seed=[7, ref.MOVE_KIND, ref.N1_KIND, copy, 14])
                    else:
                        ref.n2_copy(s, model, [7, 2, copy, 14], dst, ref.COMPLETION_ROUNDS, "unit",
                                    move_seed=[7, ref.MOVE_KIND, ref.N2_KIND, copy, 14])
                    field = ns.ArrayField(*sc.normal_scores(dst, variant))
                tables, _ = ns.detect_field(field, nbs)
                for stream, t in tables.items():
                    curve = ns.event_count_curve(t, members[t["neighbourhood"]], grid, 14,
                                                 ns.DEFAULT_THRESHOLDS[t["stat"]])
                    got_curve = scored["%s__%s" % (kind, stream)]
                    np.testing.assert_array_equal(got_curve if kind == "real" else got_curve[copy], curve,
                                                  err_msg="%s %s %d %s" % (variant, kind, copy, stream))


    def test_seasonal_scale_option(self):
        # --seasonal-scale: the scaled fields are written next to the fields up to the largest lag,
        # the detections and the copies use them, and an output folder holds one choice
        from faultline import seasonal as se

        def stored(out, lag):
            with np.load(os.path.join(out, "lag%d" % lag, "reference_A.npz")) as f:
                return json.loads(str(f["key"])), {k: f[k] for k in f.files if "__" in k}

        self.assertEqual(self.summary["seasonal_scale"], "none")
        out = os.path.join(self.tmp.name, "net_season")
        args = self.args + ["--out", out, "--lags", "7,14", "--passes", "A"]
        self.script.main(args)
        plain = {lag: stored(out, lag) for lag in (7, 14)}
        self.assertNotIn("seasonal_scale", plain[7][0])
        self.assertFalse(os.path.exists(os.path.join(out, "lag7", "qA_E.npy")))
        season = ["--seasonal-scale", "site", "--seasonal-max-lag", "7"]
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + season)                       # another choice in the same folder: refused
        # the identity in place of the scale gives the run without it
        with mock.patch.object(self.script.se, "apply",
                               lambda rows, grid, out=None, row_mask=None, acc=None: (
                                   np.array(rows, dtype=np.float32), {})):
            got = self.script.main(args + season + ["--force"])
        self.assertEqual((got["seasonal_scale"], got["seasonal_max_lag"]), ("site", 7))
        for lag in (7, 14):
            key, counts = stored(out, lag)
            self.assertEqual((key["seasonal_scale"], key["seasonal_max_lag"]), ("site", 7))
            self.assertEqual("seasonal_scale" in key["fields"], lag == 7)
            self.assertTrue(all(np.array_equal(counts[k], plain[lag][1][k]) for k in plain[lag][1]))
        self.assertTrue(os.path.exists(os.path.join(out, "lag7", "qA_E.npy")))
        self.assertFalse(os.path.exists(os.path.join(out, "lag14", "qA_E.npy")))
        # another largest lag in the same folder: refused
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + ["--seasonal-scale", "site", "--seasonal-max-lag", "14"])
        # the scale itself
        self.script.main(args + season + ["--force"])
        z = [np.load(os.path.join(out, "lag7", "zA_%s.npy" % c)) for c in "ENU"]
        q = [np.load(os.path.join(out, "lag7", "qA_%s.npy" % c)) for c in "ENU"]
        grid = np.load(os.path.join(self.run_dir, "lag7", "grid.npy"))
        for a, b in zip(z, q):
            np.testing.assert_array_equal(se.apply(a, grid)[0], b)
        with open(os.path.join(out, "lag7", "fields.json"), encoding="utf-8") as f:
            summ = json.load(f)["seasonal"]["A_U"]
        self.assertEqual(summ["rows_scaled"] + summ["rows_too_few_years"], int(np.isfinite(z[2]).any(axis=1).sum()))
        for k in ("knots", "knots_set", "knots_too_few", "clip_low", "clip_high", "factor_p01_p05_p50_p95_p99"):
            self.assertIn(k, summ)
        self.assertFalse(np.array_equal(np.nan_to_num(z[0]), np.nan_to_num(q[0])))
        members = {name: np.load(os.path.join(out, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
        nbs = {name: ns.Neighbourhood(name, m) for name, m in members.items()}
        key, counts = stored(out, 7)
        tables, _ = ns.detect_field(ns.ArrayField(*q), nbs)
        for stream, t in tables.items():
            curve = ns.event_count_curve(t, members[t["neighbourhood"]], grid, 7, ns.DEFAULT_THRESHOLDS[t["stat"]])
            np.testing.assert_array_equal(counts["real__%s" % stream], curve, err_msg=stream)
        # an N1 copy is made from the scaled field and not scaled again
        dst = [np.empty(q[0].shape, dtype=np.float32) for _ in range(3)]
        ref.site_phase_arrays(q, [7, 1, 0, 7], dst, "unit", move_seed=[7, ref.MOVE_KIND, ref.N1_KIND, 0, 7])
        tables, _ = ns.detect_field(ns.ArrayField(*dst), nbs)
        for stream, t in tables.items():
            curve = ns.event_count_curve(t, members[t["neighbourhood"]], grid, 7, ns.DEFAULT_THRESHOLDS[t["stat"]])
            np.testing.assert_array_equal(counts["n1__%s" % stream][0], curve, err_msg=stream)
        # with normal scores: the scores of the scaled field
        from faultline import scores as sc
        self.script.main(args + season + ["--score", "site", "--force"])
        s_ = [np.load(os.path.join(out, "lag7", "sA_%s.npy" % c)) for c in "ENU"]
        for a, b in zip(sc.normal_scores(q, "site"), s_):
            np.testing.assert_array_equal(a, b)

    def test_seasonal_statistic_option(self):
        # --seasonal-stat: the real detections and the copies use the scaled statistic up to the largest lag
        def stored(out, lag):
            with np.load(os.path.join(out, "lag%d" % lag, "reference_A.npz")) as f:
                return json.loads(str(f["key"])), {k: f[k] for k in f.files if "__" in k}

        out = os.path.join(self.tmp.name, "net_season_stat")
        args = self.args + ["--out", out, "--lags", "7,14", "--passes", "A"]
        self.script.main(args)
        plain = {lag: stored(out, lag) for lag in (7, 14)}
        opt = ["--seasonal-stat", "region", "--seasonal-max-lag", "7"]
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + opt)
        got = self.script.main(args + opt + ["--force"])
        self.assertEqual((got["seasonal_stat"], got["seasonal_max_lag"], got["seasonal_scale"]),
                         ("region", 7, "none"))
        key, counts = stored(out, 7)
        self.assertEqual(key["seasonal_stat"], "region")
        self.assertEqual(sorted(got["lags"]["7"]["passes"]["A"]["season_factors"]),
                         sorted("%s_%s" % (n, st) for n in ns.NEIGHBOURHOODS for st in ns.STATISTICS))
        self.assertNotIn("season_factors", got["lags"]["14"]["passes"]["A"])
        self.assertNotIn("seasonal_scale", key["fields"])
        z = [np.load(os.path.join(out, "lag7", "zA_%s.npy" % c)) for c in "ENU"]
        grid = np.load(os.path.join(self.run_dir, "lag7", "grid.npy")).astype(np.int64)
        members = {name: np.load(os.path.join(out, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
        nbs = {name: ns.Neighbourhood(name, m) for name, m in members.items()}
        tables, _ = ns.detect_field(ns.ArrayField(*z), nbs, season_grid=grid)
        for stream, t in tables.items():
            curve = ns.event_count_curve(t, members[t["neighbourhood"]], grid, 7, ns.DEFAULT_THRESHOLDS[t["stat"]])
            np.testing.assert_array_equal(counts["real__%s" % stream], curve, err_msg=stream)
        self.assertFalse(all(np.array_equal(counts[k], plain[7][1][k]) for k in plain[7][1]))
        # lag 14 is above the largest lag: the counts of the plain run
        key14, counts14 = stored(out, 14)
        self.assertTrue(all(np.array_equal(counts14[k], plain[14][1][k]) for k in plain[14][1]))
        # both layers together
        got = self.script.main(args + opt + ["--seasonal-scale", "site", "--force"])
        self.assertEqual((got["seasonal_stat"], got["seasonal_scale"]), ("region", "site"))
        key, counts = stored(out, 7)
        q = [np.load(os.path.join(out, "lag7", "qA_%s.npy" % c)) for c in "ENU"]
        tables, _ = ns.detect_field(ns.ArrayField(*q), nbs, season_grid=grid)
        for stream, t in tables.items():
            curve = ns.event_count_curve(t, members[t["neighbourhood"]], grid, 7, ns.DEFAULT_THRESHOLDS[t["stat"]])
            np.testing.assert_array_equal(counts["real__%s" % stream], curve, err_msg=stream)

    def test_gap_members_option(self):
        # --gap-members radius: the N2 copies complete their gaps from the sites within 300 km
        # (at most 60 members); the key records it, and an output folder holds one choice
        def stored(out):
            with np.load(os.path.join(out, "lag14", "reference_A.npz")) as f:
                return json.loads(str(f["key"])), {k: f[k] for k in f.files if "__" in k}

        self.assertEqual(self.summary["gap_members"], "regional")
        out = os.path.join(self.tmp.name, "net_gap")
        args = self.args + ["--out", out, "--lags", "14", "--passes", "A"]
        plain_key, plain = stored(self.script.main(args) and out)
        self.assertNotIn("gap_members", plain_key)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.main(args + ["--gap-members", "radius"])    # another gap model in the same folder
        got = self.script.main(args + ["--gap-members", "radius", "--force"])
        self.assertEqual(got["gap_members"], "radius")
        key, wide = stored(out)
        self.assertEqual(key.pop("gap_members"), "radius")
        self.assertEqual(key, plain_key)
        for k in plain:                                             # only the N2 copies change
            if not k.startswith("n2__"):
                np.testing.assert_array_equal(wide[k], plain[k], err_msg=k)
        members = {name: np.load(os.path.join(out, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
        nbs = {name: ns.Neighbourhood(name, m) for name, m in members.items()}
        _, lat, lon = self.script.read_stations(self.run_dir)
        gap = ref.gap_members(ns.Sites(lat, lon).xyz, members["regional"], "radius")
        self.assertEqual(gap.shape[1], 60)
        z = [np.load(os.path.join(out, "lag14", "zA_%s.npy" % c)) for c in "ENU"]
        model = ref.fit_gap_model(z, gap)
        grid = np.load(os.path.join(self.run_dir, "lag14", "grid.npy"))
        dst = [np.empty(z[0].shape, dtype=np.float32) for _ in range(3)]
        for copy in range(3):
            ref.n2_copy(z, model, [7, 2, copy, 14], dst, ref.COMPLETION_ROUNDS, "unit",
                        move_seed=[7, ref.MOVE_KIND, ref.N2_KIND, copy, 14])
            tables, _ = ns.detect_field(ns.ArrayField(*dst), nbs)
            for stream, t in tables.items():
                curve = ns.event_count_curve(t, members[t["neighbourhood"]], grid, 14,
                                             ns.DEFAULT_THRESHOLDS[t["stat"]])
                np.testing.assert_array_equal(wide["n2__" + stream][copy], curve, err_msg="%d %s" % (copy, stream))


if __name__ == "__main__":
    unittest.main()
