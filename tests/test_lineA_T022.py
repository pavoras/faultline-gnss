"""Tests for T022 (scripts/lineA_T022.py): tile classes and the draw, cells and rung rotation, the d3 scaling
(the written signal has d3 over sites equal to the rung, the sets are T021's, the cap), the occupancy
pre-screen, packing, the station table loaded inside the lock limit, the signal-presence checks, the value
disturbance v, the fits and reading rules, the drop rule and the gates. Synthetic inputs only, except one test
of the class table on the tile table and T021 results (metadata, no daily series)."""
import collections
import importlib
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from faultline import lineb_look as lk  # noqa: E402
from faultline import lock  # noqa: E402
from faultline import tier2 as t2  # noqa: E402

SCRIPTS = os.path.abspath(os.path.join(ROOT, "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

T = importlib.import_module("lineA_T022")
B = T.sb
TB = importlib.import_module("test_lineA_stageB")
mjd = TB.mjd


def full_days(st):
    """Every station has a daily solution on every day (the site data rule always passes)."""
    days = np.arange(mjd("2005-01-01"), lock.LOCK_MJD, dtype=np.int64)
    return {str(n): days for n in st.names}


def tile_stations(n=80, seed=3, days=None):
    st = TB.synthetic_stations(n, 35.0, 10.0, 2.0, seed=seed)
    pos = {str(nm): (float(a), float(b)) for nm, a, b in zip(st.names, st.lat, st.lon)}
    return st, T.TileStations(st, pos, lock.LOCK_MJD, daily_dir="unused", days=full_days(st) if days is None
                              else days)


def spec(tid="tx", geometry="thrust", footprint="medium", duration=7, rung=5.0, role="main", k=0):
    third = "high" if role == "zero" else T.THIRD_NAMES[T.third_of(rung)]
    return {"id": "t22_%s_%s_%d" % (tid, geometry, k), "tile": tid, "job": "main", "role": role,
            "cell": {"duration": duration, "geometry": geometry, "footprint": footprint}, "cell_index": 0,
            "d3_mm": 0.0 if role == "zero" else rung, "third": third}


def site_d3_of_signal(ts, inj):
    """d3 over touched sites with data, computed from the signal the injection writes at the end of its ramp."""
    touched = B.run_touched(inj, {str(n): (float(a), float(b)) for n, a, b in zip(ts.st.names, ts.st.lat,
                                                                                    ts.st.lon)})
    idx = [ts.st.index[n] for n in touched]
    by = collections.defaultdict(list)
    t_end = np.array([int(math.ceil(inj["t1"])) + 5])
    for i in idx:
        u = B.injection_signal(inj, float(ts.st.lat[i]), float(ts.st.lon[i]), t_end)[0] * 1e3
        by[int(ts.site_of[i])].append(math.hypot(u[0], u[1]))
    vals = sorted((float(np.median(v)) for v in by.values()), reverse=True)
    return vals[2]


class TestClassesAndDraw(unittest.TestCase):
    def test_strata(self):
        self.assertEqual(T.stratum({"K": 41, "stations_counted": 10}), "S4")
        self.assertEqual(T.stratum({"K": 40, "stations_counted": 10}), "S3")
        self.assertEqual(T.stratum({"K": 11, "stations_counted": 10}), "S3")
        self.assertEqual(T.stratum({"K": 10, "stations_counted": 49}), "S1")
        self.assertEqual(T.stratum({"K": 10, "stations_counted": 50}), "S2")

    def test_development_regions(self):
        self.assertTrue(T.is_development({"not_blind": ["hawaii", "tx"]}))
        self.assertFalse(T.is_development({"not_blind": ["central_us"]}))
        self.assertFalse(T.is_development({}))

    def test_draw_is_deterministic_and_only_from_drawable_tiles(self):
        classes = {}
        for i in range(30):
            s = T.STRATA[i % 4]
            classes["x%02d" % i] = {"stratum": s, "drawable": i % 5 != 0, "class": "population"}
        a, b = T.draw_tiles(classes), T.draw_tiles(classes)
        self.assertEqual(a, b)
        for s, tl in a.items():
            for t in tl:
                self.assertTrue(classes[t]["drawable"])
                self.assertEqual(classes[t]["stratum"], s)
            self.assertLessEqual(len(tl), T.TILES_PER_STRATUM[s])
        self.assertNotEqual(T.draw_tiles(classes, seed=1), a)
        order = T.interleave(a)
        self.assertEqual(order[:4], [a[s][0] for s in T.STRATA])
        self.assertEqual(sorted(order), sorted(t for v in a.values() for t in v))
        ctl = T.control_tiles(a)
        self.assertEqual(ctl, [a[s][0] for s in T.STRATA] + [a["S1"][1], a["S2"][1]])

    @unittest.skipUnless(os.path.exists(T.RESULTS_T021) and os.path.exists(B.lg.TILE_FILE),
                         "T021 metadata not available")
    def test_class_table_of_the_global_tiling(self):
        tab, ev, stage_b = T.design_inputs()
        cl = T.tile_classes(tab, ev, T.load_stations(), stage_b)
        t = T.class_table(cl)
        self.assertEqual(t["run_tiles"], 352)
        self.assertEqual(t["blind"]["all"], 108)
        self.assertEqual([t["not_measurable"][s] for s in T.STRATA], [65, 36, 11, 3])
        self.assertEqual([t["development"][s] for s in T.STRATA], [0, 0, 7, 15])
        self.assertEqual([t["population"][s] for s in T.STRATA], [20, 42, 29, 16])
        self.assertEqual([t["drawable"][s] for s in T.STRATA], [17, 36, 26, 16])
        self.assertFalse(set(T.draw_tiles(cl)["S4"]) & stage_b)


class TestRotation(unittest.TestCase):
    def test_footprint_rule(self):
        for j in range(8):
            for c in T.cell_list(j):
                d, m = divmod(c["index"], 3)
                self.assertEqual(c["footprint"], T.FOOTPRINTS[(d + m + j) % 3])
                self.assertEqual(c["duration"], T.DURATIONS_D[d])
                self.assertEqual(c["geometry"], T.GEOMETRIES[m])

    def test_thirds_two_full_rotations_in_s1_s2(self):
        for cell in range(12):
            seen = collections.Counter(r for j in range(8) for r in T.rungs_for(cell, j, "S1"))
            self.assertEqual(set(seen), set(T.LADDER_MM))
            self.assertEqual(set(seen.values()), {2})

    def test_halves_one_full_rotation_in_s3_s4(self):
        for cell in range(12):
            seen = collections.Counter(r for j in range(6) for r in T.rungs_for(cell, j, "S4"))
            self.assertEqual(set(seen), set(T.LADDER_MM))
            self.assertEqual(set(seen.values()), {1})

    def test_injections_per_tile(self):
        a = T.tile_injections("tA", 2, "S2")
        b = T.tile_injections("tB", 1, "S3")
        self.assertEqual(len(a), 40)
        self.assertEqual(len(b), 28)
        for injs in (a, b):
            self.assertEqual(sum(i["role"] == "zero" for i in injs), 4)
            self.assertEqual(len({i["id"] for i in injs}), len(injs))
            for i in injs:
                if i["role"] == "zero":
                    self.assertEqual((i["d3_mm"], i["third"]), (0.0, "high"))
                else:
                    self.assertIn(i["d3_mm"], T.THIRDS[T.THIRD_NAMES.index(i["third"])])


class TestScaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.st, cls.ts = tile_stations()
        cls.cand = B.centre_candidates(cls.ts.st, [33.5, 36.5, 8.5, 11.5], edge=0.0)

    def place(self, sp, base=()):
        return T.place_injection(sp, self.ts, self.cand, list(base), lock.LOCK_MJD)

    def test_written_d3_equals_the_rung(self):
        n = 0
        for geo in T.GEOMETRIES:
            for fp in T.FOOTPRINTS:
                for rung in (1.0, 6.5, 64.0):
                    inj = self.place(spec(geometry=geo, footprint=fp, rung=rung))
                    if inj["dropped"]:
                        continue
                    n += 1
                    self.assertAlmostEqual(site_d3_of_signal(self.ts, inj) / rung, 1.0, delta=1e-9)
                    self.assertAlmostEqual(inj["d_mm"]["d3"], rung, delta=1e-9 * rung)
                    self.assertLessEqual(inj["amplitude_mm"], T.CAP_RATIO * rung * (1 + 1e-12))
                    self.assertGreaterEqual(inj["d_mm"]["d1"], inj["d_mm"]["d2"])
                    self.assertGreaterEqual(inj["d_mm"]["d2"], inj["d_mm"]["d3"])
                    self.assertGreaterEqual(inj["d_mm"]["d3"], inj["d_mm"]["d8"])
                    self.assertEqual(len(inj["top_sites"]), 3)
        self.assertGreaterEqual(n, 12)

    def test_sets_are_t021_sets(self):
        inj = self.place(spec(geometry="strike_slip", footprint="large", rung=3.0))
        ref = B._with_sets({k: v for k, v in inj.items() if k in ("kind", "components", "norm_m")}, self.ts.st)
        self.assertEqual(inj["n_touched"], ref["n_touched"])
        self.assertEqual(inj["_near"], ref["_near"])
        self.assertEqual(inj["core"], ref["core"])
        self.assertAlmostEqual(inj["norm_m"], B.static_peak([c["source"] for c in inj["components"]]))

    def test_cap_rejects_exactly_the_draws_above_the_ratio(self):
        rng = B._rng(7, "captest")
        seen = collections.Counter()
        for k in range(60):
            cell = {"duration": 7, "geometry": T.GEOMETRIES[k % 3], "footprint": T.FOOTPRINTS[k % 3]}
            c = T.draw_candidate(rng, self.ts, self.cand, cell, lock.LOCK_MJD)
            inj, why = T.evaluate_draw(self.ts, c, 4.0)
            seen[why] += 1
            if why == "sites":
                continue
            self.assertEqual(why == "cap", inj["peak_over_d3"] > T.CAP_RATIO)
            if why is None:
                self.assertAlmostEqual(inj["amplitude_mm"] / 4.0, inj["peak_over_d3"], delta=1e-9)
        self.assertGreater(seen[None], 0)

    def test_site_rule_needs_three_sites_with_data(self):
        days = full_days(self.st)
        lo = mjd("2005-01-01")
        sparse = {n: (d if i < 2 else d[d < lo + 100]) for i, (n, d) in enumerate(sorted(days.items()))}
        _, ts = tile_stations(days=sparse)
        cand = B.centre_candidates(ts.st, [33.5, 36.5, 8.5, 11.5], edge=0.0)
        r = T.place_injection(spec(), ts, cand, [], lock.LOCK_MJD)
        self.assertTrue(r["dropped"])
        self.assertEqual(r["rejected"].get("sites"), T.MAX_DRAWS)

    def test_data_share_rule(self):
        st, ts = tile_stations(n=10)
        name = str(st.names[0])
        lo = mjd("2010-01-01")
        ts._days[name] = np.arange(lo, lo + 50, dtype=np.int64)
        self.assertTrue(ts.site_has_data([0], lo, lo + 99))
        self.assertFalse(ts.site_has_data([0], lo, lo + 100))

    def test_zero_injection_is_placed_with_zero_amplitude(self):
        inj = self.place(spec(role="zero"))
        self.assertFalse(inj["dropped"])
        self.assertEqual(inj["amplitude_mm"], 0.0)
        self.assertEqual(inj["d_mm"]["d3"], 0.0)

    def test_placement_is_deterministic(self):
        a, b = self.place(spec(rung=2.0)), self.place(spec(rung=2.0))
        self.assertEqual(json.dumps(T._clean(a), sort_keys=True), json.dumps(T._clean(b), sort_keys=True))

    def test_occupancy_prescreen(self):
        free = self.place(spec(rung=8.0))
        self.assertFalse(free["occupied_at_placement"])
        # an episode covering every time and place: every passing draw is occupied
        lat = list(self.st.lat[:40])
        lon = list(self.st.lon[:40])
        e = TB.ep(40000, 70000, lat, lon)
        e["lo"], e["hi"] = 40000, 70000
        occ = self.place(spec(rung=8.0), base=[e])
        self.assertFalse(occ["dropped"])
        self.assertTrue(occ["occupied_at_placement"])
        self.assertEqual(occ["rejected"]["occupied"] + sum(v for k, v in occ["rejected"].items()
                                                           if k != "occupied"), T.MAX_DRAWS)
        self.assertTrue(T.occupied(occ, [e]))


class TestPacking(unittest.TestCase):
    def test_runs_by_third_with_zeros_in_high(self):
        st, ts = tile_stations(n=120, seed=5)
        cand = B.centre_candidates(ts.st, [33.5, 36.5, 8.5, 11.5], edge=0.0)
        specs = T.tile_injections("tP", 0, "S1")
        placed = [T.place_injection(s, ts, cand, [], lock.LOCK_MJD) for s in specs[:12] + specs[-4:]]
        placed = [p for p in placed if not p["dropped"]]
        runs = T.pack_tile("tP", placed, 10)
        ids = [i["id"] for r in runs for i in r["injections"]]
        self.assertEqual(sorted(ids), sorted(p["id"] for p in placed))
        for r in runs:
            self.assertEqual({i["third"] for i in r["injections"]}, {r["third"]})
            self.assertLessEqual(len(r["injections"]), B.n_per_run(10))
            for i in r["injections"]:
                others = [o["d3_mm"] for o in r["injections"] if o["id"] != i["id"]]
                self.assertEqual(i["companion_max_d3_mm"], max(others) if others else None)
        solo = T.solo_run("tP", placed)
        if solo:
            self.assertEqual(len(solo["injections"]), 1)
            self.assertEqual(solo["injections"][0]["third"], "mid")
            self.assertIn(solo["injections"][0]["cell"]["geometry"], T.READING_GEOMETRIES)
        z = T.zero_check_run("tP", placed)
        self.assertEqual([i["d3_mm"] for i in z["injections"]], [0.0])


class TestLock(unittest.TestCase):
    def test_station_table_is_loaded_inside_the_lock_limit(self):
        seen = []

        def spans(quality):
            seen.append(t2.CUTOFF_MJD)
            st = TB.synthetic_stations(5)
            return st.names, st.lat, st.lon, st.first, st.end, st.years

        outside = t2.CUTOFF_MJD
        with mock.patch.object(t2, "read_station_spans", spans), \
                mock.patch("builtins.open", mock.mock_open(read_data="station\n")):
            st = T.load_stations("quality.csv")
        self.assertEqual(seen, [lock.LOCK_MJD])
        self.assertEqual(t2.CUTOFF_MJD, outside)
        self.assertEqual(len(st.names), 5)

    def test_span_after_the_lock_is_refused(self):
        def spans(quality):
            st = TB.synthetic_stations(5)
            end = st.end.copy()
            end[0] = lock.LOCK_MJD + 1
            return st.names, st.lat, st.lon, st.first, end, st.years

        with mock.patch.object(t2, "read_station_spans", spans), \
                mock.patch("builtins.open", mock.mock_open(read_data="station\n")):
            with self.assertRaises(lk.GateError):
                T.load_stations("quality.csv")


class TestSignalChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.orig = os.path.join(self.tmp, "orig")
        self.over = os.path.join(self.tmp, "over")
        os.makedirs(self.orig)
        os.makedirs(self.over)
        TB.write_daily(self.orig, "AAAA", 35.0, 10.0, mjd("2015-01-01"), mjd("2018-12-31"), extra_after_lock=True)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def inj(self, amp):
        comps = [{"source": s, "time": {"shape": "ramp", "duration": 7.0}, "delay_d": 0.0}
                 for s in B.source_specs("thrust", "medium", 35.05, 10.05, 30.0)]
        return {"kind": "source", "amplitude_mm": amp, "t0": float(mjd("2017-03-01")),
                "t1": float(mjd("2017-03-08")), "components": comps,
                "norm_m": B.static_peak([c["source"] for c in comps])}

    def test_written_series_equal_the_designed_signal(self):
        a, meta, sig = B.injected_arrays("AAAA", [self.inj(12.0)], 35.0, 10.0, lock.LOCK_MJD, self.orig)
        B.write_station_file(self.over, "AAAA", a, meta, "r1")
        err = T.written_signal_error(self.over, "AAAA", self.orig, lock.LOCK_MJD, sig)
        self.assertLess(err * 1e3, 1e-6)
        self.assertGreater(np.abs(sig).max(), 0.0)
        # a file that does not carry the signal fails the check
        a2, meta2, _ = B.injected_arrays("AAAA", [self.inj(6.0)], 35.0, 10.0, lock.LOCK_MJD, self.orig)
        B.write_station_file(self.over, "AAAA", a2, meta2, "r2")
        self.assertGreater(T.written_signal_error(self.over, "AAAA", self.orig, lock.LOCK_MJD, sig) * 1e3, 1e-3)

    def test_zero_signal_keeps_values_bitwise(self):
        a, _, sig = B.injected_arrays("AAAA", [self.inj(0.0)], 35.0, 10.0, lock.LOCK_MJD, self.orig)
        ref, _ = lock.load_station_prelock("AAAA", end=lock.LOCK_MJD, daily_dir=self.orig)
        for k in ("east", "north", "up"):
            self.assertEqual(a[k].tobytes(), ref[k].tobytes())
        self.assertFalse(np.any(sig))

    def test_statistic_differs_in_the_window_only(self):
        base, work = os.path.join(self.tmp, "b"), os.path.join(self.tmp, "w")
        grid = np.arange(57000, 57400, dtype=np.int64)
        rng = np.random.default_rng(1)
        for lag in B.lg.LAGS:
            for d in (base, work):
                os.makedirs(os.path.join(d, "lag%d" % lag), exist_ok=True)
                np.save(os.path.join(d, "lag%d" % lag, "grid.npy"), grid)
            for c in "ENU":
                z = rng.normal(size=(4, len(grid))).astype(np.float32)
                z[1, 5] = np.nan
                np.save(os.path.join(base, "lag%d" % lag, "z_%s.npy" % c), z)
                w = z.copy()
                w[2, 300] += 1.0                        # outside [57100 - lag, 57110 + lag]
                np.save(os.path.join(work, "lag%d" % lag, "z_%s.npy" % c), w)
        self.assertFalse(T.statistic_differs(base, work, [0, 1, 2, 3], 57100, 57110))
        self.assertTrue(T.statistic_differs(base, work, [2], 57290, 57310))
        self.assertFalse(T.statistic_differs(base, work, [1], 57290, 57310))


class TestValueDisturbance(unittest.TestCase):
    def setUp(self):
        self.eps = [TB.ep(55000 + 400 * k, 55010 + 400 * k, [35.0 + 0.01 * k], [10.0], rank=k + 1,
                          stream="s%d" % k) for k in range(5)]
        self.base = TB.result(self.eps)
        self.inj = [{"t0": 55005.0, "t1": 55012.0}]          # near member 0 only

    def test_unchanged_run_has_v_zero(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        v = T.value_disturbance(self.base, vals, self.base, list(vals), self.inj)
        self.assertEqual((v["unrelated"], v["value_disturbed"], v["displaced"], v["v"]), (4, 0, 0, 0.0))

    def test_changed_gone_and_displaced(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        run_vals = [9.0, 2.0 * 1.02, None, 4.0 * 1.005, 5.0]
        run = TB.result([e for k, e in enumerate(self.eps) if k != 4])   # member 4 keeps its value, not ranked
        v = T.value_disturbance(self.base, vals, run, run_vals, self.inj)
        self.assertEqual(v["unrelated"], 4)                   # member 0 lies inside 90 d of the window
        self.assertEqual(v["value_disturbed"], 2)             # members 1 (2 %) and 2 (gone)
        self.assertEqual(v["displaced"], 1)                   # member 4
        self.assertAlmostEqual(v["v"], 0.5)


def synthetic_scores(a50_mm=6.0, slope=2.5, tiles=8, per=30, seed=0, zero=4, high_own_zero=0):
    rng = np.random.default_rng(seed)
    out = []
    for t in range(tiles):
        tid = "tile%d" % t
        for k in range(per):
            d3 = float(T.LADDER_MM[k % len(T.LADDER_MM)])
            cell = {"duration": T.DURATIONS_D[k % 4], "geometry": T.READING_GEOMETRIES[k % 2],
                    "footprint": T.FOOTPRINTS[k % 3]}
            p = B.expit(slope * (math.log2(d3) - math.log2(a50_mm)))
            y = bool(rng.uniform() < p)
            out.append({"id": "%s_%d" % (tid, k), "tile": tid, "role": "main", "cell": cell, "d3_mm": d3,
                        "occupied": False, "high_own": y, "recovered": y, "surviving": y, "summer": k % 5 == 0,
                        "run_v": 0.0, "d_mm": {"d1": 2 * d3, "d2": 1.5 * d3, "d3": d3, "d8": 0.3 * d3,
                                               "d3_3d": 1.1 * d3, "d3_stations": d3}})
        for k in range(zero):
            out.append({"id": "%s_z%d" % (tid, k), "tile": tid, "role": "zero", "cell": out[-1]["cell"],
                        "d3_mm": 0.0, "occupied": False, "high_own": k < high_own_zero, "recovered": False})
    return out


class TestFit(unittest.TestCase):
    def test_curve_recovers_the_a50(self):
        sc = synthetic_scores(per=60, seed=2)
        rows = T.fit_rows(sc, "high_own", {"tile%d" % t for t in range(8)})
        c = T.stratum_curve(rows, "high_own", T.Layout(), boot=50)
        e = c["by_target"]["duration=7"]
        self.assertTrue(2.5 < e["A50_mm"] < 14, e)
        self.assertLessEqual(e["A50_ci90_mm"][0], e["A50_mm"])
        self.assertGreaterEqual(e["A50_ci90_mm"][1], e["A50_mm"])
        self.assertGreater(e["A90_mm"], e["A50_mm"])
        self.assertIn("reference", c["by_target"])

    def test_censoring(self):
        sc = synthetic_scores()
        for r in sc:
            r["high_own"] = False
        rows = T.fit_rows(sc, "high_own", {"tile%d" % t for t in range(8)})
        c = T.stratum_curve(rows, "high_own", T.Layout(), boot=10)
        self.assertEqual(c["censored"], "above")
        self.assertEqual(T.label(c["by_target"]["duration=7"], c["censored"]), "not_seen")

    def test_marginal_solve_range(self):
        lay = T.Layout()
        X = np.zeros((3, len(lay.names)))
        X[:, 0] = 1
        beta = np.zeros(len(lay.names))
        beta[lay.col["log2_axis"]] = 1.0
        self.assertAlmostEqual(T.marginal_log2(beta, lay, X, 0.5, 7), 0.0, places=9)
        beta[0] = -10.0                                         # A50 = 1024 mm: above 256
        self.assertEqual(T.marginal_log2(beta, lay, X, 0.5, 7), float("inf"))
        beta[0] = 10.0
        self.assertEqual(T.marginal_log2(beta, lay, X, 0.5, 7), float("-inf"))
        beta[lay.col["log2_axis"]] = -1.0
        self.assertEqual(T.marginal_log2(beta, lay, X, 0.5, 7), float("inf"))

    def test_free_slope_layout_moves_the_axis(self):
        lay = T.Layout(slope_by_duration=True)
        rows = synthetic_scores(tiles=1, per=8)[:8]
        X = lay.matrix([r for r in rows if r["role"] == "main"], "d3_mm")
        for i, r in enumerate(rows):
            d = r["cell"]["duration"]
            self.assertAlmostEqual(X[i, lay.col["log2_axis@%d" % d]], math.log2(r["d3_mm"]))
            self.assertEqual(sum(X[i, lay.col["log2_axis@%d" % x]] != 0 for x in T.DURATIONS_D if x != d), 0)

    def test_tile_offset_fit_without_convergence_is_recorded(self):
        lay = T.Layout()
        rows = [r for r in synthetic_scores(tiles=2, per=12, seed=7) if r["role"] == "main"]
        beta = np.zeros(len(lay.names))
        beta[lay.col["log2_axis"]] = 1.0
        real = T.sb.fit_logistic

        def no_conv(X, y, **kw):
            b, _ = real(X, y, **kw)
            return b, False

        with mock.patch.object(T.sb, "fit_logistic", no_conv):
            out = T.tile_a50(rows, "high_own", lay, beta)
        mixed = [t for t, v in out.items() if v and "censored" in v and v.get("converged") is False]
        self.assertTrue(mixed)
        for t in mixed:
            self.assertEqual(out[t]["censored"], "above")
            self.assertEqual(out[t]["counted_as"], "A50 above 64 mm")
        conv = T.tile_a50(rows, "high_own", lay, beta)
        self.assertTrue(all(v["converged"] for v in conv.values() if v and "A50_mm" in v))

    def test_non_positive_slope_or_no_convergence_is_undetermined(self):
        sc = synthetic_scores(per=48, seed=6, slope=-1.0)          # falls with amplitude
        rows = T.fit_rows(sc, "high_own", {"tile%d" % t for t in range(8)})
        c = T.stratum_curve(rows, "high_own", T.Layout(), boot=10)
        self.assertIsNone(c["censored"])
        e = c["by_target"]["duration=7"]
        self.assertEqual(e["point_undetermined"], "slope not positive")
        self.assertEqual(T.label(e), "undetermined")
        self.assertEqual(c["labels"][7], "undetermined")
        self.assertTrue(math.isnan(T.lower_mm(c, 7)))
        # a positive-slope A50 above 64 mm stays "not seen"; no convergence is undetermined
        hi = {"A50_mm": 100.0, "A50_ci90_mm": [10.0, float("inf")], "point_undetermined": None}
        self.assertEqual(T.label(hi), "not_seen")
        self.assertEqual(T.label(dict(hi, point_undetermined="not converged")), "undetermined")
        self.assertEqual(T.label(dict(hi, point_undetermined="slope not positive"), "above"), "not_seen")
        lay = T.Layout()
        b = np.zeros(len(lay.names))
        b[lay.col["log2_axis"]] = 1.0
        self.assertEqual(T.point_problem(b, lay, False, 7), "not converged")
        self.assertIsNone(T.point_problem(b, lay, True, 7))
        b[lay.col["log2_axis"]] = 0.0
        self.assertEqual(T.point_problem(b, lay, True, 7), "slope not positive")

    def test_undetermined_point_fit_gives_no_not_useful_statement(self):
        tiles = ["tile%d" % t for t in range(8)]
        design = {"classes": {"population": {"S1": 20, "S2": 42, "S3": 29, "S4": 16, "all": 107}, "run_tiles": 352,
                              "blind": {"all": 108}, "not_measurable": {"all": 115}, "development": {"all": 22}}}
        bad = {"A50_mm": float("inf"), "A50_ci90_mm": [30.0, float("inf")], "point_undetermined": "slope not positive"}
        curve = {"fitted": True, "censored": None, "by_target": {"duration=%d" % d: dict(bad) for d in T.DURATIONS_D}}
        out = T.statements({"S2": curve}, {"S2": tiles}, design, True)
        self.assertEqual(out["S2"]["statement"], "per duration")
        self.assertEqual(set(out["S2"]["labels"].values()), {"undetermined"})
        self.assertEqual(out["S2"]["undetermined_point_fit"][7], "slope not positive")
        good = dict(bad, point_undetermined=None)
        curve = {"fitted": True, "censored": None, "by_target": {"duration=%d" % d: dict(good) for d in T.DURATIONS_D}}
        out = T.statements({"S2": curve}, {"S2": tiles}, design, True)
        self.assertEqual(out["S2"]["statement"], "does not see slow slip within the ladder")

    def test_labels(self):
        e = lambda a, lo, hi: {"A50_mm": a, "A50_ci90_mm": [lo, hi]}  # noqa: E731
        self.assertEqual(T.label(e(4, 2, 9)), "mm")
        self.assertEqual(T.label(e(4, 2, 12)), "cm")
        self.assertEqual(T.label(e(18, 10, 40)), "cm")
        self.assertEqual(T.label(e(30, 21, 90)), "not_seen")
        self.assertEqual(T.label(e(100, 10, float("inf"))), "not_seen")
        self.assertEqual(T.label(e(30, 10, 90)), "undetermined")
        self.assertEqual(T.label(e(0.5, 0, 0.9)), "mm")

    def test_clopper_pearson(self):
        lo, hi = T.clopper_pearson(0, 112)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 1 - 0.05 ** (1 / 112), places=6)
        lo, hi = T.clopper_pearson(5, 50)
        self.assertTrue(lo < 0.1 < hi)

    def test_fit_all_and_statements(self):
        sc = synthetic_scores(per=48, seed=4)
        tiles = ["tile%d" % t for t in range(8)]
        design = {"tiles": {t: {"stratum": "S2"} for t in tiles},
                  "classes": {"population": {"S1": 20, "S2": 42, "S3": 29, "S4": 16, "all": 107},
                              "run_tiles": 352, "blind": {"all": 108}, "not_measurable": {"all": 115},
                              "development": {"all": 22}},
                  "injections": {t: [{"role": "main"}] * 36 for t in tiles}}
        sched = {t: {"dropped": [], "rejected_draws": {"cap": 1}, "occupied_at_placement": 0} for t in tiles}
        out = T.fit_all(sc, design, {"S2": tiles}, boot=20, schedules=sched)
        self.assertEqual(out["cross_talk"]["zero_injections"], 32)
        self.assertTrue(out["cross_talk"]["gate_passes"])
        self.assertIn(out["reading"]["S2"]["statement"], ("useful for mm-scale slow slip", "per duration",
                                                          "not useful for mm-scale slow slip"))
        self.assertEqual(out["reading"]["S1"]["reading"], "described, no label")
        self.assertEqual(out["placement"]["S2"]["rejected_draws"], {"cap": 8})
        self.assertEqual(sorted(out["per_tile_A50"]["S2"]), tiles)
        self.assertEqual(out["per_tile_not_converged"], {"S1": 0, "S2": 0, "S3": 0, "S4": 0})

    def test_cross_talk_gate_blocks_useful(self):
        sc = synthetic_scores(a50_mm=1.5, per=48, seed=5, high_own_zero=2)
        tiles = ["tile%d" % t for t in range(8)]
        design = {"tiles": {t: {"stratum": "S2"} for t in tiles},
                  "classes": {"population": {"S1": 0, "S2": 42, "S3": 0, "S4": 0, "all": 42}, "run_tiles": 352,
                              "blind": {"all": 108}, "not_measurable": {"all": 115}, "development": {"all": 22}},
                  "injections": {}}
        out = T.fit_all(sc, design, {"S2": tiles}, boot=20)
        self.assertFalse(out["cross_talk"]["gate_passes"])
        self.assertNotEqual(out["reading"]["S2"]["statement"], "useful for mm-scale slow slip")
        self.assertEqual(out["reading"]["global"]["useful_on_run_tiles"], 0)


class TestPlan(unittest.TestCase):
    def runs(self, n_runs, touched, geometry="thrust"):
        return [{"run_id": "r%d" % i, "job": "main", "injections": [
            {"id": "i%d" % i, "n_touched": touched, "cell": {"geometry": geometry}, "kind": "source"}]}
            for i in range(n_runs)]

    def test_drop_rule_order(self):
        per = {"a": ("S1", 300, 30, self.runs(30, 50)),
               "b": ("S3", 3000, 300, self.runs(10, 300) + self.runs(5, 300, "mogi")),
               "c": ("S4", 8000, 600, self.runs(8, 600) + self.runs(4, 600, "mogi"))}
        full = T.estimate_tiles(per)["with_margin_hours"]
        kept, steps, est = T.apply_drop_rule(per, limit_h=full + 1)
        self.assertEqual(steps, [])
        kept, steps, est = T.apply_drop_rule(per, limit_h=0.0)
        self.assertEqual(steps, ["drop Mogi in S4", "drop Mogi in S3", "drop S4", "drop S3"])
        self.assertEqual(set(kept), {"a"})
        kept, steps, est = T.apply_drop_rule(per, limit_h=full - 0.01)
        self.assertEqual(steps, ["drop Mogi in S4"])
        self.assertFalse(any(i["cell"]["geometry"] == "mogi" for r in kept["c"][3] for i in r["injections"]))
        self.assertTrue(any(i["cell"]["geometry"] == "mogi" for r in kept["b"][3] for i in r["injections"]))
        self.assertEqual(len(per["c"][3]), 12)                 # the input is not changed

    def test_pre_run_rule_compares_the_margin_estimate_with_30_h(self):
        self.assertEqual(T.PRE_RUN_LIMIT_H, 30.0)
        self.assertEqual(T.RUN_MARGIN, 0.15)
        self.assertEqual(T.RUN_MODEL, {"intercept_s": 2.41, "per_1000_inputs_s": 13.19, "per_100_counted_s": 19.93,
                                       "per_100_touched_s": 11.10})
        self.assertEqual(T.BASELINE_MODEL, {"per_1000_inputs_s": 23.0, "per_100_counted_s": 35.6})
        per = {"c": ("S4", 8000, 600, self.runs(8, 600) + self.runs(4, 600, "mogi"))}
        est = T.estimate_tiles(per)
        raw, margin = est["total_hours"], est["with_margin_hours"]
        self.assertLess(raw, margin)
        # a limit between the raw and the margin estimate: the margin estimate decides, so Mogi in S4 goes
        _, steps, _ = T.apply_drop_rule(per, limit_h=0.5 * (raw + margin))
        self.assertEqual(steps[0], "drop Mogi in S4")
        _, steps, _ = T.apply_drop_rule(per, limit_h=margin)
        self.assertEqual(steps, [])
        # the default limit is the registered one
        self.assertEqual(T.apply_drop_rule.__defaults__[0], 30.0)

    def test_estimate_model_and_peak_disk(self):
        runs = self.runs(2, 10)
        est = T.estimate_tiles({"a": ("S1", 1000, 50, runs)})
        r = B.RATES
        self.assertAlmostEqual(est["peak_disk_gb"], round(1000 * (2 * r["station_mb_per_station"]
                                                                  + r["network_mb_per_station"]) / 1000, 1))
        want = (2 * T.model_baseline_s(1000, 50) + 2 * T.model_run_s(1000, 50, 10) + T.SCORE_S[1]) / 3600 + T.FIT_H
        self.assertAlmostEqual(est["total_hours"], round(want, 2), places=2)
        self.assertAlmostEqual(est["with_margin_hours"], round(est["total_hours"] * 1.15, 2), places=1)
        # a measured baseline replaces the model
        est2 = T.estimate_tiles({"a": ("S1", 1000, 50, runs)}, baseline_s={"a": 0.0})
        self.assertLess(est2["total_hours"], est["total_hours"])

    def test_translation_touches_the_whole_tile(self):
        r = {"injections": [{"kind": "translation", "n_touched": 3}]}
        self.assertEqual(T.run_touched_count(r, 500), 500)


class TestGates(unittest.TestCase):
    def test_registered_token_needs_the_registration(self):
        missing = os.path.join(tempfile.gettempdir(), "no_such_T022_inputs.json")
        with mock.patch.object(T, "PREREG_INPUTS", missing):
            with self.assertRaisesRegex(lk.GateError, "does not exist"):
                T.registered_token()

    def _inputs_or_skip(self):
        try:
            return T.expected_inputs("0" * 40)
        except (OSError, SystemExit) as e:
            self.skipTest("registered input files not available: %s" % e)

    def test_inputs_hold_no_user_paths(self):
        if not os.path.exists(os.path.join(T.REPO, T.PREREG_MD)):
            self.skipTest("no pre-registration")
        reg = self._inputs_or_skip()
        text = json.dumps(reg)
        self.assertNotIn("Users", text)
        self.assertNotIn("C:", text)
        for rel in list(reg["code_sha256"]) + list(reg["module_sha256"]) + [reg["prereg"]]:
            self.assertFalse(os.path.isabs(rel), rel)
        self.assertIn("scripts/lineA_T022.py", reg["module_sha256"])

    def test_any_hash_difference_refuses_the_run(self):
        if not os.path.exists(os.path.join(T.REPO, T.PREREG_MD)):
            self.skipTest("no pre-registration")
        reg = self._inputs_or_skip()
        token = lk.GateToken("T022", {}, {})
        token.head = "0" * 40

        def gate(r):
            with tempfile.TemporaryDirectory() as work:
                path = os.path.join(work, "inputs.json")
                with open(path, "w") as f:
                    json.dump(r, f)
                run_log = mock.MagicMock()
                run_log.return_value.has_result.return_value = True
                with mock.patch.object(T, "PREREG_INPUTS", path), \
                        mock.patch.object(T.lk, "git_gate", return_value=token), \
                        mock.patch.object(T.t20, "check_p_frozen"), \
                        mock.patch.object(T.lg, "check_execution"), \
                        mock.patch.object(T.lk, "RunLog", run_log):
                    return T.registered_token()

        self.assertIs(gate(reg), token)

        def changed(path, value="0" * 64):
            r = json.loads(json.dumps(reg))
            node = r
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = value
            return r

        cases = [("prereg_sha256",), ("code_sha256", "scripts/lineA_T022.py"),
                 ("code_sha256", "experiments/T022/run_all.py"), ("module_sha256", "scripts/lineA_T022.py"),
                 ("p_frozen_sha256", sorted(reg["p_frozen_sha256"])[0]), ("files", "design", "sha256"),
                 ("files", "T021_results", "sha256"), ("files", "T021_inputs", "sha256"),
                 ("files", "quality", "sha256")]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(lk.GateError):
                    gate(changed(case))
        less = json.loads(json.dumps(reg))
        less["module_sha256"].pop("scripts/lineA_T022.py")
        with self.assertRaises(lk.GateError):
            gate(less)

    def test_smoke_only_on_development_tiles_under_tmp(self):
        tab = {"d1": {"run": True, "not_blind": ["hawaii"]}, "p1": {"run": True, "not_blind": []}}
        with mock.patch.object(T, "_load", return_value={"tiles": tab}):
            with self.assertRaises(lk.GateError):
                T.smoke_context("p1")
            with self.assertRaises(lk.GateError):
                T.smoke_context("d1", root=os.path.join(tempfile.gettempdir(), "elsewhere"))

    def test_tile_context_refuses_tiles_outside_the_design(self):
        with self.assertRaises(lk.GateError):
            T.tile_context("nope", {"tiles": {}})

    def test_code_hashes_cover_runner_stage_b_and_driver(self):
        self.assertEqual(set(T.CODE_FILES), {"scripts/lineA_T022.py", "scripts/lineA_stageB.py",
                                             "experiments/T022/run_all.py"})


if __name__ == "__main__":
    unittest.main()
