"""Tests for the global-census runner (scripts/lineA_global.py): tiling and ownership, the date limit of the
earthquake catalogue, the attribution rules, joining, the census and the gate, on synthetic inputs."""
import importlib
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from faultline import lineb_look as lk  # noqa: E402
from faultline import lock  # noqa: E402
from faultline import tier2 as t2  # noqa: E402
from faultline.io_ngl import date_to_mjd  # noqa: E402

SCRIPTS = os.path.abspath(os.path.join(ROOT, "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

G = importlib.import_module("lineA_global")

COMCAT_HEADER = ("time,latitude,longitude,depth,mag,magType,nst,gap,dmin,rms,net,id,updated,place,type,"
                 "horizontalError,depthError,magError,magNst,status,locationSource,magSource\n")


def mjd(s):
    import datetime as dt
    return date_to_mjd(dt.date.fromisoformat(s))


def quake_row(time, lat, lon, mag, typ="earthquake"):
    return "%s,%s,%s,10,%s,mww,,,,,us,id%s,,place,%s,,,,,reviewed,us,us\n" % (time, lat, lon, mag, time[:10], typ)


def ep(first, last, lat, lon, *, tile="b00_000", lag=7, pas="A", stream="local_C1H", stations=None, rank=1,
       edge=False, cm=None, edge_shift=None, flags=()):
    return {"tile": tile, "lag": lag, "pass": pas, "stream": stream, "flags": list(flags), "rank": rank,
            "peak_over_u": 1.2, "first": first, "last": last, "peak": (first + last) // 2,
            "lo": first - 1.5 * lag, "hi": last + 1.5 * lag, "lat": list(lat), "lon": list(lon),
            "stations": list(stations or ["S%d" % i for i in range(len(lat))]),
            "centroid": [float(np.mean(lat)), float(np.mean(lon))],
            "labels": {"edge_gap": edge, "equipment": False, "earthquake": False, "common_mode": cm, "season": False},
            "edge_shift": edge_shift if edge_shift is not None else {str(y): False for y in G.SHIFT_YEARS}}


def empty_refs(steps1=None, steps2=None, quakes=None, known=None):
    q = quakes or {"mjd": np.zeros(0), "lat": np.zeros(0), "lon": np.zeros(0), "mag": np.zeros(0)}
    k = known or {"start": np.zeros(0), "end": np.zeros(0), "lat": np.zeros(0), "lon": np.zeros(0),
                  "patch": np.zeros(0), "volcanic": np.zeros(0, bool), "ids": []}
    return G.Refs(steps1 or {}, steps2 or {}, q, k)


class TestTiling(unittest.TestCase):
    def test_every_point_has_one_owner_whose_core_holds_it(self):
        tiles = G.tiles()
        rng = np.random.default_rng(1)
        lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 3000)))
        lon = rng.uniform(-180, 180, 3000)
        for la, lo in zip(lat, lon):
            tid = G.owner_tile(la, lo)
            self.assertIn(tid, tiles)
            self.assertTrue(G.in_box([la], [lo], tiles[tid]["core"])[0], (la, lo, tid))

    def test_core_inside_extended_and_sizes(self):
        for tid, b in G.tiles().items():
            c, e = b["core"], b["ext"]
            self.assertLessEqual(e[0], c[0])
            self.assertGreaterEqual(e[1], c[1])
            self.assertAlmostEqual(c[1] - c[0], G.CORE_DEG)
            mid = ((c[0] + c[1]) / 2, ((c[2] + c[3]) / 2) if c[2] < c[3] else c[2])
            self.assertTrue(G.in_box([mid[0]], [mid[1]], e)[0], tid)

    def test_whole_band_box_and_date_line(self):
        self.assertTrue(G.in_box([88.0], [123.0], (84.0, 90.0, -180.0, 180.0))[0])
        self.assertTrue(G.box_overlaps((0, 5, 170, -170), (2, 3, -175, -172)))
        self.assertFalse(G.box_overlaps((0, 5, 170, -170), (2, 3, 160, 165)))
        self.assertFalse(G.box_overlaps((0, 5, 0, 10), (6, 7, 0, 10)))

    def test_centroid_across_date_line(self):
        la, lo = G.centroid([10.0, 10.0], [179.0, -179.0])
        self.assertAlmostEqual(abs(lo), 180.0, places=3)
        self.assertAlmostEqual(la, 10.0, places=1)

    def test_band_distance(self):
        d = G._band_distance_km(np.array([80.0, 85.0, 89.0]), (84.0, 90.0, -180.0, 180.0))
        self.assertAlmostEqual(d[0], 4 * 111.195, delta=1.0)
        self.assertEqual(d[1], 0.0)


class TestEarthquakeCatalogueLimit(unittest.TestCase):
    def write(self, d, rows, years):
        p = os.path.join(d, "c.csv")
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(COMCAT_HEADER + "".join(rows))
        m = os.path.join(d, "c.json")
        with open(m, "w", encoding="utf-8") as f:
            json.dump({"events_per_year": years}, f)
        return p, m

    def test_rows_on_or_after_the_lock_are_never_used(self):
        with tempfile.TemporaryDirectory() as d:
            rows = [quake_row("2018-06-01T00:00:00.000Z", 35, 140, 5.5),
                    quake_row("2018-12-31T23:59:59.000Z", 36, 141, 6.0),
                    quake_row("2018-12-31T23:59:59.500Z", 36, 141, 4.0),
                    quake_row("2018-12-31T23:59:59.900Z", 36, 141, 6.2, typ="explosion"),
                    "2019-01-01T00:00:00.000Z,not,a,valid,row\n", quake_row("2020-01-01T00:00:00.000Z", 0, 0, 9.0)]
            p, m = self.write(d, rows, {"2018": 4, "2019": 1, "2020": 1})
            q = G.read_comcat(p, m, lock.LOCK_MJD)
            self.assertEqual(len(q["mjd"]), 2)
            self.assertTrue((q["mjd"] < lock.LOCK_MJD).all())
            q = G.read_comcat(p, m, mjd("2018-07-01"))
            self.assertEqual(list(q["mag"]), [5.5])
            with self.assertRaises(lk.GateError):
                G.read_comcat(p, m, lock.LOCK_MJD + 1)

    def test_meta_count_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p, m = self.write(d, [quake_row("2018-06-01T00:00:00.000Z", 35, 140, 5.5)], {"2018": 2})
            with self.assertRaises(ValueError):
                G.read_comcat(p, m, lock.LOCK_MJD)

    def test_refs_refuse_a_differing_tier2_limit(self):
        with self.assertRaises(lk.GateError):
            G.Refs.load(lock.LOCK_MJD)       # tier-2 limit is 2018-01-01 outside lock_cutoff


class TestLabels(unittest.TestCase):
    def quakes(self, rows):
        a = np.array(rows, dtype=float)
        return {"mjd": a[:, 0], "lat": a[:, 1], "lon": a[:, 2], "mag": a[:, 3]}

    def test_radius_and_post_window(self):
        self.assertAlmostEqual(float(G.quake_radius_km(6.0)), 10 ** (3 - 0.79))
        self.assertEqual(list(G.post_days([5.5, 6.0, 7.5, 8.1])), [0, 30, 90, 365])
        t = 57000.0
        q = self.quakes([[t, 0.0, 0.0, 6.0]])
        far = 162.2 / 111.195 + 0.2                # just outside 10^(3 - 0.79) km
        self.assertEqual(G.quake_label(t - 3, t + 3, [0.5], [0.0], q), "co")
        self.assertIsNone(G.quake_label(t - 3, t + 3, [far], [0.0], q))
        self.assertEqual(G.quake_label(t + 20, t + 30, [0.5], [0.0], q), "post")       # within r and 30 days
        self.assertIsNone(G.quake_label(t + 20, t + 30, [far], [0.0], q))
        self.assertIsNone(G.quake_label(t + 40, t + 50, [0.5], [0.0], q))
        self.assertIsNone(G.quake_label(t + 1, t + 5, [0.2], [0.0], self.quakes([[t, 0.0, 0.0, 5.5]])))

    def test_edge_rule(self):
        grid = np.arange(100, 200, 1)
        v = np.ones(100, bool)
        self.assertEqual(G.site_edge(v, grid, (120, 140)), [False, 0])
        v2 = v.copy()
        v2[:10] = False                                            # first valid time 110
        self.assertEqual(G.site_edge(v2, grid, (105, 140))[0], True)
        v3 = v.copy()
        v3[25:35] = False
        self.assertEqual(G.site_edge(v3, grid, (120, 140)), [False, 10])
        self.assertTrue(G.edge_rule([[True, 0], [False, 0], [False, 0]], 7))
        self.assertTrue(G.edge_rule([[False, 10], [False, 10], [False, 0]], 7))
        self.assertFalse(G.edge_rule([[False, 10], [False, 0], [False, 0]], 7))
        self.assertFalse(G.edge_rule([[False, 7], [False, 7]], 7))

    def test_known_label(self):
        k = {"start": np.array([100.0, 100.0]), "end": np.array([110.0, 110.0]), "lat": np.array([0.0, 10.0]),
             "lon": np.array([0.0, 0.0]), "patch": np.array([0.0, 50.0]), "volcanic": np.array([True, False]),
             "ids": ["h:v", "c:s"]}
        self.assertEqual(G.known_label(112, 120, [0.5], [0.0], k), (True, False, ["h:v"]))
        self.assertEqual(G.known_label(116, 120, [0.5], [0.0], k)[:2], (False, False))
        self.assertEqual(G.known_label(90, 95, [11.2], [0.0], k)[:2], (False, True))     # 133 km < 150 km
        self.assertEqual(G.known_label(90, 95, [11.5], [0.0], k)[:2], (False, False))

    def test_primary_order(self):
        self.assertEqual(G.primary_label({"edge_gap": True, "known_sse": True}), "known_sse")
        self.assertEqual(G.primary_label({"seasonal": True, "equipment": True}), "equipment")
        self.assertEqual(G.primary_label({}), "unexplained")

    def test_shift_mjd(self):
        self.assertAlmostEqual(G.shift_mjd(mjd("2010-03-01") + 0.5, 1), mjd("2011-03-01") + 0.5)


class TestJoinAndCensus(unittest.TestCase):
    def test_join_rules(self):
        eps = [ep(1000, 1010, [10.0], [10.0]), ep(1005, 1020, [10.5], [10.0]),    # 56 km, overlapping: join
               ep(1015, 1030, [11.2], [10.0]),                                   # joins the second (transitive)
               ep(1005, 1010, [20.0], [10.0]),                                   # far
               ep(1100, 1110, [10.0], [10.0])]                                   # later
        groups = G.join_episodes(eps)
        self.assertEqual(sorted(sorted(g) for g in groups), [[0, 1, 2], [3], [4]])

    def test_distinct_common_mode_and_edge_shift(self):
        es = {str(y): False for y in G.SHIFT_YEARS}
        es2 = dict(es, **{"1": None, "2": True})
        a = ep(1000, 1010, [10.0], [10.0], cm=True)
        b = ep(1000, 1010, [10.1], [10.0], cm=True, edge_shift=es2)
        d = G.distinct_from([a, b], [[0, 1]])[0]
        self.assertTrue(d["common_mode"])
        self.assertIsNone(d["edge_shift"]["1"])
        self.assertTrue(d["edge_shift"]["2"])
        c = ep(1000, 1010, [10.1], [10.0], pas="B")
        self.assertFalse(G.distinct_from([a, c], [[0, 1]])[0]["common_mode"])

    def test_census_counts_against_shifts(self):
        t0 = mjd("2010-06-01")
        steps1 = {"S0": np.array([t0 + 3], dtype=np.int64)}
        eps = [ep(t0, t0 + 5, [10.0], [10.0], stations=["S0"]),      # equipment step inside: explained
               ep(t0, t0 + 5, [30.0], [10.0], stations=["S1"])]      # nothing: unexplained
        d = G.attribute(G.distinct_from(eps, G.join_episodes(eps)), empty_refs(steps1=steps1))
        causes = sorted(x["cause"] for x in d)
        self.assertEqual(causes, ["equipment", "unexplained"])
        c = G.census(d)
        self.assertEqual((c["U"], c["E"], c["usable"]), (1, 2.0, 2))
        self.assertEqual(c["by_shift"]["1"], {"episodes": 2, "observed": 1, "moved": 2})
        r = G.label_rates(d)
        self.assertEqual((r["equipment"]["observed"], r["equipment"]["observed_all"]), (0.5, 0.5))
        self.assertEqual(r["equipment"]["shifted"], 0.0)

    def test_few_usable_shifts_left_out(self):
        es = {str(y): (None if y > 0 else False) for y in G.SHIFT_YEARS}
        d = G.attribute(G.distinct_from([ep(1000, 1005, [0.0], [0.0], edge_shift=es)], [[0]]), empty_refs())
        c = G.census(d)
        self.assertEqual((c["usable"], c["U"], c["U_all"]), (0, 0, 1))

    def test_seasonal_flag(self):
        eps = [ep(mjd("%d-03-01" % y), mjd("%d-03-05" % y), [10.0], [10.0]) for y in range(2005, 2011)]
        eps.append(ep(mjd("2011-09-01"), mjd("2011-09-05"), [10.0], [10.0]))
        eps.append(ep(mjd("2012-03-01"), mjd("2012-03-05"), [20.0], [10.0]))       # far away
        d = G.distinct_from(eps, [[i] for i in range(8)])
        self.assertEqual(G.seasonal_flags(d), [True] * 6 + [False, False])
        spread = [ep(mjd("%d-%02d-01" % (2000 + i, 1 + i % 12)), mjd("%d-%02d-05" % (2000 + i, 1 + i % 12)),
                     [10.0], [10.0]) for i in range(12)]
        self.assertFalse(any(G.seasonal_flags(G.distinct_from(spread, [[i] for i in range(12)]))))


class TestFlags(unittest.TestCase):
    def test_stream_flags(self):
        self.assertEqual(G.stream_flags(True, 0.1, 0, 20), ["short_or_floor"])
        self.assertEqual(G.stream_flags(False, 0.6, 0, 20), ["coverage"])
        self.assertEqual(G.stream_flags(False, 0.1, 3, 20), ["coverage"])
        self.assertEqual(G.stream_flags(False, None, 2, 20), [])

    def test_tile_cover_and_lag30(self):
        res = {"t": {"streams": [{"lag": 30, "flags": []}, {"lag": 30, "flags": ["coverage"]},
                                 {"lag": 7, "flags": ["coverage"]}, {"lag": 7, "flags": ["coverage"]},
                                 {"lag": 7, "flags": []}]}}
        fc = G.flag_counts(res)
        self.assertTrue(fc[("t", 30)]["covered"])
        self.assertFalse(fc[("t", 7)]["covered"])
        self.assertFalse(fc[("t", 3)]["covered"])
        self.assertTrue(G.lag30_kept(res, {30: {"judged": True, "holds": True}}))
        self.assertFalse(G.lag30_kept(res, {30: {"judged": False, "holds": True}}))


class TestGateAndSmoke(unittest.TestCase):
    def test_run_refuses_without_preregistration(self):
        with tempfile.TemporaryDirectory() as d:
            log = lk.RunLog(os.path.join(d, "r.jsonl"))
            with mock.patch.object(G, "PREREG_MD", "prereg/not_there.md"):
                with self.assertRaises(lk.GateError):
                    G._run(log)

    def test_smoke_only_on_tuning_regions(self):
        a = mock.Mock(region="boso", station_d2=None, network=None, out=None)
        with self.assertRaises(lk.GateError):
            G.cmd_smoke(a)

    def test_check_disk(self):
        with self.assertRaises(lk.GateError):
            G.check_disk(ROOT, need_gb=1e9)

    def test_estimate(self):
        tab = {"a": {"run": True, "input_stations": 1000}, "b": {"run": True, "input_stations": 3000},
               "c": {"run": False}}
        e = G.estimate(tab)
        self.assertEqual((e["tiles_run"], e["input_stations"], e["largest_tile_inputs"]), (2, 4000, 3000))
        self.assertAlmostEqual(e["peak_disk_gb"], 3000 * (2 * 0.55 + 1.37) / 1000, places=1)

    def test_lock_cutoff_is_exactly_the_lock(self):
        with G.lock_cutoff():
            self.assertEqual(t2.CUTOFF_MJD, lock.LOCK_MJD)
        self.assertEqual(t2.CUTOFF_MJD, mjd("2018-01-01"))


if __name__ == "__main__":
    unittest.main()
