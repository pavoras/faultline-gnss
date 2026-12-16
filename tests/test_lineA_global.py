"""Tests for the global-census runner (scripts/lineA_global.py): tiling and ownership, the date limit of the
earthquake catalogue, the attribution rules, joining, the census and the gate, on synthetic inputs."""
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
        self.assertFalse(G.edge_rule([[True, 0], [False, 0], [False, 0]], 7))       # one site of three
        self.assertTrue(G.edge_rule([[True, 0], [False, 10], [False, 0]], 7))       # edge and gap count alike
        self.assertTrue(G.edge_rule([[False, 10], [False, 10], [False, 0]], 7))
        self.assertTrue(G.edge_rule([[True, 0], [False, 0]], 7))                    # half
        self.assertFalse(G.edge_rule([[False, 10], [False, 0], [False, 0]], 7))
        self.assertFalse(G.edge_rule([[False, 7], [False, 7]], 7))
        self.assertFalse(G.edge_rule([], 7))

    def test_shifted_edge_counts_absent_sites_as_at_the_true_span(self):
        # 6 sites, 3 with data and unaffected, 3 without data in the moved span: usable (3 of 6 present) and
        # the label fires (3 absent count as affected = half), as an absent site does at the true span
        sites = [[False, 0]] * 3 + [None] * 3
        self.assertTrue(G.shifted_edge(sites, 7))
        self.assertIsNone(G.shifted_edge([[False, 0]] * 2 + [None] * 4, 7))    # fewer than half present
        self.assertFalse(G.shifted_edge([[False, 0]] * 4 + [None] * 2, 7))     # 2 of 6 affected
        self.assertTrue(G.shifted_edge([[True, 0]] + [[False, 0]] * 3 + [None] * 2, 7))

    def test_list_complete_end_drops_later_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "hikurangi.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write("id,start,end,lat,lon,patch_km,kind,tremor,source\n"
                        "a,2004-01-01,2004-01-31,-38.8,178.3,10,sse,unknown,conf=firm\n"
                        "b,2010-02-01,2010-02-28,-38.8,178.3,10,sse,unknown,conf=firm\n"
                        "c,2014-09-01,2014-11-17,-39.3,178.2,0,sse,unknown,conf=firm\n")
            k = G.read_known({"hikurangi": path})
            self.assertEqual(k["ids"], ["hikurangi:a", "hikurangi:b"])
            per = G.list_periods(k)["hikurangi"]
            self.assertEqual(G.t2.mjd_to_date(int(per[1])).isoformat(), "2010-02-28")
            self.assertEqual(len(G.read_known({"other": path})["ids"]), 3)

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


class TestCensusV2(unittest.TestCase):
    def dist(self, eps, groups=None):
        for e in eps:
            e.setdefault("record", [mjd("2005-01-01"), mjd("2015-01-01")])
        return G.distinct_from(eps, groups or [[i] for i in range(len(eps))])

    def test_high_support_and_record(self):
        eps = [ep(1000, 1010, [10.0], [10.0], stream="s%d" % i, lag=3 if i < 4 else 7) for i in range(7)]
        eps[0]["record"], eps[1]["record"] = [900, 2000], [800, 1900]
        d = G.distinct_from(eps, [list(range(7))])[0]
        self.assertEqual((d["n_streams"], d["record"]), (7, [800, 2000]))
        self.assertFalse(G.high_support(d))
        eps.append(ep(1000, 1010, [10.0], [10.0], stream="s7", lag=7))
        self.assertTrue(G.high_support(G.distinct_from(eps, [list(range(8))])[0]))
        three = [ep(1000, 1010, [10.0], [10.0], lag=g) for g in (3, 7, 14)]
        d3 = G.distinct_from(three, [[0, 1, 2]])[0]
        self.assertTrue(d3["n_streams"] == 3 and G.high_support(d3))
        self.assertFalse(G.high_support(G.distinct_from(three[:2], [[0, 1]])[0]))

    def test_copies_from_two_tiles_do_not_add_up(self):
        # the same 4-stream episode kept by two tiles: 8 tile/lag/pass/stream keys, but 4 per tile
        four = [ep(1000, 1010, [10.0], [10.0], stream="s%d" % i, lag=3 if i < 2 else 7) for i in range(4)]
        eps = [dict(e, tile=t) for t in ("b00_000", "b00_001") for e in four]
        d = G.distinct_from(eps, G.join_episodes(eps))
        self.assertEqual(len(d), 1)
        d = d[0]
        self.assertEqual((d["n_streams"], d["n_streams_all"], d["tiles"]), (4, 8, ["b00_000", "b00_001"]))
        self.assertFalse(G.high_support(d))
        # the three lags must come from one tile
        split = [ep(1000, 1010, [10.0], [10.0], lag=3, tile="b00_000"), ep(1000, 1010, [10.0], [10.0], lag=7, tile="b00_000"),
                 ep(1000, 1010, [10.0], [10.0], lag=14, tile="b00_001")]
        self.assertFalse(G.high_support(G.distinct_from(split, [[0, 1, 2]])[0]))
        split.append(ep(1000, 1010, [10.0], [10.0], lag=14, tile="b00_000"))
        self.assertTrue(G.high_support(G.distinct_from(split, [[0, 1, 2, 3]])[0]))
        # eight streams within one tile stay high-support when another tile also keeps a copy
        eight = [ep(1000, 1010, [10.0], [10.0], stream="s%d" % i, lag=3 if i < 4 else 7) for i in range(8)]
        both = eight + [dict(four[0], tile="b00_001")]
        self.assertTrue(G.high_support(G.distinct_from(both, [list(range(9))])[0]))

    def test_ownership_counts(self):
        one = G.distinct_from([ep(1000, 1010, [10.0], [10.0], lag=g) for g in (3, 7, 14)], [[0, 1, 2]])[0]
        two = G.distinct_from([ep(1000, 1010, [0.0], [0.0], tile=t) for t in ("b00_000", "b00_001")], [[0, 1]])[0]
        c = G.ownership_counts([one, two])
        self.assertEqual((c["distinct_multi_tile"], c["high_multi_tile"], c["distinct_owner_not_running"]), (1, 0, None))
        table = {one["owner"]: {"run": True}}
        if two["owner"] != one["owner"]:
            table[two["owner"]] = {"run": False}
        c = G.ownership_counts([one, two], table)
        self.assertEqual((c["distinct_owner_not_running"], c["high_owner_not_running"]),
                         (0 if two["owner"] == one["owner"] else 1, 0))
        c = G.ownership_counts([one, two], {"elsewhere": {"run": True}})
        self.assertEqual((c["distinct_owner_not_running"], c["high_owner_not_running"]), (2, 1))

    def test_known_strict(self):
        k = {"start": np.array([100.0]), "end": np.array([110.0]), "lat": np.array([0.0]), "lon": np.array([0.0]),
             "patch": np.array([50.0]), "volcanic": np.array([False]), "ids": ["c:s"]}
        self.assertEqual(G.known_strict(100, 120, 0.5, 0.0, k), (False, True, ["c:s"]))     # covers 15 of 20
        self.assertEqual(G.known_strict(100, 140, 0.5, 0.0, k)[:2], (False, False))         # 15 of 40
        self.assertEqual(G.known_strict(100, 120, 1.0, 0.0, k)[:2], (False, False))         # 111 km > 100 km

    def test_chance_rates(self):
        e = ep(mjd("2010-01-01"), mjd("2010-01-10"), [10.0], [10.0], lag=3)
        e["record"] = [mjd("2008-01-01"), mjd("2012-01-01")]
        d = G.distinct_from([e], [[0]])[0]
        dur = d["hi"] - d["lo"]
        k = {"start": np.array([float(mjd("2009-01-01")), float(mjd("2011-06-01"))]),
             "end": np.array([float(mjd("2009-12-31")), float(mjd("2011-06-05"))]),
             "lat": np.array([10.0, 10.0]), "lon": np.array([10.0, 10.0]), "patch": np.array([0.0, 0.0]),
             "volcanic": np.array([False, False]), "ids": ["x:1", "x:2"]}
        c = G.chance_rates(d, empty_refs(known=k), np.random.default_rng(1), draws=20000)
        span = d["record"][1] - dur - d["record"][0]
        # list draws only inside the list's validity period (2009-01-01 - 30 d to 2011-06-05 + 30 d)
        self.assertEqual(c["list_window"], [[int(k["start"][0]) - 30, int(k["end"][1]) + 30 - int(math.ceil(dur))]])
        expect = sum(k["end"][i] - k["start"][i] + 2 * G.KNOWN_TOL_DAYS + dur for i in (0, 1)) / G.window_days(
            c["list_window"])
        self.assertAlmostEqual(c["p_std"], expect, delta=0.015)
        k1 = {x: v[:1] for x, v in k.items()}                         # the episode lies after a one-entry list
        k1["end"] = np.array([float(mjd("2009-06-30"))])
        self.assertEqual(G.chance_rates(d, empty_refs(known=k1), np.random.default_rng(1))["list_status"],
                         "outside list period")
        self.assertLess(c["p_strict"], c["p_std"])
        self.assertEqual(c["p_quake"], 0.0)
        q = {"mjd": np.array([float(mjd("2011-01-01"))]), "lat": np.array([10.0]), "lon": np.array([10.0]),
             "mag": np.array([7.0])}
        cq = G.chance_rates(d, empty_refs(quakes=q), np.random.default_rng(1), draws=20000)
        r = G.post_days(np.array([7.0]))[0]
        self.assertAlmostEqual(cq["p_quake"], (dur + r) / span, delta=0.015)
        steps2 = {"S0": np.array([mjd("2010-06-01")], dtype=np.int64)}
        cs = G.chance_rates(d, empty_refs(steps2=steps2), np.random.default_rng(1), draws=20000)
        self.assertAlmostEqual(cs["p_quake"], (dur + G.STEP_QUAKE_BEFORE_DAYS) / span, delta=0.015)
        d["record"] = [d["lo"], d["lo"] + dur]
        self.assertIsNone(G.chance_rates(d, empty_refs(), np.random.default_rng(1)))

    def test_census_v2_contrast_and_saturation(self):
        t = [mjd("2006-01-01") + 300 * i for i in range(10)]
        eps = [ep(x, x + 5, [10.0], [10.0], lag=g, stream="s") for x in t for g in (3, 7, 14)]
        groups = [[3 * i, 3 * i + 1, 3 * i + 2] for i in range(10)]
        k = {"start": np.array([float(x) for x in t[:6]]), "end": np.array([float(x + 5) for x in t[:6]]),
             "lat": np.full(6, 10.0), "lon": np.full(6, 10.0), "patch": np.zeros(6),
             "volcanic": np.zeros(6, bool), "ids": ["k:%d" % i for i in range(6)]}
        refs = empty_refs(known=k)
        d = G.annotate_v2(G.attribute(self.dist(eps, groups), refs), refs)
        c = G.census_v2(d, station_years=500.0)
        # the last four episodes lie after the list's validity period: list not testable, so unexplained
        self.assertEqual((c["high"], c["testable"], c["matched"], c["saturating"]), (10, 6, 6, 0))
        self.assertEqual(c["list_tests"]["outside list period"], 4)
        self.assertLess(c["expected"], 2.0)
        self.assertTrue(c["contrast_present"])
        self.assertEqual(c["U_high"], 4)
        self.assertEqual(sum(c["U_high_by_owner"].values()), 4)      # survivors per owner tile (null bound input)
        self.assertAlmostEqual(c["U_per_1000_sy"], 8.0)
        self.assertEqual(G.census_v2(d)["U_per_1000_sy"], None)
        line = G._v2_line(c)
        self.assertIn("by any label", line)
        self.assertIn("earthquake 0/", line)
        # one long list entry over the whole record: the standard match saturates, the strict match decides
        k2 = {"start": np.array([float(mjd("2004-01-01"))]), "end": np.array([float(mjd("2016-01-01"))]),
              "lat": np.array([10.0]), "lon": np.array([10.0]), "patch": np.array([0.0]),
              "volcanic": np.array([False]), "ids": ["long"]}
        refs2 = empty_refs(known=k2)
        d2 = G.annotate_v2(G.attribute(self.dist([ep(t[0], t[0] + 5, [10.0], [10.0], lag=g) for g in (3, 7, 14)],
                                                 [[0, 1, 2]]), refs2), refs2)
        self.assertEqual(d2[0]["list_test"], "saturating")
        c2 = G.census_v2(d2)
        self.assertEqual((c2["saturating"], c2["testable"], c2["contrast_present"]), (1, 0, False))
        self.assertEqual(d2[0]["cause_v2_raw"], "known_sse")      # the strict match labels it ...
        self.assertEqual(d2[0]["cause_v2"], "unexplained")        # ... but a saturating list explains nothing
        self.assertEqual(c2["U_high_all_labels"], 0)

    def test_labels_at_chance_do_not_explain(self):
        t0 = mjd("2010-06-01")
        rec = [mjd("2009-01-01"), mjd("2012-01-01")]
        many = {"S%d" % i: np.array([mjd("2009-%02d-01" % (1 + m)) for m in range(12)] +
                                    [mjd("2010-%02d-01" % (1 + m)) for m in range(12)] +
                                    [mjd("2011-%02d-01" % (1 + m)) for m in range(12)], dtype=np.int64)
                for i in range(2)}
        eps = [dict(ep(t0, t0 + 20, [10.0, 10.1], [10.0, 10.0], lag=g, stations=["S0", "S1"]), record=rec)
               for g in (3, 7, 14)]
        refs = empty_refs(steps1=many)
        d = G.annotate_v2(G.attribute(G.distinct_from(eps, [[0, 1, 2]]), refs), refs)[0]
        self.assertTrue(d["labels_v2"]["equipment"])
        self.assertGreater(d["chance"]["p_equip"], 0.3)
        self.assertIn("equipment", d["untestable_labels"])
        self.assertEqual((d["cause_v2_raw"], d["cause_v2"]), ("equipment", "unexplained"))
        one = {"S0": np.array([t0 + 3], dtype=np.int64)}            # one step at one of two stations: share 0.5
        refs1 = empty_refs(steps1=one)
        d1 = G.annotate_v2(G.attribute(G.distinct_from(eps, [[0, 1, 2]]), refs1), refs1)[0]
        self.assertEqual(d1["cause_v2"], "equipment")
        self.assertLess(d1["chance"]["p_equip"], 0.3)
        self.assertFalse(G.equipment_share(["S0", "S1", "S2"], one, t0, t0 + 20))   # 1 of 3
        c = G.census_v2([d])
        self.assertEqual((c["U_high"], c["U_high_all_labels"]), (1, 0))
        self.assertEqual(c["labels"]["equipment"]["untestable"], 1)

    def test_edge_chance_from_shifts(self):
        es = {str(y): (y > 0) for y in G.SHIFT_YEARS}
        e = dict(ep(1000, 1010, [10.0], [10.0], lag=3, edge_shift=es), record=[0, 4000])
        d = G.distinct_from([e], [[0]])[0]
        self.assertAlmostEqual(G.chance_rates(d, empty_refs(), np.random.default_rng(1))["p_edge"], 0.5)
        d["edge_shift"] = {str(y): None for y in G.SHIFT_YEARS}
        self.assertIsNone(G.chance_rates(d, empty_refs(), np.random.default_rng(1))["p_edge"])

    def test_list_coverage(self):
        lock = mjd("2019-01-01")
        dense = [mjd("2000-03-01") + 60 * i for i in range(110)]
        sparse = [mjd("2003-01-01") + 1000 * i for i in range(5)]
        k = {"start": np.array([float(x) for x in dense + sparse]),
             "end": np.array([float(x + 5) for x in dense + sparse]),
             "lat": np.array([0.0] * 110 + [30.0] * 5), "lon": np.zeros(115), "patch": np.zeros(115),
             "volcanic": np.zeros(115, bool), "ids": ["jp:%d" % i for i in range(110)] + ["bo:%d" % i for i in range(5)]}
        cov = G.list_coverage(k, lock)
        self.assertFalse(cov["jp"]["testable"])
        self.assertTrue(cov["bo"]["testable"])
        # over the list's own period (3916 start days): 3 x 106 inner days + 11 at each end
        self.assertAlmostEqual(cov["bo"]["coverage"], (3 * 106 + 2 * 11) / 3916, delta=0.0005)
        kept, _ = G.testable_lists(k, lock)
        self.assertEqual(kept["ids"], ["bo:%d" % i for i in range(5)])
        self.assertEqual(len(kept["start"]), 5)

    def test_quiet_tile(self):
        ext = [40.0, 50.0, 0.0, 10.0]
        none = (np.zeros(0), np.zeros(0))
        self.assertTrue(G.quiet_tile(ext, none, none))
        self.assertFalse(G.quiet_tile(ext, (np.array([51.0]), np.array([5.0])), none))       # 111 km
        self.assertTrue(G.quiet_tile(ext, (np.array([52.0]), np.array([5.0])), none))        # 222 km
        self.assertFalse(G.quiet_tile(ext, none, (np.array([45.0]), np.array([5.0]))))
        self.assertFalse(G.quiet_tile([60.0, 70.0, -180.0, 180.0], (np.array([71.0]), np.array([33.0])), none))

    def test_quake_control(self):
        q = {"mjd": np.array([1000.0, 2000.0, 3000.0]), "lat": np.array([0.0, 0.0, 40.0]),
             "lon": np.array([0.0, 0.0, 0.0]), "mag": np.array([6.6, 6.0, 7.0])}
        spans = (np.array(["A%d" % i for i in range(20)] + ["B"]), np.r_[np.zeros(20), 40.0], np.zeros(21),
                 np.zeros(21), np.full(21, 5000.0))
        t0 = G.owner_tile(0.0, 0.0)
        table = {t0: {"run": True}, G.owner_tile(40.0, 0.0): {"run": True}}
        ev = G.control_events(q, spans, table)
        self.assertEqual([e["mjd"] for e in ev], [1000.0])            # M 6.0 too small; M 7.0 has 1 station
        table[t0]["not_blind"] = ["x"]
        self.assertEqual(G.control_events(q, spans, table), [])
        e = ev[0]
        d = G.distinct_from([dict(ep(990, 1010, [0.5], [0.0], lag=g), record=[0, 10000]) for g in (3, 7, 14)],
                            [[0, 1, 2]])[0]
        dur = d["hi"] - d["lo"]
        d["chance"] = {"window": [[0, 10000 - int(math.ceil(dur))]]}
        c = G.quake_control([d], [e])
        self.assertEqual(c["hits"], 1)
        self.assertAlmostEqual(c["expected"], dur / (10001 - math.ceil(dur)), places=3)
        self.assertEqual(c["by_magnitude"]["6.5-7"]["hits"], 1)
        self.assertFalse(c["passes"])                                 # one event cannot pass max(3, 2 sd)
        far = dict(d, lat=[5.0])
        self.assertEqual(G.quake_control([far], [e])["hits"], 0)

    def test_footprint_window(self):
        e = dict(ep(5000, 5010, [10.0] * 4, [10.0] * 4, lag=3, stations=["A", "B", "C", "D"]), record=[1000, 9000])
        d = G.distinct_from([e], [[0]])[0]
        dur = int(math.ceil(d["hi"] - d["lo"]))
        self.assertEqual(G.footprint_window(d, None), [[1000, 9000 - dur]])
        spans = {"A": (2000, 8001), "B": (3000, 8001), "C": (4000, 6001), "D": (1000, 2501)}
        # max(3, half of 4) = 3 stations over the whole moved span: A, B, C from 4000 to 6000 - dur
        self.assertEqual(G.footprint_window(d, spans), [[4000, 6000 - dur]])
        spans["C"] = (4000, 4010)
        self.assertEqual(G.footprint_window(d, spans), [])
        self.assertIsNone(G.chance_rates(d, G.Refs({}, {}, empty_refs().quakes, empty_refs().known, spans=spans),
                                         np.random.default_rng(1)))
        win = [[0, 9], [20, 29]]
        x = G.draw_starts(win, np.random.default_rng(2), 4000)
        self.assertTrue((((x >= 0) & (x < 10)) | ((x >= 20) & (x < 30))).all())
        self.assertAlmostEqual(float((x < 10).mean()), 0.5, delta=0.03)
        self.assertAlmostEqual(G.window_cover(win, 25.0, 5.0), 5 / 20, places=6)
        self.assertEqual(G.clip_window(win, 5, 22), [[5, 9], [20, 22]])

    def test_p_any_and_cause(self):
        es = {str(y): (y in (1, 2)) for y in G.SHIFT_YEARS}               # edge chance 0.2 from 10 moves
        e = [dict(ep(5000, 5010, [10.0], [10.0], lag=g, edge=True, edge_shift=es), record=[1000, 9000])
             for g in (3, 7, 14)]
        refs = empty_refs()
        d = G.annotate_v2(G.attribute(G.distinct_from(e, [[0, 1, 2]]), refs), refs)[0]
        self.assertEqual(d["list_test"], "no list")
        self.assertAlmostEqual(d["p_any"], 0.2, places=6)
        self.assertEqual(d["cause_v2"], "edge_gap")
        es5 = {str(y): (None if y > 0 else False) for y in G.SHIFT_YEARS}  # fewer than 6 usable moves
        for x in e:
            x["edge_shift"] = es5
        d = G.annotate_v2(G.attribute(G.distinct_from(e, [[0, 1, 2]]), refs), refs)[0]
        self.assertIn("edge_gap", d["untestable_labels"])
        self.assertEqual(d["cause_v2"], "unexplained")
        self.assertEqual(d["p_any"], 0.0)

    def test_equipment_control(self):
        e = [dict(ep(5000, 5010, [10.0], [10.0], lag=g, stations=["A"]), record=[1000, 9000]) for g in (3, 7, 14)]
        d = G.distinct_from(e, [[0, 1, 2]])[0]
        d["chance"] = {"window": [[1000, 8000]]}
        t0 = G.owner_tile(10.0, 10.0)
        table = {t0: {"run": True}}
        ev = G.equipment_events({"A": np.array([5005]), "Z": np.array([5005])}, {"A": (10.0, 10.0)}, table)
        self.assertEqual([x["station"] for x in ev], ["A"])
        c = G.equipment_control([d], ev)
        self.assertEqual((c["steps_at_class_stations"], c["hits"]), (1, 1))
        self.assertTrue(c["passes"])                                  # one hit cannot fail max(3, 2 sd)
        many = [{"station": "A", "mjd": 5005.0, "tile": t0}] * 6
        self.assertFalse(G.equipment_control([d], many)["passes"])

    def test_confirmation_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.jsonl")
            self.assertIsNone(G.confirmation_result(path))
            log = lk.RunLog(path)
            log.append("invoked")
            self.assertIsNone(G.confirmation_result(path))
            log.append("result", verdict="contrast not confirmed", results_sha256="x")
            self.assertEqual(G.confirmation_result(path)["verdict"], "contrast not confirmed")

    def test_census_v2_settings_registered(self):
        c = G.census_v2_settings()
        for key in ("high_min_streams", "seed", "draws", "saturation_p", "list_cover_max", "contrast_min",
                    "quiet_min_expected", "control_min_mag", "confirmation", "list_valid_margin_days"):
            self.assertIn(key, c)
        self.assertNotIn("statistic", G.MOVED_SPAN_DESCRIPTION.get("status", ""))

    def test_noise_census(self):
        table = {"q": {"run": True, "quiet": True, "stations_counted": 30, "core_station_years": 1000.0},
                 "b": {"run": True, "quiet": False, "stations_counted": 40, "core_station_years": 3000.0},
                 "n": {"run": True, "quiet": True, "not_blind": ["x"], "stations_counted": 40,
                       "core_station_years": 3000.0}}
        x = ep(1000, 1010, [10.0], [10.0], lag=3)
        dist = []
        rows = [("q", "unexplained", 0.0)] * 6 + [("q", "equipment", 0.0)] + [("b", "unexplained", 0.5)] * 9 +             [("n", "unexplained", 0.0)] * 5
        for owner, cause, p in rows:
            d = G.distinct_from([dict(x, lag=g) for g in (3, 7, 14)], [[0, 1, 2]])[0]
            d["owner"], d["cause_v2"], d["chance"], d["p_any"] = owner, cause, {"window": [[0, 10]]}, p
            dist.append(d)
        n = G.noise_census(dist, table, rate_ref=1.0)["0"]
        self.assertEqual((n["quiet"]["U_high"], n["blind"]["U_high"], n["quiet"]["tiles"]), (6, 9, 1))  # n left out
        self.assertAlmostEqual(n["quiet"]["rate_per_1000_core_sy"], 6.0)
        # exposure: quiet 1000 x 1, blind 3000 x 0.5 -> blind share 0.6 of 15
        self.assertAlmostEqual(n["blind_expected"], 9.0)
        self.assertFalse(n["statement"])                              # 1000 quiet core SY < 5 / 1.0 per 1000
        self.assertEqual(n["reading"], "described; quiet basis below the minimum")
        self.assertNotIn("verdict", n)
        self.assertEqual((n["quiet"]["U_high_no_quake"], n["blind"]["U_high_no_quake"]), (6, 9))
        n = G.noise_census(dist, table, rate_ref=5.0)["0"]
        self.assertTrue(n["statement"])
        self.assertEqual(n["reading"], "described; blind at or below the exposure expectation")
        self.assertAlmostEqual(n["p_holm"], 1.0, places=6)
        self.assertEqual(G._holm({"a": 0.01, "b": 0.04}), {"a": 0.02, "b": 0.04})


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

    def test_confirm_refuses_without_preregistration(self):
        with tempfile.TemporaryDirectory() as d:
            log = lk.RunLog(os.path.join(d, "r.jsonl"))
            with mock.patch.object(G, "PREREG_MD", "prereg/not_there.md"):
                with self.assertRaises(lk.GateError):
                    G._confirm(log)

    def test_confirm_verdict(self):
        self.assertEqual(G.confirm_verdict({"testable": 4, "contrast_present": True}), "not testable")
        self.assertEqual(G.confirm_verdict({"testable": 20, "contrast_present": True}), "contrast confirmed")
        self.assertEqual(G.confirm_verdict({"testable": 20, "contrast_present": False}), "contrast not confirmed")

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


def ndk_block(date, time="01:29:39.6", lat=-28.61, lon=-177.64, clat=-29.25, clon=-176.96, cdepth=47.8, expo=26,
              mant=1.0, p1=(202, 30, 93), p2=(18, 60, 88)):
    l1 = "PDE  %s %s %6.2f %7.2f %5.1f 6.2 0.0 SOME REGION\n" % (date, time, lat, lon, 30.0)
    l2 = "C%s A         B:  0    0   0 S:  0    0   0 M: 12   30 135 CMT: 1 BOXHD:  9.4\n" % date.replace("/", "")
    l3 = "CENTROID:     13.8 0.2 %6.2f 0.02 %7.2f 0.01 %5.1f  0.6 FREE O-00000000000000\n" % (clat, clon, cdepth)
    l4 = "%2d  7.680 0.090  0.090 0.060 -7.770 0.070  1.390 0.160  4.520 0.160 -3.260 0.060\n" % expo
    l5 = "V10   8.940 75 283   1.260  2  19 -10.190 15 110 %7.3f %3d %2d %4d %3d %2d %4d\n" % ((mant,) + tuple(p1)
                                                                                         + tuple(p2))
    return l1 + l2 + l3 + l4 + l5


def gcmt_row(t, lat=0.0, lon=0.0, mw=7.0, depth=15.0, p1=(0.0, 90.0, 0.0), p2=(90.0, 90.0, 180.0), gid="g"):
    return {"id": gid, "mjd": t, "lat": lat, "lon": lon, "clat": lat, "clon": lon, "cdepth_km": depth,
            "m0": 10.0 ** (1.5 * mw + 9.1), "mw": mw, "plane1": p1, "plane2": p2}


class TestControlDisplacement(unittest.TestCase):
    def write_ndk(self, text):
        f = tempfile.NamedTemporaryFile("w", suffix=".ndk", delete=False, encoding="ascii")
        f.write(text)
        f.close()
        self.addCleanup(os.remove, f.name)
        return f.name

    def test_gcmt_reader_stops_at_the_lock(self):
        # the 2019 block is truncated and malformed: it would raise if it were parsed
        text = (ndk_block("2018/06/01", mant=2.0, expo=26) + ndk_block("2018/12/31", time="23:59:59.0")
                + "PDE  2019/01/01 00:00:01.0 garbage\nnot a block\n" + ndk_block("2017/01/01"))
        rows = G.read_gcmt_centroids(self.write_ndk(text))
        self.assertEqual(len(rows), 2)
        r = rows[0]
        self.assertAlmostEqual(r["m0"], 2.0e26 * 1e-7)
        self.assertAlmostEqual(r["mw"], (math.log10(2.0e19) - 9.1) / 1.5)
        self.assertEqual((r["clat"], r["clon"], r["cdepth_km"]), (-29.25, -176.96, 47.8))
        self.assertEqual((r["lat"], r["lon"]), (-28.61, -177.64))
        self.assertEqual((r["plane1"], r["plane2"]), ((202.0, 30.0, 93.0), (18.0, 60.0, 88.0)))
        self.assertAlmostEqual(r["mjd"], mjd("2018-06-01") + (3600 + 29 * 60 + 39.6) / 86400.0)
        self.assertLess(max(x["mjd"] for x in rows), lock.LOCK_MJD)
        # an earlier caller limit drops later solutions
        self.assertEqual(len(G.read_gcmt_centroids(self.write_ndk(text), mjd("2018-12-01"))), 1)
        with self.assertRaises(lk.GateError):
            G.read_gcmt_centroids(self.write_ndk(text), lock.LOCK_MJD + 1)
        with self.assertRaises(ValueError):                               # out of order before the lock
            G.read_gcmt_centroids(self.write_ndk(ndk_block("2018/06/01") + ndk_block("2017/06/01")))

    def test_match_rule(self):
        t = 1000.0
        e = {"mjd": t, "lat": 0.0, "lon": 0.0, "mag": 7.0}
        s = 1.0 / 86400.0
        cases = [([gcmt_row(t + 59 * s)], True), ([gcmt_row(t + 61 * s)], False),
                 ([gcmt_row(t, lat=1.0)], False),                          # 111 km
                 ([gcmt_row(t, lat=0.8)], True),                           # 89 km
                 ([gcmt_row(t, mw=7.8)], False), ([gcmt_row(t, mw=6.35)], True), ([], False)]
        for gc, ok in cases:
            self.assertEqual(G.match_gcmt([e], gc)[0] is not None, ok, gc)
        best = G.match_gcmt([e], [gcmt_row(t + 30 * s, gid="a"), gcmt_row(t - 5 * s, gid="b")])[0]
        self.assertEqual(best["id"], "b")

    def test_fault_size_and_moment(self):
        length, width = G.fault_size_m(7.0)
        self.assertAlmostEqual(length / 1e3, 10 ** (-2.44 + 0.59 * 7), places=6)
        self.assertAlmostEqual(width / 1e3, 10 ** (-1.01 + 0.32 * 7), places=6)
        g = gcmt_row(0.0, mw=7.0, depth=2.0, p1=(30.0, 20.0, 90.0))
        f = G.control_fault(g, g["plane1"])
        self.assertAlmostEqual(f.moment / g["m0"], 1.0, places=9)
        top = f.depth - 0.5 * f.width * math.sin(math.radians(f.dip))
        self.assertAlmostEqual(top, G.DISP_MIN_TOP_M, places=3)          # shallow centroid lowered
        deep = G.control_fault(dict(g, cdepth_km=40.0), g["plane1"])
        self.assertAlmostEqual(deep.depth, 40e3)

    def test_far_field_decay_and_symmetry(self):
        g = gcmt_row(0.0, mw=6.0, depth=10.0, p1=(0.0, 90.0, 0.0))       # vertical strike-slip, strike north
        f = G.control_fault(g, g["plane1"])
        km = 1.0 / 111.195
        # far field (r >> L ~ 13 km): horizontal displacement falls as 1 / r^2 along a fixed azimuth
        d1 = G.kth_horizontal_mm(f, [100 * km * 0.6], [100 * km * 0.8], k=1)
        d2 = G.kth_horizontal_mm(f, [200 * km * 0.6], [200 * km * 0.8], k=1)
        self.assertAlmostEqual(d1 / d2, 4.0, delta=0.25)
        # and is close to the point-source scale M0 / (4 pi mu r^2) times an angular factor of order one
        scale = g["m0"] / (4 * math.pi * G.RIGIDITY_PA * (100e3) ** 2) * 1e3
        self.assertTrue(0.1 * scale < d1 < 3.0 * scale, (d1, scale))
        # point symmetry of a vertical strike-slip fault about its centre (equator: no projection asymmetry)
        a = G.kth_horizontal_mm(f, [0.3], [0.2], k=1)
        b = G.kth_horizontal_mm(f, [-0.3], [-0.2], k=1)
        self.assertAlmostEqual(a / b, 1.0, places=4)
        # mirror symmetry across the vertical fault plane
        c = G.kth_horizontal_mm(f, [0.3], [-0.2], k=1)
        self.assertAlmostEqual(a / c, 1.0, places=3)
        # the two nodal planes of a point-like source agree in the far field
        f2 = G.control_fault(g, (90.0, 90.0, 180.0))
        d1b = G.kth_horizontal_mm(f2, [100 * km * 0.6], [100 * km * 0.8], k=1)
        self.assertAlmostEqual(d1 / d1b, 1.0, delta=0.1)

    def test_kth_station(self):
        g = gcmt_row(0.0, mw=6.5, depth=10.0, p1=(0.0, 90.0, 0.0))
        f = G.control_fault(g, g["plane1"])
        lat, lon = np.array([0.1, 0.3, 0.6, 1.0, 2.0]), np.array([0.1, 0.3, 0.6, 1.0, 2.0])
        each = [G.kth_horizontal_mm(f, [a], [b], k=1) for a, b in zip(lat, lon)]
        self.assertAlmostEqual(G.kth_horizontal_mm(f, lat, lon, k=3), sorted(each)[-3])
        self.assertIsNone(G.kth_horizontal_mm(f, lat[:2], lon[:2], k=3))

    def test_stratum(self):
        cases = [(0.0, "<2"), (1.99, "<2"), (2.0, "2-5"), (4.99, "2-5"), (5.0, "5-20"), (19.9, "5-20"),
                 (20.0, ">=20"), (5000.0, ">=20"), (None, G.DISP_FALLBACK)]
        for d, s in cases:
            self.assertEqual(G.displacement_stratum(d), s)
        self.assertEqual(G.displacement_strata(), ["<2", "2-5", "5-20", ">=20", G.DISP_FALLBACK])

    def test_control_displacement_and_fallback(self):
        t = 1000.0
        events = [{"mjd": t, "lat": 0.0, "lon": 0.0, "mag": 7.0, "radius_km": 500.0, "stations": 4, "tile": "x"},
                  {"mjd": 2000.0, "lat": 0.0, "lon": 0.0, "mag": 7.0, "radius_km": 500.0, "stations": 4, "tile": "x"}]
        # station N0 is closest but has no data at t; N4 is outside r(M)
        names = np.array(["N0", "N1", "N2", "N3", "N4"])
        lat = np.array([0.05, 0.5, 1.0, 2.0, 6.0])
        lon = np.zeros(5)
        first = np.array([1500, 0, 0, 0, 0])
        end = np.full(5, 5000)
        spans = (names, lat, lon, first, end)
        g = gcmt_row(t, mw=7.0, depth=15.0, p1=(0.0, 90.0, 0.0), p2=(90.0, 90.0, 180.0))
        out = G.control_displacement(events, spans, [g])
        self.assertEqual(out[0]["gcmt"], "g")
        base, _ = G.lb.base_plane(g["plane1"], g["plane2"])
        f = G.control_fault(g, base)
        self.assertAlmostEqual(out[0]["d_k_mm"], G.kth_horizontal_mm(f, lat[1:4], lon[1:4], k=3))
        self.assertEqual(out[0]["stratum"], G.displacement_stratum(out[0]["d_k_mm"]))
        self.assertIsNone(out[1]["gcmt"])                                  # no solution near 2000: fallback
        self.assertEqual(out[1]["stratum"], G.DISP_FALLBACK)
        self.assertNotIn("stratum", events[0])                             # inputs not modified
        # the control reads recall per stratum; events without the field are in the fallback stratum
        d = G.distinct_from([dict(ep(990, 1010, [0.5], [0.0], lag=lag), record=[0, 10000]) for lag in (3, 7, 14)],
                            [[0, 1, 2]])[0]
        d["chance"] = {"window": [[0, 9000]]}
        c = G.quake_control([d], out)
        bd = c["by_displacement"]
        self.assertEqual(list(bd), G.displacement_strata())
        self.assertEqual(bd[out[0]["stratum"]]["hits"], 1)
        self.assertEqual(bd[G.DISP_FALLBACK]["events"], 1)
        self.assertEqual(sum(v["events"] for v in bd.values()), 2)
        self.assertFalse(any(v["above_chance"] for v in bd.values()))
        plain = G.quake_control([d], [dict(e) for e in events])
        self.assertEqual(plain["by_displacement"][G.DISP_FALLBACK]["events"], 2)

    def test_registered(self):
        self.assertEqual(G.registered_files()["gcmt_ndk"], G.GCMT_NDK)
        c = G.census_v2_settings()
        for key in ("quake_control_displacement", "disp_k", "disp_edges_mm", "gcmt_max_dt_s", "gcmt_max_km",
                    "gcmt_max_dmag", "fault_length_wc94", "fault_width_wc94", "quake_control_decluster",
                    "decluster", "quake_control_reading", "ownership_report"):
            self.assertIn(key, c)
        self.assertEqual(c["disp_k"], 3)
        self.assertEqual((G.WC94_LENGTH, G.WC94_WIDTH), ((-2.44, 0.59), (-1.01, 0.32)))
        json.dumps(c)

    def test_decluster(self):
        km = 1.0 / 111.195

        def q(rows):
            a = np.array(rows, dtype=float)
            return {"mjd": a[:, 0], "lat": a[:, 1], "lon": a[:, 2], "mag": a[:, 3]}

        t = 5000.0
        d7, t7 = (float(x) for x in G.lb.gk74_windows(7.0))
        cases = [
            ([(t, 0, 0, 6.5), (t - 100, 30 * km, 0, 7.0)], "aftershock"),
            ([(t, 0, 0, 6.5), (t - t7 + 1, 30 * km, 0, 7.0)], "aftershock"),
            ([(t, 0, 0, 6.5), (t - t7 - 1, 30 * km, 0, 7.0)], None),              # outside the time window
            ([(t, 0, 0, 6.5), (t - 100, (d7 + 2) * km, 0, 7.0)], None),            # outside the distance window
            ([(t, 0, 0, 6.5), (t + 300, 30 * km, 0, 7.0)], "foreshock"),           # window before the larger event
            ([(t, 0, 0, 6.8), (t - 10, 30 * km, 0, 6.6)], None),                   # the other event is smaller
            ([(t, 0, 0, 6.6), (t - 10, 30 * km, 0, 6.6)], "aftershock"),           # equal and earlier
            ([(t, 0, 0, 6.6), (t + 10, 30 * km, 0, 6.6)], None),                   # equal and later
            ([(t, 0, 0, 6.5), (t - 10, 30 * km, 0, 6.4)], None),                   # below the control magnitude
        ]
        for rows, rel in cases:
            c = G.control_dependence(q(rows)).get(0)
            self.assertEqual(c["relation"] if c else None, rel, rows)
        # a dependent event does not make others dependent; the nearest independent dominant event is named
        c = G.control_dependence(q([(t, 0, 0, 6.5), (t - 300, 0, 0, 7.5), (t - 20, 0, 0, 7.0)]))
        self.assertEqual(sorted(c), [0, 2])
        self.assertEqual(c[0]["mag"], 7.5)
        # 6.8 depends on 7.0 (60 km); 6.6 lies 60 km from 6.8 but 120 km from 7.0 and stays independent
        c = G.control_dependence(q([(t, 120 * km, 0, 6.6), (t - 50, 60 * km, 0, 6.8), (t - 100, 0, 0, 7.0)]))
        self.assertEqual(sorted(c), [1])
        # same result as the Line B rule on the full list
        rows = q([(t, 0, 0, 6.5), (t - 100, 30 * km, 0, 7.0), (t + 5, 5, 5, 6.9), (t + 6, 5.1, 5, 6.7)])
        ref = G.lb.decluster_gk74([G._Row(i, rows) for i in range(4)])
        self.assertEqual(set(G.control_dependence(rows)), ref)

    def test_control_drops_dependent_events_and_reads_strata(self):
        quakes = {"mjd": np.array([1000.0, 1010.0]), "lat": np.array([0.0, 0.2]), "lon": np.array([0.0, 0.0]),
                  "mag": np.array([7.0, 6.6])}
        spans = (np.array(["A%d" % i for i in range(20)]), np.zeros(20), np.zeros(20), np.zeros(20), np.full(20, 5000.0))
        table = {G.owner_tile(0.0, 0.0): {"run": True}, G.owner_tile(0.2, 0.0): {"run": True}}
        ev = G.control_events(quakes, spans, table)
        self.assertEqual([e["cluster"] is None for e in ev], [True, False])
        self.assertEqual(ev[1]["cluster"]["relation"], "aftershock")
        d = G.distinct_from([dict(ep(990, 1020, [0.1], [0.0], lag=lag), record=[0, 10000]) for lag in (3, 7, 14)],
                            [[0, 1, 2]])[0]
        d["chance"] = {"window": [[0, 9000]]}
        c = G.quake_control([d], ev)
        self.assertEqual((c["events"], c["hits"], c["dependent_removed"], c["dependent_hits"]), (1, 1, 1, 1))
        self.assertEqual(c["dependent_by_relation"], {"aftershock": 1})
        self.assertEqual([r["stratum"] for r in c["recall_by_displacement"]], G.displacement_strata()[:-1])
        self.assertEqual(c["recall_by_displacement"][0]["d3_range_mm"], [0.0, 2.0])
        self.assertEqual(c["recall_by_displacement"][-1]["d3_range_mm"], [20.0, None])
        self.assertEqual(c["reading"]["verdict"], "chain faulty")             # no event in the top stratum

    def test_reading(self):
        s = G.displacement_strata()

        def bd(above):
            return {k: {"above_chance": k in above} for k in s}

        self.assertEqual(G.control_reading(bd({">=20"}))["verdict"], "chain keeps large steps")
        self.assertEqual(G.control_reading(bd({">=20", "5-20"}))["verdict"], "chain keeps large steps")
        self.assertEqual(G.control_reading(bd(set()))["verdict"], "chain faulty")
        self.assertEqual(G.control_reading(bd({"<2", ">=20"}))["verdict"], "chance level invalid")
        self.assertIn("slow transients", G.control_reading(bd({">=20"}))["consequence"])

    def test_recall_by_displacement(self):
        rows = [{"stratum": ">=20", "d_k_mm": 30.0, "hit": True, "p": 0.2},
                {"stratum": ">=20", "d_k_mm": 50.0, "hit": False, "p": 0.2},
                {"stratum": "<2", "d_k_mm": 1.0, "hit": False, "p": 0.1}]
        r = {x["stratum"]: x for x in G.recall_by_displacement(rows)}
        self.assertEqual((r[">=20"]["events"], r[">=20"]["hits"], r[">=20"]["recall"]), (2, 1, 0.5))
        self.assertAlmostEqual(r[">=20"]["excess_recall"], 0.3)
        self.assertEqual(r[">=20"]["d3_median_mm"], 40.0)
        self.assertIsNone(r["2-5"]["recall"])


if __name__ == "__main__":
    unittest.main()


class TestOwnershipRescue(unittest.TestCase):
    def setUp(self):
        self.tid = G.owner_tile(10.0, 10.0)
        self.core = G.tiles()[self.tid]["core"]
        self.other = G.owner_tile(10.0, 20.0)
        assert self.other != self.tid

    def test_centroid_in_core_is_owned_in_both_modes(self):
        self.assertTrue(G.owns(self.tid, self.core, [10.0], [10.0], 10.0, 10.0))
        self.assertTrue(G.owns(self.tid, self.core, [10.0], [10.0], 10.0, 10.0, {}))

    def test_region_mode_drops_foreign_centroid(self):
        self.assertFalse(G.owns(self.tid, self.core, [10.0], [20.0], 10.0, 20.0))

    def test_owner_not_running_keeps(self):
        self.assertTrue(G.owns(self.tid, self.core, [10.0], [20.0], 10.0, 20.0, {}))

    def test_owner_seeing_all_sites_drops_and_missing_site_keeps(self):
        ext = G.tiles()[self.other]["ext"]
        exts = {self.other: ext}
        self.assertFalse(G.owns(self.tid, self.core, [10.0, 10.5], [20.0, 20.5], 10.2, 20.2, exts))
        far = ext[2] - 3.0                                  # west of the owner's extended box
        self.assertTrue(G.owns(self.tid, self.core, [10.0, 10.0], [20.0, far], 10.0, 20.0, exts))


class TestSurvivorsByTile(unittest.TestCase):
    def test_every_run_tile_written_with_zeros_and_lost_owners_counted(self):
        def d(owner, n, cause):
            return {"owner": owner, "n_streams": n, "lags_by_tile": {owner: [7]}, "cause_v2": cause}
        dist = [d("a", 9, "unexplained"), d("a", 9, "earthquake"), d("a", 3, "unexplained"),
                d("c", 9, "unexplained")]
        out, lost = G.survivors_by_tile(dist, ["a", "b"])
        self.assertEqual(out, {"a": 1, "b": 0})              # zero written for b
        self.assertEqual(lost, 1)                            # owner c does not run
