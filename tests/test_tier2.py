"""Tests for the Line A tier-2 tuning diagnostic (faultline.tier2, scripts/lineA_tier2.py), on synthetic data."""
import csv
import datetime as dt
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
from faultline import network_stage as ns  # noqa: E402
from faultline import tier2 as t2  # noqa: E402
from faultline.io_ngl import date_to_mjd, mjd_to_date  # noqa: E402

SCRIPTS = os.path.abspath(os.path.join(ROOT, "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)


def token():
    return lk.GateToken("test", {}, {})


def mjd(s):
    return date_to_mjd(dt.date.fromisoformat(s))


def lattice(n_lat, n_lon, spacing_km=20.0, lat0=40.0, lon0=-110.0):
    dlat = spacing_km / 111.19
    dlon = spacing_km / (111.19 * math.cos(math.radians(lat0)))
    lat, lon = np.meshgrid(lat0 + dlat * np.arange(n_lat), lon0 + dlon * np.arange(n_lon), indexing="ij")
    return lat.ravel(), lon.ravel()


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


class TestRules(unittest.TestCase):
    def test_k_rule_and_depths(self):
        self.assertEqual(t2.k_rule(4398.3), 44)
        self.assertEqual(t2.k_rule(11822.8), 118)
        self.assertEqual(t2.k_rule(903.5), 10)
        self.assertEqual(t2.k_rule(50.0), 10)
        self.assertEqual(t2.k_rule(6317.3), 63)
        self.assertEqual(t2.k_values(44), (22, 44, 88))
        self.assertEqual(t2.k_values(63), (32, 63, 126))
        self.assertEqual(t2.k_values(1), (1, 1, 2))

    def test_station_years_from_the_quality_table(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "q.csv")
            rows = [  # station, lat, lon, pre_first, pre_last, pre_days
                ("A", 45.0, -125.0, "2010-01-01", "2018-12-31", 2000),   # span 9 years, 8 of them before 2018
                ("B", 45.0, -125.0, "2016-01-01", "2017-06-30", 500),    # span below 3 years: not counted
                ("C", 30.0, -125.0, "2000-01-01", "2010-01-01", 3000),   # outside the box
                ("D", 45.0, -124.0, "2018-03-01", "2018-12-31", 300),    # no data before 2018: not read
                ("E", 45.0, -124.0, "", "", 0),
            ]
            write_csv(p, ["station", "lat", "lon", "pre_first", "pre_last", "pre_days"], rows)
            names, lat, lon, first, end, years = t2.read_station_spans(p)
            self.assertEqual(names.tolist(), ["A", "B", "C"])
            self.assertEqual(end[0], t2.CUTOFF_MJD)
            share = (t2.CUTOFF_MJD - mjd("2010-01-01")) / (mjd("2018-12-31") + 1 - mjd("2010-01-01"))
            self.assertAlmostEqual(years[0], 2000 * share / 365.25)
            n, sy, k = t2.region_k(lat, lon, first, end, years, t2.REGIONS["cascadia"])
            self.assertEqual(n, 1)
            self.assertAlmostEqual(sy, years[0])
            self.assertEqual(k, 10)

    def test_distance_to_box(self):
        box = (40.0, 41.0, -110.0, -109.0)
        d = t2.km_to_box([40.5, 42.0, 40.5, 40.5], [-109.5, -109.5, -111.0, -108.0], box)
        self.assertEqual(d[0], 0.0)
        self.assertAlmostEqual(d[1], 111.19, delta=1.0)
        self.assertAlmostEqual(d[2], ns.great_circle_km(40.5, -111.0, 40.5, -110.0), delta=1.0)
        self.assertAlmostEqual(d[3], ns.great_circle_km(40.5, -108.0, 40.5, -109.0), delta=1.0)
        names = np.array(["a", "b", "c"])
        self.assertEqual(t2.region_stations(names, np.array([40.5, 70.0, 45.0]), np.array([-109.5, -109.5, -100.0]),
                                            box), ["a", "c"])

    def test_steps_before_the_cutoff_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "steps.txt")
            with open(p, "w") as f:
                f.write("AAAA  10JAN05  1  Antenna_Type_Changed\n")
                f.write("AAAA  09MAR01  1  Receiver\n")
                f.write("AAAA  11FEB02  2   100.0  20.0  6.1 us1\n")
                f.write("AAAA  18JAN01  1  after the cutoff\n")
                f.write("BBBB  19JUN01  2   100.0  20.0  6.1 us2\n")
                f.write("short line\n")
            s1, s2 = t2.read_steps(p)
            self.assertEqual(s1["AAAA"].tolist(), [mjd("2009-03-01"), mjd("2010-01-05")])
            self.assertEqual(s2["AAAA"].tolist(), [mjd("2011-02-02")])
            self.assertNotIn("BBBB", s2)

    def test_catalogue(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.csv")
            head = list(t2.CATALOGUE_COLUMNS)
            write_csv(p, head, [("e1", "2010-01-01", "2010-01-20", "45", "-124", "0", "sse", "yes", "x"),
                                ("e2", "2018-02-01", "garbage", "", "", "", "", "", ""),
                                ("e3", "2011-01-01", "2011-01-02", "45", "-124", "0", "sse", "no", "WEAK(peak) y")])
            rows = t2.read_catalogue(p)
            self.assertEqual([r["id"] for r in rows], ["e1", "e3"])
            self.assertEqual([r["weak"] for r in rows], [False, True])
            self.assertEqual(rows[0]["end_mjd"] - rows[0]["start_mjd"], 19)
            write_csv(p, head, [("e1", "2010-01-20", "2010-01-01", "45", "-124", "0", "sse", "yes", "x")])
            with self.assertRaises(ValueError):
                t2.read_catalogue(p)
            write_csv(p, head, [("e1", "2010-01-01", "2010-01-02", "45", "-124", "0", "sse", "maybe", "x")])
            with self.assertRaises(ValueError):
                t2.read_catalogue(p)
            write_csv(p, head[:-1], [("e1", "2010-01-01", "2010-01-02", "45", "-124", "0", "sse", "yes")])
            with self.assertRaises(ValueError):
                t2.read_catalogue(p)

    def test_whole_year_shifts(self):
        e = [{"id": "a", "start_mjd": mjd("2012-02-29"), "end_mjd": mjd("2012-03-10")}]
        s = t2.shift_catalogue(e, 1)[0]
        self.assertEqual(mjd_to_date(s["start_mjd"]).isoformat(), "2013-02-28")
        self.assertEqual(mjd_to_date(s["end_mjd"]).isoformat(), "2013-03-10")
        self.assertEqual(mjd_to_date(t2.shift_catalogue(e, -4)[0]["start_mjd"]).isoformat(), "2008-02-29")
        self.assertEqual(e[0]["start_mjd"], mjd("2012-02-29"))


class TestTopK(unittest.TestCase):
    """Top-k selection on a hand-made detection table: isolated neighbourhoods, one event per cluster."""

    def setUp(self):
        n_sites = 40
        self.members = np.full((n_sites, 2), -1, dtype=np.int64)
        self.members[:, 0] = np.arange(n_sites)                  # every site its own neighbourhood
        self.grid = np.arange(50000, 50000 + 2000, dtype=np.int64)
        site, t, value = [], [], []
        rng = np.random.default_rng(3)
        self.peaks = {}
        for s in range(n_sites):                                 # one cluster of detections per site
            peak = 20.0 + 3.0 * s + rng.random()
            self.peaks[s] = peak
            for j in range(5):
                site.append(s)
                t.append(100 + 40 * s + j)
                value.append(peak - 2.0 * j)
        self.table = {"site": np.array(site, np.int32), "t": np.array(t, np.int32),
                      "value": np.array(value, np.float32), "full": np.array(value, np.float32),
                      "n": np.full(len(site), 5, np.uint8), "floor": 12.0, "stat": "C1H", "neighbourhood": "local"}

    def test_highest_ladder_value_with_k_events(self):
        se = t2.StreamEvents(self.table, self.members, self.grid, 7)
        for k in (1, 5, 17, 40):
            u, found, flagged, ev = se.top(k)
            self.assertEqual((found, flagged), (k, False))
            self.assertGreaterEqual(se.count(u), k)
            ladder = t2.fine_ladder(12.0, float(se.value.max()))
            higher = ladder[ladder > u * (1 + 1e-9)]
            # counts are monotone here, so the two-stage search finds the highest value of the ladder
            self.assertTrue(all(se.count(x) < k for x in higher))
            want = sorted(self.peaks, key=lambda s: -self.peaks[s])[:k]
            self.assertEqual([e["peak_site"] for e in ev], want)
            self.assertEqual([e["rank"] for e in ev], list(range(1, k + 1)))
            for e in ev:
                self.assertAlmostEqual(e["peak_value"], np.float32(self.peaks[e["peak_site"]]), places=4)
                self.assertEqual(e["span"], (e["first_mjd"] - 10.5, e["last_mjd"] + 10.5))
                self.assertEqual(e["footprint"].tolist(), [e["peak_site"]])

    def test_two_stage_search_when_counts_are_not_monotone(self):
        se = t2.StreamEvents(self.table, self.members, self.grid, 7)
        ladder = t2.fine_ladder(12.0, float(se.value.max()))
        self.assertGreater(len(ladder), 40)
        j_of = {float(x): j for j, x in enumerate(ladder)}
        counts = {j: 0 for j in range(len(ladder))}
        counts.update({j: 5 for j in range(0, 17)})            # coarse 16 and below: 5 events
        counts[20] = 5                                         # a fine value above coarse 16 qualifies
        counts[30] = 2                                         # fine value with too few
        counts[37] = 5                                         # above coarse 32 (2 events): not searched
        counts[32] = 2
        with mock.patch.object(se, "count", lambda u: counts[j_of[float(u)]]):
            u, flagged = se.threshold_for(5)
        self.assertEqual((j_of[u], flagged), (20, False))
        counts[20] = 0
        with mock.patch.object(se, "count", lambda u: counts[j_of[float(u)]]):
            self.assertEqual(j_of[se.threshold_for(5)[0]], 16)

    def test_too_few_events_above_the_floor(self):
        se = t2.StreamEvents(self.table, self.members, self.grid, 7)
        u, found, flagged, ev = se.top(50)
        self.assertEqual((u, found, flagged), (12.0, 40, True))
        empty = dict(self.table, **{k: self.table[k][:0] for k in ("site", "t", "value", "full", "n")})
        u, found, flagged, ev = t2.StreamEvents(empty, self.members, self.grid, 7).top(3)
        self.assertEqual((found, flagged, ev), (0, True, []))

    def test_linking_within_the_lag(self):
        # two clusters at one site 5 grid days apart are one event at lag 7 and two at lag 3
        tab = dict(self.table)
        tab.update(site=np.array([0, 0], np.int32), t=np.array([10, 15], np.int32),
                   value=np.array([30.0, 25.0], np.float32))
        self.assertEqual(t2.StreamEvents(tab, self.members, self.grid, 7).count(12.0), 1)
        self.assertEqual(t2.StreamEvents(tab, self.members, self.grid, 3).count(12.0), 2)


class TestRevisionOptions(unittest.TestCase):
    """Fragment merging, the minimum footprint and the per-shift baseline (decision D024)."""

    def setUp(self):
        self.lat, self.lon = lattice(1, 8, spacing_km=40.0)      # sites 40 km apart along a line
        n_sites = len(self.lat)
        self.members = np.full((n_sites, 1), -1, dtype=np.int64)
        self.members[:, 0] = np.arange(n_sites)                  # every site its own neighbourhood
        self.grid = np.arange(50000, 52000, dtype=np.int64)

    def table(self, rows):
        site, t, value = (np.array(x) for x in zip(*rows))
        return {"site": site.astype(np.int32), "t": t.astype(np.int32), "value": value.astype(np.float32),
                "full": value.astype(np.float32), "n": np.full(len(site), 5, np.uint8), "floor": 12.0,
                "stat": "C1H", "neighbourhood": "local"}

    def stream(self, rows, **options):
        return t2.StreamEvents(self.table(rows), self.members, self.grid, 7, self.lat, self.lon, options)

    def test_defaults_are_the_t018_rules(self):
        self.assertEqual(t2.check_options(None), t2.OPTION_DEFAULTS)
        self.assertNotIn("options", t2.settings())
        self.assertEqual(t2.settings(), t2.settings({"min_footprint": 1}))
        self.assertEqual(t2.settings({"merge_km": 100})["options"]["merge_km"], 100.0)
        for bad in ({"merge": 1}, {"merge_km": -1}, {"min_footprint": 0}):
            with self.assertRaises(ValueError):
                t2.check_options(bad)
        rows = [(0, 100, 30.0), (1, 110, 25.0), (5, 400, 20.0)]
        plain = t2.StreamEvents(self.table(rows), self.members, self.grid, 7)
        same = self.stream(rows)
        self.assertEqual(plain.count(12.0), 3)
        self.assertEqual(same.count(12.0), 3)
        self.assertNotIn("n_fragments", same.events(12.0)[0])
        with self.assertRaises(ValueError):
            t2.StreamEvents(self.table(rows), self.members, self.grid, 7, options={"merge_km": 100})

    def test_threshold_scan(self):
        # a count that is not monotone in u: the coarse search stops at the first coarse value with k
        # events from the top and searches only the 15 values above it; the fine scan finds the highest
        ladder = t2.fine_ladder(12.0, 12.0 * 1.01 ** 40)
        rows = [(0, 100, float(ladder[-1]))]
        for scan, want in (("coarse", 10), ("fine", 37)):
            st = self.stream(rows, threshold_scan=scan)
            def count(u):
                j = int(round(math.log(u / 12.0) / math.log(1.01)))
                return 2 if j == 37 or j <= 10 else 0
            with mock.patch.object(st, "count", count):
                u, flagged = st.threshold_for(2)
            self.assertEqual(flagged, False)
            self.assertAlmostEqual(u, float(ladder[want]), places=9, msg=scan)
        st = self.stream(rows, threshold_scan="fine")
        self.assertEqual(st.threshold_for(5), (12.0, True))                # never k events: the floor, flagged
        with self.assertRaises(ValueError):
            t2.check_options({"threshold_scan": "all"})

    def test_fragments_are_merged_in_space_and_time(self):
        # sites 0 and 1 (40 km) 10 days apart: separate events (no shared site), spans overlap (+-10.5 d)
        rows = [(0, 100, 30.0), (1, 110, 25.0), (2, 118, 22.0),   # a chain 0-1-2 within 40 km each
                (5, 105, 28.0),                                    # 200 km from site 2: not merged
                (0, 300, 26.0)]                                    # same site, far in time: not merged
        se = self.stream(rows, merge_km=t2.MATCH_KM)
        self.assertEqual(t2.StreamEvents(self.table(rows), self.members, self.grid, 7).count(12.0), 5)
        ev = se.events(12.0)
        self.assertEqual(len(ev), 3)
        self.assertEqual(se.count(12.0), 3)
        first = ev[0]
        self.assertEqual((first["peak_value"], first["peak_site"], first["n_fragments"]), (30.0, 0, 3))
        self.assertEqual(first["footprint"].tolist(), [0, 1, 2])
        self.assertEqual((first["first_mjd"], first["last_mjd"], first["n_detections"]), (50100, 50118, 3))
        self.assertEqual(first["span"], (50100 - 10.5, 50118 + 10.5))
        self.assertEqual([e["n_fragments"] for e in ev], [3, 1, 1])
        # a smaller distance breaks the chain at 40 km
        self.assertEqual(self.stream(rows, merge_km=30.0).count(12.0), 5)
        # spans that do not overlap: 22 days apart at lag 7 (2 x 10.5 = 21)
        self.assertEqual(self.stream([(0, 100, 30.0), (1, 122, 25.0)], merge_km=100.0).count(12.0), 2)
        self.assertEqual(self.stream([(0, 100, 30.0), (1, 121, 25.0)], merge_km=100.0).count(12.0), 1)

    def test_merge_cap(self):
        cap = {"span_lags": 0.0, "span_days": 15.0, "extent_km": 100.0}
        # chain 0-1-2 (40 km steps, 10 and 8 days apart): uncapped one episode
        rows = [(0, 100, 30.0), (1, 110, 25.0), (2, 118, 22.0)]
        self.assertEqual(self.stream(rows, merge_km=t2.MATCH_KM).count(12.0), 1)
        # span cap 15 d: 0+1 (10 d) joined first (earliest pair), 2 would make 18 d: refused
        se = self.stream(rows, merge_km=t2.MATCH_KM, merge_cap=cap)
        self.assertEqual(se.count(12.0), 2)
        ev = se.events(12.0)
        self.assertEqual(sorted(e["footprint"].tolist() for e in ev), [[0, 1], [2]])
        # extent cap 60 km: 0+1 (40 km) joined, 2 is 80 km from 0: refused
        cap2 = {"span_lags": 0.0, "span_days": 100.0, "extent_km": 60.0}
        ev = self.stream(rows, merge_km=t2.MATCH_KM, merge_cap=cap2).events(12.0)
        self.assertEqual(sorted(e["footprint"].tolist() for e in ev), [[0, 1], [2]])
        # the span limit grows with the lag factor: 2 x 7 + 15 = 29 d holds the chain
        cap3 = {"span_lags": 2.0, "span_days": 15.0, "extent_km": 100.0}
        self.assertEqual(self.stream(rows, merge_km=t2.MATCH_KM, merge_cap=cap3).count(12.0), 1)
        # an event already above the cap is never joined
        long_rows = [(0, 100, 30.0), (0, 105, 29.0), (0, 110, 28.0), (0, 115, 27.0), (1, 117, 25.0)]
        self.assertEqual(self.stream(long_rows, merge_km=t2.MATCH_KM).count(12.0), 1)
        cap4 = {"span_lags": 0.0, "span_days": 10.0, "extent_km": 500.0}
        self.assertEqual(self.stream(long_rows, merge_km=t2.MATCH_KM, merge_cap=cap4).count(12.0), 2)
        for bad in ({"merge_cap": cap},                                     # without merge_km
                    {"merge_km": 100, "merge_cap": {"span_lags": 1}},
                    {"merge_km": 100, "merge_cap": dict(cap, extent_km=-1)}):
            with self.assertRaises(ValueError):
                t2.check_options(bad)
        self.assertEqual(t2.check_options({"merge_km": 100, "merge_cap": cap})["merge_cap"], cap)

    def test_minimum_footprint(self):
        rows = [(0, 100, 30.0),                                    # one site
                (2, 300, 27.0), (3, 302, 26.0), (4, 304, 25.0),    # three sites, fragments
                (6, 600, 24.0), (7, 600, 23.0)]                    # two sites
        se = self.stream(rows, min_footprint=3)
        self.assertEqual(se.count(12.0), 0)                       # without merging: all single-site events
        se = self.stream(rows, min_footprint=3, merge_km=t2.MATCH_KM)
        self.assertEqual(se.count(12.0), 1)
        u, found, flagged, ev = se.top(1)
        self.assertEqual((found, flagged), (1, False))
        self.assertEqual((ev[0]["peak_site"], ev[0]["footprint"].tolist()), (2, [2, 3, 4]))
        self.assertEqual(self.stream(rows, min_footprint=2, merge_km=t2.MATCH_KM).count(12.0), 2)
        # the threshold search counts qualifying episodes only: two of them need the floor
        u, found, flagged, ev = self.stream(rows, min_footprint=2, merge_km=t2.MATCH_KM).top(2)
        self.assertEqual(([e["peak_site"] for e in ev], found), ([2, 6], 2))
        self.assertLess(u, 23.0)

    def test_baseline_by_shift(self):
        m = np.array([[True, False]])
        elig = np.array([True, True])
        ms = {y: np.array([[False, y > 0]]) for y in t2.SHIFT_YEARS}
        es = {y: np.array([y != -5, True]) for y in t2.SHIFT_YEARS}
        sub = np.array([True, True])
        plain = t2._recall_block(m, ms, elig, es, sub)
        self.assertNotIn("baseline_by_shift", plain)
        full = t2._recall_block(m, ms, elig, es, sub, by_shift=True)
        self.assertEqual({k: v for k, v in full.items() if k != "baseline_by_shift"}, plain)
        per = full["baseline_by_shift"]
        self.assertEqual([p["years"] for p in per], list(t2.SHIFT_YEARS))
        self.assertEqual([p["eligible"] for p in per], [1] + [2] * 9)
        self.assertEqual([p["matched"] for p in per], [0] * 5 + [1] * 5)
        self.assertAlmostEqual(np.mean([p["recall"] for p in per]), plain["baseline_mean"])


class TestMatchingAndLabels(unittest.TestCase):
    def setUp(self):
        self.lat, self.lon = lattice(3, 3, spacing_km=60.0)
        self.grid = np.arange(mjd("2005-01-01"), mjd("2015-01-01"), dtype=np.int64)

    def event(self, sites, first, last, lag=7):
        return {"footprint": np.array(sites), "first_mjd": first, "last_mjd": last,
                "span": (first - 1.5 * lag, last + 1.5 * lag), "peak_mjd": first}

    def test_match_in_space_and_time(self):
        t = mjd("2010-06-01")
        e = self.event([0], t, t + 3)
        near = {"id": "a", "start_mjd": t + 10, "end_mjd": t + 20, "lat": self.lat[0], "lon": self.lon[0] + 1.0,
                "patch_km": 0.0}
        m = t2.match_matrix([e], [near], self.lat, self.lon)
        d = ns.great_circle_km(self.lat[0], self.lon[0], near["lat"], near["lon"])   # about 85 km
        self.assertGreater(d, 60.0)
        self.assertEqual(m[0, 0], d <= 100.0)
        far = dict(near, lon=self.lon[0] + 1.5)                                     # about 128 km
        self.assertFalse(t2.match_matrix([e], [far], self.lat, self.lon)[0, 0])
        near["patch_km"] = 50.0
        self.assertTrue(t2.match_matrix([e], [near], self.lat, self.lon)[0, 0])
        # time: span ends at t + 3 + 10.5, entry window starts at start - 5
        late = dict(near, start_mjd=t + 19, end_mjd=t + 30)
        self.assertFalse(t2.match_matrix([e], [late], self.lat, self.lon)[0, 0])
        edge = dict(near, start_mjd=t + 18, end_mjd=t + 30)
        self.assertTrue(t2.match_matrix([e], [edge], self.lat, self.lon)[0, 0])

    def test_eligibility(self):
        centres = np.arange(9)
        valid = np.ones((9, len(self.grid)), dtype=bool)
        t = mjd("2010-06-01")
        entry = {"id": "a", "start_mjd": t, "end_mjd": t + 10, "lat": self.lat[4], "lon": self.lon[4],
                 "patch_km": 0.0}
        self.assertTrue(t2.eligible([entry], 7, self.grid, valid, centres, self.lat, self.lon)[0])
        # within 100 km of the centre site: itself and its 4 edge neighbours (60 km); diagonals are 85 km
        near = ns.great_circle_km(self.lat, self.lon, self.lat[4], self.lon[4]) <= 100.0
        valid2 = valid.copy()
        keep = np.flatnonzero(near)[:2]
        valid2[np.setdiff1d(np.arange(9), keep), :] = False
        self.assertFalse(t2.eligible([entry], 7, self.grid, valid2, centres, self.lat, self.lon)[0])
        edge = dict(entry, start_mjd=int(self.grid[0]) + 5)       # window leaves the grid
        self.assertFalse(t2.eligible([edge], 7, self.grid, valid, centres, self.lat, self.lon)[0])
        with self.assertRaises(ValueError):
            t2.eligible([entry], 7, np.arange(t2.CUTOFF_MJD - 10, t2.CUTOFF_MJD + 1), valid, centres,
                        self.lat, self.lon)

    def test_weak_entries_match_in_time_only(self):
        t = mjd("2010-06-01")
        e = self.event([0], t, t + 3)
        far = {"id": "w", "start_mjd": t, "end_mjd": t + 2, "lat": self.lat[0] + 20.0, "lon": self.lon[0],
               "patch_km": 0.0, "weak": True}
        self.assertTrue(t2.match_matrix([e], [far], self.lat, self.lon)[0, 0])
        self.assertFalse(t2.match_matrix([e], [dict(far, weak=False)], self.lat, self.lon)[0, 0])
        self.assertFalse(t2.match_matrix([e], [dict(far, start_mjd=t + 40, end_mjd=t + 41)], self.lat,
                                         self.lon)[0, 0])
        centres = np.arange(9)
        valid = np.ones((9, len(self.grid)), dtype=bool)
        self.assertEqual(t2.eligible([far, dict(far, weak=False)], 7, self.grid, valid, centres, self.lat,
                                     self.lon).tolist(), [True, False])
        valid[3:, :] = False
        self.assertTrue(t2.eligible([far], 7, self.grid, valid, centres, self.lat, self.lon)[0])
        valid[2, :] = False
        self.assertFalse(t2.eligible([far], 7, self.grid, valid, centres, self.lat, self.lon)[0])

    def test_recall(self):
        m = np.array([[True, False, False], [False, False, True]])
        self.assertEqual(t2.recall(m, np.array([True, True, False])), (0.5, 1, 2))
        self.assertEqual(t2.recall(m, np.zeros(3, bool)), (None, 0, 0))

    def test_labels(self):
        t = mjd("2010-06-01")
        lag = 7
        centres = np.arange(9)
        valid = np.ones((9, len(self.grid)), dtype=bool)
        valid[2, (self.grid >= t + 100) & (self.grid < t + 110)] = False   # a 10-day gap at site 2
        valid[3, self.grid < t + 300] = False                              # site 3 starts late
        site_stations = [["S%d" % i] for i in range(9)]
        steps1 = {"S0": np.array([t + 2])}
        steps2 = {"S1": np.array([t - 200]), "S4": np.array([t + 50])}
        ev = [self.event([0], t, t + 3), self.event([1], t, t + 3), self.event([4], t, t + 3),
              self.event([2], t + 98, t + 103), self.event([3], t + 295, t + 302), self.event([5], t, t + 3)]
        row_of_site = {i: i for i in range(9)}
        # pass-B detections at sites 0, 1, 2, 3, 4 at the event times; site 5 has one only if a neighbour
        # within 100 km detected inside its span
        b_sites = np.array([0, 1, 4, 2, 3])
        b_mjd = np.array([t + 1, t + 1, t + 1, t + 100, t + 300])
        t2.label_events(ev, lag, self.grid, valid, row_of_site, site_stations, steps1, steps2,
                        (b_sites, b_mjd), self.lat, self.lon)
        lab = [e["labels"] for e in ev]
        self.assertEqual([x["equipment"] for x in lab], [True, False, False, False, False, False])
        # code-2 step 200 days before the span: labelled; a step after the span (site 4): not labelled
        self.assertEqual([x["earthquake"] for x in lab], [False, True, False, False, False, False])
        self.assertEqual([x["edge_gap"] for x in lab], [False, False, False, True, True, False])
        d5 = ns.great_circle_km(self.lat[[0, 1, 4]], self.lon[[0, 1, 4]], self.lat[5], self.lon[5])
        self.assertEqual(lab[5]["common_mode"], not (d5 <= 100.0).any())
        self.assertFalse(lab[0]["common_mode"])
        self.assertEqual([t2.classify(e, False) for e in ev[:3]], ["artefact", "earthquake", "unexplained"])
        self.assertEqual(t2.classify(ev[0], True), "matched")
        # gap of 10 days inside the span is longer than the lag of 7
        self.assertTrue(t2.gap_or_edge(valid[2], self.grid, (t + 95.0, t + 115.0), 7))
        self.assertFalse(t2.gap_or_edge(valid[2], self.grid, (t + 95.0, t + 115.0), 14))
        none = t2.label_events([self.event([0], t, t + 3)], lag, self.grid, valid, row_of_site, site_stations,
                               {}, {}, None, self.lat, self.lon)
        self.assertIsNone(none[0]["labels"]["common_mode"])

    def test_shift_rates(self):
        lo, hi = mjd("2008-06-01"), mjd("2008-06-11")
        ev = [{"span": (lo, hi), "footprint": [0]}]
        steps = {"S0": np.array([mjd("2007-06-06")], dtype=np.int64), "X": np.array([lo], dtype=np.int64)}
        shifted = {y: (t2.shift_steps(steps, y, {"S0"}),) * 2 for y in t2.SHIFT_YEARS}
        self.assertNotIn("X", shifted[1][0])                    # only the region's stations are kept
        sm = [np.ones((1, 1), bool) if y == 1 else np.zeros((1, 1), bool) for y in t2.SHIFT_YEARS]
        r = t2.shift_rates(ev, [["S0"]], shifted, sm)
        # only the +1 year shift puts the step into the span (equipment) and its window (earthquake)
        self.assertAlmostEqual(r["equipment"], 0.1)
        self.assertAlmostEqual(r["earthquake"], 0.1)
        self.assertAlmostEqual(r["matched"], 0.1)
        self.assertIsNone(t2.shift_rates(ev, [["S0"]], shifted, None)["matched"])
        self.assertIsNone(t2.shift_rates([], [["S0"]], shifted, None)["equipment"])

    def test_season(self):
        base = [mjd("%d-03-10" % y) for y in (2006, 2007, 2008, 2009)] + [mjd("2010-09-01"), mjd("2011-03-12")]
        flags = t2.season_flags([{"peak_mjd": m} for m in base])
        self.assertEqual(flags, [True, True, True, True, False, True])


class TestEndToEnd(unittest.TestCase):
    """Network stage on a synthetic station-stage output with one injected event, then the diagnostic."""

    @classmethod
    def setUpClass(cls):
        cls.nsc = importlib.import_module("lineA_network_stage")
        cls.script = importlib.import_module("lineA_tier2")
        cls.tmp = tempfile.TemporaryDirectory()
        run = os.path.join(cls.tmp.name, "d2")
        os.makedirs(run)
        rng = np.random.default_rng(5)
        lat, lon = lattice(6, 10)
        n = len(lat)
        write_csv(os.path.join(run, "stations.csv"), ["row", "station", "lat", "lon", "height"],
                  [(i, "S%03d" % i, "%.6f" % lat[i], "%.6f" % lon[i], "100.0") for i in range(n)])
        cls.event_sites = [23, 24, 25, 33, 34, 35]
        cls.t_event = None
        for lag, step in ((7, 1), (14, 3)):
            d = os.path.join(run, "lag%d" % lag)
            os.makedirs(d)
            grid = np.arange(mjd("2004-01-01"), mjd("2012-01-01"), step, dtype=np.int32)
            np.save(os.path.join(d, "grid.npy"), grid)
            np.save(os.path.join(d, "descriptive.npy"), np.zeros((n, 3), dtype=bool))
            t0 = int(np.searchsorted(grid, mjd("2008-06-01")))
            for comp in "ENU":
                r = 2.0 * rng.standard_normal((n, len(grid)))
                if comp == "E":
                    r[cls.event_sites, t0:t0 + max(2, 6 // step)] += 16.0
                z = np.clip(r / math.sqrt(5.0), -8, 8)
                for name, a in (("R", r), ("z", z)):
                    np.save(os.path.join(d, "%s_%s.npy" % (name, comp)), a.astype(np.float32))
        ring = os.path.join(cls.tmp.name, "ring.json")
        with open(ring, "w") as f:
            json.dump({"default": {"inner_km": 60, "outer_km": 500, "min_sites": 8}}, f)
        cls.box = (39.9, 41.2, -110.1, -107.5)
        cls.net = os.path.join(cls.tmp.name, "net")
        cls.nsc.main(["--run", run, "--out", cls.net, "--lags", "7,14", "--passes", "A,B", "--ring-config", ring,
                      "--threads", "1", "--region=" + ",".join(str(x) for x in cls.box)])
        cls.load = cls.script.NetworkRun(run, cls.net, cls.box)
        c = int(cls.event_sites[2])
        cls.catalogue = [
            {"id": "hit", "start_mjd": mjd("2008-05-28"), "end_mjd": mjd("2008-06-05"), "lat": lat[c],
             "lon": lon[c], "patch_km": 0.0, "kind": "sse", "tremor": "yes", "source": "synthetic"},
            {"id": "miss", "start_mjd": mjd("2006-02-01"), "end_mjd": mjd("2006-02-10"), "lat": lat[c],
             "lon": lon[c], "patch_km": 0.0, "kind": "sse", "tremor": "no", "source": "synthetic"},
            # weak entry: same time as the injected event, location far outside (matched in time only)
            {"id": "far", "start_mjd": mjd("2008-05-30"), "end_mjd": mjd("2008-06-02"), "lat": lat[c] + 8.0,
             "lon": lon[c], "patch_km": 0.0, "kind": "sse", "tremor": "yes", "source": "WEAK(x) synthetic",
             "weak": True},
        ]
        cls.res = t2.analyse_region(token(), "synthetic", (7, 14), ("A", "B"), cls.load, cls.catalogue, {}, {}, 1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_refuses_without_the_gate(self):
        with self.assertRaises(lk.GateError):
            t2.analyse_region(None, "synthetic", (7,), ("A",), self.load, self.catalogue, {}, {}, 1)

    def test_injected_event_is_ranked_first_and_matched(self):
        rows = {(r["lag"], r["pass"], r["stream"]): r for r in self.res["rows"]}
        self.assertEqual(len(rows), 2 * 2 * 2 * 4)
        e = rows[(7, "A", "local_C1H")]["by_k"]["1"]
        self.assertEqual((e["found"], e["eligible"], e["matched"], e["recall"]), (1, 2, 1, 0.5))
        self.assertEqual(e["recall_tremor"], 1.0)             # the weak tremor entry is not counted
        self.assertEqual(e["eligible_tremor"], 1)
        self.assertEqual(e["events"][0]["matched_ids"], ["hit", "far(weak)"])
        self.assertFalse(e["events"][0]["labels"]["weak_match"])
        self.assertEqual((e["weak"]["recall"], e["weak"]["matched"], e["weak"]["eligible"]), (1.0, 1, 1))
        self.assertIn("weak(K)", t2.format_region(self.res))
        self.assertIn("weak_match", t2.format_region(self.res))
        sr = e["shift_rates"]                                       # no steps given: label rates 0
        self.assertEqual((sr["equipment"], sr["earthquake"]), (0.0, 0.0))
        self.assertTrue(0.0 <= sr["matched"] <= 1.0)
        self.assertNotIn("shift_rates", rows[(7, "A", "local_C1H")]["by_k"].get("2", {}))
        self.assertEqual(e["events"][0]["class"], "matched")
        self.assertEqual(e["baseline_shifts"], 9)                  # -5 years: both entries before the grid
        self.assertLess(e["baseline_mean"], 0.5)
        self.assertTrue(e["common_mode_applicable"])
        self.assertFalse(e["events"][0]["labels"]["common_mode"])   # pass B keeps the local event
        b = rows[(7, "B", "local_C1H")]["by_k"]["1"]
        self.assertEqual(b["matched"], 1)
        self.assertFalse(b["common_mode_applicable"])
        self.assertTrue(all(r["primary"] for r in self.res["rows"]))
        self.assertEqual(self.res["k_values"], [1, 1, 2])
        hit = [x for x in self.res["top"][7] if "hit" in x["matched_ids"]]
        self.assertEqual(len(hit), 1)                               # the event appears once, merged over streams
        self.assertIn("A/local_C1H#1", hit[0]["streams"])
        self.assertIn("B/local_C1H#1", hit[0]["streams"])
        p = self.res["pooled_recall_descriptive"][7]
        self.assertEqual((p["recall"], p["matched"], p["eligible"]), (0.5, 1, 2))

    def test_revision_options(self):
        opts = {"merge_km": t2.MATCH_KM, "min_footprint": 3, "baseline_by_shift": True, "threshold_scan": "fine"}
        res = t2.analyse_region(token(), "synthetic", (7,), ("A", "B"), self.load, self.catalogue, {}, {}, 1, opts)
        self.assertEqual(res["options"], t2.check_options(opts))
        self.assertNotIn("options", self.res)
        rows = {(r["lag"], r["pass"], r["stream"]): r for r in res["rows"]}
        e = rows[(7, "A", "local_C1H")]["by_k"]["1"]
        self.assertEqual(e["events"][0]["matched_ids"][0], "hit")             # the injected event survives
        self.assertGreaterEqual(len(e["events"][0]["footprint"]), 3)
        self.assertGreaterEqual(e["events"][0]["n_fragments"], 1)
        per = e["baseline_by_shift"]
        self.assertEqual(len(per), len(t2.SHIFT_YEARS))
        self.assertEqual(sum(p["recall"] is not None for p in per), e["baseline_shifts"])
        self.assertEqual(len(e["weak"]["baseline_by_shift"]), len(t2.SHIFT_YEARS))
        p = res["pooled_recall_descriptive"][7]
        self.assertEqual(len(p["baseline_by_shift"]), len(t2.SHIFT_YEARS))
        base = [q["recall"] for q in p["baseline_by_shift"] if q["recall"] is not None]
        self.assertAlmostEqual(np.mean(base), p["baseline_mean"])
        ev = e["events"][0]
        self.assertEqual(ev["n_sites"], len(ev["footprint"]))
        self.assertEqual(ev["span_days"], (dt.date.fromisoformat(ev["last_date"])
                                           - dt.date.fromisoformat(ev["first_date"])).days)
        plain = {(r["lag"], r["pass"], r["stream"]): r for r in self.res["rows"]}
        self.assertNotIn("baseline_by_shift", plain[(7, "A", "local_C1H")]["by_k"]["1"])     # T018 output
        self.assertNotIn("baseline_by_shift", self.res["pooled_recall_descriptive"][7])
        for key in ("n_fragments", "n_sites", "span_days"):
            self.assertNotIn(key, plain[(7, "A", "local_C1H")]["by_k"]["1"]["events"][0])
        same = t2.analyse_region(token(), "synthetic", (7, 14), ("A", "B"), self.load, self.catalogue, {}, {}, 1,
                                 dict(t2.OPTION_DEFAULTS))
        self.assertEqual(json.dumps(same, sort_keys=True, default=str), json.dumps(self.res, sort_keys=True, default=str))

    def test_footprints_are_centres_in_the_box(self):
        lat, lon, _, centre = self.load.sites()
        for r in self.res["rows"]:
            for ev in r["by_k"]["1"]["events"]:
                self.assertTrue(centre[ev["footprint"]].all())

    def test_without_catalogue_and_print(self):
        res = t2.analyse_region(token(), "quiet", (14,), ("A",), self.load, None, {}, {}, 2)
        e = res["rows"][0]["by_k"]["2"]
        self.assertNotIn("recall", e)
        self.assertEqual(sum(e["classes"].values()), e["found"])
        text = t2.format_region(res) + t2.format_region(self.res)
        self.assertIn("== quiet: K = 2", text)
        self.assertIn("lag 7: top", text)
        for r in (res, self.res):
            n_lags = len(r["top"])
            cap = 2 + len(r["rows"]) + 1 + len(r["pooled_recall_descriptive"]) + n_lags * (1 + t2.TOP_PRINT)
            self.assertLessEqual(len(t2.format_region(r).splitlines()), cap)
        self.assertIn("pooled over streams, lag 7", text)


class TestScriptGate(unittest.TestCase):
    def setUp(self):
        self.script = importlib.import_module("lineA_tier2")

    def test_run_refuses_without_the_preregistration_and_logs_it(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "runlog.jsonl")
            out = os.path.join(d, "out")
            with mock.patch.object(self.script, "REPO", d), mock.patch.object(self.script, "RUN_LOG", log), \
                    mock.patch.object(self.script, "OUT", out):
                with self.assertRaises(lk.GateError):
                    self.script.main(["run"])
            events = [e["event"] for e in lk.RunLog(log).entries()]
            self.assertEqual(events, ["invoked", "refused"])
            self.assertFalse(os.path.exists(out))

    def test_commands_are_fixed(self):
        st, nw = self.script.stage_commands("hawaii", "X")
        self.assertIn("--end", st)
        self.assertEqual(st[st.index("--end") + 1], "2018-01-01")
        self.assertEqual(nw[nw.index("--passes") + 1], "A")
        self.assertEqual(nw[nw.index("--lags") + 1], "3,7,14,30,60,120,240,480")
        self.assertIn("--region=18.5,20.5,-156.5,-154.5", nw)
        self.assertEqual(self.script.stage_commands("cascadia", "X")[1][nw.index("--passes") + 1], "A,B")

    @unittest.skipUnless(os.path.isfile(r"D:\Faultline\derived\station_quality.csv")
                         and os.path.isfile(r"D:\Faultline\raw\ngl\meta\steps.txt"), "metadata files not present")
    def test_verify_inputs_detects_changes(self):
        s = self.script
        with tempfile.TemporaryDirectory() as d:
            files = {"k_values": s.K_FILE, "quality": s.QUALITY, "steps": s.STEPS, "ring_config": s.RING_CONFIG}
            for r in t2.REGIONS:
                files["stations_" + r] = s.station_list_path(r)
            with mock.patch.object(s, "registered_files", lambda: files):
                reg = s.expected_inputs("abc")
                s.verify_inputs(reg, "abc")
                bad = json.loads(json.dumps(reg))
                bad["K"]["cascadia"] += 1
                with self.assertRaises(lk.GateError):
                    s.verify_inputs(bad, "abc")
                bad = json.loads(json.dumps(reg))
                bad["files"]["steps"]["sha256"] = "0" * 64
                with self.assertRaises(lk.GateError):
                    s.verify_inputs(bad, "abc")
                bad = json.loads(json.dumps(reg))
                bad["settings"]["match_km"] = 50.0
                with self.assertRaises(lk.GateError):
                    s.verify_inputs(bad, "abc")


if __name__ == "__main__":
    unittest.main()
