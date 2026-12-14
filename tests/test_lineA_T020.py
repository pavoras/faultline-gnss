"""Tests for the T020 runner (scripts/lineA_T020.py): date limit, known-event reader, criteria and gate,
on synthetic inputs."""
import importlib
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

SCRIPTS = os.path.abspath(os.path.join(ROOT, "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

S = importlib.import_module("lineA_T020")
T19 = importlib.import_module("lineA_T019")

HEADER = "id,start,end,lat,lon,patch_km,kind,tremor,source\n"


def write_csv(d, rows, name="cat.csv"):
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER + "".join(r + "\n" for r in rows))
    return p


def ev(first, last=None, peak=None, footprint=(0,)):
    return {"peak_date": peak or first, "first_date": first, "last_date": last or first,
            "footprint": list(footprint), "n_fragments": 1}


def mjd(s):
    return T19.ir.mjd(s)


def t20block(matched=0, eligible=0, shifts=(), ids=None):
    return {"eligible": eligible, "matched": matched,
            "by_shift": [{"years": y, "paired": n, "true": h, "copy": c} for y, n, h, c in shifts],
            "matched_ids": list(range(matched)) if ids is None else list(ids)}


def row(lag, pas, stream, k, *, flagged=False, episodes=10, winter=4, cover_norm=0.05, above=0, spans=None,
        t20=None, raw=None):
    e = {"flagged": flagged, "classes": {"unexplained": episodes}}
    r = {"lag": lag, "pass": pas, "stream": stream, "by_k": {str(k): e},
         "extras": {"episodes": episodes, "winter": winter, "cover_norm": cover_norm, "above_cap_any": above,
                    "span_days_max": 10, "spans": spans or [], "earthquake_episodes": 0}}
    if t20 is not None:
        r["t20"] = {"judged": t20, "raw": raw or t20}
    return r


def region_res(rows, scored=True):
    return {"rows": rows, "catalogue_entries": 3 if scored else 0, "weak_entries": 0, "top": {},
            "grid_months": {str(lag): [30] * 12 for lag in S.LAGS}}


def paired(n=3, h=1, c=0, ys=None):
    return [(y, n, h, c) for y in (ys or t2.SHIFT_YEARS)]


SHIFTS_LOW = [(y, 0, 2) for y in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)]


class TestDateLimit(unittest.TestCase):
    def test_lock_cutoff_sets_and_restores(self):
        old = t2.CUTOFF_MJD
        with S.lock_cutoff():
            self.assertEqual(t2.CUTOFF_MJD, lock.LOCK_MJD)
            self.assertEqual(t2.mjd_to_date(t2.CUTOFF_MJD).isoformat(), "2019-01-01")
        self.assertEqual(t2.CUTOFF_MJD, old)
        with self.assertRaises(RuntimeError):
            with S.lock_cutoff():
                raise RuntimeError("x")
        self.assertEqual(t2.CUTOFF_MJD, old)

    def test_eligible_refuses_grids_reaching_the_lock(self):
        lat = lon = np.zeros(1)
        valid = np.ones((1, 3), dtype=bool)
        with S.lock_cutoff():
            ok = np.array([mjd("2018-12-29"), mjd("2018-12-30"), mjd("2018-12-31")])
            t2.eligible([], 3, ok, valid, np.array([0]), lat, lon)
            bad = np.array([mjd("2018-12-30"), mjd("2018-12-31"), mjd("2019-01-01")])
            with self.assertRaises(ValueError):
                t2.eligible([], 3, bad, valid, np.array([0]), lat, lon)

    def test_end_date_is_the_lock(self):
        self.assertEqual(mjd(S.END_DATE), lock.LOCK_MJD)
        st, nw = S.stage_commands("boso")
        self.assertEqual(st[st.index("--end") + 1], "2019-01-01")


class TestCatalogue(unittest.TestCase):
    def test_rows_on_or_after_the_lock(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_csv(d, [
                "B1,2002-09-23,2002-11-30,34.95,140.3,0,sse,unknown,conf=firm; a",
                "B2,2018-12-31,2018-12-31,34.95,140.3,0,sse,unknown,conf=firm; b",
                "B3,2019-01-01,2019-02-01,garbage,,x,y,z,nothing",
                "B4,2018-12-01,2019-07-31,34.95,140.3,0,sse,unknown,conf=firm; d",
                "B5,2025-01-01,not-a-date,,,,,,"])
            entries, info = S.read_catalogue(p, "boso")
        self.assertEqual([e["id"] for e in entries], ["B1", "B2"])
        self.assertEqual(info["skipped_after_lock"], 2)
        self.assertEqual(info["ends_after_lock"], ["B4"])
        self.assertTrue(all(e["end_mjd"] < lock.LOCK_MJD for e in entries))

    def test_confidence_window_and_patch(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_csv(d, [
                "H1,2006-01-01,2006-02-01,-39.0,178.0,20,sse,unknown,conf=firm; a",
                "H2,2007-01-01,2007-02-01,-39.0,178.0,0,sse,unknown,conf=weak; b",
                "H3,2014-01-01,2014-02-01,-39.0,178.0,0,sse,unknown,conf=firm; c",
                "H4,2001-12-20,2002-01-10,-39.0,178.0,0,sse,unknown,conf=firm; d"])
            entries, info = S.read_catalogue(p, "hikurangi")
        by = {e["id"]: e for e in entries}
        self.assertEqual(info["primary"], ["H1"])
        self.assertEqual(info["descriptive"], ["H2", "H3", "H4"])
        self.assertFalse(by["H1"]["weak"])
        self.assertTrue(by["H2"]["weak"] and by["H3"]["weak"] and by["H4"]["weak"])
        self.assertEqual(by["H1"]["patch_km"], 20 + S.LOCATION_KM["hikurangi"])

    def test_missing_confidence_and_bad_columns(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_csv(d, ["B1,2002-09-23,2002-11-30,34.95,140.3,0,sse,unknown,Ozawa"])
            with self.assertRaises(ValueError):
                S.read_catalogue(p, "boso")
            q = os.path.join(d, "bad.csv")
            with open(q, "w", encoding="utf-8") as f:
                f.write("id,start,end\nB1,2002-01-01,2002-02-01\n")
            with self.assertRaises(ValueError):
                S.read_catalogue(q, "boso")

    def test_every_scored_region_has_a_window(self):
        for region in S.REGIONS:
            if S.CATALOGUES[region]:
                self.assertIn(region, S.WINDOWS)
                self.assertIn(region, S.LOCATION_KM)


class TestSetup(unittest.TestCase):
    def test_p_is_the_frozen_variant(self):
        self.assertEqual(S.OPTIONS_P, T19.VARIANTS["P"]["options"])
        self.assertEqual(S.NETWORK_FLAGS_P, ["--seasonal-scale", "site", "--seasonal-stat", "region"])
        self.assertEqual(S.SEASONAL_MAX_LAG, 60)

    def test_commands_are_fixed(self):
        st, nw = S.stage_commands("hikurangi")
        self.assertEqual(nw[nw.index("--lags") + 1], "3,7,14,30")
        self.assertEqual(nw[nw.index("--passes") + 1], "A")
        self.assertEqual(S.stage_commands("boso")[1][nw.index("--passes") + 1], "A,B")
        self.assertEqual(nw[nw.index("--seasonal-scale") + 1], "site")
        self.assertEqual(nw[nw.index("--seasonal-stat") + 1], "region")
        self.assertEqual(nw[nw.index("--seasonal-max-lag") + 1], "60")
        self.assertIn("--region=-42.5,-37.5,173.5,179.5", nw)
        self.assertEqual(st[st.index("--kernel") + 1], "d2")
        self.assertEqual(nw[nw.index("--run") + 1], os.path.join(S.OUT, "hikurangi", "station", "d2"))

    def test_pass_rule(self):
        self.assertEqual(S.passes_rule(49), ("A",))
        self.assertEqual(S.passes_rule(50), ("A", "B"))

    def test_p_frozen_check(self):
        with mock.patch.object(lk, "_git", return_value=(0, "", "")) as g:
            S.check_p_frozen("abc")
            self.assertEqual(g.call_args[0][1:5], ("diff", "--name-only", S.P_COMMIT, "abc"))
        with mock.patch.object(lk, "_git", return_value=(0, "src/faultline/tier2.py", "")):
            with self.assertRaises(lk.GateError):
                S.check_p_frozen("abc")

    def test_smoke_refuses_fresh_regions(self):
        for region in S.REGIONS:
            with self.assertRaises(lk.GateError):
                S.main(["smoke", "--region", region, "--out", os.path.join(tempfile.gettempdir(), "never")])


class TestGate(unittest.TestCase):
    def test_run_refuses_without_the_preregistration_and_logs_it(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "runlog.jsonl")
            out = os.path.join(d, "out")
            with mock.patch.object(S, "REPO", d), mock.patch.object(S, "RUN_LOG", log), \
                    mock.patch.object(S, "OUT", out):
                with self.assertRaises(lk.GateError):
                    S.main(["run"])
            self.assertEqual([e["event"] for e in lk.RunLog(log).entries()], ["invoked", "refused"])
            self.assertFalse(os.path.exists(out))

    def test_disk_check(self):
        with self.assertRaises(lk.GateError):
            S.check_disk(tempfile.gettempdir(), need_gb=1e9)


class TestDescription(unittest.TestCase):
    def test_hemisphere_winter(self):
        self.assertEqual(S.winter_months("hikurangi"), (5, 6, 7, 8, 9))
        self.assertEqual(S.winter_months("boso"), (11, 12, 1, 2, 3))
        grid = np.arange(mjd("2010-01-01"), mjd("2012-01-01"))
        self.assertAlmostEqual(S.grid_winter_share(grid, "boso"), 151 / 365, places=3)
        self.assertAlmostEqual(S.grid_winter_share(grid, "hikurangi"), 153 / 365, places=3)
        self.assertEqual(list(S.months_of_mjd([mjd("2010-12-31"), mjd("2011-01-01")])), [12, 1])

    def test_coverage_union(self):
        grid = np.arange(mjd("2010-01-01"), mjd("2010-01-01") + 100)
        events = [ev("2010-01-01", "2010-01-10"), ev("2010-01-05", "2010-01-20"), ev("2010-03-01", "2010-03-01")]
        days, share = S.coverage(events, grid)
        self.assertEqual(days, 21)
        self.assertAlmostEqual(share, 0.21)

    def test_above_cap(self):
        lat, lon = np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 8.0])
        events = [ev("2010-01-01", "2010-01-05", footprint=(0, 1)),
                  ev("2010-01-01", "2010-06-01", footprint=(0,)),
                  ev("2010-01-01", "2010-01-05", footprint=(0, 2))]
        self.assertEqual(S.above_cap_any(events, 7, lat, lon), 2)

    def test_stream_flags(self):
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10), 10), [])
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, flagged=True), 10), ["short_or_floor"])
        sat = t20block(3, 4, paired(4, 3, 3))                         # mean of 11 paired recalls 0.75
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, t20=sat), 10), ["saturated"])
        low = t20block(3, 4, paired(4, 3, 1))                         # (0.75 + 10 * 0.25) / 11
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, t20=low), 10), [])
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, cover_norm=0.51), 10), ["coverage"])
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, above=2), 10), ["coverage"])
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, above=1), 10), [])

    def test_cover_capacity(self):
        self.assertEqual(S.cover_capacity(10, 7, 10000), 10 * (14 + 91))
        self.assertEqual(S.cover_capacity(100, 30, 2000), 2000)

    def test_ny_quotient(self):
        grid = np.arange(mjd("2010-01-01"), mjd("2013-01-01"))
        f = np.full(len(grid), 2.0)
        f[grid == mjd("2010-12-30")] = 3.0
        z = np.ones((2, len(grid)))
        q = z / f
        out = S.ny_quotients(z, q, grid)
        self.assertEqual(len(out), 4)
        self.assertAlmostEqual(sorted(out)[-1], 1.5)
        self.assertAlmostEqual(sorted(out)[0], 1.0)


UNIFORM = np.repeat(np.arange(1, 13), 30)


def spans_in_months(months, year0=2010):
    out = []
    for i, m in enumerate(months):
        a = mjd("%d-%02d-10" % (year0 + i, m))                    # one episode per year: all distinct
        out.append([a, a + 1, a])
    return out


class TestRecallParts(unittest.TestCase):
    def entry(self, id_, start, end, lat=35.0, lon=140.0, weak=False, patch=0.0):
        return {"id": id_, "start_mjd": mjd(start), "end_mjd": mjd(end), "lat": lat, "lon": lon,
                "patch_km": patch, "kind": "sse", "tremor": "unknown", "source": "conf=firm; x",
                "confidence": "firm", "weak": weak}

    def test_scored_entries_drop_weak_and_long(self):
        es = [self.entry("a", "2005-01-01", "2005-04-30"), self.entry("b", "2005-01-01", "2005-06-30"),
              self.entry("c", "2005-01-01", "2005-01-10", weak=True)]
        self.assertEqual(S.max_entry_days(14), 118)
        self.assertEqual([c["id"] for c in S.scored_entries(es, 14)], [])       # 119 days > 118
        self.assertEqual([c["id"] for c in S.scored_entries(es, 30)], ["a"])    # 119 <= 150
        self.assertEqual([c["id"] for c in S.scored_entries(es, 120)], ["a", "b"])

    def test_copy_usable(self):
        es = [self.entry("e1", "2005-01-01", "2005-02-01")]
        rows = [dict(es[0]), {"id": "r2", "start_mjd": mjd("2006-01-10"), "end_mjd": mjd("2006-01-20"),
                              "lat": 36.5, "lon": 140.0, "patch_km": 0.0},
                {"id": "r3", "start_mjd": mjd("2007-01-10"), "end_mjd": mjd("2007-01-20"), "lat": 50.0,
                 "lon": 140.0, "patch_km": 0.0},
                {"id": "r4", "start_mjd": mjd("2008-02-05"), "end_mjd": mjd("2008-03-01"), "lat": 35.0,
                 "lon": 140.0, "patch_km": 0.0}]
        self.assertFalse(S.copy_usable(es, 1, rows, None)[0])      # r2 at 167 km < 200 km, overlapping
        self.assertTrue(S.copy_usable(es, 2, rows, None)[0])       # r3 far away
        self.assertFalse(S.copy_usable(es, 3, rows, None)[0])      # r4 starts 4 days after the copy ends
        self.assertTrue(S.copy_usable(es, 4, rows, None)[0])
        window = (mjd("2004-06-01"), mjd("2010-12-31"))
        self.assertFalse(S.copy_usable(es, -1, rows, window)[0])   # outside the window
        self.assertTrue(S.copy_usable(es, 4, rows, window)[0])
        self.assertFalse(S.copy_usable(es, 6, [], window)[0])

    def test_paired_counts(self):
        lat, lon = np.array([35.0]), np.array([140.0])
        scored = [self.entry("e1", "2005-01-01", "2005-01-10"), self.entry("e2", "2008-01-01", "2008-01-10")]
        copies = {y: t2.shift_catalogue(scored, y) for y in t2.SHIFT_YEARS}
        events = [ev("2005-01-03"), ev("2009-01-03")]
        ones = np.ones(2, dtype=bool)
        usable = {y: ones.copy() for y in t2.SHIFT_YEARS}
        usable[1] = np.array([True, False])
        out = S.paired_counts(events, scored, copies, ones, {y: ones for y in t2.SHIFT_YEARS}, usable, lat, lon, 3)
        by = {b["years"]: b for b in out["by_shift"]}
        self.assertEqual((out["matched"], out["eligible"]), (1, 2))
        self.assertEqual((by[1]["paired"], by[1]["true"], by[1]["copy"]), (1, 1, 0))
        self.assertEqual((by[-1]["paired"], by[-1]["true"], by[-1]["copy"]), (2, 1, 0))
        elig = np.array([False, True])                              # e1 not eligible at its true date
        out = S.paired_counts(events, scored, copies, elig, {y: ones for y in t2.SHIFT_YEARS},
                              {y: ones for y in t2.SHIFT_YEARS}, lat, lon, 3)
        by = {b["years"]: b for b in out["by_shift"]}
        self.assertEqual((out["matched"], out["eligible"]), (0, 1))
        self.assertEqual((by[1]["paired"], by[1]["true"], by[1]["copy"]), (1, 0, 1))
        no_copy = {y: ones for y in t2.SHIFT_YEARS}
        no_copy[1] = np.array([True, False])                        # e2's copy not eligible
        out = S.paired_counts(events, scored, copies, ones, no_copy, {y: ones for y in t2.SHIFT_YEARS}, lat, lon, 3)
        by = {b["years"]: b for b in out["by_shift"]}
        self.assertEqual((by[1]["paired"], by[1]["copy"]), (1, 0))

    def test_earthquake_episode(self):
        stations = [["AAAA"], ["BBBB"]]
        steps2 = {"AAAA": np.array([mjd("2005-01-07")])}
        self.assertTrue(S.earthquake_episode(ev("2005-01-03", footprint=(0, 1)), 3, stations, steps2))
        self.assertFalse(S.earthquake_episode(ev("2005-01-03", footprint=(1,)), 3, stations, steps2))
        self.assertFalse(S.earthquake_episode(ev("2004-12-01", footprint=(0,)), 3, stations, steps2))

    def test_read_catalogue_lists_every_row_before_the_lock(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_csv(d, [
                "B1,2002-09-23,2002-11-30,34.95,140.3,0,sse,unknown,conf=firm; a",
                "B2,2003-01-01,2003-02-01,34.95,140.3,0,sse,unknown,conf=weak; b",
                "B3,2019-01-01,2019-02-01,garbage,,x,y,z,nothing",
                "B4,2018-12-01,2019-07-31,34.95,140.3,0,sse,unknown,conf=firm; d"])
            entries, info = S.read_catalogue(p, "boso")
        self.assertEqual([r["id"] for r in info["rows"]], ["B1", "B2", "B4"])
        self.assertEqual([e["id"] for e in entries], ["B1", "B2"])


class TestSeason(unittest.TestCase):
    def test_distinct_peaks(self):
        self.assertEqual(S.distinct_peaks([[30, 40, 35], [0, 10, 5], [8, 20, 15]]), [10, 35])
        self.assertEqual(S.distinct_peaks([]), [])

    def test_season_excess(self):
        e, dmin, start = S.season_excess(np.ones(20, dtype=int), UNIFORM)
        self.assertAlmostEqual(e, 7 / 12)
        self.assertAlmostEqual(dmin, -5 / 12)
        self.assertIn(start, (9, 10, 11, 12, 1))
        e, _, _ = S.season_excess(np.arange(1, 13), UNIFORM)
        self.assertAlmostEqual(e, 0.0)

    def test_null_quantile(self):
        a = S.season_null_quantile(UNIFORM, 20)
        self.assertEqual(a, S.season_null_quantile(UNIFORM, 20))
        self.assertTrue(0.05 < a < 0.4)
        self.assertLess(S.season_null_quantile(UNIFORM, 200), a)

    def results(self, boso_months, control_months=None):
        res = {"boso": region_res([row(3, "A", "s", 10, spans=spans_in_months(boso_months))])}
        res["central_us_control"] = region_res([row(3, "A", "s", 10, spans=spans_in_months(
            control_months or list(range(1, 13)) * 2))], scored=False)
        return res

    def test_c1_combined(self):
        gm = {r: {lag: UNIFORM for lag in S.LAGS} for r in ("boso", "central_us_control")}
        K = {"boso": 10, "central_us_control": 10}
        res = self.results([1] * 70, list(range(1, 13)) * 6)
        c = S.c1(res, None, S.all_flags(res, K), gm, lags=(3,))[3]
        self.assertEqual(c["n"], 142)
        self.assertTrue(c["judged"])
        self.assertFalse(c["holds"])
        self.assertAlmostEqual(c["limit"], c["null_q95"] + S.SEASON_TOLERANCE)
        self.assertAlmostEqual(c["statistic"], 70 / 142 * 7 / 12)
        res = self.results(list(range(1, 13)) * 6, list(range(1, 13)) * 6)
        c = S.c1(res, None, S.all_flags(res, K), gm, lags=(3,))[3]
        self.assertTrue(c["judged"] and c["holds"])
        res = self.results([7] * 9, list(range(1, 13)) * 11)          # 9 distinct episodes: not included
        c = S.c1(res, None, S.all_flags(res, K), gm, lags=(3,))[3]
        self.assertEqual(c["included"], ["central_us_control"])
        self.assertFalse(c["regions"]["boso"]["included"])
        res = self.results([1] * 20)                                  # 44 episodes in all: not testable
        c = S.c1(res, None, S.all_flags(res, K), gm, lags=(3,))[3]
        self.assertFalse(c["judged"])

    def test_c1_joins_overlapping_episodes(self):
        sp = spans_in_months([1] * 12)
        sp = [[a, a + 400, p] for a, _, p in sp]                     # all overlap: one distinct episode
        res = {"boso": region_res([row(3, "A", "s", 10, spans=sp)])}
        gm = {"boso": {lag: UNIFORM for lag in S.LAGS}}
        c = S.c1(res, None, S.all_flags(res, {"boso": 10}), gm, lags=(3,))[3]
        self.assertEqual(c["regions"]["boso"]["distinct"], 1)

    def test_distinct_peaks_spatial_join(self):
        near = [[0, 10, 5, [35.0], [140.0]], [5, 20, 15, [35.5], [140.0]]]      # about 56 km apart
        self.assertEqual(S.distinct_peaks(near), [10])
        far = [[0, 10, 5, [35.0], [140.0]], [5, 20, 15, [37.0], [140.0]]]       # about 222 km apart
        self.assertEqual(S.distinct_peaks(far), [5, 15])
        chain = far + [[8, 12, 9, [35.5, 36.5], [140.0, 140.0]]]               # links both
        self.assertEqual(len(S.distinct_peaks(chain)), 1)

    def test_lag30_kept(self):
        flags = {("g", 30, "A", "s1"): [], ("g", 30, "B", "s1"): ["coverage"]}
        self.assertTrue(S.lag30_kept(flags, {30: {"judged": True, "holds": True}}))
        self.assertFalse(S.lag30_kept(flags, {30: {"judged": True, "holds": False}}))
        self.assertFalse(S.lag30_kept(flags, {30: {"judged": False, "holds": True}}))
        flags[("g", 30, "A", "s2")] = ["saturated"]
        self.assertFalse(S.lag30_kept(flags, {30: {"judged": True, "holds": True}}))


class TestRecall(unittest.TestCase):
    def test_pairing_threshold_and_ties(self):
        K = {"g": 10, "h": 10}
        res = {"g": region_res([row(7, "A", "s%d" % i, 10, t20=t20block(1, 3, paired(3, 1, 0), ids=[i]))
                                for i in range(2)])}
        r = S.recall_lag(res, K, S.all_flags(res, K), 7)
        self.assertEqual(r["by_shift"]["1"]["entries"], 3)          # max over streams, not the sum
        self.assertFalse(r["judged"])
        res["h"] = region_res([row(7, "A", "s", 10, t20=t20block(1, 3, paired(3, 1, 0)))])
        r = S.recall_lag(res, K, S.all_flags(res, K), 7)
        self.assertEqual(r["by_shift"]["1"]["entries"], 6)
        self.assertTrue(r["judged"] and r["pass"])
        self.assertEqual(r["distinct_matched"], 3)                  # (g, 0), (g, 1), (h, 0)
        self.assertEqual((r["by_shift"]["1"]["true"], r["by_shift"]["1"]["copy"]), (3, 0))
        res["g"] = region_res([row(7, "A", "s%d" % i, 10, t20=t20block(1, 3, paired(3, 1, 0), ids=[0]))
                               for i in range(2)])
        r = S.recall_lag(res, K, S.all_flags(res, K), 7)
        self.assertEqual(r["distinct_matched"], 2)                  # the same entry in two streams counts once
        self.assertTrue(r["judged"])
        self.assertFalse(r["pass"])
        tie = [(y, 3, 1, 3 if y == 5 else 0) for y in t2.SHIFT_YEARS]
        res["h"] = region_res([row(7, "A", "s", 10, t20=t20block(1, 3, tie))])
        r = S.recall_lag(res, K, S.all_flags(res, K), 7)
        self.assertTrue(r["judged"])
        self.assertFalse(r["pass"])                                 # 3 true vs 3 copies at +5: a tie fails
        few = [(y, 3 if y in (-5, -4, -3, -2, -1) else 0, 1, 0) for y in t2.SHIFT_YEARS]
        res["h"] = region_res([row(7, "A", "s", 10, t20=t20block(1, 3, few))])
        r = S.recall_lag(res, K, S.all_flags(res, K), 7)
        self.assertEqual(len(r["usable_shifts"]), 5)
        self.assertFalse(r["judged"])

    def test_flagged_and_unscored_streams_are_left_out(self):
        K = {"g": 10, "c": 10}
        sat = t20block(5, 5, paired(5, 5, 5))
        res = {"g": region_res([row(7, "A", "s", 10, t20=sat), row(7, "B", "s", 10, t20=t20block(0, 5, paired(5, 0, 0)))]),
               "c": region_res([row(7, "A", "s", 10)], scored=False)}
        r = S.recall_lag(res, K, S.all_flags(res, K), 7)
        self.assertEqual((r["streams"], r["matched"], r["eligible"]), (1, 0, 5))

    def test_raw_version_is_reported(self):
        K = {"g": 10, "h": 10}
        judged = t20block(1, 3, paired(3, 1, 0))
        raw = t20block(2, 3, paired(3, 2, 0))
        res = {r: region_res([row(7, "A", "s", 10, t20=judged, raw=raw)]) for r in ("g", "h")}
        out = S.recall_all(res, K, S.all_flags(res, K))
        self.assertEqual(out["by_lag"][7]["by_shift"]["1"]["true"], 2)
        self.assertEqual(out["raw_by_lag"][7]["by_shift"]["1"]["true"], 4)
        self.assertEqual(set(out["by_region"]), {"g", "h"})


class TestDecide(unittest.TestCase):
    def parts(self, c1_fail=(), cover_fail=(), passed=(3, 7, 14), judged=(3, 7, 14), c1_untested=()):
        c1r = {lag: {"holds": lag not in c1_fail, "judged": lag not in c1_untested} for lag in S.LAGS}
        cov = {lag: {"holds": lag not in cover_fail} for lag in S.PRIMARY_LAGS}
        rec = {lag: {"judged": lag in judged, "pass": lag in passed} for lag in S.LAGS}
        return c1r, cov, rec

    def test_outcomes(self):
        self.assertEqual(S.decide(*self.parts())["outcome"], "P confirmed")
        self.assertEqual(S.decide(*self.parts(c1_fail=(3, 7)))["outcome"], "P not confirmed")
        d = S.decide(*self.parts(c1_fail=(3,)))
        self.assertEqual((d["outcome"], d["excluded_lags"]), ("P partly confirmed", [3]))
        d = S.decide(*self.parts(passed=()))
        self.assertEqual(d["outcome"], "P partly confirmed")       # a recall failure never gives 'not confirmed'
        self.assertTrue(any("recall not shown" in x for x in d["reasons"]))
        self.assertEqual(S.decide(*self.parts(cover_fail=(7,)))["outcome"], "P partly confirmed")
        d = S.decide(*self.parts(judged=()))
        self.assertIn("recall not testable at any primary lag", d["reasons"])
        d = S.decide(*self.parts(c1_fail=(3,), passed=(3, 7)))     # an excluded lag cannot pass recall
        self.assertEqual(d["recall_passed"], [7])
        d = S.decide(*self.parts(cover_fail=(3,), c1_fail=(3,)))
        self.assertEqual(d["coverage_fail"], [])
        d = S.decide(*self.parts(c1_untested=(14,)))
        self.assertEqual((d["outcome"], d["c1_untested"]), ("P partly confirmed", [14]))
        self.assertTrue(S.decide(*self.parts())["lag30_dropped"])
        self.assertFalse(S.decide(*self.parts(), keep30=True)["lag30_dropped"])


class TestEvaluate(unittest.TestCase):
    def test_without_any_list(self):
        rows = [row(lag, pas, "s", 12, spans=spans_in_months(list(range(1, 13)) * 2))
                for lag in S.LAGS for pas in ("A", "B")]
        results = {"central_us_control": region_res(rows, scored=False)}
        K = {"central_us_control": 12}
        e = S.evaluate(results, K, S.grid_months_of(results))
        self.assertEqual(e["decision"]["outcome"], "P partly confirmed")
        self.assertIn("recall not testable at any primary lag", e["decision"]["reasons"])
        self.assertEqual(e["recall"]["by_region"], {})
        text = S.summary_text("t", {}, e, results, K)
        self.assertIn("OUTCOME: P partly confirmed", text)

    def test_with_a_list(self):
        rows = [row(lag, "A", "s", 12, spans=spans_in_months(list(range(1, 13)) * 10),
                    t20=t20block(3, 6, paired(6, 3, 0))) for lag in S.LAGS]
        results = {"boso": region_res(rows)}
        results["boso"]["t20_entries"] = {str(lag): {"scored": ["a"], "usable_copies": {}} for lag in S.LAGS}
        K = {"boso": 12}
        e = S.evaluate(results, K, S.grid_months_of(results))
        self.assertEqual(e["decision"]["outcome"], "P confirmed")
        self.assertIn("OUTCOME: P confirmed", S.summary_text("t", {"x": 1}, e, results, K))

if __name__ == "__main__":
    unittest.main()
