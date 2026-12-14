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


def row(lag, pas, stream, k, *, matched=0, eligible=0, baseline=0.1, shifts=(), flagged=False, episodes=10,
        winter=4, grid_winter=0.414, cover=0.05, above=0, weak=None):
    e = {"matched": matched, "eligible": eligible, "recall": matched / eligible if eligible else None,
         "baseline_mean": baseline, "flagged": flagged,
         "baseline_by_shift": [{"years": y, "matched": m, "eligible": n, "recall": m / n if n else None}
                               for y, m, n in shifts]}
    if weak is not None:
        e["weak"] = weak
    return {"lag": lag, "pass": pas, "stream": stream, "by_k": {str(k): e},
            "extras": {"episodes": episodes, "winter": winter, "grid_winter_share": grid_winter,
                       "cover_share": cover, "above_cap_any": above, "span_days_max": 10}}


def region_res(rows, scored=True):
    return {"rows": rows, "catalogue_entries": 3 if scored else 0, "weak_entries": 0, "top": {}}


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
        r = row(3, "A", "s", 10)
        self.assertEqual(S.stream_flags(r, 10, True), [])
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, flagged=True), 10, True), ["short_or_floor"])
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, baseline=0.6), 10, True), ["saturated"])
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, baseline=0.6), 10, False), [])
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, cover=0.41), 10, False), ["coverage"])
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, above=2), 10, False), ["coverage"])
        self.assertEqual(S.stream_flags(row(3, "A", "s", 10, above=1), 10, False), [])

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


class TestCriteria(unittest.TestCase):
    def results(self, w3=4, w30=4, flagged30=False):
        rows = []
        for lag in S.LAGS:
            for pas in ("A", "B"):
                rows.append(row(lag, pas, "s1", 10, winter={3: w3, 30: w30}.get(lag, 4),
                                flagged=flagged30 and lag == 30))
        return {"boso": region_res(rows), "central_us_control": region_res(
            [row(lag, "A", "s1", 18, episodes=18, winter=7) for lag in S.LAGS], scored=False)}

    def test_c1_limits(self):
        K = {"boso": 10, "central_us_control": 18}
        res = self.results()
        c = S.c1(res, K, S.all_flags(res, K))
        self.assertAlmostEqual(c[3]["share"], (4 + 4 + 7) / 38)
        self.assertAlmostEqual(c[3]["p0"], 0.414)
        self.assertAlmostEqual(c[3]["lower"], 0.414 - 0.086)
        self.assertTrue(c[3]["upper_ok"] and c[3]["lower_ok"])
        res = self.results(w3=10)
        c = S.c1(res, K, S.all_flags(res, K))
        self.assertFalse(c[3]["upper_ok"])
        res = self.results(w3=0)
        c = S.c1(res, K, S.all_flags(res, K))
        self.assertTrue(c[3]["upper_ok"])
        self.assertFalse(c[3]["lower_ok"])

    def test_c1_lag30_uses_unflagged_streams(self):
        K = {"boso": 10, "central_us_control": 18}
        res = self.results(w30=10, flagged30=True)
        c = S.c1(res, K, S.all_flags(res, K))
        self.assertEqual(c[30]["n"], 18)
        self.assertTrue(c[30]["upper_ok"])

    def test_recall(self):
        K = {"g": 10}
        rows = [row(7, "A", "s%d" % i, 10, matched=3, eligible=4, shifts=SHIFTS_LOW) for i in range(2)]
        res = {"g": region_res(rows)}
        flags = S.all_flags(res, K)
        r = S.recall_lag(res, K, flags, 7)
        self.assertEqual((r["entries"], r["matched"], r["eligible"]), (4, 6, 8))
        self.assertFalse(r["judged"])                        # 4 entries < 5
        rows = [row(7, "A", "s%d" % i, 10, matched=3, eligible=5, shifts=SHIFTS_LOW) for i in range(2)]
        res = {"g": region_res(rows)}
        r = S.recall_lag(res, K, S.all_flags(res, K), 7)
        self.assertTrue(r["judged"] and r["pass"])
        hi = SHIFTS_LOW[:-1] + [(5, 2, 2)]
        rows = [row(7, "A", "s%d" % i, 10, matched=3, eligible=5, shifts=hi) for i in range(2)]
        res = {"g": region_res(rows)}
        r = S.recall_lag(res, K, S.all_flags(res, K), 7)
        self.assertTrue(r["judged"])
        self.assertFalse(r["pass"])
        rows = [row(7, "A", "s", 10, matched=3, eligible=5, shifts=SHIFTS_LOW[:7])]
        res = {"g": region_res(rows)}
        self.assertFalse(S.recall_lag(res, K, S.all_flags(res, K), 7)["judged"])   # 7 shifts < 8

    def test_recall_skips_flagged_and_unscored(self):
        K = {"g": 10, "c": 10}
        rows = [row(7, "A", "s", 10, matched=5, eligible=5, shifts=SHIFTS_LOW, baseline=0.6),
                row(7, "B", "s", 10, matched=0, eligible=5, shifts=SHIFTS_LOW)]
        res = {"g": region_res(rows), "c": region_res([row(7, "A", "s", 10, matched=5, eligible=5)], False)}
        r = S.recall_lag(res, K, S.all_flags(res, K), 7)
        self.assertEqual((r["streams"], r["matched"], r["eligible"]), (1, 0, 5))

    def test_decide(self):
        def c1r(upper=True, lower=True):
            return {lag: {"judged": True, "upper_ok": upper, "lower_ok": lower} for lag in S.LAGS}

        cov = {lag: {"holds": True} for lag in S.PRIMARY_LAGS}
        rec = {lag: {"judged": True, "pass": True} for lag in S.LAGS}
        self.assertEqual(S.decide(c1r(), cov, rec)["outcome"], "P confirmed")
        self.assertEqual(S.decide(c1r(upper=False), cov, rec)["outcome"], "P not confirmed")
        self.assertEqual(S.decide(c1r(lower=False), cov, rec)["outcome"], "P partly confirmed")
        bad = {**cov, 7: {"holds": False}}
        self.assertEqual(S.decide(c1r(), bad, rec)["outcome"], "P partly confirmed")
        none = {lag: {"judged": True, "pass": False} for lag in S.LAGS}
        self.assertEqual(S.decide(c1r(), cov, none)["outcome"], "P not confirmed")
        one = {**none, 3: {"judged": True, "pass": True}}
        self.assertEqual(S.decide(c1r(), cov, one)["outcome"], "P partly confirmed")
        unjudged = {lag: {"judged": False, "pass": False} for lag in S.LAGS}
        d = S.decide(c1r(), cov, unjudged)
        self.assertEqual(d["outcome"], "P partly confirmed")
        self.assertIn("recall not testable at any primary lag", d["reasons"])
        c = c1r()
        c[30] = {"judged": True, "upper_ok": False, "lower_ok": True}
        d = S.decide(c, cov, rec)
        self.assertEqual(d["outcome"], "P confirmed")
        self.assertTrue(d["lag30_dropped"])


if __name__ == "__main__":
    unittest.main()
