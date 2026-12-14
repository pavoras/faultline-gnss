"""Tests for the T019 runner of the Line A revision (scripts/lineA_T019.py), on synthetic inputs."""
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
from faultline import tier2 as t2  # noqa: E402

SCRIPTS = os.path.abspath(os.path.join(ROOT, "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

S = importlib.import_module("lineA_T019")


def row(lag, pas, stream, k, baseline=0.2, excess=0.1, events=()):
    return {"lag": lag, "pass": pas, "stream": stream,
            "by_k": {str(k): {"baseline_mean": baseline, "excess": excess, "recall": None if excess is None
                              else (baseline or 0) + excess, "events": list(events)}}}


def ev(date, first=None, last=None, footprint=(0,), n_fragments=1):
    return {"peak_date": date, "first_date": first or date, "last_date": last or date,
            "footprint": list(footprint), "n_fragments": n_fragments}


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

    def test_commands_are_fixed(self):
        p = S.network_command("P", "hawaii")
        a1 = S.network_command("A1", "cascadia")
        self.assertEqual(p[p.index("--lags") + 1], "3,7,14,30,60,120")
        self.assertEqual(p[p.index("--passes") + 1], "A")
        self.assertEqual(a1[a1.index("--passes") + 1], "A,B")
        self.assertEqual(p[p.index("--seasonal-max-lag") + 1], "60")
        self.assertEqual(p[p.index("--seasonal-scale") + 1], "site")
        self.assertEqual(p[p.index("--seasonal-stat") + 1], "region")
        self.assertNotIn("--seasonal-stat", a1)
        self.assertEqual(p[p.index("--run") + 1], os.path.join(S.T018, "hawaii", "station", "d2"))
        self.assertEqual(p[p.index("--out") + 1], os.path.join(S.OUT, "P", "hawaii", "network"))
        self.assertIn("--region=18.5,20.5,-156.5,-154.5", p)

    def test_variants(self):
        self.assertEqual(t2.check_options(S.VARIANTS["P"]["options"])["merge_cap"],
                         {"span_lags": 2.0, "span_days": 90.0, "extent_km": 600.0})
        a2 = t2.check_options(S.VARIANTS["A2"]["options"])
        self.assertEqual(dict(a2, baseline_by_shift=False), t2.OPTION_DEFAULTS)
        self.assertEqual(S.VARIANTS["A0"]["network_run"], "T018")
        self.assertEqual(S.VARIANTS["A2"]["network_run"], "P")

    def test_manifest_detects_changes(self):
        with tempfile.TemporaryDirectory() as d:
            for rel in ("r/station/d2", "r/station/d2/lag3", "r/station/d2/lag240"):
                os.makedirs(os.path.join(d, rel))
            for rel, text in (("r/station/d2/top.json", "a"), ("r/station/d2/lag3/grid.npy", "b"),
                              ("r/station/d2/lag240/grid.npy", "c")):
                with open(os.path.join(d, rel), "w") as f:
                    f.write(text)
            text = S.manifest_text(d, ["r/station/d2"], lags=(3,))
            self.assertEqual(text.splitlines()[0], "path,bytes,sha256")
            self.assertEqual([ln.split(",")[0] for ln in text.splitlines()[1:]],
                             ["r/station/d2/lag3/grid.npy", "r/station/d2/top.json"])
            man = os.path.join(d, "m")
            with mock.patch.object(S, "manifest_roots", lambda kind: (d, ["r/station/d2"])), \
                    mock.patch.object(S, "MANIFEST_DIR", man), mock.patch.object(S, "LAGS", (3,)), \
                    mock.patch.object(S, "manifest_text", lambda root, rels: text_of(root, rels)):
                S.bind_manifests(write=True)
                S.bind_manifests(write=False)
                with open(os.path.join(d, "r/station/d2/lag3/grid.npy"), "w") as f:
                    f.write("B")
                with self.assertRaises(lk.GateError):
                    S.bind_manifests(write=False)
                with open(os.path.join(d, "r/station/d2/lag3/grid.npy"), "w") as f:
                    f.write("b")
                S.bind_manifests(write=False)
                with open(os.path.join(d, "r/station/d2/lag3/extra.npy"), "w") as f:
                    f.write("x")
                with self.assertRaises(lk.GateError):
                    S.bind_manifests(write=False)

    @unittest.skipUnless(os.path.isfile(r"D:\Faultline\derived\station_quality.csv")
                         and os.path.isfile(r"D:\Faultline\raw\ngl\meta\steps.txt"), "metadata files not present")
    def test_verify_inputs_detects_changes(self):
        with tempfile.TemporaryDirectory() as d:
            files = {"k_values": S.runner.K_FILE, "steps": S.runner.STEPS}
            with mock.patch.object(S, "registered_files", lambda: files), \
                    mock.patch.object(S, "bind_manifests", lambda write: None):
                reg = json.loads(json.dumps(S.expected_inputs("abc")))
                S.verify_inputs(reg)
                for path, value in ((("K", "cascadia"), 45), (("criteria", "C1", "max_share"), 0.6),
                                    (("variants", "P", "options", "merge_cap", "extent_km"), 700.0),
                                    (("injection", "cases", "S4", "amplitudes"), [1.0]),
                                    (("seasonal", "max_lag"), 120), (("out",), "X"),
                                    (("c2_judged", "cascadia", "judged"), []),
                                    (("files", "steps", "sha256"), "0" * 64)):
                    bad = json.loads(json.dumps(reg))
                    node = bad
                    for key in path[:-1]:
                        node = node[key]
                    node[path[-1]] = value
                    with self.assertRaises(lk.GateError, msg=str(path)):
                        S.verify_inputs(bad)
                bad = json.loads(json.dumps(reg))
                bad["commands"]["P"]["hawaii"] = bad["commands"]["P"]["hawaii"][:-2]
                with self.assertRaises(lk.GateError):
                    S.verify_inputs(bad)


_manifest = S.manifest_text


def text_of(root, rels):
    """The manifest of lag 3 only (the patched `manifest_text` of the test)."""
    return _manifest(root, rels, lags=(3,))


class TestCriteria(unittest.TestCase):
    K = {"cascadia": 4, "hawaii": 2, "swjapan": 3, "ceurope": 2}

    def region(self, rows, catalogue=True):
        return {"rows": rows, "catalogue_entries": 17 if catalogue else 0}

    def test_judged_set_from_t018_alone(self):
        k = 4
        t = {"cascadia": self.region([row(3, "A", "s1", k, 0.3), row(3, "A", "s2", k, 0.3),
                                      row(7, "A", "s1", k, 0.6), row(7, "A", "s2", k, 0.51),
                                      row(7, "B", "s1", k, 0.5), row(14, "A", "s1", k, None, None),
                                      row(60, "A", "s1", k, 0.3)]),
             "ceurope": self.region([row(3, "A", "s1", 2)], catalogue=False)}
        j = S.judged_streams(t, self.K)
        self.assertEqual(set(j), {"cascadia"})
        st = j["cascadia"]["streams"]
        self.assertTrue(st[(3, "A", "s1")])
        self.assertFalse(st[(7, "A", "s1")])                 # above 0.5
        self.assertTrue(st[(7, "B", "s1")])                  # 0.5 is not above the limit
        self.assertFalse(st[(14, "A", "s1")])                # no baseline
        self.assertNotIn((60, "A", "s1"), st)                # not a C2 lag of Cascadia
        self.assertEqual(j["cascadia"]["lags"], {3: True, 7: False, 14: False})
        js = S.judged_to_json(j)
        self.assertEqual(js["cascadia"]["judged"], ["3/A/s1", "3/A/s2", "7/B/s1"])
        self.assertEqual(js["cascadia"]["lags"], {"3": True, "7": False, "14": False})
        self.assertEqual(S.judged_from_json(json.loads(json.dumps(js))), j)

    def test_c1(self):
        k = self.K
        res = {"cascadia": self.region([row(7, "A", "local_C1H", k["cascadia"],
                                            events=[ev("2010-01-05"), ev("2010-06-05")]),
                                        row(7, "B", "local_C1H", k["cascadia"], events=[ev("2010-12-05")]),
                                        row(14, "A", "local_C1H", k["cascadia"], events=[ev("2010-07-01")]),
                                        row(3, "A", "local_C1H", k["cascadia"], events=[ev("2010-01-01")])]),
               "hawaii": self.region([row(7, "A", "local_C1H", k["hawaii"], events=[ev("2011-03-31")])])}
        r = S.c1(res, k)
        cells = {(c["stream"], c["lag"]): c for c in r["cells"]}
        self.assertEqual(set(cells), {("local_C1H", 7), ("local_C1H", 14)})       # lag 3 not in C1
        self.assertEqual((cells[("local_C1H", 7)]["winter"], cells[("local_C1H", 7)]["n"]), (3, 4))
        self.assertAlmostEqual(cells[("local_C1H", 7)]["share"], 0.75)
        self.assertEqual(cells[("local_C1H", 7)]["by_region"], {"cascadia": 2 / 3, "hawaii": 1.0})
        self.assertFalse(r["shares_hold"])
        self.assertEqual(r["failing"], [["local_C1H", 7]])
        self.assertEqual(r["over_correction"], [["local_C1H", 14]])
        res["cascadia"]["rows"][0]["by_k"]["4"]["events"] = [ev("2010-04-05"), ev("2010-06-05")]
        res["hawaii"]["rows"][0]["by_k"]["2"]["events"] = [ev("2011-04-01")]
        r = S.c1(res, k)
        self.assertAlmostEqual(r["cells"][0]["share"], 0.25)
        self.assertTrue(r["shares_hold"])
        res["cascadia"]["rows"][1]["by_k"]["4"]["events"] = [ev("2010-11-01"), ev("2010-11-02")]
        res["hawaii"]["rows"][0]["by_k"]["2"]["events"] = []
        self.assertAlmostEqual(S.c1(res, k)["cells"][0]["share"], 0.5)
        self.assertTrue(S.c1(res, k)["shares_hold"])          # 0.50 is at the limit

    def c2_case(self, ds, k=4, region="cascadia", lag=7):
        rows_p, rows_t, streams = [], [], {}
        for i, d in enumerate(ds):
            rows_p.append(row(lag, "A", "s%d" % i, k, 0.2, 0.2 + d))
            rows_t.append(row(lag, "A", "s%d" % i, k, 0.2, 0.2))
            streams[(lag, "A", "s%d" % i)] = True
        judged = {region: {"streams": streams, "lags": {lag: True}}}
        r = S.c2({region: self.region(rows_p)}, {region: self.region(rows_t)}, {region: k}, judged)
        return r[region]

    def test_c2(self):
        r = self.c2_case([0.0] * 8)
        self.assertTrue(r["holds"])
        self.assertEqual((r["n"], r["losses"], r["gains"]), (8, 0, 0))
        r = self.c2_case([-0.07] * 5 + [0.0] * 3)           # median below -0.06
        self.assertTrue(r["fail_median"])
        self.assertFalse(r["holds"])
        r = self.c2_case([-0.12] * 3 + [0.0] * 9)           # 3 net losses of 12 (limit 3)
        self.assertTrue(r["fail_net"])
        self.assertFalse(r["fail_median"])
        r = self.c2_case([-0.12] * 3 + [0.12] + [0.0] * 8)  # net 2
        self.assertTrue(r["holds"])
        r = self.c2_case([-0.12] * 4 + [0.0] * 12)          # 4 of 16: limit max(3, 4) = 4
        self.assertFalse(r["holds"])
        r = self.c2_case([-0.12] * 4 + [0.0] * 13)          # limit 4.25
        self.assertTrue(r["holds"])
        r = self.c2_case([-0.10] * 4 + [0.0] * 4)           # above -0.11: not a loss; median -0.05
        self.assertTrue(r["holds"])
        self.assertEqual(r["losses"], 0)
        r = self.c2_case([])
        self.assertFalse(r["holds"])
        self.assertEqual(r["reason"], "no judged streams")

    def test_c2_saturation_in_the_variant(self):
        def case(baselines):
            k = 4
            p = self.region([row(7, "A", "s%d" % i, k, b, None if b is None else 0.2) for i, b in enumerate(baselines)])
            t = self.region([row(7, "A", "s%d" % i, k, 0.2, 0.2) for i in range(len(baselines))])
            judged = {"cascadia": {"streams": {(7, "A", "s%d" % i): True for i in range(len(baselines))},
                                   "lags": {7: True}}}
            return S.c2({"cascadia": p}, {"cascadia": t}, {"cascadia": k}, judged)["cascadia"]
        r = case([0.6, 0.6] + [0.2] * 6)                     # 2 of 8 saturated: not above a quarter
        self.assertTrue(r["holds"])
        self.assertEqual((r["n"], r["n_judged"], r["n_saturated"]), (8, 8, 2))
        self.assertEqual(r["saturated"], ["7/A/s0", "7/A/s1"])
        r = case([0.6, 0.6, 0.51] + [0.2] * 5)               # 3 of 8 saturated
        self.assertTrue(r["fail_saturation"])
        self.assertFalse(r["holds"])
        self.assertEqual(r["n"], 8)                          # saturated streams keep their d
        r = case([None, None, None] + [0.2] * 5)             # unknown baseline counts as saturated
        self.assertTrue(r["fail_saturation"])
        self.assertEqual((r["n"], r["missing"]), (5, 3))

    def test_c2_skips_unjudged_streams_lags_and_other_lags(self):
        k = 4
        p = self.region([row(7, "A", "a", k, 0.2, -0.5), row(7, "A", "b", k, 0.2, 0.0),
                         row(60, "A", "a", k, 0.2, -0.5), row(14, "A", "a", k, 0.2, -0.5)])
        t = self.region([row(7, "A", "a", k, 0.2, 0.0), row(7, "A", "b", k, 0.2, 0.0),
                         row(60, "A", "a", k, 0.2, 0.0), row(14, "A", "a", k, 0.2, 0.0)])
        judged = {"cascadia": {"streams": {(7, "A", "a"): False, (7, "A", "b"): True, (60, "A", "a"): True,
                                           (14, "A", "a"): True},
                               "lags": {7: True, 60: True, 14: False}}}
        r = S.c2({"cascadia": p}, {"cascadia": t}, {"cascadia": k}, judged)["cascadia"]
        self.assertEqual(r["n"], 1)                          # only lag 7 stream b (60 not a C2 lag in Cascadia)
        self.assertEqual(r["d"], [0.0])
        self.assertFalse(S.c2({"cascadia": p}, {"cascadia": t}, {"cascadia": k}, judged)["hawaii"]["holds"])

    def test_outcome(self):
        self.assertEqual(S.decide(True, True, "pass", True)["outcome"], "P adopted")
        self.assertEqual(S.decide(True, True, "not testable", True)["outcome"], "P adopted")
        for args, failed in (((False, True, "pass", True), ["C1"]), ((True, False, "pass", True), ["C2"]),
                             ((True, True, "fail", True), ["NY"]), ((True, True, "pass", False), ["LG"]),
                             ((False, False, "fail", False), ["C1", "C2", "NY", "LG"])):
            d = S.decide(*args)
            self.assertEqual((d["outcome"], d["failed"]), ("rework", failed))
        self.assertFalse(hasattr(S, "RERUN_ADOPTION"))
        self.assertNotIn("decision_order", S.CRITERIA)

    def test_episode_extras(self):
        lat = np.array([0.0, 0.0, 0.0])
        lon = np.array([0.0, 1.0, 6.0])                      # 111 km and 667 km from site 0
        events = [ev("2010-01-10", "2010-01-01", "2010-04-20", (0, 1), 3),   # span 109 > 2*7+90
                  ev("2010-06-10", "2010-06-01", "2010-06-05", (0, 2), 1),   # extent 667 km
                  ev("2010-12-10", "2010-12-01", "2010-12-02", (1,), 2)]
        x = S.episode_extras(events, 7, lat, lon)
        self.assertEqual((x["above_span_cap"], x["above_extent_cap"]), (1, 1))
        self.assertEqual(x["fragments_joined"], 3)
        self.assertEqual((x["n_sites_median"], x["n_sites_max"], x["span_days_max"]), (2.0, 2, 109))
        self.assertEqual(x["winter"], 2)
        self.assertEqual(sum(x["months"]), 3)
        self.assertEqual(S.episode_extras([], 7, lat, lon)["n_sites_median"], None)


class TestInjectionRules(unittest.TestCase):
    def test_free_window(self):
        m = S.ir.mjd
        ranked = {"s": {"events": [(0, 5, (m("2010-06-20") - 1.5 * 7, m("2010-06-20") + 1.5 * 7), [5], 3.0)]}}
        near = {5, 6}
        self.assertFalse(S.window_free([ranked], "2010-06-15", 5, near))
        self.assertFalse(S.window_free([{}, ranked], "2010-06-30", 5, near))    # 2010-06-25 within 5 days
        self.assertTrue(S.window_free([ranked], "2010-07-10", 5, near))
        self.assertTrue(S.window_free([ranked], "2010-06-15", 5, {7}))          # not near
        self.assertTrue(S.window_free([], "2010-06-15", 5, near))

    def test_s_onsets(self):
        busy = {"2006-02-15", "2007-04-15", "2012-04-15", "2010-10-15", "2015-10-15"}
        used, per = S.s_onsets(lambda d: d not in busy)
        self.assertEqual(used, ["2011-02-15", "2016-04-15", "2008-06-15", "2009-08-15"])
        self.assertEqual(per[4], {"bin": "10-15", "onset": None})              # 2016 already used
        self.assertEqual(len(S.s_candidates()), 15)

    def test_ny_and_lg_onsets(self):
        busy = {"2006-12-30", "2008-01-15", "2009-12-15"}
        self.assertEqual(S.ny_winters(lambda d: d not in busy), [2008, 2010, 2011])
        self.assertEqual(S.ny_dates(2006), ["2006-12-15", "2006-12-30", "2007-01-15"])
        self.assertEqual(S.ny_winters(lambda d: False), [])
        self.assertEqual(S.lg_onset(lambda d: True), "2012-08-01")
        self.assertEqual(S.lg_onset(lambda d: d not in {"2012-08-01", "2008-08-01"}), "2009-08-01")
        self.assertIsNone(S.lg_onset(lambda d: False))
        self.assertEqual(len(S.lg_candidates()), 9)

    def test_ratios_and_thresholds(self):
        self.assertEqual(S.ratio_of(None), 0.0)
        self.assertEqual(S.ratio_of([None, 0.7]), 0.7)
        self.assertEqual(S.best_ratio({"a": [5, 1.2], "b": [None, 0.9], "c": None}), ("a", 5, 1.2))
        self.assertEqual(S.best_ratio({"a": [5, 1.2], "b": [2, 1.2]}), ("b", 2, 1.2))
        m = {"0": [None, None], "1": [[None, "s", 0.5], None], "2": [[3, "s", 1.1], [None, "s", 0.9]],
             "4": [[1, "s", 2.0], [2, "s", 1.5]]}
        self.assertEqual(S.threshold_mm(m, [1.0, 2.0, 4.0]), 2.0)
        self.assertIsNone(S.threshold_mm({"1": [None, None]}, [1.0]))

    def test_ny_rule(self):
        med, q, ok = S.ny_rule({2008: [1.0, 1.1, 1.0], 2010: [2.0, 1.0, 2.0], 2011: [1.0, 1.0, 1.0]})
        self.assertAlmostEqual(med, 1.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(q[2010], 0.5)
        med, q, ok = S.ny_rule({2008: [1.0, 0.7, 1.0], 2010: [1.0, 0.75, 1.0], 2011: [1.0, 2.0, 1.0]})
        self.assertAlmostEqual(med, 0.75)
        self.assertFalse(ok)
        self.assertFalse(S.ny_rule({2008: [0.0, 1.0, 0.0]})[2])                # undefined quotient
        self.assertFalse(S.ny_rule({})[2])
        self.assertTrue(S.ny_rule({2008: [1.0, 1.25, 1.0]})[2])

    def test_ny_testability(self):
        self.assertEqual(S.ny_region_status([2006, 2007], True), "not testable")
        self.assertEqual(S.ny_region_status([2006, 2007, 2009], True), "pass")
        self.assertEqual(S.ny_region_status([2006, 2007, 2009], False), "fail")
        self.assertEqual(S.ny_overall(["not testable", "pass"]), "pass")
        self.assertEqual(S.ny_overall(["fail", "pass"]), "fail")
        self.assertEqual(S.ny_overall(["not testable", "fail"]), "fail")
        self.assertEqual(S.ny_overall(["not testable", "not testable"]), "not testable")
        q = S.per_stream_quotients({"a": {2008: [1.0, 0.5, 1.0], 2009: [1.0, 0.7, 1.0]}, "b": {2008: [0.0, 1.0, 0.0]}})
        self.assertAlmostEqual(q["a"], 0.6)
        self.assertIsNone(q["b"])

    def test_lg_rule(self):
        self.assertTrue(S.lg_rule({"a": [3, 1.6], "b": [None, 0.4]}, {"a": [1, 2.0]})["pass"])
        self.assertFalse(S.lg_rule({"a": [4, 1.6]}, {"a": [1, 2.0]})["pass"])   # not in the top 3
        self.assertFalse(S.lg_rule({"a": [1, 1.5]}, {"a": [1, 2.0]})["pass"])   # ratio below 0.8 of A0
        self.assertFalse(S.lg_rule({"a": [None, 1.9]}, {"a": [1, 2.0]})["pass"])
        per = S.lg_rule({"a": [3, 1.6], "b": None}, {"a": [1, 2.0], "c": [None, 0.3]})["per_stream"]
        self.assertEqual(per["a"], {"P": 1.6, "A0": 2.0, "rank_P": 3, "rank_A0": 1})
        self.assertEqual(per["c"], {"P": 0.0, "A0": 0.3, "rank_P": None, "rank_A0": None})

    def test_injection_settings_and_consistency(self):
        S.check_injection_settings()
        with mock.patch.object(S, "INJ_VARIANTS", {"P": "site", "A0": "none"}):
            with self.assertRaises(lk.GateError):
                S.check_injection_settings()
        with mock.patch.dict(S.VARIANTS, {"P": dict(S.VARIANTS["P"], options={"merge_km": 100.0})}):
            with self.assertRaises(lk.GateError):
                S.check_injection_settings()
        m = S.ir.mjd
        main = {"P": {"hawaii": {"rows": [row(7, "A", "s1", 2, events=[ev("2010-01-05", footprint=(2, 1))]),
                                          row(7, "A", "s2", 2, events=[ev("2010-01-05")]),
                                          row(7, "B", "s1", 2, events=[])]}}}
        bases = {("hawaii", 7, "P"): {"s1": {"events": [(m("2010-01-05"), 1, (0, 0), [1, 2], 3.0)]},
                                      "s2": {"events": []}}}
        r = S.topk_consistency(main, bases, {"hawaii": 2})
        self.assertFalse(r["all_identical"])
        self.assertEqual(r["cells"]["hawaii/7/P"], {"streams": 2, "identical": 1, "differ": ["s2"]})

    def test_an(self):
        dates0 = [{"local_C1H": [None, 0.5], "local_C2H": None, "local_C1U": [1, 3.0]},
                  {"local_C1H": [None, 0.7], "local_C2H": [None, 0.2]}]
        med = S.an_medians(dates0)
        self.assertEqual(set(med), {"local_C1H", "local_C2H"})
        self.assertAlmostEqual(med["local_C1H"], 0.6)
        self.assertAlmostEqual(med["local_C2H"], 0.1)
        flags = S.an_flag({"P": {"x": 0.5}, "A0": {"x": 0.5}}, {"P": {"x": 0.6}, "A0": {"x": 0.9}})
        self.assertTrue(flags["x"]["flag"])                  # 0.1 < 0.5 * 0.4
        flags = S.an_flag({"P": {"x": 0.5}, "A0": {"x": 0.5}}, {"P": {"x": 0.8}, "A0": {"x": 0.9}})
        self.assertFalse(flags["x"]["flag"])
        self.assertEqual(S.top_k_matches([None, [None, "s", 0.2], [3, "s", 1.0]]), 1)


class FakeRegion:
    """Stand-in for `lineA_inject_rank.Region`: 20 sites on a line, weekly grid 2005-2017, zero field."""

    def __init__(self, t018, region, cache, processes):
        self.region = region
        self.lat = np.zeros(20)
        self.lon = np.arange(20) * 0.5
        self.grid_ = np.arange(S.ir.mjd("2005-01-03"), S.ir.mjd("2017-12-01"), 7)
        self.ctx = mock.Mock()
        self.ctx.grid = lambda lag: self.grid_

    def z(self, lag):
        return [np.zeros((20, len(self.grid_)), dtype=np.float32) for _ in range(3)]

    q = z

    def pick_sites(self, centre, n, lag, onsets):
        return np.arange(n)

    def increments(self, sites, lag, onsets, duration, vector):
        out = {}
        for s in sites:
            dz = np.zeros((len(self.grid_), 3))
            for o in onsets:
                i = np.searchsorted(self.grid_, S.ir.mjd(o))
                dz[i:i + 2, 0] = 1.0
            out[int(s)] = dz
        return out


def fake_detect(reg, lag, field, variant, k, options):
    """One stream per statistic; a detection at every grid time where site 0 or 1 is non-zero; the top-K
    list holds a real episode on 2008-06-20 at site 10 (busy window) and the injected ones (value > 4)."""
    out = {}
    for stream in ("local_C1H", "local_C2H", "regional_C1U"):
        v = np.abs(field[0][:2]).max(axis=0)
        t = np.flatnonzero(v > 0)
        st = mock.Mock()
        st.site = np.zeros(len(t), dtype=np.int64)
        st.mjd = reg.grid_[t]
        st.value = v[t].astype(np.float64)
        busy = S.ir.mjd("2008-06-20")
        events = [(busy, 10, (busy - 10, busy + 10), [10], 9.0)]
        for m, val in zip(st.mjd, st.value):
            if val > 4:
                events.append((int(m), 0, (m - 10, m + 10), [0, 1], float(val)))
        out[stream] = {"u": 2.0, "found": len(events), "flagged": False, "stream_events": st, "lag": lag,
                       "events": events}
    return out


def synthetic_results(shift=0.0, winter_share=0.4):
    out = {}
    for region, k in TestCriteria.K.items():
        rows = []
        for lag in S.LAGS:
            for pas in S.runner.PASSES[region]:
                for st in ("local_C1H", "regional_C2U"):
                    n_w = int(round(winter_share * 10))
                    events = [ev("2010-01-1%d" % i, footprint=(0, 1)) for i in range(n_w)] +                              [ev("2010-07-1%d" % i, footprint=(0, 1)) for i in range(10 - n_w)]
                    r = row(lag, pas, st, k, 0.3 if region != "ceurope" else None,
                            (0.1 + shift) if region != "ceurope" else None, events)
                    r["extras"] = S.episode_extras(events, lag, np.zeros(2), np.zeros(2))
                    rows.append(r)
        out[region] = {"rows": rows, "catalogue_entries": 0 if region == "ceurope" else 17}
    return out


class TestPipeline(unittest.TestCase):
    """The injection cases, the evaluation and the summary on stand-ins (no real field is read)."""

    def test_injection_evaluation_and_summary(self):
        with mock.patch.object(S.ir, "Region", FakeRegion), mock.patch.object(S.ir, "detect_and_rank", fake_detect):
            inj = S.Injection(TestCriteria.K, lambda msg: None).run_all()
        self.assertEqual(set(inj), {"S4", "S15", "AN", "NY", "LG"})
        self.assertEqual(inj["S4"]["onsets"], ["2006-02-15", "2007-04-15", "2008-06-15", "2009-08-15",
                                               "2010-10-15"])
        self.assertEqual(inj["S15"]["onsets"][2], "2013-06-15")             # the real episode is near site 10
        self.assertEqual(set(inj["S4"]["threshold_mm"]), {"3", "7"})
        self.assertEqual(inj["S4"]["threshold_mm"]["7"], {"P": 8.0, "A0": 8.0})
        self.assertEqual(inj["AN"]["shikoku_january"], {"P": 0, "A0": 0})
        self.assertEqual(inj["AN"]["top_k_matches"]["P"], {"0": 0, "4": 0})
        self.assertEqual(inj["NY"]["regions"]["swjapan"]["winters"], [2006, 2007, 2008])
        self.assertTrue(inj["NY"]["pass"])
        self.assertEqual(inj["NY"]["status"], "pass")
        self.assertEqual(inj["NY"]["regions"]["swjapan"]["status"], "pass")
        self.assertEqual(set(inj["NY"]["regions"]["swjapan"]["median_quotient_per_stream"]["P"]),
                         {"local_C1H", "local_C2H", "regional_C1U"})
        self.assertEqual(inj["LG"]["onset"], "2012-08-01")
        self.assertTrue(inj["LG"]["pass"])
        results = {v: synthetic_results() for v in S.VARIANTS}
        t018 = synthetic_results(winter_share=0.6)
        judged = S.judged_streams(t018, TestCriteria.K)
        ev_ = S.evaluate(results, t018, TestCriteria.K, inj, judged)
        self.assertEqual(ev_["decision"]["outcome"], "P adopted")
        self.assertFalse(ev_["C1_T018"]["shares_hold"])
        self.assertEqual(len(ev_["C1"]["P"]["cells"]), 6)
        self.assertEqual(ev_["C2"]["P"]["cascadia"]["n"], 16)
        self.assertEqual(ev_["C2"]["P"]["hawaii"]["n"], 12)
        results["P"] = synthetic_results(shift=-0.2)
        results["A2"] = synthetic_results(winter_share=0.6)
        inj["LG"]["pass"] = False
        inj["consistency"] = {"all_identical": True, "cells": {"swjapan/7/P": {"streams": 3, "identical": 3,
                                                                               "differ": []}}}
        ev_ = S.evaluate(results, t018, TestCriteria.K, inj, judged)
        self.assertEqual(ev_["C1_shares_hold"], {"P": True, "A1": True, "A0": True, "A2": False})
        self.assertEqual(ev_["decision"]["outcome"], "rework")
        self.assertEqual(ev_["decision"]["failed"], ["C2", "LG"])
        self.assertEqual(ev_["C2"]["P"]["cascadia"]["n_saturated"], 0)
        text = S.summary_text("h", "c", {"x": 1}, ev_, inj, results, TestCriteria.K)
        self.assertIn("OUTCOME: rework (failed: C2, LG)", text)
        self.assertIn("NY overall: pass", text)
        self.assertIn("identical: True", text)
        self.assertLess(len(text.splitlines()), 120)
        json.dumps({"evaluation": ev_, "injection": inj}, default=S.runner._json_default)

    def test_rank_task(self):
        class Load:
            def __init__(self, *a):
                pass

            def sites(self):
                return np.zeros(2), np.zeros(2), [["A"], ["B"]], np.ones(2, bool)

        res = synthetic_results()["hawaii"]
        with mock.patch.object(S.runner, "NetworkRun", Load),                 mock.patch.object(S.t2, "analyse_region", lambda *a: json.loads(json.dumps(res))),                 mock.patch.object(S.t2, "read_catalogue", lambda p: []),                 mock.patch.object(S.t2, "read_steps", lambda p: ({}, {})):
            v, region, out, sec = S._rank_task(("A2", "hawaii", 2, None))
        self.assertEqual((v, region), ("A2", "hawaii"))
        self.assertEqual(out["rows"][0]["extras"]["episodes"], 10)


if __name__ == "__main__":
    unittest.main()
