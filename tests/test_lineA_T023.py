"""Tests of the T023 runner: lock limits, the selection field guard, the GVP reader, gates and efficiency."""
import importlib
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from faultline import lineb_look as lk  # noqa: E402
from faultline import lock  # noqa: E402
from faultline import offsets as off  # noqa: E402
from faultline import tier2 as t2  # noqa: E402

SCRIPTS = os.path.join(ROOT, "scripts")
for p in (SCRIPTS, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
T = importlib.import_module("lineA_T023")
TB = importlib.import_module("test_lineA_stageB")
lg = T.lg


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

    def test_refs_are_loaded_inside_the_lock_limit(self):
        seen = []

        def load(cutoff):
            seen.append((t2.CUTOFF_MJD, cutoff))
            return "refs"

        outside = t2.CUTOFF_MJD
        with mock.patch.object(lg.Refs, "load", staticmethod(load)):
            self.assertEqual(T.load_refs(), "refs")
        self.assertEqual(seen, [(lock.LOCK_MJD, lock.LOCK_MJD)])
        self.assertEqual(t2.CUTOFF_MJD, outside)

    def test_series_are_read_through_the_lock_loader(self):
        calls = []
        T._CACHE.clear()

        def loader(name, start=None, end=None, daily_dir=None):
            calls.append(end)
            n = 10
            return ({"mjd": np.arange(55000, 55000 + n), "east": np.zeros(n), "north": np.zeros(n),
                     "bad_sigma": np.zeros(n, bool)}, {"lat": 1.0, "lon": 2.0})

        with mock.patch.object(lock, "load_station_prelock", loader), \
                mock.patch.object(T.sb, "loading_prediction", lambda name, mjd, end: np.full((len(mjd), 3), np.nan)):
            s = T._base_series("XXXX")
        T._CACHE.clear()
        self.assertEqual(calls, [lock.LOCK_MJD])
        self.assertIsNone(s.load)
        self.assertEqual(s.en.shape, (10, 2))

    def test_loading_of_device_named_station_uses_the_stored_name(self):
        names = []
        T._CACHE.clear()

        def loader(name, start=None, end=None, daily_dir=None):
            n = 10
            return ({"mjd": np.arange(55000, 55000 + n), "east": np.zeros(n), "north": np.zeros(n),
                     "bad_sigma": np.zeros(n, bool)}, {"lat": 1.0, "lon": 2.0})

        def pred(name, mjd, end):
            names.append(name)
            return np.full((len(mjd), 3), np.nan)

        with mock.patch.object(lock, "load_station_prelock", loader), \
                mock.patch.object(T.sb, "loading_prediction", pred):
            T._base_series("COM1")
            T._base_series("ABCD")
        T._CACHE.clear()
        self.assertEqual(names, ["_COM1", "ABCD"])

    def test_gcmt_read_with_the_lock_limit(self):
        with mock.patch.object(lg, "read_gcmt_centroids", lambda p, c: c):
            self.assertEqual(T.load_gcmt(), lock.LOCK_MJD)

    def test_no_raw_gvp_and_no_line_b_holdout_in_the_code(self):
        with open(os.path.join(SCRIPTS, "lineA_T023.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("Smithsonian_", src)
        self.assertNotIn("holdout_list", src.lower())
        self.assertNotIn("lineb_holdout", src.lower())


class TestGVP(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.v = os.path.join(self.d, "volcanoes_pre2019.csv")
        self.e = os.path.join(self.d, "eruptions_pre2019.csv")
        with open(self.v, "w", encoding="utf-8") as f:
            f.write("FID,Volcano_Number,Volcano_Name,Last_Eruption_Year,Latitude,Longitude\n"
                    "a,100,A,2010,10.0,20.0\nb,200,B,,11.0,21.0\n")
        with open(self.e, "w", encoding="utf-8") as f:
            f.write("FID,Volcano_Number,Eruption_Number,StartDateYear,StartDateMonth,StartDateDay\n"
                    "x,100,1,2010,0,0\nx,100,2,2012,5,0\nx,100,3,2019,1,2\nx,200,4,1990,3,4\n")

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_dates_and_limit(self):
        g = T.read_gvp(self.v, self.e)
        self.assertEqual(g["number"], ["100", "200"])
        s = g["starts"]["100"].tolist()
        self.assertEqual(s, [t2.date_to_mjd(T.dt.date(2010, 1, 1)), t2.date_to_mjd(T.dt.date(2012, 5, 1))])
        self.assertEqual(len(g["starts"]["200"]), 1)

    def test_raw_files_refused(self):
        raw = os.path.join(self.d, "Smithsonian_VOTW.csv")
        shutil.copy(self.v, raw)
        with self.assertRaises(lk.GateError):
            T.read_gvp(raw, self.e)


def ep(n_streams=9, lags=None, owner="t1", peak=100, **kw):
    d = {"n_streams": n_streams, "lags_by_tile": lags or {owner: [3]}, "owner": owner, "peak": peak,
         "first": 90, "last": 110, "lat": [0.0], "lon": [0.0], "stations": ["A"], "cause_v2": "unexplained"}
    d.update(kw)
    return d


class TestSelection(unittest.TestCase):
    def test_steps_1_to_3(self):
        cat = [ep(), ep(n_streams=2), ep(n_streams=2, lags={"t1": [3, 7, 14]}), ep(owner="t9"),
               ep(peak=500), ep(owner="t2")]
        idx = T.select_steps_1_3(cat, {"t1": "S2", "t2": "S3"}, {"t1": (50, 200), "t2": None})
        self.assertEqual(idx, [0, 2])

    def test_reads_only_listed_fields(self):
        seen = set()
        T.select_steps_1_3([ep(), ep(n_streams=1)], {"t1": "S2"}, {"t1": (0, 1000)}, seen)
        self.assertTrue(seen <= T.SELECTION_FIELDS)
        with mock.patch.object(lg, "high_support", lambda d: d["cause_v2"] == "x" or True):
            with self.assertRaises(lk.GateError):
                T.select_steps_1_3([ep()], {"t1": "S2"}, {"t1": (0, 1000)})

    def test_printed_ten(self):
        cat = [ep(cause_v2="coseismic")] + [ep() for _ in range(12)]
        self.assertEqual(T.printed_ten(cat), list(range(1, 11)))

    def test_population(self):
        design = {"tile_classes": {"a": {"class": "population", "stratum": "S2"},
                                   "b": {"class": "population", "stratum": "S1"},
                                   "c": {"class": "development", "stratum": "S3"},
                                   "d": {"class": "blind", "stratum": None}}}
        self.assertEqual(T.population(design), {"a": "S2"})
        self.assertEqual(T.development_tiles(design), ["c"])


def chain(outcome="unexplained", selected=True, vectors=False, incoh=False):
    hits = {k: False for k in ("known", "coseismic", "coseismic_combination", "coseismic_weak", "postseismic",
                               "equipment_a", "equipment_b", "equipment_c", "recurrence_vectors",
                               "recurrence_size", "volcanic")}
    hits["recurrence_vectors"], hits["equipment_c"] = vectors, incoh
    return {"X=20": {"selected": selected, "outcome": outcome, "any_check": hits}}


class TestGates(unittest.TestCase):
    def rows(self, n=20, vec=0, inc=0, ctrl=0, ctrl_unexp=0):
        rows = {}
        for i in range(n):
            rows["m%d" % i] = {"role": "main", "chain": chain(vectors=i < vec, incoh=i < inc), "reached": True}
        for i in range(ctrl):
            rows["c%d" % i] = {"role": "control", "reached": True,
                               "chain": chain("unexplained" if i < ctrl_unexp else "explained_weak")}
        return rows

    def test_recurrence_gate(self):
        self.assertTrue(T.gates_from(self.rows(20, vec=2))["recurrence_strong"])
        self.assertFalse(T.gates_from(self.rows(20, vec=3))["recurrence_strong"])

    def test_incoherence_gate(self):
        self.assertTrue(T.gates_from(self.rows(20, inc=2))["incoherence"])
        self.assertFalse(T.gates_from(self.rows(20, inc=3))["incoherence"])

    def test_artefact_share_is_report_only(self):
        g = T.gates_from(self.rows(20, ctrl=5, ctrl_unexp=2))
        self.assertEqual(g["artefact_share"], 0.4)
        self.assertIs(g["artefact_flag"], True)
        self.assertIs(T.gates_from(self.rows(20, ctrl=5, ctrl_unexp=1))["artefact_flag"], False)
        self.assertEqual(T.gates_from(self.rows(20, ctrl=4, ctrl_unexp=4))["artefact_flag"], "not evaluable")

    def test_gates_without_injections_are_not_evaluable_and_conservative(self):
        g = T.gates_from(self.rows(0))
        self.assertEqual(g["recurrence_gate"], "not evaluable")
        self.assertEqual(g["incoherence_gate"], "not evaluable")
        self.assertFalse(g["recurrence_strong"])        # vector form cannot take episodes out of N_open
        self.assertTrue(g["incoherence"])

    def test_failed_control_counts_as_unexplained(self):
        rows = self.rows(20, ctrl=5, ctrl_unexp=0)
        rows["c0"]["chain"] = T._task_failure(("c0", {}, ("inj", "c0")), "timeout: task stopped after 3600 s")
        g = T.gates_from(rows)
        self.assertEqual(g["controls_unexplained"], 1)

    def test_composite_misses(self):
        r = {"high_own": True, "presence": True, "reached": True, "chain": chain("explained_weak")}
        self.assertTrue(T.composite(r, "X=20", "open"))
        self.assertFalse(T.composite(r, "X=20", "cand"))
        self.assertFalse(T.composite(dict(r, presence=False), "X=20", "open"))
        self.assertFalse(T.composite(dict(r, chain=chain("explained_strong")), "X=20", "open"))
        self.assertFalse(T.composite(dict(r, chain=chain(selected=False)), "X=20", "open"))

    def test_decide_again_applies_gates(self):
        rows = {"a": {"chain": {"X=20": {"selected": True, "checks": {
            "recur": {"computable": True, "vectors": True, "size": False}, "localised": True, "n_sig_sites": 3,
            "resid_all": 30.0, "threshold": 10.0}}}}}
        T.decide_again(rows, {"recurrence_strong": True})
        self.assertEqual(rows["a"]["chain"]["X=20"]["outcome"], "explained_strong")
        T.decide_again(rows, {"recurrence_strong": False})
        self.assertEqual(rows["a"]["chain"]["X=20"]["outcome"], "explained_weak")


class TestFailuresCountAgainstTheLimit(unittest.TestCase):
    def test_failed_census_task_is_selected_and_untestable(self):
        out = [{"X=20": {"selected": True, "outcome": "unexplained"}},
               {"X=20": {"selected": False}},
               {"X=20": {"selected": True, "outcome": "explained_strong"}},
               T._task_failure((7, {}, ("t1", 1, 2)), "timeout: task stopped after 3600 s"),
               {"index": 8, "key": ["t1", 3, 4], "error": "ValueError: x"}]
        oc, failed = T.census_outcomes(out)
        self.assertEqual(failed, 2)
        self.assertEqual(oc["untestable"], 2)
        self.assertEqual(sum(v for k, v in oc.items() if off.in_n_open(k)), 3)

    def test_failed_injection_is_a_miss(self):
        r = {"high_own": True, "presence": True, "reached": True,
             "chain": T._task_failure(("t22_x", {}, ("inj", "t22_x")), "timeout: task stopped after 3600 s")}
        self.assertFalse(T.composite(r, "X=20", "open"))


class TestEfficiency(unittest.TestCase):
    def test_pooled_efficiency_rises_with_amplitude(self):
        rng = np.random.default_rng(0)
        rows = {}
        k = 0
        for s in T.STRATA:
            for tile in range(4):
                for _ in range(40):
                    d3 = float(2 ** rng.uniform(0, 6))
                    ok = rng.uniform() < 1 / (1 + np.exp(-(np.log2(d3) - 3.0) * 2))
                    rows["r%d" % k] = {"role": "main", "stratum": s, "tile": "%s_%d" % (s, tile), "d3_mm": d3,
                                       "cell": {"duration": int(rng.choice([3, 7])), "geometry": "thrust",
                                                "footprint": "medium"},
                                       "summer": False, "occupied": False, "high_own": True, "presence": True,
                                       "reached": True,
                                       "chain": chain("unexplained" if ok else "x", selected=bool(ok))}
                    k += 1
        w = {s: 1 / 3 for s in T.STRATA}
        hi = T.pooled_efficiency(rows, w, 32.0, (3, 7), "open", boot=30)
        lo = T.pooled_efficiency(rows, w, 4.0, (3, 7), "open", boot=30)
        self.assertGreater(hi["by_duration"][3]["point"], 0.9)
        self.assertLess(lo["by_duration"][3]["point"], 0.5)
        self.assertLessEqual(hi["low"], hi["by_duration"][3]["point"])


class TestEfficiencyWithoutFit(unittest.TestCase):
    def rows(self, n_by_stratum):
        rows, k = {}, 0
        for s, n in n_by_stratum.items():
            for i in range(n):
                rows["r%d" % k] = {"role": "main", "stratum": s, "tile": "%s_%d" % (s, i % 3), "d3_mm": 8.0 + i,
                                   "cell": {"duration": 3, "geometry": "thrust", "footprint": "medium"},
                                   "summer": False, "occupied": False, "high_own": True, "presence": True,
                                   "reached": True, "chain": chain("unexplained")}
                k += 1
        return rows

    def test_stratum_without_fit_counts_zero_with_its_weight(self):
        w = {s: 1 / 3 for s in T.STRATA}
        e = T.pooled_efficiency(self.rows({"S2": 20, "S3": 5, "S4": 20}), w, 20.0, (3, 7), "open", boot=5)
        self.assertEqual(e["strata_without_fit"], ["S3"])
        self.assertAlmostEqual(e["by_duration"][3]["point"], 2 / 3)       # not renormalised to 1
        self.assertAlmostEqual(e["low"], 2 / 3)


def _chain2(outcome, selected=True):
    c = chain(outcome, selected)
    c["X=40"] = dict(c["X=20"])
    return c


class TestStatements(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.rows, k = {}, 0
        for s in T.STRATA:
            for tile in range(4):
                for _ in range(30):
                    d3 = float(2 ** rng.uniform(1, 7))
                    ok = rng.uniform() < 1 / (1 + np.exp(-(np.log2(d3) - 3.5) * 2))
                    self.rows["r%d" % k] = {
                        "role": "main", "stratum": s, "tile": "%s_%d" % (s, tile), "d3_mm": d3,
                        "cell": {"duration": int(rng.choice([3, 7, 14])), "geometry": "thrust", "footprint": "medium"},
                        "summer": False, "occupied": False, "high_own": True, "presence": True, "reached": True,
                        "n_sites_data": int(rng.integers(3, 20)),
                        "chain": _chain2("unexplained" if ok else "x", selected=bool(ok))}
                    k += 1
        self.pop = {"t2": "S2", "t3": "S3", "t4": "S4", "t5": "S4"}

    def test_every_registered_statement_is_computed(self):
        census = [{"index": 0, "key": ["t2", 1, 2], "X=20": {"measurable": True, "selected": True,
                                                           "outcome": "unexplained", "d3_hat": 30.0,
                                                           "checks": {"resid_all": 25.0}, "usable_days": 900,
                                                           "details": {"code1_null_rate": 0.1}},
                   "X=40": {"measurable": True, "selected": False}, "seen_before_registration": True,
                   "seen_at_count": True},
                  {"index": 1, "key": ["t3", 1, 2], "X=20": {"measurable": False, "selected": False},
                   "X=40": {"measurable": False, "selected": False}},
                  {"index": 2, "key": ["t4", 1, 2], "X=20": {"measurable": True, "selected": True,
                                                           "outcome": "explained_strong"},
                   "X=40": {"measurable": True, "selected": True, "outcome": "explained_strong"}},
                  T._task_failure((3, {}, ("t4", 5, 6)), "timeout: task stopped after 3600 s")]
        expo = {"t2": {"T": 10.0}, "t3": {"T": 5.0}, "t4": {"T": 5.0}, "t5": {"error": "x", "failure": "timeout"}}
        expo14 = {"t2": {"T": 8.0}, "t3": {"T": 4.0}, "t4": {"T": 4.0}, "t5": {"T": 1.0}}
        st = T.statements(census, self.pop, expo, self.rows, expo14, boot=5)
        self.assertEqual(st["T_years"], 20.0)
        self.assertEqual(st["exposure_failed_tiles"], ["t5"])
        self.assertEqual(st["T14_years"], 17.0)
        self.assertEqual(st["N_open"], 2)                    # unexplained + failed (untestable)
        self.assertEqual(st["counts"]["not_measurable"], 1)
        self.assertEqual(st["counts_by_stratum"]["S4"]["N_open"], 1)
        sec = st["secondary"]
        for k in ("unexplained_only", "per_duration", "per_stratum", "strict_cells", "X=40 mm, 3 to 14 d",
                  "with_not_measurable", "without_b22_009", "without_printed_ten",
                  "without_two_seen_at_count", "covariate_live_sites"):
            self.assertIn(k, sec)
        self.assertEqual(sec["with_not_measurable"]["n_open"], 3)
        self.assertEqual(sec["without_printed_ten"]["n_open"], 1)
        self.assertEqual(sec["without_two_seen_at_count"]["n_open"], 1)
        self.assertTrue(st["unattributed"][0]["seen_at_count"])
        self.assertEqual(sec["unexplained_only"]["n_open"], 1)
        self.assertEqual(set(sec["strict_cells"]), {"S3 7d", "S4 3d", "S4 14d"})
        self.assertEqual(set(sec["X=40 mm, 3 to 14 d"]["cells"]), {"3", "7", "14"})
        self.assertIsNotNone(st["efficiency_cand"]["low"])
        self.assertIn(sec["covariate_live_sites"]["flag"], (True, False))
        self.assertEqual([e["index"] for e in st["unattributed"]], [0])
        self.assertTrue(st["unattributed"][0]["seen_before_registration"])
        self.assertEqual(st["unattributed"][0]["usable_days"], 900)
        self.assertEqual(st["code1_chance"]["n"], 1)
        self.assertGreater(st["mislabel"]["selected"], 0)

    def test_rate_cells_take_the_worst_cell(self):
        r = T.rate_cells(0, {3: (0.9, 1000.0), 14: (0.6, 500.0)})
        self.assertAlmostEqual(r["R95"], off.poisson_upper(0) / 300.0)
        self.assertEqual(T.rate_cells(0, {3: (0.9, 1000.0), 14: (0.4, 500.0)})["label"], "not informative")


class TestExposureFailure(unittest.TestCase):
    def test_failed_tile_has_zero_exposure_and_is_listed(self):
        def fake_map(fn, tasks, full, workers=1, log=None, timeout=None, journal=None, failure=None):
            return [("a", {"T": 2.0}), failure(tasks[1], "timeout: task stopped after 3600 s"),
                    T._task_failure(tasks[2], "error: RuntimeError: x")]
        with mock.patch.object(T, "_pool_map", fake_map):
            ex = T.exposure(["a", "b", "c"], (3, 7), 10, 2)
        self.assertEqual(ex["a"], {"T": 2.0})
        self.assertIn("error", ex["b"])
        self.assertIn("error", ex["c"])
        T_, by, failed = T.exposure_totals(ex, {"a": "S2", "b": "S3", "c": "S4"})
        self.assertEqual((T_, failed), (2.0, ["b", "c"]))
        self.assertEqual(by, {"S2": 2.0, "S3": 0.0, "S4": 0.0})

    def test_exposure_task_records_its_own_error(self):
        with mock.patch.object(T, "_load", side_effect=OSError("disk")):
            T._W["st"] = object()
            try:
                tid, rec = T._exposure_task(("x", (3, 7), 10))
            finally:
                T._W.pop("st", None)
        self.assertEqual(tid, "x")
        self.assertEqual(rec["failure"], "error")


class TestExposureTile(unittest.TestCase):
    """exposure_tile with T022's station and draw functions stubbed: acceptance 1/2 gives half the integral of
    n(t) / n_max; a year with fewer than 20 draws gets a = 0."""

    def run_tile(self, draws, accept_every=2):
        a0 = t2.date_to_mjd(T.dt.date(2010, 1, 1))
        a1 = t2.date_to_mjd(T.dt.date(2012, 1, 1))

        class St:
            first = np.array([a0, a0])
            end = np.array([a1, a1])

        class TS:
            def __init__(self, st, pos, cutoff):
                self.st = St()

        state = {"k": 0}

        def draw(rng, ts, cand, cell, cutoff):
            k = state["k"]
            state["k"] += 1
            return {"t0": a0 + (k * 37) % (a1 - a0), "k": k}

        def evaluate(ts, c, rung):
            return c, (None if c["k"] % accept_every == 0 else "sites")

        st = mock.Mock()
        st.index = {}
        with mock.patch.object(T.T22, "tile_names", lambda tid: ({"core": None}, [])), \
                mock.patch.object(T.T22, "TileStations", TS), \
                mock.patch.object(T.sb, "centre_candidates", lambda st_, core: np.array([0, 1])), \
                mock.patch.object(T.sb, "onset_window", lambda f, e, d, c: (np.asarray(f), np.asarray(e))), \
                mock.patch.object(T.T22, "draw_candidate", draw), \
                mock.patch.object(T.T22, "evaluate_draw", evaluate):
            return T.exposure_tile("x", {}, st, (3, 7), draws), (a1 - a0) / 365.25

    def test_half_acceptance_gives_half_the_integral(self):
        ex, years = self.run_tile(400)
        self.assertEqual(ex["draws"], 400)
        self.assertAlmostEqual(ex["T"], 0.5 * years, delta=0.02)
        for y, v in ex["per_year"].items():
            if v["integral_years"] > 0:
                self.assertGreaterEqual(v["draws"], 20)

    def test_full_acceptance_and_too_few_draws(self):
        ex, years = self.run_tile(400, accept_every=1)
        self.assertAlmostEqual(ex["T"], years, delta=1e-6)
        ex, _ = self.run_tile(20, accept_every=1)        # 10 draws per year: a = 0
        self.assertEqual(ex["T"], 0.0)


# ---------------------------------------------------------------------------
# the battery on a synthetic episode (co-seismic strong, combination, weak)
# ---------------------------------------------------------------------------

EV = {"mjd": 55050.0, "lat": 35.0, "lon": 140.0, "mag": 6.5}


def _gcmt(mw=6.5):
    return {"id": "g", "mjd": EV["mjd"], "lat": EV["lat"], "lon": EV["lon"], "clat": EV["lat"], "clon": EV["lon"],
            "cdepth_km": 15.0, "m0": 10 ** (1.5 * mw + 9.1), "mw": mw, "plane1": (0.0, 30.0, 90.0),
            "plane2": (180.0, 60.0, 90.0)}


def _okada_mm(lat, lon, plane="plane1"):
    g = _gcmt()
    u = lg.control_fault(g, g[plane]).displacement_at(np.asarray(lat, float), np.asarray(lon, float),
                                                       max_distance_m=None)
    return np.atleast_2d(u)[:, :2] * 1e3


class _Refs:
    def __init__(self, events=(EV,)):
        self.quakes = {k: np.array([e[k] for e in events], float) for k in ("mjd", "lat", "lon", "mag")}
        self.known = {"start": np.zeros(0)}


class _BatteryData:
    def __init__(self, code1=(), code2=(), events=(EV,)):
        self.refs = _Refs(events)
        self.c1, self.c2 = set(code1), set(code2)

    def steps(self, name, code=None):
        out = []
        if code in (None, 1) and name in self.c1:
            out.append(EV["mjd"])
        if code in (None, 2) and name in self.c2:
            out.append(EV["mjd"])
        return np.array(out, float)

    def series(self, name):
        raise AssertionError("no series is read in this test")


def _episode(extra=None):
    """Sites east of the fault at 10 to 60 km; offsets = the plane-1 Okada prediction plus 0.3 mm. `extra`:
    {site: (E, N)} added at sites that each have one station with a code-1 step."""
    lat = [35.0 + 0.05 * k for k in range(-4, 5)]
    lon = [140.0 + 0.15 + 0.05 * (k % 3) for k in range(-4, 5)]
    pred = _okada_mm(lat, lon)
    site_of, st_vec = {}, {}
    for i in range(len(lat)):
        n = "S%d" % i
        site_of[n] = i
        e, nn = pred[i] + 0.3
        if extra and i in extra:
            e, nn = e + extra[i][0], nn + extra[i][1]
        st_vec[n] = (float(e), float(nn))
    sites = off.site_vectors(st_vec, site_of)
    ep = {"lo": 55020.0, "hi": 55080.0, "first": 55030.0, "last": 55070.0, "stations": sorted(site_of),
          "site_lat": lat, "site_lon": lon, "centroid": [35.0, 140.2], "site_of": site_of}
    d3, deciding = off.d3_of(sites)
    ctx = {"ep": ep, "mask": (55000, 55100), "sites": sites, "st_vec": st_vec, "fits": {},
           "null_masks": [(53000 + 200 * k, 53100 + 200 * k) for k in range(10)],
           "summary": {"sigma": {s: (1.0, 1.0) for s in sites}}, "ring": None, "matched": {}}
    out = {"d3_hat": d3, "deciding": deciding, "threshold": 10.0}
    return ctx, out


NO_GVP = {"number": [], "lat": np.zeros(0), "lon": np.zeros(0), "starts": {}}


class TestBattery(unittest.TestCase):
    def run_battery(self, ctx, out, data, gcmt, gvp=NO_GVP):
        with mock.patch.object(T, "vectors_many", lambda *a, **k: []):
            r, det = T.battery(data, ctx, out, gcmt, gvp)
        return r, det, off.decide_outcome(r)

    def test_okada_shaped_offsets_are_explained_strong(self):
        ctx, out = _episode()
        self.assertGreater(out["d3_hat"], 20.0)
        r, det, oc = self.run_battery(ctx, out, _BatteryData(), [_gcmt()])
        self.assertTrue(det["strong_rule"])
        self.assertTrue(r["quake_strong"])
        self.assertEqual(oc, ("explained_strong", "coseismic"))

    def test_wrong_sign_or_unit_is_not_explained(self):
        # the same sites with the prediction reversed: subtracting it doubles the offsets
        ctx, out = _episode()
        ctx["st_vec"] = {n: (-v[0], -v[1]) for n, v in ctx["st_vec"].items()}
        ctx["sites"] = off.site_vectors(ctx["st_vec"], ctx["ep"]["site_of"])
        r, _, _ = self.run_battery(ctx, out, _BatteryData(), [_gcmt()])
        self.assertFalse(r["quake_strong"])

    def test_code1_sites_give_the_strong_combination(self):
        extra = {0: (60.0, 0.0), 1: (0.0, 60.0), 2: (-60.0, 0.0)}
        ctx, out = _episode(extra)
        data = _BatteryData(code1=["S0", "S1", "S2"])
        r, _, oc = self.run_battery(ctx, out, data, [_gcmt()])
        self.assertFalse(r["quake_strong"])
        self.assertTrue(r["quake_strong_combo"])
        self.assertEqual(oc, ("explained_strong_combination", "coseismic+equipment_a"))

    def test_without_gcmt_only_the_weak_rule(self):
        ctx, out = _episode()
        r, det, oc = self.run_battery(ctx, out, _BatteryData(), [])
        self.assertFalse(det["strong_rule"])
        self.assertNotIn("quake_strong", r)
        self.assertTrue(r["quake_weak"])
        self.assertEqual(oc, ("explained_weak", "coseismic_weak"))

    def test_equipment_explains_alone_when_the_prediction_does_not_fit(self):
        # offsets are equipment steps at three code-1 sites (no co-seismic shape); the matched event's
        # prediction does not fit, so 4 (a) explains only alone
        ctx, out = _episode()
        zero = {n: (0.3, 0.3) for n in ctx["st_vec"]}
        zero.update({"S0": (60.0, 0.0), "S1": (0.0, 60.0), "S2": (-60.0, 0.0)})
        ctx["st_vec"] = zero
        ctx["sites"] = off.site_vectors(zero, ctx["ep"]["site_of"])
        out["d3_hat"], out["deciding"] = off.d3_of(ctx["sites"])
        pred = _okada_mm(ctx["ep"]["site_lat"], ctx["ep"]["site_lon"])
        self.assertGreater(np.sort(np.hypot(pred[3:, 0], pred[3:, 1]))[-3], 10.0)   # subtracting it would not explain
        r, det, _ = self.run_battery(ctx, out, _BatteryData(code1=["S0", "S1", "S2"]), [_gcmt()])
        self.assertTrue(det["strong_rule"])
        self.assertFalse(r["quake_strong"])
        self.assertTrue(r["equip_a"])

    def test_without_volcano_positions_the_check_is_unavailable(self):
        ctx, out = _episode()
        r, _, _ = self.run_battery(ctx, out, _BatteryData(events=()), [], gvp=None)
        self.assertFalse(r["volcanic_available"])


# ---------------------------------------------------------------------------
# measure (step 4) on synthetic series
# ---------------------------------------------------------------------------

class _MeasureData:
    def __init__(self, step_mm):
        rng = np.random.default_rng(7)
        self.s = {}
        self.refs = mock.Mock(spans=None)
        self.st = None
        for k in range(5):
            x = T.Series()
            x.mjd = np.arange(50500, 58000)
            jump = step_mm * (1.0 if k < 4 else 0.1)
            x.en = np.column_stack([rng.normal(0, 1, len(x.mjd)), rng.normal(0, 1, len(x.mjd))])
            x.en[:, 0] += jump * (x.mjd >= 55000)
            x.valid = np.ones(len(x.mjd), bool)
            x.load = None
            x.lat, x.lon = 40.0, 10.0 + k
            self.s["M%d" % k] = x

    def series(self, n):
        return self.s.get(n)

    def steps(self, n, code=None):
        return np.zeros(0)


class _ZeroRing:
    def __init__(self, *a, **k):
        pass

    def vector(self, data, mask):
        return (0.0, 0.0), "ring"


def _measure_ep():
    return {"lo": 54990.0, "hi": 55010.0, "first": 54995.0, "last": 55005.0, "peak": 55000,
            "stations": ["M%d" % k for k in range(5)], "lat": [40.0] * 5, "lon": [10.0 + k for k in range(5)],
            "centroid": [40.0, 12.0], "owner": "t1", "record": [50500, 58000]}


class TestMeasure(unittest.TestCase):
    def run_measure(self, step_mm):
        with mock.patch.object(T, "Ring", _ZeroRing), \
                mock.patch.object(lg, "footprint_window", lambda d, spans: [[50600, 57900]]):
            return T.measure(_MeasureData(step_mm), _measure_ep(), ("t1", 54995, 55005))

    def test_offset_recovered_and_selected(self):
        out, ctx = self.run_measure(30.0)
        self.assertTrue(out["measurable"])
        self.assertAlmostEqual(out["d3_hat"], 30.0, delta=1.0)
        self.assertEqual(out["n_sites"], 5)
        self.assertLess(out["null"]["q95"], 3.0)
        self.assertEqual(out["threshold"], 10.0)
        self.assertTrue(out["selected"])
        self.assertGreaterEqual(out["usable_days"], off.NULL_MIN_USABLE_D)

    def test_noise_only_is_not_selected(self):
        out, _ = self.run_measure(0.0)
        self.assertTrue(out["measurable"])
        self.assertLess(out["d3_hat"], 3.0)
        self.assertFalse(out["selected"])


class TestRateGates(unittest.TestCase):
    def test_efficiency_and_density_gates(self):
        self.assertEqual(off.rate_statement(2, 0.49, 1e4)["label"], "not informative")
        self.assertEqual(off.rate_statement(2, 0.9, 10.0)["label"], "beyond validated density")
        self.assertEqual(off.rate_statement(2, 0.9, 1e4)["label"], "rate limit")


class _FakeData:
    def __init__(self):
        rng = np.random.default_rng(4)
        self.s = {}
        for k, n in enumerate(["A", "B", "C", "D"]):
            x = T.Series()
            x.mjd = np.arange(52000, 58000)
            x.en = np.column_stack([rng.normal(0, 1, 6000), rng.normal(0, 1, 6000)]) + 5.0 * (x.mjd >= 55500)[:, None]
            x.valid = rng.uniform(size=6000) > 0.2
            x.load = None
            x.lat, x.lon = 0.0, float(k)
            self.s[n] = x
        self.s["E"] = None

    def series(self, n):
        return self.s[n]

    def steps(self, n, code=None):
        return np.array([54000.0]) if n == "B" else np.zeros(0)


class _FakeRing:
    def vector(self, data, mask):
        return (0.5, -0.5), "ring"


class TestVectorsMany(unittest.TestCase):
    def test_same_as_one_mask_at_a_time(self):
        data, ring = _FakeData(), _FakeRing()
        ep = {"stations": ["A", "B", "C", "D", "E"], "site_of": {"A": 0, "B": 1, "C": 2, "D": 2}}
        mask = (55480, 55530)
        main = T.vectors_at(data, ep, mask, ring)
        self.assertEqual(T.vectors_many(data, ep, [mask], ring)[0][2], main[2])
        matched = {n: f for n, f in main[0].items() if f is not None}
        masks = [(54500, 54550), (56000, 56050), (53100, 53150)]
        many = T.vectors_many(data, ep, masks, ring, matched)
        for mk, got in zip(masks, many):
            want = T.vectors_at(data, ep, mk, ring, matched)
            self.assertEqual(got[1], want[1])
            self.assertEqual(got[2], want[2])
            self.assertEqual(got[3], want[3])


def _pool_probe(task):
    i, what, key = task
    if what == "sleep":
        import time as _t
        _t.sleep(60)
    if what == "die":
        os._exit(3)
    if what == "raise":
        raise ValueError("boom")
    return {"index": i, "ok": True}


def _pool_never(task):
    raise AssertionError("a journalled task was run again")


class TestPoolMap(unittest.TestCase):
    def test_timeout_death_error_and_resume(self):
        d = tempfile.mkdtemp()
        try:
            j = os.path.join(d, "journal.jsonl")
            tasks = [(0, "ok", ("a", 1, 2)), (1, "sleep", ("b", 1, 2)), (2, "die", ("c", 1, 2)),
                     (3, "raise", ("d", 1, 2)), (4, "ok", ("e", 1, 2))]
            with mock.patch.object(T, "POLL_S", 0.2):
                out = T._pool_map(_pool_probe, tasks, None, workers=2, timeout=8, journal=j)
            self.assertEqual([o.get("ok") for o in out], [True, None, None, None, True])
            self.assertEqual(out[1]["failure"], "timeout")
            self.assertEqual(out[2]["failure"], "died")
            self.assertEqual(out[3]["failure"], "error")
            again = T._pool_map(_pool_never, tasks, None, workers=2, timeout=8, journal=j)
            self.assertEqual(again, out)
        finally:
            shutil.rmtree(d)


class TestJournalOnly(unittest.TestCase):
    def test_journal_only_refuses_missing_tasks_and_runs_nothing(self):
        d = tempfile.mkdtemp()
        try:
            j = os.path.join(d, "journal.jsonl")
            tasks = [(0, "ok", ("a", 1, 2)), (1, "ok", ("b", 1, 2))]
            out = T._pool_map(_pool_probe, tasks[:1], None, workers=1, journal=j)
            with mock.patch.dict(T._JOURNAL_ONLY, {"on": True}):
                self.assertEqual(T._pool_map(_pool_never, tasks[:1], None, workers=1, journal=j), out)
                with self.assertRaises(lk.GateError):
                    T._pool_map(_pool_never, tasks, None, workers=1, journal=j)
        finally:
            shutil.rmtree(d)


class TestPresenceFailures(unittest.TestCase):
    def test_failed_runs_give_miss_rows(self):
        design = {"tiles": {"tx": {"stratum": "S3"}}}
        inj = lambda i, g, role="main", dropped=False: {"id": i, "role": role, "cell": {"geometry": g, "duration": 7},
                                                        "d3_mm": 8.0, "season": "winter", "n_sites_data": 9,
                                                        "dropped": dropped}
        sched = {"r_ok": {"job": "main", "injections": [inj("a", "thrust")]},
                 "r_bad": {"job": "main", "injections": [inj("b", "thrust"), inj("c", "mogi"),
                                                         inj("d", "strike_slip", dropped=True),
                                                         inj("e", "strike_slip", role="control"),
                                                         inj("f", "strike_slip")]}}
        scores = {"scores": [{"id": "a"}], "runs": {"r_ok": {"technical_failure": None},
                                                     "r_bad": {"technical_failure": "statistic unchanged"}}}
        rows = T.presence_failure_rows("tx", design, scores, sched)
        self.assertEqual(sorted(rows), ["b", "f"])
        for r in rows.values():
            self.assertFalse(r["presence"])
            self.assertFalse(r["occupied"])
            self.assertFalse(r["summer"])
            self.assertEqual(r["stratum"], "S3")
            self.assertFalse(T.composite(r, "X=20", "open"))


if __name__ == "__main__":
    unittest.main()
