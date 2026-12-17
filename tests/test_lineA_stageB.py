"""Tests for stage B of the global run (scripts/lineA_stageB.py): the deterministic design and its sparse rule,
sources and time functions, the date lock on injected files and loading predictions, the station-stage reuse
(zero-amplitude runs reproduce the station-stage output bit for bit, P's own script on a synthetic overlay),
the recovery and retention rules, the logistic fit with its bootstrap, the extrapolation model, the shifted
tiling, the gate and the run-time arithmetic. Synthetic inputs only."""
import contextlib
import csv
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from faultline import lineb_look as lk  # noqa: E402
from faultline import lock  # noqa: E402
from faultline import sources  # noqa: E402
from faultline.io_ngl import Tenv3Series, date_to_mjd, safe_file_name  # noqa: E402

SCRIPTS = os.path.abspath(os.path.join(ROOT, "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

B = importlib.import_module("lineA_stageB")
G = B.lg


def mjd(s):
    import datetime as dt
    return date_to_mjd(dt.date.fromisoformat(s))


# ---------------------------------------------------------------------------
# synthetic inputs
# ---------------------------------------------------------------------------

def synthetic_stations(n=60, lat0=33.0, lon0=3.0, half=2.8, seed=1):
    rng = np.random.default_rng(seed)
    lat = lat0 + rng.uniform(-half, half, n)
    lon = lon0 + rng.uniform(-half, half, n)
    first = np.full(n, mjd("2008-01-01")) + rng.integers(0, 400, n)
    end = np.full(n, lock.LOCK_MJD)
    years = (end - first) / 365.25
    names = np.array(["S%03d" % i for i in range(n)])
    return B.Stations(names, lat, lon, first, end, years, np.full(n, 2.0), np.full(n, 5.0))


def synthetic_table():
    tab = {}
    for i, (lat0, counted) in enumerate([(3.0, 30), (33.0, 30), (3.0, 100), (33.0, 100), (3.0, 300),
                                         (33.0, 300)]):
        for j in range(4):
            lon0 = -150.0 + 60 * j
            tab["t%d_%d" % (i, j)] = {"run": True, "core": [lat0 - 3, lat0 + 3, lon0, lon0 + 6],
                                      "ext": [lat0 - 5.5, lat0 + 5.5, lon0 - 2.5, lon0 + 8.5],
                                      "stations_counted": counted, "K": 10 if counted < 200 else 30,
                                      "input_stations": 500 + 10 * i + j, "passes": ["A"], "not_blind": []}
    return tab


def network_for(tab, per=12):
    """Stations inside every tile's core (for select_tiles and the design)."""
    parts = []
    for k, (tid, row) in enumerate(sorted(tab.items())):
        c = row["core"]
        parts.append(synthetic_stations(per, 0.5 * (c[0] + c[1]), 0.5 * (c[2] + c[3]), 1.5, seed=k))
    cat = lambda f: np.concatenate([getattr(p, f) for p in parts])  # noqa: E731
    names = np.array(["N%04d" % i for i in range(sum(len(p.names) for p in parts))])
    return B.Stations(names, cat("lat"), cat("lon"), cat("first"), cat("end"), cat("years"), cat("noise_h"),
                      cat("noise_u"))


_REAL_PEAK = B.static_peak


def _peak(specs, n=41):
    return _REAL_PEAK(specs, n)


def ep(first, last, lat, lon, *, tile="t0", lag=7, pas="A", stream="local_C1H", stations=None, rank=1, peak=1.2,
       flags=()):
    return {"tile": tile, "lag": lag, "pass": pas, "stream": stream, "flags": list(flags), "rank": rank,
            "peak_over_u": peak, "first": first, "last": last, "peak": (first + last) // 2,
            "lo": first - 1.5 * lag, "hi": last + 1.5 * lag, "lat": list(lat), "lon": list(lon),
            "stations": list(stations or ["S%d" % i for i in range(len(lat))]),
            "centroid": [float(np.mean(lat)), float(np.mean(lon))],
            "labels": {"edge_gap": False, "equipment": False, "earthquake": False, "common_mode": None,
                       "season": False},
            "edge_shift": {str(y): False for y in G.SHIFT_YEARS}, "record": [50000, 58000]}


def result(episodes, tile="t0", streams=None):
    names = sorted({(e["lag"], e["pass"], e["stream"]) for e in episodes})
    st = [{"lag": lag, "pass": "A", "stream": "local_C1H", "u": 2.0, "flags": []} for lag in G.LAGS]
    st += [{"lag": a, "pass": b, "stream": c, "u": 2.0, "flags": []} for a, b, c in names
           if (a, b, c) not in {(s["lag"], s["pass"], s["stream"]) for s in st}]
    return {"tile": tile, "streams": streams or st, "episodes": episodes}


def empty_refs():
    q = {"mjd": np.zeros(0), "lat": np.zeros(0), "lon": np.zeros(0), "mag": np.zeros(0)}
    k = {"start": np.zeros(0), "end": np.zeros(0), "lat": np.zeros(0), "lon": np.zeros(0),
         "patch": np.zeros(0), "volcanic": np.zeros(0, bool), "ids": []}
    return G.Refs({}, {}, q, k)


def injection(t0=55000.0, t1=55010.0, core=((35.0, 10.0),), amp=8.0, cell=None, iid="i0"):
    return {"id": iid, "amplitude_mm": amp, "t0": t0, "t1": t1, "cell": cell,
            "core": [["C%d" % i, la, lo] for i, (la, lo) in enumerate(core)]}


# ---------------------------------------------------------------------------
# sources, time functions, footprints
# ---------------------------------------------------------------------------

class TestSources(unittest.TestCase):
    def test_peak_of_mogi_is_above_the_source(self):
        spec = B.source_specs("mogi", "medium", 35.0, 10.0, 0.0)
        u0 = np.linalg.norm(B.unit_static(spec, [35.0], [10.0])[0])
        peak = B.static_peak(spec)
        self.assertGreaterEqual(peak, u0 * 0.999)
        self.assertLess(peak, u0 * 1.01)

    def test_amplitude_is_the_peak_3d_displacement(self):
        for geom in B.GEOMETRIES:
            specs = B.source_specs(geom, "small", 35.0, 10.0, 40.0)
            inj = {"kind": "source", "amplitude_mm": 10.0, "t0": 55000.0, "norm_m": B.static_peak(specs),
                   "components": [{"source": s, "time": {"shape": "step"}, "delay_d": 0.0} for s in specs]}
            lat = 35.0 + np.linspace(-0.5, 0.5, 41)
            best = 0.0
            for la in lat:
                for lo in 10.0 + np.linspace(-0.6, 0.6, 41):
                    u = B.injection_signal(inj, la, lo, [55001])[0]
                    best = max(best, float(np.linalg.norm(u)))
            self.assertLessEqual(best, 10.0e-3 * 1.001, geom)
            self.assertGreater(best, 10.0e-3 * 0.9, geom)

    def test_sizes_and_geometries(self):
        thrust = B.source_specs("thrust", "large", 0.0, 0.0, 10.0)[0]
        self.assertEqual((thrust["dip"], thrust["rake"]), (B.THRUST_DIP, 90.0))
        self.assertEqual(thrust["length_m"], 150e3)
        ss = B.source_specs("strike_slip", "medium", 0.0, 0.0, 10.0, rake_sign=-1)[0]
        self.assertEqual((ss["dip"], ss["rake"]), (90.0, 180.0))
        self.assertEqual(B.source_specs("mogi", "large", 0, 0, 0)[0]["depth_m"], 60e3)
        for geom in ("thrust", "strike_slip"):
            for fp in B.FOOTPRINTS:
                s = B.source_specs(geom, fp, 0.0, 0.0, 0.0)[0]
                top = s["depth_m"] - 0.5 * s["width_m"] * math.sin(math.radians(s["dip"]))
                self.assertGreater(top, 0.0, (geom, fp))
                B.make_source(s)          # the source class accepts it (top below the surface)

    def test_propagating_patches_tile_the_medium_thrust(self):
        p = B.propagating_specs(0.0, 0.0, 90.0)
        self.assertEqual(len(p), B.PROPAGATING_PATCHES)
        self.assertAlmostEqual(sum(x["length_m"] for x in p), 60e3)
        lons = [x["lon"] for x in p]
        self.assertEqual(lons, sorted(lons))          # strike 90: ordered eastward
        self.assertAlmostEqual((lons[-1] - lons[0]) * B.KM_PER_DEG, 48.0, places=3)

    def test_time_functions_and_window(self):
        t = np.arange(54990, 55100)
        ramp = B.make_time({"shape": "ramp", "duration": 10.0}).daily(t, 55000.0)
        self.assertEqual(ramp[t < 55000].max(), 0.0)
        self.assertEqual(ramp[t >= 55010].min(), 1.0)
        pulse = B.make_time({"shape": "pulse", "duration": 10.0, "hold": 5.0, "return_duration": 10.0})
        self.assertAlmostEqual(pulse.daily(np.array([55012]), 55000.0)[0], 1.0)
        self.assertAlmostEqual(pulse.daily(np.array([55030]), 55000.0)[0], 0.0)
        self.assertEqual(B.time_length({"shape": "pulse", "duration": 10.0, "hold": 5.0,
                                        "return_duration": 10.0}), 25.0)

    def test_translation_is_a_common_geocentric_vector(self):
        inj = {"kind": "translation", "amplitude_mm": 3.0, "vector_xyz_mm": [3.0, 0.0, 0.0],
               "time": {"shape": "step"}, "t0": 55000.0}
        np.testing.assert_allclose(B.injection_signal(inj, 0.0, 0.0, [55001])[0], [0, 0, 3e-3], atol=1e-12)
        np.testing.assert_allclose(B.injection_signal(inj, 0.0, 90.0, [55001])[0], [-3e-3, 0, 0], atol=1e-12)
        inj["vector_xyz_mm"] = [0.0, 0.0, 3.0]
        np.testing.assert_allclose(B.injection_signal(inj, 90.0, 0.0, [55001])[0], [0, 0, 3e-3], atol=1e-12)
        np.testing.assert_allclose(B.injection_signal(inj, 0.0, 0.0, [54999])[0], [0, 0, 0])

    def test_steps_only_at_their_stations(self):
        inj = {"kind": "steps", "amplitude_mm": 10.0, "vectors": {"A": [1.0, 2.0, 3.0]},
               "time": {"shape": "step"}, "t0": 55000.0}
        np.testing.assert_allclose(B.station_signal(inj, "A", 0, 0, [55001])[0], [1e-3, 2e-3, 3e-3])
        np.testing.assert_allclose(B.station_signal(inj, "B", 0, 0, [55001])[0], [0, 0, 0])

    def test_footprint_sets_are_nested_and_amplitude_free(self):
        st = synthetic_stations(200, 35.0, 10.0, 3.0)
        specs = B.source_specs("thrust", "medium", 35.0, 10.0, 30.0)
        inj = {"kind": "source", "components": [{"source": s, "time": {"shape": "step"}} for s in specs],
               "norm_m": B.static_peak(specs), "amplitude_mm": 1.0}
        t, n, c = B.footprint_sets(inj, st.names, st.lat, st.lon)
        self.assertTrue(set(c) <= set(n) <= set(t))
        self.assertGreater(len(t), len(n))
        inj["amplitude_mm"] = 32.0
        self.assertEqual(B.footprint_sets(inj, st.names, st.lat, st.lon), (t, n, c))


# ---------------------------------------------------------------------------
# design
# ---------------------------------------------------------------------------

class TestDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tab = synthetic_table()
        cls.st = network_for(cls.tab)
        with mock.patch.object(B, "static_peak", lambda specs, n=41: _peak(specs, n)):
            cls.d1 = B.build_design(cls.tab, cls.st, lock.LOCK_MJD)
            cls.d2 = B.build_design(cls.tab, cls.st, lock.LOCK_MJD)

    def test_deterministic(self):
        a = json.dumps(self.d1, sort_keys=True, default=B.runner._json_default)
        b = json.dumps(self.d2, sort_keys=True, default=B.runner._json_default)
        self.assertEqual(a, b)

    def test_tiles_by_stratum(self):
        roles = {}
        for tid, v in self.d1["tiles"].items():
            roles.setdefault(tuple(v["stratum"]), []).append(v["role"])
        self.assertEqual(len(roles), 6)
        for s, r in roles.items():
            self.assertEqual(sorted(r), ["primary", "primary", "validation"], s)
        self.assertEqual(len(self.d1["control_tiles"]), 6)
        self.assertEqual(len(self.d1["response_tiles"]), 2)
        self.assertEqual(len(self.d1["loading_tiles"]), 3)
        other = B.select_tiles(self.tab, self.st, seed=B.SEED + 1)[0]
        self.assertNotEqual(sorted(other), sorted(self.d1["tiles"]))      # the seed decides, not the order

    def test_crossed_design_and_zero_amplitudes(self):
        prim = [t for t, v in self.d1["tiles"].items() if v["role"] == "primary"]
        seen = {}
        for tid in prim:
            injs = [i for r in self.d1["jobs"]["main"][tid] for i in r["injections"]]
            self.assertEqual(len(injs), 54 + B.ZERO_PER_TILE)
            self.assertEqual(sum(1 for i in injs if i["amplitude_mm"] == 0.0), B.ZERO_PER_TILE)
            cells = [json.dumps(i["cell"], sort_keys=True) for i in injs if i["amplitude_mm"] > 0]
            self.assertEqual(len(set(cells)), 54)
            for i in injs:
                if i["amplitude_mm"] > 0:
                    key = (json.dumps(i["cell"], sort_keys=True), i["amplitude_mm"])
                    seen[key] = seen.get(key, 0) + 1
        self.assertEqual(len(seen), 54 * len(B.AMPLITUDES_MM))
        self.assertEqual(set(seen.values()), {2})

    def test_onsets_in_season_and_before_the_limit(self):
        for runs in self.d1["jobs"]["main"].values():
            for r in runs:
                for i in r["injections"]:
                    self.assertLess(i["t1"] + B.ONSET_END_MARGIN_D, lock.LOCK_MJD + 1)
                    m = int(B.months_of(np.array([i["t0"]]))[0])
                    self.assertIn(m, B.season_months(i["cell"]["season"], i["lat"]))

    def test_sparse_rule_holds_in_every_run(self):
        for job in ("main", "control", "response"):
            for tid, runs in self.d1["jobs"][job].items():
                k = self.d1["tiles"][tid]["K"]
                for r in runs:
                    injs = r["injections"]
                    self.assertLessEqual(len(injs), B.n_per_run(k))
                    for a in range(len(injs)):
                        for b in range(a + 1, len(injs)):
                            self.assertGreaterEqual(abs(injs[a]["t0"] - injs[b]["t0"]), B.SEP_DAYS)
                    self.assertFalse(any(i["kind"] == "translation" for i in injs) and len(injs) > 1)

    def test_pack_respects_near_sets(self):
        injs = [{"id": "a", "t0": 0, "_near": {"x", "y"}}, {"id": "b", "t0": 1000, "_near": {"y"}},
                {"id": "c", "t0": 2000, "_near": {"z"}}, {"id": "d", "t0": 100, "_near": {"q"}}]
        runs = B.pack(injs, 3)
        for r in runs:
            self.assertIsNone(B.check_sparse(r, 3))
        self.assertEqual(sorted(i["id"] for r in runs for i in r), ["a", "b", "c", "d"])
        self.assertEqual(B.check_sparse([injs[0], injs[1]], 3)[-9:], "too close")

    def test_n_per_run(self):
        self.assertEqual([B.n_per_run(k) for k in (5, 10, 18, 30, 96)], [2, 2, 3, 6, 6])

    def test_every_zero_injection_shares_a_run_with_a_large_one(self):
        for tid, runs in self.d1["jobs"]["main"].items():
            n, paired = B.zero_pairing(runs)
            self.assertEqual(n, B.ZERO_PER_TILE)
            self.assertEqual(paired, n, tid)
        self.assertEqual(self.d1["counts"]["main"]["zero_paired_with_8mm_or_more"],
                         self.d1["counts"]["main"]["zero"])

    def test_pack_pairs_zero_with_anchor(self):
        injs = [{"id": "z", "t0": 0, "_near": {"a"}, "amplitude_mm": 0.0},
                {"id": "s", "t0": 1000, "_near": {"b"}, "amplitude_mm": 2.0},
                {"id": "big", "t0": 2000, "_near": {"c"}, "amplitude_mm": 16.0}]
        runs = B.pack(injs, 2)
        run_z = [r for r in runs if any(i["id"] == "z" for i in r)][0]
        self.assertIn("big", [i["id"] for i in run_z])

    def test_exposure_table_and_placement_measure(self):
        exp = self.d1["exposure_tiles"]
        self.assertEqual(set(exp), {t for t, r in self.tab.items() if r.get("run")})
        for v in exp.values():
            self.assertGreater(v["window_years"]["10"], 0)
            self.assertGreaterEqual(v["window_years"]["3"], v["window_years"]["30"])
        st = B.Stations(["a", "b"], [0.0, 0.0], [0.0, 1.0], [lock.LOCK_MJD - 400, mjd("2008-01-01")],
                        [lock.LOCK_MJD, lock.LOCK_MJD], [1.1, 11.0])
        self.assertEqual(B.window_years(st, [0], 10, lock.LOCK_MJD)[0], 0.0)   # too short: never a centre
        rng = np.random.default_rng(0)
        picks = {B.place(rng, st, np.array([0, 1]), 10, None, lock.LOCK_MJD)[0] for _ in range(30)}
        self.assertEqual(picks, {1})
        null = self.d1["settings"]["null_bound"]
        self.assertEqual(null["outcome"], "surviving")
        self.assertEqual(null["bound_of_record_percentile"], 84)

    def test_controls(self):
        tid = self.d1["control_tiles"][0]
        injs = [i for r in self.d1["jobs"]["control"][tid] for i in r["injections"]]
        kinds = sorted(i["control"] for i in injs)
        self.assertEqual(kinds.count("isolated_step"), 3)
        self.assertEqual(kinds.count("colocated_step"), 1)
        self.assertEqual(kinds.count("network_upgrade"), 2)
        self.assertEqual({k for k in kinds if k.startswith("translation")}, {"translation_step",
                                                                             "translation_ramp"})
        up = [i for i in injs if i["control"] == "network_upgrade"]
        self.assertTrue(set(up[0]["vectors"]).isdisjoint(up[1]["vectors"]))
        for i in injs:
            if i["kind"] == "steps":
                for v in i["vectors"].values():
                    self.assertAlmostEqual(float(np.linalg.norm(v)), i["amplitude_mm"], places=2)


# ---------------------------------------------------------------------------
# date lock: injected files and loading predictions
# ---------------------------------------------------------------------------

def write_daily(dirpath, name, lat, lon, start, end, seed=0, extra_after_lock=False):
    rng = np.random.default_rng(seed)
    days = np.arange(start, end, dtype=np.int32)
    if extra_after_lock:
        days = np.concatenate([days, np.arange(lock.LOCK_MJD, lock.LOCK_MJD + 200, dtype=np.int32)])
    n = len(days)
    t = (days - days[0]) / 365.25
    arrays = {"mjd": days,
              "east": 0.003 * t + 0.001 * np.sin(2 * np.pi * t) + rng.normal(0, 0.0015, n),
              "north": 0.002 * t + rng.normal(0, 0.0015, n),
              "up": 0.002 * np.cos(2 * np.pi * t) + rng.normal(0, 0.004, n),
              "sig_e": np.full(n, 0.001), "sig_n": np.full(n, 0.001), "sig_u": np.full(n, 0.003),
              "corr_en": np.zeros(n), "corr_eu": np.zeros(n), "corr_nu": np.zeros(n),
              "ant_height": np.zeros(n), "bad_sigma": np.zeros(n, bool)}
    arrays["east"][0] = -0.0
    meta = {"station": name, "lat": lat, "lon": lon, "height": 100.0, "ref_e": [0, 0.0], "ref_n": [0, 0.0],
            "ref_u": [0, 0.0], "source_sha256": "x" * 64, "parser_version": 1}
    np.savez_compressed(os.path.join(dirpath, safe_file_name(name + ".npz")), meta=np.array(json.dumps(meta)),
                        **arrays)


def write_index(dirpath, rows):
    with open(os.path.join(dirpath, "index.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["station", "lat", "lon", "height", "n_days"])
        for name, lat, lon in rows:
            w.writerow([name, "%.6f" % lat, "%.6f" % lon, "100.0", "1"])


class TestLock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        write_daily(self.tmp, "AAAA", 35.0, 10.0, mjd("2016-01-01"), mjd("2018-12-31"), extra_after_lock=True)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_injected_arrays_stop_before_the_limit(self):
        inj = {"kind": "source", "amplitude_mm": 5.0, "t0": float(mjd("2017-01-01")), "norm_m": 1.0,
               "components": [{"source": B.source_specs("mogi", "small", 35.0, 10.0, 0)[0],
                               "time": {"shape": "step"}, "delay_d": 0.0}]}
        a, meta, sig = B.injected_arrays("AAAA", [inj], 35.0, 10.0, lock.LOCK_MJD, self.tmp)
        self.assertLess(int(a["mjd"].max()), lock.LOCK_MJD)
        self.assertNotIn("n_lines", meta)
        a2, _, _ = B.injected_arrays("AAAA", [inj], 35.0, 10.0, mjd("2018-01-01"), self.tmp)
        self.assertLess(int(a2["mjd"].max()), mjd("2018-01-01"))
        with self.assertRaises(lock.LockViolation):
            B.injected_arrays("AAAA", [inj], 35.0, 10.0, lock.LOCK_MJD + 1, self.tmp)

    def test_zero_signal_keeps_values_bitwise(self):
        inj = {"kind": "source", "amplitude_mm": 0.0, "t0": float(mjd("2017-01-01")), "norm_m": 1.0,
               "components": [{"source": B.source_specs("mogi", "small", 35.0, 10.0, 0)[0],
                               "time": {"shape": "step"}, "delay_d": 0.0}]}
        a, _, _ = B.injected_arrays("AAAA", [inj], 35.0, 10.0, lock.LOCK_MJD, self.tmp)
        ref, _ = lock.load_station_prelock("AAAA", daily_dir=self.tmp)
        for k in Tenv3Series.ARRAY_FIELDS:
            self.assertEqual(a[k].tobytes(), ref[k].tobytes(), k)
        self.assertEqual(math.copysign(1.0, a["east"][0]), -1.0)

    def test_all_station_reads_go_through_the_lock_loader(self):
        real = lock.load_station_prelock
        calls = []

        def spy(station, start=None, end=None, daily_dir=None):
            calls.append((station, end))
            return real(station, start, end, daily_dir)

        inj = {"kind": "steps", "amplitude_mm": 3.0, "vectors": {"AAAA": [1, 1, 1]}, "time": {"shape": "step"},
               "t0": float(mjd("2017-01-01"))}
        with mock.patch.object(lock, "load_station_prelock", spy), \
                mock.patch("faultline.io_ngl.load_station_file", side_effect=AssertionError("direct read")):
            B.injected_arrays("AAAA", [inj], 35.0, 10.0, lock.LOCK_MJD, self.tmp)
            B.loading_arrays("AAAA", lock.LOCK_MJD, self.tmp, "alone", loading_dir=self.tmp)
        self.assertEqual(calls, [("AAAA", lock.LOCK_MJD)] * 2)

    def test_loading_reader_stops_at_the_limit(self):
        path = os.path.join(self.tmp, "aaaa")
        lines = [" 00na   35.0   10.0  ntal tenv3 files through 17 jan 2026"]
        import datetime as dt
        d = dt.date(2018, 12, 25)
        months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
        for k in range(20):
            day = d + dt.timedelta(days=k)
            lines.append("AAAA %02d%s%02d 2019.0 0.001 0.002 %.3f" % (day.year % 100, months[day.month - 1],
                                                                     day.day, 0.001 * k))
        lines.append("garbage line that should not be read")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        m, v = B.read_loading(path, lock.LOCK_MJD)
        self.assertEqual(len(m), 7)
        self.assertLess(int(m.max()), lock.LOCK_MJD)
        np.testing.assert_allclose(v[-1], [0.001, 0.002, 0.006])
        with self.assertRaises(lock.LockViolation):
            B.read_loading(path, lock.LOCK_MJD + 1)

    def test_loading_prediction_sums_components_and_marks_gaps(self):
        ld = os.path.join(self.tmp, "load")
        for comp, val in zip(B.LOADING_COMPONENTS, (0.001, 0.002, 0.004)):
            os.makedirs(os.path.join(ld, comp + "_cm"))
            with open(os.path.join(ld, comp + "_cm", "aaaa"), "w", encoding="utf-8") as f:
                f.write("header\nAAAA 18JAN01 2018.0 %g 0 0\nAAAA 18JAN03 2018.0 %g 0 0\n" % (val, val))
        p = B.loading_prediction("AAAA", [mjd("2018-01-01"), mjd("2018-01-02"), mjd("2018-01-03")],
                                 lock.LOCK_MJD, ld)
        self.assertAlmostEqual(p[0, 0], 0.007)
        self.assertTrue(np.isnan(p[1]).all())
        self.assertAlmostEqual(p[2, 0], 0.007)
        self.assertTrue(np.isnan(B.loading_prediction("BBBB", [mjd("2018-01-01")], lock.LOCK_MJD, ld)).all())


# ---------------------------------------------------------------------------
# station-stage reuse with P's own script on a synthetic overlay
# ---------------------------------------------------------------------------

class TestStationReuse(unittest.TestCase):
    """Baseline, a zero-amplitude run and a nonzero run through `run_baseline` and `run_injected`; the
    station stage is P's script (one process), the network stage and the ranking are replaced by a probe
    that compares the working station output with the baseline at the moment the ranking would read it."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.daily = os.path.join(cls.tmp, "daily")
        os.makedirs(cls.daily)
        rows = [("AAAA", 35.0, 10.0), ("BBBB", 35.05, 10.05), ("CCCC", 34.95, 10.1), ("DDDD", 38.5, 13.5)]
        for k, (n, la, lo) in enumerate(rows):
            write_daily(cls.daily, n, la, lo, mjd("2010-01-01"), mjd("2017-12-31"), seed=k,
                        extra_after_lock=(n == "BBBB"))
        write_index(cls.daily, rows)
        cls.names = [r[0] for r in rows]
        cls.ctx = B.Context("synth", (30, 40, 5, 15), (30, 40, 5, 15), 10, ("A",), cls.names, "2018-01-01",
                            os.path.join(cls.tmp, "out"), lk.GateToken("test", {}, {}), daily_dir=cls.daily,
                            smoke=True)
        cls.probe = []
        cls.calls = []
        real_loader = lock.load_station_prelock

        def spy(station, start=None, end=None, daily_dir=None):
            cls.calls.append((station, end, daily_dir))
            return real_loader(station, start, end, daily_dir)

        def run_logged(cmd, logf):
            if any(str(c).endswith("lineA_station_stage.py") for c in cmd):
                cmd = B._set_arg(cmd, "--processes", "1")
                with open(logf, "w") as f:
                    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
            else:
                os.makedirs(cmd[cmd.index("--out") + 1], exist_ok=True)

        def rank(ctx, station_d2, net):
            base = os.path.join(ctx.base_station, "d2")
            if os.path.abspath(station_d2) != os.path.abspath(base):
                cls.probe.append({"equal": B.outputs_equal(base, station_d2),
                                  "rows": changed_rows(base, station_d2)})
            return {"tile": ctx.tid, "streams": [], "episodes": []}

        with mock.patch.object(B, "_run_logged", run_logged), mock.patch.object(B, "rank", rank), \
                mock.patch.object(lock, "load_station_prelock", spy):
            cls.base = B.run_baseline(cls.ctx)
            pos = B.tile_positions(cls.ctx)
            zero = {"id": "z", "kind": "source", "amplitude_mm": 0.0, "t0": float(mjd("2015-03-01")),
                    "components": [{"source": s, "time": {"shape": "ramp", "duration": 10.0}, "delay_d": 0.0}
                                   for s in B.source_specs("mogi", "small", 35.0, 10.05, 0.0)]}
            zero["norm_m"] = B.static_peak([c["source"] for c in zero["components"]])
            zero["t1"] = zero["t0"] + 10.0
            big = dict(zero, id="b", amplitude_mm=40.0)
            cls.touched = sorted(B.run_touched(zero, pos))
            cls.r0 = B.run_injected(cls.ctx, {"run_id": "zero", "injections": [zero]}, pos)
            cls.after0 = B.outputs_equal(os.path.join(cls.ctx.base_station, "d2"),
                                         os.path.join(cls.ctx.work_station, "d2"))
            cls.r1 = B.run_injected(cls.ctx, {"run_id": "big", "injections": [big]}, pos)
            cls.after1 = B.outputs_equal(os.path.join(cls.ctx.base_station, "d2"),
                                         os.path.join(cls.ctx.work_station, "d2"))
            cls.again = B.run_injected(cls.ctx, {"run_id": "big", "injections": [big]}, pos)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_touched_stations(self):
        self.assertEqual(self.touched, ["AAAA", "BBBB", "CCCC"])        # DDDD is 450 km away
        self.assertEqual(self.r0["touched"], 3)
        self.assertEqual(self.r0["processed"], 3)

    def test_zero_amplitude_reproduces_the_station_stage_bitwise(self):
        self.assertTrue(self.probe[0]["equal"])
        self.assertEqual(self.probe[0]["rows"], [])

    def test_signal_changes_only_touched_rows(self):
        self.assertFalse(self.probe[1]["equal"])
        rows = B.station_rows(os.path.join(self.ctx.base_station, "d2"))
        self.assertTrue(set(self.probe[1]["rows"]) <= {rows[n] for n in self.touched})
        self.assertIn(rows["BBBB"], self.probe[1]["rows"])

    def test_restore_returns_to_the_baseline(self):
        self.assertTrue(self.after0)
        self.assertTrue(self.after1)
        self.assertFalse(os.path.exists(B._dirty_path(self.ctx)))
        for n in self.names:
            fn = safe_file_name(n + ".npz")
            self.assertEqual(lk.sha256_file(os.path.join(self.ctx.overlay, fn)),
                             lk.sha256_file(os.path.join(self.daily, fn)))
        self.assertIsNone(self.again)                     # a finished run is not repeated

    def test_injected_runs_read_through_the_lock_and_stay_before_it(self):
        reads = [c for c in self.calls if c[2] == self.daily]
        self.assertEqual(sorted({c[0] for c in reads}), self.touched)
        self.assertTrue(all(c[1] == mjd("2018-01-01") for c in reads))
        with open(os.path.join(self.ctx.path("results"), "big.json"), encoding="utf-8") as f:
            res = json.load(f)
        self.assertGreater(res["max_signal_mm"]["BBBB"], 10.0)

    def test_recover_after_an_interrupted_run(self):
        work = os.path.join(self.ctx.work_station, "d2")
        rows = B.station_rows(work)
        B.write_json(B._dirty_path(self.ctx), {"run": "x", "stations": ["AAAA"], "rows": [rows["AAAA"]],
                                               "full": False, "network": None})
        z = np.load(os.path.join(work, "rate.npy"), mmap_mode="r+")
        z[rows["AAAA"]] = 99.0
        z.flush()
        del z
        a, meta = lock.load_station_prelock("AAAA", daily_dir=self.daily)
        B.write_station_file(self.ctx.overlay, "AAAA", a, meta, "x")
        self.assertTrue(B.recover(self.ctx))
        self.assertTrue(B.outputs_equal(os.path.join(self.ctx.base_station, "d2"), work))
        self.assertEqual(lk.sha256_file(os.path.join(self.ctx.overlay, "AAAA.npz")),
                         lk.sha256_file(os.path.join(self.daily, "AAAA.npz")))

    def test_commands_use_the_overlay_and_the_given_folders(self):
        st, nw = B.commands(self.ctx, "X_station", "X_net")
        self.assertEqual(st[st.index("--daily-dir") + 1], self.ctx.overlay)
        self.assertEqual(st[st.index("--out") + 1], "X_station")
        self.assertEqual(st[st.index("--end") + 1], "2018-01-01")
        self.assertEqual(nw[nw.index("--run") + 1], os.path.join("X_station", "d2"))
        self.assertEqual(nw[nw.index("--out") + 1], "X_net")


def changed_rows(a_d2, b_d2):
    n = len(B.station_rows(a_d2))
    out = set()
    for rel in B.row_arrays(a_d2, n):
        x, y = np.load(os.path.join(a_d2, rel)), np.load(os.path.join(b_d2, rel))
        diff = x.view(np.uint8).reshape(n, -1) != y.view(np.uint8).reshape(n, -1)
        out.update(np.flatnonzero(diff.any(axis=1)).tolist())
    return sorted(out)


# ---------------------------------------------------------------------------
# recovery and retention
# ---------------------------------------------------------------------------

class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.quiet = ep(52000, 52010, [20.0], [20.0], stream="local_X", rank=1)
        self.base = result([self.quiet])

    def test_changed_member_at_time_and_place_recovers(self):
        new = ep(55002, 55008, [35.2], [10.1], rank=1)
        inj = injection()
        moved = dict(self.quiet, rank=2)
        scores, ret = B.score_run(self.base, result([new, moved]), [inj])
        s = scores[0]
        self.assertTrue(s["recovered"])
        self.assertFalse(s["high_own"])
        self.assertFalse(s["occupied"])
        self.assertEqual(s["distinct"], 1)
        self.assertEqual(ret["unrelated"], 1)
        self.assertEqual(ret["kept"], 1)
        self.assertEqual(ret["rank_within_new"], 0)     # moved down by 1 but no new member above it in its stream

    def test_wrong_place_or_time_does_not_recover(self):
        inj = injection()
        far = ep(55002, 55008, [37.0], [10.0])
        late = ep(55300, 55310, [35.0], [10.0])
        scores, _ = B.score_run(self.base, result([far, late, self.quiet]), [inj])
        self.assertFalse(scores[0]["recovered"])

    def test_unchanged_baseline_episode_is_occupation_not_recovery(self):
        old = ep(55002, 55008, [35.0], [10.0], stream="local_Y")
        base = result([self.quiet, old])
        scores, _ = B.score_run(base, result([self.quiet, dict(old)]), [injection()])
        self.assertTrue(scores[0]["occupied"])
        self.assertFalse(scores[0]["recovered"])

    def test_tolerance_rule(self):
        b = ep(55000, 55010, [35.0], [10.0], stations=["A", "B"])
        u = {(7, "A", "local_C1H"): 2.0}
        self.assertFalse(B.changed_flags([dict(b, first=55005, last=55015)], u, [b], u)[0])
        self.assertTrue(B.changed_flags([dict(b, first=55008)], u, [b], u)[0])
        self.assertTrue(B.changed_flags([dict(b, peak_over_u=1.4)], u, [b], u)[0])
        self.assertFalse(B.changed_flags([dict(b, peak_over_u=1.3)], u, [b], u)[0])
        self.assertTrue(B.changed_flags([dict(b, stations=["A", "C", "D"])], u, [b], u)[0])
        self.assertTrue(B.changed_flags([dict(b, stream="other")], u, [b], u)[0])

    def test_high_support_and_surviving(self):
        members = [ep(55002, 55008, [35.1], [10.1], lag=lag, stream="local_C1H") for lag in (3, 7, 14)]
        scores, _ = B.score_run(self.base, result([self.quiet] + members), [injection()], refs=empty_refs())
        self.assertTrue(scores[0]["high_own"])
        self.assertTrue(scores[0]["high_borrowed"])
        self.assertTrue(scores[0]["surviving"])
        self.assertEqual(scores[0]["cause_v2"], "unexplained")
        self.assertEqual(scores[0]["lags"], [3, 7, 14])

    def test_flagged_or_uncovered_members_do_not_count(self):
        new = ep(55002, 55008, [35.2], [10.1], flags=["above_cap"])
        scores, _ = B.score_run(self.base, result([new, self.quiet]), [injection()])
        self.assertFalse(scores[0]["recovered"])
        new = ep(55002, 55008, [35.2], [10.1], lag=30)
        scores, _ = B.score_run(self.base, result([new, self.quiet]), [injection()])
        self.assertFalse(scores[0]["recovered"])

    def test_translation_matches_anywhere(self):
        inj = dict(injection(), core="all")
        new = ep(55002, 55008, [-10.0], [100.0])
        scores, _ = B.score_run(self.base, result([new, self.quiet]), [inj])
        self.assertTrue(scores[0]["recovered"])

    def test_retention_counts_lost_unrelated_episodes(self):
        scores, ret = B.score_run(self.base, result([ep(55002, 55008, [35.2], [10.1])]), [injection()])
        self.assertEqual(ret["kept"], 0)
        self.assertEqual(ret["kept_share"], 0.0)
        self.assertTrue(ret["disturbed"])                    # kept share below 0.95
        self.assertEqual(ret["changed_members"], 1)
        self.assertEqual(ret["changed_unattributed"], 0)
        _, ret = B.score_run(self.base, result([self.quiet]), [injection()])
        self.assertFalse(ret["disturbed"])

    def test_background_high_support_episode_is_not_lent_to_a_one_stream_injection(self):
        # a baseline high-support episode (8 streams) 130 km from the injection's core station: it does not meet
        # the hit rule itself (not occupied), but the one changed member of the injection joins it (sites 78 km
        # apart, overlapping spans)
        bg = [ep(54990, 55080, [36.2], [10.0], stream="s%d" % i) for i in range(8)]
        base = result([self.quiet] + bg)
        new = ep(55002, 55008, [35.5], [10.0], stream="s_new")
        scores, _ = B.score_run(base, result([self.quiet] + [dict(e) for e in bg] + [new]), [injection()],
                                refs=empty_refs())
        s = scores[0]
        self.assertFalse(s["occupied"])
        self.assertTrue(s["recovered"])
        self.assertTrue(s["high_borrowed"])                  # the whole distinct episode is high-support
        self.assertTrue(s["surviving_borrowed"])
        self.assertFalse(s["high_own"])                      # the injection's own member is one stream
        self.assertFalse(s["surviving"])
        self.assertEqual(s["others"], 8)
        self.assertEqual(s["n_streams_own"], 1)
        self.assertEqual(s["topk_slots"], 1)

    def test_disturbed_runs_are_not_fitted(self):
        rows = [{"tile": "a", "amplitude_mm": 4.0, "cell": {"duration": 3}, "occupied": False, "recovered": True,
                 "disturbed": True},
                {"tile": "a", "amplitude_mm": 4.0, "cell": {"duration": 3}, "occupied": False, "recovered": True,
                 "disturbed": False}]
        self.assertEqual(len(B.fit_rows(rows, "recovered")), 1)


# ---------------------------------------------------------------------------
# fit, bootstrap, extrapolation
# ---------------------------------------------------------------------------

def simulated_scores(beta, tiles, reps=3, seed=0, tile_shift=None):
    rng = np.random.default_rng(seed)
    out = []
    for t in tiles:
        for _ in range(reps):
            for d in B.DURATIONS_D:
                for f in B.FOOTPRINTS:
                    for g in B.GEOMETRIES:
                        for s in B.SEASONS:
                            for a in B.AMPLITUDES_MM:
                                cell = {"duration": d, "footprint": f, "geometry": g, "season": s}
                                x = np.array([1.0, math.log2(a)] + B.cell_vector(cell))
                                eta = x @ beta + (tile_shift or {}).get(t, 0.0)
                                y = rng.uniform() < 1 / (1 + math.exp(-eta))
                                out.append({"tile": t, "amplitude_mm": a, "cell": cell, "occupied": False,
                                            "recovered": bool(y), "high_own": bool(y), "surviving": bool(y)})
    return out


class TestFit(unittest.TestCase):
    beta = np.array([-6.0, 2.0, 0.5, 1.0, 0.5, 1.0, -0.5, -1.0, 0.2])

    def test_logistic_recovers_parameters(self):
        sc = simulated_scores(self.beta, ["a", "b", "c", "d"], reps=4)
        X = B.design_matrix(sc)
        y = np.array([s["recovered"] for s in sc], float)
        b, ok = B.fit_logistic(X, y)
        self.assertTrue(ok)
        np.testing.assert_allclose(b, self.beta, atol=0.45)

    def test_a50_a90_and_bootstrap(self):
        sc = simulated_scores(self.beta, ["a", "b", "c", "d", "e", "f"], reps=2, seed=3)
        c = B.curve(sc, "recovered", ["a", "b", "c", "d", "e", "f"], boot=40)
        ref = c["reference"]
        x = np.array([1.0, 0.0] + B.cell_vector(B.REFERENCE_CELL))
        true50 = 2 ** (-(x @ self.beta) / self.beta[1])
        true90 = 2 ** ((math.log(9) - x @ self.beta) / self.beta[1])
        self.assertLess(abs(math.log2(ref["A50_mm"] / true50)), 0.3)
        self.assertLess(abs(math.log2(ref["A90_mm"] / true90)), 0.4)
        self.assertLessEqual(ref["A50_ci90"][0], ref["A50_mm"])
        self.assertGreaterEqual(ref["A50_ci90"][1], ref["A50_mm"])
        self.assertLess(ref["A50_mm"], ref["A90_mm"])

    def test_occupied_and_zero_rows_are_not_fitted(self):
        rows = [{"tile": "a", "amplitude_mm": 0.0, "cell": {}, "occupied": False, "recovered": True},
                {"tile": "a", "amplitude_mm": 4.0, "cell": {"duration": 3}, "occupied": True, "recovered": True},
                {"tile": "a", "amplitude_mm": 4.0, "cell": {"duration": 3}, "occupied": False, "recovered": True}]
        self.assertEqual(len(B.fit_rows(rows, "recovered")), 1)

    def test_extrapolation_predicts_validation_tiles(self):
        tiles = ["p%d" % i for i in range(12)] + ["v%d" % i for i in range(5)]
        rng = np.random.default_rng(5)
        covs, shift = {}, {}
        for t in tiles:
            dens = 10 ** rng.uniform(-1, 1)
            covs[t] = {"density_per_1e4_km2": dens, "spacing_km": 10 ** rng.uniform(0.7, 2),
                       "noise_h_mm": rng.uniform(1.5, 6), "span_years": rng.uniform(3, 14)}
            shift[t] = 1.6 * math.log10(dens)              # denser: detected at smaller amplitude
        sc = simulated_scores(self.beta, tiles, reps=3, seed=7, tile_shift=shift)
        c = B.curve(sc, "recovered", tiles[:12], boot=5)
        eff = B.tile_effects(sc, "recovered", tiles, np.array(c["beta"]))
        ex = B.extrapolation(eff, covs, tiles[:12], tiles[12:], names=("density_per_1e4_km2",))
        self.assertTrue(ex["fitted"])
        self.assertAlmostEqual(ex["coef"][1], -1.6 / self.beta[1], delta=0.35)
        self.assertLess(ex["validation_rmse_log2"], 0.6)
        lo, hi = ex["validation_rmse_ci"]
        self.assertLess(lo, ex["validation_rmse_log2"])
        self.assertGreater(hi, ex["validation_rmse_log2"])
        self.assertEqual(ex["established"], hi < B.RMSE_LIMIT_LOG2)

    def test_censored_tiles(self):
        tiles = ["p%d" % i for i in range(12)] + ["v0"]
        covs = {t: {"density_per_1e4_km2": 10 ** (i / 6 - 1)} for i, t in enumerate(tiles)}
        sc = simulated_scores(self.beta, tiles, reps=1, seed=11)
        for r in sc:                       # p0 and p1 recover nothing, p2 everything
            if r["tile"] in ("p0", "p1"):
                r["recovered"] = False
            if r["tile"] == "p2":
                r["recovered"] = True
        c = B.curve(sc, "recovered", tiles[:12], boot=5)
        eff = B.tile_effects(sc, "recovered", tiles, np.array(c["beta"]))
        self.assertEqual(eff["p0"]["censored"], "above")
        self.assertIsNone(eff["p0"]["log2_A50"])
        self.assertEqual(eff["p0"]["statement"], "A50 above 32 mm")
        self.assertEqual(eff["p2"]["censored"], "below")
        self.assertIsNotNone(eff["p3"]["log2_A50"])
        self.assertIn("converged", eff["p3"])
        ex = B.extrapolation(eff, covs, tiles[:12], ["v0"], names=("density_per_1e4_km2",))
        self.assertTrue(ex["fitted"])
        self.assertEqual(ex["n_train"], 9)                  # censored tiles left out of the least squares
        self.assertEqual(ex["censored_primary"], {"p0": "above", "p1": "above", "p2": "below"})
        for r in sc:                       # five censored primary tiles: 7 uncensored, fewer than 8
            if r["tile"] in ("p3", "p4"):
                r["recovered"] = False
        eff = B.tile_effects(sc, "recovered", tiles, np.array(c["beta"]))
        ex = B.extrapolation(eff, covs, tiles[:12], ["v0"], names=("density_per_1e4_km2",))
        self.assertFalse(ex["fitted"])
        self.assertFalse(ex["established"])
        # a censored validation tile is counted apart: predicted on the same side of the ladder or not
        eff = {t: {"log2_A50": 2.0 + 0.1 * i, "ci90": [1.0, 3.0], "censored": None} for i, t in enumerate(tiles)}
        eff["v0"] = {"log2_A50": None, "censored": "above"}
        ex = B.extrapolation(eff, covs, tiles[:12], ["v0"], names=("density_per_1e4_km2",))
        self.assertEqual(ex["validation_censored"]["v0"]["same_side"], False)
        self.assertFalse(ex["established"])

    def test_rmse_interval(self):
        rmse, (lo, hi) = B.rmse_interval([0.5, -0.5, 0.5, -0.5, 0.5])
        self.assertAlmostEqual(rmse, 0.5)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.8)                         # 5 values: the RMSE is uncertain by a large factor
        self.assertIsNone(B.rmse_interval([])[0])


class TestAmendment1(unittest.TestCase):
    """T021 amendment 1: the per-tile offset fit no longer runs away, intervals that reach past the ladder are
    unbounded (inf) rather than NaN, no amplitude overflows, and `bound` reads the stage-A results layout."""
    beta = np.array([-6.02, 0.76, -0.14, -0.58, -0.23, 0.48, 0.63, 0.46, 0.36])

    def runaway_tile(self, tid="t", successes=2):
        """Few successes, all at the largest offsets: undamped Newton from 0 overshoots and diverges."""
        cells = [{"duration": d, "footprint": f, "geometry": "thrust", "season": "winter"}
                 for d in B.DURATIONS_D for f in B.FOOTPRINTS]
        rows = [{"tile": tid, "amplitude_mm": a, "cell": c, "occupied": False, "recovered": False}
                for c in cells for a in (4.0, 8.0, 16.0, 32.0)]
        off = B.design_matrix(rows)[:, 1:] @ self.beta[1:]
        for i in np.argsort(off)[-successes:]:
            rows[i]["recovered"] = True
        return rows, off

    def test_offset_fit_reaches_the_maximum_where_plain_newton_runs_away(self):
        rows, off = self.runaway_tile()
        y = np.array([float(r["recovered"]) for r in rows])
        one = np.ones((len(y), 1))
        a_plain, ok_plain = B.fit_logistic(one, y, offset=off, ridge=0.0)
        self.assertFalse(ok_plain)                              # the failure seen in the T021 fit
        self.assertGreater(abs(a_plain[0]), 1e6)
        a, ok = B.fit_logistic(one, y, offset=off, ridge=0.0, halving=True)
        self.assertTrue(ok)
        self.assertAlmostEqual(float(np.sum(y - B.expit(a[0] + off))), 0.0, places=8)   # score equation
        X = B.design_matrix(rows)                                # unchanged where plain Newton converges
        yy = np.array([float(i % 3 == 0) for i in range(len(rows))])
        b0, ok0 = B.fit_logistic(X, yy)
        b1, ok1 = B.fit_logistic(X, yy, halving=True)
        self.assertTrue(ok0 and ok1)
        np.testing.assert_allclose(b0, b1, atol=1e-8)

    def test_tile_effects_and_extrapolation_do_not_overflow(self):
        import warnings
        rows, _ = self.runaway_tile("v")
        with warnings.catch_warnings():
            warnings.simplefilter("error")                       # no "invalid value" from inf - inf
            eff = B.tile_effects(rows, "recovered", ["v"], self.beta)
        e = eff["v"]
        self.assertTrue(e["converged"])
        self.assertEqual(e["draws_not_converged"], 0)
        self.assertTrue(math.isfinite(e["log2_A50"]) and abs(e["log2_A50"]) < 20)
        self.assertTrue(math.isfinite(e["ci90"][0]))
        self.assertEqual(e["ci90"][1], math.inf)                 # many draws without success: unbounded above
        finite = [d for d in e["draws"] if d is not None and math.isfinite(d)]
        self.assertLess(max(abs(d) for d in finite), 20)
        # extrapolation with such a validation tile, and with an interval end far past any float exponent
        prim = ["p%d" % i for i in range(9)]
        covs = {t: {"density_per_1e4_km2": 1.0 + i} for i, t in enumerate(prim + ["v", "w"])}
        effects = {t: {"log2_A50": 3.0 + 0.1 * i, "censored": None, "converged": True, "ci90": [2.0, 4.0]}
                   for i, t in enumerate(prim)}
        effects["v"] = e
        effects["w"] = {"log2_A50": 3.0, "censored": None, "converged": True, "ci90": [-2000.0, 2000.0]}
        ex = B.extrapolation(effects, covs, prim, ["v", "w"], names=("density_per_1e4_km2",))
        self.assertEqual(ex["validation"]["v"]["measured_ci90_mm"][1], math.inf)
        self.assertEqual(ex["validation"]["w"]["measured_ci90_mm"], [0.0, math.inf])
        self.assertTrue(ex["validation"]["w"]["within_measured_ci"])

    def test_percentile_with_infinite_draws(self):
        v = [1.0, 2.0, 3.0, 4.0] + [math.inf] * 6 + [float("nan")]
        self.assertEqual(B.percentile_inf(v, 95), math.inf)
        self.assertEqual(B.percentile_inf(v, 5), float(np.percentile([1.0, 2.0, 3.0, 4.0], 5 * 9 / 3)))
        self.assertEqual(B.percentile_inf([-math.inf] * 3 + [1.0, 2.0], 5), -math.inf)
        self.assertEqual(B.percentile_inf([-math.inf, math.inf], 5), -math.inf)
        self.assertEqual(B.percentile_inf([-math.inf, math.inf], 95), math.inf)
        x = np.random.default_rng(1).normal(size=50)
        for q in (5, 50, 95):
            self.assertEqual(B.percentile_inf(x, q), float(np.percentile(x, q)))
        self.assertIsNone(B.percentile_inf([float("nan")], 5))
        self.assertIsNone(B.mm_of_log2(None))
        self.assertEqual(B.mm_of_log2(3.0), 8.0)
        self.assertEqual(B.mm_of_log2(-math.inf), 0.0)

    def test_bound_reads_the_stage_A_results_layout(self):
        nb = TestNullBound()
        ev = {"quake_control": {"reading": {"verdict": B.BOUND_CONTROL_PASS}},
              "survivors_by_tile": {"m1": 4, "m2": 2, "x1": 50}}
        doc = {"gate": {}, "code_commit": "c", "p_commit": "p", "seconds": {}, "evaluation": ev}
        self.assertIs(B.evaluation_of(doc), ev)
        self.assertIs(B.evaluation_of(ev), ev)
        with self.assertRaises(ValueError):
            B.evaluation_of({"gate": {}, "seconds": {}})
        tmp = tempfile.mkdtemp()
        try:
            paths = {}
            for name, obj in (("design", nb.design()), ("fit", nb.fit()), ("results", doc)):
                paths[name] = os.path.join(tmp, name + ".json")
                with open(paths[name], "w", encoding="utf-8") as f:
                    json.dump(obj, f, default=lambda o: o.tolist())
            with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
                B.main(["bound", "--design", paths["design"], "--root", tmp, "--fit", paths["fit"],
                        "--evaluation", paths["results"]])
            with open(os.path.join(tmp, "stageB_bound.json"), encoding="utf-8") as f:
                r = json.load(f)
            self.assertTrue(r["computed"])
            self.assertEqual(r["control_verdict"], B.BOUND_CONTROL_PASS)
            self.assertEqual(r["populations"]["10|medium|thrust|4-8"]["n"], 6)
            self.assertEqual(r["evaluation_sha256"], B.sha256_file(paths["results"]))
        finally:
            shutil.rmtree(tmp)


class TestNullBound(unittest.TestCase):
    beta = [-6.0, 2.0, 0.5, 1.0, 0.5, 1.0, -0.5, -1.0, 0.2]

    def design(self):
        tiles = {"m1": {"role": "primary"}, "m2": {"role": "primary"}}
        exp = {"m1": {"K": 10, "centres": 5, "window_years": {"3": 100.0, "10": 100.0, "30": 90.0},
                      "covariates": {"density_per_1e4_km2": 1.0}},
               "m2": {"K": 10, "centres": 5, "window_years": {"3": 50.0, "10": 50.0, "30": 40.0},
                      "covariates": {"density_per_1e4_km2": 1.0}},
               "x1": {"K": 30, "centres": 9, "window_years": {"3": 400.0, "10": 400.0, "30": 380.0},
                      "covariates": {"density_per_1e4_km2": 2.0}}}
        return {"tiles": tiles, "exposure_tiles": exp}

    def fit(self, established=False):
        eff = {"m1": {"log2_A50": 2.0, "censored": None, "draws": [2.0] * 10},
               "m2": {"log2_A50": None, "censored": "above"}}
        ex = {"fitted": established, "established": established, "covariates": ["density_per_1e4_km2"],
              "coef": [2.0, 0.0], "validation_rmse_log2": 0.0}
        vp = {"%s|%g-%g" % ((f,) + b): {"extrapolated": True} for f in B.FOOTPRINTS for b in B.AMPLITUDE_BANDS_MM}
        return {"surviving": {"fitted": True, "beta": self.beta, "beta_draws": [self.beta] * 7, "tile_effects": eff,
                              "extrapolation": ex, "validation_populations": vp}}

    def test_poisson_upper_limit(self):
        self.assertAlmostEqual(B.poisson_upper(0), -math.log(0.05), places=6)    # about 3.0
        self.assertAlmostEqual(B.poisson_upper(3), 7.7537, places=3)

    def test_bound_refuses_a_survivors_file_without_an_exposed_tile(self):
        with self.assertRaises(ValueError):
            B.null_bound(self.fit(), self.design(), {"m1": 4, "x1": 50})        # m2 missing, not zero

    def test_bound_gate_follows_the_earthquake_control(self):
        ok = {"quake_control": {"reading": {"verdict": B.BOUND_CONTROL_PASS}}, "survivors_by_tile": {"m1": 0}}
        self.assertEqual(B.bound_gate(ok), (True, B.BOUND_CONTROL_PASS))
        for v in ("chain faulty", "chance level invalid"):
            self.assertFalse(B.bound_gate({"quake_control": {"reading": {"verdict": v}}})[0])
        with self.assertRaises(ValueError):
            B.bound_gate({"quake_control": None})
        self.assertEqual(B.survivors_from(ok), {"m1": 0})
        with self.assertRaises(ValueError):
            B.survivors_from({"U_high_by_owner": {}})

    def test_bound_in_the_sampled_measure(self):
        r = B.null_bound(self.fit(), self.design(), {"m1": 4, "m2": 2, "x1": 50})
        self.assertTrue(r["computed"])
        pop = r["populations"]["10|medium|thrust|4-8"]      # the reference cell at the 4 mm edge = its A50
        self.assertEqual(pop["n"], 6)                        # survivors of the exposed (measured) tiles only
        self.assertFalse(pop["extrapolated"])
        e = 100.0 * 0.5 + 50.0 * 0.0                         # m2 censored above adds nothing
        self.assertAlmostEqual(pop["exposure_median"], e, places=6)
        self.assertAlmostEqual(pop["bound_of_record"], B.poisson_upper(6) / e, places=9)
        self.assertTrue(pop["beyond_measured_density"])      # 0.24 per station-year x 100 years > 2 per run
        p8 = r["populations"]["10|medium|thrust|8-16"]
        self.assertLess(p8["bound_of_record"], pop["bound_of_record"])
        self.assertEqual(len(r["populations"]), 27 * len(B.AMPLITUDE_BANDS_MM))

    def test_extrapolated_tiles_join_only_when_established_and_validated(self):
        f = self.fit(established=True)
        r = B.null_bound(f, self.design(), {"m1": 4, "m2": 2, "x1": 50})
        pop = r["populations"]["10|medium|thrust|4-8"]
        self.assertTrue(pop["extrapolated"])
        self.assertEqual(pop["n"], 56)
        self.assertAlmostEqual(pop["exposure_median"], 50.0 + 400.0 * 0.5, places=6)
        f["surviving"]["validation_populations"]["medium|4-8"]["extrapolated"] = False
        r = B.null_bound(f, self.design(), {"m1": 4, "m2": 2, "x1": 50})
        self.assertFalse(r["populations"]["10|medium|thrust|4-8"]["extrapolated"])
        self.assertTrue(r["populations"]["10|medium|thrust|8-16"]["extrapolated"])

    def test_validation_counts_per_population(self):
        tiles = ["v0", "v1", "v2"]
        covs = {t: {"density_per_1e4_km2": 1.0} for t in tiles}
        sc = simulated_scores(np.array(self.beta), tiles, reps=2, seed=4)
        for r in sc:
            r["surviving"] = r.pop("high_own")
        ex = {"fitted": True, "covariates": ["density_per_1e4_km2"], "coef": [2.45, 0.0]}   # the true log2 A50 (reference cell)
        good = B.validation_populations(sc, self.beta, ex, covs, tiles, "surviving")
        self.assertGreaterEqual(sum(v["extrapolated"] for v in good.values()), 13)
        bad = B.validation_populations(sc, self.beta, dict(ex, coef=[0.0, 0.0]), covs, tiles, "surviving")
        self.assertLess(sum(v["extrapolated"] for v in bad.values()), 10)
        self.assertEqual(B.band_of(32.0), 4)
        self.assertEqual(B.band_of(16.0), 4)
        self.assertEqual(B.band_of(1.0), 0)


# ---------------------------------------------------------------------------
# shifted tiling, loading and response summaries
# ---------------------------------------------------------------------------

class TestShifted(unittest.TestCase):
    def test_every_point_has_exactly_one_core(self):
        tiles = B.shifted_tiles()
        rng = np.random.default_rng(2)
        lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 3000)))
        lon = rng.uniform(-180, 180, 3000)
        cores = [b["core"] for b in tiles.values()]
        for la, lo in zip(lat, lon):
            n = sum(bool(G.in_box([la], [lo], c)[0]) for c in cores)
            self.assertEqual(n, 1, (la, lo))
            tid = B.shifted_owner(la, lo, tiles)
            self.assertTrue(G.in_box([la], [lo], tiles[tid]["ext"])[0])

    def test_shift_moves_edges(self):
        orig = {round(b["core"][0], 6) for b in G.tiles().values()}
        new = {round(b["core"][0], 6) for b in B.shifted_tiles().values()}
        self.assertEqual(len((orig & new) - {-90.0}), 0)

    def test_compare_and_match_share(self):
        a = [{"lo": 100, "hi": 120, "lat": [35.0], "lon": [10.0]}, {"lo": 500, "hi": 520, "lat": [0.0], "lon": [0.0]}]
        b = [{"lo": 110, "hi": 130, "lat": [35.5], "lon": [10.0]}]
        self.assertEqual(B.match_share(a, b), 0.5)
        self.assertEqual(B.match_share(b, a), 1.0)
        self.assertIsNone(B.match_share([], a))


class TestSummaries(unittest.TestCase):
    def test_loading_summary_counts_reproduced_episodes(self):
        e1 = ep(55002, 55008, [35.0], [10.0], lag=3, stream="s")
        e2 = ep(56002, 56008, [20.0], [10.0], lag=3, stream="t")
        base = result([e1, e2])
        load = result([ep(55000, 55010, [35.3], [10.0], lag=3, stream="s")])
        s = B.loading_summary(base, load)
        self.assertEqual(s["all"]["baseline"], 2)
        self.assertEqual(s["all"]["reproduced"], 0.5)
        self.assertEqual(s["all"]["chance_mean"], 0.0)
        self.assertIsNone(s["high"]["reproduced"])

    def test_response_summary(self):
        rows = [{"shape": "step", "amplitude_mm": 4.0, "recovered": True, "high_own": False, "occupied": False,
                 "timing_first": -3, "timing_last": 5, "distinct": 2},
                {"shape": "step", "amplitude_mm": 4.0, "recovered": False, "high_own": False, "occupied": False},
                {"shape": "step", "amplitude_mm": 4.0, "recovered": True, "high_own": True, "occupied": True,
                 "timing_first": 0, "timing_last": 0, "distinct": 1}]
        s = B.response_summary(rows)["step@4"]
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["recall_any"], 0.5)
        self.assertEqual(s["timing_first_median_d"], -3)
        self.assertEqual(s["fragmentation_mean"], 2.0)


# ---------------------------------------------------------------------------
# gate and estimate
# ---------------------------------------------------------------------------

class TestGate(unittest.TestCase):
    def test_tiles_are_refused_before_registration(self):
        with self.assertRaises(lk.GateError):
            B.tile_context("b16_019", {"tiles": {"b16_019": {}}})
        with self.assertRaises(lk.GateError):
            B.tile_context("not_a_tile", {"tiles": {}})
        with mock.patch.object(B, "registered_token", side_effect=AssertionError("gate reached")):
            with self.assertRaises(lk.GateError):
                B.tile_context("x", {"tiles": {}})              # not a stage-B tile: refused before the gate

    def test_design_sha_is_read_from_the_registered_files(self):
        self.assertEqual(B.registered_design_sha({"files": {"stageB_design": {"path": "x", "sha256": "ab"}}}), "ab")
        self.assertIsNone(B.registered_design_sha({"files": {}}))
        self.assertIsNone(B.registered_design_sha({}))

    def test_smoke_only_on_tuning_or_control_regions_under_tmp(self):
        with self.assertRaises(lk.GateError):
            B.smoke_context("b16_019")
        with self.assertRaises(lk.GateError):
            B.smoke_context("hawaii", root=os.path.join(B.RUN_ROOT, "x"))
        ctx = B.smoke_context("hawaii")
        self.assertEqual(ctx.end_date, "2018-01-01")
        self.assertTrue(ctx.root.startswith(B.TMP_ROOT))
        self.assertGreater(len(ctx.names), 10)

    def test_context_refuses_dates_after_the_lock(self):
        with self.assertRaises(lock.LockViolation):
            B.Context("x", (0, 1, 0, 1), (0, 1, 0, 1), 10, ("A",), ["A"], "2019-01-02", "D:/x",
                      lk.GateToken("t", {}, {}))
        c = B.Context("x", (0, 1, 0, 1), (0, 1, 0, 1), 10, ("A",), ["A"], "2018-06-01", "D:/x",
                      lk.GateToken("t", {}, {}))
        with self.assertRaises(lk.GateError):
            with c.cutoff():
                pass

    def test_lock_cutoff_for_runs_to_the_lock(self):
        c = B.Context("x", (0, 1, 0, 1), (0, 1, 0, 1), 10, ("A",), ["A"], "2019-01-01", "D:/x",
                      lk.GateToken("t", {}, {}))
        before = B.t2.CUTOFF_MJD
        with c.cutoff():
            self.assertEqual(B.t2.CUTOFF_MJD, lock.LOCK_MJD)
        self.assertEqual(B.t2.CUTOFF_MJD, before)


class TestEstimate(unittest.TestCase):
    def test_run_seconds(self):
        r = {"station_per_s": (10.0, 5.0), "network_s_per_station": (0.1, 0.2), "rank_s_base": (10.0, 20.0),
             "rank_s_per_station": (0.01, 0.02), "run_overhead_s": (5.0, 10.0)}
        lo, hi = B.run_seconds(1000, 50, r)
        self.assertAlmostEqual(lo, 50 / 5.0 + 100 + 10 + 10 + 5)
        self.assertAlmostEqual(hi, 50 / 10.0 + 200 + 20 + 20 + 10)
        lo, _ = B.run_seconds(1000, 50, r, full=True)
        self.assertAlmostEqual(lo, 1000 / 5.0 + 100 + 10 + 10 + 5)

    def test_estimate_sums_jobs(self):
        d = {"tiles": {"a": {"input_stations": 100}},
             "jobs": {"main": {"a": [{"injections": [{"kind": "source", "n_touched": 10}]}] * 3},
                      "control": {"a": [{"injections": [{"kind": "translation", "n_touched": 100}]}]},
                      "response": {}},
             "loading_tiles": ["a"]}
        e = B.estimate(d, shifted_inputs=[200])
        one = B.run_seconds(100, 10)
        self.assertAlmostEqual(e["hours"]["main"][0], round(3 * one[0] / 3600, 1))
        self.assertIn("shifted (later)", e["hours"])
        self.assertGreaterEqual(e["total_hours"][1], e["total_hours_without_shifted"][1])


if __name__ == "__main__":
    unittest.main()
