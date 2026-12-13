"""Tests for the Line B power study (faultline.lineb_power) and the catalogue lock."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import lineb_power as lp  # noqa: E402
from faultline.inject import ExpAccel, Ramp  # noqa: E402
from faultline.lock import LOCK_MJD, read_catalogue_prelock  # noqa: E402

HEADER = ("time,latitude,longitude,depth,mag,magType,nst,gap,dmin,rms,net,id,updated,place,type\n")


def cat_row(t, lat, lon, depth, mag, eid, typ="earthquake"):
    return '%s,%s,%s,%s,%s,mw,,,,,us,%s,2025-01-01T00:00:00Z,"near, somewhere",%s\n' % (
        t, lat, lon, depth, mag, eid, typ)


class CatalogueLockTest(unittest.TestCase):
    def write(self, text, meta=None):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "cat.csv")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        m = None
        if meta is not None:
            m = os.path.join(d, "cat.json")
            with open(m, "w", encoding="utf-8") as f:
                json.dump({"events_per_year": meta}, f)
        return p, m

    def test_stops_at_lock_and_never_parses_later_rows(self):
        text = (HEADER + cat_row("2017-05-01T00:00:00.000Z", 1, 2, 10, 6.1, "a")
                + cat_row("2018-12-31T23:59:59.990Z", 1, 2, 10, 5.5, "b")
                + cat_row("2019-01-01T00:00:00.000Z", 1, 2, 10, 7.0, "held")
                + "garbage row that would break a parser\n")
        p, m = self.write(text, {"2017": 1, "2018": 1, "2019": 5})
        rows = read_catalogue_prelock(p, m)
        self.assertEqual([r["id"] for r in rows], ["a", "b"])
        self.assertTrue(all(r["mjd"] < LOCK_MJD for r in rows))
        self.assertAlmostEqual(rows[1]["mjd"] % 1.0, 1.0 - 0.01 / 86400, places=6)

    def test_count_check_against_metadata(self):
        text = HEADER + cat_row("2017-05-01T00:00:00Z", 1, 2, 10, 6.1, "a")
        p, m = self.write(text, {"2017": 2})
        with self.assertRaises(ValueError):
            read_catalogue_prelock(p, m)

    def test_order_check(self):
        text = (HEADER + cat_row("2017-05-01T00:00:00Z", 1, 2, 10, 6.1, "a")
                + cat_row("2016-05-01T00:00:00Z", 1, 2, 10, 6.1, "b"))
        p, _ = self.write(text)
        with self.assertRaises(ValueError):
            read_catalogue_prelock(p)

    def test_events_from_rows(self):
        text = (HEADER + cat_row("2017-05-01T00:00:00Z", 1, 190, 10, 6.1, "a")
                + cat_row("2017-06-01T00:00:00Z", 1, 2, 10, 6.1, "x", typ="quarry blast"))
        p, _ = self.write(text)
        ev = lp.events_from_rows(read_catalogue_prelock(p))
        self.assertEqual(len(ev), 1)
        self.assertAlmostEqual(ev[0].lon, -170.0)


class InputsTest(unittest.TestCase):
    def test_equipment_steps_prelock(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "steps.txt")
        with open(p, "w") as f:
            f.write("AAAA  10JAN05  1  Antenna_Type_Changed\n"
                    "AAAA  12JAN05  2  2.0  10.0  6.1  us123\n"
                    "AAAA  20JAN05  1  Antenna_Type_Changed\n"
                    "BBBB  18DEC31  1  Receiver\n")
        st = lp.read_equipment_steps_prelock(p)
        self.assertEqual(list(st["AAAA"]), [lp.date_to_mjd(__import__("datetime").date(2010, 1, 5))])
        self.assertEqual(len(st["BBBB"]), 1)

    def test_station_table_refuses_locked_dates(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "q.csv")
        with open(p, "w") as f:
            f.write("station,lat,lon,pre_first,pre_last,pre_days\n"
                    "AAAA,10,-229.15,2005-01-01,2018-12-31,4000\n"
                    "CCCC,10,20,,,0\n")
        t = lp.read_station_table(p)
        self.assertEqual(list(t.names), ["AAAA"])
        self.assertAlmostEqual(t.lon[0], 130.85)
        with open(p, "a") as f:
            f.write("BBBB,10,20,2005-01-01,2019-01-01,4000\n")
        with self.assertRaises(ValueError):
            lp.read_station_table(p)


class TimeFunctionTest(unittest.TestCase):
    def test_exp_accel(self):
        f = ExpAccel(duration=30.0, tau=6.0)
        self.assertEqual(f(-1.0), 0.0)
        self.assertAlmostEqual(float(f(30.0)), 1.0)
        self.assertAlmostEqual(float(f(100.0)), 1.0)
        t = np.linspace(0, 30, 50)
        self.assertTrue(np.all(np.diff(f(t)) > 0))
        self.assertLess(float(f(15.0)), float(Ramp(30.0)(15.0)))
        slow = ExpAccel(duration=30.0, tau=1e5)
        np.testing.assert_allclose(slow(t), Ramp(30.0)(t), atol=1e-3)


def synthetic_series(rng, mjd, noise=(1.0, 1.0, 3.0), offset=(0.0, 0.0, 0.0)):
    t = mjd / 365.25
    base = np.column_stack([2.0 + 5.0 * t + 1.5 * np.sin(2 * np.pi * t),
                            -1.0 - 3.0 * t + 0.7 * np.cos(4 * np.pi * t),
                            0.5 * t + 4.0 * np.cos(2 * np.pi * t)])
    return base + rng.normal(size=(len(mjd), 3)) * np.array(noise) + np.array(offset)


class WindowMeasureTest(unittest.TestCase):
    def test_recovers_block_offset_and_rejects_outlier(self):
        rng = np.random.default_rng(1)
        mjd = np.arange(52000, 54000)
        pos = synthetic_series(rng, mjd, noise=(0.01, 0.01, 0.01))
        t_end, w, c, b = 53900, 30, 730, 4
        pos[mjd >= t_end - b] += np.array([3.0, -2.0, 5.0])
        pos[mjd == t_end - 400] += np.array([500.0, 0, 0])   # outlier in the reference span
        d = lp.window_measure(mjd, pos, t_end, w, c, b)
        np.testing.assert_allclose(d, [3.0, -2.0, 5.0], atol=0.05)

    def test_never_uses_day_t_end_or_later(self):
        rng = np.random.default_rng(2)
        mjd = np.arange(52000, 54000)
        pos = synthetic_series(rng, mjd, noise=(0.01, 0.01, 0.01))
        a = lp.window_measure(mjd, pos, 53900, 30, 730, 4)
        pos2 = pos.copy()
        pos2[mjd >= 53900] += 1000.0
        b = lp.window_measure(mjd, pos2, 53900, 30, 730, 4)
        np.testing.assert_array_equal(a, b)

    def test_coverage_and_steps(self):
        rng = np.random.default_rng(3)
        mjd = np.arange(52000, 54000)
        pos = synthetic_series(rng, mjd)
        self.assertIsNotNone(lp.window_measure(mjd, pos, 53900, 30, 730, 4))
        self.assertIsNone(lp.window_measure(mjd, pos, 53900, 30, 730, 4, steps=np.array([53500])))
        self.assertIsNotNone(lp.window_measure(mjd, pos, 53900, 30, 730, 4, steps=np.array([53950])))
        keep = (mjd < 53870 - 730) | (mjd >= 53870 - 300)   # first half of the reference span empty
        self.assertIsNone(lp.window_measure(mjd[keep], pos[keep], 53900, 30, 730, 4))
        keep = mjd < 53897   # block [53896, 53900) has one day
        self.assertIsNone(lp.window_measure(mjd[keep], pos[keep], 53900, 30, 730, 4))


class SourceTest(unittest.TestCase):
    def setUp(self):
        self.s = lp.PowerSettings()
        self.ev = lp.Event("e1", 55000.3, 35.0, 140.0, 20.0, 7.0)
        self.lat = np.array([35.3, 34.8, 35.0, 36.5])
        self.lon = np.array([140.2, 139.7, 141.0, 140.0])

    def test_linear_in_phi_and_template_exact(self):
        mech = lp.proxy_mechanism("e1", 1)
        g = lp.template_mm(self.ev, mech, self.lat, self.lon, self.s)
        for phi in (1e-4, 3e-3, 0.5):
            u = lp.patch_displacement_mm(self.ev, mech, phi, self.lat, self.lon, self.s)
            np.testing.assert_allclose(u, phi * g, rtol=1e-10, atol=1e-14)
        self.assertGreater(np.max(np.abs(g)), 0)

    def test_patch_moment_and_depth(self):
        mech = (30.0, 25.0, 90.0, "thrust")
        ev = lp.Event("e2", 55000.0, 0.0, 0.0, 0.0, 6.5)
        src = lp.preslip_patch(ev, mech, 1e-2 * ev.moment, self.s)
        self.assertAlmostEqual(src.moment / (1e-2 * ev.moment), 1.0, places=6)
        top = src.depth - 0.5 * src.width * np.sin(np.radians(src.dip))
        self.assertGreaterEqual(top, self.s.min_top_depth_m - 1e-6)

    def test_proxy_mechanism_seeded(self):
        self.assertEqual(lp.proxy_mechanism("x", 5), lp.proxy_mechanism("x", 5))
        classes = {lp.proxy_mechanism("ev%d" % i, 5)[3] for i in range(200)}
        self.assertEqual(classes, {"thrust", "strike-slip", "normal"})


class EstimateAndStackTest(unittest.TestCase):
    def test_event_estimate(self):
        rng = np.random.default_rng(4)
        g = rng.normal(size=(10, 3))
        sigma = np.ones((10, 3))
        r = (0.7 * g)[:, :, None] * np.ones((1, 1, 2))
        r[0, 0, 1] = np.nan
        est = lp.event_estimate(r, g, sigma, None)
        np.testing.assert_allclose(est, [0.7, 0.7])
        r[1, 0, 0] = 1e6
        self.assertLess(abs(lp.event_estimate(r, g, sigma, 6.0)[0] - 0.7), 1.0)

    def test_cap_weights(self):
        w = np.array([100.0] + [1.0] * 19)
        p = lp.cap_weights(w, 0.1)
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertLessEqual(p.max(), 0.1 + 1e-12)
        np.testing.assert_allclose(p[1:], p[1])
        p = lp.cap_weights(np.array([5.0, 1.0, 1.0]), 0.1)
        np.testing.assert_allclose(p, 1 / 3)

    def test_detection_limit(self):
        lev = np.array([1e-3, 1e-2, 1e-1])
        self.assertAlmostEqual(lp.detection_limit(lev, [0.0, 0.4, 0.6], 0.5), 10 ** -1.5)
        self.assertTrue(np.isnan(lp.detection_limit(lev, [0.0, 0.1, 0.2], 0.5)))
        self.assertEqual(lp.detection_limit(lev, [0.9, 1, 1], 0.5), 1e-3)

    def test_power_curves_null_and_signal(self):
        rng = np.random.default_rng(5)
        s = lp.PowerSettings(phi_levels=(0.01, 1.0), shapes=("ramp",), n_draws=2000)
        labels = lp.column_labels(s)
        phs = []
        for k in range(30):
            null = rng.normal(size=20)
            phs.append(np.column_stack([null, null + 0.01, null + 1.0]))
        pc = lp.power_curves(phs, labels, s, rng)
        self.assertLess(pc["power"][0.01][1], 0.1)
        self.assertGreater(pc["power"][0.01][2], 0.99)
        self.assertAlmostEqual(pc["power"][0.01][0], 0.01, delta=0.01)
        np.testing.assert_allclose(pc["response"], [1.0, 1.0])


class ScreenTest(unittest.TestCase):
    def test_window_is_clean(self):
        s = lp.PowerSettings()
        scr = lp.Screen(t=np.array([55000.5]), mag=np.array([6.5]))
        w = 30
        # excluded: windows [t - 30, t) overlapping [55000.5 - 365, 55001.5)
        ends = np.array([55000, 55001, 55031, 55032, 54636, 54635, 53000, 56000])
        ok = lp.window_is_clean(ends, w, scr, s)
        self.assertEqual([bool(x) for x in ok], [False, False, False, True, False, True, True, True])
        scr.guard[:] = False
        self.assertTrue(np.all(lp.window_is_clean(ends, w, scr, s)))

    def test_control_candidates_rules(self):
        s = lp.PowerSettings()
        ev = lp.Event("e", 57000.4, 0.0, 0.0, 10.0, 6.8)
        scr = lp.Screen(t=np.array([ev.mjd, 53000.0]), mag=np.array([6.8, 7.2]))
        rng = np.random.default_rng(6)
        for w in (7, 365):
            c = lp.control_candidates(ev, w, scr, s, rng)
            span = w + s.ref_span(w)
            self.assertTrue(len(c) > 0)
            self.assertTrue(np.all(c <= lp.CONTROL_END_MAX))
            self.assertFalse(np.any((c > ev.day - 365) & (c - w < ev.mjd + 1)))
            self.assertFalse(np.any((c > 53000 - 365) & (c - w < 53000 + 1)))
            self.assertTrue(np.all(c - span >= 48000))
            doy = (c - ev.day) % 365.25
            self.assertTrue(np.all(np.minimum(doy, 365.25 - doy) <= s.doy_halfwidth + 11))

    def test_event_is_clean(self):
        s = lp.PowerSettings()
        ev = lp.Event("e", 57000.4, 0.0, 0.0, 10.0, 6.8)
        self.assertTrue(lp.event_is_clean(ev, 30, lp.Screen(np.array([ev.mjd]), np.array([6.8])), s))
        scr = lp.Screen(np.array([ev.mjd - 20, ev.mjd]), np.array([5.2, 6.8]))
        self.assertFalse(lp.event_is_clean(ev, 30, scr, s))
        scr = lp.Screen(np.array([ev.mjd - 100, ev.mjd]), np.array([5.2, 6.8]))
        self.assertTrue(lp.event_is_clean(ev, 30, scr, s))   # its post-seismic period ended before the window
        scr = lp.Screen(np.array([ev.mjd - 100, ev.mjd]), np.array([6.2, 6.8]))
        self.assertFalse(lp.event_is_clean(ev, 30, scr, s))
        far = lp.Screen(np.array([ev.mjd - 20, ev.mjd]), np.array([5.2, 6.8]),
                        lat=np.array([8.0, 0.0]), lon=np.array([0.0, 0.0]))
        self.assertTrue(lp.event_is_clean(ev, 30, far, s))
        scr = lp.Screen(np.array([ev.mjd + 1, ev.mjd]), np.array([6.0, 6.8]))
        self.assertTrue(lp.event_is_clean(ev, 30, scr, s))   # aftershocks do not matter

    def test_blocking_radius(self):
        s = lp.PowerSettings()
        r = lp.blocking_radius_km(np.array([5.0, 6.0, 7.0, 8.0]), s)
        np.testing.assert_allclose(r, [10.3, 57.8, 325, 1622], rtol=0.02)

    def test_station_blocks(self):
        s = lp.PowerSettings()
        scr = lp.Screen(t=np.array([55000.0, 56000.0]), mag=np.array([5.5, 7.0]),
                        lat=np.array([0.0, 3.2]), lon=np.array([0.0, 0.0]), guard=np.array([False, True]))
        # radii: M5.5 about 24 km, M7 about 325 km
        # A (0.1, 0): 11 km from the M5.5, 345 km from the M7
        # B (3.2, 2): 222 km from the M7;  C (0.3, 0): 33 km from the M5.5, 322 km from the M7
        b = scr.station_blocks(np.array([0.1, 3.2, 0.3]), np.array([0.0, 2.0, 0.0]), s)
        np.testing.assert_allclose(b[0][0], [55000.0])
        np.testing.assert_allclose(b[0][1], [55030.0])
        np.testing.assert_allclose(b[1][1], [56730.0])
        np.testing.assert_allclose(b[2][0], [56000.0])
        self.assertTrue(lp.span_hits(55010, 100, b[0]))
        self.assertTrue(lp.span_hits(55200, 180, b[0]))      # starts inside the post-seismic period
        self.assertFalse(lp.span_hits(55200, 170, b[0]))
        self.assertFalse(lp.span_hits(55000, 100, b[0]))     # ends before the earthquake day


class EndToEndTest(unittest.TestCase):
    """Synthetic stations around a synthetic event; the loader records requests."""

    def setUp(self):
        rng = np.random.default_rng(7)
        self.ev = lp.Event("syn", 57400.6, 35.0, 140.0, 15.0, 7.5)
        lat, lon, names = [], [], []
        for k in range(12):   # signal stations
            a = 2 * np.pi * k / 12
            lat.append(35.0 + 0.6 * np.sin(a))
            lon.append(140.0 + 0.7 * np.cos(a))
            names.append("S%03d" % k)
        for k in range(10):   # ring stations at ~500 km
            a = 2 * np.pi * k / 10
            lat.append(35.0 + 4.5 * np.sin(a))
            lon.append(140.0 + 5.5 * np.cos(a))
            names.append("R%03d" % k)
        n = len(names)
        self.table = lp.StationTable(np.array(names), np.array(lat), np.array(lon),
                                     np.full(n, 50000), np.full(n, LOCK_MJD - 1), np.full(n, 8000))
        mjd = np.arange(50000, LOCK_MJD)
        common = rng.normal(size=(len(mjd), 3)) * 2.0
        self.data = {}
        for nm in names:
            e = synthetic_series(rng, mjd) + common
            self.data[nm] = (mjd, e)
        self.requested = []

    def loader(self, name, daily_dir=None):
        self.requested.append(name)
        mjd, pos = self.data[name]
        arr = {"mjd": mjd, "east": pos[:, 0] / 1e3, "north": pos[:, 1] / 1e3, "up": pos[:, 2] / 1e3,
               "bad_sigma": np.zeros(len(mjd), bool)}
        return arr, {}

    def test_pipeline(self):
        s = lp.PowerSettings(windows=(30,), n_controls=12, min_controls=8,
                             phi_levels=(1e-3, 1e-2, 1e-1), shapes=("ramp", "exp"), clip_z=None)
        cache = lp.StationCache(loader=self.loader)
        scr = lp.Screen(np.array([self.ev.mjd]), np.array([self.ev.mag]))
        mech = (20.0, 25.0, 90.0, "thrust")
        rng = np.random.default_rng(8)
        res = lp.run_event_window(self.ev, mech, 30, self.table, {}, scr, cache, s, rng)
        self.assertIsNotNone(res)
        self.assertGreaterEqual(len(res["control_days"]), 8)
        self.assertTrue(np.all(res["control_days"] <= lp.CONTROL_END_MAX))
        span = 30 + s.ref_span(30)
        cd = res["control_days"]
        self.assertFalse(np.any((cd > self.ev.day - 365) & (cd - 30 < self.ev.mjd + 1)))
        ph = res["phi_hat"]
        labels = lp.column_labels(s)
        self.assertEqual(ph.shape[1], len(labels))
        # largest level: estimates close to the expected block response
        b = s.block_len(30)
        ramp_resp = Ramp(30.0)(30.0 - b + np.arange(b) + 0.5).mean()
        k_ramp = labels.index(("ramp", 0.1))
        k_exp = labels.index(("exp", 0.1))
        diff = ph[:, k_ramp] - ph[:, 0]
        self.assertAlmostEqual(float(np.median(diff)) / 0.1, ramp_resp, delta=0.05)
        self.assertGreater(float(np.median(ph[:, k_exp] - ph[:, 0])), 0.0)
        # injection response is linear where no clipping acts
        k1, k2 = labels.index(("ramp", 1e-3)), labels.index(("ramp", 1e-2))
        np.testing.assert_allclose(np.median(ph[:, k2] - ph[:, 0]),
                                   10 * np.median(ph[:, k1] - ph[:, 0]), rtol=0.15, atol=2e-4)
        self.assertTrue(set(self.requested) <= set(self.table.names))

    def test_cache_refuses_locked_epochs(self):
        def bad_loader(name, daily_dir=None):
            m = np.arange(LOCK_MJD - 2, LOCK_MJD + 1)
            z = np.zeros(3)
            return {"mjd": m, "east": z, "north": z, "up": z, "bad_sigma": np.zeros(3, bool)}, {}
        with self.assertRaises(RuntimeError):
            lp.StationCache(loader=bad_loader).get("X")


if __name__ == "__main__":
    unittest.main()
