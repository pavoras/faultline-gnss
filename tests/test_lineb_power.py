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
from faultline.lock import LOCK_MJD, read_catalogue_prelock, read_gcmt_prelock  # noqa: E402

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



def ndk_block(date, time_, lat, lon, depth, name, expo, m0, p1, p2):
    l1 = "PDE  %s %s %6.2f %7.2f %5.1f 6.0 0.0 SOMEWHERE               \n" % (date, time_, lat, lon, depth)
    l2 = "%-16s B: 10   20  50 S: 10   20  50 M:  0    0   0 CMT: 1 TRIHD:  1.0\n" % name
    l3 = "CENTROID:      0.0 0.1  %6.2f 0.01 %7.2f 0.01  %5.1f  0.5 FREE S-20000101000000\n" % (lat, lon, depth)
    l4 = "%2d  1.000 0.010 -1.000 0.010  0.000 0.010  0.100 0.010  0.000 0.010  0.000 0.010\n" % expo
    l5 = ("V10   1.000 10 100   0.000  0  10  -1.000 80 280   %6.3f %3d %2d %4d %3d %2d %4d\n"
          % (m0, p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]))
    return l1 + l2 + l3 + l4 + l5


class GcmtTest(unittest.TestCase):
    def write(self, text):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "x.ndk")
        with open(p, "w", encoding="ascii") as f:
            f.write(text)
        return p

    def test_stops_at_lock(self):
        text = (ndk_block("2018/03/01", "10:00:00.0", 35.0, 140.0, 20.0, "C201803011000A", 26, 1.26,
                          (200, 20, 90), (20, 70, 90))
                + ndk_block("2018/12/31", "23:59:59.9", -20.0, -70.0, 30.0, "C201812312359A", 25, 3.98,
                            (10, 80, 0), (100, 90, 170))
                + ndk_block("2019/01/01", "00:00:00.0", 0.0, 0.0, 10.0, "HELD", 27, 1.0, (0, 0, 0), (0, 0, 0))
                + "garbage that would break the parser\n")
        rows = read_gcmt_prelock(self.write(text))
        self.assertEqual([r["id"] for r in rows], ["C201803011000A", "C201812312359A"])
        self.assertTrue(all(r["mjd"] < LOCK_MJD for r in rows))
        self.assertAlmostEqual(rows[0]["mw"], (np.log10(1.26e26 * 1e-7) - 9.1) / 1.5, places=6)
        self.assertEqual(rows[0]["plane1"], (200.0, 20.0, 90.0))
        self.assertEqual(rows[1]["plane2"], (100.0, 90.0, 170.0))

    def test_order_check(self):
        text = (ndk_block("2018/03/01", "10:00:00.0", 35.0, 140.0, 20.0, "A", 26, 1.0, (0, 20, 90), (0, 70, 90))
                + ndk_block("2017/03/01", "10:00:00.0", 35.0, 140.0, 20.0, "B", 26, 1.0, (0, 20, 90), (0, 70, 90)))
        with self.assertRaises(ValueError):
            read_gcmt_prelock(self.write(text))

    def test_match_and_planes(self):
        s = lp.PowerSettings()
        ev = lp.Event("e", 57000.5, 35.0, 140.0, 20.0, 7.0)
        g_ok = {"id": "ok", "mjd": 57000.5 + 10 / 86400, "lat": 35.2, "lon": 140.1, "mw": 7.1,
                "plane1": (20.0, 70.0, 90.0), "plane2": (200.0, 20.0, 90.0)}
        g_far = dict(g_ok, id="far", lat=40.0, mjd=57000.5)
        g_late = dict(g_ok, id="late", mjd=57000.5 + 120 / 86400)
        self.assertEqual(lp.match_gcmt([ev], [g_far, g_ok, g_late], s)["e"]["id"], "ok")
        self.assertEqual(lp.match_gcmt([ev], [g_far, g_late], s), {})
        base, other = lp.base_plane(g_ok["plane1"], g_ok["plane2"])
        self.assertEqual(base, (200.0, 20.0, 90.0))
        self.assertEqual(lp.base_plane((10, 80, 5), (100, 85, 170))[0], (10, 80, 5))
        self.assertEqual(lp.mechanism_class(-90), "normal")
        self.assertEqual(lp.mechanism_class(170), "strike-slip")

    def test_mismatch_truth(self):
        s = lp.PowerSettings()
        ev = lp.Event("e", 57000.5, 35.0, 140.0, 20.0, 7.0)
        t1 = lp.mismatch_truth(ev, (200.0, 20.0, 90.0), (20.0, 70.0, 90.0), s, 3)
        t2 = lp.mismatch_truth(ev, (200.0, 20.0, 90.0), (20.0, 70.0, 90.0), s, 3)
        self.assertEqual(t1[0].lat, t2[0].lat)
        self.assertAlmostEqual(float(lp.great_circle_km(ev.lat, ev.lon, t1[0].lat, t1[0].lon)), 30.0, places=3)
        self.assertAlmostEqual(abs(t1[0].depth_km - 20.0), 10.0)
        self.assertLessEqual(abs(t1[1][1] - 70.0), 10.0)
        self.assertEqual(t1[2], 2.0)


class DeclusterTest(unittest.TestCase):
    def test_gk74(self):
        evs = [lp.Event("main", 55000.0, 35.0, 140.0, 20.0, 7.0),
               lp.Event("after", 55010.0, 35.3, 140.0, 20.0, 6.1),      # 33 km, 10 d after
               lp.Event("fore", 54998.0, 35.1, 140.1, 20.0, 6.2),       # 2 d before
               lp.Event("far", 55005.0, 40.0, 140.0, 20.0, 6.5),        # 556 km
               lp.Event("later", 57000.0, 35.0, 140.0, 20.0, 6.0)]      # 2000 d later
        self.assertEqual(lp.decluster_gk74(evs), {"after", "fore"})
        d, t = lp.gk74_windows(np.array([6.0, 7.0]))
        np.testing.assert_allclose(d, [53.2, 70.8], rtol=0.01)
        np.testing.assert_allclose(t, [499, 918], rtol=0.01)

    def test_foreshock_stats(self):
        s = lp.PowerSettings()
        ev = lp.Event("e", 57000.4, 0.0, 0.0, 10.0, 7.0)
        scr = lp.Screen(np.array([56990.0, 56950.0, 56995.0, ev.mjd]), np.array([5.0, 6.0, 5.5, 7.0]),
                        lat=np.array([0.5, 0.0, 3.0, 0.0]), lon=np.zeros(4))
        n, f = lp.foreshock_stats(ev, 30, scr, s)
        self.assertEqual(n, 1)                      # the M 5 at 56 km; M 6 too early, M 5.5 too far
        self.assertAlmostEqual(f, 10 ** (1.5 * (5.0 - 7.0)), places=8)


class RankStackTest(unittest.TestCase):
    def test_station_factors(self):
        info = np.array([10.0, 1.0, 1.0, 1.0])
        a = lp.station_factors(info, 0.5)
        share = a * info / np.sum(a * info)
        self.assertAlmostEqual(share[0], 0.5)
        np.testing.assert_allclose(share[1:], 0.5 / 3)
        self.assertAlmostEqual(lp.effective_information(info, np.ones(4)), 13.0)
        self.assertLess(lp.effective_information(info, a), 13.0)
        g = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        r = (0.3 * g)[:, :, None]
        self.assertAlmostEqual(float(lp.event_estimate(r, g, np.ones((2, 3)), None, np.array([3.0, 0.5]))[0]), 0.3)

    def test_loo_rank_z(self):
        from scipy.stats import norm
        ph = np.column_stack([np.arange(10.0), np.arange(10.0) + 100.0])
        z = lp.loo_rank_z(ph)
        np.testing.assert_allclose(np.sort(z[:, 0]), norm.ppf((np.arange(10) + 0.5) / 10))
        np.testing.assert_allclose(z[:, 1], norm.ppf(9.5 / 10))

    def test_rank_power_and_loco(self):
        rng = np.random.default_rng(11)
        s = lp.PowerSettings(n_draws=4000, n_null=100000, loco_reps=20000)
        zm = []
        for k in range(40):
            null = rng.standard_t(3, size=15)
            zm.append(lp.loo_rank_z(np.column_stack([null, null + 0.05, null + 20.0])))
        sh = lp.stouffer_shares(rng.uniform(1, 100, size=40), 0.1)
        self.assertLessEqual(sh.max(), 0.1 + 1e-12)
        self.assertGreater(lp.n_eff(sh), 10)
        pw = lp.rank_power(zm, sh, s, rng)
        self.assertAlmostEqual(pw["power"][0.05][0], 0.05, delta=0.015)
        self.assertGreater(pw["power"][0.01][2], 0.99)
        loco = lp.loco_rank(zm, sh, s, rng)
        self.assertAlmostEqual(loco["rate"][0.01], 0.01, delta=0.004)
        self.assertAlmostEqual(loco["rate"][0.05], 0.05, delta=0.01)
        self.assertLessEqual(loco["attained"][0.05], 0.05 + 1e-9)
        old = lp.loco_weighted_mean([np.column_stack([rng.normal(size=12)]) for _ in range(20)], s, rng,
                                    n_rep=200, n_boot=500)
        self.assertTrue(0.0 <= old[0.01] <= 1.0)
        days = [np.arange(15) * 365 + 50000 for _ in range(40)]
        nc = lp.nearest_control_check(zm, days, [57000] * 40, sh, s, rng)
        self.assertTrue(0.0 <= nc["p_value"] <= 1.0)


class RealWindowMaskTest(unittest.TestCase):
    def test_mask(self):
        s = lp.PowerSettings()
        ev = lp.Event("e", 57000.4, 0.0, 0.0, 10.0, 6.5)
        n = 3
        tab = lp.StationTable(np.array(["A", "B", "C"]), np.array([0.3, 0.6, 0.9]), np.zeros(n),
                              np.full(n, 50000), np.full(n, 58000), np.full(n, 8000))
        # an M 5.5 at station A, 100 d before the event (blocking radius about 24 km)
        scr = lp.Screen(np.array([56900.0, ev.mjd]), np.array([5.5, 6.5]),
                        lat=np.array([0.3, 0.0]), lon=np.array([0.0, 0.0]))
        steps = {"B": np.array([56990])}
        ok = lp.real_window_mask(ev, 30, np.arange(3), tab, steps, scr, s)
        self.assertEqual([bool(x) for x in ok], [False, False, True])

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
        s = lp.PowerSettings(windows=(30,), n_controls=12, min_controls=8, n_noise=8, min_noise=6,
                             phi_levels=(1e-3, 1e-2, 1e-1), shapes=("ramp", "exp"), clip_z=None)
        cache = lp.StationCache(loader=self.loader)
        # the event, and an M 6.2 next to station S000 in 2010 (its guard year must drop S000)
        t_g = 55400.3
        scr = lp.Screen(np.array([t_g, self.ev.mjd]), np.array([6.2, self.ev.mag]),
                        lat=np.array([self.table.lat[0] + 0.05, self.ev.lat]),
                        lon=np.array([self.table.lon[0], self.ev.lon]), guard=np.array([False, True]))
        mech = (20.0, 25.0, 90.0, "thrust")
        truth = lp.mismatch_truth(self.ev, mech[:3], (200.0, 65.0, 90.0), s, 1)
        rng = np.random.default_rng(8)
        diag = {}
        res = lp.run_event_window(self.ev, mech, 30, self.table, {}, scr, cache, s, rng, diag, truth=truth)
        self.assertIsNotNone(res, diag)
        cd = res["control_days"]
        nd = res["noise_days"]
        self.assertGreaterEqual(len(cd), 8)
        self.assertGreaterEqual(len(nd), 6)
        self.assertTrue(np.all(np.concatenate([cd, nd]) <= lp.CONTROL_END_MAX))
        for days in (cd, nd):
            self.assertFalse(np.any((days > self.ev.day - 365) & (days - 30 < self.ev.mjd + 1)))
        # test controls pairwise at least a year apart; noise windows off the test windows
        dd = np.abs(cd[:, None] - cd[None, :]) + 10 ** 6 * np.eye(len(cd))
        self.assertGreaterEqual(dd.min(), s.min_separation_days)
        self.assertGreaterEqual(np.abs(nd[:, None] - cd[None, :]).min(), 30 + s.block_len(30))
        # station S000 never measured in a window within the year before the M 6.2
        allw = np.concatenate([cd, nd])
        if np.any((allw > t_g - 365) & (allw - 30 < t_g + 1)):
            self.assertGreater(diag.get("station_guard_pre_earthquake", 0), 0)
        ph = res["phi_hat"]
        labels = lp.column_labels(s, mismatch=True)
        self.assertEqual(ph.shape[1], len(labels))
        b = s.block_len(30)
        ramp_resp = Ramp(30.0)(30.0 - b + np.arange(b) + 0.5).mean()
        k_ramp = labels.index(("ramp", 0.1, "base"))
        k_exp = labels.index(("exp", 0.1, "base"))
        diff = ph[:, k_ramp] - ph[:, 0]
        self.assertAlmostEqual(float(np.median(diff)) / 0.1, ramp_resp, delta=0.05)
        self.assertGreater(float(np.median(ph[:, k_exp] - ph[:, 0])), 0.0)
        k1, k2 = labels.index(("ramp", 1e-3, "base")), labels.index(("ramp", 1e-2, "base"))
        np.testing.assert_allclose(np.median(ph[:, k2] - ph[:, 0]),
                                   10 * np.median(ph[:, k1] - ph[:, 0]), rtol=0.15, atol=2e-4)
        # mismatch columns respond, but differently from the base template
        k_mm = labels.index(("ramp", 0.1, "mm"))
        r_mm = float(np.median(ph[:, k_mm] - ph[:, 0])) / 0.1
        self.assertTrue(np.isfinite(r_mm))
        self.assertNotAlmostEqual(r_mm, float(np.median(diff)) / 0.1, places=3)
        # station cap holds
        self.assertLessEqual(res["station_share"].max(), s.station_cap + 1e-9)
        self.assertTrue(set(self.requested) <= set(self.table.names))

    def test_station_guard_drops_station(self):
        s = lp.PowerSettings()
        scr = lp.Screen(np.array([55400.3]), np.array([6.2]), lat=np.array([35.0]), lon=np.array([140.0]),
                        guard=np.array([False]))
        g_near = scr.station_guards(np.array([35.5]), np.array([140.0]), s)[0]   # 56 km
        g_far = scr.station_guards(np.array([38.0]), np.array([140.0]), s)[0]    # 333 km
        self.assertTrue(lp.span_hits(55300, 30, g_near))        # ends 100 d before it
        self.assertTrue(lp.span_hits(55420, 30, g_near))        # contains its day
        self.assertFalse(lp.span_hits(55432, 30, g_near))       # starts after its day
        self.assertFalse(lp.span_hits(55035, 30, g_near))       # ends > 365 d before it
        self.assertFalse(lp.span_hits(55300, 30, g_far))
        s.station_guard = True
        small = lp.Screen(np.array([55400.3]), np.array([5.9]), lat=np.array([35.0]), lon=np.array([140.0]))
        self.assertFalse(lp.span_hits(55300, 30, small.station_guards(np.array([35.5]), np.array([140.0]), s)[0]))

    def test_cache_refuses_locked_epochs(self):
        def bad_loader(name, daily_dir=None):
            m = np.arange(LOCK_MJD - 2, LOCK_MJD + 1)
            z = np.zeros(3)
            return {"mjd": m, "east": z, "north": z, "up": z, "bad_sigma": np.zeros(3, bool)}, {}
        with self.assertRaises(RuntimeError):
            lp.StationCache(loader=bad_loader).get("X")


if __name__ == "__main__":
    unittest.main()
