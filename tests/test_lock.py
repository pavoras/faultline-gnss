"""Tests for the data lock (faultline.lock), pre-registration rule 1."""
import datetime as dt
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline.io_ngl import Tenv3Series, date_to_mjd, save_station  # noqa: E402
from faultline.lock import (LOCK_DATETIME, LOCK_MJD, LockViolation, check_range,  # noqa: E402
                            load_station_prelock)


def synthetic_station(directory, first_mjd, last_mjd, name="SYN1"):
    s = Tenv3Series()
    s.station = name
    s.mjd = np.arange(first_mjd, last_mjd + 1, dtype=np.int32)
    n = len(s.mjd)
    s.east = np.arange(n, dtype=np.float64) * 1e-4
    s.north = np.zeros(n)
    s.up = np.zeros(n)
    for f in ("sig_e", "sig_n", "sig_u", "corr_en", "corr_eu", "corr_nu", "ant_height"):
        setattr(s, f, np.zeros(n, dtype=np.float32))
    s.bad_sigma = np.zeros(n, dtype=bool)
    s.lat, s.lon, s.height = 10.0, 20.0, 30.0
    s.ref_e = s.ref_n = s.ref_u = (0, 0.0)
    s.n_lines, s.n_malformed, s.n_duplicate, s.n_duplicate_differ = n, 0, 0, 0
    save_station(os.path.join(directory, name + ".npz"), s, "f" * 64)


class TestLockConstant(unittest.TestCase):
    def test_constant(self):
        self.assertEqual(LOCK_DATETIME, dt.datetime(2019, 1, 1, tzinfo=dt.timezone.utc))
        self.assertEqual(LOCK_MJD, date_to_mjd(dt.date(2019, 1, 1)))
        self.assertEqual(LOCK_MJD, 58484)


class TestLoader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        # data from 2018-06-01 to 2020-06-01, straddling the lock
        synthetic_station(self.tmp.name, date_to_mjd(dt.date(2018, 6, 1)), date_to_mjd(dt.date(2020, 6, 1)))

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_returns_only_prelock(self):
        arrays, meta = load_station_prelock("SYN1", daily_dir=self.tmp.name)
        self.assertTrue(len(arrays["mjd"]) > 0)
        self.assertLess(int(arrays["mjd"].max()), LOCK_MJD)
        self.assertEqual(int(arrays["mjd"].max()), date_to_mjd(dt.date(2018, 12, 31)))
        for name in Tenv3Series.ARRAY_FIELDS:
            self.assertEqual(len(arrays[name]), len(arrays["mjd"]))
        self.assertNotIn("n_lines", meta)

    def test_end_after_lock_raises(self):
        for end in (LOCK_MJD + 1, dt.date(2019, 1, 2), dt.datetime(2019, 1, 1, 0, 0, 1),
                    dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)):
            with self.assertRaises(LockViolation):
                load_station_prelock("SYN1", end=end, daily_dir=self.tmp.name)

    def test_start_on_or_after_lock_raises(self):
        for start in (LOCK_MJD, dt.date(2019, 1, 1), dt.date(2019, 6, 1)):
            with self.assertRaises(LockViolation):
                load_station_prelock("SYN1", start=start, daily_dir=self.tmp.name)

    def test_end_exactly_lock_allowed(self):
        arrays, _ = load_station_prelock("SYN1", end=dt.date(2019, 1, 1), daily_dir=self.tmp.name)
        self.assertEqual(int(arrays["mjd"].max()), LOCK_MJD - 1)
        arrays, _ = load_station_prelock("SYN1", end=LOCK_DATETIME, daily_dir=self.tmp.name)
        self.assertEqual(int(arrays["mjd"].max()), LOCK_MJD - 1)

    def test_subrange(self):
        a, _ = load_station_prelock("SYN1", start=dt.date(2018, 7, 1), end=dt.date(2018, 7, 11),
                                    daily_dir=self.tmp.name)
        self.assertEqual(len(a["mjd"]), 10)
        self.assertEqual(int(a["mjd"][0]), date_to_mjd(dt.date(2018, 7, 1)))

    def test_datetime_mid_day_rounds_up(self):
        self.assertEqual(check_range(end=dt.datetime(2018, 12, 31, 12))[1], LOCK_MJD)
        with self.assertRaises(LockViolation):
            check_range(end=dt.datetime(2019, 1, 1, 12))

    def test_bad_type(self):
        with self.assertRaises(TypeError):
            check_range(end="2018-01-01")

    def test_bool_rejected(self):
        for kw in (dict(start=True), dict(end=False), dict(end=np.bool_(True))):
            with self.assertRaises(TypeError):
                check_range(**kw)
            with self.assertRaises(TypeError):
                load_station_prelock("SYN1", daily_dir=self.tmp.name, **kw)


if __name__ == "__main__":
    unittest.main()
