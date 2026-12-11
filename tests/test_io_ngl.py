"""Tests for faultline.io_ngl (run: py -m unittest discover -s tests)."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline.io_ngl import (date_to_mjd, load_station_file, mjd_to_date, parse_tenv3,  # noqa: E402
                              save_station, yymmmdd_to_mjd)
import datetime as dt  # noqa: E402

HEADER = ("site YYMMMDD yyyy.yyyy __MJD week d reflon _e0(m) __east(m) ____n0(m) _north(m) u0(m) "
          "____up(m) _ant(m) sig_e(m) sig_n(m) sig_u(m) __corr_en __corr_eu __corr_nu "
          "_latitude(deg) _longitude(deg) __height(m)\n")


def line(date, mjd, e0, e, n0, n, u0, u, sta="TEST", lat=48.0, lon=-123.0, h=30.0):
    return ("%s %s 1993.0048 %d  677 6 -123.5 %d %.6f %d %.6f %d %.6f 0.1260 0.000984 0.001417 "
            "0.004447 0.075750 0.086092 -0.053934 %.10f %.10f %.5f\n"
            % (sta, date, mjd, e0, e, n0, n, u0, u, lat, lon, h))


class TestDates(unittest.TestCase):
    def test_known_mjd(self):
        self.assertEqual(yymmmdd_to_mjd("93JAN02"), 48989)  # ALBH first line
        self.assertEqual(date_to_mjd(dt.date(2019, 1, 1)), 58484)
        self.assertEqual(mjd_to_date(51544), dt.date(2000, 1, 1))
        self.assertEqual(yymmmdd_to_mjd("26NOV14"), date_to_mjd(dt.date(2026, 11, 14)))


class TestParse(unittest.TestCase):
    def test_basic_and_relative(self):
        lines = [HEADER,
                 line("93JAN02", 48989, 928, 0.042032, 5361769, 0.065748, 31, 0.739175),
                 line("93JAN03", 48990, 928, 0.042871, 5361769, 0.064616, 31, 0.738617)]
        s = parse_tenv3(lines)
        self.assertEqual(s.station, "TEST")
        self.assertEqual(len(s), 2)
        self.assertEqual(s.mjd.tolist(), [48989, 48990])
        self.assertEqual(s.east[0], 0.0)
        self.assertAlmostEqual(s.east[1], 0.000839, places=9)
        self.assertAlmostEqual(s.north[1], -0.001132, places=9)
        self.assertAlmostEqual(s.up[1], -0.000558, places=9)
        self.assertEqual(s.ref_n, (5361769, 0.065748))
        self.assertAlmostEqual(float(s.sig_u[0]), 0.004447, places=6)
        self.assertAlmostEqual(float(s.ant_height[0]), 0.126, places=6)
        self.assertEqual(s.n_malformed, 0)

    def test_integer_reinitialisation(self):
        # the same position written with a different integer part must give the same value
        lines = [HEADER,
                 line("93JAN02", 48989, 928, 0.5, 10, 0.0, 31, 0.0),
                 line("93JAN03", 48990, 927, 1.5004, 10, 0.0, 31, 0.0)]
        s = parse_tenv3(lines)
        self.assertAlmostEqual(s.east[1], 0.0004, places=9)

    def test_malformed_lines_counted(self):
        lines = [HEADER,
                 line("93JAN02", 48989, 928, 0.04, 5, 0.06, 31, 0.73),
                 "TEST 93JAN03 garbage\n",                                     # too few columns
                 line("93JAN04", 48991, 928, 0.04, 5, 0.06, 31, 0.73).replace("0.004447", "abc"),
                 line("93JAN05", 48999, 928, 0.04, 5, 0.06, 31, 0.73),         # date/MJD mismatch
                 line("93JAN06", 48993, 928, 0.04, 5, 0.06, 31, 0.73, sta="OTHR"),
                 line("93JAN07", 48994, 928, float("nan"), 5, 0.06, 31, 0.73),
                 "\n",
                 line("93JAN08", 48995, 928, 0.05, 5, 0.06, 31, 0.73)]
        s = parse_tenv3(lines, station="TEST")
        self.assertEqual(len(s), 2)
        self.assertEqual(s.n_malformed, 5)
        self.assertEqual([r for _, r in s.malformed][:2], ["columns=3", "parse: could not convert string to float: 'abc'"])
        self.assertEqual(s.mjd.tolist(), [48989, 48995])

    def test_duplicates_and_order(self):
        lines = [HEADER,
                 line("93JAN03", 48990, 928, 0.02, 5, 0.0, 31, 0.0),
                 line("93JAN02", 48989, 928, 0.01, 5, 0.0, 31, 0.0),
                 line("93JAN03", 48990, 928, 0.09, 5, 0.0, 31, 0.0)]
        s = parse_tenv3(lines)
        self.assertEqual(s.mjd.tolist(), [48989, 48990])
        self.assertEqual(s.n_duplicate, 1)
        self.assertEqual(s.n_duplicate_differ, 1)
        self.assertAlmostEqual(s.east[1], 0.01, places=9)  # first occurrence kept

    def test_identical_duplicate_not_counted_as_differing(self):
        lines = [HEADER,
                 line("93JAN02", 48989, 928, 0.01, 5, 0.0, 31, 0.0),
                 line("93JAN02", 48989, 927, 1.01, 5, 0.0, 31, 0.0),  # same position, other split
                 line("93JAN03", 48990, 928, 0.02, 5, 0.0, 31, 0.0)]
        s = parse_tenv3(lines)
        self.assertEqual((s.n_duplicate, s.n_duplicate_differ), (1, 0))

    def test_bad_sigma_flag_keeps_day(self):
        lines = [HEADER,
                 line("93JAN02", 48989, 928, 0.01, 5, 0.0, 31, 0.0),
                 line("93JAN03", 48990, 978, 0.01, 5, 0.0, 31, 0.0).replace("0.004447", "9.99999")]
        s = parse_tenv3(lines)
        self.assertEqual(len(s), 2)
        self.assertEqual(s.bad_sigma.tolist(), [False, True])

    def test_header_with_bom(self):
        lines = ["﻿" + HEADER, line("93JAN02", 48989, 928, 0.01, 5, 0.0, 31, 0.0)]
        s = parse_tenv3(lines)
        self.assertEqual((len(s), s.n_malformed), (1, 0))

    def test_empty(self):
        s = parse_tenv3([HEADER, "junk\n"], station="TEST")
        self.assertEqual(len(s), 0)
        self.assertEqual(s.n_malformed, 1)

    def test_save_load_roundtrip(self):
        lines = [HEADER,
                 line("93JAN02", 48989, 928, 0.042032, 5361769, 0.065748, 31, 0.739175),
                 line("93JAN03", 48990, 928, 0.042871, 5361769, 0.064616, 31, 0.738617)]
        s = parse_tenv3(lines)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "TEST.npz")
            save_station(p, s, "0" * 64, "x.tenv3")
            arrays, meta = load_station_file(p)
        np.testing.assert_array_equal(arrays["east"], s.east)
        np.testing.assert_array_equal(arrays["mjd"], s.mjd)
        np.testing.assert_array_equal(arrays["bad_sigma"], s.bad_sigma)
        self.assertEqual(meta["n_duplicate_differ"], 0)
        self.assertEqual(meta["station"], "TEST")
        self.assertEqual(meta["source_sha256"], "0" * 64)
        self.assertEqual(meta["ref_n"], [5361769, 0.065748])


if __name__ == "__main__":
    unittest.main()
