"""Tests of scripts/T025_cd_diagnostic.py (site counting and the G1d subset rule) on synthetic inputs."""
import importlib
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.normpath(os.path.join(HERE, "..")), "scripts"))
D = importlib.import_module("T025_cd_diagnostic")


class TestCounts(unittest.TestCase):
    def test_sites(self):
        st_vec = {"A": (1, 0), "B": (1, 0), "C": (1, 0), "D": None, "E": (0, 1), "F": (0, 1), "G": (2, 2)}
        site_of = {"A": 0, "B": 0, "C": 1, "D": 2, "E": 3, "F": 3, "G": 4}
        overlay = {"A": [1, 1, 1], "C": [1, 1, 1], "D": [1, 1, 1], "G": [1, 1, 1]}
        # site 0 partly (A yes, B no), 1 full, 2 no estimate, 3 none, 4 full
        self.assertEqual(D.site_overlay_counts(st_vec, site_of, overlay), (4, 2, 1, 1))

    def test_station_without_site_ignored(self):
        self.assertEqual(D.site_overlay_counts({"X": (1, 1)}, {}, {"X": [1, 1, 1]}), (0, 0, 0, 0))

    def test_subset(self):
        self.assertTrue(D.in_cd_subset({"failed": True}))
        self.assertTrue(D.in_cd_subset({"selected": True, "t023_outcome": "not_localised"}))
        self.assertFalse(D.in_cd_subset({"selected": True, "t023_outcome": "explained_weak"}))
        self.assertFalse(D.in_cd_subset({"selected": False, "t023_outcome": "not_localised"}))
        self.assertFalse(D.in_cd_subset({"selected": True, "t023_outcome": None}))


if __name__ == "__main__":
    unittest.main()
