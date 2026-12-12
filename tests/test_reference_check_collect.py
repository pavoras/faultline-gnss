"""Tests for scripts/lineA_reference_check_collect.py (rule of design section 3)."""
import math
import os
import sys
import unittest

SCRIPTS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
from lineA_reference_check_collect import collect  # noqa: E402


def row(lag, stat, ratio, pc="99.9"):
    return {"lag": str(lag), "neighbourhood": "regional", "statistic": stat, "percentile": pc,
            "n2_over_real": ratio, "n2_over_real_se": "0.1"}


class CollectRule(unittest.TestCase):
    def setUp(self):
        a = [row(30, "C1H", "1.2"), row(30, "C2H", "0.9"), row(60, "C1H", "0.8"), row(60, "C2H", "")]
        b = [row(30, "C1H", "1.1"), row(30, "C2H", "0.6"), row(60, "C1H", "0.95"), row(60, "C2H", "1.3")]
        self.t = {(x["lag"], x["statistic"]): x for x in collect({"A": a, "B": b})}

    def test_above_one_is_never_lowered(self):
        x = self.t[(30, "C1H")]
        self.assertEqual((x["rule"], x["least_model"], x["divide_n2_counts_by"]), ("as_is", "B", 1.0))
        self.assertEqual(x["least"], 1.1)

    def test_below_one_raises_by_the_least_favourable_model(self):
        x = self.t[(60, "C1H")]
        self.assertEqual((x["rule"], x["least_model"], x["divide_n2_counts_by"]), ("raise", "A", 0.8))

    def test_below_min_ratio_is_no_reference(self):
        x = self.t[(30, "C2H")]
        self.assertEqual(x["rule"], "no_reference")
        self.assertTrue(math.isnan(x["divide_n2_counts_by"]))

    def test_missing_ratio_in_one_model_is_undetermined(self):
        x = self.t[(60, "C2H")]
        self.assertEqual(x["rule"], "undetermined")
        self.assertTrue(math.isnan(x["least"]))

    def test_min_ratio_boundary_and_setting(self):
        t = collect({"A": [row(30, "C1H", "0.7")]})
        self.assertEqual(t[0]["rule"], "raise")
        t = collect({"A": [row(30, "C1H", "0.7")]}, min_ratio=0.8)
        self.assertEqual(t[0]["rule"], "no_reference")

    def test_duplicate_row_is_refused(self):
        with self.assertRaises(ValueError):
            collect({"A": [row(30, "C1H", "1"), row(30, "C1H", "1")]})

    def test_sorted_by_lag_then_percentile(self):
        t = collect({"A": [row(60, "C1H", "1"), row(30, "C1H", "1"), row(30, "C1H", "1", pc="99")]})
        self.assertEqual([(x["lag"], x["percentile"]) for x in t], [(30, 99.0), (30, 99.9), (60, 99.9)])


if __name__ == "__main__":
    unittest.main()
