"""Helper functions of scripts/lineA_T026_tables.py (synthetic values only)."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lineA_T026_tables as tables


class T026Tables(unittest.TestCase):
    def test_mjd_conversion(self):
        self.assertEqual(tables.iso(51544), "2000-01-01")
        self.assertEqual(tables.iso(58484), "2019-01-01")

    def test_exact_interval(self):
        share, low, high = tables.interval(0, 20)
        self.assertEqual((share, low), (0, 0))
        self.assertAlmostEqual(high, 1 - 0.025 ** (1 / 20), places=9)
        share, low, high = tables.interval(20, 20)
        self.assertEqual((share, high), (1, 1))
        self.assertAlmostEqual(low, 0.025 ** (1 / 20), places=9)
        self.assertEqual(tables.interval(0, 0), (None, None, None))

    def test_label_shares(self):
        shares = tables.label_shares([{4, 11}, {1, 2}, set(), {9}])
        self.assertEqual(shares["label_4"], (1, 4))
        self.assertEqual(shares["label_11"], (1, 4))
        self.assertEqual(shares["none_of_4_to_9"], (2, 4))
        self.assertEqual(tables.label_shares([{7}, {7, 8}, set()])["none_of_4_5_6_8_9"], (2, 3))

    def test_elements_across_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            path.write_text('{"a":1,"results":[{"k":1},{"k":2}],"z":0}', encoding="ascii")
            self.assertEqual([x["k"] for x in tables.elements(path)], [1, 2])


if __name__ == "__main__":
    unittest.main()
