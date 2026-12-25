"""Helper functions of scripts/lineA_T026_tables.py (synthetic values only)."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lineA_T026_tables as tables


def test_mjd_conversion():
    assert tables.iso(51544) == "2000-01-01"
    assert tables.iso(58484) == "2019-01-01"


def test_exact_interval():
    share, low, high = tables.interval(0, 20)
    assert (share, low) == (0, 0)
    assert high == pytest.approx(1 - 0.025 ** (1 / 20))
    share, low, high = tables.interval(20, 20)
    assert (share, high) == (1, 1)
    assert low == pytest.approx(0.025 ** (1 / 20))
    assert tables.interval(0, 0) == (None, None, None)


def test_label_shares():
    shares = tables.label_shares([{4, 11}, {1, 2}, set(), {9}])
    assert shares["label_4"] == (1, 4)
    assert shares["label_11"] == (1, 4)
    assert shares["none_of_4_to_9"] == (2, 4)
    assert tables.label_shares([{7}, {7, 8}, set()])["none_of_4_5_6_8_9"] == (2, 3)


def test_elements_across_chunks(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"a":1,"results":[{"k":1},{"k":2}],"z":0}', encoding="ascii")
    assert [x["k"] for x in tables.elements(path)] == [1, 2]
