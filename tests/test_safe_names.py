"""Tests for Windows-reserved station names (e.g. COM2): file-name mapping and an ingest round trip."""
import csv
import hashlib
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from faultline.io_ngl import safe_file_name, mjd_to_date  # noqa: E402
from faultline.lock import load_station_prelock  # noqa: E402
import fetch_ngl  # noqa: E402
import ingest_daily  # noqa: E402

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def tenv3_text(station, first_mjd=58000, n=40):
    lines = ["site YYMMMDD yyyy.yyyy __MJD week d reflon _e0(m) __east(m) ____n0(m) _north(m) "
             "up0(m) _____up(m) ant(m) sig_e(m) sig_n(m) sig_u(m) __corr_en __corr_eu __corr_nu lat lon height"]
    for i in range(n):
        mjd = first_mjd + i
        d = mjd_to_date(mjd)
        tok = "%02d%s%02d" % (d.year % 100, MONTHS[d.month - 1], d.day)
        lines.append(" ".join([station, tok, "%.4f" % (2018 + i / 365.25), str(mjd), "1900", "0", "-120.0",
                               "100", "%.5f" % (i * 1e-4), "200", "0.00000", "300", "0.00000", "0.0",
                               "0.001", "0.001", "0.003", "0.1", "0.1", "0.1", "35.0", "-120.0", "50.0"]))
    return "\n".join(lines) + "\n"


class TestSafeFileName(unittest.TestCase):
    def test_reserved(self):
        for n in ["COM2.npz", "com2.npz", "Con.tenv3", "NUL.x", "PRN.npz", "AUX.npz", "COM0.npz", "LPT9.npz",
                  "lpt1.tenv3"]:
            self.assertEqual(safe_file_name(n), "_" + n)

    def test_unchanged(self):
        for n in ["P123.npz", "COMA.npz", "COM10.npz", "CONX.tenv3", "ABCD.tenv3", "LPT.npz", "_COM2.npz"]:
            self.assertEqual(safe_file_name(n), n)

    def test_downloader_agrees(self):
        for n in ["COM2.tenv3", "com9.tenv3", "P123.tenv3", "COM10.tenv3", "nul.tenv3", "LPT0.tenv3", "ABCD.tenv3"]:
            self.assertEqual(fetch_ngl.safe_file_name(n), safe_file_name(n))


class TestIngestRoundTrip(unittest.TestCase):
    def test_com2(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = tenv3_text("COM2").encode("ascii")
            src = os.path.join(tmp, safe_file_name("COM2.tenv3"))
            self.assertEqual(os.path.basename(src), "_COM2.tenv3")
            with open(src, "wb") as f:
                f.write(raw)
            manifest = os.path.join(tmp, "manifest.csv")
            with open(manifest, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fetch_ngl.MANIFEST_FIELDS)
                w.writeheader()
                w.writerow(dict(url=fetch_ngl.BASE + "/gps_timeseries/IGS20/tenv3/IGS20/COM2.tenv3",
                                local_path=src, bytes=len(raw), last_modified="", etag="",
                                sha256=hashlib.sha256(raw).hexdigest(), fetched_utc="", status="ok"))
            with open(manifest, encoding="utf-8") as f:
                rows, _ = ingest_daily.completed_manifest_rows(f.read())
            self.assertEqual(list(rows), ["COM2"])
            out = os.path.join(tmp, "daily")
            os.makedirs(out)
            status, info = ingest_daily.convert(("COM2", rows["COM2"], out))
            self.assertEqual(status, "converted", info)
            self.assertEqual(info["station"], "COM2")
            self.assertTrue(os.path.exists(os.path.join(out, "_COM2.npz")))
            a, meta = load_station_prelock("COM2", daily_dir=out)
            self.assertEqual(meta["station"], "COM2")
            self.assertEqual(len(a["mjd"]), 40)

    def test_station_from_content(self):
        from faultline.io_ngl import parse_tenv3
        s = parse_tenv3(tenv3_text("COM2").splitlines())
        self.assertEqual(s.station, "COM2")
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "_COM2.tenv3")
            with open(p, "w", encoding="ascii") as f:
                f.write(tenv3_text("COM2"))
            self.assertEqual(parse_tenv3(p).station, "COM2")


if __name__ == "__main__":
    unittest.main()
