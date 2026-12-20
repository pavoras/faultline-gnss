"""Tests of the T025 runner: blind output, downloads and manifests, the second-solution gate on an archive,
overlays, subsets and classes after the label join, registration guards and the inputs writer."""
import contextlib
import importlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from faultline import attribution as at  # noqa: E402
from faultline import lineb_look as lk  # noqa: E402

SCRIPTS = os.path.join(ROOT, "scripts")
for p in (SCRIPTS, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
R = importlib.import_module("lineA_T025")
TA = importlib.import_module("test_attribution_T025")

NEU_OK = b"2010.0014   0.00100  -0.00200   0.00300  0.00100  0.00100  0.00300\n"


def neu_ok(k):
    """k rows of the observed layout on consecutive days from 2010-01-01 (mid-day decimal years, 4 digits)."""
    import datetime as dt
    out = []
    for i in range(k):
        d = dt.date(2010, 1, 1) + dt.timedelta(days=i)
        L = (dt.date(d.year + 1, 1, 1) - dt.date(d.year, 1, 1)).days
        doy = d.timetuple().tm_yday
        out.append(b"%.4f   0.00100  -0.00200   0.00300  0.00100  0.00100  0.00300\n" % (d.year + (doy - 0.5) / L))
    return b"".join(out)
NEU_LATE = b"2020.0014   0.00100  -0.00200   0.00300  0.00100  0.00100  0.00300\n"


def make_tar(path, members):
    with tarfile.open(path, "w") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestSecondSolutionArchive(Tmp):
    def test_gate_sopac(self):
        tar = os.path.join(self.tmp, "x.tar")
        Z = TA.lzw_compress
        make_tar(tar, {"abcdr.neu.Z": Z(b"# header 2024\n" + neu_ok(3) + NEU_LATE),
                       "abcdCleanTrend.neu.Z": Z(neu_ok(5)), "abcdRawTrend.neu": neu_ok(5),
                       "efghr.neu": neu_ok(1), "b/efghr.neu.Z": Z(neu_ok(1)), "a/readme.txt": NEU_LATE,
                       "ijklr.neu.Z": Z(NEU_LATE), "mnopr.neu.Z": TA.make_zip({"mnopr.neu": neu_ok(2) + NEU_LATE})})
        c = R.gate_sopac(self.tmp, tar)
        self.assertEqual(c["members"], 5)
        self.assertEqual(c["compressed"], 4)
        self.assertEqual(c["excluded_name"], 3)
        self.assertEqual(c["kept"], 7)
        self.assertEqual(c["rejected_lock"], 3)
        self.assertEqual(c["other"], 0)
        self.assertEqual(c["ambiguous"], 1)
        self.assertEqual(c["stations"], 2)
        import pickle
        with open(os.path.join(self.tmp, "sopac_gated.pkl"), "rb") as f:
            got = pickle.load(f)
        self.assertEqual(sorted(got), ["ABCD", "MNOP"])
        self.assertEqual(len(got["ABCD"][0]), 3)
        self.assertEqual(len(got["MNOP"][0]), 2)
        self.assertTrue((got["ABCD"][0] < at.LOCK_MJD).all())
        self.assertEqual(sorted(os.listdir(self.tmp)), ["sopac_gated.pkl", "x.tar"])     # nothing extracted

    def test_gate_sopac_stops_loudly(self):
        Z = TA.lzw_compress
        bad_rows = b"2010.0014 1e-3 2e-3 3e-3 1e-3 1e-3 1e-3\n"
        cases = {"no raw-series member": {"abcdCleanTrend.neu.Z": Z(neu_ok(1))},
                 "0 stations": {"abcdr.neu.Z": Z(NEU_LATE * 3)},
                 "decode": {"abcdr.neu.Z": Z(neu_ok(3)), "efghr.neu.Z": neu_ok(1)},
                 "format": {"abcdr.neu.Z": Z(neu_ok(998) + bad_rows * 2)}}
        for k, members in cases.items():
            tar = os.path.join(self.tmp, "x.tar")
            make_tar(tar, members)
            with self.assertRaises(lk.GateError, msg=k):
                R.gate_sopac(self.tmp, tar)
            self.assertFalse(os.path.exists(os.path.join(self.tmp, "sopac_gated.pkl")), k)
        # one row outside the format in 1000 dated rows is at the limit and passes
        make_tar(tar, {"abcdr.neu.Z": Z(neu_ok(999) + bad_rows)})
        self.assertEqual(R.gate_sopac(self.tmp, tar)["other"], 1)

    def test_gate_sopac_stops_on_date_order(self):
        Z = TA.lzw_compress
        rows = neu_ok(5).splitlines(keepends=True)
        for k, member in {"repeated": rows + rows[-1:], "decreasing": rows[::-1]}.items():
            tar = os.path.join(self.tmp, "x.tar")
            make_tar(tar, {"abcdr.neu.Z": Z(b"".join(member)), "efghr.neu.Z": Z(neu_ok(5))})
            with self.assertRaises(lk.GateError, msg=k):
                R.gate_sopac(self.tmp, tar)
            self.assertFalse(os.path.exists(os.path.join(self.tmp, "sopac_gated.pkl")), k)

    def test_archive_pinned_by_size_and_hash(self):
        path = os.path.join(self.tmp, "a.tar")
        with open(path, "wb") as f:
            f.write(b"x" * 10)
        h = lk.sha256_file(path)
        with mock.patch.object(R, "SOPAC_BYTES", 10):
            with self.assertRaises(lk.GateError):
                R.check_sopac_archive(path, {"bytes": 10, "sha256": h})        # right size, other hash
            with mock.patch.object(R, "SOPAC_SHA256", h):
                R.check_sopac_archive(path, {"bytes": 10, "sha256": h})
                with self.assertRaises(lk.GateError):
                    R.check_sopac_archive(path, {"bytes": 11, "sha256": h})
                with open(path, "ab") as f:
                    f.write(b"y")
                with self.assertRaises(lk.GateError):
                    R.check_sopac_archive(path, {"bytes": 10, "sha256": h})    # file changed after the manifest
        self.assertEqual(R.SOPAC_SHA256, "c49890a6812a5f85ca657c6a19cfadeaa872e0df94c4a229dac92d92c4a01ce2")

    def test_availability_runs_gate_selftest(self):
        a = mock.Mock(workers=R.WORKERS, root=self.tmp)
        with mock.patch.object(R, "registered_token"), mock.patch.object(R, "registration_key", return_value="k"), \
                mock.patch.object(R, "gate_selftest", return_value={"sopac_neu": False, "steps": True}), \
                mock.patch.object(R, "download_igs_logs") as dl:
            with self.assertRaises(lk.GateError):
                R.cmd_availability(a)
            dl.assert_not_called()

    def test_availability_refuses_root_of_another_registration(self):
        a = mock.Mock(workers=R.WORKERS, root=self.tmp)
        R.journal_guard(self.tmp, "pass1", "old-registration")
        with mock.patch.object(R, "registered_token"), mock.patch.object(R, "registration_key", return_value="new"), \
                mock.patch.object(R, "download_igs_logs") as dl:
            with self.assertRaises(lk.GateError):
                R.cmd_availability(a)
            dl.assert_not_called()

    def test_stop_rule_threshold(self):
        base = {"members": 5, "decode_error": 0, "stations": 3, "kept": 9990, "rejected_lock": 0, "other": 10}
        self.assertIsNone(R.sopac_stop_reason(base))
        self.assertIsNotNone(R.sopac_stop_reason(dict(base, other=11)))
        self.assertIsNotNone(R.sopac_stop_reason(dict(base, stations=0)))
        self.assertIsNotNone(R.sopac_stop_reason(dict(base, decode_error=1)))
        self.assertIsNotNone(R.sopac_stop_reason(dict(base, members=0)))
        self.assertIsNotNone(R.sopac_stop_reason(dict(base, date_order=1)))
        self.assertEqual(R.settings()["runner"]["SOPAC_OTHER_SHARE_MAX"], R.SOPAC_OTHER_SHARE_MAX)

    def test_gate_igs_logs(self):
        d = os.path.join(self.tmp, "igs_logs")
        os.makedirs(d)
        for name in ("abcd_20200101.log", "efgh_20200101.log", "efgh00xxx_20210101.log"):
            with open(os.path.join(d, name), "wb") as f:
                f.write(TA.LOG)
        c = R.gate_igs_logs(self.tmp)
        self.assertEqual(c["stations"], 1)
        self.assertEqual(c["ambiguous"], 1)

    def test_log_listing(self):
        html = ('<a href="abcd_20190301.log">x</a> <a href="efgh00deu_20220101.log">y</a> '
                '<a href="abcd_20190301.log">x</a> <a href="../">up</a>')
        self.assertEqual(R.igs_log_names(html), ["abcd_20190301.log", "efgh00deu_20220101.log"])


class FakeResponse:
    def __init__(self, data, lm="Sun, 28 Jul 2019 12:21:56 GMT"):
        self.data, self.headers = data, {"Last-Modified": lm}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, n):
        for i in range(0, len(self.data), n):
            yield self.data[i:i + n]


class TestFetch(Tmp):
    def test_manifest_entry(self):
        data = b"x" * 200000
        sess = mock.Mock()
        sess.get.return_value = FakeResponse(data)
        dest = os.path.join(self.tmp, "f.bin")
        m = R.fetch("http://example.invalid/f.bin", dest, sess)
        self.assertEqual(m["bytes"], len(data))
        self.assertEqual(m["sha256"], lk.sha256_file(dest))
        self.assertEqual(m["last_modified"], "Sun, 28 Jul 2019 12:21:56 GMT")
        self.assertEqual(m["url"], "http://example.invalid/f.bin")
        headers = sess.get.call_args.kwargs["headers"]
        self.assertEqual(headers["User-Agent"], R.USER_AGENT)
        self.assertNotRegex(R.USER_AGENT, r"@|[Mm]arvin|[Cc]laude")


class TestOverlay(unittest.TestCase):
    def test_step_added_from_day(self):
        base = R.T23.Series()
        base.mjd = np.arange(100, 110)
        base.en = np.zeros((10, 2))
        base.valid = np.ones(10, bool)
        base.load = None
        base.lat = base.lon = 0.0
        d = R.OverlayData.__new__(R.OverlayData)
        d.overlay = {"X": [105, 3.0, -4.0]}
        d._ov = {}
        with mock.patch.object(R.T23.Data, "series", return_value=base):
            s = d.series("X")
            self.assertTrue((s.en[:5] == 0).all())
            self.assertTrue((s.en[5:] == [3.0, -4.0]).all())
            self.assertIs(d.series("Y"), base)

    def test_shifted(self):
        d = {"lo": 10.0, "hi": 12.0, "first": 9.0, "last": 13.0, "peak": 11.0, "stations": ["A"]}
        s = R.shifted(d, 100.0)
        self.assertEqual((s["lo"], s["hi"], s["first"], s["last"], s["peak"]), (110.0, 112.0, 109.0, 113.0, 111.0))
        self.assertEqual(d["lo"], 10.0)


def toy_run():
    """Labels, pass-1 and pass-2 results of a small synthetic run."""
    labels, p1, p2 = {}, {}, {}
    k = 0

    def add(lab, r1, tab):
        nonlocal k
        oid = "t025_%05d" % k
        k += 1
        labels[oid] = lab
        p1[oid] = dict(r1, oid=oid)
        if tab is not None:
            p2[oid] = {"oid": oid, "table": tab, "p2_cell": "not evaluable"}
        return oid

    tgt = add({"set": "target", "census_index": 4, "census_key": ["SECRET_TILE", 5, 6]},
              {"relevant": True, "reproduced": True, "selected": True, "t023_outcome": "not_localised"},
              TA.make_table(ev=("A2", "A3")))
    add({"set": "target", "census_index": 9, "census_key": ["SECRET_TILE2", 7, 8]},
        {"relevant": False, "reproduced": False}, None)
    add({"set": "E", "E_cs": True, "census_index": 1, "census_key": ["T", 1, 2]},
        {"relevant": True, "reproduced": True, "selected": True}, TA.make_table(ev=("A3",), fired=("A3",)))
    add({"set": "I", "t023_outcome": "not_localised", "injection": "inj1"}, {"failed": True}, None)
    add({"set": "I", "t023_outcome": "explained_weak", "injection": "inj2"}, {"relevant": True},
        TA.make_table(ev=("A3",)))
    add({"set": "R", "footprint": 4, "draw": 0}, {"relevant": True, "selected": True,
                                                  "t023_outcome": "unexplained", "d3_hat": 25.0},
        TA.make_table(ev=("A2",)))
    add({"set": "R", "footprint": 4, "draw": 1}, {"relevant": True, "selected": False,
                                                  "t023_outcome": "unexplained", "d3_hat": 12.0},
        TA.make_table(ev=("A2",)))
    add({"set": "C_b", "footprint": 4, "draw": 0}, {"relevant": True, "selected": True,
                                                    "t023_outcome": "explained_weak"}, TA.make_table(ev=("A2",)))
    return labels, p1, p2, tgt


class TestSubsetsAndClasses(unittest.TestCase):
    def test_subsets(self):
        labels, p1, p2, _ = toy_run()
        sub = R.subsets(labels, p1)
        self.assertEqual(len(sub["target"]), 2)
        self.assertEqual(len(sub["E_cs"]), 1)
        self.assertEqual(len(sub["I_primary"]), 1)
        self.assertEqual(len(sub["I_NL"]), 1)
        self.assertEqual(len(sub["R"]), 1)
        self.assertEqual(len(sub["R_fallback"]), 2)
        self.assertEqual(sub["R_used"], sub["R_fallback"])          # fewer than 20 in the primary subset
        self.assertNotIn("C_b", sub)                                # T023-attributed controls are not primary

    def test_classes(self):
        labels, p1, p2, tgt = toy_run()
        sub, cls, g = R.evaluate(labels, p1, p2, {}, at.ALL_CHECKS)
        by_set = {}
        for oid, c in cls.items():
            by_set.setdefault(labels[oid]["set"], []).append(c)
        self.assertEqual(sorted(by_set["target"]), ["T", "U"])
        self.assertEqual(by_set["E"], ["A3"])
        self.assertIn("A_fail", by_set["I"])                       # failed injection counts as mislabelled
        self.assertEqual(cls[tgt], "U")
        self.assertEqual(g["G2"], "too few")

    def test_summary_is_blind(self):
        labels, p1, p2, _ = toy_run()
        sub, cls, g = R.evaluate(labels, p1, p2, {}, at.ALL_CHECKS)
        _, shares = at.checks_in_use({"I_primary": [], "E_cs": []})
        text = "\n".join(R.summary_lines(sub, cls, g, at.ALL_CHECKS, shares))
        self.assertNotIn("t025_", text)
        self.assertNotIn("SECRET", text)
        self.assertNotIn("inj1", text)
        self.assertNotRegex(text, r"\b5[0-9]{4}\b")                 # no MJD
        self.assertIn("gate G2: too few", text)
        self.assertIn("run informative:", text)
        self.assertIn("target readings:", text)


class TestPrintedOutputIsBlind(Tmp):
    def test_probe_axes(self):
        """Field 2 follows NGL north and field 3 NGL east in a synthetic case; with the components swapped in
        the loader the medians swap; stations without an NGL series or too few pairs are skipped."""
        rng = np.random.default_rng(3)
        days = np.arange(R.AXES_START_MJD - 50, R.AXES_START_MJD + 300)
        noise = {}
        members = {}
        for k, name in enumerate(["aaa%d" % i for i in range(4)] + ["shrt"]):
            nn, ee = np.cumsum(rng.normal(0, 1, len(days))), np.cumsum(rng.normal(0, 1, len(days)))
            noise[name.upper()] = (nn, ee)
            dd = days if name != "shrt" else days[:60]
            rows = b"".join(b"%.4f %9.5f %9.5f %9.5f 0.00100 0.00100 0.00300\n"
                            % (2010 + (d - R.AXES_START_MJD + 0.5) / 365.0, nn[i] * 1e-3, ee[i] * 1e-3, 0.0)
                            for i, d in enumerate(dd) if d >= R.AXES_START_MJD and d < R.AXES_START_MJD + 365)
            members["%sr.neu.Z" % name] = TA.make_zip({"%sr.neu" % name: rows})
        tar = os.path.join(self.tmp, "x.tar")
        make_tar(tar, members)

        def loader(swap):
            def load(name, start=None):
                if name == "AAA3":
                    raise FileNotFoundError(name)
                nn, ee = noise[name]
                sel = days >= start
                north = nn[sel] * 1e-3 + rng.normal(0, 3e-4, sel.sum())
                east = ee[sel] * 1e-3 + rng.normal(0, 3e-4, sel.sum())
                if swap:
                    north, east = east, north
                return {"mjd": days[sel], "north": north, "east": east}, {}
            return load
        ax = R.probe_axes(tar, loader(False))
        self.assertEqual(ax["stations"], 3)
        self.assertGreater(ax["f2_N"], 0.5)
        self.assertGreater(ax["f3_E"], 0.5)
        self.assertLess(abs(ax["f2_E"]), 0.3)
        sw = R.probe_axes(tar, loader(True))
        self.assertGreater(sw["f2_E"], 0.5)
        self.assertLess(abs(sw["f2_N"]), 0.3)

    def test_probe_prints_counts_only(self):
        raw = os.path.join(self.tmp, "raw")
        os.makedirs(os.path.join(raw, "sopac"))
        os.makedirs(os.path.join(raw, "igs_logs"))
        make_tar(os.path.join(raw, "sopac", R.SOPAC_URL.rsplit("/", 1)[1]),
                 {"qwe%dr.neu.Z" % i: TA.lzw_compress(neu_ok(20) + NEU_LATE) for i in range(3)})
        with open(os.path.join(raw, "igs_logs", "zxcv_20200101.log"), "wb") as f:
            f.write(TA.LOG)
        out = io.StringIO()
        with mock.patch.object(R, "RAW_ROOT", raw), contextlib.redirect_stdout(out):
            R.cmd_probe(None)
        text = out.getvalue()
        self.assertIn("members 3 (compressed 3) excluded by name 0 decode errors 0; stations 3", text)
        self.assertIn("kept 60 rejected_lock 3 header 0 other 0", text)
        self.assertIn("members with repeated or decreasing dates 0", text)
        self.assertIn("availability stop rule (other share max 0.0010): passes", text)
        self.assertIn("files 1 blocks kept 4 discarded 3", text)
        for word in ("qwe", "QWE", "zxcv", "ZXCV", "RX ", "tree", "2015"):
            self.assertNotIn(word, text)
        self.assertNotIn("FAIL", text)


class TestGuards(Tmp):
    def test_forbidden_file(self):
        with self.assertRaises(lk.GateError):
            R.guard_path(os.path.join("D:" + os.sep, "Faultline", "runs", "T024", "tasks.sqlite"))
        self.assertEqual(R.guard_path("x.json"), "x.json")

    def test_registration_required(self):
        with mock.patch.object(R, "PREREG_INPUTS", "prereg/T025_no_such_inputs.json"), \
                mock.patch.object(lk, "git_gate", side_effect=AssertionError("git must not be reached")):
            for fn in (R.cmd_availability, R.cmd_run, R.cmd_bind):
                with self.assertRaises(lk.GateError):
                    fn(mock.Mock(root=self.tmp, workers=1, out=None))

    def test_smoke_root_guard(self):
        with self.assertRaises(lk.GateError):
            R.cmd_smoke(mock.Mock(root=self.tmp, tile=None, n=1))

    def test_smoke_tile_must_be_development(self):
        design = {"tiles": {}}
        with mock.patch.object(R.T22, "load_design", return_value=design), \
                mock.patch.object(R.T23, "development_tiles", return_value=["b18_003"]):
            with self.assertRaises(lk.GateError):
                R.cmd_smoke(mock.Mock(root=os.path.join(R.TMP_ROOT, "unit"), tile="x01_001", n=1))

    def test_code_files_and_constants(self):
        for rel in R.CODE_FILES:
            self.assertTrue(os.path.exists(os.path.join(ROOT, rel)), rel)
        s = R.settings()
        json.dumps(s)
        self.assertEqual(s["attribution"]["X_MM"], at.X_MM)
        self.assertEqual(R.CUTOFF, at.LOCK_MJD)


class TestStepsReaderInUse(Tmp):
    """Review finding 3: the steps gate that is tested is the one the run uses (T023's reader)."""

    def test_selftest(self):
        self.assertTrue(R.steps_selftest())
        self.assertTrue(all(R.gate_selftest().values()))

    def test_reader_skips_lines_from_2019(self):
        path = os.path.join(self.tmp, "steps.txt")
        with open(path, "wb") as f:
            f.write(b" ABCD  18DEC31  1  Antenna change\n"
                    b" ABCD  19JAN01  1  \xff\xfe not text\n"
                    b" ABCD  25JUL04  2  0.5 100 us0000 7.0\n"
                    b" EFGH  17MAR02  2  0.5 100 us1111 6.9\n")
        with R.lg.lock_cutoff():
            self.assertEqual(R.t2.CUTOFF_MJD, R.CUTOFF)
            s1, s2 = R.t2.read_steps(path)
        self.assertEqual(list(s1["ABCD"]), [R.CUTOFF - 1])
        self.assertNotIn("ABCD", s2)
        self.assertEqual(len(s2["EFGH"]), 1)

    def test_run_reads_steps_through_that_reader(self):
        class Marker(Exception):
            pass
        with mock.patch.object(R.t2, "read_steps", side_effect=Marker):
            with self.assertRaises(Marker):
                R.T23.load_refs()
        d = R.T23.Data.__new__(R.T23.Data)
        d.refs = mock.Mock(steps1={"A": np.array([5])}, steps2={"A": np.array([7])})
        self.assertEqual(list(d.steps("A")), [5.0, 7.0])
        self.assertEqual(list(d.steps("A", 1)), [5.0])


class TestBindingAndJournals(Tmp):
    """Review finding 2: pass-1 contexts are bound; journals belong to one registration; no re-roll."""

    def test_binding_lists_pass1_contexts(self):
        ctx = os.path.join(self.tmp, "ctx")
        os.makedirs(ctx)
        for n in ("t025_00001.pkl", "t025_00001.pass2.pkl", "t025_00002.pkl"):
            with open(os.path.join(ctx, n), "wb") as f:
                f.write(n.encode())
        files = R.binding_files(self.tmp)
        self.assertIn("ctx/t025_00001.pkl", files)
        self.assertIn("ctx/t025_00002.pkl", files)
        self.assertNotIn("ctx/t025_00001.pass2.pkl", files)

    def test_changed_context_breaks_the_binding(self):
        ctx = os.path.join(self.tmp, "ctx")
        os.makedirs(ctx)
        with open(os.path.join(ctx, "t025_00001.pkl"), "wb") as f:
            f.write(b"a")
        raw = os.path.join(self.tmp, "raw")
        os.makedirs(raw)
        for n in ("items.pkl", "labels.json", "availability.json", "pass1_journal.jsonl"):
            with open(os.path.join(self.tmp, n), "wb") as f:
                f.write(b"x")
        for n in ("igs_logs_manifest.json", "sopac_manifest.json", "igs_logs_gated.pkl", "sopac_gated.pkl"):
            with open(os.path.join(raw, n), "wb") as f:
                f.write(b"y")
        bind = os.path.join(self.tmp, "binding.json")
        inputs = os.path.join(self.tmp, "inputs.json")
        with mock.patch.object(R, "RAW_ROOT", raw):
            R.write_json(bind, R.binding_record(self.tmp))
            with open(inputs, "w", encoding="utf-8") as f:
                json.dump({"run_root": self.tmp}, f)
            with mock.patch.object(R, "BINDING", bind), mock.patch.object(R, "PREREG_INPUTS", inputs), \
                    mock.patch.object(R, "registered_token", return_value="tok"):
                self.assertEqual(R.bound_token()[0], "tok")
                with open(os.path.join(ctx, "t025_00001.pkl"), "wb") as f:
                    f.write(b"b")
                with self.assertRaises(lk.GateError):
                    R.bound_token()

    def _finish(self, root, phase, key, ids, log=None):
        """What T23._pool_map does per finished task: append the record, then call the progress callback."""
        j = os.path.join(root, phase + "_journal.jsonl")
        log = log or R.journal_log(root, phase, key)
        with open(j, "a", encoding="utf-8") as f:
            for i in ids:
                f.write(json.dumps({"id": i, "r": {"oid": i}}) + "\n")
                f.flush()
                log(R.journal_records(j), 10)
        return j

    def test_journal_guard(self):
        root = self.tmp
        R.journal_guard(root, "pass2", "k1")                     # first start, empty root
        j = self._finish(root, "pass2", "k1", ["a", "b"])
        R.journal_guard(root, "pass2", "k1")                     # resume, same registration
        with self.assertRaises(lk.GateError):
            R.journal_guard(root, "pass2", "k2")                 # another registration
        with open(j, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "a", "r": 1}) + "\n")
        with self.assertRaises(lk.GateError):
            R.journal_guard(root, "pass2", "k1")                 # shortened: a time-out would be re-rolled
        os.remove(j)
        with self.assertRaises(lk.GateError):
            R.journal_guard(root, "pass2", "k1")                 # removed

    def test_removed_after_single_start_run(self):
        """Re-check finding 2: one start on an empty root, run to the end, journal deleted or emptied."""
        for change in ("delete", "empty"):
            root = os.path.join(self.tmp, change)
            os.makedirs(root)
            R.journal_guard(root, "p1", "k1")
            j = self._finish(root, "p1", "k1", ["a", "b", "c"])
            R.journal_end(root, "p1", "k1")
            if change == "delete":
                os.remove(j)
            else:
                open(j, "w").close()
            with self.assertRaises(lk.GateError):
                R.journal_guard(root, "p1", "k1")

    def test_removed_after_interrupted_run(self):
        R.journal_guard(self.tmp, "pass2", "k1")
        j = self._finish(self.tmp, "pass2", "k1", ["a", "b"])  # no end record: the run was stopped
        os.remove(j)
        with self.assertRaises(lk.GateError):
            R.journal_guard(self.tmp, "pass2", "k1")

    def test_line_cut_by_interruption_resumes(self):
        R.journal_guard(self.tmp, "pass2", "k1")
        j = self._finish(self.tmp, "pass2", "k1", ["a", "b"])
        with open(j, "a", encoding="utf-8") as f:
            f.write('{"id": "c", "r"')                             # write cut before its progress record
        R.journal_guard(self.tmp, "pass2", "k1")

    def test_changed_journal_after_end(self):
        R.journal_guard(self.tmp, "p1", "k1")
        j = self._finish(self.tmp, "p1", "k1", ["a", "b"])
        R.journal_end(self.tmp, "p1", "k1")
        with open(j, encoding="utf-8") as f:
            text = f.read()
        with open(j, "w", encoding="utf-8") as f:
            f.write(text.replace('"oid": "a"', '"oid": "z"'))
        with self.assertRaises(lk.GateError):
            R.journal_guard(self.tmp, "p1", "k1")

    def test_output_without_state_log(self):
        ctx = os.path.join(self.tmp, "ctx")
        os.makedirs(ctx)
        with open(os.path.join(ctx, "t025_00001.pass2.pkl"), "wb") as f:
            f.write(b"x")
        with self.assertRaises(lk.GateError):
            R.journal_guard(self.tmp, "pass2", "k1", R.pass2_artefacts(self.tmp))

    def test_stale_journal_without_start(self):
        with open(os.path.join(self.tmp, "p1_journal.jsonl"), "w", encoding="utf-8") as f:
            f.write('{"id": "a", "r": 1}\n')
        with self.assertRaises(lk.GateError):
            R.journal_guard(self.tmp, "p1", "k1")

    def test_workers_fixed(self):
        R.check_workers(mock.Mock(workers=R.WORKERS))
        with self.assertRaises(lk.GateError):
            R.check_workers(mock.Mock(workers=R.WORKERS + 1))


class TestInputChecks(Tmp):
    """Review finding 6: the census file is compared with the configuration; the archive size is checked."""

    def test_census_hash(self):
        path = os.path.join(self.tmp, "census.json")
        with open(path, "wb") as f:
            f.write(b"{}")
        cfg = {"inputs": {"census_json_sha256": lk.sha256_file(path)}}
        R.check_census_hash(path, cfg)
        cfg["inputs"]["census_json_sha256"] = "0" * 64
        with self.assertRaises(lk.GateError):
            R.check_census_hash(path, cfg)

    def test_sopac_size(self):
        def fake(url, dest, session=None):
            with open(dest, "wb") as f:
                f.write(b"short")
            return {"url": url, "bytes": 5, "sha256": lk.sha256_file(dest), "last_modified": None}
        with mock.patch.object(R, "fetch", side_effect=fake):
            with self.assertRaises(lk.GateError):
                R.download_sopac(self.tmp)


class TestP1Inputs(unittest.TestCase):
    """Review finding 8: removals of checks that are not evaluable are ignored; deciding sites stay fixed."""

    def test_inputs(self):
        f = TA.field_with()
        rem = {c: at.empty_removal() for c in at.A_CHECKS}
        rem["A3"]["drop_sites"] = {5, 6}
        rem["A1"]["replace"] = {"S000": (0.0, 0.0)}
        keep = {"field": f}
        e, n, obs, sig, dec = R.p1_inputs(keep, rem, at.ALL_CHECKS, {"A1": False, "A3": False})
        self.assertEqual(len(obs), 30)
        self.assertEqual(sorted(dec), [0, 1, 2])
        e, n, obs, sig, dec = R.p1_inputs(keep, rem, at.ALL_CHECKS, {"A1": True, "A3": True})
        self.assertEqual(len(obs), 28)
        self.assertEqual(sorted(dec), [0, 1, 2])                 # S000 stays deciding after its replacement


class TestP1SigmaInRunner(Tmp):
    """Re-check finding 1: a deciding site without a valid sigma makes P1 not evaluable in the runner; other
    sites without one are left out of the fit."""

    def _run(self, sigma_change):
        f = TA.field_with()
        sigma_change(f["sigma"])
        ctx = os.path.join(self.tmp, "ctx")
        os.makedirs(ctx, exist_ok=True)
        import pickle
        with open(os.path.join(ctx, "t025_00001.pkl"), "wb") as fh:
            pickle.dump({"field": f, "available": {"P1": True}}, fh)
        with open(os.path.join(ctx, "t025_00001.pass2.pkl"), "wb") as fh:
            pickle.dump({"removals": {c: at.empty_removal() for c in at.A_CHECKS}, "evaluable": {}}, fh)
        fake = mock.Mock(return_value={"cell": "negative"})
        with mock.patch.object(at, "p1_test", fake):
            r = R._p1_task(("t025_00001", None, ("t025_00001",), ctx, at.ALL_CHECKS))
        return r, fake

    def test_deciding_site_missing_sigma(self):
        r, fake = self._run(lambda sg: sg.pop(0))
        self.assertEqual(r["cell"], "not evaluable")
        self.assertEqual(r["reason"], "deciding site without valid sigma")
        fake.assert_not_called()

    def test_deciding_site_zero_sigma(self):
        r, fake = self._run(lambda sg: sg.__setitem__(1, (0.0, 2.0)))
        self.assertEqual(r["cell"], "not evaluable")
        fake.assert_not_called()

    def test_other_site_without_sigma_left_out(self):
        r, fake = self._run(lambda sg: (sg.pop(10), sg.__setitem__(11, (0.0, 0.0))))
        self.assertEqual(r["cell"], "negative")
        obs, sig = fake.call_args[0][2], fake.call_args[0][3]
        self.assertEqual(len(obs), 28)
        self.assertTrue((sig > 0).all())

    def test_too_few_sites_with_sigma(self):
        def strip(sg):
            for i in range(3, 30):
                sg.pop(i)
        r, fake = self._run(strip)
        self.assertEqual(r["cell"], "not evaluable")
        self.assertEqual(r["reason"], "too few sites with valid sigma")


class TestInputsWriter(Tmp):
    def test_writes_to_out_without_git(self):
        need = [R.CENSUS_JSON, R.CALIBRATION_JSON, os.path.join(ROOT, R.PREREG_MD)]
        if not all(os.path.exists(p) for p in need):
            self.skipTest("bound run files not on this machine")
        out = os.path.join(self.tmp, "inputs.json")
        default = os.path.join(ROOT, R.PREREG_INPUTS)
        before = lk.sha256_file(default) if os.path.exists(default) else None
        with mock.patch.object(lk, "_git", return_value=(0, "abc123\n", "")) as g:
            with contextlib.redirect_stdout(io.StringIO()):
                R.cmd_inputs(mock.Mock(out=out))
            g.assert_called_once()
        with open(out, encoding="utf-8") as f:
            rec = json.load(f)
        self.assertEqual(rec["test"], "T025")
        self.assertEqual(rec["written_at_commit"], "abc123")
        self.assertEqual(set(rec["code_sha256"]), set(R.CODE_FILES))
        self.assertIn("T023_census", rec["files"])
        self.assertIn("T025_config", rec["files"])
        self.assertEqual(rec["settings"], R.settings())
        # --out leaves the registered inputs file (absent before registration) untouched
        self.assertEqual(lk.sha256_file(default) if os.path.exists(default) else None, before)


if __name__ == "__main__":
    unittest.main()
