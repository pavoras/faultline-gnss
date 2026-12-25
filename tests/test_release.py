"""Synthetic checks of the T026 boundary. No registered command is invoked."""
import hashlib
import ast
import datetime as dt
import io
import json
from pathlib import Path
import sys
import unittest
import tempfile
from contextlib import ExitStack

import numpy as np
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from faultline import release as r, lock, io_ngl
import lineA_T026 as run


def imports_release(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[-1] == "release" for a in node.names):
                return True
        if isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")
            if "release" in module or any(a.name == "release" for a in node.names):
                return True
    return False


WORKER_PROBE = """
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, {src!r})
from faultline import release as r
r.ROOT = Path(__file__).resolve().parents[1]

def ask(_):
    try:
        return r._main()
    except r.Refusal:
        return "refused"

if __name__ == "__main__":
    with ProcessPoolExecutor(1) as pool:
        print(*pool.map(ask, [0]))
"""
TABLES_SHA256 = "607c39925a54a818574c1c60dffa7e63822d2c3b85a0b086f3264cb2c596a1f4"


class ReleaseTests(unittest.TestCase):
    def test_refusal_precedes_any_real_open(self):
        for fn, args in [(r.load_station_released, ("TEST",)), (r.read_catalogue_released, ()),
                         (r.read_steps_released, ()), (r.read_gcmt_released, ()),
                         (r.open_cache, ("rows.npz",)), (r.open_work, ("controls_full_daily.bin",)),
                         (r.write_work, ("controls_full_daily.bin", [])), (r.remove_work, ([], "controls_full")),
                         (r.publish_work, ("controls_full", "controls.json", [])), (r.read_catalogue_released, ("lists",))]:
            with self.subTest(fn=fn), patch.object(r, "_clean", side_effect=AssertionError):
                with self.assertRaises(lock.LockViolation):
                    fn(*args)

    def test_launcher_and_main_must_agree(self):
        with patch.object(sys.modules["__main__"], "__file__", str(ROOT / r.RUNNER)):
            for argv in (["other.py", "scan"], [str(ROOT / r.RUNNER), "unknown"],
                         [str(ROOT / r.RUNNER), "scan", "--unlock"]):
                with patch.object(sys, "argv", argv), self.assertRaises(r.Refusal):
                    r._main()

    def test_shard_command_grammar(self):
        main = str(ROOT / r.RUNNER)
        good = {("scan",): dict(stage="scan", mode="full"),
                ("controls", "--shard", "1/2", "--weights", "8,6", "--machine", "A"):
                    dict(stage="controls", mode="shard", shard=1, of=2, weights=[8, 6], machine="A"),
                ("merge", "calibration", "--of", "2"): dict(stage="calibration", mode="merge", of=2),
                ("speed", "--machine", "B"): dict(stage="speed", mode="speed", machine="B")}
        bad = [("thresholds", "--shard", "1/2", "--weights", "8,6"), ("controls", "--shard", "3/2", "--weights", "8,6"),
               ("controls", "--shard", "1/2", "--weights", "8"), ("controls", "--shard", "1/2", "--weights", "8,0"),
               ("controls", "--shard", "1/1", "--weights", "8"), ("merge", "bind", "--of", "2"),
               ("merge", "scan", "--of", "1"), ("controls", "--weights", "8,6", "--shard", "1/2"),
               ("merge", "scan"), ("speed", "--shard", "1/2"), ("speed",), ("speed", "--machine", "host1"),
               ("controls", "--shard", "1/2", "--weights", "8,6"),
               ("controls", "--shard", "1/2", "--weights", "8,6", "--machine", "a")]
        with patch.object(sys.modules["__main__"], "__file__", main):
            for args, want in good.items():
                with self.subTest(args=args), patch.object(sys, "argv", [main, *args]):
                    self.assertEqual(r.invocation(), want)
                    self.assertEqual(r._main(), want["stage"])
            for args in bad:
                with self.subTest(args=args), patch.object(sys, "argv", [main, *args]), self.assertRaises(r.Refusal):
                    r.invocation()

    def test_execute_refuses_sharding_unsharded_stage(self):
        with self.assertRaises(r.Refusal):
            run.execute("thresholds", {}, dict(mode="shard", shard=1, of=2, weights=[1, 1]))

    def test_dirty_unpushed_missing_ancestor(self):
        for bad in ("status", "branch", "merge-base"):
            def git(*args):
                if args[0] == "status":
                    return " M source" if bad == "status" else ""
                if args[0] == "branch" and bad == "branch":
                    return ""
                if args[0] == "merge-base" and bad == "merge-base":
                    raise r.Refusal("missing D038")
                return "head"
            with self.subTest(bad=bad), patch.object(r, "_git", git), self.assertRaises(r.Refusal):
                r._clean()

    def test_wrong_registered_blob(self):
        with patch.object(r, "_main", return_value="inputs"), patch.object(r.subprocess, "run") as git:
            git.return_value.returncode = 0
            git.return_value.stdout = b"wrong"
            with self.assertRaises(r.Refusal):
                r._committed([r.RUNNER])

    def test_registration_hash_mismatch(self):
        with patch.object(r, "_main", return_value="scan"), patch.object(r, "_clean"), \
                patch.object(r, "_committed"), patch.object(r, "_registration", return_value={"runner": "actual"}), \
                patch.object(Path, "read_bytes", return_value=b'{"files":{"runner":"wrong"}}'):
            with self.assertRaises(r.Refusal):
                r.open_cache("rows.npz")

    def test_release_end(self):
        for earliest, expected in (("2017-05-01", 2017), ("2017-04-30", 2016)):
            values = ["2018-06-01"] * 4
            for i in range(4):
                dates = values.copy()
                dates[i] = earliest
                end = r.release_end([dates[0]], [dates[1]], *dates[2:])
                self.assertEqual(io_ngl.mjd_to_date(end), dt.date(expected, 1, 1))
        with self.assertRaises(r.Refusal):
            r.release_end([], ["2017-01-01"], "2017-01-01", "2017-01-01")

    def test_cutoff_on_synthetic_records(self):
        import numpy as np
        stop = io_ngl.date_to_mjd(dt.date(2017, 1, 1))
        # Loader fixture already restricted to the exploration period.
        arrays = dict(mjd=np.arange(stop - 1, stop + 2), east=np.arange(3))
        with patch.object(r, "_guard", return_value=stop), \
                patch.object(io_ngl, "load_station_file", return_value=(arrays, dict(station="T", lat=1, lon=1))):
            a, _ = r.load_station_released("T")
            self.assertEqual(list(a["mjd"]), [stop - 1])
            with self.assertRaises(r.Refusal):
                r.load_station_released("../T")
        with patch.object(r, "_guard", return_value=stop):
            with patch("builtins.open", return_value=io.BytesIO(b"T 16DEC31 1\nT 17JAN01 1\nT 16DEC30 2\n")):
                self.assertEqual(list(r.read_steps_released()["T"]), [stop-1])
            csv = ("time,type,mag,id,latitude,longitude,depth,magType\n"
                   "2016-12-31T12:00:00Z,earthquake,6,a,1,1,1,mw\n2017-01-01T00:00:00Z,broken\n")
            with patch.object(Path, "open", return_value=io.StringIO(csv)):
                self.assertEqual([x.day for x in r.read_catalogue_released()], [stop-1])
            with patch.object(Path, "open", return_value=io.StringIO("PDE  2017/01/01 truncated\n")):
                self.assertEqual(r.read_gcmt_released(), [])

    def test_cache_confined(self):
        with patch.object(r, "_guard", return_value=lock.LOCK_MJD):
            for name in ("../x.json", "x/y.json", "C:/foo.txt", "a.txt:stream", "a\\test.json"):
                with self.assertRaises(r.Refusal):
                    r.open_cache(name)

    def test_work_files_confined_to_the_running_stage(self):
        with tempfile.TemporaryDirectory() as d, patch.object(r, "CACHE", Path(d).resolve()), \
                patch.object(r, "_guard", return_value=lock.LOCK_MJD), patch.object(r, "_main", return_value="controls"):
            good = "controls_shard1of2_itemsx00001.json"
            for name in ("../x.json", "x/y.json", "C:/foo.bin", good + ":stream", good + ".tmp", "rows.npz", "controls.json",
                         "controls_shard1of1_daily.bin", "controls_full_Daily.bin", "scan_full_daily.bin",
                         "controls_full_../x.bin", good + "\n"):
                for call in (r.open_work, lambda x: r.write_work(x, [b""]), lambda x: r.remove_work([x])):
                    with self.subTest(name=name), self.assertRaises(r.Refusal):
                        call(name)
            for mode in ("wb", "ab", "w", "r"):
                with self.assertRaises(r.Refusal):
                    r.open_work(good, mode)
            sha = r.write_work(good, [b"a", b"b"])
            self.assertEqual(sha, r.digest(b"ab"))
            with r.open_work(good) as f:
                self.assertEqual(f.read(), b"ab")
            r.publish_work("controls_shard1of2", "controls_shard1of2.json", [b"x"])
            r.publish_work("controls_shard1of2", "controls_shard1of2.json", [b"x"])
            with self.assertRaisesRegex(r.Refusal, "different result"):
                r.publish_work("controls_shard1of2", "controls_shard1of2.json", [b"y"])
            for name in ("availability.json", "scan.json", "rows.npz", "../controls.json", "controls_x.json"):
                with self.subTest(name=name), self.assertRaises(r.Refusal):
                    r.publish_work("controls_shard1of2", name, [b"x"])
            r.write_work("controls_full_daily.bin", [b""])
            r.remove_work([], "controls_shard1of2")
            self.assertEqual(sorted(p.name for p in (Path(d) / "work").iterdir()), ["controls_full_daily.bin"])
            (Path(d) / "work/controls_full_null.bin").hardlink_to(Path(d) / "work/controls_full_daily.bin")
            with self.assertRaisesRegex(r.Refusal, "redirected"):
                r.open_work("controls_full_null.bin")
        with patch.object(r, "_guard", return_value=0), patch.object(r, "_main", return_value="bind"), \
                self.assertRaises(r.Refusal):
            r.open_work("bind_full_daily.bin")

    def test_workers_pass_the_boundary_themselves(self):
        """A spawned worker has the runner as main script and the same command
        line, so the guard holds there as well. Any other program is refused."""
        import subprocess
        code = WORKER_PROBE.format(src=str(ROOT / "src"))
        for script, want in ((r.RUNNER, "controls"), ("scripts/other.py", "refused")):
            with self.subTest(script=script), tempfile.TemporaryDirectory() as d:
                path = Path(d).resolve() / script
                path.parent.mkdir()
                path.write_text(code)
                done = subprocess.run([sys.executable, str(path), "controls"], capture_output=True, text=True, timeout=120)
                self.assertEqual(done.stdout.split(), [want], done.stderr[-1500:])

    def test_static_boundary(self):
        for directory in ("src", "scripts", "tests", "experiments"):
            for path in (ROOT / directory).rglob("*.py"):
                source = path.read_text(encoding="utf-8-sig")
                allowed = path in (ROOT / r.RUNNER, ROOT / "src/faultline/release.py", Path(__file__).resolve())
                if path == ROOT / "scripts/lineA_T026_tables.py":  # may read outputs of the finished run (D052)
                    # Pinned as reviewed: any edit needs a new review of what it reads, then a new hash here.
                    self.assertEqual(hashlib.sha256(source.replace("\r\n", "\n").encode()).hexdigest(), TABLES_SHA256)
                elif not allowed:
                    self.assertNotIn("derived/t026", source.lower().replace("\\", "/"), path)
                if not allowed:
                    if path not in (ROOT / "scripts/lineA_T026_tables.py", ROOT / "tests/test_T026_tables.py"):
                        self.assertNotIn("lineA_T026_tables", source, path)
                    self.assertNotIn("faultline.release", source, path)
                    self.assertFalse(imports_release(source), path)
                if allowed or path.name == "catalogue.py":
                    for node in ast.walk(ast.parse(source)):
                        if isinstance(node, (ast.Import, ast.ImportFrom)):
                            imports = [n.name for n in node.names] + [getattr(node, "module", "") or ""]
                            self.assertFalse(any(x.split(".")[-1] in ("tier2", "network_stage", "lineA_global",
                                                                     "lineA_T022") for x in imports))

    def test_hash_chain_all_prefixes_and_tamper(self):
        files = {}
        root = previous = r.digest(b"binding")
        for step in run.CHAIN:
            self.assertEqual(run.verify_chain(step, root, files.__getitem__), previous)
            files[step + ".json"] = step.encode()
            link = run.encode(dict(previous=previous, step=step, sha256=r.digest(step.encode())))
            files[step + "_link.json"] = link
            previous = r.digest(link)
        for key in list(files)[:-2]:
            changed = dict(files)
            changed[key] = b"{}"
            with self.assertRaises(r.Refusal):
                run.verify_chain("scan", root, changed.__getitem__)
        with self.assertRaises(r.Refusal):
            run.verify_chain("scan", "changed", files.__getitem__)
        with self.assertRaises(KeyError):
            run.verify_chain("thresholds", root, {}.__getitem__)


    def test_inventory_and_coverage_stop_before_writing(self):
        import numpy as np
        stop = io_ngl.date_to_mjd(dt.date(2017, 1, 1))
        mock_stream = [("T", {"mjd": np.array([stop-32])}, {}, None)]
        with patch.object(r, "load_station_released", return_value=mock_stream), \
                patch.object(run, "registration", side_effect=AssertionError):
            with self.assertRaises(r.Refusal):
                run.inputs(dict(end=stop))
        # Amendment 1: data within the last 31 days reach the end.
        mock_stream = [("T", {"mjd": np.array([stop-31])}, {}, None)]
        with patch.object(r, "load_station_released", return_value=mock_stream), \
                patch.object(run, "machines", side_effect=LookupError), \
                patch.object(run, "registration", side_effect=AssertionError):
            with self.assertRaises(LookupError):
                run.inputs(dict(end=stop))

    def test_bind_rejects_changed_availability(self):
        data = {"rows": "incorrect"}
        with patch.object(run, "read", return_value=run.encode(data)), \
                patch.object(run, "registration", side_effect=AssertionError):
            with self.assertRaises(r.Refusal):
                run.bind()


    def test_list_end_is_exclusive(self):
        stop = io_ngl.date_to_mjd(dt.date(2017, 1, 1))
        tables = [
            io.StringIO("Volcano_Number,Latitude,Longitude\n1,0,1\n"),
            io.StringIO("Volcano_Number,StartDateYear,StartDateMonth,StartDateDay\n"
                        "1,2016,12,31\n1,2017,1,1\n")]
        with patch.object(r, "_guard", return_value=stop), patch.object(r, "LISTS", {}), \
                patch.object(Path, "open", side_effect=tables):
            self.assertEqual(r.read_catalogue_released("lists"), ([], [(stop-1, 0., 1.)]))


    def test_pushed_change_since_registration_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "prereg").mkdir()
            (root / "prereg/lineB_split_followup_2017-01-01.md").write_text("D038 2c55a61 T026")
            def git(*args):
                if args[0] == "log":
                    return "a"*40
                self.assertIn(r.RUNNER, args)
                raise r.Refusal("code changed")
            with patch.object(r, "ROOT", root), patch.object(r, "_git", git), \
                    patch.object(r, "_committed", side_effect=AssertionError), self.assertRaisesRegex(r.Refusal, "changed"):
                r._registration()

    def test_synthetic_cache_rejects_replacement(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d, patch.object(r, "CACHE", Path(d).resolve()), \
                patch.object(r, "_guard", return_value=lock.LOCK_MJD):
            with r.open_cache("stage.json", "xb") as f:
                f.write(b"{}")
            with r.open_cache("stage.json") as f:
                self.assertEqual(f.read(), b"{}")
            with self.assertRaises(FileExistsError):
                r.open_cache("stage.json", "xb")


    def test_import_syntax(self):
        for statement in ("from . import release", "from .release import open_cache",
                          "from ..faultline import catalogue, release as x",
                          "import faultline.release as x", "from faultline.release import *"):
            self.assertTrue(imports_release(statement))
        self.assertFalse(imports_release("from . import catalogue"))

    def test_missing_followup_and_draft(self):
        with tempfile.TemporaryDirectory() as d, patch.object(r, "ROOT", Path(d)), \
                patch.object(r, "_git", return_value="a"*40), patch.object(r, "_committed"):
            prereg = Path(d) / "prereg"
            prereg.mkdir()
            (Path(d) / r.PREREG).write_text("# Draft T026")
            with self.assertRaisesRegex(r.Refusal, "dated"):
                r._registration()
            decision = prereg / "lineB_split_followup_2017-01-01.md"
            decision.write_text("D038 2c55a61 T026")
            with self.assertRaisesRegex(r.Refusal, "draft registration"):
                r._registration()
            decision.write_text("D038 2c55a61 T026 draft")
            with self.assertRaisesRegex(r.Refusal, "decision"):
                r._registration()

    def test_inventory_refusals(self):
        with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
            root = Path(d)
            (root / "prereg").mkdir()
            manifest = root / "manifest"
            manifest.write_bytes(b"registered")
            for key, value in dict(ROOT=root, MANIFESTS=[manifest]).items():
                stack.enter_context(patch.object(r, key, value))
            mocks = {}
            for key, value in dict(_main="inputs", _clean="head", _registration={}, _committed={},
                                   _manifest_end=50000, _git="", _paths=[manifest],
                                   _module_hashes={"m":"original"}).items():
                mocks[key] = stack.enter_context(patch.object(r, key, return_value=value))
            inputs = root / r.INPUTS
            inputs.write_bytes(run.encode(r.verify()))
            with self.assertRaisesRegex(r.Refusal, "already bound"):
                r.verify()
            mocks["_main"].return_value = "controls"
            binding = root / r.BINDING
            binding.write_text('{"inputs":"wrong"}')
            for call in (r.verify, r._guard):
                with self.assertRaisesRegex(r.Refusal, "binding"):
                    call()
            binding.write_bytes(run.encode(dict(inputs=r.digest(inputs.read_bytes()))))
            r.verify()
            mocks["_module_hashes"].return_value = {"m":"changed"}
            with self.assertRaisesRegex(r.Refusal, "modules"):
                r.verify()
            mocks["_module_hashes"].return_value = {"m":"original"}
            manifest.write_bytes(b"changed")
            with self.assertRaisesRegex(r.Refusal, "inputs changed"):
                r.verify()
            with self.assertRaisesRegex(r.Refusal, "manifests"):
                r._guard()

    def test_loading_cutoff(self):
        stop = io_ngl.date_to_mjd(dt.date(2017, 1, 1))
        with tempfile.TemporaryDirectory() as d, patch.object(r, "DAILY", Path(d)), \
                patch.object(r, "NGL", Path(d)), patch.object(r, "_guard", return_value=stop):
            (Path(d) / "T.npz").touch()
            for component in r.COMPONENTS:
                directory = Path(d) / "loadpred" / (component + "_cm")
                directory.mkdir(parents=True)
                (directory / "t").write_text("T 16DEC31 0 .002 .003 0\nT 17JAN01 0 invalid invalid 0\n")
            arrays = dict(mjd=np.arange(stop - 1, stop + 2))
            with patch.object(io_ngl, "load_station_file", return_value=(arrays, dict(station="T", lat=1, lon=1))):
                (_, a, _, load), = r.load_station_released(with_loading=True)
                self.assertEqual(len(a["mjd"]), 1)
                np.testing.assert_array_equal(load, [[6., 9.]])

    def test_empty_magnitude_and_depth(self):
        csv = ("time,type,mag,id,latitude,longitude,depth,magType\n"
               "2016-12-30T12:00:00Z,earthquake,,a,1,1,1,mw\n"
               "2016-12-31T12:00:00Z,earthquake,6,b,1,1,,mw\n")
        with patch.object(r, "_guard", return_value=lock.LOCK_MJD), \
                patch.object(Path, "open", return_value=io.StringIO(csv)):
            event, = r.read_catalogue_released()
            self.assertEqual(event.depth_km, 10.)

    def test_stage_deadlines(self):
        host = run.host_hash()
        inventory = dict(weights=[8, 6], machines=[dict(machine="A", host=host, speed=1.25),
                                                   dict(machine="B", host="0" * 12, speed=.9)])
        for step, hours in r.C["estimate_hours"].items():
            modes = [dict(stage=step, mode="full")]
            if step in r.SHARDED:
                modes.append(dict(stage=step, mode="shard", shard=1, of=2, weights=[8, 6], machine="A"))
            for how in modes:
                share = 8 / 14 if how["mode"] == "shard" else 1
                with self.subTest(how=how), patch.object(r, "invocation", return_value=how), \
                        patch.object(r, "verify", return_value=inventory), \
                        patch.object(run, "execute", side_effect=r.Refusal), \
                        patch.object(run.threading, "Timer") as timer, self.assertRaises(r.Refusal):
                    run.main()
                (seconds, callback), _ = timer.call_args
                self.assertAlmostEqual(seconds, 2 * 3600 * hours * share / 1.25 * r.C["bound_factor"])
                self.assertIs(callback, run._timeout)
                timer.return_value.start.assert_called_once()
                timer.return_value.cancel.assert_called_once()
