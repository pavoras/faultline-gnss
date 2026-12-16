"""Equivalence of the regional execution path to the frozen calculations."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
from multiprocessing.pool import ThreadPool
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lineA_cache as cache
import lineA_compare as compare
import lineA_global as g
import lineA_equivalence as gate
import lineA_stageB as stage_b
import lineA_tile_network as network
import lineA_tile_rank as rank
import lineA_tile_rings as rings
import lineA_tile_station as station
import lineA_tile_statistics as stats
from faultline import lock, network_stage as ns, seasonal as se, tier2 as t2


def publish(root):
    return cache.record("shared", cache.digest("same"), lambda: np.arange(500), root)[0]


class Exact(unittest.TestCase):
    def equal(self, a, b):
        if isinstance(a, np.ndarray):
            self.assertEqual(a.dtype, b.dtype)
            self.assertEqual(a.shape, b.shape)
            self.assertTrue(a.tobytes() == b.tobytes())
        elif isinstance(a, dict):
            self.assertEqual(list(a), list(b))
            for k in a:
                self.equal(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.equal(x, y)
        else:
            self.assertEqual(a, b)


class TestCache(Exact):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patch = mock.patch.object(cache, "ROOT", self.root)
        patch.start()
        self.addCleanup(patch.stop)

    def test_simultaneous_publication(self):
        with ProcessPoolExecutor(2) as pool:
            for result in pool.map(publish, [self.root] * 4):
                self.equal(result, np.arange(500))
        self.assertEqual(len(list(self.root.glob("shared/*/*"))), 1)

    def test_seeded_verification(self):
        first = cache.Audit(seed=57)
        repeat = cache.Audit(seed=57)
        other = cache.Audit(seed=58)
        for i in range(500):
            key = cache.digest(i)
            self.assertEqual(first.selected("data", key), repeat.selected("data", key))
            cache.record("data", key, lambda: i, audit=first)
            cache.record("data", key, lambda: i, audit=first)
            cache.record("data", key, lambda: i, audit=other)
        self.assertEqual((first.hits, first.misses), (500, 500))
        self.assertGreater(first.verified, 0)
        self.assertLess(first.verified, 30)
        self.assertNotEqual(first.verified, other.verified)
        for value in ("nan", "-1", "101"):
            with self.assertRaises(cache.argparse.ArgumentTypeError):
                cache.percent(value)

    def test_verify_detects_wrong_but_checksummed_value(self):
        key = cache.digest("wrong")
        audit = cache.Audit(100)
        cache.record("data", key, lambda: np.array([-0.]), audit=audit)
        cache.record("data", key, lambda: np.array([-0.]), audit=audit)
        self.assertEqual((audit.hits, audit.misses, audit.verified), (1, 1, 1))
        with self.assertRaisesRegex(RuntimeError, "verification"):
            cache.record("data", key, lambda: np.array([0.]), audit=audit)
        cache.record("data", key, None, audit=cache.Audit(0))

    def test_nonfinite_scalars(self):
        value = [np.float32(np.nan), float("-nan"), np.inf, -np.inf, -0.]
        key = cache.digest("scalar")
        cache.record("data", key, lambda: value)
        recovered, hit = cache.record("data", key, lambda: value, audit=cache.Audit(100))
        self.assertTrue(hit)
        self.equal(np.array(value), np.array(recovered))

    def test_root_binds_code_and_scipy(self):
        before = cache.cache_root()
        with mock.patch.object(cache, "implementation", return_value={"kernel": "changed"}):
            self.assertNotEqual(before, cache.cache_root())
        with mock.patch.object(cache.scipy, "__version__", "changed"):
            self.assertNotEqual(before, cache.cache_root())

    def test_cold_and_warm_tile(self):
        names = ["AA%02d" % i for i in range(6)]
        sha = "a" * 64
        (self.root / "index.csv").write_text("station,lat,lon,height,source_sha256\n" + "".join(
            "%s,10,%s,0,%s\n" % (name, 12 + i / 10, sha) for i, name in enumerate(names)))
        rng = np.random.default_rng(16)
        mjd = np.arange(49400, 51500)
        series = {n: dict(mjd=mjd, bad_sigma=np.zeros(len(mjd), bool),
                          **{k: rng.normal(0, .001, len(mjd)) for k in ("east", "north", "up")})
                  for n in names}
        box = (9, 11, 11, 13)
        tile = dict(ext=box, passes=["A", "B"])
        token = g.lk.GateToken("test", {}, {})

        def run(folder):
            path = folder / "tiles" / "test"
            path.mkdir(parents=True)
            (path / "stations.txt").write_text("\n".join(names))
            st, nw = g.tile_commands("test", tile, str(folder), verify=100)
            st[st.index("--end") + 1] = "2000-01-01"
            station.main(st[2:] + ["--daily-dir", str(self.root)])
            network.main(nw[2:])
            data, fields = path / "station/d2", path / "network"
            result = g.rank_tile(token, "test", box, box, 10, ("A", "B"), str(data), str(fields))
            (folder / "tile.json").write_text(json.dumps(result, default=g.runner._json_default))
            return g.cache_summary(data, fields)

        cold, warm = self.root / "cold", self.root / "warm"
        with mock.patch.object(lock, "DEFAULT_DAILY_DIR", str(self.root)), \
                mock.patch.object(lock, "load_station_prelock", lambda n, **kw: (series[n], {"source_sha256": sha})), \
                mock.patch.object(station, "Pool", ThreadPool), mock.patch.object(network, "Pool", ThreadPool), \
                mock.patch.object(g, "ProcessPoolExecutor", ThreadPoolExecutor), \
                mock.patch.object(t2, "read_steps", return_value=({}, {})):
            a, b = run(cold), run(warm)
        for namespace in ("stations", "seasonal"):
            self.assertGreater(a[namespace]["misses"], 0)
            self.assertEqual(a[namespace]["misses"], b[namespace]["verified"])
            self.assertEqual(b[namespace]["misses"], 0)
        report = compare.compare(cold, warm)
        self.assertEqual(report["tile.json"]["status"], "identical")
        self.assertFalse([k for k, v in report.items() if v["status"] in ("missing", "different")])

    def test_corruption_and_wrong_key(self):
        key = cache.digest("case")
        x = np.array([np.nan, 0., -0., np.inf, -np.inf])
        cache.record("test", key, lambda: x)
        self.equal(cache.record("test", key, None)[0], x)
        path = self.root / "test" / key[:2] / key
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            cache.record("test", key, lambda: x)
        path.write_bytes(bytes.fromhex(cache.digest("other", b"data")) + b"data")
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            cache.record("test", key, lambda: x)

    def test_station(self):
        rng = np.random.default_rng(16)
        end = 51000
        a = dict(mjd=np.arange(50300, end), bad_sigma=np.zeros(700, bool))
        a.update({s: rng.normal(size=700) for s in ("east", "north", "up")})
        sha = "a" * 64
        args = ("SITE", sha, end, self.root, "method")
        with mock.patch.object(lock, "load_station_prelock", return_value=(a, {"source_sha256": sha})):
            original, hit, _ = station.station(args)
            self.assertFalse(hit)
            copy, hit, _ = station.station(args)
            self.assertTrue(hit)
            self.equal(original, copy)
            with self.assertRaisesRegex(RuntimeError, "manifest"):
                station.station(("SITE", "b" * 64, *args[2:]))
            key = station.station_key("SITE", sha, end, "method", a)
            for name, digest, cutoff, method in [("S", sha, end, "method"), ("SITE", "b" * 64, end, "method"),
                                                  ("SITE", sha, end - 1, "method"), ("SITE", sha, end, "v2")]:
                self.assertNotEqual(key, station.station_key(name, digest, cutoff, method, a))
            a["up"][0] += 1
            self.assertFalse(station.station(args)[1])
        with self.assertRaises(lock.LockViolation):
            station.station(("SITE", sha, lock.LOCK_MJD + 1, self.root, "method"))

    def test_seasonal_reuse(self):
        rng = np.random.default_rng(4)
        grid = np.arange(50000, 54000, 4)
        data = rng.normal(size=(3, 2, len(grid))).astype(np.float32)
        for c, a in zip(ns.COMPONENTS, data):
            np.save(self.root / ("zA_%s.npy" % c), a)
        task = (self.root, 14, grid, "A", np.arange(2), [["a"], ["b"]], "grid and settings")
        original = network._scale_block((*task, True))
        with mock.patch.object(stats, "scaled", wraps=stats.scaled) as calls:
            self.equal(original, network._scale_block((*task, False)))
            calls.assert_not_called()
            data[1, 0, 3] += 1
            np.save(self.root / "zA_N.npy", data[1])
            changed = network._scale_block((*task, False))
            self.assertEqual(calls.call_count, 1)
            self.equal(changed[1][1], se.apply(data[1], grid)[0])
            network._scale_block((*task, False))
            self.assertEqual(calls.call_count, 2)

    def test_injected_rows(self):
        names = self.root / "stations.txt"
        names.write_text("AAAA\nBBBB\n")
        sha = "f" * 64
        (self.root / "index.csv").write_text("station,lat,lon,height,source_sha256\n"
                                             "AAAA,10,10,1,%s\nBBBB,10,11,1,%s\n" % (sha, sha))
        rng = np.random.default_rng(42)
        a = dict(mjd=np.arange(50400, 51000), bad_sigma=np.zeros(600, bool))
        a.update({s: rng.normal(0, .001, 600) for s in ("east", "north", "up")})
        args = ["--end", "2000-01-01", "--daily-dir", str(self.root), "--kernel", "d2",
                "--stations", str(names), "--out", str(self.root / "out")]
        root = self.root / "out" / "d2"
        with mock.patch.object(lock, "DEFAULT_DAILY_DIR", str(self.root)), \
                mock.patch.object(lock, "load_station_prelock", return_value=(a, {"source_sha256": sha})), \
                mock.patch.object(station, "Pool", ThreadPool):
            station.main(args)
            path = root / "lag3" / "R_E.npy"
            original = np.load(path)
            stage_b.mark_redo(root, ["BBBB"])
            a["east"][300:] += .003
            station.main(args + ["--injected"])
            new = np.load(path)
            self.equal(new[0], original[0])
            self.assertNotEqual(new[1].tobytes(), original[1].tobytes())
            expected = station.ss.compute_station(a["mjd"], np.column_stack([a[s] for s in ("east", "north", "up")]),
                                                  a["bad_sigma"], end_mjd=51544)
            self.equal(expected["per_lag"][3]["R"][:, 0], new[1])
            counts = json.loads((root / "station_stage.json").read_bytes())["counts"]
            self.assertEqual(counts["last_run"]["n_processed"], 1)

    def test_tile_check(self):
        quality = self.root / "quality"
        quality.write_bytes(b"one")
        path = self.root / "registered.json"
        tab = {"tile": {"run": True, "list_sha256": hashlib.sha256(b"A").hexdigest()}}
        path.write_text(json.dumps({"tiles": tab}))
        refs = ((np.array([0.]), np.array([1.])), (np.array([]), np.array([])))
        with mock.patch.object(g.runner, "QUALITY", str(quality)), mock.patch.object(g, "TILE_FILE", str(path)), \
                mock.patch.object(g, "quiet_refs", return_value=refs), \
                mock.patch.object(g, "tile_table", return_value=(tab, {"tile": "A"})) as build:
            self.equal(g.check_tiles(), g.check_tiles())
            self.assertEqual(build.call_count, 1)
            refs[0][0][0] = 2.
            g.check_tiles()
            quality.write_bytes(b"two")
            g.check_tiles()
            self.assertEqual(build.call_count, 3)
            path.write_text('{"tiles":{}}')
            with self.assertRaises(g.lk.GateError):
                g.check_tiles()

    def test_strict_comparison(self):
        a, b = self.root / "a", self.root / "b"
        for directory, value in ((a, 0.), (b, -0.)):
            directory.mkdir()
            np.save(directory / "values.npy", np.array([value]))
            (directory / "trial.json").write_text(json.dumps({"seconds": value, "tile_result": [1.]}))
            np.savez_compressed(directory / "reference_A.npz",
                                key=json.dumps({"fields": {"source_mtime": value}}),
                                summary=json.dumps({"seconds": value, "n": 1}), real=np.array([value]))
        report = compare.compare(a, b)
        self.assertEqual(report["values.npy"]["status"], "different")
        self.assertEqual(report["trial.json"]["status"], "metadata")
        self.assertEqual(report["reference_A.npz"]["status"], "different")
        (b / "trial.json").write_text(json.dumps({"seconds": 0., "tile_result": [1.0000000000000002]}))
        self.assertEqual(compare.compare(a, b)["trial.json"]["status"], "different")

    def test_worker_order_preserves_redo_history(self):
        a, b = self.root / "a/done.csv", self.root / "b/done.csv"
        a.parent.mkdir()
        b.parent.mkdir()
        header = "row,status,seconds\n"
        a.write_text(header + "1,ok,1.1\n2,ok,2.4\n1,redo,\n1,ok,0.2\n")
        b.write_text(header + "2,ok,0.5\n1,ok,1.2\n1,redo,\n1,ok,0.3\n")
        self.assertEqual(compare.worker_rows(a), compare.worker_rows(b))
        b.write_text(header + "2,ok,0.5\n1,ok,1.2\n1,ok,0.3\n1,redo,\n")
        self.assertNotEqual(compare.worker_rows(a), compare.worker_rows(b))


class TestExecutionGate(Exact):
    def test_all_executed_paths_bound(self):
        reg = g.execution()
        paths = {p.name for p in cache.SCRIPTS.glob("lineA_tile_*.py")}
        paths.update(["lineA_cache.py", "lineA_equivalence.py", "lineA_global.py", "lineA_stageB.py"])
        self.assertEqual(set(reg["implementation_sha256"]), paths)
        for name in paths:
            changed = dict(reg["implementation_sha256"], **{name: "changed"})
            with self.assertRaises(g.lk.GateError):
                g.check_execution({"execution": dict(reg, implementation_sha256=changed)}, None)
        with self.assertRaises(g.lk.GateError):
            g.check_execution({"execution": dict(reg, comparison_sha256="changed")}, None)
        with self.assertRaises(g.lk.GateError):
            g.check_execution({}, None)

    def test_recorded_digest_and_cutoff(self):
        before = t2.CUTOFF_MJD
        with mock.patch.object(gate, "compare", return_value={}) as run:
            with self.assertRaisesRegex(g.lk.GateError, "recorded"):
                g.check_execution({"execution": g.execution()}, g.lk.GateToken("test", {}, {}))
            run.assert_called_once()
        self.assertEqual(before, t2.CUTOFF_MJD)

    def test_both_entry_points_abort_before_cache_access(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "inputs.json"
            path.write_text(json.dumps({"code_commit": "test", "execution": g.execution()}))
            token = g.lk.GateToken("test", {}, {})
            with mock.patch.object(g, "PREREG_INPUTS", str(path)), mock.patch.object(g, "PREREG_MD", str(path)), \
                    mock.patch.object(g.lk, "git_gate", return_value=token), \
                    mock.patch.object(g.t20, "check_p_frozen"), mock.patch.object(g, "check_tiles") as tiles, \
                    mock.patch.object(gate, "compare", side_effect=g.lk.GateError("sample mismatch")) as run:
                for start in (lambda: g._run(None), lambda: g._run(None, resume=True), stage_b.registered_token):
                    with self.assertRaisesRegex(g.lk.GateError, "sample mismatch"):
                        start()
                self.assertEqual(run.call_count, 3)
                tiles.assert_not_called()

    def test_resume_reuses_only_completed_tiles(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(g, "OUT", folder):
            root = Path(folder)
            log = g.lk.RunLog(str(root / "run.jsonl"))
            reg = {"code_commit": "test"}
            log.append("gate_passed", **reg)
            results = root / "tile_results"
            results.mkdir()
            (results / "kept.json").write_bytes(b"{}")
            log.append("tile_done", tile="kept", sha256=hashlib.sha256(b"{}").hexdigest(), **reg)
            partial = root / "tiles" / "redo" / "station"
            partial.mkdir(parents=True)
            (partial / "incomplete").touch()
            rows = {tid: dict(run=True, input_stations=1, ext=[1, 2, 3, 4], passes=["A"])
                    for tid in ("kept", "redo")}
            token = g.lk.GateToken("test", {}, {})
            with mock.patch.object(g, "_rank_task", return_value={"seconds_rank": 1.}) as rank_task, \
                    mock.patch.object(g, "cache_summary", return_value={}), mock.patch.object(g, "check_disk"), \
                    mock.patch.object(g.t20, "_subprocess") as stages:
                done, _ = g.run_tiles(log, reg, token, rows, {"redo": "AAAA\n"}, True, 1, 0)
            self.assertEqual(set(done), set(rows))
            self.assertEqual(stages.call_count, 2)
            self.assertEqual(rank_task.call_args.args[0][0], "redo")
            self.assertFalse(partial.exists())
            self.assertEqual((results / "kept.json").read_bytes(), b"{}")

    def test_gate_compares_bits_dtype_shape_and_order(self):
        for a, b in [(0., -0.), (np.zeros(1, "f"), np.zeros(1, "d")),
                     (np.zeros(2), np.zeros((1, 2))), (dict(a=1, b=2), dict(b=2, a=1))]:
            with self.assertRaisesRegex(g.lk.GateError, "sample"):
                gate._same("sample", a, b)

    def test_registered_stage_b_has_one_implementation(self):
        ctx = stage_b.Context("test", (0, 1, 2, 3), (0, 1, 2, 3), 10, ("A",), ["AA00"],
                              g.END_DATE, "test", g.lk.GateToken("test", {}, {}))
        for path in (ctx.base_station, ctx.work_station):
            st, nw = stage_b.commands(ctx, path)
            for cmd in (st, nw):
                self.assertIn("lineA_tile_", cmd[1])
                self.assertEqual(float(cmd[cmd.index("--verify") + 1]), 1.)
        ctx.daily_dir = "alternate"
        with self.assertRaises(g.lk.GateError):
            stage_b.commands(ctx, ctx.base_station)


class TestFields(Exact):
    def test_seasonal(self):
        rng = np.random.default_rng(1)
        for step in (1, 3, 7):
            grid = np.arange(50350, 55800, step)
            x = rng.normal(size=(6, len(grid)))
            x[0] = np.nan
            x[1, 100:] = np.nan
            x[2] = 0
            x[3, ::3] = np.nan
            x[4] = np.round(x[4], 1)
            x[5, 101:500] = np.nan
            for row in x:
                self.equal(se.seasonal_factors(row, grid), stats.factors(row, grid))
                v, acc = stats.scaled(row, grid)
                self.equal(se.apply(row[None], grid), (v[None], se.finish_summary(acc)))

    def test_dense_and_detection(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(3, 17, 570)).astype(np.float32)
        x[0, 0, ::7] = np.nan
        x[1, :, ::5] = np.nan
        x[2, :6, 3:] = np.nan
        x[:, 2, 1::9] = -0.
        field = ns.ArrayField(*x)
        members = {}
        for name, (_, size) in ns.NEIGHBOURHOODS.items():
            idx = np.array([rng.choice(17, size=size, replace=False) for _ in range(17)])
            idx[2, 1:] = -1
            idx[4:, -2:] = -1
            members[name] = ns.Neighbourhood(name, idx)
        thresholds = {s: [0., 0.1, 0.5, 3.] for s in ns.STATISTICS}
        args = (field, members, tuple(thresholds), 83)
        self.equal(ns.dense_statistics(*args), stats.dense(*args))
        grid = np.arange(50000, 50000 + 7 * 570, 7)
        acc = {}
        old = ns.detect_field(field, members, thresholds, max_detections=80, season_grid=grid, season_info=acc)
        self.equal((*old, acc), network.detect(field, members, thresholds, grid, 80))

    def test_ring_ranks(self):
        rng = np.random.default_rng(11)
        xyz = ns.unit_vectors(rng.uniform(-6, 6, 210), rng.uniform(170, 190, 210))
        zone = rng.random(210) < .75
        mask = rings.membership(xyz, zone, 100., 1200.)
        ptr, indices = ns.ring_lists(xyz, 100., 1200.)
        for i, site in enumerate(np.flatnonzero(zone)):
            self.equal(indices[ptr[site]:ptr[site + 1]], np.flatnonzero(mask[i]).astype(np.int32))
        x = rng.normal(size=(210, 135)).astype(np.float32)
        x[::3, 0] = 3
        x[:, 1] = np.nan
        x[rng.random(x.shape) < 0.17] = np.nan
        for minimum in (1, 8, 72, 300):
            self.equal(ns.ring_median(x, (ptr, indices), minimum, rows=zone),
                       rings.median(x, np.flatnonzero(zone), mask, minimum, 2))
        x[::2] = -0.
        x[1::2] = 0.
        self.equal(ns.ring_median(x, (ptr, indices), 8, rows=zone),
                   rings.median(x, np.flatnonzero(zone), mask, 8, 2))

    def test_reduction(self):
        sites = ns.Sites([40, 40, 41, 42], [5, 5, 5, 5])
        x = np.arange(100, dtype=np.float32).reshape(4, -1)
        x[1, ::2] = np.nan
        omit = np.array([True, False, False, True])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.npy"
            np.save(path, x)
            self.equal(network.reduce_field(sites, path), sites.reduce(x))
            self.equal(network.reduce_field(sites, path, omit), sites.reduce(np.where(omit[:, None], np.nan, x)))
            self.equal(x, np.load(path))


class TestRanking(Exact):
    def test_only_requested_quota(self):
        rng = np.random.default_rng(16)
        grid = np.arange(51000, 54000)
        lat, lon = rng.uniform(-.3, .3, (2, 15))
        members = ns.neighbourhood_members(ns.unit_vectors(lat, lon), 75., 8)
        tables = {p: {"local_C1H": dict(site=rng.integers(len(lat), size=700),
                                       t=np.sort(rng.integers(len(grid), size=700)),
                                       value=rng.integers(10, 25, size=700), floor=8.,
                                       neighbourhood="local", stat="C1H")} for p in ("A", "B")}
        load = mock.Mock()
        load.sites.return_value = lat, lon, [[str(i)] for i in range(len(lat))], np.ones(len(lat), bool)
        load.grid.return_value = grid
        load.valid.return_value = np.ones((len(lat), len(grid)), bool)
        load.tables.side_effect = lambda lag, pas: tables[pas]
        load.members.return_value = members
        token = g.lk.GateToken("test", {}, {})
        old = t2.analyse_region(token, "test", [7], ("A", "B"), load, None, {}, {}, 10, g.OPTIONS_P)
        new = rank.top_rows(load, 7, "H", ("A", "B"), 10, g.OPTIONS_P, ({}, {}))
        for r in old["rows"]:
            entry = r["by_k"]["10"]
            got = next(x for x in new if x["pass"] == r["pass"])
            for key in ("found", "flagged", "u"):
                self.assertEqual(entry[key], got[key])
            self.assertEqual(len(entry["events"]), len(got["events"]))
            for e, v in zip(entry["events"], got["events"]):
                for key in ("rank", "peak_value", "peak_date", "first_date", "last_date"):
                    self.assertEqual(e[key], v[key])
                self.assertEqual(e["footprint"], v["footprint"].tolist())
                for key, value in v["labels"].items():
                    self.assertEqual(e["labels"][key], value)

    def test_link_merge_and_threshold(self):
        rng = np.random.default_rng(35)
        grid = np.arange(50000, 53000)
        lat, lon = rng.uniform(-3, 3, (2, 40))
        m = ns.neighbourhood_members(ns.unit_vectors(lat, lon), 170., 8)
        table = dict(site=rng.integers(40, size=1200), t=np.sort(rng.integers(len(grid), size=1200)),
                     value=rng.integers(5, 21, size=1200).astype(float), floor=5.)
        args = (table, m, grid, 7, lat, lon, g.OPTIONS_P)
        old, new = t2.StreamEvents(*args), rank.TileStream(*args)
        for u in (4., 9., 16., 21.):
            self.equal(old.link(u), new.link(u))
        for k in (3, 15, 300):
            self.equal(old.top(k), new.top(k))

    def test_span_edges(self):
        grid = np.arange(51000, 51090, 3)
        valid = np.random.default_rng(3).random((25, len(grid))) > .2
        valid[0] = False
        rows = np.array([7, 0, 3, 6, 11, 12])
        index = rank.edge_index(valid, grid)
        for lo, hi in [(51000, 51087), (51002., 51003.5), (51010.5, 51010.8), (51020, 51040)]:
            for shifted in (False, True):
                use = (grid >= lo) & (grid <= hi)
                expected = [g.site_edge(valid[s], grid, (lo, hi)) if not shifted or valid[s, use].any()
                            else None for s in rows]
                self.equal(expected, rank.span_edges(valid, index, rows, grid, lo, hi, shifted))

    def test_geography(self):
        rng = np.random.default_rng(25)
        lat, lon = rng.uniform(-90, 90, 160), rng.uniform(-180, 180, 160)
        for box in [(68, 78, 162, -172), (32, 38, 0, 9), (-90, -84, -30, 60)]:
            d = t2.km_to_box(lat, lon, box)
            limits = (200., 400., 1500., t2.BUFFER_KM, d[0])
            fast = g._box_distances(lat, lon, box, limits)
            for km in limits:
                self.equal(d <= km, fast <= km)
            self.assertEqual(g.quiet_tile(box, (lat, lon), ([], [])), bool(np.all(d > g.QUIET_KM)))

    def test_quake_prefilter(self):
        rng = np.random.default_rng(17)
        q = dict(mjd=np.arange(51100, 52000), mag=rng.uniform(5, 8, 900),
                 lat=rng.uniform(-70, 70, 900), lon=rng.uniform(-180, 180, 900))
        for lo in range(51200, 51900, 37):
            lat, lon = rng.uniform(-30, 30, (2, 10))
            d = ns.great_circle_km(lat[:, None], lon[:, None], q["lat"], q["lon"]).min(axis=0)
            r, t = g.quake_radius_km(q["mag"]), q["mjd"]
            co = ((t >= lo) & (t <= lo + 20) & (d <= r)).any()
            post = ((t < lo) & (t >= lo - g.post_days(q["mag"])) & (d <= g.POST_RADIUS_FACTOR * r)).any()
            self.assertEqual(g.quake_label(lo, lo + 20, lat, lon, q), "co" if co else "post" if post else None)
