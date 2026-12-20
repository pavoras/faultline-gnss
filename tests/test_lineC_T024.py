"""Synthetic-only registration checks. No station or catalogue file is read."""

from dataclasses import replace
from datetime import date
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lineC_T024 as T
import numpy as np
from faultline import colocated as c, colocated_null as null, colocated_recovery as r
from faultline import io_ngl, lock


def fixture(n=2400):
    d = np.arange(50000, 50000 + n)
    st = {
        s: c.Station(
            s,
            c.frame(40, lon),
            d,
            c.rng("test", s).normal(0, 0.0003, (n, 3)),
            np.full((n, 3), 0.001),
            np.zeros(n),
            np.zeros(n, bool),
            {},
            (),
        )
        for s, lon in [("COM1", 179.9999), ("TEST", -179.9999)]
    }
    e = c.Edge(tuple(st), "COM1", 17, 50000, 50000 + n)
    return e, st


def member(t=51000, D=7, component=0, S=9, C=3):
    return c.Hit(t, D, component, S, C)


def flag(h, *reject):
    return dict(hit=h, reject=[i in reject for i in range(1, 9)], unknown={})


class TestBoundary(unittest.TestCase):
    def test_request_at_or_after_lock(self):
        for day in [58484, 58485]:
            with self.assertRaises(lock.LockViolation):
                c.Edge(("A", "B"), "A", 5, day, day + 1)
            with self.assertRaises(lock.LockViolation):
                replace(fixture()[1]["COM1"], d=np.array([day]))
            with self.assertRaises(lock.LockViolation):
                replace(fixture()[1]["COM1"], seismic=(day,))
        with self.assertRaises(lock.LockViolation):
            c.Edge(("A", "B"), "A", 5, 58483, 58485)

    def test_loader_metadata_and_exclusive_end(self):
        info = (0, 0, 58482, 58483, {}, (), "sha")
        token = T.gate.GateToken("synthetic", {}, {})
        a = {k: np.zeros(2) for k in io_ngl.Tenv3Series.ARRAY_FIELDS}
        a["mjd"] = np.arange(58482, 58484)
        m = dict(station="COM1", parser_version=io_ngl.PARSER_VERSION, source_sha256="sha", lock_end_mjd=58484)
        with patch.object(lock, "load_station_prelock", return_value=(a, m)) as loader:
            with self.assertRaises(T.gate.GateError):
                T.load(None, "COM1", info)
            loader.assert_not_called()
            self.assertEqual(len(T.load(token, "COM1", info).d), 2)
            loader.assert_called_once_with("COM1", end=58484)
            m["station"] = "BAD"
            with self.assertRaises(T.gate.GateError):
                T.load(token, "COM1", info)
            m.update(station="COM1", lock_end_mjd=58485)
            with self.assertRaises(lock.LockViolation):
                T.load(token, "COM1", info)

    def test_git_gate_before_loader(self):
        with (
            patch.object(T.Path, "is_file", return_value=True),
            patch.object(T, "read", return_value={"bindings": {"module_sha256": {}}}),
            patch.object(T.gate, "git_gate", side_effect=T.gate.GateError("unpushed")) as g,
            patch.object(lock, "load_station_prelock") as loader,
        ):
            with self.assertRaises(T.gate.GateError):
                T.run()
            self.assertTrue(g.call_args.kwargs["require_remote"])
            loader.assert_not_called()

    def test_devices(self):
        for name in ["COM1", "com2", "LPT1", "AUX", "NUL"]:
            self.assertEqual(io_ngl.safe_file_name(name + ".npz"), "_" + name + ".npz")

    def test_leap_and_shift(self):
        x = io_ngl.date_to_mjd(date(2016, 2, 29))
        self.assertEqual(io_ngl.mjd_to_date(c.anniversary(x, 1)), date(2017, 3, 1))
        s = fixture(1000)[1]["COM1"]
        z = replace(s, d=np.arange(57484, 58484), work={58400: "A"}, seismic=(58000,)).shifted()
        self.assertEqual(z.d[-1], 58483)
        self.assertEqual(z.logs(), {58365})

    def test_bands(self):
        self.assertEqual(
            [c.band(x) for x in [0, 0.999, 1, 50, 50.1, 300, 1000, 5000]],
            ["B0", "B0", "B1", "B1", "B2", "B2", "B3", "B4"],
        )


class TestDifferences(unittest.TestCase):
    def test_dateline_and_order(self):
        e, s = fixture()
        a, b = s.values()
        _, raw, _, mid = c.common(a, b, e)
        self.assertLess(mid[2, 0], -0.7)
        with self.assertRaises(ValueError):
            c.common(b, a, e)
        other = c.common(replace(b, name=a.name), replace(a, name=b.name), e)[1]
        np.testing.assert_allclose(raw, -other, atol=1e-12)

    def test_identical_and_b0_and_small_scale(self):
        e, s = fixture()
        a, b = s.values()
        b.x[:] = a.x
        p = c.scan(e, s)
        self.assertTrue(p.identical)
        self.assertFalse(len(p.exposure()))
        b.x[0, 0] += 1e-9
        p = c.scan(e, s)
        self.assertFalse(p.identical)
        self.assertTrue(p.windows[7]["clamped"].all())
        e, s = fixture()
        p = c.scan(replace(e, m=0.0), s)
        self.assertTrue(len(p.windows[7]["t"]))
        self.assertFalse(len(p.exposure()))
        self.assertFalse(len(c.scan(e, s, p.family()).exposure()))

    def test_masks_and_gap_split(self):
        e, s = fixture()
        a, b = s.values()
        a.x[1, 2] = np.inf
        b.sigma[2, 0] = np.nan
        a.bad[3] = True
        d = c.common(a, b, e)[0]
        self.assertEqual(len(d), 2397)
        np.testing.assert_equal(c.segments(np.array([1, 32, 64])), [0, 0, 1])
        self.assertIsNone(c.scan(*fixture(1095)).R)

    def test_all_window_boundaries(self):
        for D in [7, 30, 90]:
            d = np.arange(0, 8 * D)
            t = 3 * D
            for i in [-D, -1, 0, D - 1, D, 2 * D - 1]:
                v = d[d != t + i]
                self.assertIn(t, c.support(v, D, 0, 8 * D)[0])
            gap = D // 3 + 1
            v = d[(d < t - gap // 2) | (d >= t - gap // 2 + gap)]
            self.assertNotIn(t, c.support(v, D, 0, 8 * D)[0])
            days, loss = c.support(v, D, 0, 8 * D)
            self.assertEqual(sum(loss.values()) + (len(days) if len(days) >= 100 else 0), 8 * D)

    def test_nuisance_step_stays_in_Y(self):
        d = np.arange(1500)
        x = np.tile((d >= 700)[:, None] * 3.0, (1, 3))
        residual, y, info = c.fit(d, x, [2, 700])
        self.assertIn(("flanks", 2), info["omitted"])
        np.testing.assert_allclose(residual, 0, atol=1e-9)
        np.testing.assert_allclose(y, x, atol=1e-9)
        self.assertEqual(c.admit([d, d * 2, np.ones(1500)]), [0, 2])

    def test_floor_and_spectrum(self):
        d = np.arange(500)
        x = np.zeros((500, 3))
        self.assertEqual(set(c.floors(d, x)), {1, 7, 30, 90})
        self.assertFalse(c.spectrum(d, x, [0.5])[0].any())
        x[:, 0] = np.sin(d * 2 * np.pi / 7)
        self.assertAlmostEqual(c.spectrum(d, x, [1 / 7])[0][0, 0], 1.0)


class TestSteps(unittest.TestCase):
    def test_partner_unique_and_intersection(self):
        e, s = fixture()
        s["COM1"].work[51200] = "R"
        s["COM1"].bad[1197] = True
        p = c.scan(e, s)
        t, options = c.nominal(p, s)
        opt = options["COM1", 51200]
        self.assertEqual(c.choose([opt, dict(opt, partner="AAAA")])["partner"], "AAAA")
        self.assertNotIn(51200, t)
        scale, v = c.step_search(p, t)
        np.testing.assert_allclose(v[30], c.shifts(p.d, p.Y, t[30]))
        sample = c.match(p, 51200, "COM1", "TEST", t, scale)
        self.assertEqual(len({d["date"] for d in sample["draws"]}), 20)
        for row in sample["draws"]:
            self.assertNotIn(-3, row["mask"])
            self.assertTrue(c.flanks(row["mask"], 0))
        self.assertFalse(c.match(p, 51200, "COM1", "TEST", t[:10], scale)["draws"])
        s["TEST"].work[51200] = "R"
        self.assertIsNone(c.choose(list(c.nominal(p, s)[1].values())))

    def test_isolation_and_reference(self):
        e, s = fixture()
        s["COM1"].work[51200] = "A"
        p = c.scan(e, s)
        for dx, conflict in [(-32, True), (31, True), (32, False), (-33, False)]:
            s["TEST"].seismic = (51200 + dx,)
            self.assertEqual(c.nominal(p, s)[1]["COM1", 51200]["other"], conflict)
        ref = {i: list(range(20)) for i in range(11)}
        ref[0] = [1000] * 20
        self.assertEqual(c.reference(ref, 0), 19)
        self.assertIsNone(c.reference(ref, 0, {i: 2 for i in range(10)}))

    def test_scaled_winner(self):
        x = np.array([[10, 2, 1]] * 5)
        v = c.winner(x, np.array([20, 1, 1]), 50)
        self.assertEqual((v["b"], v["component"], v["S"]), (48, 1, 2))

    def test_logged_control_uses_y(self):
        e, s = fixture()
        p = c.scan(e, s)
        with patch.object(r, "scan", return_value=p) as scan:
            r.logged_control(p, s, 51000, 1e8)
            self.assertTrue(scan.call_args.kwargs["logged"])
            self.assertIs(p.R, p.Y)


class TestAttribution(unittest.TestCase):
    def test_remote_index_matches_direct_search(self):
        e, s = fixture()
        p = c.scan(e, s)
        h = member()
        far = -p.mid[2]
        rows = [
            ("left", far, h.t - 2, 0), ("right", far, h.t + 2, 0),
            ("left", far, h.t, 0), ("left", p.mid[2], h.t, 0),
            ("outside", far, h.t + 3, 0), ("other", far, h.t, 1),
            (e.site, far, h.t, 0), ("near", p.mid[2], h.t, 0),
        ]
        index = c.remote_index(rows)
        for rep in (h, member(h.t + 1), member(component=1)):
            expected = {
                site for site, mid, t, comp in rows
                if comp == rep.c and abs(t - rep.t) <= 2 and site != e.site
                and T.K["radius"] * np.arccos(np.clip(p.mid[2] @ mid, -1, 1)) >= T.K["remote_m"]
            }
            z = c.flags(p, rep, s, 4, index)
            self.assertEqual(z["remote"], sorted(expected))
            self.assertEqual(z["reject"][5], len(expected) >= 3)

    def test_transitive_and_endpoint_touch(self):
        hits = [member(10), member(16), member(22, component=1), member(29)]
        groups = c.episodes(hits[::-1])
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["reps"], [hits[0], hits[2]])
        self.assertEqual(groups[0]["peak"], hits[0])
        self.assertEqual(
            c.episodes([member(i, 90) for i in range(0, 300, 80)])[0]["label"], "merged, unresolved"
        )
        e, _ = fixture()
        joined = c.site_groups([(e, groups[0]), (replace(e, ids=("TEST", "ZZZZ")), groups[0]), (e, groups[1])])
        self.assertEqual(sorted(len(g["members"]) for g in joined), [1, 2])

    def test_shape_half_margin_and_deletion(self):
        for D in [7, 30, 90]:
            d = np.arange(-D, 2 * D)
            d = d[d != 1]
            y = (d / D).clip(0, 1)
            test = c.shape(d, y, member(0, D))
            self.assertFalse(any(test["reject"]))
            self.assertFalse(c.losses(d, (d >= 0).astype(float), 0, D)["passed"])
            self.assertFalse(c.losses(d, d, 0, D)["passed"])
            if D == 7:
                self.assertTrue(c.shape(d[d != 2], y[d != 2], member(0, D))["reject"][0])

    def test_work_seismic_and_quality(self):
        e, s = fixture()
        p = c.scan(e, s)
        h = member()
        a = s["COM1"]
        for dx, work in [(-10, False), (-9, True), (15, True), (16, False)]:
            a.work = {h.t + dx: "other"}
            a.seismic = (h.t + dx,)
            z = c.flags(p, h, s, 4)
            self.assertEqual(z["reject"][3], work)
            self.assertEqual(z["seismic"], work)
        a.work = {}
        a.seismic = (h.t - 365,)
        a.height[1000:] = 0.001
        a.sigma[999] = 0.01
        z = c.flags(p, h, s, 4, [(str(i), -p.mid[2], h.t + 2, h.c) for i in range(3)])
        self.assertTrue(z["preceding"] and z["reject"][3] and z["reject"][5])
        self.assertIn(h.t - 1, z["ends"]["COM1"]["high"])
        a.bad[1000] = True
        self.assertIn("missing", c.flags(c.scan(e, s), h, s, 4)["quality"])

    def test_exclusive_padding(self):
        e, s = fixture()
        for v in s.values():
            v.d = v.d + 6084
        p = c.scan(replace(e, lo=56084, hi=58484), s)
        z = c.flags(p, member(58470), s, 4)
        self.assertIn(4, z["unknown"])
        self.assertIn(8, z["unknown"])
        self.assertIsNone(z["possible_return"])

    def test_every_stop_and_order(self):
        h = member()
        rows = [[], *[[flag(h, i)] for i in range(1, 9)], [flag(h)]]
        audit = c.audit(rows)
        self.assertEqual(sum(v[1] for v in audit["flow"]), len(rows))
        self.assertEqual([c.outcome(v)[0] for v in rows], list(range(10)))
        self.assertEqual(c.outcome([flag(h, 1), flag(member(S=8), 2)])[0], 2)
        self.assertEqual(c.outcome([flag(h, 8, 7, 6)])[0], 6)
        self.assertEqual(c.outcome([flag(h, 4), {"error": "timeout"}])[0], 0)
        self.assertEqual(c.audit([])["flow"][-1], (0, 0, 0))


class TestNull(unittest.TestCase):
    def test_pair_omitted_step_does_not_set_cutoff(self):
        e, s = fixture(1500)
        t = 50750
        s["TEST"].bad[720:730] = True
        s["COM1"].work[t] = "A"

        def peaks():
            p = c.scan(e, s)
            self.assertIn(("flanks", t), p.model["omitted"])
            model = null.noise(s, s[e.site].axes)
            self.assertIn(("step", t), model["signals"]["COM1"][2]["coefficients"])
            maxima = []
            for i in range(1, T.K["repeats"] + 1):
                (q,), _ = null.simulate(model, s, e.site, i, [p])
                maxima.append(min(c.crossings(q, 0), key=c.Hit.order))
            return maxima

        with patch.dict(T.K, repeats=20, cutoff_rank=19):
            reference = null.cutoff([h.S for h in peaks()])
            s["COM1"].x[750:, 0] += 0.016
            observed = c.scan(e, s)
            self.assertGreater(max(h.S for h in c.crossings(observed, 8)), 30)
            simulated = peaks()
            u = null.cutoff([h.S for h in simulated])
            self.assertAlmostEqual(u, reference, places=7)
            self.assertLess(u, 8)
            self.assertLessEqual(sum(h.t == t for h in simulated), 2)

    def test_covariance_and_stream(self):
        e, s = fixture()
        model = null.noise(s, s[e.site].axes)
        np.testing.assert_allclose(np.diag(model["q"].sum(0)), 1)
        np.testing.assert_allclose(model["roots"] @ model["roots"], model["q"], atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(model["q"]).min(), -1e-12)
        p = c.scan(e, s)
        a, lost = null.simulate(model, s, e.site, 1, [p])
        b = null.generate(model, s, e.site, 1)
        np.testing.assert_equal(a[0].raw, c.scan(e, b).raw)
        self.assertFalse(lost)
        p.d = p.d[:-1]
        with self.assertRaises(ArithmeticError):
            null.simulate(model, s, e.site, 1, [p])

    def test_new_clamp_only_loses_combination(self):
        e, s = fixture()
        p = c.scan(e, s)
        for v in s.values():
            v.x *= 1e-8
        with patch.object(null, "generate", return_value=s):
            scans, lost = null.simulate({}, s, e.site, 1, [p])
        self.assertEqual(len(lost), 9)
        self.assertFalse(len(scans[0].exposure()))

    def test_cutoff_and_ties(self):
        self.assertEqual(null.cutoff([1.0] * 190 + [None] * 9), 1)
        self.assertTrue(np.isinf(null.cutoff([1.0] * 189 + [np.nan] * 10)))
        with self.assertRaises(ValueError):
            null.cutoff([5] * 198)
        p = c.scan(*fixture())
        maximum = max(h.S for h in c.crossings(p, 0))
        self.assertFalse(list(c.crossings(p, maximum)))

    def test_adequacy_and_correlations(self):
        self.assertIsNone(null.correlation(np.ones(400), np.arange(400)))
        self.assertIsNone(null.correlation(np.arange(364), np.arange(364)))
        key = ("B1", "tail")
        stats = null.summaries([{key: np.arange(1000)}])
        self.assertEqual(stats[key], (998, 1000))
        self.assertIsNone(stats["B1", "shared"][0])
        self.assertFalse(null.compare({key: (1996, 1000)}, [stats])[key]["breach"])
        self.assertTrue(null.compare({key: (1997, 1000)}, [stats])[key]["breach"])
        k = "all", "episodes"
        self.assertTrue(null.compare({k: (3, 1)}, [{k: (2, 1)}, None])[k]["breach"])
        self.assertIsNone(null.compare({k: (3, 1)}, [None])[k]["breach"])


class TestRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e, cls.s = fixture()
        cls.p = c.scan(cls.e, cls.s)
        cls.where = r.placements([cls.p])[0]["B1", 7, 1]

    def test_zero_bit_for_bit(self):
        p = self.p
        base = r.fingerprint(p, [])
        key = ("B1", 7, 1, "zero", "H", 0)
        row = r.trial(key, self.where, p, self.s, 1e6, (), base)
        self.assertEqual(row["replay"], base)
        self.assertEqual(row["false"], [False] * 3)
        with self.assertRaises(r.IntegrityError):
            r.trial(key, self.where, p, self.s, 1e6, (), "different")

    def test_equal_both_ends_and_designed_sign(self):
        for kind in ["equal", "ramp", "step", "spike", "dropout"]:
            for end in [0, 1]:
                for orient in ["H", "V"]:
                    where = dict(self.where, end=end)
                    changed, _, error = r.perturb(self.p, self.s, where, kind, orient, 16)
                    self.assertLess(error, 1e-10)
                    d, raw, _, _ = c.common(*changed.values(), self.e)
                    if kind == "equal":
                        np.testing.assert_allclose(raw, self.p.raw, atol=1e-10)
                    if kind == "dropout":
                        self.assertEqual(len(d), len(self.p.d) - 3)

    def test_occupied_and_representative(self):
        h = member()
        hits = [h, member(h.t + 1, S=10)]
        g = c.episodes(hits)
        rows = [[flag(g[0]["peak"], 4)]]
        after, checks = r.members(g, rows, h.t, 7)
        empty = [{} for _ in range(7)]
        x = np.array([1.0, 0.0, 0.0])
        self.assertEqual(r.credit(empty, after, checks, x, False)["success"], [True] * 5 + [False] * 2)
        self.assertFalse(any(r.credit(after, after, checks, x, False)["success"]))
        self.assertFalse(any(r.credit(empty, after, checks, -x, False)["success"]))
        self.assertEqual(r.credit(empty, after, checks, x, True)["false"], [True, True, False])
        self.assertFalse(r.members(g, rows, h.t - 4, 7)[0][0])
        self.assertFalse(r.members(g, rows, h.t, 30)[0][0])

    def test_schedule_and_missing_trials(self):
        keys = list(r.schedule())
        self.assertEqual(len(set(keys)), 18750)
        self.assertEqual(sum(k[3] == "ramp" for k in keys), 10500)
        places, _ = r.placements([self.p])
        joined = r.join(keys, {}, places)
        self.assertEqual(len(joined), 18750)
        self.assertEqual(joined["B0", 7, 1, "ramp", "H", 1]["status"], "unplaceable")
        self.assertEqual(joined["B1", 7, 1, "zero", "H", 0]["false"], [None] * 3)
        self.assertFalse(any(joined["B1", 7, 1, "ramp", "H", 1]["success"]))
        with self.assertRaises(ValueError):
            r.join(keys + keys[:1], {}, places)
        with self.assertRaises(ValueError):
            r.join(keys, {"alien": {}}, places)

    def test_curve_and_censoring(self):
        self.assertEqual(r.curve([0] * 7, 50)["limits"], [">64"] * 2)
        self.assertEqual(r.curve([50] * 7, 50)["limits"], ["≤1"] * 2)
        self.assertEqual(r.curve([0, 30, 20, 25, 30, 40, 45], 50)["limits"], [2, 64])
        self.assertEqual(
            r.interval(["≤1"] * 100 + [">64"] * 1800 + [None] * 100, "curve")["bounds"], ["≤1", ">64"]
        )
        self.assertEqual(r.interval([None] * 2000, "curve")["bounds"][1], "unbounded")
        self.assertEqual(r.interval([None] * 2000, "difference")["bounds"], [-1, 1])

    def test_site_bootstrap(self):
        self.assertEqual(r.weights("ABCDE", "A", ("B1", "U", 7), 1), r.weights("EDCBA", "A", ("B1", "U", 7), 1))
        v = np.ones((2, 7, 7, 2))
        w = v.copy()
        w[:, :, :, 0] = 0
        self.assertEqual(r.bootstrap("D", ("B1", 7), 1, {"s": v, None: w})["H", 6], ["≤1", ">64"])
        data = [(s, "A", np.full(20, 5.0), np.ones(20)) for s in range(11)]
        np.testing.assert_equal(r.b_summary(data, {s: 1 for s in range(11)})["combined"], [1, 0, 1])

    def test_decision_all_outcomes_and_band_scope(self):
        cells = {
            (b, D, o): dict(sites=20, complete=True, upper=16.0, a90=64.0, adverse={("step", 2): 5})
            for b in ["B1", "B2"]
            for D in [7, 30]
            for o in "HV"
        }
        loads = {b: dict(rate=0.1, raw_rate=10, share=0.05, complete=True) for b in ["B1", "B2"]}
        self.assertEqual(r.decide(cells, loads, True, True)[0], "Met")
        loads["B1"]["complete"] = False
        self.assertEqual(r.decide(cells, loads, True, True)[0], "Met")
        loads["B2"]["rate"] = 0.11
        self.assertEqual(r.decide(cells, loads, True, True)[0], "Undetermined")
        loads["B1"].update(complete=True, share=0.06)
        self.assertEqual(r.decide(cells, loads, True, True)[0], "Not met")
        self.assertEqual(r.decide(cells, loads, True, False)[0], "Undetermined")


class TestReports(unittest.TestCase):
    def test_generated_network_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(T.K, repeats=9, cutoff_rank=9):
            root = Path(tmp)
            u = T.smoke(root)
            digests = {p.name: T.binding(p) for p in root.glob("*.json")}
            for name in ("A", "B", "D", "E", "trials", "continuation", "audit", "adequacy", "changes"):
                self.assertIn(name + ".json", digests)
            self.assertEqual(T.read(root / "reconciliation.json")["loaded"], 6)
            self.assertEqual(u, max(T.read(root / "calibration.json")["maxima"]))
            self.assertTrue(0 < u < 8)
            self.assertIn(str(("A2", 50750)), T.read(root / "changes.json")["selected"])
            omitted = T.read(root / "adequacy.json")["omitted_steps"]["B1"]
            self.assertEqual(omitted, dict(count=1, dates={str(("A0", "B0")): [50750]}, episodes=1))
            audit = T.read(root / "audit.json")["1_0"]["all"]
            groups = T.read(root / "outcomes_1_0.json")
            stops = T.Counter(g["row"] for pair in groups.values() for g in pair)
            self.assertEqual(stops[0], 0)
            self.assertGreater(stops[1], 0)
            self.assertTrue(any(g["row"] == 9 and g["start"] <= 50400 < g["end"]
                                for g in groups[str(("A1", "B1"))]))
            self.assertEqual([row[1] for row in audit["flow"]], [stops[i] for i in range(10)])
            self.assertEqual(audit["raw"], sum(stops.values()))
            self.assertEqual(audit["flow"][-1][-1], 0)
            self.assertEqual(T.read(root / "E.json")["summary"][str(("B1", 0))]["raw"], audit["raw"])
            self.assertTrue(T.read(root / "continuation.json")["integrity"])
            self.assertEqual(T.smoke(root), u)
            self.assertEqual(digests, {p.name: T.binding(p) for p in root.glob("*.json")})

    def test_small_floor_group_alongside_ten_sites(self):
        scans, floors, output = {}, {}, {}
        e, s = fixture(1200)
        p = c.scan(e, s)
        for i in range(10):
            ids = ("A" + str(i), "B" + str(i))
            scans[ids] = replace(p, edge=replace(e, site=ids[0], ids=ids))
            groups = {"R": {1: np.ones(3)}}
            if i < 9:
                groups["epoch_unknown"] = {1: np.ones(3)}
            floors[ids] = dict(floors=groups, spectra={})
        with patch.object(T, "samples", side_effect=lambda _, a, b, d: [r.bootstrap(a, b, 1, d)]):
            T.report_ab(None, scans, floors, {}, T.defaultdict(list), {}, {}, output.__setitem__)
        cell = ("B1", "E", 1)
        small = output["A"][cell, "epoch_unknown"]
        self.assertEqual((small["sites"], small["primary"], small["intervals"]), (9, 1, [None, None]))
        self.assertEqual(output["A"][cell, "R"]["intervals"][0]["bounds"], [1, 1])


class TestWorkers(unittest.TestCase):
    def test_resume_corruption_and_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "journal.sqlite"
            j = T.Journal(file, {"test": 1})
            j.start("trial", 1)
            j.finish("trial", 1, [1], None, 1)
            j.start("trial", 2)
            j.db.close()
            j = T.Journal(file, {"test": 1})
            self.assertEqual(j.get("trial", 1), (True, [1]))
            self.assertEqual(j.get("trial", 2), (True, None))
            self.assertEqual(j.get("trial", 3), (False, None))
            j.db.execute("UPDATE jobs SET digest='bad' WHERE k='1'")
            self.assertEqual(j.get("trial", 1), (True, None))
            self.assertEqual(len(j.failures()), 2)
            j.db.close()

    def test_timeout_and_dead_worker(self):
        pool = T.Pool(workers=1, timeout=0.1)
        try:
            self.assertEqual(pool.map("slow", time.sleep, [(1, (2,))]), {1: None})
            self.assertEqual(pool.map("dead", os._exit, [(2, (1,))]), {2: None})
            self.assertEqual(pool.map("ok", abs, [(3, (-9,))]), {3: 9})
            self.assertEqual(len(pool.errors), 2)
        finally:
            pool.close()


class TestEquivalence(unittest.TestCase):
    def test_calendar_reference(self):
        random = c.rng("mask")
        d = np.arange(1200)
        d = d[(random.random(len(d)) > 0.11) & ((d < 500) | (d > 540))]
        for D in T.K["durations"]:
            actual, _ = c.support(d, D, 0, 1200)
            expected = []
            for t in range(D, 1200 - 2 * D + 1):
                for seg in (d[d < 500], d[d > 540]):
                    if c.supported(seg, t - D, D):
                        expected.append(t)
            np.testing.assert_equal(actual, expected)

    def test_step_loss_and_earliest_tie(self):
        d = np.array([0, 1, 3, 6, 9, 10, 11, 12])
        y = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0])
        v = c.losses(d, y, 3, 7)
        expected = min((c.lad((d >= b).astype(float), y), b) for b in range(2, 12))
        self.assertEqual((v["step"], v["b"]), expected)
        self.assertEqual(v["b"], 4)

    def test_null_storage_keeps_every_crossing(self):
        e, s = fixture()
        p = c.scan(e, s)
        model = null.noise(s, s[e.site].axes)
        full = T.site_task(model, s, e.site, 1, [p], None)
        bound = 2.0
        compact = T.site_task(model, s, e.site, 1, [p], bound)
        self.assertEqual(full[1], compact[1])
        self.assertEqual(c.episodes(c.crossings(full[2][0], bound)), c.episodes(compact[2][0][2]))
        for k, x in full[0].items():
            np.testing.assert_equal(x, compact[0][k])

    def test_return_and_recurrence(self):
        e, s = fixture(3600)
        p = c.scan(e, s)
        h = member(51800)
        w = p.windows[7]
        for j in [-1, 1]:
            z = c.anniversary(h.t, j)
            w["C"][w["t"].searchsorted(z), 0] = 2
        p.R[(p.d >= h.t + 14) & (p.d < h.t + 21), 0] = 0
        result = c.flags(p, h, s, 4)
        self.assertTrue(result["reject"][6])
        self.assertTrue(result["possible_return"])

    def test_no_flag_credit_from_another_representative(self):
        main = member()
        secondary = member(component=1, S=8)
        g = c.episodes([main, secondary])
        rows = [[flag(main, 1), flag(secondary)]]
        self.assertEqual(c.outcome(rows[0])[0], 9)
        after, checks = r.members(g, rows, main.t, main.D)
        self.assertFalse(r.credit([{}] * 7, after, checks, np.array([1.0, 0.0, 0.0]), False)["success"][-1])

    def test_subject_to_common_failure_counts(self):
        e, s = fixture()
        p = c.scan(e, s)
        frame, _ = r.placements([p])
        keys = list(r.schedule())
        trials = r.join(keys, {}, frame)
        output = {}
        T.report_de(None, T.defaultdict(dict), trials, set(), True, True, output.__setitem__)
        cell = output["D"]["B1", 7]
        self.assertTrue(all(v["adverse"] == 50 for v in cell["confusion"].values()))
        self.assertTrue((output["D"]["B1", 7, "V"]["curves"][6]["misses"] == 50).all())
        self.assertEqual(output["continuation"]["reading"], "Undetermined")

    def test_site_reference_bootstrap_keeps_multiplicity(self):
        data = [(i, "A", np.full(20, i), np.arange(i, i + 20)) for i in range(12)]
        weights = {i: i + 1 for i in range(12)}
        expected = []
        for i, k, real, sham in data:
            u = c.reference({j: v for j, _, _, v in data}, i, weights)
            expected.extend([[(real > u).mean(), (sham > u).mean()]] * weights[i])
        np.testing.assert_allclose(r.b_summary(data, weights)["A"][:2], np.mean(expected, 0))
