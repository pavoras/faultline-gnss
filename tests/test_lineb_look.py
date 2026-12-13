"""Tests for the Line B look (faultline.lineb_look): per-event score and its
null, the upper bound and its coverage, the pre-registration gate, the end
day of a real window, the guard rule, and the diagnostics."""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import lineb_look as lk  # noqa: E402
from faultline import lineb_power as lp  # noqa: E402


class ScoreTest(unittest.TestCase):
    def test_score_on_lattice(self):
        rng = np.random.default_rng(1)
        for k in (6, 11, 20):
            lev = lk.drop_average_levels(k)
            c = rng.normal(size=k)
            for x in rng.normal(size=20):
                n = int(np.sum(c < x))
                self.assertAlmostEqual(lk.drop_average_score(x, c), lev[n], places=12)

    def test_score_is_mean_of_single_drop_scores(self):
        from scipy.stats import norm
        rng = np.random.default_rng(2)
        c = rng.normal(size=9)
        x = 0.3
        single = []
        for d in range(9):
            rest = np.delete(c, d)
            single.append(norm.ppf((np.sum(rest < x) + 0.5) / 9))
        self.assertAlmostEqual(lk.drop_average_score(x, c), float(np.mean(single)), places=12)

    def test_null_uniform_on_levels(self):
        rng = np.random.default_rng(3)
        k, n = 7, 40000
        lev = lk.drop_average_levels(k)
        z = np.array([lk.drop_average_score(v[0], v[1:]) for v in rng.normal(size=(n, k + 1))])
        idx = np.array([np.argmin(np.abs(lev - x)) for x in z])
        freq = np.bincount(idx, minlength=k + 1) / n
        self.assertTrue(np.all(np.abs(freq - 1.0 / (k + 1)) < 0.01))
        self.assertAlmostEqual(float(np.mean(lev)), 0.0, places=12)

    def test_stack_null_and_p_values(self):
        rng = np.random.default_rng(4)
        null = lk.stack_null([6, 10, 20], [0.2, 0.3, 0.5], 200000, rng)
        self.assertLess(abs(np.mean(null)), 0.01)
        up, lo = lk.p_values(np.inf, null)
        self.assertAlmostEqual(up, 1.0 / (len(null) + 1))
        up, lo = lk.p_values(-np.inf, null)
        self.assertAlmostEqual(up, 1.0)
        self.assertAlmostEqual(lo, 1.0 / (len(null) + 1))

    def test_ties_count_half(self):
        c = np.array([0.0, 1.0, 1.0, 2.0])
        # x ties two controls: average over drops of Phi^-1((n_less + n_tie/2 + 1/2)/K)
        from scipy.stats import norm
        vals = []
        for d in range(4):
            r = np.delete(c, d)
            vals.append(norm.ppf((np.sum(r < 1.0) + 0.5 * np.sum(r == 1.0) + 0.5) / 4))
        self.assertAlmostEqual(lk.drop_average_score(1.0, c), float(np.mean(vals)), places=12)


def synthetic_event(rng, k, levels, phi_true, sd):
    """K controls with columns plain + injected levels (response 1), and a
    real window carrying phi_true."""
    e = rng.normal(scale=sd, size=k)
    ph = np.column_stack([e] + [e + lev for lev in levels])
    x = phi_true + rng.normal(scale=sd)
    return ph, x


class BoundTest(unittest.TestCase):
    def setUp(self):
        self.s = lp.PowerSettings(shapes=("ramp",), phi_levels=tuple(10.0 ** (-1 + 0.25 * j) for j in range(13)))
        self.labels = lp.column_labels(self.s, mismatch=False)
        self.cols, self.levels = lk.columns_for(self.labels, "base", "ramp")

    def test_columns_for(self):
        self.assertEqual(len(self.cols), 13)
        self.assertTrue(np.all(np.diff(self.levels) > 0))

    def test_upper_bound_interpolation(self):
        lev = np.array([0.1, 1.0, 10.0])
        self.assertTrue(np.isnan(lk.upper_bound(lev, [0.9, 0.5, 0.2], 0.05)))
        self.assertEqual(lk.upper_bound(lev, [0.01, 0.0, 0.0], 0.05), 0.1)
        b = lk.upper_bound(lev, [0.9, 0.5, 0.0], 0.05)
        self.assertAlmostEqual(np.log10(b), 0.0 + 0.45 / 0.5, places=10)

    def _bound(self, rng, phi_true, n_ev=5, k=12, sd=1.0, n_draws=2000):
        phs, xs = zip(*[synthetic_event(rng, k, self.levels, phi_true, sd) for _ in range(n_ev)])
        sh = np.full(n_ev, 1.0 / n_ev)
        zm = [lp.loo_rank_z(ph) for ph in phs]
        z_obs = float(np.sum(lk.stouffer_weights(sh) * [lk.drop_average_score(x, ph[:, 0]) for ph, x in zip(phs, xs)]))
        f = lk.exclusion_curve(zm, sh, self.cols, z_obs, n_draws, rng)
        return lk.upper_bound(self.levels, f, 0.05), phs, xs, sh, zm, z_obs

    def test_coverage(self):
        rng = np.random.default_rng(5)
        for phi_true in (0.0, 1.0, 3.0):
            miss = 0
            n = 200
            for _ in range(n):
                b = self._bound(rng, phi_true)[0]
                if np.isfinite(b) and b < phi_true:
                    miss += 1
            self.assertLessEqual(miss / n, 0.08, "coverage fails at phi %g" % phi_true)

    def test_bound_falls_with_lower_statistic(self):
        rng = np.random.default_rng(6)
        _, phs, xs, sh, zm, z_obs = self._bound(rng, 0.0)
        f_lo = lk.exclusion_curve(zm, sh, self.cols, z_obs - 1.0, 4000, np.random.default_rng(0))
        f_hi = lk.exclusion_curve(zm, sh, self.cols, z_obs + 1.0, 4000, np.random.default_rng(0))
        self.assertTrue(np.all(f_lo <= f_hi + 1e-12))

    def test_power_constrained(self):
        rng = np.random.default_rng(7)
        _, phs, xs, sh, zm, z_obs = self._bound(rng, 0.0)
        med = float(np.median(lk.stack_null([12] * 5, sh, 100000, rng)))
        b = lk.bound_summary(zm, sh, self.labels, -10.0, med, 0.05, 2000, rng)
        self.assertEqual(b["reported"], max(b["observed"], b["expected"]))
        self.assertGreaterEqual(b["reported"], b["expected"])
        self.assertLessEqual(b["observed"], b["expected"])

    def test_loo_groups(self):
        rng = np.random.default_rng(9)
        ph = rng.normal(size=(8, 4))
        np.testing.assert_allclose(lk.loo_rank_z_groups(ph, np.arange(8)), lp.loo_rank_z(ph))
        idx = np.array([0, 0, 1, 2, 3, 4, 5, 6])
        z = lk.loo_rank_z_groups(ph[idx], idx)
        # row 0 and its copy row 1 rank against the same 7 other rows only
        np.testing.assert_allclose(z[0], z[1])
        np.testing.assert_allclose(z[0], lp.loo_rank_z(ph[:7])[0])

    def test_bootstrap_runs(self):
        rng = np.random.default_rng(8)
        _, phs, xs, sh, zm, z_obs = self._bound(rng, 1.0)
        bo, br = lk.bootstrap_bound(list(phs), list(xs), sh, self.labels, 0.0, 0.05, 20, 500, rng)
        self.assertEqual(len(bo), 20)
        ok = np.isfinite(bo) & np.isfinite(br)
        self.assertTrue(np.all(br[ok] >= bo[ok]))


def _git(repo, *args):
    subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
                   + list(args), check=True, capture_output=True)


class GateTest(unittest.TestCase):
    def setUp(self):
        self.repo = tempfile.mkdtemp()
        _git(self.repo, "init", "-q")
        with open(os.path.join(self.repo, "code.py"), "w") as f:
            f.write("x = 1\n")
        _git(self.repo, "add", "code.py")
        _git(self.repo, "commit", "-q", "-m", "code")
        os.makedirs(os.path.join(self.repo, "prereg"))
        self.rel = "prereg/p.md"
        with open(os.path.join(self.repo, self.rel), "w") as f:
            f.write("fixed\n")

    def test_untracked_refused(self):
        with self.assertRaises(lk.GateError):
            lk.git_gate(self.repo, [self.rel])

    def test_staged_only_refused(self):
        _git(self.repo, "add", self.rel)
        with self.assertRaises(lk.GateError):
            lk.git_gate(self.repo, [self.rel])

    def test_committed_passes_then_dirty_refused(self):
        _git(self.repo, "add", self.rel)
        _git(self.repo, "commit", "-q", "-m", "prereg")
        tok = lk.git_gate(self.repo, [self.rel])
        self.assertEqual(len(tok.head), 40)
        self.assertEqual(tok.prereg_sha256[self.rel], lk.sha256_file(os.path.join(self.repo, self.rel)))
        lk.check_token(tok)
        with open(os.path.join(self.repo, self.rel), "a") as f:
            f.write("changed\n")
        with self.assertRaises(lk.GateError):
            lk.git_gate(self.repo, [self.rel])
        _git(self.repo, "checkout", "--", self.rel)
        lk.git_gate(self.repo, [self.rel])
        with open(os.path.join(self.repo, "stray.txt"), "w") as f:
            f.write("x\n")
        with self.assertRaises(lk.GateError):
            lk.git_gate(self.repo, [self.rel])

    def test_code_commit_bound(self):
        _git(self.repo, "add", self.rel)
        _git(self.repo, "commit", "-q", "-m", "prereg")
        c1 = subprocess.run(["git", "-C", self.repo, "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
        lk.git_gate(self.repo, [self.rel], code_commit=c1, code_paths=("code.py",))
        with open(os.path.join(self.repo, "notes.txt"), "w") as f:
            f.write("ledger\n")
        _git(self.repo, "add", "notes.txt")
        _git(self.repo, "commit", "-q", "-m", "ledger")
        lk.git_gate(self.repo, [self.rel], code_commit=c1, code_paths=("code.py",))
        with open(os.path.join(self.repo, "code.py"), "w") as f:
            f.write("x = 2\n")
        _git(self.repo, "commit", "-q", "-am", "code change")
        with self.assertRaises(lk.GateError):
            lk.git_gate(self.repo, [self.rel], code_commit=c1, code_paths=("code.py",))
        _git(self.repo, "checkout", "-q", "--orphan", "other")
        _git(self.repo, "commit", "-q", "-m", "orphan")
        with self.assertRaises(lk.GateError):  # registered commit not an ancestor
            lk.git_gate(self.repo, [self.rel], code_commit=c1, code_paths=("code.py",))

    def test_remote_required(self):
        _git(self.repo, "add", self.rel)
        _git(self.repo, "commit", "-q", "-m", "prereg")
        with self.assertRaises(lk.GateError):
            lk.git_gate(self.repo, [self.rel], require_remote=True)
        remote = tempfile.mkdtemp()
        _git(remote, "init", "-q", "--bare")
        _git(self.repo, "remote", "add", "origin", remote)
        _git(self.repo, "push", "-q", "origin", "HEAD:refs/heads/main")
        _git(self.repo, "fetch", "-q", "origin")
        lk.git_gate(self.repo, [self.rel], require_remote=True)

    def test_no_token_no_real_window(self):
        with self.assertRaises(lk.GateError):
            lk.check_token(None)
        with self.assertRaises(lk.GateError):
            lk.real_window_estimate(object(), None, 7, 0, None, None, None, None, None, None, None, None, None,
                                    None)


class RunRecordTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.log = lk.RunLog(os.path.join(self.d, "run.jsonl"))
        self.out = os.path.join(self.d, "out")

    def test_single_run(self):
        self.log.append("invoked", head="h")
        lk.claim_output(self.out, self.log)
        self.assertTrue(os.path.isdir(self.out))
        with self.assertRaises(lk.GateError):  # folder exists now
            lk.claim_output(self.out, self.log)
        os.rmdir(self.out)
        self.log.append("result", head="h")
        with self.assertRaises(lk.GateError):  # a result is recorded
            lk.claim_output(self.out, self.log)
        self.assertEqual([e["event"] for e in self.log.entries()], ["invoked", "result"])
        other = lk.RunLog(self.log.path)
        other.append("invoked", head="h2")
        self.assertEqual(len(self.log.entries()), 3)  # appended, nothing lost

    def test_release_empty_output(self):
        lk.claim_output(self.out, self.log)
        self.assertTrue(lk.release_output(self.log))
        self.assertFalse(os.path.exists(self.out))
        lk.claim_output(self.out, self.log)
        lk.write_new(os.path.join(self.out, "look.json"), "{}\n")
        self.assertFalse(lk.release_output(self.log))  # a folder with a file is kept
        self.assertTrue(os.path.exists(os.path.join(self.out, "look.json")))

    def test_empty_existing_folder_refused(self):
        os.makedirs(self.out)
        with self.assertRaises(lk.GateError):
            lk.claim_output(self.out, self.log)

    def test_no_overwrite(self):
        p = os.path.join(self.d, "look.txt")
        lk.write_new(p, "a\n")
        with self.assertRaises(FileExistsError):
            lk.write_new(p, "b\n")
        with open(p) as f:
            self.assertEqual(f.read(), "a\n")

    def test_checked_cache(self):
        mjd = np.arange(10, dtype=np.int64)
        pos = np.ones((10, 3))
        data = {"AAAA": (mjd, pos), "CCCC": None}

        class C:
            def get(self, n):
                return data.get(n)

        reg = {"AAAA": lk.digest_arrays(mjd, pos), "CCCC": "missing", "BBBB": "x"}
        cc = lk.CheckedCache(C(), reg)
        self.assertIs(cc.get("AAAA")[0], mjd)
        self.assertIsNone(cc.get("CCCC"))
        with self.assertRaises(lk.GateError):  # registered digest differs
            cc.get("BBBB")
        with self.assertRaises(lk.GateError):  # not registered
            cc.get("DDDD")
        data["EEEE"] = (mjd, pos * 2)
        reg["EEEE"] = lk.digest_arrays(mjd, pos)
        with self.assertRaises(lk.GateError):  # changed series
            cc.get("EEEE")
        self.assertEqual(set(cc.seen), {"AAAA", "CCCC"})


class WindowTest(unittest.TestCase):
    def test_real_end_day(self):
        ev = lp.Event(id="a", mjd=53000 + 2.45 / 24, lat=0, lon=0, depth_km=10, mag=6.5)
        self.assertEqual(lk.real_end_day(ev, 6.0), 52999)
        ev = lp.Event(id="a", mjd=53000.5, lat=0, lon=0, depth_km=10, mag=6.5)
        self.assertEqual(lk.real_end_day(ev, 6.0), 53000)
        self.assertEqual(lk.real_end_day(ev, 0.0), 53000)

    def _setup(self):
        s = lp.PowerSettings()
        table = lp.StationTable(np.array(["AAAA"]), np.array([0.0]), np.array([0.0]), np.array([50000]),
                                np.array([58000]), np.array([8000]))
        own = 55000.3

        def loader(name, start=None, end=None):
            rng = np.random.default_rng(0)
            mjd = np.arange(54000, 55000)
            arr = np.zeros(len(mjd), dtype=[("mjd", "i8"), ("east", "f8"), ("north", "f8"), ("up", "f8"),
                                            ("bad_sigma", "?")])
            arr["mjd"] = mjd
            for c in ("east", "north", "up"):
                arr[c] = 1e-3 * rng.normal(size=len(mjd))
            return arr, {}

        cache = lp.StationCache(loader=loader)
        screen = lp.Screen(t=np.array([own]), mag=np.array([6.5]), lat=np.array([0.1]), lon=np.array([0.1]),
                           guard=np.array([True]))
        return s, table, cache, screen, own

    def test_guard_and_own_event(self):
        s, table, cache, screen, own = self._setup()
        d, why = lk.plain_measures(np.array([0]), 55000, 7, table, None, screen, cache, s, guard=True)
        self.assertTrue(np.isnan(d[0, 0]))
        self.assertEqual(why, {"guard": 1})
        d, why = lk.plain_measures(np.array([0]), 55000, 7, table, None, screen, cache, s, guard=True, own_mjd=own)
        self.assertTrue(np.all(np.isfinite(d[0])))
        d2, _ = lk.plain_measures(np.array([0]), 55000, 7, table, None, screen, cache, s, guard=False)
        np.testing.assert_array_equal(d, d2)

    def test_lock_refused(self):
        s, table, cache, screen, own = self._setup()
        with self.assertRaises(RuntimeError):
            lk.plain_measures(np.array([0]), 58484, 7, table, None, screen, cache, s, guard=True)


class DiagnosticsTest(unittest.TestCase):
    def test_translation_share(self):
        sig = np.ones((4, 3))
        a = np.ones(4)
        g = np.tile([1.0, 2.0, 0.5], (4, 1))
        self.assertAlmostEqual(lk.translation_share(g, sig, a), 1.0)
        g = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float)
        self.assertAlmostEqual(lk.translation_share(g, sig, a), 0.0)
        g = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], float)
        self.assertAlmostEqual(lk.translation_share(g, sig, a), 0.25)
        sig2 = sig.copy()
        sig2[1:] = np.nan
        self.assertAlmostEqual(lk.translation_share(g, sig2, a), 1.0)

    def test_azimuth_gap(self):
        self.assertAlmostEqual(lk.azimuth_gap_deg(0, 0, [1, 0, -1, 0], [0, 1, 0, -1]), 90.0, places=3)
        self.assertAlmostEqual(lk.azimuth_gap_deg(0, 0, [1], [0]), 360.0, places=6)

    def test_pair_conflicts(self):
        items = [{"id": "a", "span": (0, 100), "stations": {"X", "Y"}, "share": 0.5, "mjd": 100},
                 {"id": "b", "span": (50, 150), "stations": {"Y"}, "share": 0.2, "mjd": 150},
                 {"id": "c", "span": (50, 150), "stations": {"Z"}, "share": 0.1, "mjd": 150},
                 {"id": "d", "span": (200, 300), "stations": {"X"}, "share": 0.1, "mjd": 300}]
        pairs, drop = lk.pair_conflicts(items)
        self.assertEqual(pairs, [("a", "b")])
        self.assertEqual(drop, ["b"])
        items[1]["share"] = 0.5
        self.assertEqual(lk.pair_conflicts(items)[1], ["b"])

    def test_fractions(self):
        g = np.array([[1, 0, 0], [0, 2, 0]], float)
        sig = np.ones((2, 3))
        info = lk.station_information(g, sig)
        np.testing.assert_allclose(info, [1, 4])
        self.assertAlmostEqual(lk.information_fraction([True, False], info, np.ones(2)), 0.2)
        self.assertAlmostEqual(lk.nominal_fraction([False, True], g), 0.8)


if __name__ == "__main__":
    unittest.main()
