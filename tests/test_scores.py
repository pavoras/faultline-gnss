"""Tests for the rank-based normal scores and the shared-volatility diagnostic (faultline.scores)."""
import importlib
import json
import os
import sys
import tempfile
import unittest

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from faultline import network_stage as ns  # noqa: E402
from faultline import scores as sc  # noqa: E402


def field(seed=1, n_sites=7, n_times=200, gaps=0.2):
    rng = np.random.default_rng(seed)
    a = (rng.standard_t(3, size=(n_sites, n_times)) * rng.uniform(0.5, 3.0, n_sites)[:, None]).astype(np.float32)
    a[rng.random(a.shape) < gaps] = np.nan
    return a


class TestSiteScores(unittest.TestCase):
    def test_values_of_a_site(self):
        a = np.array([[3.0, np.nan, 1.0, 2.0] + [10.0 + i for i in range(30)]], dtype=np.float32)
        s = sc.normal_scores_array(a, "site")
        self.assertEqual(s.dtype, np.float32)
        n = 33
        self.assertTrue(np.isnan(s[0, 1]))                            # a gap stays a gap, and is not counted
        self.assertAlmostEqual(float(s[0, 2]), ndtri(0.5 / n), places=5)       # the smallest value: rank 1
        self.assertAlmostEqual(float(s[0, 0]), ndtri(2.5 / n), places=5)       # rank 3
        self.assertAlmostEqual(float(s[0, -1]), ndtri(1 - 0.5 / n), places=5)  # the largest
        self.assertGreater(float(s[0, -1]), 0)

    def test_equal_to_ranks_of_each_row_and_clipped_at_3(self):
        a = field(n_times=1500)                                       # ndtri(1 - 0.5 / n) > 3 for n > 740
        s = sc.normal_scores_array(a, "site")
        for i in range(a.shape[0]):
            v = np.isfinite(a[i])
            np.testing.assert_array_equal(np.isfinite(s[i]), v)
            r = rankdata(a[i][v])
            want = np.clip(ndtri((r - 0.5) / v.sum()), -3, 3)
            np.testing.assert_allclose(s[i][v], want, rtol=1e-6, atol=1e-6)
        self.assertEqual(float(np.nanmax(s)), 3.0)
        self.assertEqual(float(np.nanmin(s)), -3.0)

    def test_order_within_a_site_is_kept_and_scale_is_removed(self):
        a = field()
        s = sc.normal_scores_array(a, "site")
        b = a.copy()
        b[2] = 100.0 * b[2] + 7.0                                     # an increasing map of one site
        b[4] = np.exp(b[4])
        np.testing.assert_array_equal(sc.normal_scores_array(b, "site"), s)
        for i in range(a.shape[0]):
            v = np.isfinite(a[i])
            order = np.argsort(a[i][v], kind="stable")
            self.assertTrue((np.diff(s[i][v][order]) >= 0).all())

    def test_ties_get_the_mean_rank(self):
        a = np.array([[8.0, 8.0, 8.0, -8.0] + list(np.linspace(-1, 1, 36))], dtype=np.float32)
        s = sc.normal_scores_array(a, "site")
        n = 40
        self.assertEqual(float(s[0, 0]), float(s[0, 1]))
        self.assertEqual(float(s[0, 1]), float(s[0, 2]))
        self.assertAlmostEqual(float(s[0, 0]), ndtri((39.0 - 0.5) / n), places=5)   # ranks 38, 39, 40
        self.assertAlmostEqual(float(s[0, 3]), ndtri(0.5 / n), places=5)

    def test_sites_with_too_few_values_are_not_scored(self):
        a = field(n_times=60, gaps=0.0)
        a[1, :31] = np.nan                                            # 29 values left
        a[3, :30] = np.nan                                            # 30 values left
        a[5, :] = np.nan
        s = sc.normal_scores_array(a, "site")
        self.assertTrue(np.isnan(s[1]).all())
        self.assertEqual(int(np.isfinite(s[3]).sum()), 30)
        self.assertTrue(np.isnan(s[5]).all())
        s10 = sc.normal_scores_array(a, "site", min_values=10)
        self.assertEqual(int(np.isfinite(s10[1]).sum()), 29)

    def test_blocks_in_place_and_memory_maps(self):
        a = field(n_sites=23)
        s = sc.normal_scores_array(a, "site")
        np.testing.assert_array_equal(sc.normal_scores_array(a, "site", rows=4), s)
        with tempfile.TemporaryDirectory() as tmp:
            m = np.lib.format.open_memmap(os.path.join(tmp, "a.npy"), mode="w+", dtype=np.float32, shape=a.shape)
            m[:] = a
            got = sc.normal_scores_array(m, "site", out=m, rows=5)
            self.assertIs(got, m)
            np.testing.assert_array_equal(np.asarray(m), s)
            del m, got
        b = a.copy()
        sc.normal_scores_array(b, "site", out=b, rows=3)
        np.testing.assert_array_equal(b, s)

    def test_three_components_and_none(self):
        arrays = [field(seed=s) for s in (1, 2, 3)]
        got = sc.normal_scores(arrays, "site")
        for a, g in zip(arrays, got):
            np.testing.assert_array_equal(g, sc.normal_scores_array(a, "site"))
        same = sc.normal_scores(arrays, "none")
        for a, g in zip(arrays, same):
            np.testing.assert_array_equal(g, a)
            self.assertIsNot(g, a)
        with self.assertRaises(ValueError):
            sc.normal_scores(arrays, "rank")


class TestPooledScores(unittest.TestCase):
    def test_one_map_for_all_scored_sites(self):
        a = field(n_sites=9, n_times=300)
        a[4, :280] = np.nan                                           # too few values: not scored, not pooled
        s = sc.normal_scores_array(a, "pooled")
        keep = np.isfinite(a)
        keep[4] = False
        r = rankdata(a[keep])
        want = np.clip(ndtri((r - 0.5) / keep.sum()), -4, 4)
        np.testing.assert_allclose(s[keep], want, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(np.isfinite(s), keep)
        np.testing.assert_array_equal(sc.normal_scores_array(a, "pooled", rows=2), s)
        b = a.copy()
        sc.normal_scores_array(b, "pooled", out=b, rows=4)
        np.testing.assert_array_equal(b, s)

    def test_sites_keep_their_differences_and_the_clip_is_4(self):
        rng = np.random.default_rng(5)
        a = rng.standard_normal((40, 2000)).astype(np.float32)
        a[0] *= 10.0                                                  # one wide site
        s = sc.normal_scores_array(a, "pooled")
        self.assertEqual(float(np.nanmax(s)), 4.0)                    # 80,000 values: ndtri(1 - 0.5 / N) > 4
        self.assertGreater(float(np.abs(s[0]).mean()), 2 * float(np.abs(s[1:]).mean()))
        site = sc.normal_scores_array(a, "site")
        self.assertAlmostEqual(float(np.abs(site[0]).mean()), float(np.abs(site[1]).mean()), places=6)

    def test_ties_across_sites(self):
        a = np.tile(np.linspace(-2, 2, 40, dtype=np.float32), (3, 1))
        a[:, 0] = 8.0
        s = sc.normal_scores_array(a, "pooled")
        self.assertEqual(len(np.unique(s[:, 0])), 1)
        np.testing.assert_array_equal(s[0], s[1])
        n = a.size
        self.assertAlmostEqual(float(s[0, 0]), ndtri((n - 1 - 0.5) / n), places=5)   # ranks n-2, n-1, n


class TestSharedVolatility(unittest.TestCase):
    def test_pairs(self):
        members = np.array([[0, 1, 2], [1, 0, -1], [2, 1, 0]])
        np.testing.assert_array_equal(sc.neighbour_pairs(members), [[0, 1], [0, 2], [1, 0], [2, 1], [2, 0]])

    def test_zero_for_a_gaussian_copula_positive_for_a_shared_scale(self):
        rng = np.random.default_rng(3)
        n_pairs, n_t = 200, 2000
        common = rng.standard_normal((n_pairs, n_t))
        x = 0.8 * common + 0.6 * rng.standard_normal((n_pairs, n_t))
        y = 0.8 * common + 0.6 * rng.standard_normal((n_pairs, n_t))
        u = np.vstack([x, y])
        pairs = np.column_stack([np.arange(n_pairs), n_pairs + np.arange(n_pairs)])
        got = sc.shared_volatility(u, pairs)
        self.assertEqual(got["n_pairs"], n_pairs)
        self.assertAlmostEqual(got["mean_corr"], 0.64, delta=0.01)
        self.assertAlmostEqual(got["E"], 0.0, delta=0.01)
        scale = np.sqrt(3.0 / rng.chisquare(3.0, size=(n_pairs, n_t)))   # shared by the two sites of a pair
        g = rng.standard_normal((2 * n_pairs, n_t)) * np.vstack([scale, scale])
        v = sc.normal_scores_array(g, "site", min_values=10)
        got = sc.shared_volatility(v, pairs)
        self.assertAlmostEqual(got["mean_corr"], 0.0, delta=0.01)
        self.assertGreater(got["E"], 0.1)

    def test_common_times_and_the_minimum(self):
        rng = np.random.default_rng(4)
        u = rng.standard_normal((3, 100))
        u[1, :50] = np.nan
        u[2, :80] = np.nan
        got = sc.shared_volatility(u, np.array([[0, 1], [0, 2]]))
        self.assertEqual(got["n_pairs"], 1)                           # 20 common values are too few
        self.assertTrue(np.isnan(got["e"][1]))
        a, b = u[0, 50:], u[1, 50:]
        want = np.corrcoef(a * a, b * b)[0, 1] - np.corrcoef(a, b)[0, 1] ** 2
        self.assertAlmostEqual(got["E"], want, places=12)
        self.assertEqual(sc.shared_volatility(u, np.array([[0, 2]]), min_common=10)["n_pairs"], 1)
        self.assertTrue(np.isnan(sc.shared_volatility(u, np.array([[1, 2]]))["E"]))

    def test_reference_values_of_the_noise_models(self):
        """The values on which D019 rests (lag-120 grid of 304 times, regional neighbours of the
        400-site coverage, noise models of the reference check): M1 -0.016, M2 -0.067, M6 with
        30 / 10 / 3 degrees of freedom +0.004 / +0.051 / +0.184."""
        scripts = os.path.abspath(os.path.join(ROOT, "scripts"))
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        chk = importlib.import_module("lineA_reference_check")
        cov = importlib.import_module("synthetic_coverage")
        sites = ns.Sites(*cov.site_positions())
        pairs = sc.neighbour_pairs(ns.build_neighbourhoods(sites.xyz)["regional"].members)

        def e_of(noise, rdf, n):
            m = chk.NoiseModel(sites.xyz, [1100.0, 100.0], [0.45, 0.10], 0.0, noise=noise, regional_tail_df=rdf)
            out = []
            for r in range(n):
                regional = m.regional_scale(304, np.random.default_rng([26, r]))
                x = m.component(304, 4, np.random.default_rng([24, r]), regional=regional)
                out.append(sc.shared_volatility(sc.normal_scores_array(x, "site"), pairs)["E"])
            return float(np.mean(out))

        for (noise, rdf, n), want in ((("gaussian", 0.0, 12), -0.0164), (("student", 0.0, 6), -0.0666),
                                      (("gaussian", 30.0, 12), 0.0037), (("gaussian", 10.0, 6), 0.0513),
                                      (("gaussian", 3.0, 6), 0.1841)):
            self.assertAlmostEqual(e_of(noise, rdf, n), want, delta=0.00051, msg="%s %g" % (noise, rdf))


class TestScoreCheckDriver(unittest.TestCase):
    """The class rules and the run list of scripts/lineA_score_check.py (ledger T012)."""

    @classmethod
    def setUpClass(cls):
        scripts = os.path.abspath(os.path.join(ROOT, "scripts"))
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        cls.drv = importlib.import_module("lineA_score_check")

    def test_classes(self):
        c = self.drv.classify
        self.assertEqual([c(0.69, 100), c(0.7, 100), c(0.99, 100), c(1.0, 100), c(2.0, 29), c(float("nan"), 100)],
                         ["no_reference", "raise", "raise", "as_is", "undetermined", "undetermined"])
        w = self.drv.worse
        self.assertEqual(w("as_is", "raise"), "raise")
        self.assertEqual(w("no_reference", "raise"), "no_reference")
        self.assertEqual(w("undetermined", "as_is"), "as_is")
        self.assertEqual(w("undetermined", "undetermined"), "undetermined")

    def test_runs(self):
        a, b = self.drv.configurations("a"), self.drv.configurations("b")
        self.assertEqual(len(a), 8 * 5 * 2 * 2)
        self.assertEqual(len(b), 2 * 2 * (6 + 2 * 5))
        names = [c[0] for c in a + b]
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(self.drv.configurations("all"), a + b)

    def test_gap_members_and_oracle_summary(self):
        import tempfile
        from unittest import mock
        import lineA_reference_check as chk
        with tempfile.TemporaryDirectory() as tmp:
            conf = self.drv.configurations("a")[0]
            got = []
            with mock.patch.object(chk, "main", lambda args: got.append(list(args))):
                for gap in ("regional", "radius"):
                    self.drv.one((conf, "cov", os.path.join(tmp, gap), {"H": 0.3, "U": 0.2}, gap))
            self.assertNotIn("--gap-members", got[0])
            self.assertEqual(got[1][got[1].index("--gap-members") + 1], "radius")
            got[1][got[1].index("--out") + 1] = got[0][got[0].index("--out") + 1]
            self.assertEqual([a for a in got[1] if a not in ("--gap-members", "radius")], got[0])
            # the oracle lines: ratios of sums over the seeds
            head = ["lag", "neighbourhood", "statistic", "percentile", "real_events", "n2_over_real",
                    "n2_over_oracle", "real_detections", "n2_over_real_detections", "n2_over_oracle_detections"]
            for seed, (re, a, b, rd, ad, bd) in ((11, (100, 0.8, 0.8, 1000, 0.5, 0.5)),
                                                 (12, (300, 1.0, 1.0, 3000, 1.0, 0.8))):
                d = os.path.join(tmp, "s", "runs", "M1_site_lag30_s%d_h4_d1" % seed)
                os.makedirs(d)
                open(os.path.join(d, "DONE"), "w").close()
                with open(os.path.join(d, "reference_check.csv"), "w", newline="", encoding="utf-8") as f:
                    f.write(",".join(head) + "\n")
                    f.write("30,regional,all,99.9,%g,%g,%g,%g,%g,%g\n" % (re, a, b, rd, ad, bd))
                with open(os.path.join(d, "event_recall.csv"), "w", newline="", encoding="utf-8") as f:
                    f.write("neighbourhood,statistic,percentile,events_per_field,recall_field_level,criterion\n")
            with mock.patch("sys.stdout"):
                self.drv.summary(os.path.join(tmp, "s"), "T999")
            with open(os.path.join(tmp, "s", "T999_summary.json"), encoding="utf-8") as f:
                q = json.load(f)["oracle"]["30_site_regional_99.9"]
            self.assertAlmostEqual(q["n2_over_oracle_events"], (80 + 300) / (100 + 300))
            self.assertAlmostEqual(q["oracle_over_real_events"], (100 + 300) / 400)
            self.assertAlmostEqual(q["n2_over_oracle_detections"], (500 + 3000) / (1000 + 3750))
            self.assertAlmostEqual(q["oracle_over_real_detections"], (1000 + 3750) / 4000)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "s", "T999_summary.txt")))


if __name__ == "__main__":
    unittest.main()
