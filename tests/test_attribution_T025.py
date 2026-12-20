"""Tests of the T025 checks, date gates, class rule, check removal and gates (src/faultline/attribution.py)."""
import itertools
import json
import math
import os
import re
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from faultline import attribution as at  # noqa: E402
from faultline import offsets as off  # noqa: E402


def field_with(n_sites=30, deciding=((30.0, 0.0), (28.0, 2.0), (26.0, -1.0)), rest=(0.0, 0.0), sigma=2.0,
               spacing_deg=0.2, seed=1):
    """A field: three large deciding sites at the first indices, the rest small, on a line of sites."""
    rng = np.random.default_rng(seed)
    st_vec, site_of = {}, {}
    lat, lon = [], []
    for i in range(n_sites):
        lat.append(35.0 + spacing_deg * (i % 6))
        lon.append(139.0 + spacing_deg * (i // 6))
        name = "S%03d" % i
        site_of[name] = i
        if i < len(deciding):
            st_vec[name] = tuple(deciding[i])
        else:
            st_vec[name] = (rest[0] + float(rng.normal(0, 0.5)), rest[1] + float(rng.normal(0, 0.5)))
    return at.make_field(st_vec, site_of, {i: (sigma, sigma) for i in range(n_sites)}, lat, lon)


# ---------------------------------------------------------------------------
# date gates
# ---------------------------------------------------------------------------

# The steps file is read by T023's reader (tier2.read_steps); its gate is tested in tests/test_lineA_T025.py.


LOG = b"""     XXXX Site Information Form (site log)
1.   Site Identification of the GNSS Monument
     Four Character ID        : XXXX
3.   GNSS Receiver Information
3.1  Receiver Type            : RX ONE
     Date Installed           : 2004-05-06T00:00Z
     Date Removed             : 2012-03-01T00:00Z
3.2  Receiver Type            : RX TWO
     Date Installed           : 2012-03-01T00:00Z
     Date Removed             : 2019-06-01T00:00Z
3.3  Receiver Type            : RX THREE SECRET
     Date Installed           : 2019-06-01T00:00Z
     Date Removed             : (CCYY-MM-DDThh:mmZ)
3.x  Receiver Type            : (A20, from rcvr_ant.tab; see instructions)
4.   GNSS Antenna Information
4.1  Antenna Type             : ANT ONE
     Date Installed           : 2004-05-06T00:00Z
     Date Removed             : (CCYY-MM-DDThh:mmZ)
4.2  Antenna Type             : ANT LATER
     Date Installed           : (CCYY-MM-DDThh:mmZ)
5.   Surveyed Local Ties
10.  Local Episodic Effects Possibly Affecting Data Quality
10.1 Date                     : 2015-02-03/2015-02-10
     Event                    : tree cut
10.2 Date                     : 2021-01-01
     Event                    : LATER EVENT
11.  On-Site, Point of Contact Agency Information
"""


class TestIgsLogGate(unittest.TestCase):
    def test_blocks(self):
        blocks, c = at.igs_log_blocks(LOG)
        self.assertEqual(c, {"kept": 4, "discarded": 3})
        kinds = [(b["kind"], b["start"], b["end"]) for b in blocks]
        mjd = lambda s: at.mjd_of_date(__import__("datetime").date.fromisoformat(s))  # noqa: E731
        self.assertIn(("receiver", mjd("2004-05-06"), mjd("2012-03-01")), kinds)
        self.assertIn(("receiver", mjd("2012-03-01"), None), kinds)      # removal in 2019 -> open
        self.assertIn(("antenna", mjd("2004-05-06"), None), kinds)
        self.assertIn(("episodic", mjd("2015-02-03"), mjd("2015-02-10")), kinds)
        for b in blocks:
            self.assertLess(b["start"], at.LOCK_MJD)
            self.assertTrue(b["end"] is None or b["end"] < at.LOCK_MJD)
        text = json.dumps(blocks)
        self.assertNotIn("SECRET", text)
        self.assertNotIn("LATER", text)

    def test_episodic_head_keeps_no_later_date(self):
        """Review finding 4: an episodic block whose range ends in 2019 keeps no 2019 text."""
        log = (b"10.  Local Episodic Effects Possibly Affecting Data Quality\n"
               b"10.1 Date                     : 2018-11-30/2019-02-07\n"
               b"     Event                    : works\n")
        blocks, c = at.igs_log_blocks(log)
        self.assertEqual(c["kept"], 1)
        self.assertIsNone(blocks[0]["end"])
        self.assertNotIn("2019", json.dumps(blocks))
        self.assertEqual(blocks[0]["type"], "episodic")

    def test_coverage_and_change_dates(self):
        blocks, _ = at.igs_log_blocks(LOG)
        mjd = lambda s: at.mjd_of_date(__import__("datetime").date.fromisoformat(s))  # noqa: E731
        self.assertTrue(at.log_covers(blocks, mjd("2005-01-01")))
        self.assertFalse(at.log_covers(blocks, mjd("2003-01-01")))
        ch = at.log_change_dates(blocks, mjd("2010-01-01"), mjd("2016-01-01"), [])
        self.assertEqual(ch, [mjd("2012-03-01"), mjd("2015-02-03")])
        # a code-1 step within 2 days removes the receiver change
        ch = at.log_change_dates(blocks, mjd("2010-01-01"), mjd("2016-01-01"), [mjd("2012-03-02")])
        self.assertEqual(ch, [mjd("2015-02-03")])
        # first installation is not a change
        self.assertEqual(at.log_change_dates(blocks, mjd("2004-01-01"), mjd("2005-01-01"), []), [])


class TestNeuGate(unittest.TestCase):
    def test_lines(self):
        raw = (b"# PBO-like header with model terms fitted to 2024 data\n"
               b"#  offset 2020.5 0.01\n"
               b"2018.9986  2018 365    0.00100    -0.00200     0.00300   0.0010 0.0010 0.0030 0 0 0\n"
               b"  2005.0014  2005   1   -0.01000     0.02000    -0.00300   0.0010 0.0010 0.0030\n"
               b"2019.0014  2019   1    0.00100    -0.00200     0.00300   0.0010 0.0010 0.0030 0 0 0\n"
               b"2023.5000  2023 182    0.00100    -0.00200     0.00300   0.0010 0.0010 0.0030 0 0 0\n"
               b"garbage line\n")
        t, e, n, c = at.neu_lines(raw)
        self.assertEqual(c["kept"], 2)
        self.assertEqual(c["rejected_lock"], 2)
        self.assertEqual(c["header"], 2)
        self.assertEqual(c["other"], 1)
        self.assertTrue((t < at.LOCK_MJD).all())
        self.assertAlmostEqual(n[0], 1.0)
        self.assertAlmostEqual(e[0], -2.0)
        self.assertAlmostEqual(n[1], -10.0)
        self.assertEqual(int(t[0]), at.LOCK_MJD - 1)

    def test_runner_selftest_passes(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import lineA_T025 as R
        self.assertTrue(all(R.gate_selftest().values()))


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

class TestChecks(unittest.TestCase):
    def test_field(self):
        f = field_with()
        self.assertEqual(sorted(f["deciding"]), [0, 1, 2])
        self.assertAlmostEqual(f["d3_hat"], math.hypot(26.0, -1.0))

    def test_a1_drop_and_replace(self):
        f = field_with()
        ev, rem = at.check_a1(f, ["S000", "S001"], {"S000": None, "S001": (1.0, 0.0), "S002": None})
        self.assertTrue(ev)
        r, _ = at.apply_removal(f, rem)
        self.assertLess(r, 10.0)
        ev, _ = at.check_a1(f, ["S000"], {})
        self.assertFalse(ev)

    def test_a2(self):
        f = field_with()
        partners = {n: {"partner": (0.5, 0.0), "sigma_diff": (2.0, 2.0)} for n in ("S000", "S001", "S002")}
        ev, rem = at.check_a2(f, partners)
        self.assertTrue(ev)
        self.assertEqual(set(k for k, v in rem["replace"].items() if v is None), {"S000", "S001", "S002"})
        # a partner that shares the offset keeps the station
        partners["S000"]["partner"] = (29.0, 0.0)
        _, rem = at.check_a2(f, partners)
        self.assertNotIn("S000", rem["replace"])
        # no sigma: not evaluable
        ev, _ = at.check_a2(f, {"S000": {"partner": (0.0, 0.0), "sigma_diff": None}})
        self.assertFalse(ev)

    def test_robust_sigma(self):
        self.assertIsNone(at.robust_sigma([(1.0, 1.0)] * 29))
        s = at.robust_sigma([(float(x), 0.0) for x in range(-15, 15)] + [None])
        self.assertAlmostEqual(s[0], off.MAD_SCALE * 7.5)

    def test_a3_isolated_and_supported(self):
        f = field_with()
        ev, rem = at.check_a3(f)
        self.assertTrue(ev)
        self.assertEqual(rem["drop_sites"], {0, 1, 2})
        g = field_with(rest=(15.0, 0.0))
        ev, rem = at.check_a3(g)
        self.assertTrue(ev)
        self.assertEqual(rem["drop_sites"], set())

    def test_a4(self):
        g = field_with(rest=(25.0, 0.0), deciding=((30.0, 0.0), (29.0, 0.0), (28.0, 0.0)))
        ev, rem = at.check_a4(g)
        self.assertTrue(ev)
        r, _ = at.apply_removal(g, rem)
        self.assertLess(r, 10.0)
        small = field_with(n_sites=12)
        self.assertFalse(at.check_a4(small)[0])

    def test_union(self):
        a = {"replace": {"X": (1.0, 1.0)}, "drop_sites": {1}, "subtract": None}
        b = {"replace": {"X": None, "Y": (2.0, 0.0)}, "drop_sites": {2}, "subtract": (1.0, 0.0)}
        u = at.union([a, b])
        self.assertIsNone(u["replace"]["X"])
        self.assertEqual(u["drop_sites"], {1, 2})
        self.assertEqual(u["subtract"], (1.0, 0.0))

    def test_a5_step_versus_hinge(self):
        rng = np.random.default_rng(3)
        mask = (10000, 10010)
        t = np.arange(mask[0] - 365, mask[1] + 366, dtype=float)
        t = t[(t < mask[0]) | (t > mask[1])]
        step = 20.0 * (t > mask[1]) + rng.normal(0, 1.0, len(t))
        hinge = 0.06 * np.maximum(0, t - 10005) + rng.normal(0, 1.0, len(t))
        self.assertLess(at.a5_statistic(t, step, mask, 10005), -10)
        self.assertGreater(at.a5_statistic(t, hinge, mask, 10005), 10)
        self.assertIsNone(at.a5_statistic(t[:200], step[:200], mask, 10005))

    def test_a5_rule(self):
        null = [float(x) for x in range(30)]
        self.assertTrue(at.a5_site_counts(40.0, null))
        self.assertFalse(at.a5_site_counts(25.0, null))          # below the null 95th percentile
        self.assertFalse(at.a5_site_counts(9.0, [0.0] * 30))     # below 10
        self.assertFalse(at.a5_site_counts(40.0, null[:19] + [None] * 11))   # fewer than 20 valid
        ev, fired = at.check_a5({0: {"stat": 40.0, "null": null}, 1: {"stat": 40.0, "null": null},
                                 2: {"stat": None, "null": []}})
        self.assertTrue(ev and fired)
        ev, fired = at.check_a5({0: {"stat": 40.0, "null": null}, 1: {"stat": None, "null": null}})
        self.assertFalse(ev or fired)


# ---------------------------------------------------------------------------
# all-checks table and the class rule
# ---------------------------------------------------------------------------

def make_table(T=False, ev=(), fired=(), comb=False, a5=(False, False), station=None, failed=None):
    tab = {"T": T, "checks": {}, "subsets": {}}
    for c in at.A_CHECKS:
        tab["checks"][c] = {"evaluable": c in ev, "fired": c in fired, "resid": 0.0}
    for k in range(5):
        for sub in itertools.combinations(at.A_CHECKS, k):
            ex = bool(any(c in fired for c in sub) or (comb and len(sub) >= 2 and any(c in ev for c in sub)))
            tab["subsets"][at.subset_key(sub)] = {"resid": 5.0 if ex else 30.0, "n_sig": 3, "explains": ex}
    single = any(c in fired for c in at.A_CHECKS)
    tab["checks"]["A_comb"] = {"evaluable": bool(ev), "fired": bool(ev and comb and not single), "resid": None}
    tab["checks"]["A5"] = {"evaluable": a5[0], "fired": a5[1], "resid": None}
    st = station if station is not None else {"A2": "A2" in ev, "A3": "A3" in ev}
    tab["station_level_evaluable"] = st
    if failed:
        tab["failed"] = failed
    return tab


def reference_class(T, ev, fired, comb, a5_fired, in_use):
    """The section-5 rule written independently."""
    if T:
        return "T"
    for c in ("A1", "A2", "A3", "A4"):
        if c in in_use and c in fired and c in ev:
            return c
    used = [c for c in ("A1", "A2", "A3", "A4") if c in in_use]
    if "A_comb" in in_use and len(used) >= 2 and any(c in ev for c in used) and comb:
        return "A_comb"
    if "A5" in in_use and a5_fired:
        return "A5"
    if not (("A2" in in_use and "A2" in ev) or ("A3" in in_use and "A3" in ev)):
        return "N"
    return "U"


class TestClassRule(unittest.TestCase):
    def test_exhaustive(self):
        """Every combination of T, evaluable and fired per check, union, A5 and the checks in use."""
        n = 0
        uses = [at.ALL_CHECKS, ("A1", "A3", "A4", "A_comb", "A5"), ("A2", "A3"), ("A1", "A4", "A5"), ()]
        for T in (False, True):
            for evm in range(16):
                ev = {c for i, c in enumerate(at.A_CHECKS) if evm >> i & 1}
                for fm in range(16):
                    fired = {c for i, c in enumerate(at.A_CHECKS) if fm >> i & 1} & ev
                    if fm and not ({c for i, c in enumerate(at.A_CHECKS) if fm >> i & 1} <= ev):
                        continue
                    for comb in (False, True):
                        for a5 in (False, True):
                            tab = make_table(T, ev, fired, comb, (a5, a5))
                            for use in uses:
                                want = reference_class(T, ev, fired, comb, a5, set(use))
                                self.assertEqual(at.classify(tab, use), want, (T, ev, fired, comb, a5, use))
                                n += 1
        self.assertEqual(n, 3240)

    def test_failed(self):
        self.assertEqual(at.failed_class("target"), "N")
        for s in ("C_a", "C_b", "C_c", "C_d", "R"):
            self.assertEqual(at.failed_class(s), "U")
        for s in ("I", "E"):
            self.assertEqual(at.failed_class(s), "A_fail")

    def test_all_checks_table_from_field(self):
        f = field_with()
        rem = {"A1": at.empty_removal(), "A2": at.empty_removal()}
        rem["A2"]["replace"] = {"S000": None}
        ev3, rem["A3"] = at.check_a3(f)
        ev4, rem["A4"] = at.check_a4(f)
        tab = at.all_checks_table(f, rem, {"A1": False, "A2": True, "A3": ev3, "A4": ev4}, (True, False))
        self.assertEqual(len(tab["subsets"]), 16)
        self.assertFalse(tab["checks"]["A1"]["evaluable"])
        self.assertTrue(tab["checks"]["A2"]["fired"])           # one deciding site dropped: rank 3 falls
        self.assertTrue(tab["checks"]["A3"]["fired"])
        self.assertEqual(at.classify(tab), "A2")
        self.assertEqual(at.classify(tab, ("A3", "A4")), "A3")
        self.assertEqual(at.classify(tab, ("A4", "A5")), "N")
        # the A1 removal is ignored in the union because A1 is not evaluable
        self.assertEqual(tab["subsets"]["A1"]["resid"], tab["subsets"]["none"]["resid"])
        json.dumps(tab)


class TestCombination(unittest.TestCase):
    """Review finding 1: the A-combination fires only where no single A check fires (section 5)."""

    def _tables(self):
        f = field_with()
        rem = {"A1": at.empty_removal(), "A2": at.empty_removal(), "A3": at.empty_removal(),
               "A4": at.empty_removal()}
        rem["A2"]["replace"] = {"S000": None}
        ev = {"A1": False, "A2": True, "A3": False, "A4": False}
        single = at.all_checks_table(f, rem, ev, (False, False))
        quiet = at.all_checks_table(f, {c: at.empty_removal() for c in at.A_CHECKS}, ev, (False, False))
        return single, quiet

    def test_single_check_is_not_a_combination(self):
        single, quiet = self._tables()
        self.assertTrue(single["checks"]["A2"]["fired"])
        self.assertTrue(single["subsets"]["A1+A2+A3+A4"]["explains"])
        self.assertFalse(single["checks"]["A_comb"]["fired"])
        self.assertFalse(quiet["checks"]["A_comb"]["fired"])

    def test_single_check_share_does_not_remove_the_combination(self):
        single, quiet = self._tables()
        tabs = [single] * 3 + [quiet] * 7
        in_use, shares = at.checks_in_use({"I_primary": tabs, "E_cs": [quiet] * 10})
        self.assertAlmostEqual(shares["A2|I_primary"], 0.3)
        self.assertEqual(shares["A_comb|I_primary"], 0.0)
        self.assertNotIn("A2", in_use)
        self.assertIn("A_comb", in_use)

    def test_combination_fires_when_only_the_union_explains(self):
        f = field_with(deciding=((30.0, 0.0), (28.0, 2.0), (26.0, -1.0), (25.0, 0.0)))
        rem = {c: at.empty_removal() for c in at.A_CHECKS}
        rem["A1"]["replace"] = {"S000": (0.0, 0.0)}
        rem["A2"]["replace"] = {"S001": None}
        ev = {"A1": True, "A2": True, "A3": False, "A4": False}
        tab = at.all_checks_table(f, rem, ev, (False, False))
        self.assertFalse(tab["checks"]["A1"]["fired"])
        self.assertFalse(tab["checks"]["A2"]["fired"])
        self.assertTrue(tab["subsets"]["A1+A2"]["explains"])
        self.assertTrue(tab["checks"]["A_comb"]["fired"])
        self.assertEqual(at.classify(tab), "A_comb")


class TestSigmaMissing(unittest.TestCase):
    """Review finding 9: a missing or zero sigma must not make an offset significant."""

    def test_z_safe(self):
        self.assertEqual(at.z_safe((10.0, 0.0), None), 0.0)
        self.assertEqual(at.z_safe((10.0, 0.0), (0.0, 0.0)), 0.0)
        self.assertEqual(at.z_safe((10.0, 0.0), (float("nan"), 1.0)), 0.0)
        self.assertAlmostEqual(at.z_safe((3.0, 4.0), (1.0, 1.0)), 5.0)

    def test_no_sigma_no_significant_site(self):
        f = field_with()
        f["sigma"] = {}
        self.assertEqual(at.n_sig_sites(f, f["sites"]), 0)
        f["sigma"] = {s: (0.0, 0.0) for s in f["sites"]}
        self.assertEqual(at.n_sig_sites(f, f["sites"]), 0)

    def test_zero_sigma_gives_no_a3_support_and_no_a2_fire(self):
        f = field_with(n_sites=12, spacing_deg=0.05)
        for k in range(3, 12):
            f["st_vec"]["S%03d" % k] = (25.0, 0.0)
        f = at.make_field(f["st_vec"], f["site_of"], {i: (0.0, 0.0) for i in range(12)}, f["site_lat"],
                          f["site_lon"])
        ev, rem = at.check_a3(f)
        self.assertTrue(ev)
        self.assertEqual(rem["drop_sites"], set(f["deciding"]))     # zero sigma supports nothing
        ev2, rem2 = at.check_a2(f, {"S000": {"partner": (0.0, 0.0), "sigma_diff": (0.0, 0.0)}})
        self.assertEqual(rem2["replace"], {})

    def test_p1_zero_sigma_not_evaluable(self):
        e = np.linspace(-50, 50, 12)
        r = at.p1_test(e, e[::-1], np.ones((12, 2)), np.zeros((12, 2)), [0, 1, 2], np.random.default_rng(0))
        self.assertEqual(r["cell"], "not evaluable")


class TestReadings(unittest.TestCase):
    """Review finding 5: G1d and G1a failures lead to the registered "not informative" readings."""

    G = {"G1b": "pass", "G1a": "reported only", "G1d": "pass", "G2": "pass", "G3": "pass", "G4": "pass",
         "P1_usable": True, "P2_usable": True}

    def test_readings(self):
        g = self.G
        self.assertEqual(at.reading("U", g), "informative")
        self.assertEqual(at.reading("A3", g), "informative")
        self.assertEqual(at.reading("T", g), "not reproduced")
        self.assertEqual(at.reading("N", g), "not evaluable")
        for k in ("G1b", "G2"):
            for state in ("fail", "too few", "N share"):
                self.assertEqual(at.reading("U", dict(g, **{k: state})), "not informative")
        self.assertEqual(at.reading("A3", dict(g, G1b="fail")), "informative")
        for k in ("G3", "G4"):
            for c in ("A1", "A_comb", "A5"):
                self.assertEqual(at.reading(c, dict(g, **{k: "fail"})), "weak, not informative")

    def test_g1d_makes_the_run_not_informative(self):
        for state in ("fail", "too few"):
            g = dict(self.G, G1d=state)
            self.assertFalse(at.run_informative(g))
            for c in ("U", "A2", "T", "N"):
                self.assertEqual(at.reading(c, g), "run not informative")
            self.assertFalse(at.eligible("U", g, "positive", "positive", make_table(ev=("A2", "A3")),
                                         at.ALL_CHECKS, 10.0))
        self.assertTrue(at.run_informative(dict(self.G, G1d="A4 not in use")))

    def test_g1a_gates_u_when_c_a_reaches_its_minimum(self):
        tab = make_table(ev=("A2", "A3"))
        self.assertTrue(at.eligible("U", self.G, "positive", "positive", tab, at.ALL_CHECKS, 10.0))
        for state in ("fail", "N share"):
            g = dict(self.G, G1a=state)
            self.assertEqual(at.reading("U", g), "not informative")
            self.assertFalse(at.eligible("U", g, "positive", "positive", tab, at.ALL_CHECKS, 10.0))
        sets = {k: ["U"] * 2 + ["A2"] * 18 for k in ("C_b", "R")}
        sets.update({"C_a": ["U"] * 10 + ["A2"] * 10, "C_c": [], "C_d": [], "C_d_A4": [True] * 20,
                     "I_primary": ["U"] * 20, "I_NL": ["U"] * 10, "E_cs": ["U"] * 10})
        self.assertEqual(at.gates(sets, at.ALL_CHECKS, {}, {})["G1a"], "fail")
        sets["C_a"] = ["U"] * 10
        self.assertEqual(at.gates(sets, at.ALL_CHECKS, {}, {})["G1a"], "reported only")


class TestCheckRemoval(unittest.TestCase):
    def test_fire_share_and_removal(self):
        fires = [make_table(ev=("A2", "A3"), fired=("A3",)) for _ in range(3)]
        quiet = [make_table(ev=("A2", "A3")) for _ in range(7)]
        in_use, shares = at.checks_in_use({"I_primary": fires + quiet, "E_cs": quiet})
        self.assertAlmostEqual(shares["A3|I_primary"], 0.3)
        self.assertNotIn("A3", in_use)
        self.assertIn("A2", in_use)
        self.assertIsNone(shares["A1|I_primary"])

    def test_a5_class_share(self):
        a5 = [make_table(ev=("A3",), a5=(True, True)) for _ in range(2)]
        u = [make_table(ev=("A3",)) for _ in range(6)]
        n = [make_table(ev=(), a5=(True, True)) for _ in range(5)]     # N items are not counted (A5 precedes N
        # in the class rule, so these are class A5; T and N items alone are excluded)
        t = [make_table(T=True)]
        self.assertAlmostEqual(at.a5_class_share(a5 + u + t), 2 / 8)
        in_use, _ = at.checks_in_use({"I_primary": a5 + u, "E_cs": u})
        self.assertNotIn("A5", in_use)
        in_use, _ = at.checks_in_use({"I_primary": a5 + u + u, "E_cs": u})
        self.assertIn("A5", in_use)
        self.assertIsNotNone(at.a5_class_share(n))

    def test_comb_removal(self):
        tabs = [make_table(ev=("A2", "A3"), comb=True) for _ in range(3)] + [make_table(ev=("A2", "A3"))] * 7
        in_use, shares = at.checks_in_use({"I_primary": [make_table(ev=("A3",))] * 10, "E_cs": tabs})
        self.assertAlmostEqual(shares["A_comb|E_cs"], 0.3)
        self.assertNotIn("A_comb", in_use)


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------

def base_sets():
    return {"C_a": ["U"] * 2, "C_b": ["A3"] * 18 + ["U"] * 2 + ["N"] * 3, "C_c": ["U"] * 30, "C_d": ["A4"] * 20,
            "R": ["A2"] * 20 + ["U"] * 3, "I_primary": ["U"] * 25, "I_NL": ["U"] * 12, "E_cs": ["U"] * 15,
            "C_d_A4": [True] * 20}


def p_cells(n_pos, n):
    return ["positive"] * n_pos + ["negative"] * (n - n_pos)


class TestGates(unittest.TestCase):
    def test_survival_and_mislabel(self):
        s, n, ns = at.survival(["U", "A1", "A_comb", "A5", "T", "N", "U"])
        self.assertEqual(n, 4)              # A5 is neither survival nor removal
        self.assertAlmostEqual(s, 0.5)
        s, n, _ = at.mislabel(["U", "A5", "A2", "T", "N", "A_fail"])
        self.assertEqual(n, 4)
        self.assertAlmostEqual(s, 0.75)

    def test_states(self):
        self.assertEqual(at.gate(0.1, 25, 20, 0.2), "pass")
        self.assertEqual(at.gate(0.3, 25, 20, 0.2), "fail")
        self.assertEqual(at.gate(0.1, 19, 20, 0.2), "too few")
        self.assertEqual(at.gate(0.1, 25, 20, 0.2, n_share=0.6), "N share")
        self.assertEqual(at.gate(0.96, 10, 10, 0.95, upper=False), "pass")

    def test_all_gates(self):
        p1 = {"C_b": p_cells(1, 25), "C_c": p_cells(0, 20), "R": p_cells(1, 30)}
        p2 = {"R": p_cells(1, 12), "E_cs": p_cells(4, 6)}
        g = at.gates(base_sets(), at.ALL_CHECKS, p1, p2)
        for k in ("G1b", "G2", "G3", "G4", "G1d", "G5_P2_R", "G5_P2_E_cs"):
            self.assertEqual(g[k], "pass", k)
        self.assertEqual(g["G1a"], "reported only")
        self.assertTrue(g["P1_usable"] and g["P2_usable"])

    def test_g5_per_set_not_pooled(self):
        # pooled 3 / 90 = 0.033 would pass; C_c alone 3 / 20 = 0.15 fails
        p1 = {"C_b": p_cells(0, 40), "C_c": p_cells(3, 20), "R": p_cells(0, 30)}
        g = at.gates(base_sets(), at.ALL_CHECKS, p1, {"R": [], "E_cs": []})
        self.assertEqual(g["G5_P1"]["C_c"], "fail")
        self.assertFalse(g["P1_usable"])
        # one set below 20 evaluable: not usable
        p1 = {"C_b": p_cells(0, 40), "C_c": p_cells(0, 19) + ["not evaluable"] * 10, "R": p_cells(0, 30)}
        g = at.gates(base_sets(), at.ALL_CHECKS, p1, {"R": [], "E_cs": []})
        self.assertEqual(g["G5_P1"]["C_c"], "too few")
        self.assertFalse(g["P1_usable"])
        self.assertEqual(g["G5_P2_R"], "too few")

    def test_a5_counts_in_g3_g4(self):
        sets = base_sets()
        sets["I_primary"] = ["A5"] * 10 + ["U"] * 15
        sets["E_cs"] = ["A5"] * 4 + ["U"] * 6
        g = at.gates(sets, at.ALL_CHECKS, {}, {})
        self.assertEqual(g["G3_I_primary"], "fail")
        self.assertEqual(g["G3"], "fail")
        self.assertEqual(g["G4"], "fail")

    def test_g1d_and_n_share(self):
        sets = base_sets()
        sets["C_d_A4"] = [True] * 18 + [False] * 2
        self.assertEqual(at.gates(sets, at.ALL_CHECKS, {}, {})["G1d"], "fail")
        self.assertEqual(at.gates(sets, ("A1", "A2", "A3"), {}, {})["G1d"], "A4 not in use")
        sets["R"] = ["U"] * 2 + ["A2"] * 20 + ["N"] * 30
        self.assertEqual(at.gates(sets, at.ALL_CHECKS, {}, {})["G2"], "N share")

    def test_eligibility_and_cells(self):
        g = {"G1b": "pass", "G1a": "reported only", "G1d": "pass", "G2": "pass", "G3": "pass", "G4": "pass",
             "P1_usable": True, "P2_usable": True}
        tab = make_table(ev=("A2", "A3"))
        self.assertTrue(at.eligible("U", g, "positive", "positive", tab, at.ALL_CHECKS, 10.0))
        self.assertFalse(at.eligible("U", g, "positive", "positive", tab, at.ALL_CHECKS, 31.0))
        self.assertFalse(at.eligible("A5", g, "positive", "positive", tab, at.ALL_CHECKS, 10.0))
        self.assertFalse(at.eligible("U", dict(g, G2="too few"), "positive", "positive", tab, at.ALL_CHECKS, 10.0))
        self.assertFalse(at.eligible("U", dict(g, P2_usable=False), "positive", "positive", tab, at.ALL_CHECKS,
                                     10.0))
        cells = {at.terminal_cell(a, b, u1, u2) for a in ("positive", "negative", "not evaluable")
                 for b in ("positive", "negative", "not evaluable") for u1 in (True, False) for u2 in (True, False)}
        self.assertEqual(len(cells), 16)


# ---------------------------------------------------------------------------
# P1, P2, lists
# ---------------------------------------------------------------------------

class TestP1(unittest.TestCase):
    def _sites(self, n=16, seed=0):
        rng = np.random.default_rng(seed)
        return rng.uniform(-60, 60, n), rng.uniform(-60, 60, n)

    def test_mogi_source_is_found(self):
        e, n = self._sites()
        u = at._mogi_unit(e, n, 5.0, -3.0, 6.0)[0] * 0.02 * 1e3     # 0.02 km^3, m -> mm
        obs = u + np.random.default_rng(1).normal(0, 0.5, u.shape)
        sig = np.full(obs.shape, 0.5)
        dec = list(np.argsort(-np.hypot(obs[:, 0], obs[:, 1]))[:3])
        r = at.p1_test(e, n, obs, sig, dec, np.random.default_rng(2), starts=10)
        self.assertEqual(r["cell"], "positive")

    def test_scattered_steps_are_not_a_source(self):
        e, n = self._sites()
        obs = np.random.default_rng(3).normal(0, 1.0, (16, 2))
        obs[:3] = [[20.0, 0.0], [-5.0, 18.0], [0.0, -22.0]]
        sig = np.full(obs.shape, 1.0)
        r = at.p1_test(e, n, obs, sig, [0, 1, 2], np.random.default_rng(4), starts=5)
        self.assertEqual(r["cell"], "negative")

    def test_too_few_sites(self):
        r = at.p1_test(np.zeros(9), np.zeros(9), np.zeros((9, 2)), np.ones((9, 2)), [0, 1, 2],
                       np.random.default_rng(0))
        self.assertEqual(r["cell"], "not evaluable")


class TestP2(unittest.TestCase):
    def test_compare(self):
        self.assertEqual(at.p2_compare((10.0, 0.0), (8.0, 1.0)), "agree")
        self.assertEqual(at.p2_compare((10.0, 0.0), (1.0, 0.0)), "disagree")
        self.assertEqual(at.p2_compare((10.0, 0.0), (6.0, 7.0)), "neither")      # angle > 45
        self.assertEqual(at.p2_compare((10.0, 0.0), (-10.0, 0.0)), "disagree")

    def test_cell(self):
        self.assertEqual(at.p2_cell({0: "agree"}), "not evaluable")
        self.assertEqual(at.p2_cell({0: "agree", 1: "agree"}), "positive")
        self.assertEqual(at.p2_cell({0: "agree", 1: "agree", 2: "disagree"}), "negative")
        self.assertEqual(at.p2_cell({0: "agree", 1: "neither"}), "negative")


class TestLists(unittest.TestCase):
    def test_hash_matches_extraction_rule(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import T025_extract_list as X
        recs = [{"index": 7, "key": ["t1", 100, 110]}, {"index": 2, "key": ["t0", 50, 52]}]
        self.assertEqual(at.list_hash(recs), X.list_hash(recs))

    def test_opaque_ids(self):
        ids = at.opaque_ids(50, np.random.default_rng(0))
        self.assertEqual(len(set(ids)), 50)
        self.assertTrue(all(re.fullmatch(r"t025_\d{5}", i) for i in ids))


class TestConfigAgrees(unittest.TestCase):
    def test_constants_match_config(self):
        with open(os.path.join(ROOT, "experiments", "T025", "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        g = c["gates"]
        pairs = [
            (at.LOCK_MJD, c["lock"]["lock_mjd"]), (at.D3_TOL_MM, c["reproduction"]["d3_hat_tolerance_mm"]),
            (at.X_MM, c["explain_rule"]["x_mm"]), (at.EXPLAIN_RESID_MM, c["explain_rule"]["residual_below_mm"]),
            (off.EXPLAIN_SHARE, c["explain_rule"]["residual_share_of_d3_hat_max"]),
            (at.A1_CODE1_MATCH_D, c["A1_logged_change"]["exclude_if_code1_within_days"]),
            (at.A1_EVAL_SITES, c["A1_logged_change"]["evaluable_if_log_covered_deciding_sites_min"]),
            (at.A2_RADIUS_KM * 1000, c["A2_partner"]["partner_radius_m"]),
            (at.A2_SIGMA_MIN_DATES, c["A2_partner"]["sigma_from_null_dates_min"]),
            (at.A2_DIFF_Z, c["A2_partner"]["station_specific"]["difference_z_min"]),
            (at.A2_PARTNER_SHARE_MAX, c["A2_partner"]["station_specific"]["partner_projection_share_max"]),
            (at.A2_EVAL_SITES, c["A2_partner"]["evaluable_if_deciding_sites_with_partner_min"]),
            (at.A3_RADIUS_KM, c["A3_neighbour_support"]["neighbour_radius_km"]),
            (at.A3_SUPPORT_SHARE, c["A3_neighbour_support"]["support"]["projection_share_min"]),
            (at.A3_SUPPORT_Z, c["A3_neighbour_support"]["support"]["z_min"]),
            (at.A3_MIN_NEIGHBOURS, c["A3_neighbour_support"]["isolated_if_neighbours_min"]),
            (at.A3_EVAL_SITES, c["A3_neighbour_support"]["evaluable_if_deciding_sites_with_2_neighbours_min"]),
            (at.A4_MIN_SITES, c["A4_common_mode"]["min_sites"]),
            (at.A5_DBIC, c["A5_rate_change"]["delta_bic_min"]),
            (at.A5_MIN_SITES, c["A5_rate_change"]["deciding_sites_min"]),
            (at.A5_MIN_SIDE, c["A5_rate_change"]["valid_days_each_side_min"]),
            (at.A5_NULL_MIN_VALID, c["A5_rate_change"]["null_valid_min"]),
            (at.N_SHARE_MAX, g["N_share_max"]), (at.SURVIVAL_MAX, g["G1b_scattered_step_survival_max"]),
            (at.G1_MIN, g["G1b_min"]), (at.G1D_MIN_SHARE, g["G1d_footprint_step_A4_removal_min"]),
            (at.G1D_MIN, g["G1d_min_evaluable"]), (at.SURVIVAL_MAX, g["G2_noise_survival_max"]),
            (at.G2_MIN, g["G2_min"]), (at.MISLABEL_MAX, g["G3_injection_mislabel_max"]),
            (at.G3_PRIMARY_MIN, g["G3_I_primary_min"]), (at.G3_NL_MIN, g["G3_I_NL_min"]),
            (at.MISLABEL_MAX, g["G4_real_signal_mislabel_max"]), (at.G4_MIN, g["G4_E_cs_min"]),
            (at.G5_P1_MAX, g["G5_P1_false_pass_max"]), (at.G5_P1_MIN, g["G5_P1_min_per_set"]),
            (at.G5_P2_CHANCE_MAX, g["G5_P2_chance_agreement_max"]), (at.G5_P2_R_MIN, g["G5_P2_R_min_covered"]),
            (at.G5_P2_TP_MIN, g["G5_P2_true_positive_min"]), (at.G5_P2_E_MIN, g["G5_P2_E_cs_min_covered"]),
            (at.P1_DBIC, c["P1_source_model"]["delta_bic_min"]),
            (at.P1_CHI2_MAX, c["P1_source_model"]["reduced_chi2_max"]),
            (at.P1_MIN_SITES, c["P1_source_model"]["min_sites"]),
            (at.P1_MAX_NFEV, c["P1_source_model"]["max_function_evaluations_per_start"]),
            (at.P1_SUPPORT_SITES, c["P1_source_model"]["independent_support"]["non_deciding_sites_min"]),
            (at.P1_SUPPORT_Z, c["P1_source_model"]["independent_support"]["predicted_z_min"]),
            (at.P1_SUPPORT_SHARE, c["P1_source_model"]["independent_support"]["observed_projection_share_min"]),
            (at.P2_AGREE_SHARE, c["P2_second_solution"]["agree"]["projection_share_min"]),
            (at.P2_AGREE_DEG, c["P2_second_solution"]["agree"]["angle_deg_max"]),
            (at.P2_DISAGREE_SHARE, c["P2_second_solution"]["disagree_if_projection_share_below"]),
            (at.P2_MIN_SITES, c["P2_second_solution"]["covered_deciding_sites_min"]),
            (at.REMOVAL_SHARE, 0.2),
        ]
        for a, b in pairs:
            self.assertEqual(a, b)
        self.assertEqual(list(at.A_CHECKS), ["A1", "A2", "A3", "A4"])
        self.assertNotIn("private", json.dumps(c))


if __name__ == "__main__":
    unittest.main()
