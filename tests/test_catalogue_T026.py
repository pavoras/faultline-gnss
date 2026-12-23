"""T026 tests use constructed daily fields and small exact decision tables."""
from dataclasses import replace
import itertools
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from faultline import catalogue as c
import lineA_T026 as runner

D = 6
LEVELS = (3, 3)
POP = "6/1"


def synthetic(ring=False, start=50000, end=55000, positions=None):
    points = positions or [(0, x) for x in (0, .13, .26, .39, .52)]
    if ring:
        points = points + [(a + i*.12, b) for a in (-3, 3) for b in (-3, 3) for i in range(3)]
    network = [c.Site((f"S{i}",), pos, start, end-1, chr(65+i)) for i, pos in enumerate(points)]
    geo = c.Geometry(network)
    calendar = c.Calendar(start, end)
    days = np.arange(start, end)
    rng = np.random.default_rng(42)
    records = {s.names[0]: c.Daily(days, rng.normal(0, .4, (len(days), 2))) for s in network}
    return c.Field(geo, calendar, records.__getitem__), c.Metadata(geo), records


def hit(j=0, t=52200, strength=1, **kw):
    h = c.Hit(j, t, D, chr(65+j), c.CAL, False, POP, strength, c.LOCAL, True,
              ((j, 440), (1, 440), (2, 440)), 7., 1., LEVELS, (0, 1, 2), (0, 0, 0))
    return replace(h, **kw)


def gates(opened=(POP,)):
    return dict(thresholds={p: LEVELS for p in opened}, enabled=sorted(c.GATED), G3=True, G4=True, G6=True)


def at(field, meta, members=(0, 1, 2, 3, 4), years=None, t=52200):
    ix = np.array([int(field.cal.grid.searchsorted(t))])
    years = years or (0,)*len(members)
    data = c.batch(field, meta, members, ix, D, years)
    return list(c.hits(field, members, D, POP, c.EVAL, years, data, LEVELS))


class SearchTests(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(json.loads((ROOT / "experiments/T026/config.json").read_bytes()), c.SETTINGS)
        self.assertEqual(c.C["replicates"], 10)

    def test_injected_offset_excluded_from_own_scatter(self):
        g = np.arange(50000, 55000, 5)
        v = np.random.default_rng(7).normal(size=(len(g), 2))
        i = len(g)//2
        scale, _ = c.scatter(g, v, D, [i])
        v[np.abs(g-g[i]) <= 2*c.radius(D)] += 500
        again, _ = c.scatter(g, v, D, [i])
        np.testing.assert_array_equal(scale[i], again[i])
        use = (abs(g - g[i]) > 2*c.radius(D)) & (abs(g-g[i]) <= 1461)
        expected = 1.4826 * np.median(abs(v[use] - np.median(v[use], axis=0)), axis=0)
        np.testing.assert_allclose(again[i], expected)

    def test_reuse_checks_entire_scatter_reference(self):
        cal = c.Calendar(50000, 55000)
        raw = np.random.default_rng(42).normal(size=(len(cal.grid), 2))
        null = c.statistic(cal, raw, D)
        i = len(raw)//2
        updated = raw.copy()
        updated[i] += 15
        with patch.object(c, "scatter", wraps=c.scatter) as calls:
            reused = c.statistic(cal, updated, D, np.array([i]), (raw, lambda: null))
        self.assertEqual(len(calls.call_args.args[3]), 0)
        self.assertEqual(reused.z[i], c.statistic(cal, updated, D, [i]).z[i])
        updated[i+73] += 12
        def forbid():
            raise AssertionError("changed reference was reused")
        checked = c.statistic(cal, updated, D, np.array([i]), (raw, forbid))
        self.assertEqual(checked.z[i], c.statistic(cal, updated, D, [i]).z[i])

    def test_window_count_centring_and_span(self):
        f, _, a = synthetic()
        i = 440
        t = f.cal.grid[i]
        rec = a["S0"]
        rec.en[rec.days >= t, 0] += 20
        self.assertAlmostEqual(f.measure("S0", D).raw[i, 0], 20, delta=.5)
        rec.en[(rec.days >= t+3) & (rec.days < t+19)] = np.nan
        self.assertTrue(np.isnan(f.cal.measure(rec, D).raw[i]).all())
        rec.en[rec.days == t+18] = 0
        self.assertTrue(np.isfinite(f.cal.measure(rec, D).raw[i]).all())
        self.assertTrue(np.isnan(c.scatter(f.cal.grid[:200], np.ones((200, 2)), D)[1]).all())

    def test_geometry_and_surround_only(self):
        f, m, records = synthetic(True)
        members, _, p = next(f.geo.neighbourhoods(0, f.cal.grid, D))
        self.assertEqual(p, POP)
        ids, quadrants = f.geo.ring(0)
        self.assertFalse(set(ids) & set(members))
        self.assertEqual(len(set(quadrants)), 4)
        for j in ids:
            a = records[f"S{j}"]
            a.en[a.days >= 52200, 0] += 20
        found = at(f, m)
        self.assertEqual([h.kind for h in found], [c.RES])
        self.assertFalse(found[0].raw)

    def test_logged_centre_and_quake_at_witness(self):
        f, _, records = synthetic()
        m = c.Metadata(f.geo, [c.lb.Event("q", 52200, 0, .52, 1, 5)], steps={"S0": [52200]})
        for j, a in enumerate(records.values()):
            a.en[a.days >= 52200, 0] += 10 + j * 10
        h, = at(f, m)
        self.assertEqual(len(h.witnesses), 5)
        self.assertFalse(m.mask(0, np.array([52200]), D)[0])
        self.assertTrue(h.masked)
        states, fired = c.label_hit(f, m, h)
        self.assertTrue({1, 4} <= fired)
        self.assertEqual(states[4], c.FIRE)

    def test_slide_dates_masks_and_steps(self):
        f, _, records = synthetic()
        years = (0, -2, 1, 2, -1)
        dates = [int(f.cal.grid[f.cal.moves[y][440]]) for y in years]
        for j, a in enumerate(records.values()):
            a.en[a.days >= dates[j], 0] += 15
        m = c.Metadata(f.geo, [c.lb.Event("event", dates[2], 0, .26, 5, 5)], steps={"S2": [dates[2]]})
        self.assertFalse(at(f, m))
        h, = at(f, m, years=years)
        self.assertTrue(h.masked)
        self.assertEqual([int(f.cal.grid[i]) for _, i in h.witnesses], dates)
        self.assertTrue({1, 4, 5} <= c.label_hit(f, m, h)[1])
        false = c.Metadata(f.geo, [c.lb.Event("event", dates[0], 0, .52, 5, 5)], steps={"S2": [dates[0]]})
        other, = at(f, false, years=years)
        self.assertFalse(other.masked)
        self.assertNotIn(4, c.label_hit(f, false, other)[1])
        self.assertEqual(len(set(c.slides(3, 1))), 5)
        self.assertEqual(c.shifted(f.cal, [0], (-1,))[0, 0], -1)

    def test_label_11_decaying_transient(self):
        f, m, _ = synthetic(start=51000, end=53600)
        item = dict(kind="C8", seed=1, members=[0, 1, 2, 3, 4], centre=0, t=51080, onset=51730)
        injected, md = c.injection(f, m, item)
        # No transient at these dates. The subtraction is entirely from
        # later years, including the onset and its logarithmic decay.
        for n in ("S0", "S1"):
            a = injected.daily(n)
            np.testing.assert_array_equal(a.en[a.days < item["onset"]], f.daily(n).en[a.days < item["onset"]])
        i = int(f.cal.grid.searchsorted(item["t"]))
        h = hit(t=item["t"], witnesses=tuple((j, i) for j in (0, 1, 2)))
        self.assertTrue(all(np.isfinite(injected.vector(j, D)[i]).all() for j in h.members))
        self.assertNotIn(11, c.label_hit(f, m, h)[1])
        self.assertIn(11, c.label_hit(injected, md, h)[1])

    def test_class_precedence(self):
        r, v = [1, 1, 1, 0, 0], [1, 0, 0, 1, 1]
        no = [0]*5
        for a, b, common, surround, expected in (
                (r, v, True, True, c.WIDE), (r, v, False, True, c.RES),
                (r, r, True, True, c.MIXED), (r, r, False, True, c.LOCAL),
                (r, no, False, False, c.UNT), (r, no, False, True, c.RAW),
                (no, v, True, True, c.RES), (no, no, False, False, None)):
            self.assertEqual(c.classify(a, b, common, surround), expected)

    def test_peak_tie_partition_and_component_rebuild(self):
        f, _, _ = synthetic(positions=[(0, 0), (0, .8), (0, 1.6)])
        rows = [hit(2, 52199), hit(0, 52202), hit(0, 52201), hit(1, 52200)]
        ep, = c.join(rows, f.geo)
        self.assertEqual((ep.peak.unit, ep.peak.t), ("A", 52201))
        self.assertEqual(len(c.join(rows, f.geo, {"B"})), 2)
        eps = c.join(rows + [hit(0, masked=True), hit(0, half=c.EVAL)], f.geo)
        self.assertEqual(len(eps), 3)
        for ep in eps:
            self.assertEqual(len({(x.half, x.masked) for x in ep.parts}), 1)

    def test_summary_requires_all_gates_and_testable(self):
        ep = c.Episode([hit(half=c.EVAL)], {k: c.CLEAR for k in range(1, 12)})
        self.assertEqual(c.summarise(ep, gates()), "cause unknown")
        for options in (dict(enabled=[4]), dict(G3=False)):
            self.assertNotEqual(c.summarise(ep, dict(gates(), **options)), "cause unknown")
        self.assertNotEqual(c.summarise(ep, gates(), {"A"}), "cause unknown")
        ep.fired.add(4)
        ep.labels[4] = c.NA
        self.assertNotEqual(c.summarise(ep, gates()), "cause unknown")


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.table = [("A", c.CAL, POP, 100), ("Z", c.EVAL, POP, 100)]

    def test_first_failure(self):
        seen = []
        def evaluate(s, g, closed):
            seen.append(s)
            return [c.Episode([hit(j=i)]) for i in range(30 if s == 1 else 0)]
        result = c.descent({i: gates() for i in range(3)}, self.table, evaluate)
        self.assertEqual(seen, [2, 1])
        self.assertEqual(result["step"], 2)
        self.assertIsNone(c.descent({1: gates()}, self.table, evaluate)["step"])
        self.assertIsNone(c.descent({0: gates([])}, self.table, evaluate)["step"])

    def test_populations_close_simultaneously_then_balance(self):
        table = self.table + [("B", c.CAL, "6/0", 200), ("Y", c.EVAL, "6/2", 200)]
        self.assertEqual(c.provisional(table), 20 / 300)
        result = c.descent({0: gates()}, table, lambda *args: [])
        self.assertEqual(result["step"], 0)
        self.assertEqual(len(result["history"][0]["checks"]), 1)
        result = c.descent({0: gates([POP, "6/0"])}, table, lambda *a: self.fail("balance first"))
        self.assertIsNone(result["step"])

    def test_ownership_closure_and_recount(self):
        f, _, _ = synthetic(positions=[(0, 0), (0, .8), (0, 1.6)])
        rows = [hit(j, t, 2 if j == 1 else 1) for t in (51500, 52000, 52500) for j in range(3)]
        table = [("A", c.CAL, POP, 45), ("B", c.CAL, POP, 10), ("C", c.CAL, POP, 45),
                 ("Z", c.EVAL, POP, 100)]
        result = c.descent({0: gates()}, table, lambda s, g, closed: c.join(rows, f.geo, closed))
        self.assertEqual(result["closed"], ["B", "A"])
        self.assertEqual([r["n"] for r in result["history"][0]["checks"]], [3, 6, None])
        self.assertIsNone(result["step"])

    def test_gates_small_denominators(self):
        result = c.gate_step({POP: (0, 0)}, 0, [])
        self.assertFalse(result["thresholds"])
        self.assertFalse(result["G4"] or result["G6"] or result["enabled"])
        self.assertEqual(c.raised({POP: (2, 3)}, 4), {})
        counts = {POP: {k: [[5, 2, 1, 0, 0, 0, 0], 5] for k in ("raw", "residual")}}
        self.assertEqual(c.bases(counts, 1), {POP: [1, 1]})
        counts[POP]["raw"][1] = 0
        self.assertEqual(c.bases(counts, 1), {})

    def test_positive_and_false_fire_rules(self):
        obs = dict(pop=POP, thresholds=LEVELS, centre=0, t=52000, strength=1,
                   kind=c.WIDE, fired=[], accounts=True)
        def control(kind, fired=(), kept=True, mm=20):
            return dict(kind=kind, mm=mm, matched=True, pop=POP,
                        outcomes=[dict(obs, fired=fired)] if kept else [])
        controls = [control("I", mm=a) for a in c.C["amplitudes"] for _ in range(200)]
        for label, kind in ((4,"L4"), (5,"C2"), (6,"L6"), (7,"C6"), (8,"L8"), (9,"L9")):
            controls += [control(kind, [label])]*100
        for kind in ("C1", "C4", "C8"):
            controls += [control(kind, kept=False)]*100
        controls += [control("E")]*30 + [control("C3")]*100
        result = c.gate_step({POP: (0, 0)}, 0, controls)
        self.assertEqual(set(result["enabled"]), c.GATED)
        self.assertTrue(all(result[k] for k in ("G3", "G4", "G6")))
        sizes = {POP: {"C8/neighbourhoods": {"evaluable":False}}}
        self.assertNotIn(11, c.gate_step({POP:(0,0)}, 0, controls, sizes)["enabled"])
        controls.extend([control("C8")]*5)
        self.assertNotIn(11, c.gate_step({POP: (0, 0)}, 0, controls)["enabled"])

    def test_g5_8_excludes_untestable_items(self):
        obs = dict(pop=POP, thresholds=LEVELS, centre=0, t=52000, strength=1,
                   kind=c.WIDE, fired=[], accounts=True)
        def control(kind, fired=(), kept=True, mm=20, labels=None, failed=False):
            out = dict(obs, fired=fired, **({"labels": labels} if labels else {}))
            return dict(kind=kind, mm=mm, matched=True, pop=POP, failed=failed, outcomes=[out] if kept else [])
        base = [control("I", mm=a) for a in c.C["amplitudes"] for _ in range(200)]
        hits = [control("L8", [8], labels={8: c.FIRE})] * 100
        untestable = [control("L8", labels={8: c.NA})] * 100
        result = c.gate_step({POP: (0, 0)}, 0, base + hits + untestable)
        self.assertEqual(result["counts"]["G5/8/untestable"], [100, 200])
        self.assertEqual(result["counts"]["G5/8"], [100, 100])
        self.assertIn(8, result["enabled"])
        # Not testable is not a miss, but a testable miss and a failure still count.
        misses = [control("L8", labels={8: c.CLEAR})] * 100
        result = c.gate_step({POP: (0, 0)}, 0, base + hits + misses)
        self.assertEqual(result["counts"]["G5/8"], [100, 200])
        self.assertNotIn(8, result["enabled"])
        failed = [control("L8", labels={8: c.NA}, failed=True)] * 100
        result = c.gate_step({POP: (0, 0)}, 0, base + hits + failed)
        self.assertEqual(result["counts"]["G5/8/untestable"], [0, 200])
        self.assertEqual(result["counts"]["G5/8"], [100, 200])


class PipelineTests(unittest.TestCase):
    def test_synthetic_availability_binding_and_controls(self):
        from unittest.mock import patch
        f, m, _ = synthetic(positions=[(0, j*.15) for j in range(6)], start=50000, end=53000)
        files = {}
        def store(name, b):
            files[name] = b
            return runner.release.digest(b)
        with patch.object(runner, "write", store):
            runner.availability(f, m, {})
        table = json.loads(files["availability.json"])
        self.assertEqual(len(table["halves"]), 6)
        self.assertGreater(table["rate"], 0)
        self.assertEqual(table["rows"], runner.release.digest(files["rows.npz"]))
        self.assertEqual(set(runner.ROW.names), {"centre", "index", "duration", "rank", "valid", "mask"})
        rows = runner.restore_rows(f, m, files["rows.npz"])
        allowed = {(int(r["centre"]), int(f.cal.grid[r["index"]]), int(r["duration"]))
                   for r in rows if not r["mask"] and r["valid"] & 1}
        self.assertTrue(all((x["centre"], x["t"], x["d"]) in allowed
                            for x in table["controls"] if x["kind"] != "N"))
        table["controls"] = [x for x in table["controls"] if x["kind"] == "N"]
        self.assertEqual(len(table["controls"]), 6)
        rows = runner.restore_rows(f, m, files["rows.npz"])
        with patch.object(m, "mask", side_effect=AssertionError):
            controls = runner.controls(f, m, table)
            self.assertEqual(list(runner.real_hits(f, m, table["halves"], c.CAL,
                                                  {k[2]:LEVELS for k in table["exposure"]}, rows)), [])
        rows["index"][0] += 1
        with self.assertRaises(runner.release.Refusal):
            list(runner.real_hits(f, m, table["halves"], c.EVAL, {}, rows))
        self.assertTrue(controls["complete"])
        self.assertEqual(len(controls["candidates"]), c.C["replicates"])
        frozen = runner.thresholds(table, controls)
        self.assertIsNone(runner.calibration(table, frozen["steps"], f, m)["step"])

    def test_calendar_and_mask_edges(self):
        f, _, _ = synthetic()
        m = c.Metadata(f.geo, known=[("reg", 52180, 52300, 0, 0, 1)],
                       eruptions=[(51900, 0, 0)], events=[c.lb.Event("q", 51870, 0, 0, 10, 7)])
        co, post, listed, outside, edge = m.flags(0, 52200, D)
        self.assertFalse(co or edge)
        self.assertTrue(post and outside and listed)
        self.assertTrue(m.flags(0, 50050, D)[-1])
        self.assertTrue(m.flags(0, 54950, D)[-1])
        self.assertEqual(c.mjd_to_date(c.shift(c.date_to_mjd(c.mjd_to_date(57000).replace(
            year=2016, month=2, day=29)), 1)).day, 28)

    def test_busy_slot_and_masked_counts(self):
        positions = [(0, x*12) for x in range(10)]
        f, _, _ = synthetic(positions=positions)
        eps = [c.Episode([hit(j, masked=(j == 0))]) for j in range(10)]
        c.busy_dates(eps, f.geo, f.cal.grid)
        self.assertTrue(all(10 in e.fired for e in eps))
        self.assertEqual(len(c.unlabelled(eps, c.GATED)), 9)
        self.assertEqual(len(c.clusters(eps, c.GATED)), 0)

    def test_nominal_amplitude_and_gaps(self):
        f, m, _ = synthetic()
        item = dict(members=[0, 1, 2, 3, 4], seed=2, centre=0, t=52200, d=6)
        work, _ = c.injection(f, m, dict(item, kind="I", source="thrust", size=1, mm=10))
        def amplitude(j):
            name = f"S{j}"
            return np.linalg.norm(work.daily(name).en[-1] - f.daily(name).en[-1])
        self.assertAlmostEqual(c.offsets.kth_largest(map(amplitude, item["members"])), 10.)
        # The centre itself must move, or no source of this type can be kept.
        for style in ("thrust", "strike_slip"):
            for size, seed in itertools.product(range(3), range(20)):
                case = dict(item, kind="I", source=style, size=size, seed=seed, mm=10)
                work, _ = c.injection(f, m, case)
                self.assertAlmostEqual(c.offsets.kth_largest(map(amplitude, item["members"])), 10.)
                self.assertGreater(amplitude(0), 5)
        for azimuth, km in ((0, 11), (90, 21), (215, 6)):
            for lat, lon in ((0., 0.), (62., 179.95), (-45., -179.95)):
                there = c.displaced((lat, lon), azimuth, km)
                east, north, _ = c.sources.local_east_north(lat, lon, *there)
                self.assertAlmostEqual(float(east), km*1000*np.sin(np.radians(azimuth)), places=3)
                self.assertAlmostEqual(float(north), km*1000*np.cos(np.radians(azimuth)), places=3)
        work, md = c.injection(f, m, dict(item, kind="C6"))
        h, = at(work, md)
        self.assertIn(7, c.label_hit(work, md, h)[1])
        missing, md = c.injection(f, m, dict(item, kind="C7"))
        self.assertFalse(at(missing, md))


def positive_field():
    f, _, records = synthetic(True)
    network = f.geo.sites.copy()
    network[2] = replace(network[2], names=("S2", "S2b"))
    records["S2b"] = c.Daily(records["S2"].days, records["S2"].en.copy())
    for a in records.values():
        a.loading = np.zeros_like(a.en)
    geo = c.Geometry(network)
    return c.Field(geo, f.cal, records.__getitem__), c.Metadata(geo), records


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.f, self.m, self.data = positive_field()
        self.spec = dict(seed=2, centre=0, members=(0, 1, 2, 3, 4), t=52200, d=D, pop=POP)

    def test_all_injected_kinds_through_ladder(self):
        for kind in ("I", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "L4", "L6", "L8", "L9"):
            with self.subTest(kind=kind):
                item = dict(self.spec, kind=kind)
                if kind == "I":
                    item.update(source="thrust", size=1, ramp=7, mm=20)
                elif kind == "C8":
                    item.update(onset=item["t"] + 5)
                outcome = c.test_item(self.f, self.m, item)
                self.assertFalse(outcome["failed"])
                hits = outcome["outcomes"]
                if kind in ("C1", "C4", "C7", "C8"):
                    # C8: the transient itself starts after every measurement.
                    self.assertFalse(hits)
                else:
                    self.assertTrue(hits)
                if kind in ("C2", "C6", "L4", "L6", "L8", "L9"):
                    label = {"C2":5, "C6":7}.get(kind, int(kind[1:]))
                    self.assertTrue(any(label in h["fired"] for h in hits))
                if kind == "C3":
                    self.assertTrue(all(h["kind"] == c.WIDE for h in hits))
                if kind == "C8":
                    self.assertEqual(outcome["onset"], item["onset"])
        twice = dict(self.spec, kind="L9", variant="twice", repeat_years=[-2, 2])
        result = c.test_item(self.f, self.m, twice)
        self.assertTrue(any(9 in h["fired"] for h in result["outcomes"]))

    def test_transient_control_ends_before_the_onset(self):
        """No interval of a C8 item is refused, and none reaches the transient."""
        onset = self.spec["t"] + c.C["grid"]
        item = dict(self.spec, kind="C8", onset=onset)
        placed, measured = [], []
        make, measure = c.injection, c.batch
        def injection(field, meta, spec, **k):
            placed.append(spec["onset"])
            return make(field, meta, spec, **k)
        def batch(field, meta, members, ix, d, *a):
            measured.append((d, field.cal.grid[ix].copy()))
            return measure(field, meta, members, ix, d, *a)
        with patch.object(c, "injection", injection), patch.object(c, "batch", batch):
            c.test_item(self.f, self.m, item)
        self.assertEqual(placed, [onset + c.C["transient_lead"]])
        near = self.f.cal.grid[abs(self.f.cal.grid - item["t"]) <= c.C["match"]]
        self.assertEqual({d for d, _ in measured}, set(c.C["durations"]))
        for d, times in measured:
            np.testing.assert_array_equal(times, near)
            self.assertLess(times[-1] + c.radius(d), placed[0])

    def test_identical_fast_and_full_remeasurement(self):
        """Every control kind, on a clean field and on one with gaps."""
        kinds = [dict(kind="I", source="thrust", size=1, mm=20, ramp=40),
                 dict(kind="I", source="strike_slip", size=2, mm=5, ramp=0)]
        kinds += [dict(kind=f"C{k}") for k in range(1, 8)] + [dict(kind="C8", onset=52210)]
        kinds += [dict(kind=k) for k in ("L4", "L6", "L8")]
        kinds += [dict(kind="L9", variant="annual"), dict(kind="L9", variant="twice", repeat_years=[-2, 2])]
        for gaps in (False, True):
            f, m, data = positive_field()
            if gaps:
                for name, (lo, hi) in (("S1", (52150, 52190)), ("S3", (51800, 51900)), ("S2b", (52215, 52260))):
                    a = data[name]
                    a.en[(a.days >= lo) & (a.days < hi)] = np.nan
            for item in kinds:
                with self.subTest(gaps=gaps, kind=item["kind"], variant=item.get("variant", item.get("mm"))):
                    spec = dict(self.spec, **item)
                    full = c.test_item(f, m, spec, fast=False)
                    fast = c.test_item(f, m, spec)
                    self.assertEqual(runner.encode(fast), runner.encode(full))
        f, _, data = positive_field()
        event = c.lb.Event("q", self.spec["t"], 0, .13, 10, 7.5)
        gcmt = dict(mw=7.5, m0=10**(1.5*7.5+9.1), clat=0., clon=.13, cdepth_km=10.,
                    plane1=(45., 15., 90.), plane2=(225., 75., 90.))
        meta = c.Metadata(f.geo, [event], {"q": gcmt})
        plane = c.event_prediction(gcmt, f.geo.pos)[0]
        for j, site in enumerate(f.geo.sites):
            for name in site.names:
                data[name].en[data[name].days >= event.day] += plane[j]
        item, = c.recall_items(f, meta)
        with self.subTest(kind="E"):
            self.assertEqual(runner.encode(c.test_item(f, meta, item)), runner.encode(c.test_item(f, meta, item, fast=False)))
        injected, _ = c.injection(self.f, self.m, dict(self.spec, kind="L4"))
        self.assertIs(injected.raw(4, D), self.f.raw(4, D))
        self.assertIs(injected.series(self.spec["members"], D)[2], self.f.series(self.spec["members"], D)[2])

    def test_earthquake_recall_and_fit(self):
        event = c.lb.Event("q", self.spec["t"], 0, .13, 10, 7.5)
        gcmt = dict(mw=7.5, m0=10**(1.5*7.5+9.1), clat=0., clon=.13, cdepth_km=10.,
                    plane1=(45., 15., 90.), plane2=(225., 75., 90.))
        meta = c.Metadata(self.f.geo, [event], {"q":gcmt})
        plane = c.event_prediction(gcmt, self.f.geo.pos)[0]
        for j, site in enumerate(self.f.geo.sites):
            for name in site.names:
                a = self.data[name]
                a.en[a.days >= event.day] += plane[j]
        item, = c.recall_items(self.f, meta)
        self.assertGreaterEqual(item["mm"], c.C["large_mm"])
        result = c.test_item(self.f, meta, item)
        self.assertTrue(result["eligible"])
        self.assertTrue(any(x["accounts"] and x["labels"][1] == c.ACCOUNTS for x in result["outcomes"]))
        with patch.object(self.f, "series", side_effect=AssertionError):
            dropped = c.test_item(self.f, self.m, item)
        self.assertFalse(dropped["eligible"])
        self.assertGreater(dropped["dropped_rows"], 0)
        self.assertFalse(dropped["outcomes"])
        from collections import Counter
        meta.near.clear()
        counts = Counter()
        self.assertFalse(list(c.recall_items(self.f, meta, counts)))
        self.assertEqual(counts["unmasked_items"], 1)

    def test_removal_uses_replacements_and_three_states(self):
        for j in (0, 1, 2):
            for n in self.f.geo.sites[j].names:
                a = self.data[n]
                a.en[a.days >= self.spec["t"], 0] += 20
        h, = at(self.f, self.m)
        self.assertEqual(c.remeasure(self.f, h), c.FIRE)
        self.assertEqual(c.remeasure(self.f, h, dropped={2}), c.ACCOUNTS)
        self.assertEqual(c.remeasure(self.f, h, stations={"S0"}), c.ACCOUNTS)
        self.assertEqual(c.remeasure(self.f, h, dropped={1, 2, 3}), c.NA)
        self.assertEqual(c.remeasure(self.f, h, dropped={0, 1, 2}), c.NA)

    def test_logged_centre_with_unmoved_neighbours(self):
        a = self.data["S0"]
        a.en[a.days >= self.spec["t"], 0] += 25
        meta = c.Metadata(self.f.geo, steps={"S0":[self.spec["t"]]})
        self.assertFalse(at(self.f, meta))
        # Isolate the label predicate even when there is no three-site hit.
        h = hit(witnesses=((0, 440),))
        states, fired = c.label_hit(self.f, meta, h)
        self.assertIn(4, fired)
        self.assertEqual(states[4], c.NA)
        # A true hit with the two outer neighbours still at their null values.
        for n in ("S1", "S2", "S2b"):
            rec = self.data[n]
            rec.en[rec.days >= self.spec["t"], 0] += 20
        fresh = c.Field(self.f.geo, self.f.cal, self.data.__getitem__)
        measured, = at(fresh, meta)
        self.assertEqual(len(measured.witnesses), 3)
        self.assertIn(4, c.label_hit(fresh, meta, measured)[1])

    def test_short_entry_inclusive_overlap(self):
        t = self.spec["t"]
        edge = t + c.radius(D) + c.C["pad"] + c.C["list_tol"]
        known = [("region", a, a, 0., 0., 1.) for a in (t-400, edge, t+400)]
        meta = c.Metadata(self.f.geo, known=known)
        self.assertTrue(meta.mask(0, t, D))
        self.assertFalse(meta.mask(0, t-1, D))
        injected, md = c.injection(self.f, meta, dict(self.spec, kind="L4"))
        h, = at(injected, md)
        self.assertTrue(h.masked)
        self.assertIn(3, c.label_hit(injected, md, h)[1])

    def test_asynchronous_and_synchronous(self):
        for j, delay in enumerate((0, 0, 8)):
            for n in self.f.geo.sites[j].names:
                a = self.data[n]
                a.en[a.days >= self.spec["t"]+delay, 0] += 20
        h, = at(self.f, self.m)
        self.assertIn(5, c.label_hit(self.f, self.m, h)[1])
        self.assertNotIn(5, c.label_hit(self.f, self.m, replace(h, witnesses=h.witnesses[:2]))[1])

    def test_errors_propagate(self):
        for error in (ValueError, ArithmeticError):
            with patch.object(c, "test_item", side_effect=error), self.assertRaises(error):
                runner.task(self.f, self.m, {}, dict(kind="I"))
        # No clock decides an item: a timeout error is not swallowed either.
        with patch.object(c, "test_item", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            runner.task(self.f, self.m, {}, dict(kind="I"))


class ReportTests(unittest.TestCase):
    def test_split_is_stratified_and_seeded(self):
        dominant, tiles = {}, {}
        for rank in range(4):
            for flag in (False, True):
                for i in range(8):
                    key = f"{rank}-{flag}-{i}"
                    dominant[key] = rank
                    tiles[key] = dict(not_blind=["boso"] if flag else [])
        halves = c.split_units(dominant, tiles)
        self.assertEqual(halves, c.split_units(dict(reversed(list(dominant.items()))), tiles))
        for rank in range(4):
            for flag in (False, True):
                self.assertEqual(sum(halves[f"{rank}-{flag}-{i}"] == c.CAL for i in range(8)), 4)

    def test_loose_g4_preserves_last_pass(self):
        table = [("A", c.CAL, POP, 10), ("Z", c.EVAL, POP, 10)]
        bad = dict(gates(), G4=False)
        self.assertIsNone(c.descent({1:bad}, table, lambda *x: [])["step"])
        result = c.descent({2:gates(), 1:bad, 0:gates()}, table, lambda *x: [])
        self.assertEqual(result["step"], 2)
        self.assertEqual([x["reason"] for x in result["history"]], ["passed", "G4"])

    def test_distinct_sampling_and_shortfalls(self):
        rows = [dict(centre=i, members=(i, i+1, i+2), t=52200, d=D) for i in range(200)]
        prior = [dict(centre=i, members=(i, i+1, i+2), d=D, onset=52200,
                      prior=list(range(51500, 52200, 5))) for i in range(32)]
        plan = c.schedule({POP:dict(all=rows, multi=rows[:3], prior=prior)}, [], [])
        counts = c.denominators([POP], plan)[POP]
        self.assertEqual(counts["L6"]["shortfall"], 97)
        self.assertTrue(counts["C8/neighbourhoods"]["evaluable"])
        self.assertTrue(counts["C8/vectors"]["evaluable"])
        for kind in ("I", "C1", "C8", "L4", "L6", "L8", "L9"):
            selected = [x for x in plan if x["kind"] == kind]
            keys = {(x["centre"], x["t"], x["d"], x.get("mm")) for x in selected}
            self.assertEqual(len(keys), len(selected))
        for mm in c.C["amplitudes"]:
            self.assertEqual(len({x["centre"] for x in plan if x.get("mm")==mm}), 200)
        from collections import Counter
        n = Counter(x["seed"] for x in plan if x["kind"] == "C8")
        self.assertEqual(len(n), 30)
        self.assertEqual(set(n.values()), {3, 4})

    def test_l8_draws_only_from_loaded_pool(self):
        rows = [dict(centre=i, members=(i, i+1, i+2), t=52200, d=D) for i in range(200)]
        loaded = rows[10:15]
        plan = c.schedule({POP: dict(all=rows, multi=rows[:3], loaded=loaded)}, [], [])
        l8 = [x for x in plan if x["kind"] == "L8"]
        self.assertEqual(sorted(x["centre"] for x in l8), [10, 11, 12, 13, 14])
        self.assertEqual(c.denominators([POP], plan)[POP]["L8"]["shortfall"], c.C["minima"]["positive"] - 5)
        none = c.schedule({POP: dict(all=rows, multi=rows[:3])}, [], [])
        self.assertFalse([x for x in none if x["kind"] == "L8"])

    def test_loading_ready_and_loaded_pool(self):
        from types import SimpleNamespace
        n = c.C["campaign_sites"]
        missing = {(n - 1, 3)}
        field = SimpleNamespace(cal=SimpleNamespace(grid=np.arange(52000, 52010)),
                                predictions=lambda j, i, d: None if (j, i) in missing else np.zeros(d))
        spec = dict(three=tuple(range(n)), t=52003, d=D)
        self.assertFalse(c.loading_ready(field, spec))
        self.assertTrue(c.loading_ready(field, dict(spec, t=52004)))
        self.assertFalse(c.loading_ready(field, dict(spec, t=52004, three=tuple(range(n - 1)))))
        self.assertFalse(c.loading_ready(field, dict(spec, t=52004, three=())))
        pools = {POP: dict(all=[spec, dict(spec, t=52004), dict(spec, t=52005, three=())])}
        runner.add_loaded(pools, field)
        self.assertEqual(pools[POP]["loaded"], [dict(spec, t=52004)])

    def test_scan_closed_units_and_crossmatch(self):
        f, meta, data = positive_field()
        for a in data.values():
            a.en[a.days >= 52200, 0] += 20
        levels = {f"6/{i}": LEVELS for i in range(4)}
        g = gates(levels)
        halves = {s.unit: c.CAL if j < 2 else c.EVAL for j, s in enumerate(f.geo.sites)}
        bound = dict(halves=halves, exposure=[(u, h, p, 10) for u, h in halves.items() for p in levels])
        prior = [dict(first=52190, last=52210, lat=[0], lon=[0])]
        frozen = dict(step=0, thresholds=levels, closed=["A"])
        result = runner.scan(bound, g, frozen, dict(candidates=[[]]), f, meta, prior=prior)
        self.assertTrue(any(row["closed"] for row in result["episodes"]))
        self.assertTrue(all(row["summary"] != "cause unknown" for row in result["episodes"] if row["closed"]))
        self.assertEqual(set(result["units"]), set(halves))
        self.assertTrue(any(not r["real"] for r in result["units"].values()))
        self.assertTrue(result["cross_match"]["T021_to_T026"][0])
        self.assertTrue(any(result["cross_match"]["T026_to_T021"].values()))
        self.assertTrue(all(len(row["labels"]) == 11 for row in result["episodes"]))
        runner.encode(result)

    def test_intervals(self):
        self.assertIsNone(c.share(0, 0)["exact95"])
        np.testing.assert_allclose(c.share(0, 10)["exact95"], [0., 1.-.025**.1])
        np.testing.assert_allclose(c.share(10, 10)["exact95"], [.025**.1, 1.])

    def test_worker_null_table_equivalence(self):
        f, m, _ = synthetic(start=50500, end=53500)
        halves = {site.unit:c.CAL for site in f.geo.sites}
        plan = [dict(kind="C6", id=0, centre=0, members=(0, 1, 2, 3, 4), t=52200, d=D, seed=3, pop=POP),
                dict(kind="N", id=1, centre=0)]
        binding = dict(controls=plan, halves=halves, exposure=[("A", c.CAL, f"{d}/1", 1) for d in c.C["durations"]])
        expected = runner.controls(f, m, binding)
        with runner.workers(f, m, halves, prime=True) as pool:
            actual = runner.controls(f, m, binding, pool)
        self.assertEqual(runner.encode(expected), runner.encode(actual))


class ShardTests(unittest.TestCase):
    """Sharded runs plus merge must write exactly the unsharded output."""
    WEIGHTS = [8, 6]
    EXPECTED = dict(head="h", binding="b", previous="p", of=2, weights=WEIGHTS,
                    libraries=runner.environment()["libraries"],
                    machines=[dict(machine=x, host=runner.host_hash()) for x in "AB"])

    def run_shards(self, step, binding, inputs, f, m, weights=WEIGHTS, expected=EXPECTED):
        out = []
        for k in range(1, len(weights) + 1):
            payload = runner.shard_payload(step, binding, f, m, None, None, inputs, k, weights)
            body, link = runner.shard_record(step, payload, k, weights, expected, "ABCDEFGHI"[k - 1])
            out.append((link, body))
        return out

    def merged(self, step, binding, inputs, f, m, envelopes, expected=EXPECTED):
        return runner.encode(runner.merge_shards(step, binding, inputs, envelopes, expected, f, m))

    def controls_case(self):
        f, m, _ = synthetic(start=50500, end=53500)
        halves = {site.unit: c.CAL for site in f.geo.sites}
        plan = [dict(kind="C6", id=i, centre=0, members=(0, 1, 2, 3, 4), t=52200 + 40*i, d=D, seed=3+i, pop=POP)
                for i in range(6)] + [dict(kind="N", id=6, centre=0), dict(kind="N", id=7, centre=1)]
        binding = dict(controls=plan, halves=halves, exposure=[("A", c.CAL, f"{d}/1", 1) for d in c.C["durations"]])
        return f, m, binding

    def scan_case(self):
        f, meta, data = positive_field()
        for a in data.values():
            a.en[a.days >= 52200, 0] += 20
        levels = {f"6/{i}": LEVELS for i in range(4)}
        halves = {s.unit: c.CAL if j < 2 else c.EVAL for j, s in enumerate(f.geo.sites)}
        weight = {c.CAL: sum(h == c.EVAL for h in halves.values()), c.EVAL: sum(h == c.CAL for h in halves.values())}
        binding = dict(halves=halves, exposure=[(u, h, p, weight[h]) for u, h in halves.items() for p in levels])
        strict = {p: (8, 8) for p in levels}
        steps = {"1": gates(levels), "0": dict(gates(levels), thresholds=strict)}
        frozen = dict(step=1, thresholds=levels, closed=["A"])
        inputs = dict(decision=dict(steps=steps, base=sorted(levels)), frozen=frozen,
                      controls=dict(candidates=[[]], summary={}),
                      prior=[dict(first=52190, last=52210, lat=[0], lon=[0])])
        return f, meta, binding, inputs

    def test_partition_follows_weights(self):
        keys = [f"item/{i}" for i in range(14000)]
        counts = np.bincount([runner.shard_of(x, self.WEIGHTS) for x in keys], minlength=3)
        self.assertAlmostEqual(counts[1] / len(keys), 8/14, delta=.015)
        self.assertEqual(counts[0], 0)
        self.assertEqual([runner.shard_of(x, [1, 1]) for x in keys[:50]],
                         [runner.shard_of(x, [1, 1]) for x in keys[:50]])

    def test_controls_sharded_equals_unsharded(self):
        f, m, binding = self.controls_case()
        expected = runner.encode(runner.controls(f, m, binding))
        envelopes = self.run_shards("controls", binding, {}, f, m)
        sizes = [len(json.loads(link)) and len(runner.unpack(json.loads(body))["payload"]["keys"])
                 for link, body in envelopes]
        self.assertEqual(sum(sizes), len(binding["controls"]))
        self.assertTrue(all(sizes))
        self.assertEqual(self.merged("controls", binding, {}, f, m, envelopes), expected)

    def test_calibration_and_scan_sharded_equal_unsharded(self):
        f, m, binding, inputs = self.scan_case()
        for step in ("calibration", "scan"):
            with self.subTest(step=step):
                expected = runner.encode(runner.stage_result(step, binding, f, m, None, None, inputs))
                envelopes = self.run_shards(step, binding, inputs, f, m)
                self.assertEqual(self.merged(step, binding, inputs, f, m, envelopes), expected)

    def test_merge_refusals(self):
        f, m, binding = self.controls_case()
        good = self.run_shards("controls", binding, {}, f, m)
        foreign = self.run_shards("controls", binding, {}, f, m, expected=dict(self.EXPECTED, head="other"))
        other_binding = self.run_shards("controls", binding, {}, f, m, expected=dict(self.EXPECTED, binding="x"))
        other_weights = self.run_shards("controls", binding, {}, f, m, weights=[1, 1])
        other_libraries = self.run_shards("controls", binding, {}, f, m, expected=dict(
            self.EXPECTED, libraries=dict(self.EXPECTED["libraries"], numpy="0")))
        link, body = good[0]
        tampered = (link, body.replace(b'"keys"', b'"keys" ', 1))
        cases = dict(missing=good[:1], duplicated=[good[0], good[0]], foreign_commit=[foreign[0], good[1]],
                     foreign_binding=[good[0], other_binding[1]], swapped=good[::-1], tampered=[tampered, good[1]],
                     mixed_weights=[good[0], other_weights[1]], weights_not_inputs=other_weights,
                     libraries=[good[0], other_libraries[1]])
        for name, envelopes in cases.items():
            with self.subTest(case=name), self.assertRaises(runner.release.Refusal):
                runner.merge_shards("controls", binding, {}, envelopes, self.EXPECTED, f, m)

    def test_merge_refuses_wrong_coverage(self):
        f, m, binding = self.controls_case()
        good = self.run_shards("controls", binding, {}, f, m)
        record = runner.unpack(json.loads(good[1][1]))
        record["payload"]["keys"] = record["payload"]["keys"][:-1]
        record["payload"]["results"] = record["payload"]["results"][:-1]
        body = runner.shard_bytes(record)
        link = json.loads(good[1][0])
        link["sha256"] = runner.release.digest(body)
        with self.assertRaises(runner.release.Refusal):
            runner.merge_shards("controls", binding, {}, [good[0], (runner.encode(link), body)], self.EXPECTED, f, m)

    def test_pack_roundtrip(self):
        from collections import Counter
        value = dict(a=(1, 2.5, float("inf")), b=Counter({("6/1", "raw"): 2}), c={(0, "x", 1): [None, True]},
                     d=np.float64(.1), e=np.arange(3))
        back = runner.unpack(json.loads(runner.shard_bytes(value)))
        self.assertEqual(back["a"], (1, 2.5, float("inf")))
        self.assertEqual(back["b"], Counter({("6/1", "raw"): 2}))
        self.assertEqual(back["c"], {(0, "x", 1): [None, True]})
        self.assertEqual(back["e"], [0, 1, 2])

    def test_merge_without_every_shard_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder, Synthetic(folder, inline=True) as run:
            run.run(mode="shard", shard=1, of=2, weights=run.WEIGHTS, machine="A")
            link = json.loads(run.result("controls_shard1of2_link"))
            self.assertEqual((link["previous"], link["head"], link["weights"]), ("prev", "head", run.WEIGHTS))
            with self.assertRaisesRegex(runner.release.Refusal, "missing shard"):
                run.run(mode="merge", of=2)

    def test_merge_refuses_misfiled_results_and_blocks(self):
        f, m, binding = self.controls_case()
        good = self.run_shards("controls", binding, {}, f, m)

        def edited(envelope, change):
            record = runner.unpack(json.loads(envelope[1]))
            change(record["payload"])
            body = runner.shard_bytes(record)
            link = json.loads(envelope[0])
            link["sha256"] = runner.release.digest(body)
            return runner.encode(link), body

        def swap_ids(payload):
            (a, ra), (b, rb), *rest = payload["results"]
            payload["results"] = [[a, rb], [b, ra], *rest][::-1]
        with self.assertRaisesRegex(runner.release.Refusal, "results differ from their items"):
            runner.merge_shards("controls", binding, {}, [edited(good[0], swap_ids), good[1]], self.EXPECTED, f, m)

        f, m, binding, inputs = self.scan_case()
        for step in ("calibration", "scan"):
            shards = self.run_shards(step, binding, inputs, f, m)
            donor = max(range(2), key=lambda k: len(runner.unpack(json.loads(shards[k][1]))["payload"]["blocks"]))
            moved = runner.unpack(json.loads(shards[donor][1]))["payload"]["blocks"][0]
            cases = dict(dropped=[edited(shards[donor], lambda p: p.__setitem__("blocks", p["blocks"][1:])),
                                  shards[1 - donor]],
                         foreign=[shards[donor], edited(shards[1 - donor], lambda p: p["blocks"].append(moved))])
            cases["foreign"] = cases["foreign"] if donor == 0 else cases["foreign"][::-1]
            cases["dropped"] = cases["dropped"] if donor == 0 else cases["dropped"][::-1]
            for name, envelopes in cases.items():
                with self.subTest(step=step, case=name),                         self.assertRaisesRegex(runner.release.Refusal, "blocks differ from their units"):
                    runner.merge_shards(step, binding, inputs, envelopes, self.EXPECTED, f, m)

    def test_shard_must_match_inputs_machine_and_weights(self):
        host = runner.host_hash()
        self.assertRegex(host, "^[0-9a-f]{12}$")
        inventory = dict(weights=[8, 6], machines=[dict(machine="A", host=host, speed=1.),
                                                   dict(machine="B", host="0" * 12, speed=.75)])
        runner.check_shard_machine(dict(shard=1, of=2, weights=[8, 6], machine="A"), inventory, host)
        for how, where in ((dict(shard=1, of=2, weights=[7, 7], machine="A"), host),
                           (dict(shard=2, of=2, weights=[8, 6], machine="B"), host),
                           (dict(shard=1, of=2, weights=[8, 6], machine="B"), host),
                           (dict(shard=1, of=2, weights=[8, 6], machine="A"), "0" * 12)):
            with self.subTest(how=how, where=where), self.assertRaises(runner.release.Refusal):
                runner.check_shard_machine(how, inventory, where)

    def test_bounds_follow_estimate_share_and_speed(self):
        inventory = dict(weights=[8, 6], machines=[dict(host="a", speed=1.), dict(host="b", speed=.75)])
        est, factor = c.C["estimate_hours"], c.C["bound_factor"]
        self.assertAlmostEqual(runner.bound_hours("scan", dict(mode="full"), inventory, "b"), est["scan"] / .75 * factor)
        self.assertAlmostEqual(runner.bound_hours("controls", dict(mode="shard", shard=2, of=2, weights=[8, 6]),
                                                  inventory, "b"), est["controls"] * 6 / 14 / .75 * factor)
        self.assertIsNone(runner.bound_hours("inputs", dict(mode="full"), inventory, "a"))
        with self.assertRaises(runner.release.Refusal):
            runner.bound_hours("scan", dict(mode="full"), inventory, "unknown")

    def test_machines_from_committed_speed_files(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / runner.SPEED_DIR).mkdir(parents=True)
            for label, speed in (("B", .7), ("A", 1.)):
                (root / runner.SPEED_DIR / f"speed_{label}.json").write_bytes(
                    runner.encode(dict(machine=label, host=label * 12, cpu="x", speed=speed)))
            with patch.object(runner.release, "ROOT", root), \
                    patch.object(runner.release, "_committed", lambda files: {x: "h" for x in files}):
                rows, weights = runner.machines()
            self.assertEqual([r["machine"] for r in rows], ["A", "B"])
            self.assertEqual(weights, [100, 70])
            for bad in (dict(machine="B", host="b", cpu="x", speed=None), dict(machine="C", host="b", cpu="x", speed=.7)):
                (root / runner.SPEED_DIR / "speed_B.json").write_bytes(runner.encode(bad))
                with self.subTest(bad=bad), patch.object(runner.release, "ROOT", root), \
                        patch.object(runner.release, "_committed", lambda files: {x: "h" for x in files}), \
                        self.assertRaises(runner.release.Refusal):
                    runner.machines()

    def test_merge_refuses_shard_from_other_machine(self):
        f, m, binding = self.controls_case()
        good = self.run_shards("controls", binding, {}, f, m)
        self.assertEqual(self.merged("controls", binding, {}, f, m, good),
                         runner.encode(runner.merge_shards("controls", binding, {}, good, self.EXPECTED, f, m)))
        swapped = dict(self.EXPECTED, machines=self.EXPECTED["machines"][::-1])
        other_host = dict(self.EXPECTED, machines=[self.EXPECTED["machines"][0], dict(machine="B", host="0" * 12)])
        for expected in (swapped, other_host):
            with self.subTest(expected=expected["machines"]),                     self.assertRaisesRegex(runner.release.Refusal, "machine differs"):
                runner.merge_shards("controls", binding, {}, good, expected, f, m)

    def test_unknown_blas_kernel_refused(self):
        with patch.object(runner, "blas_core", lambda module: None),                 self.assertRaisesRegex(runner.release.Refusal, "BLAS kernel unknown"):
            runner.environment()
        libraries = runner.environment()["libraries"]
        for bad in (dict(libraries, scipy_blas_core=None), dict(libraries, openblas_coretype=None),
                    dict(libraries, mkl_cbwr="AVX512")):
            with self.subTest(bad=bad), self.assertRaises(runner.release.Refusal):
                runner.check_libraries(bad)

    def test_blas_settings_recorded_and_merge_refuses_others(self):
        libraries = runner.environment()["libraries"]
        self.assertEqual((libraries["openblas_coretype"], libraries["mkl_cbwr"]), ("Haswell", "AVX2"))
        f, m, binding = self.controls_case()
        good = self.run_shards("controls", binding, {}, f, m)
        other = self.run_shards("controls", binding, {}, f, m, expected=dict(
            self.EXPECTED, libraries=dict(libraries, numpy_blas_core="SkylakeX")))
        with self.assertRaisesRegex(runner.release.Refusal, "different libraries"):
            runner.merge_shards("controls", binding, {}, [good[0], other[1]], self.EXPECTED, f, m)


class DropTests(unittest.TestCase):
    def test_injected_fields_are_freed_without_the_collector(self):
        import gc, weakref
        f, m, _ = positive_field()
        made, plain = [], c.Field.__init__
        def init(self, *a, **k):
            plain(self, *a, **k)
            made.append(weakref.ref(self))
        spec = dict(seed=2, centre=0, members=(0, 1, 2, 3, 4), t=52200, d=D, pop=POP)
        gc.collect()
        gc.disable()
        try:
            with patch.object(c.Field, "__init__", init):
                for kind, more in (("I", dict(source="thrust", size=1, mm=20, ramp=7)), ("L4", {}), ("L8", {})):
                    self.assertTrue(c.test_item(f, m, dict(spec, kind=kind, **more))["outcomes"])
            self.assertGreater(len(made), 3)           # removal fields are among them
            self.assertEqual([x for x in made if x() is not None], [])
        finally:
            gc.enable()

    def test_evicted_removal_fields_are_freed(self):
        import gc, weakref
        f, _, _ = positive_field()
        gc.collect()
        gc.disable()
        try:
            works = [weakref.ref(c._retry_field(f, {f"S{j}"}, False)[0]) for j in range(9)]
            self.assertEqual([x() is not None for x in works], [False]*8 + [True])
            f.drop_retries()
            self.assertIsNone(works[-1]())
        finally:
            gc.enable()


# Whole stages on synthetic stations, with real worker processes and files.
def boundary(cache, step):
    """The release boundary of a synthetic run, for this process."""
    release = runner.release
    release.CACHE, release.ROOT = Path(cache), Path(cache).parent
    release._guard, release._main = (lambda: None), (lambda: step)


def stage_worker(cache, prefix, *args):
    boundary(cache, prefix.split("_")[0])
    runner._init_mapped(prefix, *args)


def faulty_task(item):
    """Fails at one item, once or always, as the environment says."""
    import os
    kind, i, flag = os.environ["T026_FAULT"].split("|")
    if item["id"] == int(i) and not Path(flag).exists():
        if kind == "code":
            raise ValueError("code error")
        Path(flag).touch()
        if kind == "kill":
            os._exit(3)
        raise np._core._exceptions._ArrayMemoryError((300, 2000, 2), np.dtype("f8"))
    return runner.task(*runner._WORK[:3], item)


class InlinePool:
    """A pool in this process, for the tests that are not about processes."""
    def __init__(self, n, initializer, initargs):
        import pickle
        initializer(*pickle.loads(pickle.dumps(initargs)))       # copies, as a process gets

    def __enter__(self):
        return self

    def map(self, function, jobs, chunksize=1, buffersize=None):
        return map(function, jobs)

    def __exit__(self, *error):
        import gc
        runner._WORK[0].drop()
        runner._WORK = None                # close the mapped files
        gc.collect()


class Synthetic:
    """Patches that stand for the released data, the registration and the cache."""
    WEIGHTS = [8, 6]

    def __init__(self, folder, step="controls", workers=(2,), blocks=3, inline=False):
        self.root, self.step = Path(folder).resolve(), step
        self.cache, self.workers, self.blocks = self.root / "cache", workers, blocks
        self.binding = self.inputs = None
        self.inline = inline

    def stream(self, *, with_loading=False):
        for name, a in self.records.items():
            j = self.geo.by_name[name]
            yield name, dict(mjd=a.days, east=a.en[:, 0]/1000, north=a.en[:, 1]/1000,
                             bad_sigma=np.zeros(len(a.days), bool)), dict(
                lat=self.geo.pos[j][0], lon=self.geo.pos[j][1]), np.zeros_like(a.en) if with_loading else None

    def restore(self, field, meta, _):
        meta.site_masks = {d: np.array([meta.mask(j, field.cal.grid, d) for j in range(len(field.geo.sites))])
                           for d in c.C["durations"]}

    def __enter__(self):
        from contextlib import ExitStack
        from functools import partial
        from itertools import cycle
        self.cache.mkdir(exist_ok=True)
        (self.root / "tiles.json").write_text('{"tiles": {}}')
        (self.cache / "rows.npz").touch()
        f, _, self.records = synthetic(True, start=50500, end=53500)
        for a in self.records.values():
            a.en[a.days >= 52200, 0] += 20
        self.geo = f.geo
        release, host, counts = runner.release, runner.host_hash(), cycle(self.workers)
        self.stack = ExitStack()
        for target, name, value in [
                (release, "CACHE", self.cache), (release, "ROOT", self.root), (release, "TILES", "tiles.json"),
                (release, "_guard", lambda: None), (release, "_main", lambda: self.step),
                (release, "load_station_released", self.stream),
                (release, "read_catalogue_released", lambda kind="comcat": ((), ()) if kind == "lists" else []),
                (release, "read_gcmt_released", list), (release, "read_steps_released", dict),
                (runner, "restore_rows", self.restore), (runner, "stage_inputs", lambda step: self.inputs),
                (runner, "prerequisites", lambda step, fetch: (self.binding, "prev")),
                (runner, "worker_count", lambda limit: min(limit, next(counts))),
                (runner, "BLOCK", dict.fromkeys(runner.BLOCK, self.blocks)),
                (runner, "position", lambda previous, inventory: dict(
                    head="head", binding="b", previous=previous, weights=self.WEIGHTS,
                    libraries=runner.environment()["libraries"], machines=[dict(machine=x, host=host) for x in "AB"]))]:
            self.stack.enter_context(patch.object(target, name, value))
        if self.inline:
            self.stack.enter_context(patch.object(runner, "ProcessPoolExecutor", InlinePool))
        else:
            self.stack.enter_context(patch.object(runner, "_init_mapped", partial(stage_worker, str(self.cache))))
        self.field, self.meta, _ = runner.context(53500, True)
        units = sorted({s.unit for s in self.field.geo.sites})
        halves = {u: (c.CAL, c.EVAL)[i % 2] for i, u in enumerate(units)}
        self.levels = {f"{d}/{k}": LEVELS for d in c.C["durations"] for k in range(4)}
        plan = [dict(kind=k, id=i, centre=0, members=[0, 1, 2, 3, 4], t=52200 - 40*(i % 3), d=D, seed=3+i, pop=POP)
                for i, k in enumerate(("C6", "L4", "C1", "C6", "L9", "C7", "C6"))]
        plan += [dict(kind="N", id=7+j, centre=j) for j in range(5)]
        self.binding = dict(controls=plan, halves=halves, exposure=[
            (u, h, p, 10) for u, h in halves.items() for p in self.levels])
        self.inputs = {}
        self.inventory = dict(end=53500, weights=self.WEIGHTS,
                              machines=[dict(machine=x, host=host, speed=1.) for x in "AB"])
        if self.step in ("calibration", "scan"):
            strict = {p: (8, 8) for p in self.levels}
            steps = {"1": gates(self.levels), "0": dict(gates(self.levels), thresholds=strict)}
            ix = np.flatnonzero(abs(self.field.cal.grid - 52200) <= 20).tolist()
            unit = self.field.geo.sites
            rows = [[[j, *(k for k in range(5) if k != j)], ix[j:], d, f"{d}/1", halves[unit[j].unit], [0]*5]
                    for j in range(5) for d in c.C["durations"]]
            slid = dict(candidates=[rows, [], rows[::-1], [row[:5] + [[0, 0, 0, 1, -1]] for row in rows[3:6]]],
                        summary=dict(tasks=1), pooled={})
            self.inputs = dict(decision=dict(steps=steps, base=sorted(self.levels)),
                               frozen=dict(step=1, thresholds=self.levels, closed=units[:1]), controls=slid, prior=[])
        return self

    def __exit__(self, *error):
        self.stack.__exit__(*error)

    def expected(self):
        """The plain computation in this process, without files or blocks."""
        return runner.encode(runner.stage_result(self.step, self.binding, self.field, self.meta, None, None, self.inputs))

    def run(self, **how):
        import contextlib, io
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            runner.execute(self.step, self.inventory, how or dict(mode="full"))
        return out.getvalue(), err.getvalue()

    def result(self, name=None):
        return (self.cache / f"{name or self.step}.json").read_bytes()

    def reset(self):
        for path in self.cache.glob(self.step + "*"):
            path.unlink()


def killed_run(folder):
    """The process ends without any clean-up right after its second block."""
    import os
    with Synthetic(folder) as run:
        store, seen = runner.release.write_work, []
        def write(name, parts):
            sha = store(name, parts)
            seen.append(name)
            if sum("_items" in x for x in seen) == 2:
                os._exit(9)
            return sha
        with patch.object(runner.release, "write_work", write):
            run.run()


class StageTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def fault(self, kind, i=4):
        import os
        from contextlib import ExitStack
        stack = ExitStack()
        flag = Path(self.folder.name) / "fault"
        stack.enter_context(patch.dict(os.environ, T026_FAULT=f"{kind}|{i}|{flag}"))
        stack.enter_context(patch.object(runner, "_task", faulty_task))
        stack.enter_context(patch.object(runner.time, "sleep", lambda s: None))
        return stack

    def test_controls_bytes_for_any_number_of_workers(self):
        for workers in ((1,), (4,), (3, 1, 2)):
            with self.subTest(workers=workers), Synthetic(self.folder.name, workers=workers, blocks=5) as run:
                run.reset()
                out, _ = run.run()
                self.assertEqual(run.result(), run.expected())
                self.assertRegex(out.splitlines()[0], r"^[-0-9]+ [:0-9]+ controls items 1/3 workers \d free [0-9.]+ GB$")
                self.assertEqual(len(out.splitlines()), 3)
                self.assertEqual([p.name for p in (run.cache / "work").iterdir()], ["controls_full_run.lock"])
                self.assertEqual(run.run()[0], "controls is complete\n")
                with patch.object(runner, "prerequisites", lambda step, fetch: (run.binding, "other")), \
                        self.assertRaisesRegex(runner.release.Refusal, "belongs to another run"):
                    run.run()

    def test_every_long_stage_full_and_merged(self):
        for step in ("controls", "calibration", "scan"):
            with self.subTest(step=step), Synthetic(self.folder.name, step, blocks=60, inline=True) as run:
                expected = run.expected()
                run.run()
                self.assertEqual(run.result(), expected)
                link = (run.cache / f"{step}_link.json").read_bytes()
                run.reset()
                for k in (1, 2):
                    run.run(mode="shard", shard=k, of=2, weights=run.WEIGHTS, machine="AB"[k-1])
                    payload = runner.shard_payload(step, run.binding, run.field, run.meta, None, None, run.inputs, k,
                                                   run.WEIGHTS)
                    body, plain = runner.shard_record(step, payload, k, run.WEIGHTS, runner.position("prev", None), "AB"[k-1])
                    self.assertEqual(run.result(f"{step}_shard{k}of2"), body)
                    self.assertEqual(run.result(f"{step}_shard{k}of2_link"), plain)
                run.run(mode="merge", of=2)
                self.assertEqual(run.result(), expected)
                self.assertEqual((run.cache / f"{step}_link.json").read_bytes(), link)
                if step == "scan":
                    result = json.loads(expected)
                    self.assertTrue(result["episodes"])
                    self.assertTrue(any(x["slid"] for x in result["units"].values()))

    def test_continues_after_a_kill(self):
        import multiprocessing
        process = multiprocessing.get_context("spawn").Process(target=killed_run, args=(self.folder.name,))
        process.start()
        process.join()
        self.assertEqual(process.exitcode, 9)
        with Synthetic(self.folder.name) as run:
            # The inputs are taken over, also with another number of workers.
            with patch.object(runner, "mapped_context", side_effect=AssertionError), patch.dict(c.C, workers=1):
                out, _ = run.run()
            self.assertEqual([" kept " in x for x in out.splitlines()], [True, True, False, False])
            self.assertEqual(run.result(), run.expected())

    def test_code_error_stops_and_the_blocks_before_it_stay(self):
        with Synthetic(self.folder.name, inline=True) as run:
            order = [x["id"] for x in run.binding["controls"]]
            with self.fault("code", order[-1]), self.assertRaisesRegex(ValueError, "code error"):
                run.run()
            self.assertFalse((run.cache / "controls.json").exists())
            kept = sorted((run.cache / "work").glob("*_items*"))
            self.assertTrue(kept)
            # A damaged block is computed again.
            data = bytearray(kept[0].read_bytes())
            data[-3] ^= 1
            kept[0].write_bytes(data)
            out, _ = run.run()
            self.assertNotIn("kept", out.splitlines()[0])
            self.assertEqual(run.result(), run.expected())

    def test_foreign_blocks_and_inputs(self):
        with Synthetic(self.folder.name, inline=True) as run:
            with self.fault("code", run.binding["controls"][-1]["id"]), self.assertRaises(ValueError):
                run.run()
            place = runner.position("prev", None)
            for key in ("head", "binding", "previous", "libraries"):
                other = dict(place, **{key: "other"})
                with self.subTest(key=key), patch.object(runner, "position", lambda *a: other), \
                        self.assertRaisesRegex(runner.release.Refusal, "belongs to another run"):
                    run.run()
            with patch.object(runner, "host_hash", lambda: "0"*12), \
                    self.assertRaisesRegex(runner.release.Refusal, "belongs to another run"):
                run.run()
            with patch.dict(c.C, tail=.94), self.assertRaisesRegex(runner.release.Refusal, "belongs to another run"):
                run.run()
            for change in (dict(weights=[7, 7]), dict(machines=[])):
                with self.subTest(change=change), patch.object(runner, "position", lambda *a: dict(place, **change)), \
                        self.assertRaisesRegex(runner.release.Refusal, "belongs to another run"):
                    run.run()
            # The same place, but another plan.
            with patch.dict(run.binding, controls=run.binding["controls"][1:]), \
                    self.assertRaisesRegex(runner.release.Refusal, "belongs to another run"):
                run.run()

    def test_dead_worker_and_memory_error_repeat_the_block(self):
        for kind, name in (("kill", "BrokenProcessPool"), ("memory", "MemoryError")):
            with self.subTest(kind=kind), Synthetic(self.folder.name, blocks=7) as run, self.fault(kind):
                run.reset()
                (Path(self.folder.name) / "fault").unlink(missing_ok=True)
                _, err = run.run()
                self.assertRegex(err, rf"block repeated after \w*{name} \(1\)")
                self.assertEqual(run.result(), run.expected())

    def test_a_stop_between_result_and_link(self):
        for step in ("controls", "thresholds"):
            with self.subTest(step=step), Synthetic(self.folder.name, step, inline=True) as run, \
                    patch.object(runner.time, "sleep", lambda s: None):
                run.binding.update(rate=1e9, denominators={})
                if step == "controls":
                    run.run()
                run.run()
                result, link = run.result(), run.result(step + "_link")
                (run.cache / f"{step}_link.json").unlink()
                run.run()
                self.assertEqual((run.result(), run.result(step + "_link")), (result, link))
                run.run()                                   # complete: nothing to do
                (run.cache / f"{step}_link.json").unlink()
                (run.cache / f"{step}.json").write_bytes(result + b" ")
                with self.assertRaisesRegex(runner.release.Refusal, "different result"):
                    run.run()
                (run.cache / f"{step}.json").write_bytes(result)
                run.run()

    def test_file_actions_are_repeated_after_a_passing_failure(self):
        import contextlib, io
        def windows(code):
            return OSError(22, "busy", "file", code)
        def fails(errors):
            errors = iter(errors)
            def action():
                for error in errors:
                    raise error
                return "done"
            return action
        waits, err = [], io.StringIO()
        with patch.object(runner.time, "sleep", waits.append), contextlib.redirect_stderr(err):
            self.assertEqual(runner.patient(fails([windows(5), windows(32), MemoryError(), runner.release.Refusal()])), "done")
            self.assertEqual(waits, [30]*4)
            self.assertEqual(len(err.getvalue().splitlines()), 4)
            for error, times in ((windows(32), 5), (windows(5), 5), (runner.release.Refusal("no"), 5), (windows(3), 1),
                                 (FileNotFoundError("x"), 1), (ValueError("x"), 1)):
                seen = []
                def action():
                    seen.append(1)
                    raise error
                with self.subTest(error=error), self.assertRaises(type(error)):
                    runner.patient(action)
                self.assertEqual(len(seen), times)

    def test_a_repeated_result_is_written_whole(self):
        """Its pieces come from a generator, which must start anew."""
        with Synthetic(self.folder.name, inline=True) as run:
            replace_, failed = runner.release.os.rename, []
            def rename(a, b):
                if not failed:
                    failed.append(a)
                    raise PermissionError(13, "busy", "file", 32)
                return replace_(a, b)
            with patch.object(runner.release.os, "rename", rename), patch.object(runner.time, "sleep", lambda s: None):
                run.run()
            self.assertTrue(failed)
            self.assertEqual(run.result(), run.expected())

    def test_exit_codes(self):
        import contextlib, io
        for error, code in ((None, 0), (runner.release.Refusal("x"), 3), (MemoryError(), 4),
                            (runner.BrokenProcessPool(), 4), (OSError(22, "x", "f", 1455), 4), (OSError(22, "x", "f", 32), 4),
                            (runner.Busy("x"), 5), (ValueError("x"), 6), (FileNotFoundError("x"), 6)):
            with self.subTest(error=error), patch.object(runner, "main", side_effect=error), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(runner.status(), code)

    def test_repeated_failures_end_the_stage(self):
        class Pool:
            def __enter__(self):
                raise MemoryError
            def __exit__(self, *a):
                pass
        asked = []
        with patch.object(runner, "worker_count", lambda limit: asked.append(limit) or limit), \
                patch.object(runner.time, "sleep", lambda s: None), self.assertRaises(MemoryError):
            runner.run_block(lambda n: Pool(), None, [1, 2, 3])
        self.assertEqual(asked, [4, 3, 2, 1, 1])

    def test_low_memory_waits_and_does_not_use_up_the_deadline(self):
        import contextlib, io
        clock, wait = [0.], dict(total=0., since=None, credited=0.)
        def sleep(seconds):
            clock[0] += seconds
        def free():
            return 2.5e9 if clock[0] < 3000 else 5.2e9
        err = io.StringIO()
        with patch.object(runner, "free_memory", free), patch.object(runner.time, "sleep", sleep), \
                patch.object(runner.time, "monotonic", lambda: clock[0]), patch.object(runner, "_WAIT", wait), \
                patch.object(runner.threading, "Timer") as timer, patch.object(runner.os, "_exit") as end, \
                contextlib.redirect_stderr(err):
            self.assertEqual(runner.worker_count(4), 3)
            self.assertEqual(runner.worker_count(2), 2)
            self.assertEqual(len(err.getvalue().splitlines()), 5)          # one line in ten minutes
            runner._timeout()
            self.assertEqual(timer.call_args.args, (3000, runner._timeout))
            end.assert_not_called()
            runner._timeout()
            end.assert_called_once_with(124)

    def test_second_start_is_refused_while_the_first_runs(self):
        with Synthetic(self.folder.name) as run:
            stage = runner.Stage("controls", dict(mode="full"), {}, {})
            with stage, self.assertRaisesRegex(runner.Busy, "already running"):
                run.run()

    def test_thresholds_from_reduced_controls(self):
        with Synthetic(self.folder.name) as run:
            data = run.expected()
            full = json.loads(data)
            self.assertEqual(runner.read_controls(data), dict(full, results=[]))
            opened = 0
            for rate in (1e9, .5, 0.):
                binding = dict(run.binding, rate=rate, denominators={})
                light = runner.read_controls(data, binding)
                want = runner.thresholds(binding, full)
                opened += bool(want["base"])
                with self.subTest(rate=rate):
                    self.assertEqual(runner.encode(runner.thresholds(binding, light)), runner.encode(want))
                    self.assertEqual(any(x["outcomes"] for x in light["results"]), bool(want["base"]))
                    self.assertLess(len(runner.encode(light)), len(data))
            self.assertTrue(opened)


THREAD_PROBE = """
import hashlib, sys
import numpy, scipy.linalg       # BLAS starts here, with the threads of the environment
sys.path[:0] = [{tests!r}, {src!r}, {scripts!r}]
import test_catalogue_T026 as T
f, m, _ = T.positive_field()
spec = dict(seed=2, centre=0, members=(0, 1, 2, 3, 4), t=52200, d=T.D, pop=T.POP)
out = [T.c.test_item(f, m, dict(spec, kind=k, **x)) for k, x in (
    ("I", dict(source="thrust", size=1, mm=20, ramp=7)), ("C3", {{}}), ("L8", {{}}), ("L9", {{}}))]
out.append(T.runner.pack(T.runner.slid(f, m, {{s.unit: T.c.CAL for s in f.geo.sites}}, 0)))
print(hashlib.sha256(T.runner.encode(out)).hexdigest())
"""


class ThreadTests(unittest.TestCase):
    def test_results_do_not_depend_on_blas_threads(self):
        """No reduction whose result depends on the thread count: the same
        items and slid centre give identical bytes with 1 and 4 BLAS threads.
        Workers are processes and every pool map is ordered, so the process
        count cannot reorder a sum either."""
        import os, subprocess
        root = Path(__file__).resolve().parents[1]
        code = THREAD_PROBE.format(tests=str(root / "tests"), src=str(root / "src"), scripts=str(root / "scripts"))
        digests = set()
        for threads in ("1", "4"):
            env = dict(os.environ, OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads)
            done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            digests.add(done.stdout.strip().splitlines()[-1])
        self.assertEqual(len(digests), 1)
