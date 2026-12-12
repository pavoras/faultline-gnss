"""Tests for scripts/lineA_reference_check_collect.py (rule of design section 3)."""
import csv
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
from lineA_reference_check_collect import (collect, collect_recall, fingerprints, form_differences,  # noqa: E402
                                           main, percentile_differences, settings_differences)


def row(lag, stat, ratio, pc="99.9", detections=None, verdict=None, verdict_detections="ok"):
    """A row of the check's table; with `detections` (a ratio) also the columns of the detections."""
    r = {"lag": str(lag), "neighbourhood": "regional", "statistic": stat, "percentile": pc,
         "n2_over_real": ratio, "n2_over_real_se": "0.1"}
    if verdict is not None:
        r["verdict"] = verdict
    if detections is not None:
        r.update({"n2_over_real_detections": detections, "n2_over_real_detections_se": "0.05",
                  "verdict_detections": verdict_detections})
    return r


class CollectRule(unittest.TestCase):
    def setUp(self):
        a = [row(30, "C1H", "1.2"), row(30, "C2H", "0.9"), row(60, "C1H", "0.8"), row(60, "C2H", "")]
        b = [row(30, "C1H", "1.1"), row(30, "C2H", "0.6"), row(60, "C1H", "0.95"), row(60, "C2H", "1.3")]
        self.t = {(x["lag"], x["statistic"]): x for x in collect({"A": a, "B": b})}

    def test_above_one_is_never_lowered(self):
        x = self.t[(30, "C1H")]
        self.assertEqual((x["rule"], x["least_model"], x["divide_n2_counts_by"]), ("as_is", "B", 1.0))
        self.assertEqual(x["least"], 1.1)

    def test_below_one_raises_by_the_least_favourable_model(self):
        x = self.t[(60, "C1H")]
        self.assertEqual((x["rule"], x["least_model"], x["divide_n2_counts_by"]), ("raise", "A", 0.8))

    def test_below_min_ratio_is_no_reference(self):
        x = self.t[(30, "C2H")]
        self.assertEqual(x["rule"], "no_reference")
        self.assertTrue(math.isnan(x["divide_n2_counts_by"]))

    def test_missing_ratio_in_one_model_is_undetermined(self):
        x = self.t[(60, "C2H")]
        self.assertEqual(x["rule"], "undetermined")
        self.assertTrue(math.isnan(x["least"]))

    def test_largest_ratio(self):
        x = self.t[(30, "C1H")]
        self.assertEqual((x["largest"], x["largest_model"]), (1.2, "A"))
        self.assertEqual((self.t[(60, "C1H")]["largest"], self.t[(60, "C1H")]["largest_model"]), (0.95, "B"))
        self.assertTrue(math.isnan(self.t[(60, "C2H")]["largest"]))
        self.assertEqual(self.t[(60, "C2H")]["largest_model"], "")
        t = collect({"A": [row(30, "C1H", "1.5", detections="0.9")], "L": [row(30, "C1H", "3", detections="2")]},
                    limit_models=["L"])
        self.assertEqual((t[0]["largest"], t[0]["largest_model"], t[0]["largest_detections"]), (1.5, "A", 0.9))

    def test_min_ratio_boundary_and_setting(self):
        t = collect({"A": [row(30, "C1H", "0.7")]})
        self.assertEqual(t[0]["rule"], "raise")
        t = collect({"A": [row(30, "C1H", "0.7")]}, min_ratio=0.8)
        self.assertEqual(t[0]["rule"], "no_reference")

    def test_duplicate_row_is_refused(self):
        with self.assertRaises(ValueError):
            collect({"A": [row(30, "C1H", "1"), row(30, "C1H", "1")]})

    def test_the_rule_on_the_detections_and_on_both(self):
        a = [row(30, "C1H", "1.2", detections="0.9"), row(30, "C2H", "0.9", detections="1.1"),
             row(60, "C1H", "0.8", detections="0.6"), row(60, "C2H", "1.3", detections="1.2"),
             row(120, "C1H", "0.9", detections="0.95", verdict_detections="undetermined"),
             row(120, "C2H", "0.9", detections="0.95", verdict="undetermined")]
        b = [row(30, "C1H", "1.1", detections="0.85"), row(30, "C2H", "0.95", detections="1.3"),
             row(60, "C1H", "0.95", detections="0.9"), row(60, "C2H", "1.4", detections="1.05"),
             row(120, "C1H", "0.9", detections="0.9"), row(120, "C2H", "0.9", detections="0.9")]
        t = {(x["lag"], x["statistic"]): x for x in collect({"A": a, "B": b})}
        x = t[30, "C1H"]                                         # events as they are, detections raised
        self.assertEqual((x["rule"], x["rule_detections"], x["rule_both"]), ("as_is", "raise", "raise"))
        self.assertEqual((x["least_detections"], x["least_model_detections"], x["divide_n2_counts_by_detections"],
                          x["divide_n2_counts_by_both"]), (0.85, "B", 0.85, 0.85))
        self.assertEqual((x["ratio_detections_A"], x["se_detections_A"], x["ratio_A"]), (0.9, 0.05, 1.2))
        x = t[30, "C2H"]                                         # the other way round
        self.assertEqual((x["rule"], x["rule_detections"], x["rule_both"], x["divide_n2_counts_by_both"]),
                         ("raise", "as_is", "raise", 0.9))
        x = t[60, "C1H"]                                         # no reference for the detections
        self.assertEqual((x["rule"], x["rule_detections"], x["rule_both"]), ("raise", "no_reference", "no_reference"))
        self.assertTrue(math.isnan(x["divide_n2_counts_by_both"]))
        x = t[60, "C2H"]
        self.assertEqual((x["rule"], x["rule_detections"], x["rule_both"], x["divide_n2_counts_by_both"]),
                         ("as_is", "as_is", "as_is", 1.0))
        # a verdict "undetermined" of the check (too few counts) leaves the row undetermined
        x = t[120, "C1H"]
        self.assertEqual((x["rule"], x["rule_detections"], x["rule_both"]), ("raise", "undetermined", "undetermined"))
        self.assertEqual(x["ratio_detections_A"], 0.95)          # the ratio is still listed
        self.assertTrue(math.isnan(x["least_detections"]) and math.isnan(x["divide_n2_counts_by_both"]))
        x = t[120, "C2H"]
        self.assertEqual((x["rule"], x["rule_detections"], x["rule_both"]), ("undetermined", "raise", "undetermined"))
        # a table without the columns of the detections: nothing can be said about them
        x = self.t[(30, "C1H")]
        self.assertEqual((x["rule"], x["rule_detections"], x["rule_both"]), ("as_is", "undetermined", "undetermined"))

    def test_limit_models_are_left_out_of_the_least_favourable(self):
        a = [row(30, "C1H", "0.9", detections="0.95"), row(60, "C1H", "1.1", detections="1.0")]
        lim = [row(30, "C1H", "0.2", detections="0.1"), row(60, "C1H", "", detections="")]
        x, y = collect({"A": a, "L": lim}, limit_models=("L",))
        self.assertEqual((x["least"], x["least_model"], x["rule"], x["rule_detections"], x["rule_both"]),
                         (0.9, "A", "raise", "raise", "raise"))
        self.assertEqual((x["ratio_L"], x["ratio_detections_L"]), (0.2, 0.1))     # listed all the same
        self.assertEqual((y["rule"], y["rule_both"]), ("as_is", "as_is"))        # its missing ratio does not count
        x, y = collect({"A": a, "L": lim})
        self.assertEqual((x["least_model"], x["rule"], y["rule"]), ("L", "no_reference", "undetermined"))
        # only limit models: nothing is judged
        self.assertEqual(collect({"L": lim}, limit_models=("L",))[0]["rule"], "undetermined")

    def test_sorted_by_lag_then_percentile(self):
        t = collect({"A": [row(60, "C1H", "1"), row(30, "C1H", "1"), row(30, "C1H", "1", pc="99")]})
        self.assertEqual([(x["lag"], x["percentile"]) for x in t], [(30, 99.0), (30, 99.9), (60, 99.9)])


def check(rescale="unit", seed=11, split_move=None, n_valid=40, lags=(30, 60), legacy=False, limit_model=None,
          percentiles=(99.0, 99.9), recall_criterion=None):
    """A reference_check.json as a dict, with what the comparison reads."""
    settings = {"seed": seed, "realisations": 10, "copies": 2, "percentiles": list(percentiles), "reference": "n2",
                "rescale": rescale, "rounds": 4, "split_limit": 3.0 if split_move else None, "split_move": split_move}
    if limit_model is not None:
        settings["limit_model"] = limit_model
    if recall_criterion is not None:
        settings["recall_criterion"] = recall_criterion
    if legacy:                                    # written before these settings existed
        for name in ("reference", "rescale", "split_limit", "split_move"):
            del settings[name]
    lags = {str(lag): {"n_times": 400, "grid_step_days": lag, "coverage": {"valid_sites": [n_valid] * 3}}
            for lag in lags}
    return {"settings": settings, "n_sites": 50, "lags": lags}


class SettingsComparison(unittest.TestCase):
    def test_equal_checks_combine(self):
        a = fingerprints(check())
        self.assertEqual(sorted(a), [30, 60])
        self.assertEqual(settings_differences({"A": a, "B": fingerprints(check())}), [])
        # files written before a setting existed count as its old value
        self.assertEqual(settings_differences({"A": a, "B": fingerprints(check(legacy=True))}), [])

    def test_every_difference_is_listed(self):
        a = fingerprints(check())
        found = settings_differences({"A": a, "B": fingerprints(check(seed=12, n_valid=39, lags=(30,)))})
        self.assertEqual(found[0], "lags: A has [30, 60], B has [30]")
        self.assertTrue(any(f.startswith("lag 30, seed:") for f in found))
        self.assertTrue(any(f.startswith("lag 30, coverage:") for f in found))
        self.assertFalse(any(f.startswith("lag 60") for f in found))

    def test_forms_of_the_copies_differ(self):
        found = settings_differences({"A": fingerprints(check("split", split_move="whole")),
                                      "B": fingerprints(check("split_censor", split_move="whole"))})
        self.assertEqual(sorted(f.split(":")[0] for f in found), ["lag 30, rescale", "lag 60, rescale"])
        # the same split form with another kind of move (a check written before whole moves)
        old = check("split", split_move="whole")
        del old["settings"]["split_move"]
        found = settings_differences({"A": fingerprints(check("split", split_move="whole")), "B": fingerprints(old)})
        self.assertEqual(sorted(set(f.split(":")[0] for f in found)), ["lag 30, split_move", "lag 60, split_move"])
        self.assertTrue(any("B has a split form without its kind of move" in f for f in found))
        # two such checks agree with nothing, not even with each other
        for form in ("split", "split_censor", "split_residual"):
            old = check(form, split_move="whole")
            del old["settings"]["split_move"]
            found = settings_differences({"A": fingerprints(old), "B": fingerprints(old)})
            self.assertEqual(len(found), 4, form)
            self.assertTrue(all("without its kind of move" in f for f in found))
        # the first form has no kind of move and needs none
        self.assertEqual(settings_differences({"A": fingerprints(check()), "B": fingerprints(check(legacy=True))}), [])
        # the forms that move residuals and whole values are different copies
        found = settings_differences({"A": fingerprints(check("split_residual", split_move="residual")),
                                      "B": fingerprints(check("split_residual", split_move="whole"))})
        self.assertEqual(sorted(f.split(":")[0] for f in found), ["lag 30, split_move", "lag 60, split_move"])

    def test_one_form_of_copies_over_all_lags(self):
        def mixed():
            prints = fingerprints(check("split_censor", split_move="whole", lags=(30,)))
            prints.update(fingerprints(check("split_residual", split_move="residual", lags=(60,))))
            return prints

        models = {"A": mixed(), "B": mixed()}
        self.assertEqual(settings_differences(models), [])        # the models agree at every lag ...
        found = form_differences(models)                           # ... but the copies change with the lag
        self.assertEqual(len(found), 2)
        self.assertTrue(found[0].startswith("copies: A lag 30 has"))
        self.assertIn("A lag 60", found[0])
        self.assertIn("B lag 60", found[1])
        same = {"A": fingerprints(check("split_censor", split_move="whole")),
                "B": fingerprints(check("split_censor", split_move="whole"))}
        self.assertEqual(form_differences(same), [])


class CollectScript(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def model(self, name, info, ratio="0.9", with_json=True, part="part", lag=30, detections=None):
        d = os.path.join(self.tmp.name, name, part)
        os.makedirs(d)
        with open(os.path.join(d, "reference_check.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row(lag, "all", ratio, detections=detections)))
            w.writeheader()
            w.writerow(row(lag, "all", ratio, detections=detections))
        if with_json:
            with open(os.path.join(d, "reference_check.json"), "w", encoding="utf-8") as f:
                json.dump(info, f)
        return "%s=%s" % (name, os.path.join(self.tmp.name, name))

    def run_quiet(self, argv):
        with mock.patch("sys.stdout"):
            return main(argv)

    def test_refused_without_the_option(self):
        out = os.path.join(self.tmp.name, "out")
        inputs = [self.model("A", check("split", split_move="whole")),
                  self.model("B", check("split_censor", split_move="whole"), "0.8")]
        with self.assertRaises(SystemExit) as cm:
            self.run_quiet(inputs + ["--out", out])
        self.assertIn("cannot be combined", str(cm.exception))
        self.assertIn("lag 30, rescale", str(cm.exception))
        self.assertFalse(os.path.exists(out))                     # nothing written
        # with the option: combined, and the differences are recorded
        table = self.run_quiet(inputs + ["--out", out, "--allow-different-settings"])
        self.assertEqual((table[0]["least_model"], table[0]["least"]), ("B", 0.8))
        with open(os.path.join(out, "settings.json"), encoding="utf-8") as f:
            stored = json.load(f)
        found = stored["differences_between_models"]            # per lag the form, and the copies as a whole
        self.assertEqual(sorted(f.split(":")[0] for f in found),
                         ["copies", "copies", "lag 30, rescale", "lag 60, rescale"])
        self.assertIn("split_move", stored["compared_between_models"])

    def test_missing_json_is_a_difference(self):
        out = os.path.join(self.tmp.name, "out")
        inputs = [self.model("A", check()), self.model("B", None, with_json=False)]
        with self.assertRaises(SystemExit) as cm:
            self.run_quiet(inputs + ["--out", out])
        self.assertIn("has no reference_check.json", str(cm.exception))
        self.assertFalse(os.path.exists(out))
        self.run_quiet(inputs + ["--out", out, "--allow-different-settings"])
        self.assertTrue(os.path.isfile(os.path.join(out, "least_favourable.csv")))

    def test_equal_settings_combine(self):
        out = os.path.join(self.tmp.name, "out")
        table = self.run_quiet([self.model("A", check()), self.model("B", check(), "1.2"), "--out", out])
        self.assertEqual((table[0]["least_model"], table[0]["rule"]), ("A", "raise"))
        with open(os.path.join(out, "settings.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["differences_between_models"], [])

    def test_limit_model_is_listed_but_not_judged(self):
        out = os.path.join(self.tmp.name, "out")
        inputs = [self.model("A", check(limit_model=False), "0.9", detections="0.8"),
                  self.model("B", check(), "1.2", detections="1.1"),
                  self.model("L", check(limit_model=True), "0.1", detections="0.05")]
        with mock.patch("sys.stdout") as stdout:
            table = main(inputs + ["--out", out])
        self.assertIn("limit models (not in the least favourable): ['L']",
                      "".join(c.args[0] for c in stdout.write.call_args_list))
        x = table[0]
        self.assertEqual((x["least_model"], x["rule"], x["least_model_detections"], x["rule_detections"],
                          x["rule_both"], x["divide_n2_counts_by_both"]), ("A", "raise", "A", "raise", "raise", 0.8))
        self.assertEqual((x["ratio_L"], x["ratio_detections_L"]), (0.1, 0.05))
        with open(os.path.join(out, "settings.json"), encoding="utf-8") as f:
            stored = json.load(f)
        self.assertEqual(stored["limit_models"], ["L"])
        self.assertEqual((stored["rows_by_rule"], stored["rows_by_rule_detections"], stored["rows_by_rule_both"]),
                         ({"raise": 1}, {"raise": 1}, {"raise": 1}))
        with open(os.path.join(out, "least_favourable.csv"), newline="", encoding="utf-8") as f:
            written = list(csv.DictReader(f))
        self.assertEqual((written[0]["rule_both"], written[0]["divide_n2_counts_by_both"]), ("raise", "0.8"))
        self.assertTrue(os.path.isfile(os.path.join(out, "L_part.csv")))

    def test_far_percentiles_stay_apart(self):
        out = os.path.join(self.tmp.name, "out")
        d = os.path.join(self.tmp.name, "A", "part")
        os.makedirs(d)
        rows = [row(30, "all", "0.9", pc="99.99"), row(30, "all", "0.8", pc="99.999")]
        with open(os.path.join(d, "reference_check.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(d, "reference_check.json"), "w", encoding="utf-8") as f:
            json.dump(check(percentiles=(99.99, 99.999)), f)
        table = self.run_quiet(["A=%s" % os.path.join(self.tmp.name, "A"), "--out", out])
        self.assertEqual([(x["percentile"], x["least"]) for x in table], [(99.99, 0.9), (99.999, 0.8)])
        with open(os.path.join(out, "least_favourable.csv"), newline="", encoding="utf-8") as f:
            self.assertEqual([r["percentile"] for r in csv.DictReader(f)], ["99.99", "99.999"])

    def test_split_forms_without_their_kind_of_move_do_not_combine(self):
        out = os.path.join(self.tmp.name, "out")
        old = check("split_censor", split_move="whole")
        del old["settings"]["split_move"]
        inputs = [self.model("A", old), self.model("B", old, "0.8")]
        with self.assertRaises(SystemExit) as cm:
            self.run_quiet(inputs + ["--out", out])
        self.assertIn("without its kind of move", str(cm.exception))
        self.assertFalse(os.path.exists(out))

    def test_forms_that_differ_between_lags(self):
        out = os.path.join(self.tmp.name, "out")
        inputs = []
        for name, ratio in (("A", "0.9"), ("B", "0.8")):
            self.model(name, check("split_censor", split_move="whole", lags=(30,)), ratio, part="short")
            inputs.append(self.model(name, check("split_residual", split_move="residual", lags=(60,)), ratio,
                                     part="long", lag=60))
        with self.assertRaises(SystemExit) as cm:
            self.run_quiet(inputs + ["--out", out])
        self.assertIn("copies: A lag 30 has", str(cm.exception))
        self.assertFalse(os.path.exists(out))
        table = self.run_quiet(inputs + ["--out", out, "--allow-forms-per-lag"])
        self.assertEqual([(x["lag"], x["least_model"]) for x in table], [(30, "B"), (60, "B")])
        with open(os.path.join(out, "settings.json"), encoding="utf-8") as f:
            stored = json.load(f)
        self.assertEqual((stored["forms_per_lag_allowed"], stored["differences_between_models"]), (True, []))

    def test_percentiles_written_before_the_format_was_fixed_are_refused(self):
        out = os.path.join(self.tmp.name, "out")
        d = os.path.join(self.tmp.name, "A", "part")
        os.makedirs(d)
        rows = [row(30, "all", "0.9", pc="99.99"), row(30, "all", "0.8", pc="100")]
        with open(os.path.join(d, "reference_check.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(d, "reference_check.json"), "w", encoding="utf-8") as f:
            json.dump(check(percentiles=(99.99, 99.999)), f)
        with self.assertRaises(SystemExit) as cm:
            self.run_quiet(["A=%s" % os.path.join(self.tmp.name, "A"), "--out", out])
        self.assertIn("percentile 100 is not among", str(cm.exception))
        self.assertFalse(os.path.exists(out))
        self.assertEqual(percentile_differences(rows[:1], check(percentiles=(99.99,)), "x"), [])

    def recall_rows(self, name, criteria, part="part"):
        rows = [{"lag": "30", "neighbourhood": "regional", "statistic": "all", "percentile": "99.9",
                 "events_per_field": str(n), "recall_drop": str(0.01 * i), "recall_drop_se": "0.01",
                 "factor_ratio": "0.9", "criterion": c} for i, (n, c) in enumerate(criteria)]
        with open(os.path.join(self.tmp.name, name, part, "event_recall.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def test_recall_tables_are_joined(self):
        out = os.path.join(self.tmp.name, "out")
        rule = "drop <= 0.02"
        inputs = [self.model("A", check(recall_criterion=rule)), self.model("B", check(recall_criterion=rule)),
                  self.model("L", check(recall_criterion=rule, limit_model=True))]
        self.recall_rows("A", [(6, "met"), (20, "not_determined"), (60, "met")])
        self.recall_rows("B", [(6, "met"), (20, "met"), (60, "fail")])
        self.recall_rows("L", [(6, "fail"), (20, "fail"), (60, "fail")])
        self.run_quiet(inputs + ["--out", out])
        with open(os.path.join(out, "recall.csv"), newline="", encoding="utf-8") as f:
            got = list(csv.DictReader(f))
        self.assertEqual([(r["events_per_field"], r["criterion_worst"], r["criterion_worst_model"]) for r in got],
                         [("6", "met", "A"), ("20", "not_determined", "A"), ("60", "fail", "B")])
        self.assertEqual((got[0]["criterion_L"], got[2]["drop_B"], got[1]["factor_ratio_A"]), ("fail", "0.02", "0.9"))
        with open(os.path.join(out, "settings.json"), encoding="utf-8") as f:
            stored = json.load(f)
        self.assertEqual(stored["recall_rows_by_criterion_worst"], {"met": 1, "not_determined": 1, "fail": 1})
        self.assertEqual(stored["recall_models"], ["A", "B", "L"])
        # the models must state the same criterion
        out2 = os.path.join(self.tmp.name, "out2")
        other = self.model("C", check(recall_criterion="another rule"))
        self.recall_rows("C", [(6, "met")])
        with self.assertRaises(SystemExit) as cm:
            self.run_quiet(inputs[:1] + [other, "--out", out2])
        self.assertIn("recall_criterion", str(cm.exception))

    def test_recall_table_of_an_earlier_criterion_is_refused(self):
        out = os.path.join(self.tmp.name, "out")
        inputs = [self.model("A", check())]
        self.recall_rows("A", [(6, "met")])
        with self.assertRaises(SystemExit) as cm:
            self.run_quiet(inputs + ["--out", out])
        self.assertIn("states no recall_criterion", str(cm.exception))
        self.assertFalse(os.path.exists(out))


class RecallRule(unittest.TestCase):
    def test_worst_criterion_and_missing_rows(self):
        def r(n, c):
            return {"lag": "30", "neighbourhood": "local", "statistic": "C1H", "percentile": "99.99",
                    "events_per_field": str(n), "recall_drop": "0.01", "recall_drop_se": "",
                    "factor_ratio": "1", "criterion": c}

        t = collect_recall({"A": [r(6, "met"), r(20, "undetermined")], "B": [r(6, "not_determined")]})
        self.assertEqual([(x["events_per_field"], x["criterion_worst"], x["criterion_worst_model"]) for x in t],
                         [(6, "not_determined", "B"), (20, "undetermined", "A")])
        self.assertEqual(t[1]["criterion_B"], "undetermined")       # no row: undetermined
        self.assertTrue(math.isnan(t[1]["drop_B"]) and math.isnan(t[0]["drop_se_A"]))
        t = collect_recall({"A": [r(6, "met")], "L": [r(6, "fail")]}, limit_models=["L"])
        self.assertEqual(t[0]["criterion_worst"], "met")
        with self.assertRaises(ValueError):
            collect_recall({"A": [r(6, "not_met")]})
        with self.assertRaises(ValueError):
            collect_recall({"A": [r(6, "met"), r(6, "met")]})


if __name__ == "__main__":
    unittest.main()
