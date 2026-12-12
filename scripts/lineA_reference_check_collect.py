"""Collect reference checks of several noise models into one table.

For every lag, neighbourhood, statistic and percentile the table gives the
ratio of counts (N2 copies over field) of each noise model and the least
favourable (smallest) one, for the linked events and, in the columns marked
`detections`, for the single detections. By the rule of the Line A design,
section 3, applied to each of the two:

  smallest ratio < min-ratio   no valid N2 reference for that row
  min-ratio <= smallest < 1    the N2 counts are divided by it (raised)
  smallest >= 1                the N2 level is used as it is (never lowered);
                               the excess is reported as lost sensitivity

The columns `largest` and `largest_model` (and `largest_detections`,
`largest_model_detections`) give the largest ratio over the same models:
where it is well above 1 the copies are too strict for some model, which
costs sensitivity; the rule does not show this, since it never lowers the
level.

A row is `undetermined` when a model has no ratio for it, or when the check
of a model gave the verdict `undetermined` (too few counts in the field).
`rule_both` joins the two: `no_reference` if either says so, else
`undetermined` if either is, else `raise` if either is, else `as_is`;
`divide_n2_counts_by_both` is the smaller of the two divisors.

Limit models. A check whose settings carry `limit_model: true` (noise with
heavy tails shared by a region, `--regional-tail-df` of the check) is a
stated limit of the reference, not a noise model the level has to hold
under: its ratios are listed like the others, but it is left out of the
least favourable model. The names of such models are written to
<out>/settings.json as `limit_models`.

  py scripts/lineA_reference_check_collect.py --out DIR M1=DIR1 M2=DIR2 ...

Each DIRk is searched (recursively) for `reference_check.csv` files, e.g. one
per group of lags; they are copied to <out>/<model>_<subfolder>.csv. A table
whose percentiles are not those of its `reference_check.json` (written
before the percentile format of the check was fixed, e.g. `100` for the
99.999th percentile) is refused.

Recall of injected events. Where a check wrote `event_recall.csv` (option
`--recall`), the tables of all models are joined into <out>/recall.csv, one
row per lag, neighbourhood, statistic, percentile and number of events per
field: per model the criterion, the drop of the recall and its standard
error and the ratio of the false-alarm factors, and `criterion_worst`, the
least favourable criterion over the models that are not limit models
(fail, then not_determined, then undetermined, then met), with
`criterion_worst_model`. The criterion is the one the check states in its
setting `recall_criterion`; a recall table of a check without that setting
(written under an earlier criterion) is refused.

The models differ in their noise. Everything else has to be the same for the
least favourable ratio to mean anything, so the checks that are combined are
compared through their `reference_check.json` files, lag by lag: the lags
themselves, the seed, the numbers of realisations and copies, the
percentiles, the copies (N1 or N2, their form, the rounds of the gap
completion, the limit and the kind of move of the split forms) and the
coverage (number of sites and grid times, grid step, valid sites and valid
fractions per component). A split form stored without its kind of move
(`split_move`; written before the forms that move whole values) agrees with
nothing, not even with another such file. The copies must also be the same
at all lags (one form of copies for the whole table); `--allow-forms-per-lag`
accepts checks in which the form differs between lags while agreeing between
the models at every lag.
If anything differs, or a check has no `reference_check.json`, nothing is
written and the differences are listed. `--allow-different-settings`
combines the checks all the same and records the differences in
<out>/settings.json.
"""
import argparse
import csv
import json
import math
import pathlib
import shutil

KEY = ("lag", "neighbourhood", "statistic", "percentile")
# settings of a check that must agree between the models, with the value of files written before the
# setting existed
SAME_SETTINGS = (("seed", None), ("realisations", None), ("copies", None), ("percentiles", None),
                 ("reference", "n2"), ("rescale", "unit"), ("rounds", None), ("split_limit", None),
                 ("split_move", None), ("recall_criterion", None))
SAME_PER_LAG = ("n_times", "grid_step_days", "coverage")
FORM = ("reference", "rescale", "rounds", "split_limit", "split_move")   # the copies; the same at all lags
SPLIT_FORMS = ("split", "split_censor", "split_residual")


def fingerprints(check):
    """What must agree between models, per lag, from one reference_check.json
    (as a dict): lag -> {name: value}."""
    settings = check.get("settings") or {}
    shared = {name: settings.get(name, default) for name, default in SAME_SETTINGS}
    shared["n_sites"] = check.get("n_sites")
    if shared["rescale"] in SPLIT_FORMS and shared["split_move"] is None:
        shared["split_move"] = "not recorded (an earlier split form)"
    out = {}
    for lag, entry in (check.get("lags") or {}).items():
        out[int(lag)] = dict(shared, **{name: entry.get(name) for name in SAME_PER_LAG})
    return out


def settings_differences(models):
    """Differences between the checks of several models.

    models : {name: {lag: fingerprint}} with the fingerprints of all parts of
        a model merged (`fingerprints`)
    Returns a list of sentences, empty when the models can be combined: the
    lags of every model against those of the first, then per lag every item
    that differs from the first model.
    """
    names = list(models)
    first = models[names[0]]
    found = []
    for name in names:
        for lag, print_ in sorted(models[name].items()):
            if str(print_.get("split_move", "")).startswith("not recorded"):
                found.append("lag %d, split_move: %s has a split form without its kind of move"
                             % (lag, name))
    for name in names[1:]:
        other = models[name]
        if sorted(other) != sorted(first):
            found.append("lags: %s has %s, %s has %s" % (names[0], sorted(first), name, sorted(other)))
        for lag in sorted(set(first) & set(other)):
            for item in sorted(set(first[lag]) | set(other[lag])):
                a, b = first[lag].get(item), other[lag].get(item)
                if a != b:
                    found.append("lag %d, %s: %s has %s, %s has %s"
                                 % (lag, item, names[0], json.dumps(a), name, json.dumps(b)))
    return found


def form_differences(models):
    """Lags at which the copies are not those of the first lag of the first
    model (`FORM`): a list of sentences, empty when one form of copies was
    used throughout."""
    found, want = [], None
    for name, lags in models.items():
        for lag, print_ in sorted(lags.items()):
            form = {item: print_.get(item) for item in FORM}
            if want is None:
                want, where = form, (name, lag)
            elif form != want:
                found.append("copies: %s lag %d has %s, %s lag %d has %s"
                             % (where[0], where[1], json.dumps(want), name, lag, json.dumps(form)))
    return found


def percentile_differences(rows, check, where):
    """Percentiles of a table that are not among those of its check's
    settings (compared as written, to 10 significant digits): a list of
    sentences, empty when they agree."""
    want = {f"{float(p):.10g}" for p in ((check.get("settings") or {}).get("percentiles") or [])}
    found = sorted({r["percentile"] for r in rows if f"{float(r['percentile']):.10g}" not in want}, key=float)
    return [f"{where}: percentile {p} is not among the settings' {sorted(want, key=float)}" for p in found]


RECALL_KEY = ("lag", "neighbourhood", "statistic", "percentile", "events_per_field")
RECALL_ORDER = {"fail": 3, "not_determined": 2, "undetermined": 1, "met": 0}


def collect_recall(models, limit_models=()):
    """models: {name: [rows]} with rows of `event_recall.csv` tables.

    Per row of the result: `criterion_<model>`, `drop_<model>`,
    `drop_se_<model>`, `factor_ratio_<model>`; `criterion_worst` and
    `criterion_worst_model` over the models that are not limit models (a
    model without the row counts as `undetermined`)."""
    names = list(models)
    judged = [n for n in names if n not in set(limit_models)]
    table = {}
    for name, rows in models.items():
        for r in rows:
            key = (int(r["lag"]), r["neighbourhood"], r["statistic"], float(r["percentile"]),
                   int(r["events_per_field"]))
            if key in table and name in table[key]:
                raise ValueError(f"{name}: recall row {key} appears twice")
            if r["criterion"] not in RECALL_ORDER:
                raise ValueError(f"{name}: recall row {key} has the unknown criterion {r['criterion']!r}")
            table.setdefault(key, {})[name] = r
    out = []
    for key in sorted(table):
        row = dict(zip(RECALL_KEY, key))
        worst, worst_model = None, ""
        for n in names:
            r = table[key].get(n)
            crit = r["criterion"] if r else "undetermined"
            row[f"criterion_{n}"] = crit
            row[f"drop_{n}"] = _number(r.get("recall_drop")) if r else math.nan
            row[f"drop_se_{n}"] = _number(r.get("recall_drop_se")) if r else math.nan
            row[f"factor_ratio_{n}"] = _number(r.get("factor_ratio")) if r else math.nan
            if n in judged and (worst is None or RECALL_ORDER[crit] > RECALL_ORDER[worst]):
                worst, worst_model = crit, n
        row["criterion_worst"], row["criterion_worst_model"] = worst or "undetermined", worst_model
        out.append(row)
    return out


def _write(path, table, percentile_keys=("percentile",)):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        for r in table:
            w.writerow({k: ((f"{v:.10g}" if k in percentile_keys else f"{v:.4g}") if isinstance(v, float) else v)
                        for k, v in r.items()})


def _number(text):
    return float(text) if text not in (None, "") else math.nan


def collect(models, min_ratio=0.7, limit_models=()):
    """models: {name: [rows]} with rows as dicts of the reference-check table.
    limit_models : names of the models left out of the least favourable one.

    Per row of the result: `ratio_<model>`, `se_<model>`, `least`,
    `least_model`, `largest`, `largest_model`, `rule`, `divide_n2_counts_by`
    for the linked events; the
    same with `_detections` in the name for the detections; `rule_both` and
    `divide_n2_counts_by_both`. A table without the columns of the
    detections gives `undetermined` there.
    """
    names = list(models)
    judged = [n for n in names if n not in set(limit_models)]
    table = {}
    for name, rows in models.items():
        for r in rows:
            key = (int(r["lag"]), r["neighbourhood"], r["statistic"], float(r["percentile"]))
            if key in table and name in table[key]:
                raise ValueError(f"{name}: row {key} appears twice")
            events = (_number(r.get("n2_over_real")), _number(r.get("n2_over_real_se")),
                      r.get("verdict") == "undetermined")
            detections = (_number(r.get("n2_over_real_detections")), _number(r.get("n2_over_real_detections_se")),
                          r.get("verdict_detections", "undetermined") == "undetermined")
            table.setdefault(key, {})[name] = (events, detections)
    missing = ((math.nan, math.nan, True), (math.nan, math.nan, True))
    severity = {"as_is": 0, "raise": 1, "undetermined": 2, "no_reference": 3}
    out = []
    for key in sorted(table):
        got = table[key]
        row = dict(zip(KEY, key))
        rules, divisors = [], []
        for which, tag in ((0, ""), (1, "_detections")):
            for n in names:
                row[f"ratio{tag}_{n}"], row[f"se{tag}_{n}"] = got.get(n, missing)[which][:2]
            ratios = [math.nan if got.get(n, missing)[which][2] else row[f"ratio{tag}_{n}"] for n in judged]
            if not ratios or any(math.isnan(x) for x in ratios):
                rule, least, model, divide = "undetermined", math.nan, "", math.nan
                largest, largest_model = math.nan, ""
            else:
                least = min(ratios)
                model = judged[ratios.index(least)]
                largest = max(ratios)
                largest_model = judged[ratios.index(largest)]
                rule = "no_reference" if least < min_ratio else ("raise" if least < 1 else "as_is")
                divide = math.nan if rule == "no_reference" else min(least, 1.0)
            row.update({"least" + tag: least, "least_model" + tag: model, "largest" + tag: largest,
                        "largest_model" + tag: largest_model, "rule" + tag: rule,
                        "divide_n2_counts_by" + tag: divide})
            rules.append(rule)
            divisors.append(divide)
        row["rule_both"] = max(rules, key=severity.get)
        row["divide_n2_counts_by_both"] = (min(divisors) if row["rule_both"] in ("as_is", "raise") else math.nan)
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", metavar="NAME=DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-ratio", type=float, default=0.7)
    ap.add_argument("--allow-different-settings", action="store_true",
                    help="combine checks whose seed, lags, realisations, copies, percentiles, form of the "
                         "copies or coverage differ; the differences are recorded")
    ap.add_argument("--allow-forms-per-lag", action="store_true",
                    help="accept checks whose form of copies differs between lags (it must still agree between "
                         "the models at every lag)")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    models, settings, prints, files, unchecked, limit_models = {}, {}, {}, [], [], []
    recall, refused = {}, []
    for item in a.inputs:
        name, folder = item.split("=", 1)
        rows = []
        prints[name] = {}
        for f in sorted(pathlib.Path(folder).rglob("reference_check.csv")):
            tag = f.parent.name
            files.append((f, f"{name}_{tag}.csv"))
            with open(f, newline="", encoding="utf-8") as fh:
                part = list(csv.DictReader(fh))
            rows += part
            j = f.with_suffix(".json")
            r_file = f.with_name("event_recall.csv")
            if j.exists():
                d = json.loads(j.read_text(encoding="utf-8"))
                refused += percentile_differences(part, d, str(f))
                if r_file.exists():
                    with open(r_file, newline="", encoding="utf-8") as fh:
                        r_rows = list(csv.DictReader(fh))
                    refused += percentile_differences(r_rows, d, str(r_file))
                    if not (d.get("settings") or {}).get("recall_criterion"):
                        refused.append(f"{r_file}: its check states no recall_criterion (an earlier criterion)")
                    recall.setdefault(name, []).extend(r_rows)
                settings[f"{name}_{tag}"] = {"settings": d.get("settings"), "lags": d.get("lags"),
                                             "n_sites": d.get("n_sites"), "seconds": d.get("seconds")}
                prints[name].update(fingerprints(d))
                if (d.get("settings") or {}).get("limit_model") and name not in limit_models:
                    limit_models.append(name)
            else:
                unchecked.append(f"{name}: {f} has no reference_check.json, its settings cannot be compared")
        if not rows:
            raise SystemExit(f"no reference_check.csv under {folder}")
        models[name] = rows
    if refused:
        raise SystemExit("tables refused:\n  " + "\n  ".join(refused[:20])
                         + ("\n  ... and %d more" % (len(refused) - 20) if len(refused) > 20 else ""))
    differences = unchecked + settings_differences(prints)
    if not a.allow_forms_per_lag:
        differences += form_differences(prints)
    if differences and not a.allow_different_settings:
        raise SystemExit("the checks cannot be combined (--allow-different-settings to do it all the same):\n  "
                         + "\n  ".join(differences[:20])
                         + ("\n  ... and %d more" % (len(differences) - 20) if len(differences) > 20 else ""))
    out.mkdir(parents=True, exist_ok=True)
    for f, name in files:
        shutil.copyfile(f, out / name)
    table = collect(models, a.min_ratio, limit_models)
    _write(out / "least_favourable.csv", table)
    recall_table, recall_counts = [], {}
    if recall:
        recall_table = collect_recall({n: recall[n] for n in models if n in recall}, limit_models)
        _write(out / "recall.csv", recall_table)
        for r in recall_table:
            recall_counts[r["criterion_worst"]] = recall_counts.get(r["criterion_worst"], 0) + 1
    counts, counts_detections, counts_both = {}, {}, {}
    for r in table:
        for c, name in ((counts, "rule"), (counts_detections, "rule_detections"), (counts_both, "rule_both")):
            c[r[name]] = c.get(r[name], 0) + 1
    (out / "settings.json").write_text(json.dumps({"min_ratio": a.min_ratio, "rows_by_rule": counts,
                                                   "rows_by_rule_detections": counts_detections,
                                                   "rows_by_rule_both": counts_both,
                                                   "limit_models": limit_models,
                                                   "recall_rows_by_criterion_worst": recall_counts,
                                                   "recall_models": [n for n in models if n in recall],
                                                   "forms_per_lag_allowed": bool(a.allow_forms_per_lag),
                                                   "compared_between_models": [n for n, _ in SAME_SETTINGS]
                                                   + ["n_sites", "lags"] + list(SAME_PER_LAG),
                                                   "differences_between_models": differences, "parts": settings},
                                                  indent=1), encoding="utf-8")
    print(f"{len(table)} rows: events {counts}, detections {counts_detections}, both {counts_both}"
          + (f"; limit models (not in the least favourable): {limit_models}" if limit_models else "")
          + (f"; recall {recall_counts}" if recall_counts else ""))
    return table


if __name__ == "__main__":
    main()
