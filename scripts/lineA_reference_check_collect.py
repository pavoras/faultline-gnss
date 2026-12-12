"""Collect reference checks of several noise models into one table.

For every lag, neighbourhood, statistic and percentile the table gives the
ratio of event counts (N2 copies over field) of each noise model and the least
favourable (smallest) one. By the rule of the Line A design, section 3:

  smallest ratio < min-ratio   no valid N2 reference for that row
  min-ratio <= smallest < 1    the N2 event counts are divided by it (raised)
  smallest >= 1                the N2 level is used as it is (never lowered);
                               the excess is reported as lost sensitivity

A row is `undetermined` when a model has no ratio for it.

  py scripts/lineA_reference_check_collect.py --out DIR M1=DIR1 M2=DIR2 ...

Each DIRk is searched (recursively) for `reference_check.csv` files, e.g. one
per group of lags; they are copied to <out>/<model>_<subfolder>.csv.
"""
import argparse
import csv
import json
import math
import pathlib
import shutil

KEY = ("lag", "neighbourhood", "statistic", "percentile")


def collect(models, min_ratio=0.7):
    """models: {name: [rows]} with rows as dicts of the reference-check table."""
    names = list(models)
    table = {}
    for name, rows in models.items():
        for r in rows:
            key = (int(r["lag"]), r["neighbourhood"], r["statistic"], float(r["percentile"]))
            if key in table and name in table[key]:
                raise ValueError(f"{name}: row {key} appears twice")
            table.setdefault(key, {})[name] = (float(r["n2_over_real"] or "nan"), float(r["n2_over_real_se"] or "nan"))
    out = []
    for key in sorted(table):
        got = table[key]
        row = dict(zip(KEY, key))
        for n in names:
            row[f"ratio_{n}"], row[f"se_{n}"] = got.get(n, (math.nan, math.nan))
        ratios = [row[f"ratio_{n}"] for n in names]
        if any(math.isnan(x) for x in ratios):
            row.update(least=math.nan, least_model="", rule="undetermined", divide_n2_counts_by=math.nan)
        else:
            least = min(ratios)
            rule = "no_reference" if least < min_ratio else ("raise" if least < 1 else "as_is")
            row.update(least=least, least_model=names[ratios.index(least)], rule=rule,
                       divide_n2_counts_by=math.nan if rule == "no_reference" else min(least, 1.0))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", metavar="NAME=DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-ratio", type=float, default=0.7)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models, settings = {}, {}
    for item in a.inputs:
        name, folder = item.split("=", 1)
        rows = []
        for f in sorted(pathlib.Path(folder).rglob("reference_check.csv")):
            tag = f.parent.name
            shutil.copyfile(f, out / f"{name}_{tag}.csv")
            with open(f, newline="", encoding="utf-8") as fh:
                rows += list(csv.DictReader(fh))
            j = f.with_suffix(".json")
            if j.exists():
                d = json.loads(j.read_text(encoding="utf-8"))
                settings[f"{name}_{tag}"] = {"settings": d.get("settings"), "lags": d.get("lags"),
                                             "n_sites": d.get("n_sites"), "seconds": d.get("seconds")}
        if not rows:
            raise SystemExit(f"no reference_check.csv under {folder}")
        models[name] = rows
    table = collect(models, a.min_ratio)
    with open(out / "least_favourable.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        for r in table:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    counts = {}
    for r in table:
        counts[r["rule"]] = counts.get(r["rule"], 0) + 1
    (out / "settings.json").write_text(json.dumps({"min_ratio": a.min_ratio, "rows_by_rule": counts, "parts": settings},
                                                  indent=1), encoding="utf-8")
    print(f"{len(table)} rows: {counts}")


if __name__ == "__main__":
    main()
