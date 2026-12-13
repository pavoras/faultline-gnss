"""Synthetic checks of the normal-score statistic of Line A tier 1 (decision D019, ledger T012;
rerun with the gap model of decision D020, ledger T013).

    py scripts/lineA_score_check.py coverage OUT        mask-only coverage of 400 sites
    py scripts/lineA_score_check.py run OUT [--set a|b|all] [--processes N] [--gap-members regional|radius]
    py scripts/lineA_score_check.py summary OUT [--test T012|T013]

`--gap-members` is passed to every check (default regional, as in T012;
radius = all sites within 300 km, at most 60 members, for T013).

Every run is one call of `lineA_reference_check.py` on synthetic noise with the
validity mask of the synthetic 400-site coverage (`synthetic_coverage.py`); no
station values are read. The configurations:

  (a) validity: every lag of the Line A configuration (3, 7, 14, 30, 60, 120,
      240, 480 days), noise models M1, M2, M5, M7 and pure B, scores per site
      and pooled, seeds 11 and 12; the runs also carry 6 injected events of
      height 4 and one lag (and 20 in the recall series), so that the recall
      criterion (check (c)) and the height-4 recall come from the same runs.
  (b) recall: heights 3, 4, 5 and durations 1 and 3 lags, scores per site,
      pooled and none (the untransformed statistic), models M1 and M7, seed 11,
      at lags 7 and 120.

Fields per run (each seed): 60 at lags of 30 days and more, 12 at lag 14 and
6 at lags 3 and 7 (fewer at the short lags, where one field costs most, to
keep the whole check within about six hours on four cores); the thresholds
come from the first 10 fields, or all of them where there are fewer.

Noise models (the reference check's own, regional correlation as in T008):
  M1   Gaussian
  M2   Student t with 3 degrees of freedom per site and time
  M5   M2 with offsets (0.035 per site and year)
  M7   M2 with a share of model-B sites: the fractions measured at lag 120 by
       the additivity diagnostic (T010), used at every lag
  B    M2 with model B at every site

`summary` writes `<test>_summary.json` and `<test>_summary.txt`: the D008 class
per lag, model, variant, neighbourhood, statistic and percentile (99.9, 99.99,
99.999), pooled over the two seeds (ratio of the sums of the counts over all
fields; also per seed), the pass rule of D019 3(a) per lag and variant, the
recall table and the recall criterion. A row's class is the worse of linked
events and detections: ratio copies/field below 0.7 "no_reference", below 1
"raise", else "as_is"; fewer than 30 events or detections in the fields
"undetermined". A lag passes for a variant if no row is "no_reference" under
M2, M5, M7 or B, no row is "no_reference" under M1, and the class is
determined in at least one row under every model. The summary also gives,
under M1 at every lag, the copies against the oracle (phase copies of the
complete synthetic field with the same phases, the gaps set afterwards) and
the oracle against the field, for the "all" rows at 99.9 and 99.99, pooled
over the seeds as ratios of sums.
"""
import argparse
import csv
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
B_FILE = r"D:\Faultline\runs\T010_additivity\T010_result.json"
LAGS = (3, 7, 14, 30, 60, 120, 240, 480)
MODEL_NAMES = ("M1", "M2", "M5", "M7", "B")
VARIANTS = ("site", "pooled")
SEEDS = (11, 12)
PERCENTILES = ("99.9", "99.99", "99.999")
WIDE = ["--corr-length-km", "1100,100", "--corr-share", "0.45,0.10", "--common-share", "0"]
COMMON = ["--copies", "2", "--percentiles", "99,99.9,99.99,99.999", "--threshold-fields", "10",
          "--rescale", "unit", "--inject-events", "6", "--recall", "--recall-events-series", "20"]
REALISATIONS = {3: 6, 7: 6, 14: 12, 30: 60, 60: 60, 120: 60, 240: 60, 480: 60}   # fields per run and seed
RECALL_LAGS = (7, 120)
RECALL_SHAPES = ((3.0, 1.0), (4.0, 1.0), (5.0, 1.0), (3.0, 3.0), (4.0, 3.0), (5.0, 3.0))


def m7_fractions(path=B_FILE):
    """The model-B fractions of M7: those of lag 120 in the result of the additivity diagnostic."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import lineA_reference_check as chk
    return chk.b_fractions_from_file(path, [120])[120]


def model_args(name, fractions):
    st = ["--noise", "student"]
    return {"M1": ["--noise", "gaussian"], "M2": st,
            "M5": st + ["--offset-rate-per-year", "0.035"],
            "M7": st + ["--b-fraction-h", repr(fractions["H"]), "--b-fraction-u", repr(fractions["U"])],
            "B": st + ["--b-fraction-h", "1", "--b-fraction-u", "1"]}[name]


def configurations(which):
    """(name, model, variant, lag, seed, height, duration) of the runs of a set."""
    out = []
    if which in ("a", "all"):
        out += [(m, v, lag, seed, 4.0, 1.0) for lag in LAGS for m in MODEL_NAMES for v in VARIANTS for seed in SEEDS]
    if which in ("b", "all"):
        out += [(m, v, lag, 11, h, d) for lag in RECALL_LAGS for m in ("M1", "M7")
                for v in ("none",) + VARIANTS for (h, d) in RECALL_SHAPES
                if not (v != "none" and (h, d) == (4.0, 1.0))]      # those are runs of set a
    return [("%s_%s_lag%d_s%d_h%g_d%g" % c,) + c for c in out]


def one(job):
    (name, model, variant, lag, seed, height, duration), cov, out, fractions, gap = job
    d = os.path.join(out, "runs", name)
    if os.path.isfile(os.path.join(d, "DONE")):
        return name, 0.0
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import lineA_reference_check as chk
    os.makedirs(d, exist_ok=True)
    args = ["--run", cov, "--out", d, "--lags", str(lag), "--realisations", str(REALISATIONS[lag]),
            "--seed", str(seed), "--score", variant, "--inject-height", repr(height),
            "--inject-duration-lags", repr(duration), "--force"] + COMMON + WIDE + model_args(model, fractions)
    if gap != "regional":
        args += ["--gap-members", gap]
    t0 = time.time()
    stdout = sys.stdout
    with open(os.path.join(d, "run.log"), "w", encoding="utf-8") as log:
        sys.stdout = log
        try:
            chk.main(args)
        finally:
            sys.stdout = stdout
    with open(os.path.join(d, "DONE"), "w", encoding="utf-8") as f:
        json.dump({"args": args, "seconds": round(time.time() - t0, 1)}, f)
    return name, time.time() - t0


def run(out, which, processes, gap="regional"):
    os.environ["OMP_NUM_THREADS"] = "1"
    from multiprocessing import Pool
    cov = os.path.join(out, "coverage400")
    if not os.path.isfile(os.path.join(cov, "stations.csv")):
        raise SystemExit("no coverage in %s; make it first with the command `coverage`" % cov)
    fractions = m7_fractions()
    jobs = configurations(which)
    jobs.sort(key=lambda c: -REALISATIONS[c[3]] * {3: 9131, 7: 9131, 14: 3043}.get(c[3], 1304))   # long first
    with Pool(processes, maxtasksperchild=1) as pool:
        for name, sec in pool.imap_unordered(one, [(c, cov, out, fractions, gap) for c in jobs]):
            print("%s %.0f s" % (name, sec), flush=True)
    print("all done", flush=True)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    return float(x) if x not in ("", None) else float("nan")


def classify(ratio, count, min_count=30.0, min_ratio=0.7):
    if not count >= min_count or not ratio > 0:
        return "undetermined"
    return "no_reference" if ratio < min_ratio else ("raise" if ratio < 1.0 else "as_is")


RANK = {"no_reference": 0, "raise": 1, "as_is": 2}


def worse(a, b):
    """The worse of two classes; undetermined only if both are."""
    if a == "undetermined":
        return b
    if b == "undetermined":
        return a
    return a if RANK[a] <= RANK[b] else b


def summary(out, test="T012"):
    runs = {}
    for c in configurations("all"):
        d = os.path.join(out, "runs", c[0])
        if os.path.isfile(os.path.join(d, "DONE")):
            runs[c[0]] = (c, read_csv(os.path.join(d, "reference_check.csv")),
                          read_csv(os.path.join(d, "event_recall.csv")))
    res = {"runs_found": len(runs), "classes": {}, "pass": {}, "recall": [], "criterion": {}, "oracle": {}}
    lines = []
    # (a) D008 classes, pooled over the seeds
    for lag in LAGS:
        for v in VARIANTS:
            verdict, notes = True, []
            for m in MODEL_NAMES:
                acc, per_seed = {}, {}
                for seed in SEEDS:
                    name = "%s_%s_lag%d_s%d_h4_d1" % (m, v, lag, seed)
                    if name not in runs:
                        continue
                    for row in runs[name][1]:
                        if row["percentile"] not in PERCENTILES:
                            continue
                        key = (row["neighbourhood"], row["statistic"], row["percentile"])
                        a = acc.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                        re, rd = num(row["real_events"]), num(row["real_detections"])
                        ce = re * num(row["n2_over_real"]) if re > 0 else 0.0
                        cd = rd * num(row["n2_over_real_detections"]) if rd > 0 else 0.0
                        a[0] += re; a[1] += ce; a[2] += rd; a[3] += cd
                        per_seed.setdefault(key, {})[seed] = worse(classify(num(row["n2_over_real"]), re),
                                                                   classify(num(row["n2_over_real_detections"]), rd))
                if not acc:
                    verdict = None
                    notes.append("%s missing" % m)
                    continue
                rows = {}
                for key, (re, ce, rd, cd) in sorted(acc.items()):
                    ratio_e = ce / re if re > 0 else float("nan")
                    ratio_d = cd / rd if rd > 0 else float("nan")
                    cls = worse(classify(ratio_e, re), classify(ratio_d, rd))
                    rows["%s_%s_%s" % key] = {"class": cls, "events": re, "ratio_events": ratio_e,
                                              "detections": rd, "ratio_detections": ratio_d,
                                              "per_seed": per_seed.get(key, {})}
                res["classes"]["%d_%s_%s" % (lag, m, v)] = rows
                counts = {k: sum(1 for r in rows.values() if r["class"] == k)
                          for k in ("no_reference", "raise", "as_is", "undetermined")}
                determined = [r for r in rows.values() if r["class"] != "undetermined"]
                low = min(determined, key=lambda r: min(x for x in (r["ratio_events"], r["ratio_detections"])
                                                        if x == x)) if determined else None
                lowest = min(x for x in (low["ratio_events"], low["ratio_detections"]) if x == x) if low else None
                if counts["no_reference"] > 0:
                    verdict = False if verdict is not None else verdict
                if not determined:
                    verdict = False if verdict is not None else verdict
                    notes.append("%s not determined" % m)
                lines.append("lag %3d %-6s %-2s  no_ref %2d  raise %2d  as_is %2d  undet %2d  lowest %s" % (
                    lag, v, m, counts["no_reference"], counts["raise"], counts["as_is"], counts["undetermined"],
                    "%.2f" % lowest if lowest is not None else "--"))
            res["pass"]["%d_%s" % (lag, v)] = {"pass": verdict, "notes": notes}
            lines.append("lag %3d %-6s  => %s %s" % (lag, v, {True: "PASS", False: "FAIL", None: "INCOMPLETE"}[verdict],
                                                       "; ".join(notes)))
    # (b) recall at the field's own level, height and duration, horizontal and all, local and regional
    lines.append("")
    lines.append("recall at the field's own level, 6 events, 99.999 / 99.99 (local | regional): C1H C2H all")
    for lag in RECALL_LAGS:
        for m in ("M1", "M7"):
            for (h, dur) in RECALL_SHAPES:
                for v in ("none",) + VARIANTS:
                    name = "%s_%s_lag%d_s11_h%g_d%g" % (m, v, lag, h, dur)
                    if name not in runs:
                        continue
                    cells = []
                    for nb in ("local", "regional"):
                        for st in ("C1H", "C2H", "all"):
                            x = {r["percentile"]: r for r in runs[name][2] if r["neighbourhood"] == nb
                                 and r["statistic"] == st and r["events_per_field"] == "6"}
                            vals = [num(x[p]["recall_field_level"]) if p in x else float("nan")
                                    for p in ("99.999", "99.99")]
                            res["recall"].append({"lag": lag, "model": m, "variant": v, "height": h,
                                                  "duration_lags": dur, "neighbourhood": nb, "statistic": st,
                                                  "recall_99.999": vals[0], "recall_99.99": vals[1]})
                            cells.append("%.2f/%.2f" % tuple(vals))
                    lines.append("lag %3d %-2s h%g d%g %-6s %s | %s" % (lag, m, h, dur, v, " ".join(cells[:3]),
                                                                       " ".join(cells[3:])))
    # recall at the level of the copies (the level a detection is judged against), 6 events
    lines.append("")
    lines.append("recall at the copies' level, 6 events, 99.999 / 99.99 (local | regional): C1H C2H all")
    res["recall_copies"] = []
    for lag in RECALL_LAGS:
        for m in ("M1", "M7"):
            for (h, dur) in RECALL_SHAPES:
                for v in ("none",) + VARIANTS:
                    name = "%s_%s_lag%d_s11_h%g_d%g" % (m, v, lag, h, dur)
                    if name not in runs:
                        continue
                    cells = []
                    for nb in ("local", "regional"):
                        for st in ("C1H", "C2H", "all"):
                            x = {r["percentile"]: r for r in runs[name][2] if r["neighbourhood"] == nb
                                 and r["statistic"] == st and r["events_per_field"] == "6"}
                            vals = [num(x[p]["recall_plain"]) if p in x and "recall_plain" in x[p] else float("nan")
                                    for p in ("99.999", "99.99")]
                            res["recall_copies"].append({"lag": lag, "model": m, "variant": v, "height": h,
                                                         "duration_lags": dur, "neighbourhood": nb, "statistic": st,
                                                         "recall_99.999": vals[0], "recall_99.99": vals[1]})
                            cells.append("%.2f/%.2f" % tuple(vals))
                    lines.append("lag %3d %-2s h%g d%g %-6s %s | %s" % (lag, m, h, dur, v, " ".join(cells[:3]),
                                                                       " ".join(cells[3:])))
    # (c) the recall criterion of D018 (b), M2 and M7, 6 and 20 events
    lines.append("")
    lines.append("recall criterion D018 (b): rows met / rows judged (6 events, 20 events)")
    for lag in LAGS:
        for v in VARIANTS:
            for m in ("M2", "M7"):
                for seed in SEEDS:
                    name = "%s_%s_lag%d_s%d_h4_d1" % (m, v, lag, seed)
                    if name not in runs:
                        continue
                    got = {}
                    for n in ("6", "20"):
                        rows = [r for r in runs[name][2] if r["events_per_field"] == n]
                        judged = [r for r in rows if r["criterion"] in ("met", "fail")]
                        got[n] = (sum(r["criterion"] == "met" for r in judged), len(judged), len(rows))
                    res["criterion"][name] = got
                    lines.append("lag %3d %-6s %-2s seed %d  6: %d/%d (of %d)  20: %d/%d (of %d)" % (
                        lag, v, m, seed, *got["6"], *got["20"]))
    # the copies against the oracle under M1, pooled over the seeds
    lines.append("")
    lines.append("M1: copies/oracle and oracle/field, 'all' rows, events and detections, pooled over the seeds")
    for lag in LAGS:
        for v in VARIANTS:
            for nb in ("local", "regional"):
                for p in ("99.9", "99.99"):
                    acc = [0.0] * 6                     # real, n2, oracle: events; real, n2, oracle: detections
                    for seed in SEEDS:
                        name = "M1_%s_lag%d_s%d_h4_d1" % (v, lag, seed)
                        for row in runs.get(name, (None, []))[1]:
                            if (row["neighbourhood"], row["statistic"], row["percentile"]) != (nb, "all", p):
                                continue
                            for i, (r, n2r, n2o) in enumerate((("real_events", "n2_over_real", "n2_over_oracle"),
                                                               ("real_detections", "n2_over_real_detections",
                                                                "n2_over_oracle_detections"))):
                                real, a, b = num(row[r]), num(row[n2r]), num(row[n2o])
                                if real > 0 and a > 0 and b > 0:
                                    acc[3 * i] += real
                                    acc[3 * i + 1] += real * a
                                    acc[3 * i + 2] += real * a / b
                    if not acc[0]:
                        continue
                    q = {"n2_over_oracle_events": acc[1] / acc[2], "oracle_over_real_events": acc[2] / acc[0],
                         "n2_over_oracle_detections": acc[4] / acc[5] if acc[5] else float("nan"),
                         "oracle_over_real_detections": acc[5] / acc[3] if acc[3] else float("nan"),
                         "real_events": acc[0], "real_detections": acc[3]}
                    res["oracle"]["%d_%s_%s_%s" % (lag, v, nb, p)] = q
                    lines.append("lag %3d %-6s %-8s %-6s  events n2/orc %.2f orc/real %.2f  "
                                 "detections n2/orc %.2f orc/real %.2f" % (
                                     lag, v, nb, p, q["n2_over_oracle_events"], q["oracle_over_real_events"],
                                     q["n2_over_oracle_detections"], q["oracle_over_real_detections"]))
    with open(os.path.join(out, "%s_summary.json" % test), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=lambda o: None)
    with open(os.path.join(out, "%s_summary.txt" % test), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("coverage", "run", "summary"))
    ap.add_argument("out")
    ap.add_argument("--set", default="all", choices=("a", "b", "all"))
    ap.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--gap-members", default="regional", choices=("regional", "radius"))
    ap.add_argument("--test", default="T012", help="name of the summary files")
    args = ap.parse_args(argv)
    if args.command == "coverage":
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import synthetic_coverage
        synthetic_coverage.make(os.path.join(args.out, "coverage400"))
    elif args.command == "run":
        run(args.out, args.set, args.processes, args.gap_members)
    else:
        summary(args.out, args.test)


if __name__ == "__main__":
    main()
