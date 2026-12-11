#!/usr/bin/env python
"""Per-station quality description of the converted NGL daily series.

Reads the per-station files and index of ingest_daily.py and the NGL steps
file of the mirror, and writes one row per station to
D:\\Faultline\\derived\\station_quality.csv (plus a JSON sidecar with the
inputs, their SHA-256, unparsable step lines and per-station errors).
Stations are described, never removed.

Every statistic exists twice: over the whole record, and restricted to days
before the data lock (mjd < LOCK_MJD, i.e. before 2019-01-01; prefix `pre_`).
Station selection or weighting for earthquake-conditioned analyses may use
only the `pre_` columns; the whole-record columns and the `post_` step counts
contain information from the locked period.

Columns (whole record; the `pre_` variants are the same on the pre-lock part)
  first_date, last_date, n_days     span and number of daily solutions
                                    (pre_first, pre_last, pre_days)
  missing_share                     1 - n_days / (last - first + 1)
  n_bad_sigma                       days flagged bad_sigma (any sigma >= 9.0 m)
  n_malformed                       malformed lines skipped by the parser (whole file)
  d1_{e,n,u}_mm                     day-to-day robust scatter: 1.4826 * MAD of
                                    differences between consecutive days, / sqrt(2)
  res_{e,n,u}_mm                    robust scatter (1.4826 * MAD) of residuals after a
                                    least-squares fit of offset + rate + annual +
                                    semi-annual sinusoids; the fit is repeated 3 times
                                    without points beyond 5 robust sigmas. Steps are
                                    NOT modelled, so stations with large offsets get
                                    large values on purpose.
  d1 and res exclude days flagged bad_sigma.
  pre_steps_code{1,2}               entries in the NGL steps file dated before the lock
                                    (1 = equipment change, 2 = possible earthquake step)
  post_steps_code{1,2}              entries dated on or after the lock
  steps_other                       entries with other codes (any date)

Example
  py scripts/station_quality.py --stations docs/sample_stations.txt
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import DEFAULT_DERIVED_ROOT, DEFAULT_RAW_ROOT  # noqa: E402
from faultline.io_ngl import load_station_file, mjd_to_date, safe_file_name, yymmmdd_to_mjd  # noqa: E402
from faultline.lock import LOCK_MJD  # noqa: E402

MAD_K = 1.4826
YEAR_D = 365.25
MIN_STEP_PARSE_SHARE = 0.9
STAT_FIELDS = ["first_date", "last_date", "n_days", "missing_share", "n_bad_sigma",
               "d1_e_mm", "d1_n_mm", "d1_u_mm", "res_e_mm", "res_n_mm", "res_u_mm"]
PRE_NAMES = {"first_date": "pre_first", "last_date": "pre_last", "n_days": "pre_days"}
FIELDS = (["station", "lat", "lon", "height"] + STAT_FIELDS + ["n_malformed"]
          + [PRE_NAMES.get(f, "pre_" + f) for f in STAT_FIELDS]
          + ["pre_steps_code1", "pre_steps_code2", "post_steps_code1", "post_steps_code2",
             "steps_other", "source_sha256"])


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def robust_sigma(x):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(MAD_K * np.median(np.abs(x - np.median(x))))


def day_to_day_scatter(mjd, y):
    ok = np.diff(mjd) == 1
    if ok.sum() < 10:
        return float("nan")
    return robust_sigma(np.diff(y)[ok]) / np.sqrt(2.0)


def seasonal_residual_scatter(mjd, y, n_iter=3, clip=5.0):
    if len(y) < 30:
        return float("nan")
    t = (mjd - mjd.mean()) / YEAR_D
    w = 2 * np.pi * t
    A = np.column_stack([np.ones_like(t), t, np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])
    use = np.ones(len(y), dtype=bool)
    res = y
    for _ in range(n_iter):
        coef, *_ = np.linalg.lstsq(A[use], y[use], rcond=None)
        res = y - A @ coef
        s = robust_sigma(res[use])
        new = np.abs(res - np.median(res[use])) <= clip * s if s > 0 else use
        if new.sum() < 30 or np.array_equal(new, use):
            break
        use = new
    return robust_sigma(res)


def read_steps(data):
    """Parse the NGL steps file from its bytes.

    Returns ({station: [(mjd, code), ...]}, n_parsed, n_unparsable, examples).
    Blank lines are ignored; every other line that does not give a station,
    a YYMMMDD date and an integer code counts as unparsable.
    """
    steps, n_ok, n_bad, examples = {}, 0, 0, []
    for lineno, line in enumerate(data.decode("ascii", errors="replace").splitlines(), start=1):
        p = line.split()
        if not p:
            continue
        try:
            if len(p) < 3:
                raise ValueError("too few columns")
            item = (yymmmdd_to_mjd(p[1]), int(p[2]))
        except (ValueError, KeyError) as exc:
            n_bad += 1
            if len(examples) < 20:
                examples.append((lineno, str(exc)))
            continue
        steps.setdefault(p[0], []).append(item)
        n_ok += 1
    return steps, n_ok, n_bad, examples


def stats(mjd, a, sel):
    """Statistics of the days selected by boolean mask `sel` (dict keyed by STAT_FIELDS)."""
    out = {k: "" for k in STAT_FIELDS}
    out["n_days"] = int(sel.sum())
    if not sel.any():
        return out
    m = mjd[sel]
    first, last = int(m[0]), int(m[-1])
    bad = a["bad_sigma"][sel]
    out.update(first_date=mjd_to_date(first).isoformat(), last_date=mjd_to_date(last).isoformat(),
               missing_share="%.4f" % (1 - len(m) / (last - first + 1)), n_bad_sigma=int(bad.sum()))
    good = ~bad
    for c, key in (("e", "east"), ("n", "north"), ("u", "up")):
        y = a[key][sel][good]
        out["d1_%s_mm" % c] = "%.3f" % (1000 * day_to_day_scatter(m[good], y))
        out["res_%s_mm" % c] = "%.3f" % (1000 * seasonal_residual_scatter(m[good], y))
    return out


def describe(job):
    """Worker: one station. Returns ("ok", row) or ("error", info); never raises."""
    sta, idx_row, daily_dir, st = job
    try:
        a, meta = load_station_file(os.path.join(daily_dir, safe_file_name(sta + ".npz")))
        mjd = a["mjd"].astype(np.int64)
        row = dict(station=sta, lat=idx_row["lat"], lon=idx_row["lon"], height=idx_row["height"],
                   n_malformed=meta.get("n_malformed", ""), source_sha256=meta.get("source_sha256", ""))
        row.update(stats(mjd, a, np.ones(len(mjd), dtype=bool)))
        for k, v in stats(mjd, a, mjd < LOCK_MJD).items():
            row[PRE_NAMES.get(k, "pre_" + k)] = v
        row.update(pre_steps_code1=sum(1 for m, k in st if k == 1 and m < LOCK_MJD),
                   pre_steps_code2=sum(1 for m, k in st if k == 2 and m < LOCK_MJD),
                   post_steps_code1=sum(1 for m, k in st if k == 1 and m >= LOCK_MJD),
                   post_steps_code2=sum(1 for m, k in st if k == 2 and m >= LOCK_MJD),
                   steps_other=sum(1 for _, k in st if k not in (1, 2)))
        return "ok", row
    except Exception as exc:  # one bad file must not stop the run
        return "error", {"station": sta, "error": repr(exc)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily", default=os.path.join(DEFAULT_DERIVED_ROOT, "daily_v1"))
    ap.add_argument("--steps", default=os.path.join(DEFAULT_RAW_ROOT, "meta", "steps.txt"))
    ap.add_argument("--out", default=os.path.join(DEFAULT_DERIVED_ROOT, "station_quality.csv"))
    ap.add_argument("--stations", default=None, help="optional file with station IDs (first column)")
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args()

    run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index_path = os.path.join(a.daily, "index.csv")
    index_sha = sha256_of(index_path)
    with open(index_path, newline="", encoding="utf-8") as f:
        index = {r["station"]: r for r in csv.DictReader(f)}
    not_in_index = []
    if a.stations:
        with open(a.stations, encoding="utf-8") as f:
            wanted = {l.split()[0] for l in f if l.strip() and not l.startswith("#")}
        not_in_index = sorted(wanted - set(index))
        index = {k: v for k, v in index.items() if k in wanted}

    with open(a.steps, "rb") as f:
        steps_bytes = f.read()
    steps, n_ok, n_bad, bad_examples = read_steps(steps_bytes)
    print("steps file: %d lines parsed, %d unparsable" % (n_ok, n_bad))
    if n_ok + n_bad and n_ok / (n_ok + n_bad) < MIN_STEP_PARSE_SHARE:
        sys.exit("steps file: only %d of %d lines parsed; format changed?" % (n_ok, n_ok + n_bad))

    jobs = [(sta, index[sta], a.daily, steps.get(sta, [])) for sta in sorted(index)]
    with Pool(processes=max(1, a.processes)) as pool:
        results = pool.map(describe, jobs, chunksize=8)
    rows = [r for status, r in results if status == "ok"]
    errors = [r for status, r in results if status != "ok"]

    tmp = "%s.%d.tmp" % (a.out, os.getpid())
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, a.out)
    side = dict(run_utc=run_utc, rows=len(rows), lock_mjd=LOCK_MJD, station_filter=a.stations,
                stations_in_filter_not_in_index=not_in_index,
                daily_index=index_path, daily_index_sha256=index_sha,
                steps_file=a.steps, steps_sha256=hashlib.sha256(steps_bytes).hexdigest(),
                steps_lines_parsed=n_ok, steps_lines_unparsable=n_bad,
                steps_unparsable_examples=bad_examples, errors=errors)
    side_path = os.path.splitext(a.out)[0] + ".json"
    tmp = "%s.%d.tmp" % (side_path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(side, f, indent=1)
    os.replace(tmp, side_path)
    print("wrote %s (%d stations, %d errors, %d filter entries not in index)"
          % (a.out, len(rows), len(errors), len(not_in_index)))
    for e in errors[:20]:
        print("  error:", e, file=sys.stderr)


if __name__ == "__main__":
    main()
