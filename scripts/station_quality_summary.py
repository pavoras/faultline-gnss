"""Small summary of the station quality table (output of station_quality.py).

Writes a JSON file with counts and quantiles; no station is selected or
removed. Whole-record figures and figures restricted to days before the data
lock (prefix `pre_`) are kept apart, as in the table.

Example
  py scripts/station_quality_summary.py --out experiments/T002_station_quality/summary.json
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def quantiles(values):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0}
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(v.size), "p05": round(float(q[0]), 3), "p25": round(float(q[1]), 3),
            "p50": round(float(q[2]), 3), "p75": round(float(q[3]), 3), "p95": round(float(q[4]), 3)}


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=r"D:\Faultline\derived\station_quality.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = Path(args.table).read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    col = lambda name: [number(r[name]) for r in rows]
    days, pre_days = np.array(col("n_days")), np.array(col("pre_days"))
    pre_days = np.where(np.isfinite(pre_days), pre_days, 0.0)
    out = {
        "table_sha256": hashlib.sha256(raw).hexdigest(),
        "stations": len(rows),
        "first_date_min": min(r["first_date"] for r in rows if r["first_date"]),
        "last_date_max": max(r["last_date"] for r in rows if r["last_date"]),
        "whole_record": {
            "days_with_data": quantiles(days),
            "stations_with_at_least_years": {str(y): int((days >= 365.25 * y).sum()) for y in (1, 3, 5, 10, 20)},
            "missing_share": quantiles(col("missing_share")),
            "day_to_day_scatter_mm": {c: quantiles(col(f"d1_{c}_mm")) for c in "enu"},
            "residual_scatter_mm": {c: quantiles(col(f"res_{c}_mm")) for c in "enu"},
        },
        "before_lock": {
            "stations_with_data": int((pre_days > 0).sum()),
            "days_with_data": quantiles(pre_days[pre_days > 0]),
            "stations_with_at_least_years": {str(y): int((pre_days >= 365.25 * y).sum()) for y in (1, 3, 5, 10, 20)},
            "missing_share": quantiles(col("pre_missing_share")),
            "day_to_day_scatter_mm": {c: quantiles(col(f"pre_d1_{c}_mm")) for c in "enu"},
            "residual_scatter_mm": {c: quantiles(col(f"pre_res_{c}_mm")) for c in "enu"},
            "listed_steps_code1_total": int(np.nansum(col("pre_steps_code1"))),
            "listed_steps_code2_total": int(np.nansum(col("pre_steps_code2"))),
        },
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out)[:1800])


if __name__ == "__main__":
    main()
