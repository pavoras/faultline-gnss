"""Describe the distribution of the values of z from the Line A station stage.

Per lag and component, over the series that are not flagged descriptive:
pooled fractions of values with |z| beyond 3, 4, 5, 6 and at the clip limit,
and per series (at least --min-values values) the fraction beyond 3 and the
plain standard deviation, as percentiles over the series. For comparison the
same quantities for a Gaussian and for the values of the noise model with
Student noise of the reference check (own share times Student t plus the rest
Gaussian, robust scaling, clip), by simulation.

  py scripts/lineA_z_tails.py --run D:/Faultline/derived/lineA_v0/d2 --out experiments/T006_z_tails
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import network_stage as ns  # noqa: E402
from faultline import reference as ref  # noqa: E402
from faultline.lock import LOCK_MJD  # noqa: E402

LIMITS = (3.0, 4.0, 5.0, 6.0)
PCT = (10, 50, 90)


def describe(z, min_values=200):
    """z: (n_series, n_times) with NaN where invalid, clipped at the z limit.
    Returns a dict of the summary quantities."""
    a = np.abs(z)
    valid = np.isfinite(a)
    n = valid.sum(axis=1)
    total = int(n.sum())
    out = {"n_series": int((n > 0).sum()), "n_values": total}
    for lim in LIMITS:
        out[f"frac_gt{lim:g}"] = float((a > lim).sum() / total) if total else float("nan")
    out["frac_clip"] = float((a >= ns.Z_CLIP).sum() / total) if total else float("nan")
    keep = n >= min_values
    out["n_series_long"] = int(keep.sum())
    if keep.any():
        zk, nk = z[keep], n[keep]
        f3 = (np.abs(zk) > 3).sum(axis=1) / nk
        sd = np.sqrt(np.nanmean(zk.astype(np.float64) ** 2, axis=1) - np.nanmean(zk.astype(np.float64), axis=1) ** 2)
        for p in PCT:
            out[f"series_frac_gt3_p{p}"] = float(np.percentile(f3, p))
            out[f"series_sd_p{p}"] = float(np.percentile(sd, p))
    return out


def simulated(kind, own_share=0.45, df=3.0, n_series=2000, n_times=1000, seed=1):
    """Values of a comparison model, scaled and clipped like the noise of the reference check."""
    rng = np.random.default_rng([seed, 6])
    x = rng.standard_normal((n_series, n_times))
    if kind == "student":
        own = rng.standard_normal((n_series, n_times))
        own *= np.sqrt(df / rng.chisquare(df, size=own.shape)) * np.sqrt((df - 2.0) / df)
        x = np.sqrt(own_share) * own + np.sqrt(1.0 - own_share) * x
    x /= ref.robust_sd_rows(x)[:, None]
    return np.clip(x, -ns.Z_CLIP, ns.Z_CLIP).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lags", default="3,7,14,30,60,120,240,480")
    ap.add_argument("--min-values", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for kind in ("gaussian", "student"):
        rows.append({"source": "model_" + kind, "lag": "", "component": "", **describe(simulated(kind), a.min_values)})
    for lag in [int(x) for x in a.lags.split(",")]:
        d = os.path.join(a.run, f"lag{lag}")
        grid = np.load(os.path.join(d, "grid.npy"))
        if len(grid) and grid.max() >= LOCK_MJD:
            raise RuntimeError(f"lag {lag}: grid reaches the data lock; refusing to run")
        desc = np.load(os.path.join(d, "descriptive.npy"))
        for c, name in enumerate("ENU"):
            z = np.load(os.path.join(d, f"z_{name}.npy"), mmap_mode="r")
            z = np.array(z[~desc[:, c]], dtype=np.float32)
            rows.append({"source": "data", "lag": lag, "component": name, **describe(z, a.min_values)})
            print(f"lag {lag} {name}: {rows[-1]['n_series']} series", flush=True)
    fields = list(rows[0])
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(os.path.join(a.out, "z_tails.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(a.out, "z_tails.json"), "w", encoding="utf-8") as fh:
        json.dump({"run": a.run, "lags": a.lags, "min_values": a.min_values, "limits": LIMITS,
                   "model_student": {"own_share": 0.45, "df": 3.0}, "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
