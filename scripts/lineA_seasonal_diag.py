"""Seasonal change of the noise of the site fields (Line A revision 1, decision
D024 point 1): a description of the noise only, on the network-stage output
of the tuning regions (dates before 2018-01-01).

For every region, pass, lag and component, over the sites whose
neighbourhoods are centred in the region box (the centre sites):
  - the robust spread of z by calendar month relative to the whole record,
    and the winter ratio rsd(Nov-Mar) / rsd(Apr-Oct) (median and quartiles
    over the sites);
  - split-half reliability of the month profile: correlation over the 12
    months of the log profiles from even and from odd years (median over
    sites with at least 6 years);
  - the share of large values (|z| > 4 robust spreads of the site) that fall
    in November to March, against the share of all valid values there;
  - the same after the seasonal scale of faultline.seasonal (leave one year
    out), and for the mean of the local neighbourhood, S = sum z / sqrt(n)
    over its valid sites (n >= 3), before and after the site-level scale.
With `--statistics`: the coherence statistics (C1, C2; local and regional
neighbourhoods of the centre sites) computed densely from z, from the
site-scaled field (layer 1) and divided by the stream's seasonal factor
pooled over the region's neighbourhoods (layers 1 and 2,
`faultline.seasonal`), and for each stream the share of
the largest values (the top 1 %, 0.1 % and 0.01 % of all its values) that
fall in November to March, against the share of all its values there.
Nothing is detected, ranked or compared with any event list. Output: a JSON
file and a capped text summary.

Example
  py scripts/lineA_seasonal_diag.py --t018 D:\\Faultline\\runs\\T018_tier2 --out D:\\Faultline\\runs\\rev1_diag
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import network_stage as ns  # noqa: E402
from faultline import seasonal as se  # noqa: E402
from faultline.lock import LOCK_MJD  # noqa: E402

REGIONS = {"cascadia": (40.0, 50.5, -128.0, -120.0), "swjapan": (31.0, 36.0, 130.0, 139.0),
           "hawaii": (18.5, 20.5, -156.5, -154.5), "ceurope": (46.0, 54.0, 4.0, 16.0)}
CUTOFF_MJD = 58119                      # 2018-01-01
WINTER = (11, 12, 1, 2, 3)
TAIL = 4.0
MIN_SPLIT_YEARS = 6
_EPOCH = np.datetime64("1858-11-17", "D")


def months(grid):
    d = np.asarray(grid, dtype=np.int64).astype("timedelta64[D]") + _EPOCH
    return (d.astype("datetime64[M]").astype(np.int64) % 12) + 1


def rsd(a):
    a = a[np.isfinite(a)]
    if len(a) < 10:
        return np.nan
    m = np.median(a)
    return 1.4826 * float(np.median(np.abs(a - m)))


def row_stats(v, mon, yrs):
    """Per-row numbers: winter ratio, month profile, split-half correlation,
    tail counts (winter, all), valid counts (winter, all)."""
    ok = np.isfinite(v)
    win = np.isin(mon, WINTER)
    s_all = rsd(v)
    out = {"ratio": np.nan, "profile": None, "split": np.nan, "tail": (0, 0), "valid": (0, 0)}
    if not s_all > 0:
        return out
    out["ratio"] = rsd(np.where(win, v, np.nan)) / rsd(np.where(~win, v, np.nan))
    out["profile"] = [rsd(np.where(mon == m, v, np.nan)) / s_all for m in range(1, 13)]
    big = ok & (np.abs(v - np.nanmedian(v)) > TAIL * s_all)
    out["tail"] = (int((big & win).sum()), int(big.sum()))
    out["valid"] = (int((ok & win).sum()), int(ok.sum()))
    yv = np.unique(yrs[ok])
    if len(yv) >= MIN_SPLIT_YEARS:
        halves = []
        for par in (0, 1):
            h = np.where(yrs % 2 == par, v, np.nan)
            sh = rsd(h)
            halves.append([rsd(np.where(mon == m, h, np.nan)) / sh if sh > 0 else np.nan for m in range(1, 13)])
        a, b = np.log(np.array(halves[0])), np.log(np.array(halves[1]))
        good = np.isfinite(a) & np.isfinite(b)
        if good.sum() >= 10 and np.std(a[good]) > 0 and np.std(b[good]) > 0:
            out["split"] = float(np.corrcoef(a[good], b[good])[0, 1])
    return out


def summarise(stats):
    r = np.array([s["ratio"] for s in stats], dtype=np.float64)
    r = r[np.isfinite(r)]
    sp = np.array([s["split"] for s in stats], dtype=np.float64)
    sp = sp[np.isfinite(sp)]
    prof = np.array([s["profile"] for s in stats if s["profile"] is not None], dtype=np.float64)
    tw = sum(s["tail"][0] for s in stats)
    ta = sum(s["tail"][1] for s in stats)
    vw = sum(s["valid"][0] for s in stats)
    va = sum(s["valid"][1] for s in stats)
    q = (lambda a: [round(float(x), 3) for x in np.percentile(a, [25, 50, 75])] if len(a) else None)
    return {"rows": len(r), "winter_ratio_q25_50_75": q(r),
            "share_rows_ratio_above_1.2": round(float((r > 1.2).mean()), 3) if len(r) else None,
            "share_rows_ratio_below_0.83": round(float((r < 1 / 1.2).mean()), 3) if len(r) else None,
            "month_profile_median": [round(float(x), 3) for x in np.nanmedian(prof, axis=0)] if len(prof) else None,
            "split_half_corr_median": round(float(np.median(sp)), 3) if len(sp) else None, "split_half_rows": len(sp),
            "tail_winter_share": round(tw / ta, 3) if ta else None, "tail_count": ta,
            "valid_winter_share": round(vw / va, 3) if va else None}


def neighbourhood_mean(field_c, members, centres):
    """S = sum z / sqrt(n) over the valid members (n >= 3) of each centre's neighbourhood."""
    mem = members[centres]
    mv = mem >= 0
    vals = field_c[np.where(mv, mem, 0)]                       # (n_centres, K, T)
    vals = np.where(mv[:, :, None], vals, np.nan)
    n = np.isfinite(vals).sum(axis=1)
    s = np.nansum(vals, axis=1) / np.sqrt(np.maximum(n, 1))
    s[n < ns.MIN_VALID_SITES] = np.nan
    return s


def run_region(t018, region, lags, log):
    box = REGIONS[region]
    net = os.path.join(t018, region, "network")
    sta = os.path.join(t018, region, "station", "d2")
    lat, lon = [], []
    with open(os.path.join(net, "sites.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lat.append(float(r["lat"]))
            lon.append(float(r["lon"]))
    lat, lon = np.array(lat), (np.array(lon) + 180.0) % 360.0 - 180.0
    centres = np.flatnonzero(ns.in_box(lat, lon, box))
    members = np.load(os.path.join(net, "members_local.npy"))
    zone = np.unique(members[centres][members[centres] >= 0])
    zone_index = {int(s): i for i, s in enumerate(zone)}
    local = np.vectorize(lambda s: zone_index.get(int(s), -1) if s >= 0 else -1)(members[zone])
    centre_rows = np.array([zone_index[int(c)] for c in centres])
    out = {}
    for lag in lags:
        grid = np.load(os.path.join(sta, "lag%d" % lag, "grid.npy")).astype(np.int64)
        if len(grid) and int(grid[-1]) >= min(CUTOFF_MJD, LOCK_MJD):
            raise RuntimeError("lag %d: grid reaches 2018-01-01" % lag)
        mon = months(grid)
        yrs = se.year_and_phase(grid)[0]
        for pas in ("A", "B"):
            path = os.path.join(net, "lag%d" % lag, "z%s_E.npy" % pas)
            if not os.path.isfile(path):
                continue
            t0 = time.time()
            for comp in ("E", "N", "U"):
                z = np.load(os.path.join(net, "lag%d" % lag, "z%s_%s.npy" % (pas, comp)), mmap_mode="r")
                zz = np.array(z[zone], dtype=np.float64)
                if not np.isfinite(zz[centre_rows]).any():
                    continue
                corr, _ = se.apply(zz, grid, out=np.empty_like(zz))
                key = "%s/lag%d/%s/%s" % (region, lag, pas, comp)
                res = {}
                for name, fld in (("site_raw", zz), ("site_scaled", corr)):
                    res[name] = summarise([row_stats(fld[i], mon, yrs) for i in centre_rows])
                for name, fld in (("nbhd_raw", zz), ("nbhd_scaled", corr)):
                    s = neighbourhood_mean(fld, local, np.arange(len(zone)))[centre_rows]
                    res[name] = summarise([row_stats(s[i], mon, yrs) for i in range(len(s))])
                out[key] = res
            log("%s lag %d pass %s: %.0f s" % (region, lag, pas, time.time() - t0))
    return out, {"centres": int(len(centres)), "zone_sites": int(len(zone))}


TOP_FRACTIONS = (0.01, 0.001, 0.0001)


def winter_shares(values, win_cols):
    """Share in winter of all finite values and of the top fractions (pooled over rows)."""
    ok = np.isfinite(values)
    v = values[ok]
    w = np.broadcast_to(win_cols[None, :], values.shape)[ok]
    out = {"n": int(len(v)), "valid": round(float(w.mean()), 3) if len(v) else None}
    order = np.argsort(-v, kind="stable")
    for f in TOP_FRACTIONS:
        k = max(1, int(round(f * len(v))))
        out["top_%g" % f] = round(float(w[order[:k]].mean()), 3) if len(v) else None
    return out


def run_region_statistics(t018, region, lags, log):
    box = REGIONS[region]
    net = os.path.join(t018, region, "network")
    sta = os.path.join(t018, region, "station", "d2")
    lat, lon = [], []
    with open(os.path.join(net, "sites.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lat.append(float(r["lat"]))
            lon.append(float(r["lon"]))
    lat, lon = np.array(lat), (np.array(lon) + 180.0) % 360.0 - 180.0
    centres = ns.in_box(lat, lon, box)
    members = {name: np.load(os.path.join(net, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
    zone = np.flatnonzero(ns.zone_of_centres(members, centres))
    index = np.full(len(lat), -1, dtype=np.int64)
    index[zone] = np.arange(len(zone))
    nbs = {}
    for name, m in members.items():
        cm = ns.centre_members(m, centres)[zone]
        nbs[name] = ns.Neighbourhood(name, np.where(cm >= 0, index[np.maximum(cm, 0)], -1))
    out = {}
    for lag in lags:
        grid = np.load(os.path.join(sta, "lag%d" % lag, "grid.npy")).astype(np.int64)
        if len(grid) and int(grid[-1]) >= min(CUTOFF_MJD, LOCK_MJD):
            raise RuntimeError("lag %d: grid reaches 2018-01-01" % lag)
        win = np.isin(months(grid), WINTER)
        for pas in ("A", "B"):
            path = os.path.join(net, "lag%d" % lag, "z%s_E.npy" % pas)
            if not os.path.isfile(path):
                continue
            t0 = time.time()
            z = [np.array(np.load(os.path.join(net, "lag%d" % lag, "z%s_%s.npy" % (pas, c)), mmap_mode="r")[zone],
                          dtype=np.float32) for c in "ENU"]
            q = [se.apply(a, grid)[0] for a in z]
            res = {}
            for label, fld in (("raw", z), ("layer1", q)):
                _, dense, _ = ns.dense_statistics(ns.ArrayField(*fld), nbs)
                for (name, stat), (v, _f, _n) in dense.items():
                    key = "%s_%s" % (name, stat)
                    res.setdefault(key, {})[label] = winter_shares(v, win)
                    if label == "layer1":
                        G, _ = se.pooled_factor(v, grid)
                        res[key]["layer1+2"] = winter_shares(v / G[None, :], win)
                del dense
            out["%s/lag%d/%s" % (region, lag, pas)] = res
            log("%s lag %d pass %s statistics: %.0f s" % (region, lag, pas, time.time() - t0))
    return out


def text_line_statistics(key, res):
    def mean(label, f):
        x = [r[label]["top_%g" % f] for r in res.values() if r[label]["top_%g" % f] is not None]
        return "%.2f" % np.mean(x) if x else "-"
    valid = np.mean([r["raw"]["valid"] for r in res.values() if r["raw"]["valid"] is not None])
    parts = ["%s %s/%s/%s" % (label, mean(label, 0.01), mean(label, 0.001), mean(label, 0.0001))
             for label in ("raw", "layer1", "layer1+2")]
    return "%-20s valid %.2f | %s" % (key, valid, " | ".join(parts))


def text_line(key, res):
    def f(r):
        q = r["winter_ratio_q25_50_75"]
        return "%s [%s,%s] split %s tail %s/%s n=%d" % (
            "-" if q is None else q[1], "-" if q is None else q[0], "-" if q is None else q[2],
            r["split_half_corr_median"], r["tail_winter_share"], r["valid_winter_share"], r["tail_count"])
    return "%-24s site %s | scaled %s | nbhd %s | nbhd scaled %s" % (
        key, f(res["site_raw"]), f(res["site_scaled"]), f(res["nbhd_raw"]), f(res["nbhd_scaled"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t018", required=True, help="T018 run folder (network-stage output per region)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--regions", default=",".join(REGIONS))
    ap.add_argument("--lags", default="3,7,14,30,60,120")
    ap.add_argument("--statistics", action="store_true",
                    help="winter shares of the largest values of the coherence statistics (layers 1 and 2)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    lags = [int(x) for x in a.lags.split(",")]
    logf = open(os.path.join(a.out, "seasonal_diag.log"), "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    if a.statistics:
        results = {}
        for region in a.regions.split(","):
            results.update(run_region_statistics(a.t018, region, lags, log))
        with open(os.path.join(a.out, "seasonal_stat_diag.json"), "w", encoding="utf-8") as f:
            json.dump({"rules": se.RULES, "stat_rules": se.STAT_RULES, "winter_months": WINTER,
                       "top_fractions": TOP_FRACTIONS, "results": results}, f, indent=1)
        lines = ["winter share of the top 1%/0.1%/0.01% of each stream's values (mean over the 8 streams: local and "
                 "regional x C1H C1U C2H C2U); valid = winter share of all values"]
        lines += [text_line_statistics(k, v) for k, v in results.items()]
        with open(os.path.join(a.out, "seasonal_stat_diag.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        log("done statistics")
        return
    results, meta = {}, {}
    for region in a.regions.split(","):
        r, m = run_region(a.t018, region, lags, log)
        results.update(r)
        meta[region] = m
    with open(os.path.join(a.out, "seasonal_diag.json"), "w", encoding="utf-8") as f:
        json.dump({"rules": se.RULES, "winter_months": WINTER, "tail": TAIL, "regions": meta,
                   "results": results}, f, indent=1)
    lines = ["winter ratio rsd(Nov-Mar)/rsd(Apr-Oct): median [q25,q75] over centre sites; split = split-half "
             "corr of month profiles; tail = share of |z|>%g in Nov-Mar / share of valid values in Nov-Mar" % TAIL]
    lines += [text_line(k, v) for k, v in results.items()]
    with open(os.path.join(a.out, "seasonal_diag.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("done")


if __name__ == "__main__":
    main()
