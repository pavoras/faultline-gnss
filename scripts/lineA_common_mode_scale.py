#!/usr/bin/env python
"""Distance scale of the common mode of R and the ring settings of pass B.

Implements the rule of docs/lineA_design.md, section 2.2 (working form), on a
station-stage output (dates before 2019-01-01 only).

Input: a directory <run> written by scripts/lineA_station_stage.py with
`station_stage.json`, `stations.csv` and, per lag, `lag<tau>/grid.npy` and
`R_<c>.npy` (c = E, N, U).

For every lag, the site-level R is built as the network stage builds its input
of pass B (stations closer than 2 km form a site, median of the valid values).
Pairs of sites are binned by distance; per bin up to 2,000 pairs are drawn
at random; a pair counts when it has at least `min_common` common grid times,
min_common = max(40, ceil(730 / grid spacing in days)) (so that the common
times can cover two years). The correlation of a pair is the Pearson
correlation of R over its common times; for the horizontal group (H) it is
the mean of the east and the north correlations, for the vertical group (U)
the up correlation. The rule (`decide_ring`) turns the median correlation per
bin into the ring settings.

Output directory (default <run>/cm_scale)
  cm_scale.csv      lag, group, bin_lo_km, bin_hi_km, n_pairs_total, n_pairs,
                    median, q25, q75
  ring_config.json  for `--ring-config` of scripts/lineA_network_stage.py
  cm_scale.json     settings, seed, input, station-stage version, and per lag
                    and group the decision with its flags
  cm_scale.png      median correlation against distance, H and U

Example
  py scripts/lineA_common_mode_scale.py --run D:\\Faultline\\tmp\\lineA_smoke\\d2
"""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import network_stage as ns  # noqa: E402
from faultline.lock import LOCK_MJD  # noqa: E402

VERSION = "lineA-cm-scale-0.1"
BINS_KM = (0, 25, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1250, 1500, 1750,
           2000, 2500, 3000, 4000, 5000)
MAX_PAIRS_PER_BIN = 2000
LEVEL = 0.3                  # median correlation below which the common mode is taken as not shared
INNER_KM = 400.0
FLOOR_KM = 800.0             # smallest outer radius
CAP_KM = 3000.0              # outer radius when the correlation never falls below the level
MIN_PAIRS_DECIDING = 200     # a deciding bin with fewer pairs is flagged
MIN_SITES = 8
MIN_COMMON_TIMES = 40
MIN_COMMON_DAYS = 730
GROUP_COMPONENTS = {"H": ("E", "N"), "U": ("U",)}


def min_common(step_days):
    """Least number of common grid times of a pair at a grid spacing (days)."""
    return max(MIN_COMMON_TIMES, int(math.ceil(MIN_COMMON_DAYS / float(step_days))))


def decide_ring(edges_km, median, n_pairs, level=LEVEL, inner_km=INNER_KM, floor_km=FLOOR_KM,
                cap_km=CAP_KM, min_pairs=MIN_PAIRS_DECIDING):
    """The rule of design 2.2 on one correlation curve.

    edges_km : bin edges (len = number of bins + 1); median, n_pairs : per bin
        (n_pairs = pairs with enough common times; NaN median or 0 pairs = empty bin)

    The bin that starts at `inner_km` ("at 400 km") decides whether pass B
    exists: no pairs there, or a median below `level`, disables it. Otherwise
    the outer radius is the lower edge of the first later bin with a median
    below `level`, at least `floor_km`; if there is none below `cap_km` it is
    `cap_km`. Empty bins after the inner bin are skipped (flagged).

    Returns {"enabled", "outer_km" (None if disabled), "reason", "flags",
    "deciding_bin_km" ([lo, hi] or None), "deciding_n_pairs"}.
    """
    edges = np.asarray(edges_km, dtype=np.float64)
    med = np.asarray(median, dtype=np.float64)
    npairs = np.asarray(n_pairs)
    if len(med) != len(edges) - 1 or len(npairs) != len(med):
        raise ValueError("edges, median and n_pairs do not fit")
    hit = np.flatnonzero(np.isclose(edges[:-1], inner_km))
    if len(hit) != 1:
        raise ValueError("no bin starts at the inner radius %g km" % inner_km)
    b0 = int(hit[0])

    def empty(b):
        return npairs[b] <= 0 or not np.isfinite(med[b])

    def bin_km(b):
        return [float(edges[b]), float(edges[b + 1])]

    flags = []
    if empty(b0):
        return {"enabled": False, "outer_km": None, "reason": "no pairs in the bin at %g km" % inner_km,
                "flags": ["no_pairs_at_inner_bin"], "deciding_bin_km": bin_km(b0), "deciding_n_pairs": 0}
    if npairs[b0] < min_pairs:
        flags.append("deciding_bin_few_pairs")
    if med[b0] < level:
        return {"enabled": False, "outer_km": None,
                "reason": "median below %g in the bin at %g km" % (level, inner_km),
                "flags": flags, "deciding_bin_km": bin_km(b0), "deciding_n_pairs": int(npairs[b0])}
    skipped = []
    for b in range(b0 + 1, len(med)):
        if edges[b] >= cap_km:
            break
        if empty(b):
            skipped.append(float(edges[b]))
            continue
        if med[b] < level:
            if npairs[b] < min_pairs:
                flags.append("deciding_bin_few_pairs")
            if skipped:
                flags.append("empty_bins_skipped")
            outer = max(float(edges[b]), float(floor_km))
            if outer > edges[b]:
                flags.append("raised_to_floor")
            return {"enabled": True, "outer_km": outer, "reason": "first bin below %g starts at %g km" % (level, edges[b]),
                    "flags": sorted(set(flags)), "deciding_bin_km": bin_km(b), "deciding_n_pairs": int(npairs[b])}
    # never below the level: every bin up to the cap took part in the decision
    last = [b for b in range(b0 + 1, len(med)) if edges[b] < cap_km]
    if any(0 < npairs[b] < min_pairs for b in last):
        flags.append("deciding_bin_few_pairs")
    if skipped:
        flags.append("empty_bins_skipped")
    flags.append("never_below_level")
    return {"enabled": True, "outer_km": float(cap_km), "reason": "median stays at or above %g up to %g km" % (level, cap_km),
            "flags": sorted(set(flags)), "deciding_bin_km": None, "deciding_n_pairs": None}


def build_ring_config(decisions, inner_km=INNER_KM, min_sites=MIN_SITES):
    """Ring configuration in the format of `--ring-config` of the network stage.

    decisions : {lag: {"H": decision, "U": decision}} (results of `decide_ring`)
    """
    lags = {}
    for lag in sorted(decisions):
        entry = {}
        for g in ("H", "U"):
            d = decisions[lag][g]
            entry[g] = {"enabled": True, "outer_km": float(d["outer_km"])} if d["enabled"] else {"enabled": False}
        lags[str(int(lag))] = entry
    return {"default": {"inner_km": float(inner_km), "outer_km": 1500.0, "min_sites": int(min_sites)}, "lags": lags}


def check_station_stage(run):
    """Read station_stage.json; refuse a run that is not complete before the data lock."""
    path = os.path.join(run, "station_stage.json")
    if not os.path.isfile(path):
        raise RuntimeError("no station_stage.json in %s: cannot check the end date" % run)
    with open(path, "rb") as f:
        raw = f.read()
    info = json.loads(raw.decode("utf-8"))
    end = info.get("end_mjd")
    if end is None:
        raise RuntimeError("station_stage.json has no end_mjd: cannot check the end date")
    if int(end) > LOCK_MJD:
        raise RuntimeError("station-stage run ends after 2019-01-01 (end_mjd %s > %d); refusing to run" % (end, LOCK_MJD))
    return info, hashlib.sha256(raw).hexdigest()


def read_stations(run):
    lat, lon = [], []
    with open(os.path.join(run, "stations.csv"), newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if int(row["row"]) != i:
                raise ValueError("stations.csv: rows are not in order")
            lat.append(float(row["lat"]))
            lon.append(float(row["lon"]))
    return np.array(lat), np.array(lon)


def find_lags(run):
    lags = []
    for name in os.listdir(run):
        if name.startswith("lag") and name[3:].isdigit() and os.path.isfile(os.path.join(run, name, "grid.npy")):
            lags.append(int(name[3:]))
    return sorted(lags)


def site_fields(run_lag, sites, tmp_dir, chunk=None):
    """Site-level R of the three components as memory maps in `tmp_dir` (float32, sites x times)."""
    os.makedirs(tmp_dir, exist_ok=True)
    r_in = [np.load(os.path.join(run_lag, "R_%s.npy" % c), mmap_mode="r") for c in ns.COMPONENTS]
    n_st, n_t = r_in[0].shape
    if n_st != len(sites.site_of_station):
        raise ValueError("R arrays do not fit stations.csv")
    chunk = ns.default_chunk(max(n_st, 1)) if chunk is None else chunk
    out = [open_memmap(os.path.join(tmp_dir, "site_R_%s.npy" % c), mode="w+", dtype=np.float32,
                       shape=(sites.n_sites, n_t)) for c in ns.COMPONENTS]
    for t0 in range(0, n_t, chunk):
        t1 = min(t0 + chunk, n_t)
        for c in range(3):
            out[c][:, t0:t1] = sites.reduce(np.array(r_in[c][:, t0:t1], dtype=np.float32))
    for a in out:
        a.flush()
    return out


def measure_lag(run, lag, sites, tmp_root, seed, bins=BINS_KM, max_pairs=MAX_PAIRS_PER_BIN, chunk=None):
    """Correlation curves of one lag: returns (info, {"H": curve, "U": curve})."""
    run_lag = os.path.join(run, "lag%d" % lag)
    grid = np.load(os.path.join(run_lag, "grid.npy")).astype(np.int64)
    if len(grid) and grid.max() >= LOCK_MJD:
        raise RuntimeError("lag %d: grid reaches the data lock (2019-01-01); refusing to run" % lag)
    step = int(np.median(np.diff(grid))) if len(grid) > 1 else max(1, lag // 4)
    mc = min_common(step)
    tmp = os.path.join(tmp_root, "lag%d" % lag)
    fields = site_fields(run_lag, sites, tmp, chunk)
    curves = {}
    try:
        for g, comps in GROUP_COMPONENTS.items():
            curves[g] = ns.pair_correlation_by_distance(
                [fields[ns.COMPONENTS.index(c)] for c in comps], sites.xyz, bins,
                max_pairs_per_bin=max_pairs, min_common=mc, seed=seed)
    finally:
        del fields
        shutil.rmtree(tmp, ignore_errors=True)
    return {"n_times": int(len(grid)), "step_days": step, "min_common": mc}, curves


def write_csv(path, curves):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lag", "group", "bin_lo_km", "bin_hi_km", "n_pairs_total", "n_pairs", "median", "q25", "q75"])
        for lag in sorted(curves):
            for g in ("H", "U"):
                c = curves[lag][g]
                e = c["edges_km"]
                for b in range(len(e) - 1):
                    def num(x):
                        return "" if not np.isfinite(x) else "%.5f" % x
                    w.writerow([lag, g, "%g" % e[b], "%g" % e[b + 1], int(c["n_pairs_total"][b]), int(c["n_pairs"][b]),
                                num(c["median"][b]), num(c["q25"][b]), num(c["q75"][b])])


def write_figure(path, curves, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lags = sorted(curves)
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (g, name) in zip(axes, (("H", "horizontal (east, north)"), ("U", "vertical"))):
        for k, lag in enumerate(lags):
            c = curves[lag][g]
            e = c["edges_km"]
            x = 0.5 * (e[:-1] + e[1:])
            x[0] = 0.5 * e[1]                       # first bin starts at 0: plot at its middle on a log axis
            ok = np.isfinite(c["median"])
            ax.plot(x[ok], c["median"][ok], "o-", ms=3, lw=1.2, color=cmap(k / max(len(lags) - 1, 1)),
                    label="lag %d" % lag)
        ax.axhline(LEVEL, color="k", ls="--", lw=0.8)
        ax.axvline(INNER_KM, color="grey", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("distance between sites (km)")
        ax.set_title(name)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("median correlation of R between pairs")
    axes[0].text(0.02, LEVEL + 0.01, "0.3", transform=axes[0].get_yaxis_transform(), fontsize=8)
    axes[1].legend(fontsize=7, ncol=2, loc="upper right")
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def run_scale(run, out=None, lags=None, seed=1, max_pairs=MAX_PAIRS_PER_BIN, chunk=None, figure=True):
    """The whole procedure; returns the content of cm_scale.json."""
    t_start = time.perf_counter()
    run = os.path.abspath(run)
    out = os.path.abspath(out) if out else os.path.join(run, "cm_scale")
    info, sha = check_station_stage(run)
    found = find_lags(run)
    if lags is not None:
        missing = sorted(set(lags) - set(found))
        if missing:
            raise ValueError("lags not found in the run: %s" % missing)
        found = sorted(lags)
    if not found:
        raise ValueError("no lag directories found in %s" % run)
    lat, lon = read_stations(run)
    sites = ns.Sites(lat, lon)
    os.makedirs(out, exist_ok=True)
    tmp_root = os.path.join(out, "tmp")
    curves, decisions, lag_info = {}, {}, {}
    for lag in found:
        t0 = time.perf_counter()
        li, curves[lag] = measure_lag(run, lag, sites, tmp_root, seed, BINS_KM, max_pairs, chunk)
        decisions[lag] = {g: decide_ring(curves[lag][g]["edges_km"], curves[lag][g]["median"], curves[lag][g]["n_pairs"])
                          for g in GROUP_COMPONENTS}
        li["seconds"] = round(time.perf_counter() - t0, 2)
        li["decisions"] = decisions[lag]
        lag_info[str(lag)] = li
        print("lag %d: %s (%.1f s)" % (lag, {g: (d["outer_km"] if d["enabled"] else "off") for g, d in decisions[lag].items()},
                                       li["seconds"]), flush=True)
    shutil.rmtree(tmp_root, ignore_errors=True)
    write_csv(os.path.join(out, "cm_scale.csv"), curves)
    ring = build_ring_config(decisions)
    write_json(os.path.join(out, "ring_config.json"), ring)
    if figure:
        write_figure(os.path.join(out, "cm_scale.png"), curves, "common-mode scale, %s" % os.path.basename(run))
    summary = {
        "script_version": VERSION, "input": run, "output": out, "seed": seed,
        "station_stage_version": info.get("stage_version"), "station_stage_end_mjd": info.get("end_mjd"),
        "station_stage_json_sha256": sha,
        "n_stations": int(len(lat)), "n_sites": int(sites.n_sites),
        "settings": {"bins_km": list(BINS_KM), "max_pairs_per_bin": max_pairs, "level": LEVEL, "inner_km": INNER_KM,
                     "floor_km": FLOOR_KM, "cap_km": CAP_KM, "min_pairs_deciding": MIN_PAIRS_DECIDING,
                     "min_sites": MIN_SITES, "min_common_times": MIN_COMMON_TIMES, "min_common_days": MIN_COMMON_DAYS,
                     "horizontal": "mean of the east and north correlations of a pair"},
        "lags": lag_info, "seconds_total": round(time.perf_counter() - t_start, 2),
    }
    write_json(os.path.join(out, "cm_scale.json"), summary)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="station-stage output directory")
    ap.add_argument("--out", default=None, help="output directory (default <run>/cm_scale)")
    ap.add_argument("--lags", default=None, help="comma-separated lags (default: all found)")
    ap.add_argument("--seed", type=int, default=1, help="seed of the random draw of pairs")
    ap.add_argument("--max-pairs", type=int, default=MAX_PAIRS_PER_BIN, help="pairs drawn per distance bin")
    ap.add_argument("--chunk", type=int, default=None, help="grid times per chunk when building site fields")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args(argv)
    lags = [int(x) for x in args.lags.split(",")] if args.lags else None
    try:
        return run_scale(args.run, args.out, lags, args.seed, args.max_pairs, args.chunk, not args.no_figure)
    except (RuntimeError, ValueError) as e:
        ap.error(str(e))


if __name__ == "__main__":
    main()
