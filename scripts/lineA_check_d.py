#!/usr/bin/env python
"""Check (d) of decision D019 on the tuning data (dates before 2018-01-01).

Check (d) asks whether the first-form copies of the reference (N2, form
"unit", gap model on all sites within 300 km, at most 60 members; decisions
D013, D020) describe the real field of the calibrated tier (pooled normal
scores, decision D019) in two respects:

  bulk   the distribution of every statistic of the tier (C1H, C1U, C2H, C2U,
         local and regional neighbourhoods, detection value = the smaller of
         the whole-neighbourhood value and the leave-one-out minimum) up to
         its 99th percentile;
  E      the shared-volatility diagnostic E = mean over neighbour pairs of
         corr(u_i^2, u_j^2) - corr(u_i, u_j)^2 on the normal scores u
         (faultline.scores.shared_volatility). Under a Gaussian copula (which
         is what the copies are) E is zero up to sampling error; a scale
         shared by neighbouring sites at the same times makes it positive.

Data and the locked dates. The input is a station-stage output made with
`scripts/lineA_station_stage.py --end 2018-01-01` (the station data are read
only through `faultline.lock.load_station_prelock`, which with this end
returns no day from 2018-01-01 on; rate, seasonal terms and scales are then
estimated from days before 2018 only). This script refuses a run whose
`station_stage.json` has a later end, or whose grids reach 2018-01-01. No
earthquake list and no step list is read.

Sites. The sites are those of the network stage (stations closer than 2 km
merged). A site is dense when its gap-model member list (all sites within
300 km, at most 60 members, the site included; `reference.gap_members`,
mode "radius") is full (decision D021, point 3). Regions are the connected
groups of dense sites when dense sites closer than `--link-km` (300 km) are
joined; a region with fewer than `--min-region-sites` (100) dense sites is
not judged (its sites stay tier 2). Bulk and E are taken over the dense sites
of a region only: the neighbourhoods centred on them, and the pairs (dense
site, one of its regional neighbours). The copies are made from the whole
field, as in the network stage.

Field and copies, per lag and pass. The network stage builds the site fields
of pass A and B and their pooled normal scores (`lineA_network_stage.
build_fields`, `--score pooled`). `--copies` N2 copies of the scored field are
made exactly as the network stage makes them (seeds [seed, 2, copy, lag]),
and are scored again.

Measures
  bulk   the statistic values at the dense sites of a region at evenly spaced
         grid times (all grid times when there are at most `BULK_CELLS`
         cells). For every stream and percentile q in PERCENTILES: x_q, the
         field's q-th percentile; p_f, the field's share of values above x_q;
         p_k, the share of copy k's values above x_q (the same cells, the
         copies keep the gaps). ratio = mean_k(p_k) / p_f (copies over field:
         below 1 the copies have too few large values), se = sd_k(p_k) / p_f
         x sqrt(1 + 1 / K) (scatter of one more member of the ensemble,
         which the field is under the null).
  E      the kept grid times are cut into consecutive windows of about
         `WINDOW_DAYS` (at least `WINDOW_MIN_TIMES` grid times; np.array_split).
         In every window and component, e_ij of every pair with at least 30
         common values (`shared_volatility`); E_w = mean of e_ij over the
         pairs of the region and component class (H: E and N together; U).
         A window counts when it has at least `MIN_WINDOW_PAIRS` pairs. The
         judged value is the median of E_w over the counted windows (robust
         to a single window with a large coherent event; slow changes of the
         noise level over the years mostly fall between windows). Also
         reported: the mean over windows and E over the whole period. The
         same for every copy; dE = E(field) - mean_k E(copy k), se = sd_k
         E(copy k) x sqrt(1 + 1 / K).

Rule (ledger T014; the numbers are module constants):
  per pass, lag, judged region and component class (H: C1H, C2H and E of E
  and N; U: C1U, C2U and E of U):
  bulk, every stream of the class (local, regional; C1, C2) and q in 50, 90,
       99:  fail if ratio + 2 se < BULK_LOW (0.9);
       q = 99 also: fail if ratio - 2 se > BULK_HIGH (2.13);
                    undetermined if se > BULK_SE_MAX (0.15) or fewer than
                    MIN_TAIL_CELLS (100) field values above x_99;
  E:   fail if dE > E_LIMIT (0.015); undetermined if dE + 2 se > E_UPPER
       (0.03) or fewer than MIN_WINDOWS (3) counted windows.
  The class passes when nothing fails and nothing is undetermined; otherwise
  that pass, lag, region and class stay tier 2.

Subcommands
  stations   tuning stations: first day with data before 2018-01-01 (column
             `pre_first` of the station quality table; no other column is
             used); writes a list for the station stage
  geometry   sites, dense sites and regions from coordinates only
  run        fields, copies and measures (phase 2; reads the scored field)
  judge      the rule above, on the measures written by `run`
  e-limit    the reasoning behind E_LIMIT: Monte Carlo of a Gaussian field
             with a scale shared by a whole neighbourhood (two values,
             1 - c and 1 + c, equally likely, white in time), margins made
             Gaussian as the pooled scores make them; E of a pair and the
             ratio of exceedances, Gaussian copies with the same correlation
             over the field, of the coherent mean (S^2 / n) at the 99th to
             99.999th percentiles

Usage
  py scripts/lineA_check_d.py stations --out D:/Faultline/runs/T014_check_d/stations.txt
  py scripts/lineA_station_stage.py --kernel d2 --end 2018-01-01 --stations <that file> --out D:/Faultline/derived/lineA_pre2018
  py scripts/lineA_check_d.py geometry --run D:/Faultline/derived/lineA_pre2018/d2 --out D:/Faultline/runs/T014_check_d
  py scripts/lineA_check_d.py run --run D:/Faultline/derived/lineA_pre2018/d2 --out D:/Faultline/runs/T014_check_d
  py scripts/lineA_check_d.py judge --out D:/Faultline/runs/T014_check_d
"""
import argparse
import csv
import datetime as dt
import json
import math
import multiprocessing
import os
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from faultline import network_stage as ns  # noqa: E402
from faultline import reference as ref  # noqa: E402
from faultline import scores as sc  # noqa: E402
from faultline.io_ngl import date_to_mjd  # noqa: E402
from faultline.lock import LOCK_MJD, LockViolation  # noqa: E402
import lineA_network_stage as net  # noqa: E402

VERSION = "lineA-check-d-0.1"
CUTOFF_MJD = 58119                     # 2018-01-01: nothing on or after this day
assert date_to_mjd(dt.date(2018, 1, 1)) == CUTOFF_MJD and CUTOFF_MJD < LOCK_MJD
QUALITY_DEFAULT = r"D:\Faultline\derived\station_quality.csv"
RING_DEFAULT = os.path.join(ROOT, "experiments", "T004_cm_scale", "ring_config.json")
LAGS_DEFAULT = (3, 7, 14, 30, 60, 120)
SCORE = "pooled"                       # the chosen variant (D019, D020 point 4, D021 point 2)
GAP_MODE = "radius"                    # D020
PERCENTILES = (50.0, 90.0, 99.0)
BULK_CELLS = 20_000_000                # dense-site cells per field for the bulk values
REGION_LINK_KM = 300.0
MIN_REGION_SITES = 100
WINDOW_DAYS = 730
WINDOW_MIN_TIMES = 60
MIN_COMMON = sc.SCORE_MIN_VALUES       # common values of a pair in a window
MIN_WINDOW_PAIRS = 50
MIN_WINDOWS = 3
CLASSES = {"H": (0, 1), "U": (2,)}
# rule (T014)
BULK_LOW = 0.9
BULK_HIGH = 2.13
BULK_SE_MAX = 0.15
MIN_TAIL_CELLS = 100
E_LIMIT = 0.015
E_UPPER = 0.03
N_SE = 2.0


# ---------------------------------------------------------------------------
# locked dates
# ---------------------------------------------------------------------------

def check_run(run, lags, cutoff_mjd=CUTOFF_MJD):
    """Refuse a station-stage output that may hold days from `cutoff_mjd` on.

    The run must state an end (exclusive) at or before the cut-off in
    station_stage.json, and no grid time of the lags may reach it."""
    path = os.path.join(run, "station_stage.json")
    if not os.path.isfile(path):
        raise LockViolation("%s: no station_stage.json, the date limit of the run is unknown" % run)
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    end = meta.get("end_mjd")
    if end is None or int(end) > cutoff_mjd:
        raise LockViolation("run ends at MJD %s; check (d) needs a run made with --end 2018-01-01 or earlier"
                            % end)
    for lag in lags:
        grid = np.load(os.path.join(run, "lag%d" % lag, "grid.npy"))
        if len(grid) and int(grid.max()) >= cutoff_mjd:
            raise LockViolation("lag %d: grid time on or after 2018-01-01" % lag)
    return int(end)


def tuning_stations(quality_csv, cutoff=dt.date(2018, 1, 1)):
    """Stations whose first day with data (before 2019, column `pre_first`) is before the cut-off."""
    names = []
    with open(quality_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            first = row.get("pre_first") or ""
            if first and dt.date.fromisoformat(first) < cutoff:
                names.append(row["station"])
    return names


# ---------------------------------------------------------------------------
# geometry: dense sites and regions
# ---------------------------------------------------------------------------

def dense_sites(xyz, regional_members):
    """True where the gap-model member list (mode "radius") is full (D021, point 3)."""
    gm = ref.gap_members(xyz, regional_members, GAP_MODE)
    return (gm >= 0).sum(axis=1) == ref.GAP_MAX_MEMBERS


def regions_of(xyz, dense, link_km=REGION_LINK_KM, min_sites=MIN_REGION_SITES):
    """Connected groups of dense sites (single linkage, strictly closer than link_km).

    Returns (label int64 (n_sites,), -1 for sites that are not dense or lie in
    a group with fewer than min_sites dense sites; judged groups are numbered
    0, 1, ... by decreasing size), and the sizes of all groups (judged first)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    idx = np.flatnonzero(dense)
    label = np.full(len(xyz), -1, dtype=np.int64)
    if len(idx) == 0:
        return label, []
    r = float(ns.chord_of_km(link_km))
    pairs = cKDTree(xyz[idx]).query_pairs(r, output_type="ndarray")
    if len(pairs):
        d = np.linalg.norm(xyz[idx[pairs[:, 0]]] - xyz[idx[pairs[:, 1]]], axis=1)
        pairs = pairs[d < r]
    g = sparse.coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])), shape=(len(idx),) * 2)
    _, lab = csgraph.connected_components(g, directed=False)
    sizes = np.bincount(lab)
    order = np.lexsort((np.arange(len(sizes)), -sizes))
    new = np.full(len(sizes), -1, dtype=np.int64)
    k = 0
    for old in order:
        if sizes[old] >= min_sites:
            new[old] = k
            k += 1
    label[idx] = new[lab]
    return label, [int(sizes[o]) for o in order]


def geometry_summary(lat, lon, xyz, label, sizes, dense):
    regions = []
    for k in range(int(label.max()) + 1 if (label >= 0).any() else 0):
        s = label == k
        regions.append({"region": k, "dense_sites": int(s.sum()),
                        "lat_range": [round(float(lat[s].min()), 2), round(float(lat[s].max()), 2)],
                        "lon_range": [round(float(lon[s].min()), 2), round(float(lon[s].max()), 2)],
                        "centre": [round(float(np.median(lat[s])), 2), round(float(np.median(lon[s])), 2)]})
    return {"n_sites": int(len(xyz)), "dense_sites": int(dense.sum()),
            "dense_sites_judged": int((label >= 0).sum()),
            "groups": len(sizes), "groups_judged": len(regions),
            "dense_sites_in_small_groups": int(dense.sum() - (label >= 0).sum()),
            "regions": regions}


class Geometry:
    """Sites, neighbourhoods, dense sites and regions; the rows and pairs the measures use."""

    def __init__(self, xyz, members, link_km=REGION_LINK_KM, min_sites=MIN_REGION_SITES):
        self.members = members                                # name -> (n_sites, K)
        self.dense = dense_sites(xyz, members["regional"])
        self.label, self.sizes = regions_of(xyz, self.dense, link_km, min_sites)
        self.n_regions = int(self.label.max()) + 1 if (self.label >= 0).any() else 0
        self.rows = np.flatnonzero(self.label >= 0)           # judged dense sites
        self.row_region = self.label[self.rows]
        p = sc.neighbour_pairs(members["regional"][self.rows])
        self.pairs = np.column_stack([self.rows[p[:, 0]], p[:, 1]])     # (dense site, regional neighbour)
        self.pair_region = self.label[self.pairs[:, 0]]
        self.pair_sites = np.unique(self.pairs.ravel()) if len(self.pairs) else np.zeros(0, dtype=np.int64)


# ---------------------------------------------------------------------------
# measures
# ---------------------------------------------------------------------------

def neighbourhood_values(arrays, members, rows, cols, chunk=64):
    """Detection values of the four statistics for the neighbourhoods centred on `rows`,
    at grid times `cols`: dict statistic -> float32 (len(rows), len(cols)), NaN where
    fewer than 3 sites are valid. Equal to `network_stage.coherence_dense` on those cells."""
    mem = np.asarray(members)[rows]
    mv = mem >= 0
    memc = np.where(mv, mem, 0)
    m, k = mem.shape
    out = {s: np.full((m, len(cols)), np.nan, dtype=np.float32) for s in ns.STATISTICS}
    for c0 in range(0, len(cols), chunk):
        cc = np.asarray(cols[c0:c0 + chunk])
        e, n, u = (np.asarray(a[:, cc], dtype=np.float64) for a in arrays)

        def gather(a):
            return a[memc].transpose(0, 2, 1).reshape(m * len(cc), k)

        mvt = np.repeat(mv, len(cc), axis=0)
        ge, gn, gu = gather(e), gather(n), gather(u)
        vh = mvt & np.isfinite(ge) & np.isfinite(gn)
        vu = mvt & np.isfinite(gu)
        ge, gn, gu = np.where(vh, ge, 0.0), np.where(vh, gn, 0.0), np.where(vu, gu, 0.0)
        res = {"C1H": ns._c1(vh, [ge, gn]), "C2H": ns._c2(vh, ge * ge + gn * gn, 2),
               "C1U": ns._c1(vu, [gu]), "C2U": ns._c2(vu, gu * gu, 1)}
        for s, (loo, full, _) in res.items():
            out[s][:, c0:c0 + len(cc)] = np.minimum(loo, full).reshape(m, len(cc))
    return out


def bulk_columns(n_rows, n_times, max_cells=BULK_CELLS):
    """Evenly spaced grid times (all of them when n_rows x n_times <= max_cells)."""
    n_cols = int(min(n_times, max(200, max_cells // max(n_rows, 1))))
    return np.unique(np.linspace(0, n_times - 1, n_cols).astype(np.int64))


def bulk_values(arrays, geo, cols):
    """kind -> statistic -> float32 (len(geo.rows), len(cols))."""
    return {kind: neighbourhood_values(arrays, geo.members[kind], geo.rows, cols) for kind in ns.NEIGHBOURHOODS}


def field_levels(values, row_region, n_regions, percentiles=PERCENTILES):
    """The field's percentiles and shares above them: region -> stream -> list of
    (x_q, p_f, n_valid, n_above)."""
    out = {}
    for r in range(n_regions):
        sel = row_region == r
        out[r] = {}
        for kind, stats in values.items():
            for s, v in stats.items():
                x = v[sel]
                x = x[np.isfinite(x)].astype(np.float64)
                if len(x) == 0:
                    continue
                rows = []
                for q in percentiles:
                    xq = float(np.percentile(x, q))
                    above = int((x > xq).sum())
                    rows.append((xq, above / len(x), int(len(x)), above))
                out[r]["%s_%s" % (kind, s)] = rows
    return out


def copy_shares(values, row_region, levels):
    """Share of a copy's values above the field's levels: region -> stream -> list of shares."""
    out = {}
    for r, streams in levels.items():
        sel = row_region == int(r)
        out[r] = {}
        for stream, rows in streams.items():
            kind, s = stream.split("_", 1)
            x = values[kind][s][sel]
            x = x[np.isfinite(x)]
            out[r][stream] = [float((x > row[0]).sum() / len(x)) if len(x) else float("nan") for row in rows]
    return out


def windows(n_times, step_days, window_days=WINDOW_DAYS, min_times=WINDOW_MIN_TIMES):
    """Consecutive windows of the grid times: list of (t0, t1)."""
    width = max(int(min_times), int(math.ceil(window_days / max(int(step_days), 1))))
    n_w = max(1, n_times // width)
    parts = np.array_split(np.arange(n_times), n_w)
    return [(int(p[0]), int(p[-1]) + 1) for p in parts if len(p)]


def e_measures(arrays, geo, wins, batch=1024):
    """E per region and class: dict with `windows` (region -> class -> list of [E_w, pairs]
    per window, E_w None where no pair counts) and `whole` (region -> class -> [E, pairs])."""
    sub = geo.pair_sites
    pos = np.full(int(max(sub.max() + 1 if len(sub) else 0, 1)), -1, dtype=np.int64)
    pos[sub] = np.arange(len(sub))
    pairs = pos[geo.pairs] if len(geo.pairs) else np.zeros((0, 2), dtype=np.int64)
    spans = list(wins) + [(wins[0][0], wins[-1][1])] if wins else []
    sums = np.zeros((len(spans), geo.n_regions, 2))
    counts = np.zeros((len(spans), geo.n_regions, 2), dtype=np.int64)
    for c in range(3):
        cls = 0 if c < 2 else 1
        u = np.asarray(arrays[c][sub], dtype=np.float32) if len(sub) else np.zeros((0, 0), np.float32)
        for w, (t0, t1) in enumerate(spans):
            res = sc.shared_volatility(u[:, t0:t1], pairs, min_common=MIN_COMMON, batch=batch)
            e = res["e"]
            ok = np.isfinite(e)
            sums[w, :, cls] += np.bincount(geo.pair_region[ok], weights=e[ok], minlength=geo.n_regions)
            counts[w, :, cls] += np.bincount(geo.pair_region[ok], minlength=geo.n_regions)
        del u
    out = {"windows": {}, "whole": {}}
    for r in range(geo.n_regions):
        out["windows"][r], out["whole"][r] = {}, {}
        for ci, name in enumerate(CLASSES):
            per = []
            for w in range(len(wins)):
                n = int(counts[w, r, ci])
                per.append([float(sums[w, r, ci] / n) if n else None, n])
            out["windows"][r][name] = per
            n = int(counts[-1, r, ci])
            out["whole"][r][name] = [float(sums[-1, r, ci] / n) if n else None, n]
    return out


def e_summary(per_window, min_pairs=MIN_WINDOW_PAIRS):
    """Median and mean of E_w over the windows with at least min_pairs pairs; and their number."""
    v = [e for e, n in per_window if e is not None and n >= min_pairs]
    if not v:
        return None, None, 0
    return float(np.median(v)), float(np.mean(v)), len(v)


def measures(arrays, geo, cols, wins, levels=None):
    """Bulk and E of one field (the real one when levels is None, else a copy)."""
    vals = bulk_values(arrays, geo, cols)
    out = {"e": e_measures(arrays, geo, wins)}
    if levels is None:
        out["levels"] = field_levels(vals, geo.row_region, geo.n_regions)
    else:
        out["shares"] = copy_shares(vals, geo.row_region, levels)
    return out


# ---------------------------------------------------------------------------
# copies (as `lineA_network_stage.run_copy` makes the N2 copies)
# ---------------------------------------------------------------------------

_W = {}


def _init_worker(run, net_out, settings, geo_state):
    _W["ctx"] = net.Context(run, net_out, settings)
    _W["geo"] = geo_state


def make_copy(ctx, lag, pas, copy):
    """N2 copy `copy` of the scored field of a lag and pass, scored again.
    Returns (three arrays, temporary paths to remove)."""
    s = ctx.settings
    field = ctx.field(lag, pas)
    shape = (field.n_sites, field.n_times)
    names = ["E", "N", "U", "work"]
    paths = []
    if shape[0] * shape[1] * 4 <= net.IN_MEMORY_BYTES:
        arrays = [np.empty(shape, dtype=np.float32) for _ in names]
    else:
        tmp = os.path.join(ctx.out, "tmp")
        os.makedirs(tmp, exist_ok=True)
        paths = [os.path.join(tmp, "checkd_%d_%s.npy" % (os.getpid(), c)) for c in names]
        arrays = [open_memmap(p, mode="w+", dtype=np.float32, shape=shape) for p in paths]
    out = arrays[:3]
    ref.n2_copy(field.arrays, ctx.gap_model(lag, pas), [s["seed"], ref.N2_KIND, copy, lag], out, s["n2_rounds"],
                s["n2_rescale"], scratch=arrays[3], move_seed=[s["seed"], ref.MOVE_KIND, ref.N2_KIND, copy, lag])
    sc.normal_scores(out, s["score"], out=out)
    del arrays[3]
    return out, paths


def _remove(paths):
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass


def _copy_task(task):
    lag, pas, copy, cols, wins, levels = task
    ctx, geo = _W["ctx"], _W["geo"]
    t0 = time.perf_counter()
    out, paths = make_copy(ctx, lag, pas, copy)
    try:
        res = measures(out, geo, cols, wins, levels)
    finally:
        del out
        _remove(paths)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return copy, res


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------

def bulk_row(level, shares):
    """ratio, se and counts of one stream, region and percentile."""
    xq, pf, n_valid, n_above = level
    sh = np.asarray(shares, dtype=np.float64)
    k = len(sh)
    if pf <= 0 or k < 2 or not np.isfinite(sh).all():
        return {"ratio": None, "se": None, "n_above": n_above, "n_valid": n_valid, "x": xq}
    ratio = float(sh.mean() / pf)
    se = float(sh.std(ddof=1) / pf * math.sqrt(1.0 + 1.0 / k))
    return {"ratio": ratio, "se": se, "n_above": n_above, "n_valid": n_valid, "x": xq}


def judge_bulk(row, q):
    """'fail', 'undetermined' or 'pass' for one bulk row (rule T014)."""
    if row["ratio"] is None:
        return "undetermined"
    if row["ratio"] + N_SE * row["se"] < BULK_LOW:
        return "fail"
    if q == 99.0:
        if row["ratio"] - N_SE * row["se"] > BULK_HIGH:
            return "fail"
        if row["se"] > BULK_SE_MAX or row["n_above"] < MIN_TAIL_CELLS:
            return "undetermined"
    return "pass"


def judge_e(field_median, n_windows, copy_medians):
    """dE, se and the verdict for one class (rule T014)."""
    c = np.asarray([x for x in copy_medians if x is not None], dtype=np.float64)
    if field_median is None or n_windows < MIN_WINDOWS or len(c) < 2 or len(c) < len(copy_medians):
        return {"dE": None, "se": None, "verdict": "undetermined"}
    de = float(field_median - c.mean())
    se = float(c.std(ddof=1) * math.sqrt(1.0 + 1.0 / len(c)))
    if de > E_LIMIT:
        verdict = "fail"
    elif de + N_SE * se > E_UPPER:
        verdict = "undetermined"
    else:
        verdict = "pass"
    return {"dE": de, "se": se, "verdict": verdict}


def judge_lag_pass(result):
    """Verdicts of one lag and pass from the stored measures (`run`)."""
    field, copies = result["field"], result["copies"]
    out = []
    for r_key in sorted(field["levels"], key=int):
        for cls in CLASSES:
            rows = []
            for stream, levels in sorted(field["levels"][r_key].items()):
                if not stream.endswith(cls):
                    continue
                for qi, q in enumerate(PERCENTILES):
                    row = bulk_row(levels[qi], [c["shares"][r_key][stream][qi] for c in copies])
                    row.update(stream=stream, percentile=q, verdict=judge_bulk(row, q))
                    rows.append(row)
            fmed, fmean, fn = e_summary(field["e"]["windows"][r_key][cls])
            cmeds = [e_summary(c["e"]["windows"][r_key][cls])[0] for c in copies]
            e = judge_e(fmed, fn, cmeds)
            e.update(field_median=fmed, field_mean=fmean, windows=fn, copy_medians=cmeds,
                     field_whole=field["e"]["whole"][r_key][cls][0],
                     copy_whole=[c["e"]["whole"][r_key][cls][0] for c in copies])
            verdicts = [x["verdict"] for x in rows] + [e["verdict"]]
            verdict = ("fail" if "fail" in verdicts else "undetermined" if "undetermined" in verdicts
                       else "pass" if rows else "undetermined")
            out.append({"region": int(r_key), "class": cls, "verdict": verdict,
                        "tier": 1 if verdict == "pass" else 2, "bulk": rows, "E": e})
    return out


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def write_json(path, obj):
    net.write_json(path, obj)


def cmd_stations(args):
    names = tuning_stations(args.quality)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# stations with data before 2018-01-01 (column pre_first of %s)\n" % os.path.basename(args.quality))
        for n in names:
            f.write(n + "\n")
    print("%d stations -> %s" % (len(names), args.out))


def geometry_from(args):
    if args.run:
        _, lat, lon = net.read_stations(args.run)
    else:
        keep = set(tuning_stations(args.quality))
        lat, lon = [], []
        with open(args.quality, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["station"] in keep:
                    lat.append(float(row["lat"]))
                    lon.append(float(row["lon"]))
        lat, lon = np.array(lat), np.array(lon)
    sites = ns.Sites(lat, lon)
    members = {name: ns.neighbourhood_members(sites.xyz, r, k) for name, (r, k) in ns.NEIGHBOURHOODS.items()}
    return sites, members


def cmd_geometry(args):
    sites, members = geometry_from(args)
    geo = Geometry(sites.xyz, members, args.link_km, args.min_region_sites)
    summary = geometry_summary(sites.lat, sites.lon, sites.xyz, geo.label, geo.sizes, geo.dense)
    summary.update(version=VERSION, source=args.run or args.quality, link_km=args.link_km,
                   min_region_sites=args.min_region_sites, pairs=int(len(geo.pairs)),
                   group_sizes=geo.sizes[:20])
    os.makedirs(args.out, exist_ok=True)
    write_json(os.path.join(args.out, "geometry.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "regions"}, indent=1))
    for r in summary["regions"]:
        print(r)


def cmd_run(args):
    run = os.path.abspath(args.run)
    lags = [int(x) for x in args.lags.split(",")]
    passes = [p for p in args.passes.split(",") if p]
    end = check_run(run, lags)
    net_out = os.path.join(os.path.abspath(args.out), "network")
    settings = {"seed": args.seed, "n1": 0, "n2": args.copies, "n1_shift": 0, "n2_rounds": ref.COMPLETION_ROUNDS,
                "n2_rescale": "unit", "n1_rescale": "unit", "chunk": None, "max_detections": 2_000_000,
                "thresholds": {k: [float(x) for x in v] for k, v in ns.DEFAULT_THRESHOLDS.items()},
                "score": SCORE, "gap_members": GAP_MODE}
    sites = net.build_geometry(run, net_out)
    ctx = net.Context(run, net_out, settings)
    geo = Geometry(sites.xyz, ctx.members, args.link_km, args.min_region_sites)
    summary = geometry_summary(sites.lat, sites.lon, sites.xyz, geo.label, geo.sizes, geo.dense)
    summary.update(version=VERSION, run=run, run_end_mjd=end, lags=lags, passes=passes, copies=args.copies,
                   seed=args.seed, link_km=args.link_km, min_region_sites=args.min_region_sites,
                   pairs=int(len(geo.pairs)), percentiles=list(PERCENTILES), score=SCORE, gap_members=GAP_MODE,
                   window_days=WINDOW_DAYS, window_min_times=WINDOW_MIN_TIMES, bulk_cells=BULK_CELLS)
    write_json(os.path.join(args.out, "geometry.json"), summary)
    ring_config = net.read_json(args.ring_config) if args.ring_config else None
    pool = None
    if args.processes > 1 and args.copies > 1:
        pool = multiprocessing.Pool(args.processes, initializer=_init_worker,
                                    initargs=(run, net_out, settings, geo))
    try:
        ring_cache = {}
        for lag in lags:
            t_lag = time.perf_counter()
            info = net.build_fields(ctx, sites, lag, passes, ring_config, ring_cache, False, None, args.threads)
            grid = ctx.grid(lag)
            step = int(grid[1] - grid[0]) if len(grid) > 1 else net.ns_grid_step(lag)
            cols = bulk_columns(len(geo.rows), len(grid))
            wins = windows(len(grid), step)
            for pas in passes:
                path = os.path.join(args.out, "lag%d_%s.json" % (lag, pas))
                if os.path.isfile(path) and not args.force:
                    continue
                t0 = time.perf_counter()
                field = measures(ctx.field(lag, pas).arrays, geo, cols, wins)
                field["seconds"] = round(time.perf_counter() - t0, 1)
                tasks = [(lag, pas, k, cols, wins, field["levels"]) for k in range(args.copies)]
                if pool is not None:
                    done = dict(pool.imap_unordered(_copy_task, tasks))
                else:
                    _W.update(ctx=ctx, geo=geo)
                    done = dict(_copy_task(t) for t in tasks)
                result = {"lag": lag, "pass": pas, "version": VERSION, "n_times": len(grid), "step_days": step,
                          "bulk_columns": int(len(cols)), "windows": wins,
                          "fields": {k: v for k, v in info.items() if k != "key"},
                          "field": field, "copies": [done[k] for k in range(args.copies)]}
                write_json(path, result)
                print("lag %d pass %s: %.0f s" % (lag, pas, time.perf_counter() - t0), flush=True)
            print("lag %d done (%.0f s)" % (lag, time.perf_counter() - t_lag), flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def cmd_judge(args):
    rows, lines = [], []
    for name in sorted(os.listdir(args.out)):
        if not (name.startswith("lag") and name.endswith(".json")):
            continue
        res = net.read_json(os.path.join(args.out, name))
        for v in judge_lag_pass(res):
            v.update(lag=res["lag"], **{"pass": res["pass"]})
            rows.append(v)
            fails = ["%s q%g %s %.2f+-%.2f" % (b["stream"], b["percentile"], b["verdict"],
                                                b["ratio"] if b["ratio"] is not None else float("nan"),
                                                b["se"] if b["se"] is not None else float("nan"))
                     for b in v["bulk"] if b["verdict"] != "pass"]
            e = v["E"]
            lines.append("lag %3d pass %s region %2d %s  %-12s tier %d  dE %s se %s (%s)%s"
                         % (res["lag"], res["pass"], v["region"], v["class"], v["verdict"], v["tier"],
                            "%.4f" % e["dE"] if e["dE"] is not None else "-",
                            "%.4f" % e["se"] if e["se"] is not None else "-", e["verdict"],
                            ("  bulk: " + "; ".join(fails)) if fails else ""))
    rows.sort(key=lambda v: (v["lag"], v["pass"], v["region"], v["class"]))
    write_json(os.path.join(args.out, "T014_result.json"),
               {"version": VERSION, "rule": {"bulk_low": BULK_LOW, "bulk_high": BULK_HIGH, "bulk_se_max": BULK_SE_MAX,
                                             "min_tail_cells": MIN_TAIL_CELLS, "e_limit": E_LIMIT, "e_upper": E_UPPER,
                                             "n_se": N_SE, "min_windows": MIN_WINDOWS,
                                             "min_window_pairs": MIN_WINDOW_PAIRS},
                "rows": rows})
    with open(os.path.join(args.out, "T014_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(lines)) + "\n")
    print("\n".join(sorted(lines)))


def e_limit_table(cs=(0.1, 0.2, 0.3, 0.5), rhos=(0.3, 0.5, 0.7), sizes=(8, 12), n_draws=2_000_000, seed=1014,
                  percentiles=(99.0, 99.9, 99.99, 99.999)):
    """Rows (c, rho, n, E, ratios at the percentiles) of the scale-mixture calculation (module docstring)."""
    from scipy.special import ndtri
    from scipy.stats import chi2, norm
    rng = np.random.default_rng(seed)
    rows = []
    for c in cs:
        for rho in rhos:
            for n in sizes:
                s2 = np.where(rng.random(n_draws) < 0.5, 1.0 - c, 1.0 + c)
                g = (math.sqrt(rho) * rng.standard_normal(n_draws)[:, None]
                     + math.sqrt(1.0 - rho) * rng.standard_normal((n_draws, n)))
                x = np.sqrt(s2)[:, None] * g
                f = 0.5 * norm.cdf(x / math.sqrt(1.0 - c)) + 0.5 * norm.cdf(x / math.sqrt(1.0 + c))
                u = ndtri(np.clip(f, 1e-12, 1.0 - 1e-12))
                r = float(np.corrcoef(u[:, 0], u[:, 1])[0, 1])
                rq = float(np.corrcoef(u[:, 0] ** 2, u[:, 1] ** 2)[0, 1])
                stat = u.sum(axis=1) ** 2 / n
                var = 1.0 + (n - 1) * r
                ratios = [float(chi2.sf(np.percentile(stat, p) / var, 1) / (1.0 - p / 100.0)) for p in percentiles]
                rows.append((c, rho, n, rq - r * r, ratios))
    return rows


def cmd_e_limit(args):
    for c, rho, n, e, ratios in e_limit_table(n_draws=args.draws):
        print("c %.1f rho %.1f n %2d E %.4f ratios(99, 99.9, 99.99, 99.999) %s"
              % (c, rho, n, e, " ".join("%.2f" % x for x in ratios)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stations")
    p.add_argument("--quality", default=QUALITY_DEFAULT)
    p.add_argument("--out", required=True)
    p = sub.add_parser("geometry")
    p.add_argument("--run", default=None, help="station-stage output (default: coordinates of the quality table)")
    p.add_argument("--quality", default=QUALITY_DEFAULT)
    p.add_argument("--out", required=True)
    p.add_argument("--link-km", type=float, default=REGION_LINK_KM)
    p.add_argument("--min-region-sites", type=int, default=MIN_REGION_SITES)
    p = sub.add_parser("run")
    p.add_argument("--run", required=True, help="station-stage output made with --end 2018-01-01")
    p.add_argument("--out", required=True)
    p.add_argument("--lags", default=",".join(str(x) for x in LAGS_DEFAULT))
    p.add_argument("--passes", default="A,B")
    p.add_argument("--copies", type=int, default=8)
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--ring-config", default=RING_DEFAULT)
    p.add_argument("--link-km", type=float, default=REGION_LINK_KM)
    p.add_argument("--min-region-sites", type=int, default=MIN_REGION_SITES)
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("judge")
    p.add_argument("--out", required=True)
    p = sub.add_parser("e-limit")
    p.add_argument("--draws", type=int, default=2_000_000)
    args = ap.parse_args(argv)
    {"stations": cmd_stations, "geometry": cmd_geometry, "run": cmd_run, "judge": cmd_judge,
     "e-limit": cmd_e_limit}[args.cmd](args)


if __name__ == "__main__":
    main()
