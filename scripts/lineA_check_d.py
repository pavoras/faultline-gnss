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

The rule uses tolerance bands (bulk ratio at least 0.9 and below an upper
envelope; E excess at most 0.005) in place of the wording of D019 3(d)
("within the copy-to-copy scatter"; "where E is clearly above zero there is
no calibrated level"); see the decision log.

Data and the locked dates. The input is a station-stage output made with
`scripts/lineA_station_stage.py --end 2018-01-01` (the station data are read
only through `faultline.lock.load_station_prelock`, which with this end
returns no day from 2018-01-01 on; rate, seasonal terms and scales are then
estimated from days before 2018 only). This script refuses a run whose
`station_stage.json` has a later end, or whose grids reach 2018-01-01. No
earthquake list and no step list is read.

Sites, regions and blocks. The sites are those of the network stage
(stations closer than 2 km merged). A site is dense when its gap-model member
list (all sites within 300 km, at most 60 members, the site included;
`reference.gap_members`, mode "radius") is full (decision D021, point 3).
Regions are the connected groups of dense sites when dense sites closer than
`--link-km` (300 km) are joined; a region with fewer than
`--min-region-sites` (150) dense sites is not judged (its sites stay tier 2).
Every judged region is cut into blocks of at most `--block-max-sites` (300)
dense sites by repeated halving: a group with more sites is split at the
median of the sites' positions along its longest axis (the first principal
axis of the unit vectors), the halves differing by at most one site, until
every block has at most 300; a region of 150 or more sites thus gives blocks
of 150 to 300. Blocks are the units of the verdict. Bulk and E are taken
over the dense sites of a block only: the neighbourhoods centred on them, and
the pairs (dense site, one of its regional neighbours). The copies are made
from the whole field, as in the network stage.

Field and copies, per lag and pass. The network stage builds the site fields
of pass A and B and their pooled normal scores (`lineA_network_stage.
build_fields`, `--score pooled`). `--copies` N2 copies of the scored field are
made exactly as the network stage makes them (seeds [seed, 2, copy, lag]; the
pass is not part of the seed, so passes A and B use the same phases), and
are scored again.

Measures
  bulk   the statistic values at the dense sites of a block at evenly spaced
         grid times (all grid times when there are at most `--bulk-cells`
         cells over all judged sites). For every stream and percentile q:
         x_q, the field's q-th percentile; p_f, the field's share of values
         above x_q; p_k, the share of copy k's values above x_q (the same
         cells, the copies keep the gaps). ratio = mean_k(p_k) / p_f (copies
         over field: below 1 the copies have too few large values), se =
         sd_k(p_k) / p_f x sqrt(1 + 1 / K). Judged: q = 50, 90, 99. Reported
         only: q = 99.9, 99.99, 99.999, and the same over all judged blocks
         together (key "all").
  E      the grid times are cut into consecutive windows of about
         `WINDOW_DAYS` (at least `WINDOW_MIN_TIMES` grid times; np.array_split).
         In every window and component, e_ij of every pair with at least 30
         common values (`shared_volatility`); E_w = mean of e_ij over the
         pairs of the block and component class (H: E and N together; U).
         A window counts when it has at least `MIN_WINDOW_PAIRS` pairs.
         Judged: the whole-period E (the same mean over the whole period)
         and the upper quartile of E_w over the counted windows; reported:
         median and mean of E_w. Each is computed for the field and for
         every copy; dE = field - mean_k(copy k), se = sd_k(copy k) x
         sqrt(1 + 1 / K).

Rule (ledger T014; the numbers are module constants; N_SE = 2.4):
  per pass, lag, judged block and component class (H: C1H, C2H and E of E
  and N; U: C1U, C2U and E of U):
  bulk, every stream of the class (local, regional; C1, C2) and q in 50, 90,
       99 (12 rows; fewer is undetermined):
         fail if ratio + 2.4 se < BULK_LOW (0.9);
         at q = 99 also fail if ratio - 2.4 se > ENVELOPE[lag][statistic],
             the largest copies/field ratio of detections at the 99th
             percentile under M1, M2, M5, M7 and B in the synthetic battery
             T013 (pooled scores, both neighbourhoods, both seeds), rounded up;
         undetermined if se > BULK_SE_MAX (0.05), if ratio - 2.4 se < 0.9,
             or (q = 99) if fewer than MIN_TAIL_CELLS (100) field values lie
             above x_99 or the lag has no envelope;
         pass otherwise.
  E, whole-period value and upper quartile over windows, each:
         fail if dE - 2.4 se > E_LIMIT (0.005); pass if dE + 2.4 se <=
         E_LIMIT; undetermined otherwise, or with fewer than MIN_WINDOWS (3)
         counted windows, or a copy without a value.
  The class passes in a pass when all 12 bulk rows and both E values pass.
  A lag, block and class is tier 1 only when it passes in every pass judged
  (A and B); a pass or lag without its result file is undetermined. Anything
  else stays tier 2.

Subcommands
  stations   tuning stations: first day with data before 2018-01-01 (column
             `pre_first` of the station quality table; no other column is
             used); writes a list for the station stage
  geometry   sites, dense sites, regions and blocks from coordinates only
  run        fields, copies and measures (reads the scored field)
  judge      the rule above, on the measures written by `run`; refuses files
             whose settings differ from those expected
  e-limit    the reasoning behind E_LIMIT: Monte Carlo of a Gaussian field
             with a variance scale shared by a whole neighbourhood and by the
             E and N components (two values, 1 - c and 1 + c, equally likely,
             white in time), margins made Gaussian as the pooled scores make
             them; E of a pair and the ratio copies / field of exceedances of
             the detection values of C1H, C2H, C1U, C2U at the 99th to
             99.999th percentiles, the copies Gaussian with the field's
             correlation
  envelope   recomputes ENVELOPE from the result files of T013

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
import glob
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

VERSION = "lineA-check-d-0.2"
CUTOFF_MJD = 58119                     # 2018-01-01: nothing on or after this day
assert date_to_mjd(dt.date(2018, 1, 1)) == CUTOFF_MJD and CUTOFF_MJD < LOCK_MJD
QUALITY_DEFAULT = r"D:\Faultline\derived\station_quality.csv"
RING_DEFAULT = os.path.join(ROOT, "experiments", "T004_cm_scale", "ring_config.json")
T013_RUNS = r"D:\Faultline\runs\T013_gapmodel\runs"
LAGS_DEFAULT = (3, 7, 14, 30, 60, 120)
PASSES_DEFAULT = ("A", "B")
COPIES_DEFAULT = 8
SEED_DEFAULT = 14
SCORE = "pooled"                       # the chosen variant (D019, D020 point 4, D021 point 2)
GAP_MODE = "radius"                    # D020
PERCENTILES = (50.0, 90.0, 99.0)       # judged
TAIL_PERCENTILES = (99.9, 99.99, 99.999)   # reported only
BULK_CELLS = 20_000_000                # dense-site cells per field for the bulk values
REGION_LINK_KM = 300.0
MIN_REGION_SITES = 150
BLOCK_MAX_SITES = 300
WINDOW_DAYS = 730
WINDOW_MIN_TIMES = 60
MIN_COMMON = sc.SCORE_MIN_VALUES       # common values of a pair in a window
MIN_WINDOW_PAIRS = 50
MIN_WINDOWS = 3
CLASSES = {"H": (0, 1), "U": (2,)}
# rule (T014)
N_SE = 2.4
BULK_LOW = 0.9
BULK_SE_MAX = 0.05
MIN_TAIL_CELLS = 100
E_LIMIT = 0.005
# largest copies/field ratio of detections at the 99th percentile in T013 (pooled scores; M1, M2, M5, M7,
# B; local and regional; seeds 11, 12; height 4, duration 1), rounded up to 0.01 (`envelope`)
ENVELOPE = {3: {"C1H": 1.51, "C1U": 1.45, "C2H": 1.66, "C2U": 1.56},
            7: {"C1H": 1.53, "C1U": 1.51, "C2H": 1.68, "C2U": 1.64},
            14: {"C1H": 1.50, "C1U": 1.46, "C2H": 1.65, "C2U": 1.61},
            30: {"C1H": 1.50, "C1U": 1.39, "C2H": 1.69, "C2U": 1.49},
            60: {"C1H": 1.46, "C1U": 1.49, "C2H": 1.87, "C2U": 1.60},
            120: {"C1H": 1.56, "C1U": 1.38, "C2H": 2.13, "C2U": 1.70}}
ENVELOPE_MODELS = ("M1", "M2", "M5", "M7", "B")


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
# geometry: dense sites, regions, blocks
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
    else:
        pairs = np.zeros((0, 2), dtype=np.int64)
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


def halve(xyz, idx, max_sites):
    """Split the sites idx into groups of at most max_sites by repeated halving at the
    median along the first principal axis. Returns a list of sorted index arrays."""
    idx = np.sort(np.asarray(idx, dtype=np.int64))
    if len(idx) <= max_sites:
        return [idx]
    p = xyz[idx] - xyz[idx].mean(axis=0)
    _, vec = np.linalg.eigh(p.T @ p)
    axis = vec[:, -1]
    if axis[np.argmax(np.abs(axis))] < 0:        # fixed sign: the result does not depend on the solver
        axis = -axis
    order = np.lexsort((idx, p @ axis))
    half = len(idx) // 2
    return halve(xyz, idx[order[:half]], max_sites) + halve(xyz, idx[order[half:]], max_sites)


def blocks_of(xyz, region_label, max_sites=BLOCK_MAX_SITES):
    """Block of every site (-1 outside the judged regions): every region halved until
    blocks have at most max_sites sites. Blocks are numbered by region, then in the order
    of halving."""
    xyz = np.asarray(xyz, dtype=np.float64)
    block = np.full(len(xyz), -1, dtype=np.int64)
    k = 0
    for r in range(int(region_label.max()) + 1 if (region_label >= 0).any() else 0):
        for part in halve(xyz, np.flatnonzero(region_label == r), max_sites):
            block[part] = k
            k += 1
    return block


class Geometry:
    """Sites, neighbourhoods, dense sites, regions and blocks; the rows and pairs the measures use."""

    def __init__(self, xyz, members, link_km=REGION_LINK_KM, min_sites=MIN_REGION_SITES,
                 block_max=BLOCK_MAX_SITES):
        self.members = members                                # name -> (n_sites, K)
        self.dense = dense_sites(xyz, members["regional"])
        self.region, self.sizes = regions_of(xyz, self.dense, link_km, min_sites)
        self.block = blocks_of(xyz, self.region, block_max)
        self.n_blocks = int(self.block.max()) + 1 if (self.block >= 0).any() else 0
        self.block_region = np.array([int(self.region[self.block == b][0]) for b in range(self.n_blocks)],
                                     dtype=np.int64)
        self.rows = np.flatnonzero(self.block >= 0)           # judged dense sites
        self.row_block = self.block[self.rows]
        p = sc.neighbour_pairs(members["regional"][self.rows])
        self.pairs = (np.column_stack([self.rows[p[:, 0]], p[:, 1]]) if len(p)
                      else np.zeros((0, 2), dtype=np.int64))  # (dense site, regional neighbour)
        self.pair_block = self.block[self.pairs[:, 0]]
        self.pair_sites = np.unique(self.pairs.ravel()) if len(self.pairs) else np.zeros(0, dtype=np.int64)


def geometry_summary(lat, lon, geo):
    def box(s):
        return {"lat_range": [round(float(lat[s].min()), 2), round(float(lat[s].max()), 2)],
                "lon_range": [round(float(lon[s].min()), 2), round(float(lon[s].max()), 2)],
                "centre": [round(float(np.median(lat[s])), 2), round(float(np.median(lon[s])), 2)]}
    n_regions = int(geo.region.max()) + 1 if (geo.region >= 0).any() else 0
    regions = [dict(region=k, dense_sites=int((geo.region == k).sum()),
                    blocks=int((geo.block_region == k).sum()), **box(geo.region == k)) for k in range(n_regions)]
    blocks = [dict(block=b, region=int(geo.block_region[b]), dense_sites=int((geo.block == b).sum()),
                   pairs=int((geo.pair_block == b).sum()), **box(geo.block == b)) for b in range(geo.n_blocks)]
    return {"n_sites": int(len(lat)), "dense_sites": int(geo.dense.sum()),
            "dense_sites_judged": int(len(geo.rows)), "groups": len(geo.sizes), "regions_judged": n_regions,
            "blocks": geo.n_blocks, "dense_sites_in_small_groups": int(geo.dense.sum() - len(geo.rows)),
            "pairs": int(len(geo.pairs)), "group_sizes": geo.sizes[:20], "regions": regions,
            "block_list": blocks}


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
    """Evenly spaced grid times (all of them when n_rows x n_times <= max_cells, or max_cells <= 0)."""
    if max_cells <= 0:
        return np.arange(n_times, dtype=np.int64)
    n_cols = int(min(n_times, max(200, max_cells // max(n_rows, 1))))
    return np.unique(np.linspace(0, n_times - 1, n_cols).astype(np.int64))


def bulk_values(arrays, geo, cols):
    """kind -> statistic -> float32 (len(geo.rows), len(cols))."""
    return {kind: neighbourhood_values(arrays, geo.members[kind], geo.rows, cols) for kind in ns.NEIGHBOURHOODS}


def _units(row_block, n_blocks):
    """(key, row selection) of the blocks and of all judged rows together ("all")."""
    return [(str(b), row_block == b) for b in range(n_blocks)] + [("all", np.ones(len(row_block), dtype=bool))]


def field_levels(values, row_block, n_blocks, percentiles):
    """The field's percentiles and shares above them: unit -> stream -> list of
    (x_q, p_f, n_valid, n_above), one per percentile."""
    out = {}
    for key, sel in _units(row_block, n_blocks):
        out[key] = {}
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
                out[key]["%s_%s" % (kind, s)] = rows
    return out


def copy_shares(values, row_block, n_blocks, levels):
    """Share of a copy's values above the field's levels: unit -> stream -> list of shares."""
    out = {}
    for key, sel in _units(row_block, n_blocks):
        out[key] = {}
        for stream, rows in levels.get(key, {}).items():
            kind, s = stream.split("_", 1)
            x = values[kind][s][sel]
            x = x[np.isfinite(x)]
            out[key][stream] = [float((x > row[0]).sum() / len(x)) if len(x) else float("nan") for row in rows]
    return out


def windows(n_times, step_days, window_days=WINDOW_DAYS, min_times=WINDOW_MIN_TIMES):
    """Consecutive windows of the grid times: list of (t0, t1)."""
    width = max(int(min_times), int(math.ceil(window_days / max(int(step_days), 1))))
    n_w = max(1, n_times // width)
    parts = np.array_split(np.arange(n_times), n_w)
    return [(int(p[0]), int(p[-1]) + 1) for p in parts if len(p)]


def e_measures(arrays, geo, wins, batch=1024):
    """E per block and class: dict with `windows` (block -> class -> list of [E_w, pairs]
    per window, E_w None where no pair counts) and `whole` (block -> class -> [E, pairs])."""
    sub = geo.pair_sites
    pos = np.full(int(max(sub.max() + 1 if len(sub) else 0, 1)), -1, dtype=np.int64)
    pos[sub] = np.arange(len(sub))
    pairs = pos[geo.pairs] if len(geo.pairs) else np.zeros((0, 2), dtype=np.int64)
    spans = list(wins) + [(wins[0][0], wins[-1][1])] if wins else []
    nb = geo.n_blocks
    sums = np.zeros((len(spans), nb, 2))
    counts = np.zeros((len(spans), nb, 2), dtype=np.int64)
    for c in range(3):
        cls = 0 if c < 2 else 1
        u = np.asarray(arrays[c][sub], dtype=np.float32) if len(sub) else np.zeros((0, 0), np.float32)
        for w, (t0, t1) in enumerate(spans):
            res = sc.shared_volatility(u[:, t0:t1], pairs, min_common=MIN_COMMON, batch=batch)
            e = res["e"]
            ok = np.isfinite(e)
            sums[w, :, cls] += np.bincount(geo.pair_block[ok], weights=e[ok], minlength=nb)
            counts[w, :, cls] += np.bincount(geo.pair_block[ok], minlength=nb)
        del u
    out = {"windows": {}, "whole": {}}
    for b in range(nb):
        out["windows"][str(b)], out["whole"][str(b)] = {}, {}
        for ci, name in enumerate(CLASSES):
            per = []
            for w in range(len(wins)):
                n = int(counts[w, b, ci])
                per.append([float(sums[w, b, ci] / n) if n else None, n])
            out["windows"][str(b)][name] = per
            n = int(counts[-1, b, ci]) if spans else 0
            out["whole"][str(b)][name] = [float(sums[-1, b, ci] / n) if n else None, n]
    return out


def e_summary(per_window, whole, min_pairs=MIN_WINDOW_PAIRS):
    """Summary of E of one block and class: whole-period value, upper quartile, median and
    mean of E_w over the counted windows, and their number."""
    v = [e for e, n in per_window if e is not None and n >= min_pairs]
    w = whole[0] if whole[0] is not None and whole[1] >= min_pairs else None
    if not v:
        return {"whole": w, "q75": None, "median": None, "mean": None, "windows": 0}
    return {"whole": w, "q75": float(np.percentile(v, 75)), "median": float(np.median(v)),
            "mean": float(np.mean(v)), "windows": len(v)}


def measures(arrays, geo, cols, wins, percentiles, levels=None):
    """Bulk and E of one field (the real one when levels is None, else a copy)."""
    vals = bulk_values(arrays, geo, cols)
    out = {"e": e_measures(arrays, geo, wins)}
    if levels is None:
        out["levels"] = field_levels(vals, geo.row_block, geo.n_blocks, percentiles)
    else:
        out["shares"] = copy_shares(vals, geo.row_block, geo.n_blocks, levels)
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
    lag, pas, copy, cols, wins, percentiles, levels = task
    ctx, geo = _W["ctx"], _W["geo"]
    t0 = time.perf_counter()
    out, paths = make_copy(ctx, lag, pas, copy)
    try:
        res = measures(out, geo, cols, wins, percentiles, levels)
    finally:
        del out
        _remove(paths)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return copy, res


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------

def bulk_row(level, shares):
    """ratio, se and counts of one stream, block and percentile."""
    xq, pf, n_valid, n_above = level
    sh = np.asarray(shares, dtype=np.float64)
    k = len(sh)
    if pf <= 0 or k < 2 or not np.isfinite(sh).all():
        return {"ratio": None, "se": None, "n_above": n_above, "n_valid": n_valid, "x": xq}
    ratio = float(sh.mean() / pf)
    se = float(sh.std(ddof=1) / pf * math.sqrt(1.0 + 1.0 / k))
    return {"ratio": ratio, "se": se, "n_above": n_above, "n_valid": n_valid, "x": xq}


def judge_bulk(row, q, envelope=None):
    """'fail', 'undetermined' or 'pass' for one bulk row (rule T014). envelope: the upper
    limit of the ratio at q = 99 (None: no limit known, undetermined at q = 99)."""
    if row["ratio"] is None:
        return "undetermined"
    lo, hi = row["ratio"] - N_SE * row["se"], row["ratio"] + N_SE * row["se"]
    if hi < BULK_LOW:
        return "fail"
    if q == 99.0 and envelope is not None and lo > envelope:
        return "fail"
    if row["se"] > BULK_SE_MAX or lo < BULK_LOW:
        return "undetermined"
    if q == 99.0 and (envelope is None or row["n_above"] < MIN_TAIL_CELLS):
        return "undetermined"
    return "pass"


def judge_e(field_value, copy_values):
    """dE, se and the verdict of one E value (whole period or upper quartile)."""
    c = [x for x in copy_values if x is not None]
    if field_value is None or len(c) < 2 or len(c) < len(copy_values):
        return {"dE": None, "se": None, "verdict": "undetermined"}
    c = np.asarray(c, dtype=np.float64)
    de = float(field_value - c.mean())
    se = float(c.std(ddof=1) * math.sqrt(1.0 + 1.0 / len(c)))
    if de - N_SE * se > E_LIMIT:
        verdict = "fail"
    elif de + N_SE * se <= E_LIMIT:
        verdict = "pass"
    else:
        verdict = "undetermined"
    return {"dE": de, "se": se, "verdict": verdict}


def combine(verdicts):
    return "fail" if "fail" in verdicts else "undetermined" if ("undetermined" in verdicts or not verdicts) \
        else "pass"


def judge_lag_pass(result, blocks):
    """Verdicts of one lag and pass from its stored measures: one row per block and class."""
    field, copies, lag = result["field"], result["copies"], int(result["lag"])
    percentiles = [float(q) for q in result["percentiles"]]
    env = ENVELOPE.get(lag)
    out = []
    for b in range(blocks):
        key = str(b)
        for cls in CLASSES:
            rows = []
            for stream, levels in sorted(field["levels"].get(key, {}).items()):
                if not stream.endswith(cls):
                    continue
                stat = stream.split("_", 1)[1]
                for q in PERCENTILES:
                    qi = percentiles.index(q)
                    row = bulk_row(levels[qi], [c["shares"][key][stream][qi] for c in copies])
                    row.update(stream=stream, percentile=q,
                               verdict=judge_bulk(row, q, env.get(stat) if env else None))
                    rows.append(row)
            f = e_summary(field["e"]["windows"][key][cls], field["e"]["whole"][key][cls])
            cs = [e_summary(c["e"]["windows"][key][cls], c["e"]["whole"][key][cls]) for c in copies]
            e = {"field": f, "copies_whole": [c["whole"] for c in cs], "copies_q75": [c["q75"] for c in cs],
                 "copies_median": [c["median"] for c in cs]}
            e["whole"] = judge_e(f["whole"], e["copies_whole"])
            e["q75"] = (judge_e(f["q75"], e["copies_q75"]) if f["windows"] >= MIN_WINDOWS
                        else {"dE": None, "se": None, "verdict": "undetermined"})
            e["verdict"] = combine([e["whole"]["verdict"], e["q75"]["verdict"]])
            bulk_ok = "undetermined" if len(rows) != 12 else None
            verdict = combine([x["verdict"] for x in rows] + [e["verdict"]] + ([bulk_ok] if bulk_ok else []))
            out.append({"block": b, "class": cls, "verdict": verdict, "bulk_rows": len(rows), "bulk": rows,
                        "E": e})
    return out


def missing_rows(blocks, reason):
    return [{"block": b, "class": cls, "verdict": "undetermined", "bulk_rows": 0, "bulk": [], "E": None,
             "reason": reason} for b in range(blocks) for cls in CLASSES]


def judged_settings(lags, passes, copies, seed, link_km, min_region_sites, block_max, bulk_cells):
    """The settings every result file of a check must carry."""
    return {"version": VERSION, "score": SCORE, "gap_members": GAP_MODE, "copies": int(copies), "seed": int(seed),
            "lags": [int(x) for x in lags], "passes": list(passes), "link_km": float(link_km),
            "min_region_sites": int(min_region_sites), "block_max_sites": int(block_max),
            "bulk_cells": int(bulk_cells), "percentiles": [float(q) for q in PERCENTILES + TAIL_PERCENTILES],
            "window_days": WINDOW_DAYS, "window_min_times": WINDOW_MIN_TIMES}


def judge(out_dir, expected):
    """All verdicts of a check: rows per lag, pass, block and class, and the tier per lag,
    block and class (tier 1 only where every pass passes). Raises ValueError where a file's
    settings differ from `expected`."""
    geo = net.read_json(os.path.join(out_dir, "geometry.json"))
    if geo.get("settings") != expected:
        raise ValueError("geometry.json: settings %s differ from the expected %s" % (geo.get("settings"), expected))
    blocks = int(geo["blocks"])
    rows = []
    for lag in expected["lags"]:
        for pas in expected["passes"]:
            path = os.path.join(out_dir, "lag%d_%s.json" % (lag, pas))
            if not os.path.isfile(path):
                got = missing_rows(blocks, "no result file")
            else:
                res = net.read_json(path)
                if res.get("settings") != expected or int(res["lag"]) != lag or res["pass"] != pas \
                        or len(res["copies"]) != expected["copies"]:
                    raise ValueError("%s: settings differ from the expected ones" % path)
                got = judge_lag_pass(res, blocks)
            for v in got:
                v.update(lag=lag, **{"pass": pas})
            rows += got
    tiers = []
    for lag in expected["lags"]:
        for b in range(blocks):
            for cls in CLASSES:
                vs = [v["verdict"] for v in rows if v["lag"] == lag and v["block"] == b and v["class"] == cls]
                verdict = combine(vs) if len(vs) == len(expected["passes"]) else "undetermined"
                tiers.append({"lag": lag, "block": b, "class": cls, "verdict": verdict,
                              "tier": 1 if verdict == "pass" else 2,
                              "tier1_percentiles": "99.9 only" if lag == 120 else "all"})
    return rows, tiers


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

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
    geo = Geometry(sites.xyz, members, args.link_km, args.min_region_sites, args.block_max_sites)
    summary = geometry_summary(sites.lat, sites.lon, geo)
    summary.update(version=VERSION, source=args.run or args.quality, link_km=args.link_km,
                   min_region_sites=args.min_region_sites, block_max_sites=args.block_max_sites)
    os.makedirs(args.out, exist_ok=True)
    net.write_json(os.path.join(args.out, "geometry_coordinates.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("regions", "block_list")}, indent=1))
    for r in summary["regions"]:
        print(r)
    print("block sizes:", sorted(b["dense_sites"] for b in summary["block_list"]))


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
    expected = judged_settings(lags, passes, args.copies, args.seed, args.link_km, args.min_region_sites,
                               args.block_max_sites, args.bulk_cells)
    sites = net.build_geometry(run, net_out)
    ctx = net.Context(run, net_out, settings)
    geo = Geometry(sites.xyz, ctx.members, args.link_km, args.min_region_sites, args.block_max_sites)
    summary = geometry_summary(sites.lat, sites.lon, geo)
    summary.update(run=run, run_end_mjd=end, settings=expected)
    os.makedirs(args.out, exist_ok=True)
    gpath = os.path.join(args.out, "geometry.json")
    if os.path.isfile(gpath) and net.read_json(gpath).get("settings") != expected and not args.force:
        raise ValueError("%s holds results of other settings; use another --out or --force" % args.out)
    net.write_json(gpath, summary)
    percentiles = list(PERCENTILES + TAIL_PERCENTILES)
    ring_config = net.read_json(args.ring_config) if args.ring_config else None
    pool = None
    if args.processes > 1 and args.copies > 1:
        pool = multiprocessing.Pool(args.processes, initializer=_init_worker,
                                    initargs=(run, net_out, settings, geo))
    try:
        ring_cache = {}
        for lag in lags:
            t_lag = time.perf_counter()
            todo = [p for p in passes if args.force or not os.path.isfile(os.path.join(args.out, "lag%d_%s.json"
                                                                                       % (lag, p)))]
            if not todo:
                continue
            info = net.build_fields(ctx, sites, lag, passes, ring_config, ring_cache, False, None, args.threads)
            grid = ctx.grid(lag)
            step = int(grid[1] - grid[0]) if len(grid) > 1 else net.ns_grid_step(lag)
            cols = bulk_columns(len(geo.rows), len(grid), args.bulk_cells)
            wins = windows(len(grid), step)
            for pas in todo:
                t0 = time.perf_counter()
                field = measures(ctx.field(lag, pas).arrays, geo, cols, wins, percentiles)
                field["seconds"] = round(time.perf_counter() - t0, 1)
                tasks = [(lag, pas, k, cols, wins, percentiles, field["levels"]) for k in range(args.copies)]
                if pool is not None:
                    done = dict(pool.imap_unordered(_copy_task, tasks))
                else:
                    _W.update(ctx=ctx, geo=geo)
                    done = dict(_copy_task(t) for t in tasks)
                result = {"lag": lag, "pass": pas, "settings": expected, "percentiles": percentiles,
                          "n_times": len(grid), "step_days": step, "bulk_columns": int(len(cols)), "windows": wins,
                          "fields": {k: v for k, v in info.items() if k != "key"},
                          "field": field, "copies": [done[k] for k in range(args.copies)]}
                net.write_json(os.path.join(args.out, "lag%d_%s.json" % (lag, pas)), result)
                print("lag %d pass %s: %.0f s" % (lag, pas, time.perf_counter() - t0), flush=True)
            print("lag %d done (%.0f s)" % (lag, time.perf_counter() - t_lag), flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def _fmt(x, f="%.4f"):
    return f % x if x is not None else "-"


def cmd_judge(args):
    lags = [int(x) for x in args.lags.split(",")]
    passes = [p for p in args.passes.split(",") if p]
    expected = judged_settings(lags, passes, args.copies, args.seed, args.link_km, args.min_region_sites,
                               args.block_max_sites, args.bulk_cells)
    rows, tiers = judge(args.out, expected)
    lines = []
    for v in rows:
        e = v["E"]
        fails = ["%s q%g %s %s+-%s" % (b["stream"], b["percentile"], b["verdict"], _fmt(b["ratio"], "%.2f"),
                                        _fmt(b["se"], "%.2f")) for b in v["bulk"] if b["verdict"] != "pass"]
        if e is None:
            lines.append("lag %3d pass %s block %3d %s  %-12s (%s)" % (v["lag"], v["pass"], v["block"], v["class"],
                                                                     v["verdict"], v.get("reason", "")))
            continue
        lines.append("lag %3d pass %s block %3d %s  %-12s  E whole dE %s se %s (%s)  E q75 dE %s se %s (%s)%s"
                     % (v["lag"], v["pass"], v["block"], v["class"], v["verdict"],
                        _fmt(e["whole"]["dE"]), _fmt(e["whole"]["se"]), e["whole"]["verdict"],
                        _fmt(e["q75"]["dE"]), _fmt(e["q75"]["se"]), e["q75"]["verdict"],
                        ("  bulk: " + "; ".join(fails)) if fails else ""))
    n1 = sum(t["tier"] == 1 for t in tiers)
    lines.append("tier 1: %d of %d (lag, block, class)" % (n1, len(tiers)))
    net.write_json(os.path.join(args.out, "T014_result.json"),
                   {"version": VERSION, "settings": expected,
                    "rule": {"n_se": N_SE, "bulk_low": BULK_LOW, "bulk_se_max": BULK_SE_MAX,
                             "min_tail_cells": MIN_TAIL_CELLS, "envelope": ENVELOPE, "e_limit": E_LIMIT,
                             "min_windows": MIN_WINDOWS, "min_window_pairs": MIN_WINDOW_PAIRS},
                    "rows": rows, "tiers": tiers})
    with open(os.path.join(args.out, "T014_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[-60:]))


# ---------------------------------------------------------------------------
# reasoning behind the limits
# ---------------------------------------------------------------------------

def _detections(e, n, u):
    """Detection values of C1H, C2H, C1U, C2U of draws (rows = neighbourhoods, all members valid)."""
    vh = np.ones(e.shape, dtype=bool)
    out = {}
    for name, (loo, full, _) in (("C1H", ns._c1(vh, [e, n])), ("C2H", ns._c2(vh, e * e + n * n, 2)),
                                 ("C1U", ns._c1(vh, [u])), ("C2U", ns._c2(vh, u * u, 1))):
        out[name] = np.minimum(loo, full)
    return out


def e_limit_table(cs=(0.0, 0.05, 0.1, 0.15, 0.2, 0.3), rhos=(0.3, 0.6), sizes=(8, 12), n_draws=4_000_000,
                  batch=500_000, seed=1014, percentiles=(99.0, 99.9, 99.99, 99.999)):
    """Rows {c, rho, n, E, r, ratios: statistic -> ratios at the percentiles}.

    Field: every neighbourhood of n sites has, per draw, Gaussian values with
    correlation rho between sites, multiplied in all three components by one
    shared scale sqrt(s), s = 1 - c or 1 + c; the margins are then made
    Gaussian with the mixture's distribution function (what the pooled scores
    do). Copies: Gaussian with the correlation r of the scored field. E =
    corr(u_i^2, u_j^2) - corr(u_i, u_j)^2 of one component. Ratio = share of
    the copies' detection values above the field's percentile / share of
    the field's (copies over field)."""
    from scipy.special import ndtri
    from scipy.stats import norm
    rows = []
    for c in cs:
        for rho in rhos:
            for n in sizes:
                rng = np.random.default_rng([seed, int(round(c * 1000)), int(round(rho * 1000)), n])
                field = {s: [] for s in ns.STATISTICS}
                mom = np.zeros(8)          # moments of the pair (site 0, site 1), all components and draws
                for b0 in range(0, n_draws, batch):
                    m = min(batch, n_draws - b0)
                    s = np.where(rng.random(m) < 0.5, 1.0 - c, 1.0 + c)
                    comps = []
                    for _ in range(3):
                        g = (math.sqrt(rho) * rng.standard_normal(m)[:, None]
                             + math.sqrt(1.0 - rho) * rng.standard_normal((m, n)))
                        x = np.sqrt(s)[:, None] * g
                        if c > 0:
                            f = 0.5 * norm.cdf(x / math.sqrt(1.0 - c)) + 0.5 * norm.cdf(x / math.sqrt(1.0 + c))
                            x = ndtri(np.clip(f, 1e-15, 1.0 - 1e-15))
                        comps.append(np.clip(x, -4.0, 4.0))
                    for x in comps:
                        a, b = x[:, 0], x[:, 1]
                        mom += [len(a), a.sum() + b.sum(), (a * a).sum() + (b * b).sum(), (a * b).sum(),
                                (a ** 4).sum() + (b ** 4).sum(), (a * a * b * b).sum(),
                                (a ** 3).sum() + (b ** 3).sum(), 0.0]
                    for k, v in _detections(*comps).items():
                        field[k].append(v.astype(np.float32))
                cnt, s1, s2, s11, s4, s22, s3 = mom[:7]
                m1, m2 = s1 / (2 * cnt), s2 / (2 * cnt)
                r = float((s11 / cnt - m1 * m1) / (m2 - m1 * m1))
                rq = float((s22 / cnt - m2 * m2) / (s4 / (2 * cnt) - m2 * m2))
                levels = {k: np.percentile(np.concatenate(v), percentiles) for k, v in field.items()}
                above_f = {k: np.array([(np.concatenate(v) > x).mean() for x in levels[k]]) for k, v in field.items()}
                above_c = {k: np.zeros(len(percentiles)) for k in field}
                for b0 in range(0, n_draws, batch):
                    m = min(batch, n_draws - b0)
                    comps = [math.sqrt(r) * rng.standard_normal(m)[:, None]
                             + math.sqrt(1.0 - r) * rng.standard_normal((m, n)) for _ in range(3)]
                    for k, v in _detections(*comps).items():
                        above_c[k] += np.array([(v > x).sum() for x in levels[k]])
                ratios = {k: [float(above_c[k][i] / n_draws / above_f[k][i]) for i in range(len(percentiles))]
                          for k in field}
                rows.append({"c": c, "rho": rho, "n": n, "E": rq - r * r, "r": r, "ratios": ratios})
    return rows


def cmd_e_limit(args):
    lines = ["# e-limit: %d draws per field and as many for the copies, seed 1014; ratios copies/field at the "
             "percentiles 99, 99.9, 99.99, 99.999" % args.draws]
    for row in e_limit_table(n_draws=args.draws):
        lines.append("c %.2f rho %.1f n %2d E %.4f r %.3f  %s" % (
            row["c"], row["rho"], row["n"], row["E"], row["r"],
            "  ".join("%s %s" % (k, " ".join("%.2f" % x for x in v)) for k, v in row["ratios"].items())))
        print(lines[-1], flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def t013_envelope(root=T013_RUNS, lags=LAGS_DEFAULT, models=ENVELOPE_MODELS):
    """Largest copies/field ratio of detections at the 99th percentile per lag and statistic
    in the result files of T013 (pooled scores, height 4, duration 1), rounded up to 0.01."""
    best = {}
    for f in glob.glob(os.path.join(root, "*_pooled_lag*_h4_d1", "reference_check.csv")):
        if os.path.basename(os.path.dirname(f)).split("_")[0] not in models:
            continue
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if float(r["percentile"]) != 99.0 or r["statistic"] == "all" or int(r["lag"]) not in lags:
                    continue
                try:
                    v = float(r["n2_over_real_detections"])
                except ValueError:
                    continue
                key = (int(r["lag"]), r["statistic"])
                best[key] = max(best.get(key, 0.0), v)
    out = {}
    for (lag, stat), v in best.items():
        out.setdefault(lag, {})[stat] = math.ceil(v * 100.0 - 1e-9) / 100.0
    return out


def cmd_envelope(args):
    env = t013_envelope(args.t013)
    for lag in sorted(env):
        print(lag, env[lag])
    print("matches ENVELOPE:", {k: env[k] for k in sorted(env)} == ENVELOPE)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def geometry_args(p):
        p.add_argument("--link-km", type=float, default=REGION_LINK_KM)
        p.add_argument("--min-region-sites", type=int, default=MIN_REGION_SITES)
        p.add_argument("--block-max-sites", type=int, default=BLOCK_MAX_SITES)

    def check_args(p):
        p.add_argument("--lags", default=",".join(str(x) for x in LAGS_DEFAULT))
        p.add_argument("--passes", default=",".join(PASSES_DEFAULT))
        p.add_argument("--copies", type=int, default=COPIES_DEFAULT)
        p.add_argument("--seed", type=int, default=SEED_DEFAULT)
        p.add_argument("--bulk-cells", type=int, default=BULK_CELLS, help="0: all grid times")
        geometry_args(p)

    p = sub.add_parser("stations")
    p.add_argument("--quality", default=QUALITY_DEFAULT)
    p.add_argument("--out", required=True)
    p = sub.add_parser("geometry")
    p.add_argument("--run", default=None, help="station-stage output (default: coordinates of the quality table)")
    p.add_argument("--quality", default=QUALITY_DEFAULT)
    p.add_argument("--out", required=True)
    geometry_args(p)
    p = sub.add_parser("run")
    p.add_argument("--run", required=True, help="station-stage output made with --end 2018-01-01")
    p.add_argument("--out", required=True)
    check_args(p)
    p.add_argument("--ring-config", default=RING_DEFAULT)
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("judge")
    p.add_argument("--out", required=True)
    check_args(p)
    p = sub.add_parser("e-limit")
    p.add_argument("--draws", type=int, default=4_000_000)
    p.add_argument("--out", default=None)
    p = sub.add_parser("envelope")
    p.add_argument("--t013", default=T013_RUNS)
    args = ap.parse_args(argv)
    {"stations": cmd_stations, "geometry": cmd_geometry, "run": cmd_run, "judge": cmd_judge,
     "e-limit": cmd_e_limit, "envelope": cmd_envelope}[args.cmd](args)


if __name__ == "__main__":
    main()
