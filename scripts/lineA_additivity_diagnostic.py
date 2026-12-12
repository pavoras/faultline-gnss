#!/usr/bin/env python
"""Additivity diagnostic of the station-stage noise (ledger T010, decision D018).

Question. The copy form "split_residual" of faultline.reference moves the part
of a site's value that its regional neighbours do not explain. Its level is
valid if that part is independent of the neighbours' values at the same time
(additive noise: a shared part plus the site's own part). If instead a
heavy-tailed scale of the single site multiplies its whole value, shared part
included (model B), a large residual carries a multiple of the shared part,
with the sign of the neighbours, and the form fails.

Statistic (fixed in the ledger before the data were read). For every site,
component and grid time, with the regression code of the form itself
(`reference.fit_gap_model(..., **gap_model_settings("split_residual"))`:
regional neighbours, slope beta per site and component, robust standard
deviation of the first residual):
  r = z - beta x m, m = mean of the site's valid regional neighbours whose
      values are not moved (the residual the form keeps for a moved value);
  selected values: those the form moves, |first residual| > 3 robust sd;
  b = slope of r on m, ordinary least squares with an intercept, pooled over
      all sites and times, per component class (horizontal = E and N
      together, vertical = U) and lag. Values without a valid neighbour have
      no m and are left out.
Under additive noise b is near 0, under B it is positive. The standard error
is a delete-one-block jackknife over spatially compact blocks of sites
(`site_blocks`: recursive median bisection of the site positions, alternately
in latitude and longitude, into N_BLOCKS blocks of nearly equal size); for
synthetic fields the units are the pairs (field, block).

Two variants are computed for information only (they do not enter the rule):
"noclip" leaves out values at the clip limit of z (|z| >= 8, where offsets
end up), "small_m" keeps only |m| <= 2 (large neighbour means are where real
coherent signals with a spatial gradient would raise b).

Calibration. The same statistic on synthetic fields placed on the coverage of
the data (the pattern of valid values only), for the noise models:
  M2  the reference check's model (scripts/lineA_reference_check.py):
      correlated parts of 1,100 km and 100 km with shares 0.45 and 0.10,
      own noise Student with 3 degrees of freedom;
  M5  M2 plus offsets at single sites, 0.035 per site, component and year,
      lobes of height 3 to 13;
  A   shared + own x Student scale (3 d.f.) per value;
  C   shared + own x Student scale (3 d.f.) constant over 2 lags per site;
  D   shared + own, 1.2 % of values replaced by gross errors of 3 to 8;
  B8, B3  (shared + own) x Student scale per site and time, 8 or 3 d.f.;
  MIXf  for a fraction f of the sites (drawn per field) the construction of
      B8, for the others A with 8 d.f. (A8; used only to match a mixed result).
A, B, C, D follow the definitions of the independent review's generator
(shared part with the covariance 0.45 exp(-d^2 / (4 x 1100^2)) + 0.10
exp(-d^2 / (4 x 100^2)), own part share 0.45, first-order autoregressive in
time with an e-folding time of 1.5 lags); the shared part is made here with
the reference check's kernel on evenly spread nodes instead of a Cholesky
factor (the same covariance family; a Cholesky factor of 20,000 sites is not
practical). Every series is brought to unit robust spread and clipped at 8.

Rule (T010). b_add = the largest b of the additive models (M2, M5, A, C, D),
b_B = b of B8. With U the upper end of the 95 % interval of b_data
(b + 1.96 se): additive if U < b_add + 0.25 (b_B - b_add), multiplicative
if U > b_add + 0.5 (b_B - b_add), otherwise mixed.

Locked data. Only grid times whose window of days ends before 2018-01-01 are
read (`kept_times`, using the window of the run's `station_stage.json`); the
arrays are cut at load time, before anything is computed. Nothing else under
the run directory is read besides stations.csv, grid.npy, descriptive.npy,
z_<c>.npy and station_stage.json.

Usage
  py scripts/lineA_additivity_diagnostic.py synthetic --lag 120 --model M2 --fields 20
  py scripts/lineA_additivity_diagnostic.py data --lag 120
  py scripts/lineA_additivity_diagnostic.py judge --lags 7,30,120
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap
from scipy import signal, sparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from faultline import network_stage as ns  # noqa: E402
from faultline import reference as ref  # noqa: E402
import lineA_network_stage as net  # noqa: E402
import lineA_reference_check as chk  # noqa: E402

VERSION = "lineA-additivity-0.1"
CUTOFF_MJD = 58119                    # 2018-01-01
RUN_DEFAULT = r"D:\Faultline\derived\lineA_v0\d2"
OUT_DEFAULT = r"D:\Faultline\runs\T010_additivity"
N_BLOCKS = 32
ROWS = 1000                           # sites per block of the synthetic generator (fixes the random streams)
CLASSES = {"H": (0, 1), "U": (2,)}
VARIANTS = ("main", "noclip", "small_m")
SMALL_M = 2.0
ADDITIVE = ("M2", "M5", "A", "C", "D")
OWN_STREAM = 104                      # [seed, 104, field, lag]: the review's models (same stream for all)
MIX_STREAM = 105                      # [seed, 105, field, lag]: which sites follow B in a mixture
LENGTHS_KM = (1100.0, 100.0)
SHARES = (0.45, 0.10)
OFFSET_RATE_PER_YEAR = 0.035
OFFSET_HEIGHTS = (3.0, 13.0)
GROSS_RATE = 0.012


# ---------------------------------------------------------------------------
# locked data: which grid times may be read
# ---------------------------------------------------------------------------

def window_end_days(run, lag):
    """Last day of the window of a grid time, relative to it (station_stage.json)."""
    with open(os.path.join(run, "station_stage.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return int(meta["time_convention"]["days_used_relative_to_grid_time"][str(lag)][1])


def kept_times(grid, end_days, cutoff_mjd=CUTOFF_MJD):
    """Number of leading grid times whose window [.., t + end_days] ends before cutoff_mjd.

    The grid must be increasing. Every kept time t satisfies t < cutoff_mjd and
    t + end_days < cutoff_mjd; every later time is dropped."""
    grid = np.asarray(grid, dtype=np.int64)
    if len(grid) > 1 and (np.diff(grid) <= 0).any():
        raise ValueError("the grid must be increasing")
    end_days = max(int(end_days), 0)
    n = int(np.searchsorted(grid + end_days, cutoff_mjd, side="left"))
    assert n == 0 or (grid[n - 1] + end_days < cutoff_mjd and grid[n - 1] < cutoff_mjd)
    return n


class Run:
    """Read access to a station-stage output, cut at the locked date."""

    def __init__(self, run, lag, cutoff_mjd=CUTOFF_MJD):
        self.run, self.lag = run, lag
        _, lat, lon = net.read_stations(run)
        self.sites = ns.Sites(lat, lon)
        grid = np.load(os.path.join(run, "lag%d" % lag, "grid.npy")).astype(np.int64)
        self.n_keep = kept_times(grid, window_end_days(run, lag), cutoff_mjd)
        self.grid = grid[:self.n_keep]
        if len(self.grid) and self.grid.max() >= cutoff_mjd:
            raise RuntimeError("grid time at or after the cut-off kept")
        self.step = int(grid[1] - grid[0])
        self.width = max(1, int(round(lag / self.step)))
        self.desc = np.load(os.path.join(run, "lag%d" % lag, "descriptive.npy"))

    def _station_z(self, c):
        z = np.load(os.path.join(self.run, "lag%d" % self.lag, "z_%s.npy" % ns.COMPONENTS[c]), mmap_mode="r")
        if z.shape[0] != len(self.sites.site_of_station) or self.desc.shape != (z.shape[0], 3):
            raise ValueError("array shapes do not fit stations.csv")
        return z

    def masks(self, work, cols=512):
        """Valid sites per kept grid time and component (pass A: a station with finite z, not descriptive)."""
        st = self.sites.site_of_station
        to_site = sparse.csr_matrix((np.ones(len(st), dtype=np.float32), (st, np.arange(len(st)))),
                                    shape=(self.sites.n_sites, len(st)))
        out = []
        for c in range(3):
            z = self._station_z(c)
            m = work.array("mask%d" % c, (self.sites.n_sites, self.n_keep), dtype=bool)
            for t0 in range(0, self.n_keep, cols):
                t1 = min(t0 + cols, self.n_keep)
                v = np.isfinite(z[:, t0:t1]) & ~self.desc[:, c][:, None]
                m[:, t0:t1] = (to_site @ v.astype(np.float32)) > 0.5
            out.append(m)
        return out

    def values(self, work, cols=512):
        """Pass-A site field of the kept grid times: median of the site's non-descriptive station z."""
        out = []
        for c in range(3):
            z = self._station_z(c)
            a = work.array("field%d" % c, (self.sites.n_sites, self.n_keep))
            for t0 in range(0, self.n_keep, cols):
                t1 = min(t0 + cols, self.n_keep)
                zc = np.array(z[:, t0:t1], dtype=np.float32)
                zc[self.desc[:, c]] = np.nan
                a[:, t0:t1] = self.sites.reduce(zc)
            out.append(a)
        return out


# ---------------------------------------------------------------------------
# the statistic
# ---------------------------------------------------------------------------

def site_blocks(lat, lon, n_blocks=N_BLOCKS):
    """Spatially compact blocks of sites of nearly equal size: recursive median
    bisection, first in latitude, then longitude, alternating. n_blocks must be
    a power of two. Returns int64 (n_sites,) block numbers 0 .. n_blocks - 1."""
    if n_blocks < 1 or n_blocks & (n_blocks - 1):
        raise ValueError("n_blocks must be a power of two")
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    block = np.zeros(len(lat), dtype=np.int64)
    groups = [np.arange(len(lat))]
    axis = 0
    while len(groups) < n_blocks:
        new = []
        key = lat if axis == 0 else lon
        for g in groups:
            order = g[np.lexsort((g, key[g]))]
            half = len(order) // 2
            new += [order[:half], order[half:]]
        groups, axis = new, 1 - axis
    for k, g in enumerate(groups):
        block[g] = k
    return block


def residual_pairs(arrays, members, scratch=None):
    """The values the form "split_residual" moves, with their residual and neighbour mean.

    arrays : three arrays (n_sites, n_times), NaN where missing
    members : regional neighbourhood member lists (n_sites, K)
    Returns (gap model, list per component of dict with int64 `site`, `t`,
    float64 `z`, `r`, `m`, int `n_nb` (valid neighbours not moved)).
    """
    gm = ref.fit_gap_model(arrays, members, scratch=scratch, **ref.gap_model_settings("split_residual"))
    split = gm.residual
    bulk = split.bulk(arrays)
    out = []
    for c in range(3):
        rr, cc = split.rows[c], split.cols[c]
        order = np.argsort(cc, kind="stable")
        m = np.zeros(len(rr), dtype=np.float64)
        k = np.zeros(len(rr), dtype=np.int64)
        n_times = arrays[c].shape[1]
        for t0 in range(0, n_times, 512):
            i0, i1 = np.searchsorted(cc[order], [t0, t0 + 512])
            if i1 == i0:
                continue
            idx = order[i0:i1]
            blk = bulk[c][:, t0:t0 + 512]
            mean = ref._neighbour_mean(gm.matrix, blk)
            count = gm.matrix @ np.isfinite(blk).astype(np.float32)
            m[idx] = mean[rr[idx], cc[idx] - t0]
            k[idx] = np.rint(count[rr[idx], cc[idx] - t0]).astype(np.int64)
        z = split.values[c].astype(np.float64)
        r = split.residual[c].astype(np.float64)
        has = k > 0
        expect = z - gm.beta[c][rr].astype(np.float64) * m
        if has.any() and np.abs(expect[has] - r[has]).max() > 1e-3:
            raise AssertionError("residual of the form and recomputed residual disagree")
        out.append({"site": rr, "t": cc, "z": z, "r": r, "m": m, "n_nb": k})
    return gm, out


def block_sums(pairs, block_of_site, n_blocks=N_BLOCKS):
    """Sufficient statistics of the slope per component class, variant and block.

    Returns dict class -> variant -> float64 (n_blocks, 6): n, sum m, sum r,
    sum m^2, sum m r, sum r^2."""
    out = {}
    for cls, comps in CLASSES.items():
        out[cls] = {}
        for v in VARIANTS:
            s = np.zeros((n_blocks, 6))
            for c in comps:
                p = pairs[c]
                keep = p["n_nb"] > 0
                if v == "noclip":
                    keep &= np.abs(p["z"]) < ns.Z_CLIP
                elif v == "small_m":
                    keep &= np.abs(p["m"]) <= SMALL_M
                b = block_of_site[p["site"][keep]]
                m, r = p["m"][keep], p["r"][keep]
                for j, w in enumerate((np.ones_like(m), m, r, m * m, m * r, r * r)):
                    s[:, j] += np.bincount(b, weights=w, minlength=n_blocks)
            out[cls][v] = s
    return out


def slope_of(s):
    """OLS slope (with intercept) from summed statistics (n, sm, sr, smm, smr, srr)."""
    n, sm, sr, smm, smr = s[0], s[1], s[2], s[3], s[4]
    if n < 3:
        return float("nan")
    sxx = smm - sm * sm / n
    return float((smr - sm * sr / n) / sxx) if sxx > 0 else float("nan")


def slope_jackknife(units):
    """Pooled slope and delete-one-unit jackknife standard error.

    units : float (n_units, 6) summed statistics per unit (rows with n = 0 are ignored)."""
    units = np.asarray(units, dtype=np.float64)
    units = units[units[:, 0] > 0]
    total = units.sum(axis=0)
    b = slope_of(total)
    g = len(units)
    if g < 2:
        return b, float("nan"), int(total[0]) if g else 0, g
    loo = np.array([slope_of(total - u) for u in units])
    se = float(np.sqrt((g - 1) / g * ((loo - loo.mean()) ** 2).sum()))
    return b, se, int(total[0]), g


def classify(upper, b_add, b_b):
    """The rule of T010 on the upper end of the 95 % interval of b_data."""
    gap = b_b - b_add
    if upper < b_add + 0.25 * gap:
        return "additive"
    if upper > b_add + 0.5 * gap:
        return "multiplicative"
    return "mixed"


# ---------------------------------------------------------------------------
# synthetic noise
# ---------------------------------------------------------------------------

def ar1_rows(n_rows, n_times, width, rng):
    """Unit-variance first-order autoregressive series, e-folding time 1.5 x width grid times
    (the review's colouring), float64 (n_rows, n_times)."""
    rho = float(np.exp(-1.0 / (1.5 * max(1, int(width)))))
    burn = max(200, int(30 * width))
    e = rng.standard_normal((n_rows, n_times + burn))
    x = signal.lfilter([np.sqrt(1.0 - rho * rho)], [1.0, -rho], e, axis=1)
    return x[:, burn:]


def student_scale(df, shape, rng):
    return np.sqrt(df / rng.chisquare(df, size=shape))


class OwnModels:
    """The review's models A, B, C, D (and mixtures of A and B) on a large network."""

    def __init__(self, xyz):
        self.weights = [chk.kernel_weights(xyz, L).tocsr() for L in LENGTHS_KM]
        self.own_share = 1.0 - sum(SHARES)
        self.n_sites = len(xyz)

    def component(self, model, n_times, width, rng, out, mix_rows=None):
        """One component of the complete field into `out` (n_sites, n_times) float32."""
        g = [(np.sqrt(s) * ar1_rows(W.shape[1], n_times, width, rng)).astype(np.float32)
             for W, s in zip(self.weights, SHARES)]
        df = {"A": 3.0, "A8": 8.0, "B8": 8.0, "B3": 3.0}.get(model, 8.0)
        for r0 in range(0, self.n_sites, ROWS):
            r1 = min(r0 + ROWS, self.n_sites)
            shared = sum(np.asarray(W[r0:r1] @ gk, dtype=np.float64) for W, gk in zip(self.weights, g))
            own = np.sqrt(self.own_share) * ar1_rows(r1 - r0, n_times, width, rng)
            sc = student_scale(df, (r1 - r0, n_times), rng)
            if model in ("A", "A8"):
                x = shared + own * sc
            elif model in ("B8", "B3"):
                x = (shared + own) * sc
            elif model == "C":
                nb = n_times // (2 * width) + 1
                scb = student_scale(3.0, (r1 - r0, nb), rng)
                x = shared + own * np.repeat(scb, 2 * width, axis=1)[:, :n_times]
            elif model == "D":
                x = shared + own
                x = x / _safe(ref.robust_sd_rows(x))[:, None]
                bad = rng.random(x.shape) < GROSS_RATE
                size = rng.uniform(3.0, 8.0, x.shape) * np.where(rng.random(x.shape) < 0.5, -1.0, 1.0)
                x = np.where(bad, size, x)
            elif model.startswith("MIX"):
                isb = mix_rows[r0:r1][:, None]
                x = np.where(isb, (shared + own) * sc, shared + own * sc)
            else:
                raise ValueError("unknown model %r" % model)
            x = x / _safe(ref.robust_sd_rows(x))[:, None]
            out[r0:r1] = np.clip(x, -ns.Z_CLIP, ns.Z_CLIP)
        return out


def _safe(sd):
    return np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)


def mix_fraction(model):
    return float(model[3:])


def synthetic_field(model, field, seed, lag, n_times, width, step, xyz, masks, work, cache):
    """One synthetic field on the coverage `masks` (three bool arrays); NaN outside."""
    n_sites = len(xyz)
    out = [work.array("syn%d" % c, (n_sites, n_times)) for c in range(3)]
    if model in ("M2", "M5"):
        if "check" not in cache:
            cache["check"] = chk.NoiseModel(xyz, list(LENGTHS_KM), list(SHARES), 0.0, "student", 3.0)
        rng = np.random.default_rng(ref.check_seed([seed, chk.FIELD_STREAM, field, lag]))
        offsets = None
        if model == "M5":
            offsets = (OFFSET_RATE_PER_YEAR * step / ref.DAYS_PER_YEAR, list(OFFSET_HEIGHTS),
                       np.random.default_rng(ref.check_seed([seed, chk.OFFSET_STREAM, field, lag])))
        for c in range(3):
            out[c][:] = cache["check"].component(n_times, width, rng, offsets=offsets)
    else:
        if "own" not in cache:
            cache["own"] = OwnModels(xyz)
        rng = np.random.default_rng(ref.check_seed([seed, OWN_STREAM, field, lag]))
        mix_rows = None
        if model.startswith("MIX"):
            mix_rows = np.random.default_rng(ref.check_seed([seed, MIX_STREAM, field, lag])).random(n_sites) \
                < mix_fraction(model)
        for c in range(3):
            cache["own"].component(model, n_times, width, rng, out[c], mix_rows)
    for c in range(3):
        for r0 in range(0, n_sites, 4096):
            blk = np.asarray(out[c][r0:r0 + 4096])
            out[c][r0:r0 + 4096] = np.where(np.asarray(masks[c][r0:r0 + 4096]), blk, np.float32(np.nan))
    return out


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def _geometry(run_obj):
    sites = run_obj.sites
    members = ns.neighbourhood_members(sites.xyz, *ns.NEIGHBOURHOODS["regional"])
    blocks = site_blocks(sites.lat, sites.lon)
    return members, blocks


def _mask_cache(run_obj, out_lag, work):
    path = [os.path.join(out_lag, "mask_%s.npy" % c) for c in ns.COMPONENTS]
    if all(os.path.isfile(p) for p in path):
        masks = [np.load(p, mmap_mode="r") for p in path]
        if masks[0].shape == (run_obj.sites.n_sites, run_obj.n_keep):
            return masks
    masks = run_obj.masks(work)
    for p, m in zip(path, masks):
        np.save(p, np.asarray(m))
    return [np.load(p, mmap_mode="r") for p in path]


def _summary(sums):
    return {cls: {v: dict(zip(("b", "se", "n_values", "n_units"), slope_jackknife(s))) for v, s in d.items()}
            for cls, d in sums.items()}


def cmd_synthetic(args):
    t_start = time.time()
    run_obj = Run(args.run, args.lag)
    out_lag = os.path.join(args.out, "lag%d" % args.lag)
    os.makedirs(out_lag, exist_ok=True)
    work = chk.Workspace(os.path.join(args.out, "tmp", "%s_%d" % (args.model, args.lag)))
    try:
        masks = _mask_cache(run_obj, out_lag, work)
        members, blocks = _geometry(run_obj)
        xyz = run_obj.sites.xyz
        n_times = run_obj.n_keep
        scratch = work.array("scratch", (len(xyz), n_times))
        cache = {}
        per_field, extra = [], []
        for f in range(args.first_field, args.first_field + args.fields):
            t0 = time.time()
            field = synthetic_field(args.model, f, args.seed, args.lag, n_times, run_obj.width, run_obj.step,
                                    xyz, masks, work, cache)
            gm, pairs = residual_pairs(field, members, scratch)
            per_field.append(block_sums(pairs, blocks))
            extra.append({"field": f, "moved": [int(len(p["r"])) for p in pairs],
                          "valid": [int(np.isfinite(np.asarray(a)).sum()) for a in field],
                          "seconds": round(time.time() - t0, 1)})
            print("%s lag %d field %d: %.0f s" % (args.model, args.lag, f, time.time() - t0), flush=True)
            del field, gm, pairs
    finally:
        work.close()
    arrays = {"%s|%s" % (cls, v): np.stack([pf[cls][v] for pf in per_field]) for cls in CLASSES for v in VARIANTS}
    tag = "%s_f%d-%d" % (args.model, args.first_field, args.first_field + args.fields - 1)
    np.savez(os.path.join(out_lag, "syn_%s.npz" % tag), **arrays)
    info = {"version": VERSION, "kind": "synthetic", "model": args.model, "lag": args.lag, "seed": args.seed,
            "fields": list(range(args.first_field, args.first_field + args.fields)), "n_times": n_times,
            "width": run_obj.width, "step": run_obj.step, "n_blocks": N_BLOCKS, "per_field": extra,
            "summary": _summary({cls: {v: arrays["%s|%s" % (cls, v)].reshape(-1, 6) for v in VARIANTS}
                                 for cls in CLASSES}),
            "seconds": round(time.time() - t_start, 1)}
    chk_json(os.path.join(out_lag, "syn_%s.json" % tag), info)
    print(json.dumps(info["summary"], indent=1))


def cmd_data(args):
    t_start = time.time()
    run_obj = Run(args.run, args.lag)
    out_lag = os.path.join(args.out, "lag%d" % args.lag)
    os.makedirs(out_lag, exist_ok=True)
    work = chk.Workspace(os.path.join(args.out, "tmp", "data_%d" % args.lag))
    try:
        members, blocks = _geometry(run_obj)
        field = run_obj.values(work)
        scratch = work.array("scratch", field[0].shape)
        gm, pairs = residual_pairs(field, members, scratch)
        sums = block_sums(pairs, blocks)
        valid = [int(np.isfinite(np.asarray(a)).sum()) for a in field]
        beta = {c: [float(np.percentile(gm.beta[i][gm.beta[i] != 0], q)) for q in (10, 50, 90)]
                for i, c in enumerate(ns.COMPONENTS)}
    finally:
        work.close()
    np.savez(os.path.join(out_lag, "data.npz"), **{"%s|%s" % (cls, v): sums[cls][v] for cls in CLASSES
                                                    for v in VARIANTS})
    info = {"version": VERSION, "kind": "data", "lag": args.lag, "n_times": run_obj.n_keep,
            "last_grid_time_mjd": int(run_obj.grid[-1]), "cutoff_mjd": CUTOFF_MJD,
            "window_end_days": window_end_days(args.run, args.lag), "n_sites": run_obj.sites.n_sites,
            "valid": valid, "moved": [int(len(p["r"])) for p in pairs], "beta_p10_p50_p90": beta,
            "n_blocks": N_BLOCKS, "summary": _summary(sums), "seconds": round(time.time() - t_start, 1)}
    chk_json(os.path.join(out_lag, "data.json"), info)
    print(json.dumps(info["summary"], indent=1))


def chk_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, allow_nan=True)


def load_synthetic(out_lag, model):
    """All stored fields of a model at one lag: dict "cls|variant" -> (n_fields, n_blocks, 6)."""
    parts, fields = [], set()
    for name in sorted(os.listdir(out_lag)):
        if name.startswith("syn_%s_f" % model) and name.endswith(".npz"):
            with open(os.path.join(out_lag, name[:-4] + ".json"), encoding="utf-8") as f:
                fl = json.load(f)["fields"]
            if fields & set(fl):
                raise ValueError("field numbers stored twice for %s in %s" % (model, out_lag))
            fields |= set(fl)
            parts.append(dict(np.load(os.path.join(out_lag, name))))
    if not parts:
        return None, 0
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}, len(fields)


def cmd_judge(args):
    rows, result = [], {}
    for lag in args.lags:
        out_lag = os.path.join(args.out, "lag%d" % lag)
        models = {}
        for name in sorted(os.listdir(out_lag)):
            if name.startswith("syn_") and name.endswith(".npz"):
                models.setdefault(name[4:].split("_f")[0], None)
        stats = {}
        for model in models:
            arr, nf = load_synthetic(out_lag, model)
            stats[model] = {"n_fields": nf}
            for cls in CLASSES:
                for v in VARIANTS:
                    stats[model]["%s|%s" % (cls, v)] = slope_jackknife(arr["%s|%s" % (cls, v)].reshape(-1, 6))
        data = None
        if os.path.isfile(os.path.join(out_lag, "data.npz")):
            d = np.load(os.path.join(out_lag, "data.npz"))
            data = {k: slope_jackknife(d[k]) for k in d.files}
        result[lag] = {"synthetic": stats, "data": data, "class": {}}
        for cls in CLASSES:
            key = "%s|main" % cls
            add = [stats[m][key][0] for m in ADDITIVE if m in stats]
            if len(add) != len(ADDITIVE) or "B8" not in stats:
                continue
            b_add, b_b = max(add), stats["B8"][key][0]
            entry = {"b_add": b_add, "b_add_model": [m for m in ADDITIVE if stats[m][key][0] == b_add][0],
                     "b_B8": b_b, "limit_additive": b_add + 0.25 * (b_b - b_add),
                     "limit_multiplicative": b_add + 0.5 * (b_b - b_add),
                     "separation_B8_M2_in_se": (b_b - stats["M2"][key][0]) /
                     np.hypot(stats["B8"][key][1], stats["M2"][key][1])}
            if data is not None:
                b, se = data[key][0], data[key][1]
                entry.update({"b_data": b, "se_data": se, "upper95": b + 1.96 * se,
                              "class": classify(b + 1.96 * se, b_add, b_b)})
                mixes = sorted((mix_fraction(m), stats[m][key][0]) for m in stats if m.startswith("MIX"))
                if entry["class"] == "mixed" and mixes:
                    fx = [0.0] + [f for f, _ in mixes] + [1.0]
                    bx = [stats["A8"][key][0] if "A8" in stats else b_add] + [x for _, x in mixes] + [b_b]
                    entry["mix_fraction_upper"] = float(np.interp(b + 1.96 * se, bx, fx))
                    entry["mix_fraction_point"] = float(np.interp(b, bx, fx))
            result[lag]["class"][cls] = entry
        for model, st in sorted(stats.items()):
            for cls in CLASSES:
                rows.append([lag, model, st["n_fields"], cls] + ["%.4f %.4f" % st["%s|%s" % (cls, v)][:2]
                                                                 for v in VARIANTS])
        if data is not None:
            for cls in CLASSES:
                rows.append([lag, "data", 1, cls] + ["%.4f %.4f" % data["%s|%s" % (cls, v)][:2] for v in VARIANTS])
    with open(os.path.join(args.out, "T010_table.csv"), "w", encoding="utf-8") as f:
        f.write("lag,model,fields,class," + ",".join("b_se_%s" % v for v in VARIANTS) + "\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    chk_json(os.path.join(args.out, "T010_result.json"),
             json.loads(json.dumps(result, default=lambda o: float(o) if np.isscalar(o) else list(o))))
    for r in rows:
        print(*r, sep="\t")
    for lag in result:
        for cls, e in result[lag]["class"].items():
            print(lag, cls, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("synthetic", "data", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--run", default=RUN_DEFAULT)
        p.add_argument("--out", default=OUT_DEFAULT)
        if name == "judge":
            p.add_argument("--lags", default="7,30,120")
        else:
            p.add_argument("--lag", type=int, required=True)
        if name == "synthetic":
            p.add_argument("--model", required=True)
            p.add_argument("--fields", type=int, default=10)
            p.add_argument("--first-field", type=int, default=0)
            p.add_argument("--seed", type=int, default=1010)
    args = ap.parse_args(argv)
    if args.cmd == "judge":
        args.lags = [int(x) for x in args.lags.split(",")]
    {"synthetic": cmd_synthetic, "data": cmd_data, "judge": cmd_judge}[args.cmd](args)


if __name__ == "__main__":
    main()
