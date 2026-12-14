"""Seasonal scales of Line A (revision 1; decision D024, point 1).

Two layers, each switched on separately by the network stage.

Layer 1, the site field (`seasonal_factors`, `apply`)
-----------------------------------------------------
The scale of the per-station stage (design 1.6) is constant within a
calendar year. Where the noise of a site is larger in one season than in
another (snow and ice on antennas in winter, the wet troposphere in summer),
z has a larger spread in that season, and the network statistics exceed a
given level more often there. Layer 1 estimates, per site and component, a
factor f(t) by which the spread of the site's values at the time of year of
t differs from their spread over the whole record, and divides by it:

    z'(t) = clip(z(t) / f(t), -8, 8).

Layer 2, the network statistic pooled over the region (`pooled_factor`)
------------------------------------------------------------------------
Noise that neighbouring sites share more in one season than in another
raises the coherence statistics in that season even after layer 1. Layer 2
estimates one factor G(t) per stream (neighbourhood kind x statistic) and
lag from the values of the statistic pooled over all neighbourhoods of the
region (all centre sites), and divides every neighbourhood's value by it.
Because it is pooled, a transient in one neighbourhood moves it only by its
share of the pooled values, and every neighbourhood of the region is scaled
alike.

Time of year, bins and knots (both layers)
------------------------------------------
* The phase of a day is its day of the year scaled to a year of 365.25 days;
  the season time is s = 365.25 (year - 1970) + phase, a continuous time
  that runs at the calendar rate.
* The year has N_BINS = 12 bins, centres at (j + 0.5) * 365.25 / 12 days of
  the year, each two months wide (half width one spacing of 30.44 days,
  circular), so every value lies in two bins.
* The factor is estimated at knots, the occurrences of the bin centres in
  season time, s_m = (m + 0.5) * 30.44 days, bin j = m mod 12, and its log
  is interpolated linearly in season time between adjacent knots. There is
  no jump at the turn of a calendar year.
* Leave-out by time distance: the estimate at knot m uses no value whose
  season time lies within LEAVE_OUT_SPACINGS (7.5) spacings (228 days) of
  s_m, neither in the bin (numerator) nor in the whole (denominator). A
  value at t is scaled from the two knots around t, each within one spacing
  of t, so no value within 228 - 30.44 = 198 days (more than half a year)
  of t enters the factor at t: a transient shorter than that cannot scale
  itself, at the turn of the year as anywhere else. The window removes
  exactly the occurrence of bin j around s_m and no other occurrence of it.

Estimates
---------
* Layer 1, per row (site and component): F(m) = rsd(bin j values outside
  the window) / rsd(all values outside the window), rsd = 1.4826 x median
  absolute deviation. A knot needs MIN_BIN_VALUES values in the bin from
  MIN_BIN_YEARS occurrences of the bin and MIN_BIN_VALUES values in all,
  else F = 1; F is clipped to FACTOR_LIMITS. A row with values in fewer
  than MIN_BIN_YEARS + 1 calendar years is left unchanged.
* Layer 2, per stream: G(m) = q90(pooled values of bin j outside the
  window) / q90(all pooled values outside the window), q90 = the 0.9
  quantile (inverted empirical distribution), a bulk-robust level: it is
  set by many values, not by the few largest ones. A knot needs
  STAT_MIN_BIN_VALUES pooled values in the bin from MIN_BIN_YEARS
  occurrences and positive quantiles, else G = 1 (counted in the summary);
  G is clipped to STAT_FACTOR_LIMITS (clip hits counted). Detection and
  ranking use statistic / G.
* The summaries record the knots set from data, the knots without enough
  values, the clip hits and quantiles of the factors applied.

What it does not do
-------------------
* Anything that recurs in the same season in most years is treated as
  noise and scaled down with it, signal included (one occurrence enters the
  factors of the other years by about one over the number of years).
* Layer 1 corrects the bulk of each site's values, not a heavier tail in
  one season; layer 2 corrects what the whole region shares, not a single
  neighbourhood's own seasonal tail.
* Resolution about two months: a sharp change of the spread is smoothed
  over about a month on either side.
* Meaningful only at lags whose kernel support (3 lag) is short against a
  year; the network stage applies both layers up to a largest lag (default
  60 days).
* The factors come from the whole record given, so a run with a later end
  date changes the scaled values of earlier years.
* The mean seasonal motion is removed in the station stage (design 1.1a);
  this module concerns the spread only.

The module holds only functions on arrays.
"""
import math

import numpy as np

N_BINS = 12
YEAR_DAYS = 365.25
BIN_SPACING_DAYS = YEAR_DAYS / N_BINS
HALF_WIDTH_DAYS = BIN_SPACING_DAYS
LEAVE_OUT_SPACINGS = 7.5
MIN_BIN_VALUES = 30
MIN_BIN_YEARS = 3
FACTOR_LIMITS = (0.5, 3.0)
MAX_LAG_DEFAULT = 60
STAT_QUANTILE = 0.9
STAT_MIN_BIN_VALUES = 1000
STAT_FACTOR_LIMITS = (0.25, 4.0)
STAT_VARIANTS = ("none", "region")
Z_CLIP = 8.0
SEASONAL_VARIANTS = ("none", "site")
_EPS = 1e-9
RULES = ("ratio of robust spreads (1.4826 MAD) per site and component at knots every %.4f days of season time "
         "(bins of two months, circular), leaving out every value within %g spacings of the knot; a knot needs %d "
         "values from %d occurrences of its bin, else factor 1; factor clipped to [%g, %g]; log factor interpolated "
         "linearly between knots; rows with values in fewer than %d years unchanged; z / factor clipped at +-%g"
         % (BIN_SPACING_DAYS, LEAVE_OUT_SPACINGS, MIN_BIN_VALUES, MIN_BIN_YEARS, FACTOR_LIMITS[0],
            FACTOR_LIMITS[1], MIN_BIN_YEARS + 1, Z_CLIP))
STAT_RULES = ("ratio of the %g quantiles of the statistic pooled over the region's neighbourhoods, per stream, "
              "at the knots of the site scale, leaving out every value within %g spacings of the knot; a knot "
              "needs %d pooled values from %d occurrences of its bin and positive quantiles, else factor 1; "
              "factor clipped to [%g, %g]; log factor interpolated linearly; statistic / factor"
              % (STAT_QUANTILE, LEAVE_OUT_SPACINGS, STAT_MIN_BIN_VALUES, MIN_BIN_YEARS,
                 STAT_FACTOR_LIMITS[0], STAT_FACTOR_LIMITS[1]))

_MJD_EPOCH = np.datetime64("1858-11-17", "D")


def check_variant(variant):
    if variant not in SEASONAL_VARIANTS:
        raise ValueError("unknown seasonal variant %r (one of %s)" % (variant, ", ".join(SEASONAL_VARIANTS)))
    return variant


def check_stat_variant(variant):
    if variant not in STAT_VARIANTS:
        raise ValueError("unknown statistic seasonal variant %r (one of %s)" % (variant, ", ".join(STAT_VARIANTS)))
    return variant


def year_and_phase(mjd):
    """Calendar year (int64) and phase in days, [0, 365.25), of integer MJDs.

    The phase is (day of the year - 0.5) scaled from the length of that year
    to 365.25 days, so 1 January is near 0 and 31 December near 365.25 in
    common and in leap years.
    """
    days = np.asarray(mjd, dtype=np.int64).astype("timedelta64[D]") + _MJD_EPOCH
    y = days.astype("datetime64[Y]")
    start = y.astype("datetime64[D]")
    length = ((y + np.timedelta64(1, "Y")).astype("datetime64[D]") - start).astype(np.int64)
    doy = (days - start).astype(np.int64)                  # 0-based
    return y.astype(np.int64) + 1970, (doy + 0.5) * YEAR_DAYS / length


def knot_coordinate(mjd):
    """Season time in units of the bin spacing, shifted so that knot m sits at m."""
    y, ph = year_and_phase(mjd)
    return ((y - 1970) * YEAR_DAYS + ph) / BIN_SPACING_DAYS - 0.5


def bin_centres():
    return (np.arange(N_BINS) + 0.5) * BIN_SPACING_DAYS


def bin_membership(phase):
    """bool (N_BINS, n): value within HALF_WIDTH_DAYS of the bin centre (circular)."""
    d = np.abs(np.asarray(phase, dtype=np.float64)[None, :] - bin_centres()[:, None])
    d = np.minimum(d, YEAR_DAYS - d)
    return d <= HALF_WIDTH_DAYS + 1e-9


def _rsd(a):
    m = np.median(a)
    return 1.4826 * float(np.median(np.abs(a - m)))


def _knots(pos):
    return np.arange(int(math.floor(pos.min())), int(math.ceil(pos.max())) + 1)


def _interpolate(knots, logf, pos):
    """exp of log factors at knots interpolated linearly at knot coordinates pos."""
    return np.exp(np.interp(pos, knots.astype(np.float64), logf))


def _new_tally():
    return {"knots": 0, "knots_set": 0, "knots_too_few": 0, "clip_low": 0, "clip_high": 0}


def seasonal_factors(row, grid):
    """Layer-1 factor f(t) of one row (one site and component).

    row : float (n_times,), NaN where invalid; grid : int MJD (n_times,)
    Returns (f float64 (n_times,), NaN where the row is NaN; info dict with
    `years` (calendar years with values), `applied` (False: too few years,
    f = 1) and the knot tally: `knots`, `knots_set` (from data, factor not
    1), `knots_too_few` (too few values or occurrences), `clip_low`,
    `clip_high` (knots at a limit)).
    """
    row = np.asarray(row, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.int64)
    v = np.isfinite(row)
    f = np.full(len(row), np.nan)
    info = {"years": 0, "applied": False, **_new_tally()}
    if not v.any():
        return f, info
    years = np.unique(year_and_phase(grid[v])[0])
    info["years"] = int(len(years))
    if len(years) < MIN_BIN_YEARS + 1:
        f[v] = 1.0
        return f, info
    vals, pos = row[v], knot_coordinate(grid[v])            # pos ascending with the grid
    knots = _knots(pos)
    logf = np.zeros(len(knots))
    rel = np.mod(pos - knots[0], N_BINS)
    circ = {}
    for j in range(N_BINS):                                 # bin of the knots m with (m - knots[0]) % 12 == j
        d = np.abs(rel - j)
        idx = np.flatnonzero(np.minimum(d, N_BINS - d) <= 1.0 + _EPS)
        circ[j] = (idx, pos[idx], np.round((pos[idx] - knots[0] - j) / N_BINS))
    for i, m in enumerate(knots):
        info["knots"] += 1
        a, b = np.searchsorted(pos, [m - LEAVE_OUT_SPACINGS, m + LEAVE_OUT_SPACINGS], side="left")
        idx, p_bin, occ_bin = circ[i % N_BINS]
        ba, bb = np.searchsorted(p_bin, [m - LEAVE_OUT_SPACINGS, m + LEAVE_OUT_SPACINGS], side="left")
        n_out = len(pos) - (b - a)
        n_bin = len(idx) - (bb - ba)
        n_occ = len(np.unique(np.concatenate([occ_bin[:ba], occ_bin[bb:]]))) if n_bin else 0
        if n_bin < MIN_BIN_VALUES or n_occ < MIN_BIN_YEARS or n_out < MIN_BIN_VALUES:
            info["knots_too_few"] += 1
            continue
        whole = _rsd(np.concatenate([vals[:a], vals[b:]]))
        sb = _rsd(vals[np.concatenate([idx[:ba], idx[bb:]])])
        if not (whole > 0 and sb > 0):
            info["knots_too_few"] += 1
            continue
        F = sb / whole
        if F < FACTOR_LIMITS[0]:
            info["clip_low"] += 1
        elif F > FACTOR_LIMITS[1]:
            info["clip_high"] += 1
        F = min(max(F, FACTOR_LIMITS[0]), FACTOR_LIMITS[1])
        logf[i] = math.log(F)
        info["knots_set"] += 1
    f[v] = _interpolate(knots, logf, pos)
    info["applied"] = True
    return f, info


def new_summary():
    """Accumulator for `apply` over blocks of rows; `finish_summary` makes it a JSON dict."""
    return {"rows_scaled": 0, "rows_too_few_years": 0, **_new_tally(), "_sample": []}


def finish_summary(acc):
    out = {k: v for k, v in acc.items() if not k.startswith("_")}
    s = np.concatenate(acc["_sample"]) if acc["_sample"] else np.zeros(0)
    out["factor_p01_p05_p50_p95_p99"] = ([round(float(x), 4) for x in np.percentile(s, [1, 5, 50, 95, 99])]
                                         if len(s) else None)
    out["factor_min_max"] = [round(float(s.min()), 4), round(float(s.max()), 4)] if len(s) else None
    return out


def apply(rows, grid, out=None, row_mask=None, acc=None):
    """Seasonally scaled copy of a field component: rows / f, clipped at +-Z_CLIP.

    rows : float array (n_rows, n_times) (memory maps allowed), NaN = invalid
    out : array of the same shape to write into (default: a new float32 array)
    row_mask : bool (n_rows,) rows to scale; the others are copied unchanged
        (None: all rows)
    acc : a `new_summary()` accumulator to add to (default: a new one)
    Returns (out, summary dict from `finish_summary`).
    """
    n_rows = rows.shape[0]
    if out is None:
        out = np.empty(rows.shape, dtype=np.float32)
    acc = new_summary() if acc is None else acc
    grid = np.asarray(grid, dtype=np.int64)
    for i in range(n_rows):
        r = np.asarray(rows[i], dtype=np.float64)
        if (row_mask is not None and not row_mask[i]) or not np.isfinite(r).any():
            out[i] = r
            continue
        f, info = seasonal_factors(r, grid)
        if info["applied"]:
            acc["rows_scaled"] += 1
            for k in _new_tally():
                acc[k] += info[k]
            fv = f[np.isfinite(f)]
            acc["_sample"].append(fv[:: max(1, len(fv) // 50)])
        else:
            acc["rows_too_few_years"] += 1
        with np.errstate(invalid="ignore"):
            out[i] = np.clip(r / f, -Z_CLIP, Z_CLIP)
    return out, finish_summary(acc)


def _quantile_excluding(full, excluded, q):
    """The q quantile (inverted empirical distribution: the smallest value x
    with at least ceil(q n) values <= x) of the multiset full minus the
    union of `excluded`; full and every excluded array sorted, each excluded
    array a sub-multiset of full, disjoint from the others. None if empty."""
    n = len(full) - sum(len(e) for e in excluded)
    if n <= 0:
        return None
    k = max(1, int(math.ceil(q * n - 1e-9)))
    lo, hi = 0, len(full) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        x = full[mid]
        c = int(np.searchsorted(full, x, side="right")) - sum(int(np.searchsorted(e, x, side="right"))
                                                              for e in excluded)
        if c >= k:
            hi = mid
        else:
            lo = mid + 1
    return float(full[lo])


def pooled_factor(values, grid):
    """Layer-2 factor G(t) of one stream from its values pooled over all rows.

    values : float (n_rows, n_times), NaN = no value; grid : int MJD (n_times,)
    Returns (G float64 (n_times,), 1 where no knot was set; summary dict:
    knot tally, pooled values, and quantiles of G over the grid times with
    values).
    """
    values = np.asarray(values)
    grid = np.asarray(grid, dtype=np.int64)
    summary = {"pooled_values": 0, **_new_tally()}
    G = np.ones(len(grid))
    has = np.isfinite(values).any(axis=0) if values.size else np.zeros(len(grid), dtype=bool)
    if not has.any():
        summary["G_p01_p05_p50_p95_p99"] = None
        return G, summary
    pos_all = knot_coordinate(grid)
    cols = np.flatnonzero(has)
    pos = pos_all[cols]
    col_vals = [values[:, c][np.isfinite(values[:, c])].astype(np.float64) for c in cols]
    knots = _knots(pos)
    k0 = knots[0]
    # chunk c: columns with knot coordinate in [k0 + c - 0.5, k0 + c + 0.5)
    chunk_of = np.floor(pos - k0 + 0.5).astype(np.int64)
    chunks = [np.sort(np.concatenate([col_vals[i] for i in np.flatnonzero(chunk_of == c)] or [np.zeros(0)]))
              for c in range(len(knots) + 1)]
    full = np.sort(np.concatenate(col_vals))
    summary["pooled_values"] = int(len(full))
    # occurrence m of its bin: columns within one spacing of knot m
    occ = {}
    for m in knots:
        sel = np.flatnonzero(np.abs(pos - m) <= 1.0 + _EPS)
        occ[int(m)] = np.sort(np.concatenate([col_vals[i] for i in sel] or [np.zeros(0)]))
    bin_full = {}
    for j in range(N_BINS):
        ms = [m for m in occ if (m - j) % N_BINS == 0]
        bin_full[j] = (np.sort(np.concatenate([occ[m] for m in ms])) if ms else np.zeros(0),
                       sum(1 for m in ms if len(occ[m])))
    w = int(math.floor(LEAVE_OUT_SPACINGS - 0.5))         # chunks c - w .. c + w lie inside the window
    logg = np.zeros(len(knots))
    for i, m in enumerate(knots):
        summary["knots"] += 1
        j = int(m % N_BINS)
        bf, n_occ = bin_full[j]
        mine = occ[int(m)]
        n_bin = len(bf) - len(mine)
        n_occ_out = n_occ - (1 if len(mine) else 0)
        if n_bin < STAT_MIN_BIN_VALUES or n_occ_out < MIN_BIN_YEARS:
            summary["knots_too_few"] += 1
            continue
        window = [chunks[c] for c in range(max(0, i - w), min(len(chunks), i + w + 1)) if len(chunks[c])]
        q_bin = _quantile_excluding(bf, [mine] if len(mine) else [], STAT_QUANTILE)
        q_all = _quantile_excluding(full, window, STAT_QUANTILE)
        if q_bin is None or q_all is None or not (q_bin > 0 and q_all > 0):
            summary["knots_too_few"] += 1
            continue
        g = q_bin / q_all
        if g < STAT_FACTOR_LIMITS[0]:
            summary["clip_low"] += 1
        elif g > STAT_FACTOR_LIMITS[1]:
            summary["clip_high"] += 1
        g = min(max(g, STAT_FACTOR_LIMITS[0]), STAT_FACTOR_LIMITS[1])
        logg[i] = math.log(g)
        summary["knots_set"] += 1
    G = _interpolate(knots, logg, pos_all)
    gv = G[has]
    summary["G_p01_p05_p50_p95_p99"] = [round(float(x), 4) for x in np.percentile(gv, [1, 5, 50, 95, 99])]
    summary["G_min_max"] = [round(float(gv.min()), 4), round(float(gv.max()), 4)]
    return G, summary
