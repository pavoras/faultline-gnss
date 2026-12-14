"""Seasonal noise scale of the site fields (Line A revision 1; decision D024, point 1).

The scale of the per-station stage (design 1.6) is constant within a
calendar year. Where the noise of a site is larger in one season than in
another (snow and ice on antennas in winter, the wet troposphere in summer),
z has a larger spread in that season, and the network statistics exceed a
given level more often there. This module estimates, per site and
component, a factor f(t) by which the spread of the site's values at the
time of year of t differs from their spread over the whole year, and
divides the values by it:

    z'(t) = clip(z(t) / f(t), -8, 8).

Estimate (`seasonal_factors`)
-----------------------------
* The year is divided into N_BINS = 12 bins with centres at
  (j + 0.5) * 365.25 / 12 days of the year (the phase of a day is its day of
  the year, scaled to a year of 365.25 days). A value belongs to bin j if
  its phase lies within HALF_WIDTH_DAYS (one bin spacing, 30.4 days) of the
  centre, circularly, so every bin is two months wide and every value lies
  in two bins.
* For the values of calendar year y the factor of bin j is
      F_y(j) = rsd(values in bin j, years other than y)
               / rsd(all values, years other than y),
  rsd = 1.4826 x median absolute deviation about the median (leave one
  year out). The values of year y never enter the factor that scales them,
  so a transient, however large, cannot lower its own z through this factor;
  it can lower the z of other years in the same season, by its share of the
  bin's values.
* A bin with fewer than MIN_BIN_VALUES values or with values from fewer than
  MIN_BIN_YEARS distinct years (both counted without year y) gets F = 1 (no
  correction there); F is clipped to FACTOR_LIMITS.
* Between bin centres log F is interpolated linearly in phase (circularly).
* A row with values in fewer than MIN_BIN_YEARS + 1 calendar years is left
  unchanged (F = 1 everywhere).

What it does not do
-------------------
* It models the spread of each site on its own. Noise that neighbouring
  sites share more in one season than in another (a shared part whose
  correlation changes with the season) is not corrected; it shows as a
  seasonal change of the spread of a neighbourhood mean after the
  correction (diagnostic `scripts/lineA_seasonal_diag.py`).
* Anything that recurs in the same season in most years is treated as
  noise and scaled down with it, signal included. A transient that occurs
  once in a season is in other years' factors only by its share of the
  bin's values (about one year in the number of years of the record).
* Its resolution in the year is about two months: a sharp change of the
  spread (e.g. a step at the start of December) is smoothed over about a
  month on either side, and is only partly corrected near the step.
* It is meaningful only at lags whose kernel support (3 lag) is short
  against a year; the network stage applies it up to a largest lag
  (default 60 days) and leaves longer lags unchanged.
* The mean seasonal motion is removed from the positions in the station
  stage (design 1.1a); this module concerns the spread only.

Second layer: the network statistic (`statistic_factors`, `scale_statistic`)
-------------------------------------------------------------------------
The site scale fixes the spread of each site's bulk, not its tails, and
not noise that neighbouring sites share more in one season. The second
layer scales the coherence statistic of each neighbourhood (each stream's
value of C1 or C2 at each centre and grid time) by the same kind of
leave-one-year-out factor, with the spread replaced by an upper quantile:
    G_y(j) = q(values in bin j, years other than y) / q(all values, years other than y),
q = the STAT_QUANTILE (0.99) quantile of the statistic (its upper tail:
for C1, which is never negative, that is the quantile of |C1|; C2 is
centred, and only its upper tail enters a ranking). A bin needs
STAT_MIN_BIN_VALUES values from MIN_BIN_YEARS other years; a quantile that
is not positive gives G = 1; G is clipped to STAT_FACTOR_LIMITS (wider than
the site limits, because C1 and C2 grow with the square of z). Detection,
thresholds and ranking then use statistic / G. Values of one neighbourhood
are serially dependent over the kernel support (3 lag), so a bin holds
fewer independent values than its count; the quantile of a bin at long
lags rests on few independent excursions.

The module holds only functions on arrays.
"""
import numpy as np

N_BINS = 12
YEAR_DAYS = 365.25
BIN_SPACING_DAYS = YEAR_DAYS / N_BINS
HALF_WIDTH_DAYS = BIN_SPACING_DAYS
MIN_BIN_VALUES = 30
MIN_BIN_YEARS = 3
FACTOR_LIMITS = (0.5, 3.0)
MAX_LAG_DEFAULT = 60
STAT_QUANTILE = 0.99
STAT_MIN_BIN_VALUES = 100
STAT_FACTOR_LIMITS = (0.2, 5.0)
STAT_VARIANTS = ("none", "neighbourhood")
Z_CLIP = 8.0
SEASONAL_VARIANTS = ("none", "site")
RULES = ("leave-one-year-out ratio of robust spreads (1.4826 MAD) per site and component; %d bins of two months "
         "(centres every %.4f days of a 365.25-day year, half width %.4f days, circular); a bin needs %d values from "
         "%d years without the year scaled, else factor 1; factor clipped to [%g, %g]; log factor interpolated "
         "linearly between bin centres; rows with values in fewer than %d years unchanged; z / factor clipped at "
         "+-%g" % (N_BINS, BIN_SPACING_DAYS, HALF_WIDTH_DAYS, MIN_BIN_VALUES, MIN_BIN_YEARS, FACTOR_LIMITS[0],
                   FACTOR_LIMITS[1], MIN_BIN_YEARS + 1, Z_CLIP))
STAT_RULES = ("leave-one-year-out ratio of the %g quantile of the statistic per neighbourhood centre and "
              "stream; the bins of the site scale; a bin needs %d values from %d years without the year scaled, "
              "and a positive quantile, else factor 1; factor clipped to [%g, %g]; log factor interpolated "
              "linearly; statistic / factor" % (STAT_QUANTILE, STAT_MIN_BIN_VALUES, MIN_BIN_YEARS,
                                                 STAT_FACTOR_LIMITS[0], STAT_FACTOR_LIMITS[1]))

_MJD_EPOCH = np.datetime64("1858-11-17", "D")


def check_variant(variant):
    if variant not in SEASONAL_VARIANTS:
        raise ValueError("unknown seasonal variant %r (one of %s)" % (variant, ", ".join(SEASONAL_VARIANTS)))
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


def _upper(a):
    return float(np.quantile(a, STAT_QUANTILE))


SITE_RULE = {"spread": _rsd, "min_values": MIN_BIN_VALUES, "limits": FACTOR_LIMITS}
STAT_RULE = {"spread": _upper, "min_values": STAT_MIN_BIN_VALUES, "limits": STAT_FACTOR_LIMITS}


def bin_factors(values, years, members, leave_out=None, rule=SITE_RULE):
    """Factors of the N_BINS bins from one row's valid values.

    values : float (n,), finite; years : int (n,); members : bool (N_BINS, n)
    leave_out : a year whose values are not used, or None (all values)
    Returns float64 (N_BINS,): rsd(bin) / rsd(all), 1 where the bin has too
    few values or years or the spread is zero; clipped to FACTOR_LIMITS.
    """
    spread, min_values = rule["spread"], rule["min_values"]
    keep = np.ones(len(values), dtype=bool) if leave_out is None else (years != leave_out)
    out = np.ones(N_BINS)
    if keep.sum() < min_values:
        return out
    whole = spread(values[keep])
    if not whole > 0:
        return out
    for j in range(N_BINS):
        sel = members[j] & keep
        if sel.sum() < min_values or len(np.unique(years[sel])) < MIN_BIN_YEARS:
            continue
        s = spread(values[sel])
        if s > 0:
            out[j] = s / whole
    return np.clip(out, *rule["limits"])


def interpolate(factors, phase):
    """Factor at each phase: log F interpolated linearly between bin centres (circular)."""
    u = np.asarray(phase, dtype=np.float64) / BIN_SPACING_DAYS - 0.5
    j0 = np.floor(u).astype(np.int64)
    w = u - j0
    lf = np.log(np.asarray(factors, dtype=np.float64))
    return np.exp((1.0 - w) * lf[j0 % N_BINS] + w * lf[(j0 + 1) % N_BINS])


def seasonal_factors(row, grid, rule=SITE_RULE):
    """Leave-one-year-out factor f(t) of one row (one site and component).

    row : float (n_times,), NaN where invalid; grid : int MJD (n_times,)
    Returns (f float64 (n_times,), NaN where the row is NaN; info dict with
    `years` (calendar years with values), `applied` (False: too few years,
    f = 1), `bins_set` (mean number of bins per year with a factor from data)).
    """
    row = np.asarray(row, dtype=np.float64)
    years_all, phase_all = year_and_phase(grid)
    v = np.isfinite(row)
    f = np.full(len(row), np.nan)
    years = np.unique(years_all[v])
    info = {"years": int(len(years)), "applied": False, "bins_set": 0.0}
    if not v.any():
        return f, info
    if len(years) < MIN_BIN_YEARS + 1:
        f[v] = 1.0
        return f, info
    vals, yrs, ph = row[v], years_all[v], phase_all[v]
    members = bin_membership(ph)
    out = np.empty(len(vals))
    set_counts = []
    for y in years:
        F = bin_factors(vals, yrs, members, leave_out=y, rule=rule)
        set_counts.append(int((F != 1.0).sum()))
        sel = yrs == y
        out[sel] = interpolate(F, ph[sel])
    f[v] = out
    info.update(applied=True, bins_set=float(np.mean(set_counts)))
    return f, info


def apply(rows, grid, out=None, row_mask=None):
    """Seasonally scaled copy of a field component: rows / f, clipped at +-Z_CLIP.

    rows : float array (n_rows, n_times) (memory maps allowed), NaN = invalid
    out : array of the same shape to write into (default: a new float32 array)
    row_mask : bool (n_rows,) rows to scale; the others are copied unchanged
        (None: all rows)
    Returns (out, summary dict: rows scaled, rows left unchanged for too few
    years, median and 5th/95th percentiles of the factors applied).
    """
    n_rows = rows.shape[0]
    if out is None:
        out = np.empty(rows.shape, dtype=np.float32)
    grid = np.asarray(grid, dtype=np.int64)
    scaled = short = 0
    sample = []
    for i in range(n_rows):
        r = np.asarray(rows[i], dtype=np.float64)
        if (row_mask is not None and not row_mask[i]) or not np.isfinite(r).any():
            out[i] = r
            continue
        f, info = seasonal_factors(r, grid)
        if info["applied"]:
            scaled += 1
            fv = f[np.isfinite(f)]
            sample.append(fv[:: max(1, len(fv) // 50)])
        else:
            short += 1
        with np.errstate(invalid="ignore"):
            out[i] = np.clip(r / f, -Z_CLIP, Z_CLIP)
    s = np.concatenate(sample) if sample else np.zeros(0)
    summary = {"rows_scaled": scaled, "rows_too_few_years": short,
               "factor_p05_p50_p95": [float(x) for x in np.percentile(s, [5, 50, 95])] if len(s) else None}
    return out, summary


def check_stat_variant(variant):
    if variant not in STAT_VARIANTS:
        raise ValueError("unknown statistic seasonal variant %r (one of %s)" % (variant, ", ".join(STAT_VARIANTS)))
    return variant


def statistic_factors(row, grid):
    """Leave-one-year-out factor of one neighbourhood's statistic (second
    layer): `seasonal_factors` with the upper-quantile rule."""
    return seasonal_factors(row, grid, rule=STAT_RULE)


def scale_statistic(values, grid):
    """Factors G (n_rows, n_times) of a dense statistic (NaN = no value);
    1 where a row has too few years. Returns (G float64, summary dict)."""
    values = np.asarray(values)
    G = np.ones(values.shape)
    scaled = short = 0
    for i in range(values.shape[0]):
        r = np.asarray(values[i], dtype=np.float64)
        if not np.isfinite(r).any():
            continue
        f, info = statistic_factors(r, grid)
        if info["applied"]:
            scaled += 1
            ok = np.isfinite(f)
            G[i, ok] = f[ok]
        else:
            short += 1
    return G, {"rows_scaled": scaled, "rows_too_few_years": short}
