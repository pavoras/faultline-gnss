"""Per-station stage of the Line A detector (docs/lineA_design.md, section 1).

Each station is treated on its own. The daily position series x_c(d)
(components c = E, N, U; d = integer Modified Julian Day of the daily
solution) is cleaned of isolated gross outliers, a robust rate and seasonal
terms are subtracted from the positions, and for every lag tau of the ladder
the stage gives

    D(t)  kernel value in mm on a time grid common to all stations,
    R(t)  D minus its median over the record,
    z(t)  R divided by a robust, slowly varying scale; clipped to +-8.

Conventions (the places where an off-by-one would hide)
--------------------------------------------------------
* A daily solution is a point at its integer MJD d. A window [a, b) holds the
  days d with a <= d < b. With this reading every window of the design holds
  exactly tau days, for even and for odd tau:

      d2:  with c = t - tau // 2
           before  B = days c - tau .. c - 1
           centre  C = days c       .. c + tau - 1
           after   A = days c + tau .. c + 2 tau - 1
           D(t) = A - 2 C + B
      d1:  before  B' = days t - tau .. t - 1
           after   A' = days t       .. t + tau - 1
           D(t) = A' - B'

  For odd tau the centre window of d2 is symmetric about day t; for even tau
  it is symmetric about t - 1/2 (days t - tau/2 .. t + tau/2 - 1). The d1
  boundary lies between day t - 1 and day t for every tau.
* A window median is valid if (a) at least ceil(tau / 2) of its tau days are
  present and (b) the mean date of the days present lies within 0.1 tau of
  the middle of the window (first day + (tau - 1) / 2). D is valid if all its
  windows are valid. Nothing is interpolated: a missing day is missing in
  every window. For tau = 3, rule (b) leaves only "all three days" and "the
  two outer days" as valid patterns.
* The grid of lag tau is grid_origin + k * max(1, tau // 4), k = 0, 1, ...,
  for all grid times < end_mjd. It does not depend on the station.
* end_mjd is exclusive: days with mjd >= end_mjd are never used.
* A day is used or dropped as a whole (all three components), so the pattern
  of valid values is the same for E, N and U.

Time convention and reach (read this before using values before an event)
---------------------------------------------------------------------------
* The value at grid time t is centred on t and uses days on both sides of
  it: d2 the days t - tau // 2 - tau .. t - tau // 2 + 2 tau - 1, that is
  data from [t - 1.5 tau, t + 1.5 tau); d1 the days t - tau .. t + tau - 1.
  A step at day E therefore shows in D from the first grid time after
  E - 1.5 tau on (d1: E - tau), before the day it happened. A value at
  t < E says something about the time before E only if its windows end
  before E; `last_time_before(E, tau)` gives the last such grid time.
* The rate, the seasonal terms, the centring median and the scale are
  estimated from the whole record given to the stage (the scale of a year
  from a window of max(5 years, 20 tau) around it). A step at E therefore
  also raises the scale of the years before E, which lowers z there, and
  shifts R slightly at all times (measured for a 10 mm step in 1 mm noise:
  R before the step differs by up to 0.3 mm from the run that ends at E,
  and the scale of the last year before the step is 1.2 to 1.6 times larger
  at lag 60). Statistics that are to describe the time before an event have
  to come from a run with end_mjd <= E: then nothing from day E on enters
  any quantity, and the output is bitwise independent of what follows.

Units: input positions in metres, all outputs in millimetres (D, R, scale,
seasonal coefficients, outlier deviations), millimetres per year (rate) or
dimensionless (z).

Limits (measured on synthetic series; the tests hold the numbers)
-----------------------------------------------------------------
* The seasonal terms are estimated on the positions minus a running median
  over 365 days. A running median is not additive: the median of a periodic
  signal plus a step, a slope or noise is not the sum of the medians of the
  parts. Close to a step, and wherever the series slopes against the removed
  rate, a single estimate is therefore biased with a yearly pattern.
  Backfitting (the running median is recomputed on the positions without the
  current seasonal estimate, up to 12 estimates) removes most of this, not
  all of it. In short records with several steps, and at stations with a
  long curved motion (post-seismic decay), the seasonal terms can stay
  uncertain at the level of a millimetre whatever the number of estimates;
  `seasonal_converged` is False where the estimate had not settled, and
  such terms should be read as uncertain.
* D is not strictly local. The rate and the seasonal terms are estimated
  from the whole record, so a displacement at one time changes D slightly at
  all other times of that station (a 5 mm step in 1 mm white noise: by up to
  0.1 to 0.3 mm at lags 120 and 480, which at so quiet a station is up to
  about 1 in z, root mean square 0.3 to 0.4). Signals added to the positions
  for injection tests have to be added before this stage, not to D.
* Short records. Below three years of days with a valid running median no
  seasonal terms are removed. Below a span of 3 x 365 days (first to last
  day, both counted) the rate comes
  from pairs of days a quarter of the span apart; such a rate is not
  protected against the seasonal signal (3 mm seasonal signals: 2 to 15
  mm/yr), and a step inside the record lies between the two days of up to a
  third of the pairs, which shifts the median of the differences by up to
  about one standard deviation of the daily noise per separation.
* The scale of z follows a change of the noise level only at lags well below
  the length of the noise era, it is raised by the signals it is meant to
  show, and at long lags it rests on few independent values (see
  `yearly_scale`); lag 960 is descriptive.

The module contains only functions on arrays; it reads and writes no files.
"""
import numpy as np

STAGE_VERSION = "lineA-station-0.5"

LAGS = (3, 7, 14, 30, 60, 120, 240, 480, 960)
GRID_ORIGIN_MJD = 49353            # 1994-01-01
KERNELS = ("d2", "d1")
COMPONENTS = ("E", "N", "U")

# 1.1 cleaning
CLEAN_WINDOW_DAYS = 31
CLEAN_N_SIGMA = 6.0
CLEAN_FLOOR_MM = (1.0, 1.0, 3.0)   # E, N, U
CLEAN_MAX_RUN_DAYS = 3             # a run of more flagged days than this is kept
CLEAN_RUN_MAX_STEP_DAYS = 3        # flagged days further apart than this are separate runs

# 1.1a (i) rate
RATE_SEPARATION_DAYS = 365
RATE_SPAN_FACTOR = 3               # span of at least this x 365 days: pairs 365 days apart
RATE_SHORT_DIVISOR = 4             # shorter span: separation span // 4, flagged
RATE_MIN_PAIRS = 100               # fewer pairs one year apart: shorter separation, flagged
RATE_FALLBACK_MIN_PAIRS = 30       # a shorter separation needs this many pairs

# 1.1a (ii) seasonal terms
SEASONAL_WINDOW_DAYS = 365         # running median that takes out trend and steps
PERIODS_DAYS = (365.25, 182.625, 351.6, 175.8)
N_SEASONAL_COEF = 1 + 2 * len(PERIODS_DAYS)
PHASE_EPOCH_MJD = 51544            # 2000-01-01; phase reference of the sine and cosine terms
SEASONAL_MIN_YEARS = 3.0           # fewer days of high-passed data: no seasonal correction
REJECT_N_SIGMA = 3.0
SEASONAL_MAX_PASSES = 12           # estimates of the seasonal terms (backfitting)
SEASONAL_TOL_MM = 0.02             # stop when no periodic coefficient changes by more

# 1.3 window medians
WINDOW_CENTRE_TOL = 0.1            # mean date of the present days within this x tau of the middle

# 1.6 scaling
SCALE_MIN_YEARS = 5.0
SCALE_TAU_FACTOR = 20
SCALE_FLOOR_MM = 0.05
SCALE_MIN_POINTS = 20              # fewer values in a year's window: whole-record value
DESCRIPTIVE_TAU_FACTOR = 10
Z_CLIP = 8.0

DAYS_PER_YEAR = 365.25
_MJD_EPOCH = np.datetime64("1858-11-17", "D")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def mjd_to_year(mjd):
    """Calendar year (int64) of integer Modified Julian Days (vectorised)."""
    days = np.asarray(mjd, dtype=np.int64).astype("timedelta64[D]") + _MJD_EPOCH
    return days.astype("datetime64[Y]").astype(np.int64) + 1970


def year_start_mjd(year):
    """MJD (int64) of 1 January of the given calendar year(s)."""
    y = (np.asarray(year, dtype=np.int64) - 1970).astype("datetime64[Y]")
    return (y.astype("datetime64[D]") - _MJD_EPOCH).astype(np.int64)


def robust_sd(a, axis=None):
    """Robust standard deviation: 1.4826 x median absolute deviation about the median.

    The input must not contain NaN (callers select valid values first).
    Returns NaN for an empty input.
    """
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        if axis is None:
            return float("nan")
        return np.full(np.delete(a.shape, axis), np.nan)
    med = np.median(a, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(a - med), axis=axis)


def masked_median(a, min_count=1):
    """Median over the last axis, ignoring NaN, without warnings.

    Returns (median, count). The median is NaN where fewer than `min_count`
    (at least 1) values are present. For an even number of present values it
    is the mean of the two middle ones.
    """
    a = np.asarray(a, dtype=np.float64)
    w = a.shape[-1]
    count = w - np.isnan(a).sum(axis=-1)
    if w == 0:
        return np.full(a.shape[:-1], np.nan), count
    s = np.sort(a, axis=-1)                       # NaN are sorted to the end
    lo = np.clip((count - 1) // 2, 0, w - 1)[..., None]
    hi = np.clip(count // 2, 0, w - 1)[..., None]
    med = 0.5 * (np.take_along_axis(s, lo, axis=-1) + np.take_along_axis(s, hi, axis=-1))[..., 0]
    med[count < max(int(min_count), 1)] = np.nan
    return med, count


def grid_step(tau):
    """Grid spacing g(tau) = max(1, tau // 4) in days."""
    return max(1, int(tau) // 4)


def grid_times(tau, grid_origin=GRID_ORIGIN_MJD, end_mjd=None):
    """Grid times (int32 MJD) of lag tau: grid_origin + k g(tau), all < end_mjd."""
    if end_mjd is None:
        raise ValueError("end_mjd is required")
    return np.arange(int(grid_origin), int(end_mjd), grid_step(tau), dtype=np.int32)


def last_time_before(event_mjd, tau, kernel="d2", grid_origin=GRID_ORIGIN_MJD):
    """Last grid time of lag `tau` whose windows end before day `event_mjd`.

    At this and at every earlier grid time, D uses no day >= event_mjd (the
    last day used is t - tau // 2 + 2 tau - 1 for d2 and t + tau - 1 for d1).
    At later grid times a window reaches day event_mjd or beyond, so a step
    on that day can show there. In a run with end_mjd = event_mjd a few later
    grid times can still be valid (a window needs only half of its days);
    they use no day >= event_mjd either.

    R and z at these grid times are free of later data only if the stage was
    run with end_mjd <= event_mjd (see the module docstring).

    Returns an int (MJD), or None if no grid time qualifies.
    """
    tau = int(tau)
    if kernel == "d2":
        latest = int(event_mjd) - 2 * tau + tau // 2
    elif kernel == "d1":
        latest = int(event_mjd) - tau
    else:
        raise ValueError("unknown kernel %r" % (kernel,))
    if latest < int(grid_origin):
        return None
    step = grid_step(tau)
    return int(grid_origin) + (latest - int(grid_origin)) // step * step


def min_valid_days(tau):
    """Smallest number of present days for a valid window median: ceil(tau / 2)."""
    return (int(tau) + 1) // 2


# ---------------------------------------------------------------------------
# 1.1 cleaning
# ---------------------------------------------------------------------------

def _dense(mjd, values, lo, hi):
    """Daily array of shape (3, hi - lo), NaN where no day is given. values: (n, 3)."""
    out = np.full((3, int(hi) - int(lo)), np.nan)
    if len(mjd):
        out[:, np.asarray(mjd, dtype=np.int64) - int(lo)] = values.T
    return out


def clean(mjd, enu_mm, bad_sigma=None):
    """Select the days that enter the windows (design 1.1).

    Dropped, in this order: days with a non-finite position; days flagged
    `bad_sigma`; isolated gross outliers. A day is flagged as a gross outlier
    if, in any component, it differs from the median of the days in the
    31-day window centred on it (the day itself included) by more than
    6 robust standard deviations of that difference. The robust standard
    deviation is computed per calendar year and component, with a floor of
    1 mm (E, N) and 3 mm (U). The median is taken over the days present in
    the window, however few. One pass; a running median keeps steps, so steps
    are not flagged.

    Only isolated outliers are dropped. Flagged days form a run if they are
    neighbours in the sequence of usable days and at most 3 calendar days
    apart (so one or two missing days do not split a run). A run of up to
    3 flagged days is dropped; a longer run is kept, because it may be a
    short real excursion.

    Parameters
    ----------
    mjd : int array (n,), strictly increasing
    enu_mm : float array (n, 3), millimetres
    bad_sigma : bool array (n,) or None

    Returns
    -------
    keep : bool array (n,)
    counts : dict with n_days, n_nonfinite, n_bad_sigma, n_outliers (dropped),
        n_flagged_kept (flagged days in runs that were kept), n_used
    outliers : dict with mjd (int32, (n_outliers,)) and dev (float32,
        (n_outliers, 3)): the dropped days and their differences from the
        running median in mm (E, N, U)
    """
    mjd = np.asarray(mjd, dtype=np.int64)
    x = np.asarray(enu_mm, dtype=np.float64)
    n = len(mjd)
    finite = np.isfinite(x).all(axis=1) if n else np.zeros(0, dtype=bool)
    bad = np.zeros(n, dtype=bool) if bad_sigma is None else np.asarray(bad_sigma, dtype=bool)
    keep = finite & ~bad
    counts = dict(n_days=int(n), n_nonfinite=int((~finite).sum()),
                  n_bad_sigma=int((finite & bad).sum()), n_outliers=0, n_flagged_kept=0)
    outliers = dict(mjd=np.zeros(0, dtype=np.int32), dev=np.zeros((0, 3), dtype=np.float32))
    if keep.any():
        d = mjd[keep]
        half = CLEAN_WINDOW_DAYS // 2
        lo = int(d[0]) - half
        dense = _dense(d, x[keep], lo, int(d[-1]) + half + 1)
        win = np.lib.stride_tricks.sliding_window_view(dense, CLEAN_WINDOW_DAYS, axis=1)
        med, _ = masked_median(win[:, d - int(d[0])], 1)         # (3, n_kept)
        diff = x[keep].T - med
        years = mjd_to_year(d)
        floor = np.asarray(CLEAN_FLOOR_MM)[:, None]
        limit = np.empty_like(diff)
        for y in np.unique(years):                                # loop over years, not days
            sel = years == y
            sd = robust_sd(diff[:, sel], axis=1)[:, None]
            limit[:, sel] = CLEAN_N_SIGMA * np.maximum(sd, floor)
        idx = np.flatnonzero((np.abs(diff) > limit).any(axis=0))  # flagged, among the usable days
        if len(idx):
            new_run = np.ones(len(idx), dtype=bool)
            new_run[1:] = (np.diff(idx) != 1) | (np.diff(d[idx]) > CLEAN_RUN_MAX_STEP_DAYS)
            run = np.cumsum(new_run) - 1
            drop = np.bincount(run)[run] <= CLEAN_MAX_RUN_DAYS
            dropped = idx[drop]
            counts["n_outliers"] = int(len(dropped))
            counts["n_flagged_kept"] = int(len(idx) - len(dropped))
            outliers = dict(mjd=d[dropped].astype(np.int32), dev=diff[:, dropped].T.astype(np.float32))
            keep[np.flatnonzero(keep)[dropped]] = False
    counts["n_used"] = int(keep.sum())
    return keep, counts, outliers


# ---------------------------------------------------------------------------
# 1.1a rate and seasonal terms, removed from the positions
# ---------------------------------------------------------------------------

def _pair_counts(present):
    """Number of pairs of present days at every separation 0 .. n - 1 (int64)."""
    n = len(present)
    m = 1 << int(np.ceil(np.log2(max(2 * n, 2))))
    f = np.fft.rfft(np.asarray(present, dtype=np.float64), m)
    return np.rint(np.fft.irfft(f * np.conj(f), m)[:n]).astype(np.int64)


def robust_rate(dense):
    """Robust rate of a daily series (design 1.1a (i)).

    The rate is the median of all differences x(d + k) - x(d) between present
    days, divided by k. With span = number of days from the first to the last
    present day, both counted:

    * span >= 3 x 365 days: k = 365 (flag 0). The rate is then blind to
      anything with a period of one year. A step lies between the two days
      of at most half of the pairs at a span of 3 x 365 days, of at most a
      third from 4 x 365 days on.
    * shorter span: k = span // 4 (flag 1), so that a step lies between the
      two days of at most a third of the pairs here as well.
    * too few pairs at that separation (fewer than 100 for 365 days, fewer
      than 30 for a shorter one): the longest shorter separation with at
      least 30 pairs (flag 1); if there is none the rate is zero (flag 2).

    Limits of a rate with flag 1. It is not protected against the seasonal
    signal (measured with 3 mm at the annual, semi-annual and draconitic
    periods: root mean square error 15, 11 and 2.4 mm/yr for spans of 400,
    700 and 1094 days). A step inside the record is in a minority of the pairs but still
    moves the median: with a third of the differences shifted far, the median
    is the upper quartile of the others, about 0.95 standard deviations of
    the daily noise per k days (measured for 1 mm noise and a 10 mm step in
    mid-record: 1.1 to 2.2 mm/yr for spans of 700 to 1094 days). In the
    kernels an error of the rate does little harm: d2 is blind to a line, d1
    turns it into a constant that the centring removes.

    Limit of a rate with flag 0 in a record of three to four years: a step
    in the middle lies in up to half of the one-year pairs (exactly half at
    1095 days), and the rate is then off by up to half the step per year
    (measured at 1095 days, 10 mm step: 5.0 mm/yr without noise, 4.5 to 6.0
    in 1 mm noise).

    Parameters
    ----------
    dense : float array (3, n), daily positions in mm from the first to the
        last present day, NaN = missing day (the same days are missing in all
        three components)

    Returns
    -------
    rate : float64 (3,), mm per day
    flag : 0 (pairs one year apart), 1 (shorter separation), 2 (no rate)
    n_pairs : number of pairs used
    separation : separation of the pairs in days (0 with flag 2)
    """
    n = dense.shape[1]
    span = n                                 # first to last day, both counted

    def at(sep):
        med, count = masked_median(dense[:, sep:] - dense[:, :n - sep], 1)
        return med / sep, int(count[0])

    if span >= RATE_SPAN_FACTOR * RATE_SEPARATION_DAYS:
        k = RATE_SEPARATION_DAYS
        rate, n_pairs = at(k)
        if n_pairs >= RATE_MIN_PAIRS:
            return rate, 0, n_pairs, k
    else:
        k = span // RATE_SHORT_DIVISOR
    if k >= 1:
        counts = _pair_counts(np.isfinite(dense[0]))
        cand = np.flatnonzero(counts[1:k + 1] >= RATE_FALLBACK_MIN_PAIRS) + 1
        if len(cand):
            sep = int(cand[-1])
            rate, n_pairs = at(sep)
            return rate, 1, n_pairs, sep
    return np.zeros(3), 2, 0, 0


def seasonal_design(mjd):
    """Design matrix (len(mjd), 9): constant, then sine and cosine at each period.

    The phase is counted from PHASE_EPOCH_MJD, so coefficients of different
    stations refer to the same phase.
    """
    t = np.asarray(mjd, dtype=np.float64) - PHASE_EPOCH_MJD
    cols = [np.ones_like(t)]
    for p in PERIODS_DAYS:
        w = 2.0 * np.pi * t / p
        cols.append(np.sin(w))
        cols.append(np.cos(w))
    return np.stack(cols, axis=1)


def running_median(x):
    """Running median of a daily series over 365 days (one component).

    The window of day d holds the days d - 182 .. d + 182. The value is NaN
    where fewer than 183 of these days are present.
    """
    half = SEASONAL_WINDOW_DAYS // 2
    need = (SEASONAL_WINDOW_DAYS + 1) // 2
    if len(x) == 0:
        return np.zeros(0)
    pad = np.full(half, np.nan)
    win = np.lib.stride_tricks.sliding_window_view(np.concatenate([pad, x, pad]), SEASONAL_WINDOW_DAYS)
    return masked_median(win, need)[0]


def high_pass(dense):
    """Positions minus their running median over 365 days (design 1.1a (ii)).

    A median over one full period of a periodic signal is constant and a
    running median keeps steps and any other monotone change, so for each of
    these alone the result keeps the periodic part and loses trend and steps.
    For their sum this holds only approximately, because a median is not
    additive (see `seasonal_terms`).

    Returns a float64 array like `dense`, NaN where the day is missing or the
    running median is not valid.
    """
    out = np.full(dense.shape, np.nan)
    for c in range(dense.shape[0]):                               # one component at a time: memory
        out[c] = dense[c] - running_median(dense[c])
    return out


def _seasonal_fit(M, y):
    """Constant and seasonal terms by least squares, then again without far points.

    The second fit leaves out the points whose first residual lies more than
    3 robust standard deviations from the median residual (if enough remain).

    Returns (coefficients, ok) with ok the bool mask of the points used in
    the fit that gave the coefficients.
    """
    b = np.linalg.lstsq(M, y, rcond=None)[0]
    r = y - M @ b
    ok = np.abs(r - np.median(r)) <= REJECT_N_SIGMA * max(robust_sd(r), 1e-9)
    if ok.all() or int(ok.sum()) < 10 * N_SEASONAL_COEF:
        return b, np.ones(len(y), dtype=bool)
    return np.linalg.lstsq(M[ok], y[ok], rcond=None)[0], ok


def seasonal_terms(dense, dense_start, max_passes=None):
    """Seasonal terms of a daily series, estimated by backfitting.

    First estimate: on `high_pass(dense)`, a constant and sine and cosine at
    the periods 365.25, 182.625, 351.6 and 175.8 days are fitted per component
    (least squares, then again without the days whose residual lies more than
    3 robust standard deviations from the median residual).

    Backfitting: the running median over 365 days of a periodic signal plus a
    step, a slope or noise is not the sum of the medians of the parts, so the
    first estimate is biased near steps and on slopes. Therefore the current
    seasonal estimate is subtracted from the positions, the running median is
    recomputed on these de-seasoned positions, and the terms are estimated
    again by least squares on the positions minus that median. This is
    repeated until no periodic coefficient changes by 0.02 mm or more
    (converged), or 12 estimates have been made. Each component is iterated
    on its own.

    The days that enter the fits: those with a valid running median, which
    are the same in every estimate, without the rejected days. The first
    estimate rejects on its own residuals, which are biased near steps. The
    second estimate rejects anew, on residuals that are largely free of that
    bias, and the days it uses are kept for every later estimate: with a
    rejection that changes from estimate to estimate the iteration need not
    settle.

    Limits. Backfitting removes the bias that the seasonal signal itself
    causes in the running median. It does not always bring the estimate
    closer to the truth: with steps and coloured noise it can move away by a
    few tenths of a millimetre. A noise-free series that is monotone after
    de-seasoning passes the running median unchanged, so there the repeated
    estimate gains little. In records of a few years with several steps, and with
    a long curved motion, the terms are uncertain at the level of a
    millimetre and the iteration can be slow; `converged` is then False.

    With fewer than 3 years (1096 days) of days with a valid running median
    nothing is fitted.

    Parameters
    ----------
    dense : float array (3, n), daily positions in mm, NaN = missing day
    dense_start : MJD of the first column
    max_passes : largest number of estimates; None: SEASONAL_MAX_PASSES

    Returns
    -------
    coef : float64 (3, 9) in mm, columns as in `seasonal_design`; zeros if
        nothing was fitted. Only the eight periodic terms are meant to be
        subtracted from the positions; the constant is fitted so that it
        cannot bias them.
    applied : bool, False if the record was too short
    n_days : number of days with a valid running median
    n_passes : int64 (3,), number of estimates made per component (0 if
        nothing was fitted)
    converged : bool (3,), True if the last estimate changed no periodic
        coefficient by 0.02 mm or more
    last_change : float64 (3,), largest change of a periodic coefficient in
        the last estimate, mm (NaN with fewer than two estimates)
    """
    if max_passes is None:
        max_passes = SEASONAL_MAX_PASSES
    h = high_pass(dense)
    v = np.isfinite(h[0])
    n_days = int(v.sum())
    coef = np.zeros((3, N_SEASONAL_COEF))
    n_passes = np.zeros(3, dtype=np.int64)
    converged = np.zeros(3, dtype=bool)
    last_change = np.full(3, np.nan)
    if n_days < SEASONAL_MIN_YEARS * DAYS_PER_YEAR:
        return coef, False, n_days, n_passes, converged, last_change
    M_all = seasonal_design(int(dense_start) + np.arange(dense.shape[1]))
    M = M_all[v]
    for c in range(3):
        b, ok = _seasonal_fit(M, h[c, v])
        n_passes[c] = 1
        solve = None
        while n_passes[c] < max_passes:
            deseasoned = dense[c] - M_all[:, 1:] @ b[1:]
            y = (dense[c] - running_median(deseasoned))[v]
            if solve is None:
                new, ok = _seasonal_fit(M, y)                     # second estimate: rejects anew
                solve = np.linalg.pinv(M[ok])                     # the same days in every later fit
            else:
                new = solve @ y[ok]
            n_passes[c] += 1
            last_change[c] = float(np.abs(new[1:] - b[1:]).max())
            b = new
            if last_change[c] < SEASONAL_TOL_MM:
                converged[c] = True
                break
        coef[c] = b
    return coef, True, n_days, n_passes, converged, last_change


def seasonal_model(coef, mjd):
    """The periodic part (without the constant) of fitted seasonal terms: (3, len(mjd)) in mm."""
    return coef[:, 1:] @ seasonal_design(mjd)[:, 1:].T


# ---------------------------------------------------------------------------
# 1.3 / 1.4 window medians and kernels
# ---------------------------------------------------------------------------

def window_starts(grid, tau, kernel):
    """First day of each window, as a tuple of int64 arrays (one entry per grid time).

    d2: (before, centre, after); d1: (before, after). Every window holds the
    tau days start .. start + tau - 1.
    """
    t = np.asarray(grid, dtype=np.int64)
    tau = int(tau)
    if kernel == "d2":
        c = t - tau // 2
        return c - tau, c, c + tau
    if kernel == "d1":
        return t - tau, t
    raise ValueError("unknown kernel %r" % (kernel,))


def kernel_values(dense, dense_start, grid, tau, kernel):
    """D(t) on the grid (design 1.3, 1.4).

    Parameters
    ----------
    dense : float array (3, n) of daily positions in mm, NaN = missing day;
        column j is day dense_start + j. Days outside the array count as missing.
    grid : int array of grid times (MJD)
    tau : lag in days
    kernel : "d2" or "d1"

    Returns
    -------
    D : float64 array (len(grid), 3), NaN where any window median is invalid
        (fewer than half of the days present, or the mean date of the present
        days further than 0.1 tau from the middle of the window).
    """
    grid = np.asarray(grid, dtype=np.int64)
    tau = int(tau)
    n_dense = dense.shape[1]
    D = np.full((len(grid), 3), np.nan)
    starts = window_starts(grid, tau, kernel)
    if n_dense == 0 or len(grid) == 0:
        return D
    # grid times whose windows touch the array at all (the others stay NaN)
    first = starts[0] - int(dense_start)
    last = starts[-1] - int(dense_start) + tau - 1
    k = np.flatnonzero((last >= 0) & (first <= n_dense - 1))
    if len(k) == 0:
        return D
    k0, k1 = int(k[0]), int(k[-1]) + 1
    offs = np.arange(tau, dtype=np.int64)
    need = min_valid_days(tau)
    middle = 0.5 * (tau - 1)
    tol = WINDOW_CENTRE_TOL * tau + 1e-9
    meds = []
    ok = np.ones(k1 - k0, dtype=bool)
    for s in starts:
        idx = (s[k0:k1] - int(dense_start))[:, None] + offs[None, :]
        inside = (idx >= 0) & (idx < n_dense)
        w = dense[:, np.clip(idx, 0, n_dense - 1)]
        if not inside.all():
            w = np.where(inside[None, :, :], w, np.nan)
        med, count = masked_median(w, need)
        meds.append(med)
        present = np.isfinite(w[0])                               # same days in all components
        n_present = present.sum(axis=1)
        mean_day = (present @ offs.astype(np.float64)) / np.maximum(n_present, 1)
        ok &= (n_present >= need) & (np.abs(mean_day - middle) <= tol)
    if kernel == "d2":
        d = meds[2] - 2.0 * meds[1] + meds[0]
    else:
        d = meds[1] - meds[0]
    d[:, ~ok] = np.nan
    D[k0:k1] = d.T
    return D


# ---------------------------------------------------------------------------
# 1.5 centring
# ---------------------------------------------------------------------------

def centre(D):
    """R = D minus its median over the record, per component (design 1.5).

    Returns (R, center): R float64 like D, NaN where D is NaN; center float64
    (3,), the median of the valid D, NaN if there is none.
    """
    D = np.asarray(D, dtype=np.float64)
    R = np.full(D.shape, np.nan)
    center = np.full(D.shape[1], np.nan)
    for c in range(D.shape[1]):
        v = np.isfinite(D[:, c])
        if v.any():
            center[c] = float(np.median(D[v, c]))
            R[v, c] = D[v, c] - center[c]
    return R, center


# ---------------------------------------------------------------------------
# 1.6 scaling
# ---------------------------------------------------------------------------

def scale_window_days(tau):
    """Length L of the scaling window in days: max(5 years, 20 tau)."""
    return max(SCALE_MIN_YEARS * DAYS_PER_YEAR, float(SCALE_TAU_FACTOR * int(tau)))


def yearly_scale(grid, R, tau):
    """Robust scale of R per calendar year (design 1.6), before the descriptive rule.

    For every calendar year that holds valid R, s is the robust standard
    deviation (about the window median) of the valid R with grid times in
    [m - L/2, m + L/2), where m is the middle of the year (mean of the MJD of
    1 January of this and of the next year) and L = max(5 years, 20 tau).
    The window is cut at the ends of the record, not shifted. If it holds
    fewer than SCALE_MIN_POINTS values, the robust standard deviation of the
    whole record is used. s is never below SCALE_FLOOR_MM.

    A component with fewer than 10 tau days of valid R (valid grid times x
    grid spacing) is flagged descriptive; its yearly values are left NaN here
    and are filled by `compute_station` from the shorter lags.

    Limits of this scale
    * It is raised by the signal it is meant to show. If the response of a
      transient (for d2 about 2 to 3 tau long) or of several transients fills
      a fraction f of the scaling window, s grows and z is lost: about 12 %
      at f = 0.1, 37 % at f = 0.3, and all of it at f = 0.5, where the median
      absolute deviation follows the signal. One transient fills at most
      about 15 % of the window; signals that recur every year can fill a
      third to a half of it at lags 30 to 120.
    * At the ends of the record the window is cut, so it is shorter there
      (about 3 instead of 5 years for the first and last year at short lags)
      and the same signal fills a larger part of it.
    * The window is two-sided: a step or transient raises the scale of the
      years before it as well, which lowers z there.
    * The scale follows a change of the noise level only where the window is
      short against the noise era (lags below about 92 days: 5 years; above:
      20 tau).
    * At long lags it rests on few independent values (about L / (2 tau),
      8 to 10 for tau >= 92), so the yearly s of one stationary record
      scatters by tens of per cent, and z is not unit-normal there.

    Returns
    -------
    years : int64 (n_years,), all calendar years touched by the grid
    s_year : float64 (n_years, 3), NaN for years without valid R
    record_sd : float64 (3,), robust standard deviation of all valid R
        (floored), NaN without valid R
    descriptive : bool (3,)
    n_valid : int64 (3,), number of valid grid times
    """
    grid = np.asarray(grid, dtype=np.int64)
    step = grid_step(tau)
    half = 0.5 * scale_window_days(tau)
    if len(grid) == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros((0, 3)), np.full(3, np.nan),
                np.ones(3, dtype=bool), np.zeros(3, dtype=np.int64))
    gy = mjd_to_year(grid)
    years = np.arange(gy[0], gy[-1] + 1)
    mid = 0.5 * (year_start_mjd(years) + year_start_mjd(years + 1))
    s_year = np.full((len(years), 3), np.nan)
    record_sd = np.full(3, np.nan)
    descriptive = np.ones(3, dtype=bool)
    n_valid = np.zeros(3, dtype=np.int64)
    for c in range(3):
        v = np.isfinite(R[:, c])
        n = int(v.sum())
        n_valid[c] = n
        if n == 0:
            continue
        tv = grid[v]
        rv = R[v, c]
        whole = robust_sd(rv)
        record_sd[c] = max(whole, SCALE_FLOOR_MM)
        descriptive[c] = n * step < DESCRIPTIVE_TAU_FACTOR * int(tau)
        if descriptive[c]:
            continue
        i0 = np.searchsorted(tv, mid - half, side="left")
        i1 = np.searchsorted(tv, mid + half, side="left")
        for j in np.unique(gy[v] - years[0]):                     # years with valid R
            seg = rv[i0[j]:i1[j]]
            s = robust_sd(seg) if len(seg) >= SCALE_MIN_POINTS else whole
            s_year[j, c] = max(s, SCALE_FLOOR_MM)
    return years, s_year, record_sd, descriptive, n_valid


def power_law_scale(taus, sds, tau):
    """Scale at lag `tau` from a power law s = a tau^b fitted to (taus, sds).

    Least squares in log-log space. Needs at least two points; returns NaN
    otherwise.
    """
    taus = np.asarray(taus, dtype=np.float64)
    sds = np.asarray(sds, dtype=np.float64)
    if len(taus) < 2:
        return float("nan")
    b, a = np.polyfit(np.log(taus), np.log(sds), 1)
    return float(np.exp(a + b * np.log(float(tau))))


# ---------------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------------

def compute_station(mjd, enu, bad_sigma=None, kernel="d2", lags=LAGS,
                    grid_origin=GRID_ORIGIN_MJD, end_mjd=None):
    """Run the per-station stage on one station held in memory.

    Parameters
    ----------
    mjd : int array (n_days,), strictly increasing Modified Julian Days
    enu : float array (n_days, 3), east, north, up in metres
    bad_sigma : bool array (n_days,) or None; flagged days are dropped
    kernel : "d2" or "d1"
    lags : increasing sequence of lags in days
    grid_origin : MJD on which every grid is anchored (49353 for all real runs)
    end_mjd : exclusive end; days with mjd >= end_mjd are ignored and the
        grids stop before it. Required.

    Returns
    -------
    dict with
      kernel, grid_origin, end_mjd, lags (tuple),
      n_days, n_nonfinite, n_bad_sigma, n_outliers, n_flagged_kept, n_used
          (cleaning counts, for the days before end_mjd),
      first_mjd, last_mjd (of the used days, None if there are none),
      outlier_mjd  int32 (n_outliers,)      the dropped outlier days
      outlier_dev  float32 (n_outliers, 3)  their differences from the 31-day
                   running median, mm
      rate         float64 (3,)  the rate subtracted from the positions, mm/yr
      rate_flag    0 from pairs one year apart, 1 shorter separation, 2 none
      rate_n_pairs, rate_separation  pairs used and their separation in days
      seasonal_coef     float64 (3, 9) mm, see `seasonal_design`; the eight
                        periodic terms were subtracted from the positions
      seasonal_applied  bool; False: record too short, nothing subtracted
      n_seasonal_days   days with a valid running median (the days of the
                        seasonal fit, before the rejection of far days)
      seasonal_passes   int64 (3,)  estimates made per component (backfitting)
      seasonal_converged    bool (3,)  the last estimate changed no periodic
                            coefficient by 0.02 mm or more; False: the terms
                            of this component are uncertain (or none fitted)
      seasonal_last_change  float64 (3,)  that change in mm (NaN without a
                            second estimate)
      per_lag : {tau: dict} with
          grid         int32 (n_times,)   grid times (MJD)
          D, R, z      float32 (n_times, 3), columns E, N, U; mm, mm, -;
                       NaN where invalid
          center       float64 (3,)  median of D over the record (R = D - center)
          scale_years  int64 (n_years,)   calendar years touched by the grid
          scale        float32 (n_years, 3) s in mm, NaN for years without valid R
          record_sd    float64 (3,)  robust standard deviation of all valid R
          n_valid      int (3,)  number of valid grid times
          descriptive  bool (3,) fewer than 10 tau days of valid R; s then
                       comes from a power law through the record-wide robust
                       standard deviations of this station's shorter,
                       non-descriptive lags (at least two are needed,
                       otherwise z is NaN); constant in time

    Days missing from the input are simply missing; nothing is interpolated.
    The rate and the seasonal terms come from the whole record, so D at one
    time depends slightly on the positions at all other times (see the limits
    in the module docstring).
    """
    if kernel not in KERNELS:
        raise ValueError("unknown kernel %r" % (kernel,))
    if end_mjd is None:
        raise ValueError("end_mjd is required")
    end_mjd = int(end_mjd)
    grid_origin = int(grid_origin)
    lags = tuple(int(t) for t in lags)
    if not lags or min(lags) < 1 or any(b <= a for a, b in zip(lags, lags[1:])):
        raise ValueError("lags must be positive and strictly increasing")
    mjd = np.asarray(mjd)
    if mjd.ndim != 1 or (mjd.size and not np.issubdtype(mjd.dtype, np.integer)):
        raise ValueError("mjd must be a one-dimensional integer array")
    mjd = mjd.astype(np.int64)
    enu = np.asarray(enu, dtype=np.float64)
    if enu.shape != (len(mjd), 3):
        raise ValueError("enu must have shape (n_days, 3)")
    if len(mjd) > 1 and not (np.diff(mjd) > 0).all():
        raise ValueError("mjd must be strictly increasing")
    if bad_sigma is not None:
        bad_sigma = np.asarray(bad_sigma, dtype=bool)
        if bad_sigma.shape != mjd.shape:
            raise ValueError("bad_sigma must have shape (n_days,)")

    before = mjd < end_mjd
    mjd = mjd[before]
    x = enu[before] * 1000.0                                      # mm
    keep, counts, outliers = clean(mjd, x, None if bad_sigma is None else bad_sigma[before])
    d = mjd[keep]
    x = x[keep]

    out = dict(kernel=kernel, grid_origin=grid_origin, end_mjd=end_mjd, lags=lags,
               first_mjd=int(d[0]) if len(d) else None,
               last_mjd=int(d[-1]) if len(d) else None,
               outlier_mjd=outliers["mjd"], outlier_dev=outliers["dev"], per_lag={})
    out.update(counts)

    if len(d):
        dense_start = int(d[0])
        dense = _dense(d, x, dense_start, int(d[-1]) + 1)
        days = np.arange(dense.shape[1], dtype=np.float64)
        rate, rate_flag, n_pairs, separation = robust_rate(dense)
        dense = dense - rate[:, None] * days[None, :]
        coef, applied, n_seasonal, n_passes, converged, last_change = seasonal_terms(dense, dense_start)
        if applied:
            dense = dense - seasonal_model(coef, dense_start + np.arange(dense.shape[1]))
    else:
        dense_start = grid_origin
        dense = np.full((3, 0), np.nan)
        rate, rate_flag, n_pairs, separation = np.zeros(3), 2, 0, 0
        coef, applied, n_seasonal = np.zeros((3, N_SEASONAL_COEF)), False, 0
        n_passes = np.zeros(3, dtype=np.int64)
        converged, last_change = np.zeros(3, dtype=bool), np.full(3, np.nan)
    out.update(rate=rate * DAYS_PER_YEAR, rate_flag=int(rate_flag), rate_n_pairs=int(n_pairs),
               rate_separation=int(separation), seasonal_coef=coef,
               seasonal_applied=bool(applied), n_seasonal_days=int(n_seasonal),
               seasonal_passes=n_passes, seasonal_converged=converged,
               seasonal_last_change=last_change)

    work = {}
    for tau in lags:
        grid = grid_times(tau, grid_origin, end_mjd)
        D = kernel_values(dense, dense_start, grid, tau, kernel)
        R, center = centre(D)
        years, s_year, record_sd, descriptive, n_valid = yearly_scale(grid, R, tau)
        work[tau] = dict(grid=grid, D=D, R=R, center=center, years=years,
                         s_year=s_year, record_sd=record_sd, descriptive=descriptive,
                         n_valid=n_valid)

    for tau in lags:
        w = work[tau]
        grid, R, s_year = w["grid"], w["R"], w["s_year"]
        gy = mjd_to_year(grid) if len(grid) else np.zeros(0, dtype=np.int64)
        for c in range(3):
            if not w["descriptive"][c] or w["n_valid"][c] == 0:
                continue
            shorter = [t for t in lags if t < tau and not work[t]["descriptive"][c]]
            s = power_law_scale(shorter, [work[t]["record_sd"][c] for t in shorter], tau)
            if np.isfinite(s):
                has = np.unique(gy[np.isfinite(R[:, c])] - w["years"][0])
                s_year[has, c] = max(s, SCALE_FLOOR_MM)
        if len(grid):
            s_t = s_year[gy - w["years"][0]]
            z = np.clip(R / s_t, -Z_CLIP, Z_CLIP)
        else:
            z = np.zeros((0, 3))
        out["per_lag"][tau] = dict(
            grid=grid, D=w["D"].astype(np.float32), R=R.astype(np.float32),
            z=z.astype(np.float32), scale_years=w["years"],
            scale=s_year.astype(np.float32), record_sd=w["record_sd"], center=w["center"],
            n_valid=w["n_valid"], descriptive=w["descriptive"])
    return out
