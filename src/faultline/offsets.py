"""T023: per-episode net horizontal offset, its random-date null, localisation, and the fixed outcome rules.

Pure functions on arrays (no file access). The runner `scripts/lineA_T023.py` reads the series through the
lock loader and calls these. Units: days (MJD) and millimetres.

Estimator (pre-registration section 2)
  mask       [lo - 30, hi + 30], widened to include any step within 30 d of either edge
  fit        robust (Huber, IRLS) on [mask start - 365, mask start) and (mask end, mask end + 365]:
             offset + rate (+ annual + semi-annual with >= 250 valid days on each side; none with 90 to 249 on
             a side; no estimate below 90 on a side) + one Heaviside step at the mask + nuisance steps outside
             the mask
  site       median of the site's stations' corrected step vectors; d3_hat = third-largest |step| over sites

Outcome rules (section 4): `decide_outcome` takes the results of the checks and applies the exhaustive order.
"""
import math

import numpy as np

# ---------------------------------------------------------------------------
# frozen parameters (pre-registration section 12)
# ---------------------------------------------------------------------------

MASK_PAD_D = 30
STEP_WIDEN_D = 30
FIT_REACH_D = 365
MIN_SIDE_SEASONAL = 250
MIN_SIDE = 90
HUBER_C = 1.345
MAD_SCALE = 1.4826
HUBER_MAX_ITER = 50
HUBER_TOL_MM = 1e-4

NULL_DATES = 100
PAIR_MIN_SITES = 3            # paired null: a date counts with at least 3 sites present at the episode and there
PAIR_MIN_SHARE = 0.5          # ... and at least half of the episode's sites
PAIR_EXCEED = 0.95            # selected: the episode's d3 on the date's subset exceeds the null d3 on 95 % of the
                              # valid dates (nominal level 6/101 = 5.9 % at 100 exchangeable dates)
NULL_MIN_VALID = 50           # fewer valid null dates: "amplitude not measurable"
NULL_MIN_USABLE_D = 365
SIGMA_MIN_DATES = 30

LOCAL_WINDOW_D = 30
LOCAL_MIN_DAYS = 10
LOCAL_SHARE = 0.5

EXPLAIN_SHARE = 0.5           # residual d3 <= 0.5 d3_hat (and below X/2)
Z_SIG = 3.0
MIN_SIG_SITES = 3

INCOHERENCE_KM = 50.0
INCOHERENCE_DEG = 90.0
CAMPAIGN_MIN = 3
CAMPAIGN_SHARE = 0.30
CAMPAIGN_Q = 95.0

SHIFT_MIN_USABLE = 3          # usable shifts, and shifts with an estimate at each deciding site (same vectors)
SHIFT_SHARE = 0.5

COMBO_SHARE = 0.5             # strong combination: the prediction removes at least this share of the residual
                              # d3 left by the 4 (a) removals

GATE_INCOHERENCE = 0.1
GATE_RECURRENCE = 0.1
GATE_EFFICIENCY = 0.5
GATE_DENSITY = 0.1            # 2 R95 above this: beyond the validated density

X_PRIMARY_MM = 20.0
X_SECONDARY_MM = 40.0

YEAR_D = 365.25

OUTCOMES = ("explained_strong", "explained_strong_combination", "explained_weak", "not_localised",
            "not_significant", "below_threshold_after_removals", "untestable", "unexplained")
STRONG_OUTCOMES = ("explained_strong", "explained_strong_combination")


# ---------------------------------------------------------------------------
# masks and fit windows
# ---------------------------------------------------------------------------

def episode_mask(lo, hi, steps=(), pad=MASK_PAD_D, widen=STEP_WIDEN_D, max_rounds=20):
    """[start, end] (integer days) of the mask [lo - pad, hi + pad], widened (repeatedly) so that any step
    lying within `widen` days outside either edge falls inside it."""
    a, b = int(math.floor(lo - pad)), int(math.ceil(hi + pad))
    s = np.unique(np.asarray(list(steps), dtype=np.int64))
    for _ in range(max_rounds):
        na, nb = a, b
        before = s[(s < a) & (s >= a - widen)]
        after = s[(s > b) & (s <= b + widen)]
        if len(before):
            na = int(before.min())
        if len(after):
            nb = int(after.max())
        if (na, nb) == (a, b):
            break
        a, b = na, nb
    return a, b


def fit_reach(mask, reach=FIT_REACH_D):
    """[first, last] day a fit at this mask may use."""
    return int(mask[0]) - reach, int(mask[1]) + reach


def reaches_intersect(r1, r2):
    return not (r1[1] < r2[0] or r2[1] < r1[0])


def side_days(mjd, mask, cutoff, reach=FIT_REACH_D):
    """Boolean selections (before, after) of days inside the two fit windows, cut at `cutoff` (exclusive)."""
    mjd = np.asarray(mjd)
    before = (mjd >= mask[0] - reach) & (mjd < mask[0])
    after = (mjd > mask[1]) & (mjd <= mask[1] + reach) & (mjd < cutoff)
    return before & (mjd < cutoff), after


# ---------------------------------------------------------------------------
# robust fit
# ---------------------------------------------------------------------------

def huber_irls(X, y, c=HUBER_C, max_iter=HUBER_MAX_ITER, tol=HUBER_TOL_MM):
    """Huber M-estimate by IRLS: start from ordinary least squares; residual scale 1.4826 x MAD of the current
    residuals; stop when no coefficient changes by more than `tol`. Returns (beta, converged)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    for _ in range(max_iter):
        r = y - X @ beta
        s = MAD_SCALE * float(np.median(np.abs(r - np.median(r))))
        if not s > 0:
            return beta, True
        a = np.abs(r) / s
        w = np.where(a <= c, 1.0, c / np.maximum(a, 1e-300))
        Xw = X * w[:, None]
        new = np.linalg.solve(X.T @ Xw, Xw.T @ y)
        if np.max(np.abs(new - beta)) <= tol:
            return new, True
        beta = new
    return beta, False


def design_matrix(t, mask, seasonal, nuisance=()):
    """Columns: offset, rate (per year, about the mask centre), [annual cos/sin, semi-annual cos/sin], the step
    at the mask (1 after it), the nuisance steps (1 on and after each). Returns (X, names)."""
    t = np.asarray(t, float)
    mid = 0.5 * (mask[0] + mask[1])
    cols = [np.ones_like(t), (t - mid) / YEAR_D]
    names = ["offset", "rate"]
    if seasonal:
        ph = 2.0 * math.pi * t / YEAR_D
        cols += [np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)]
        names += ["cos1", "sin1", "cos2", "sin2"]
    cols.append((t > mask[1]).astype(float))
    names.append("step")
    for s in nuisance:
        cols.append((t >= s).astype(float))
        names.append("nuisance@%d" % int(s))
    return np.column_stack(cols), names


def nuisance_steps(t, mask, steps):
    """Steps outside the mask that split the fit days `t` and are identified apart from the mask step (a step
    with no fit day between it and the mask duplicates the mask step and is left out)."""
    out = []
    for s in sorted(set(int(x) for x in steps)):
        if mask[0] <= s <= mask[1]:
            continue
        col = t >= s
        if not col.any() or col.all():
            continue
        if s < mask[0] and not (t[col] < mask[0]).any():
            continue
        if s > mask[1] and not (t[~col] > mask[1]).any():
            continue
        out.append(s)
    return out


def _identified(X):
    if X.shape[0] <= X.shape[1]:
        return False
    sv = np.linalg.svd(X, compute_uv=False)
    return bool(sv[-1] > 1e-8 * sv[0])


def fit_step(t, y, mask, seasonal, steps=()):
    """Huber fit of one component on the fit-window days `t` (already selected). Returns (step_mm, beta, names,
    converged) or None if the design is not identified."""
    t = np.asarray(t, float)
    X, names = design_matrix(t, mask, seasonal, nuisance_steps(t, mask, steps))
    if not _identified(X):
        return None
    beta, ok = huber_irls(X, y)
    return float(beta[names.index("step")]), beta, names, ok


def station_offset(mjd, en_mm, valid, mask, cutoff, steps=(), seasonal=None, pattern=None, load_mm=None,
                   reach=FIT_REACH_D):
    """Net horizontal step (E, N) in mm of one station at one mask.

    mjd, en_mm (n, 2), valid (n,): the station's days, positions and validity.
    seasonal: None = decide by the 250/90-day rule; True/False = forced (the null uses the episode's terms).
    pattern: None, or a boolean array over the relative days [0, L + 2 reach] (day 0 = mask start - reach) of
             the episode's fit days; days not in it are removed (matched gaps of the null).
    load_mm: None, or (n, 2) loading prediction (NaN where missing); passed through the same fit on the same
             days; its step is returned as "load" (None if not estimable: zero correction, noted).
    Returns dict(step=(E, N), load, seasonal, n_before, n_after, beta, names, pattern) or None."""
    mjd = np.asarray(mjd)
    b, a = side_days(mjd, mask, cutoff, reach)
    sel = (b | a) & np.asarray(valid, bool)
    if pattern is not None:
        rel = mjd - (int(mask[0]) - reach)
        inside = (rel >= 0) & (rel < len(pattern))
        ok = np.zeros(len(mjd), bool)
        ok[inside] = pattern[rel[inside]]
        sel &= ok
    nb, na = int((sel & b).sum()), int((sel & a).sum())
    if min(nb, na) < MIN_SIDE:
        return None
    if seasonal is None:
        seasonal = min(nb, na) >= MIN_SIDE_SEASONAL
    elif seasonal and min(nb, na) < MIN_SIDE_SEASONAL:
        return None
    t = mjd[sel].astype(float)
    X, names = design_matrix(t, mask, seasonal, nuisance_steps(t, mask, steps))
    if not _identified(X):
        return None
    k = names.index("step")
    y = np.asarray(en_mm, float)[sel]
    betas, out = [], []
    for c in range(2):
        beta, _ = huber_irls(X, y[:, c])
        betas.append(beta)
        out.append(float(beta[k]))
    load = None
    if load_mm is not None:
        lm = np.asarray(load_mm, float)[sel]
        fin = np.isfinite(lm).all(axis=1)
        if fin.all():
            load = tuple(float(huber_irls(X, lm[:, c])[0][k]) for c in range(2))
        elif int((fin & (t < mask[0])).sum()) >= MIN_SIDE and int((fin & (t > mask[1])).sum()) >= MIN_SIDE:
            Xl = X[fin]
            if _identified(Xl):
                load = tuple(float(huber_irls(Xl, lm[fin, c])[0][k]) for c in range(2))
    return {"step": (out[0], out[1]), "load": load, "seasonal": bool(seasonal), "n_before": nb, "n_after": na,
            "beta": betas, "names": names, "pattern": _rel_pattern(mjd[sel], mask, reach)}


def corrected(fit):
    """Station step minus its loading step (zero correction where the loading step is missing)."""
    if fit is None:
        return None
    s, l = fit["step"], fit.get("load")
    return (s[0], s[1]) if l is None else (s[0] - l[0], s[1] - l[1])


def _rel_pattern(days, mask, reach=FIT_REACH_D):
    L = int(mask[1]) - int(mask[0])
    p = np.zeros(L + 2 * reach + 1, bool)
    rel = np.asarray(days, np.int64) - (int(mask[0]) - reach)
    rel = rel[(rel >= 0) & (rel < len(p))]
    p[rel] = True
    return p


def model_without_step(t, mask, fit):
    """The fitted offset, rate and seasonal terms (no mask step, no nuisance steps) at days t, per component."""
    t = np.asarray(t, float)
    X, names = design_matrix(t, mask, fit["seasonal"], ())
    keep = [i for i, n in enumerate(names) if n != "step"]
    out = []
    for beta in fit["beta"]:
        coef = np.array([beta[fit["names"].index(names[i])] for i in keep])
        out.append(X[:, keep] @ coef)
    return np.column_stack(out)


# ---------------------------------------------------------------------------
# sites and d3
# ---------------------------------------------------------------------------

def site_vectors(station_steps, site_of):
    """{site: (E, N)} median over the site's stations with an estimate. station_steps: {station: (E, N) or
    None}; site_of: {station: site}."""
    by = {}
    for st, v in station_steps.items():
        if v is None or st not in site_of:
            continue
        by.setdefault(site_of[st], []).append(v)
    return {s: (float(np.median([x[0] for x in vs])), float(np.median([x[1] for x in vs]))) for s, vs in by.items()}


def kth_largest(values, k=3):
    v = sorted((float(x) for x in values), reverse=True)
    return v[k - 1] if len(v) >= k else None


def d3_of(sites):
    """(d3, deciding sites) of {site: (E, N)}: third-largest horizontal length and the three largest sites;
    (None, []) with fewer than three sites."""
    if len(sites) < 3:
        return None, []
    order = sorted(sites, key=lambda s: (-math.hypot(*sites[s]), str(s)))
    return math.hypot(*sites[order[2]]), order[:3]


def residual_d3(sites, drop=(), subtract=None):
    """Third-largest |vector| after dropping sites and subtracting predicted vectors {site: (E, N)}; 0 if fewer
    than three sites remain (the missing third rank)."""
    rest = {}
    for s, v in sites.items():
        if s in drop:
            continue
        p = (subtract or {}).get(s, (0.0, 0.0))
        rest[s] = (v[0] - p[0], v[1] - p[1])
    d, _ = d3_of(rest)
    return 0.0 if d is None else d, rest


def explains(resid, d3_hat, x_mm):
    """The explain rule: residual d3 below X/2 and at most 0.5 d3_hat."""
    return resid < 0.5 * x_mm and resid <= EXPLAIN_SHARE * d3_hat


def combination_explains(r_combined, r_equipment, n_rest, d3_hat, x_mm):
    """Outcome 2 (strong combination): the co-seismic prediction together with the 4 (a) removals explains,
    the 4 (a) removals alone do not, at least 3 sites remain, and the prediction itself removes at least
    COMBO_SHARE of the residual d3 the 4 (a) removals leave (a negligible prediction cannot tip it)."""
    return bool(explains(r_combined, d3_hat, x_mm) and not explains(r_equipment, d3_hat, x_mm)
                and n_rest >= 3 and r_equipment - r_combined >= COMBO_SHARE * r_equipment)


# ---------------------------------------------------------------------------
# the random-date null
# ---------------------------------------------------------------------------

def usable_null_starts(window, lo, mask, cutoff, reach=FIT_REACH_D):
    """Start days s (of a copy of the span [lo, hi]) inside `window` (list of [a, b]) whose fit reach does not
    intersect the episode's and starts on or after the window start and ends before `cutoff`. Returns a list
    of [a, b] intervals."""
    pre = float(lo) - mask[0]                       # days from the mask start to lo
    L = mask[1] - mask[0]
    er = fit_reach(mask, reach)
    out = []
    if not window:
        return out
    wstart = min(a for a, _ in window)
    for a, b in window:
        # null mask start m = s - pre; reach [m - reach, m + L + reach]
        lo_s = max(a, int(math.ceil(wstart + reach + pre)))
        hi_s = min(b, int(math.floor(cutoff - 1 - L - reach + pre)))
        if hi_s < lo_s:
            continue
        # exclude s with reach intersecting the episode's: m + L + reach >= er0 and m - reach <= er1
        x0 = int(math.ceil(er[0] - L - reach + pre))      # first s that reaches the episode from below
        x1 = int(math.floor(er[1] + reach + pre))         # last s whose reach starts before the episode ends
        for c, d in ((lo_s, min(hi_s, x0 - 1)), (max(lo_s, x1 + 1), hi_s)):
            if d >= c:
                out.append([c, d])
    return out


def window_days(win):
    return sum(b - a + 1 for a, b in win)


def draw_days(win, rng, n):
    """n integer days uniform over the intervals."""
    lengths = np.array([b - a + 1 for a, b in win], dtype=float)
    u = rng.uniform(0.0, lengths.sum(), n)
    cum = np.r_[0.0, np.cumsum(lengths)]
    i = np.minimum(np.searchsorted(cum, u, side="right") - 1, len(win) - 1)
    return (np.array([w[0] for w in win], dtype=np.int64)[i] + np.floor(u - cum[i]).astype(np.int64)).tolist()


def null_summary(null_sites, sites):
    """The paired random-date null. null_sites: list (per date) of {site: (E, N)}; sites: the episode's
    {site: (E, N)}. At each date the subset P of the episode's sites that also have an estimate there is
    taken; the date is valid if |P| >= PAIR_MIN_SITES and |P| >= PAIR_MIN_SHARE |sites|. On a valid date the
    null d3 and the episode's d3 are both the third rank over P, so the comparison is always on the same
    sites. `share` = fraction of the valid dates where the episode's d3 exceeds the null d3 (invalid dates
    are left out); fewer than NULL_MIN_VALID valid dates: not measurable. `q95` = 95th percentile of the null d3 over valid dates (None if
    none); it is only the reference for "below threshold after removals". sigma per site and component from
    the MAD of its null estimates (at least SIGMA_MIN_DATES), else per component the largest such sigma,
    else the MAD pooled over all null estimates."""
    keys = set(sites)
    need = max(PAIR_MIN_SITES, PAIR_MIN_SHARE * len(keys))
    exceed, d3n = 0, []
    for ns in null_sites:
        p = keys & set(ns)
        if len(p) < need:
            continue
        dn = d3_of({k: ns[k] for k in p})[0]
        de = d3_of({k: sites[k] for k in p})[0]
        if dn is None or de is None:
            continue
        d3n.append(dn)
        exceed += int(de > dn)
    n = len(null_sites)
    out = {"n_dates": n, "n_valid": len(d3n), "n_exceed": exceed,
           "share": (exceed / len(d3n)) if d3n else 0.0,
           "q95": float(np.percentile(d3n, 95)) if d3n else None, "sigma": {},
           "measurable": len(d3n) >= NULL_MIN_VALID}
    raw = {}
    for s in sites:
        vals = [ns[s] for ns in null_sites if s in ns]
        if len(vals) >= SIGMA_MIN_DATES:
            v = np.asarray(vals)
            raw[s] = tuple(float(MAD_SCALE * np.median(np.abs(v[:, c] - np.median(v[:, c])))) for c in range(2))
    if raw:
        fill = (max(x[0] for x in raw.values()), max(x[1] for x in raw.values()))
    else:
        allv = [ns[s] for ns in null_sites for s in sites if s in ns]
        if not allv:
            out["sigma_filled"] = sorted(str(s) for s in sites)
            return out
        v = np.asarray(allv)
        fill = tuple(float(MAD_SCALE * np.median(np.abs(v[:, c] - np.median(v[:, c])))) for c in range(2))
    out["sigma"] = {s: raw.get(s, fill) for s in sites}
    out["sigma_filled"] = sorted(str(s) for s in sites if s not in raw)
    return out


def is_selected(d3_hat, x_mm, summary):
    """Step 4: measurable, d3_hat >= X/2 and the paired null exceeded on at least PAIR_EXCEED of the valid
    dates."""
    return bool(summary.get("measurable") and d3_hat is not None and d3_hat >= 0.5 * x_mm
                and summary.get("share", 0.0) >= PAIR_EXCEED)


def removal_threshold(x_mm, summary):
    """Reference for outcome "below threshold after removals": max(X/2, q95 of the paired null d3). The paired
    null d3 is a third rank over subsets, so it is not larger than the full-set value; the reference errs low,
    which keeps more episodes "unexplained" (inside N_open)."""
    q = summary.get("q95")
    return max(0.5 * x_mm, float(q)) if q is not None else 0.5 * x_mm


def z_of(v, sigma):
    se, sn = sigma
    if not (se > 0 and sn > 0):
        return float("inf") if (v[0] or v[1]) else 0.0
    return math.sqrt((v[0] / se) ** 2 + (v[1] / sn) ** 2)


# ---------------------------------------------------------------------------
# localisation
# ---------------------------------------------------------------------------

def station_jump(t, resid, lo, hi, window=LOCAL_WINDOW_D, min_days=LOCAL_MIN_DAYS):
    """Median of the detrended positions over [hi, hi + window) minus over [lo - window, lo); None if either has
    fewer than `min_days` valid days."""
    t = np.asarray(t)
    after = (t >= hi) & (t < hi + window)
    before = (t >= lo - window) & (t < lo)
    if after.sum() < min_days or before.sum() < min_days:
        return None
    return tuple(float(np.median(resid[after, c]) - np.median(resid[before, c])) for c in range(2))


def localised(site_jumps, sites, deciding):
    """Every deciding site: the site's jump (median over its stations) projected on its offset direction is
    at least LOCAL_SHARE of |offset|. site_jumps: {site: (E, N) or None}."""
    for s in deciding:
        j = site_jumps.get(s)
        v = sites[s]
        n = math.hypot(*v)
        if j is None or n <= 0:
            return False
        if (j[0] * v[0] + j[1] * v[1]) / n < LOCAL_SHARE * n:
            return False
    return True


# ---------------------------------------------------------------------------
# checks (pure parts)
# ---------------------------------------------------------------------------

def angle_deg(a, b):
    na, nb = math.hypot(*a), math.hypot(*b)
    if na <= 0 or nb <= 0:
        return 0.0
    c = max(-1.0, min(1.0, (a[0] * b[0] + a[1] * b[1]) / (na * nb)))
    return math.degrees(math.acos(c))


def incoherent(sites, sigma, dist_km):
    """Check 4 (c): two sites within INCOHERENCE_KM, both with z >= Z_SIG, offset directions differing by more
    than INCOHERENCE_DEG. dist_km(a, b) gives the distance of two sites."""
    sig = [s for s in sites if z_of(sites[s], sigma.get(s, (0.0, 0.0))) >= Z_SIG]
    for i, a in enumerate(sig):
        for b in sig[i + 1:]:
            if dist_km(a, b) <= INCOHERENCE_KM and angle_deg(sites[a], sites[b]) > INCOHERENCE_DEG:
                return True
    return False


def campaign(count, n_stations, null_counts):
    """Check 4 (b): code-1 steps inside the mask at >= 3 footprint stations or >= 30 % of them, and the count
    above the 95th percentile of the same count at the random dates."""
    if n_stations <= 0 or not len(null_counts):
        return False
    big = count >= CAMPAIGN_MIN or count >= CAMPAIGN_SHARE * n_stations
    return bool(big and count > float(np.percentile(null_counts, CAMPAIGN_Q)))


def recurrence(sites, deciding, d3_hat, shifted):
    """Check 5 from the shifted-year estimates (list of {site: (E, N)}, usable shifts only). Returns
    dict(computable, vectors, size)."""
    if len(shifted) < SHIFT_MIN_USABLE:
        return {"computable": False, "vectors": False, "size": False, "n": len(shifted)}
    d3s = [d3_of(s)[0] for s in shifted]
    d3s = [x for x in d3s if x is not None]
    size = bool(d3s) and float(np.median(d3s)) >= SHIFT_SHARE * d3_hat
    vec = True
    for s in deciding:
        v = sites[s]
        n = math.hypot(*v)
        proj = [(x[s][0] * v[0] + x[s][1] * v[1]) / n for x in shifted if s in x] if n > 0 else []
        # the median needs as many shifts at the site as the check needs usable shifts
        if len(proj) < SHIFT_MIN_USABLE or float(np.median(proj)) < SHIFT_SHARE * n:
            vec = False
            break
    return {"computable": True, "vectors": bool(vec), "size": bool(size), "n": len(shifted)}


# ---------------------------------------------------------------------------
# the outcome (section 4, exhaustive order)
# ---------------------------------------------------------------------------

def decide_outcome(r, gates=None):
    """Outcome of one selected episode from the check results `r`:

      known            check 1 strict match (bool)
      quake_strong     check 2 strong explains (bool); quake_strong_combo: with 4 (a) removals it explains,
                       4 (a) alone does not, and >= 3 sites remain (bool)
      quake_weak, post, equip_a, equip_b, equip_c, volcanic: weak checks that explain (bool)
      recur            dict from `recurrence`
      volcanic_computable (bool), volcanic_available (bool)
      localised (bool), n_sig_sites (int, after all removals), resid_all (float), threshold (float)

    gates: {"recurrence_strong": bool (vector form stays strong), "incoherence": bool (check 4 (c) in use)}.
    Returns (outcome, by), with `by` the check that decided it."""
    g = {"recurrence_strong": True, "incoherence": True}
    g.update(gates or {})
    rec = r.get("recur") or {"computable": False, "vectors": False, "size": False}
    if r.get("known"):
        return "explained_strong", "known"
    if r.get("quake_strong"):
        return "explained_strong", "coseismic"
    if g["recurrence_strong"] and rec.get("vectors"):
        return "explained_strong", "recurrence_vectors"
    if r.get("quake_strong_combo"):
        return "explained_strong_combination", "coseismic+equipment_a"
    weak = [("quake_weak", "coseismic_weak"), ("post", "postseismic"), ("equip_a", "equipment_a"),
            ("equip_b", "equipment_b"), ("equip_c", "equipment_c")]
    for key, name in weak:
        if key == "equip_c" and not g["incoherence"]:
            continue
        if r.get(key):
            return "explained_weak", name
    if rec.get("size"):
        return "explained_weak", "recurrence_size"
    if not g["recurrence_strong"] and rec.get("vectors"):
        return "explained_weak", "recurrence_vectors"
    if r.get("volcanic"):
        return "explained_weak", "volcanic"
    if not r.get("localised"):
        return "not_localised", "localisation"
    if r.get("n_sig_sites", 0) < MIN_SIG_SITES:
        return "not_significant", "significance"
    if r.get("resid_all", 0.0) < r.get("threshold", 0.0):
        return "below_threshold_after_removals", "threshold"
    if not rec.get("computable"):
        return "untestable", "recurrence_not_computable"
    if not r.get("volcanic_available", True):
        return "untestable", "volcanic_list_unavailable"
    if not r.get("volcanic_computable", True):
        return "untestable", "volcanic_not_computable"
    return "unexplained", None


def in_n_open(outcome):
    return outcome not in STRONG_OUTCOMES


# ---------------------------------------------------------------------------
# statements and gates (section 7)
# ---------------------------------------------------------------------------

def poisson_upper(n, cl=0.95):
    from scipy.stats import chi2
    return float(chi2.ppf(cl, 2 * (int(n) + 1)) / 2.0)


def rate_statement(n_open, eps_low, exposure_years):
    """R95 and the gates: 'not informative' (eps_low < 0.5), 'beyond validated density' (2 R95 > 0.1)."""
    n95 = poisson_upper(n_open)
    out = {"n_open": int(n_open), "n95": n95, "eps_low": eps_low, "T": exposure_years, "R95": None,
           "label": None}
    if eps_low is None or not eps_low > 0 or not exposure_years > 0:
        out["label"] = "not informative"
        return out
    r95 = n95 / (eps_low * exposure_years)
    out["R95"] = r95
    if eps_low < GATE_EFFICIENCY:
        out["label"] = "not informative"
    elif 2.0 * r95 > GATE_DENSITY:
        out["label"] = "beyond validated density"
    else:
        out["label"] = "rate limit"
    return out


def gate_share(hits, n, limit):
    """(share, tripped) of a gate on injections; tripped if the share exceeds the limit. Without injections the
    gate is not evaluable: (None, None); the caller decides the conservative side."""
    if not n:
        return None, None
    s = hits / n
    return s, bool(s > limit)
