"""T026. Times are integer MJD, horizontal components are in millimetres.

The field accepts daily records by callback. No filesystem or release authority
is needed here. Neighbourhood geometry is constant between record boundaries.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
import math
import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import beta
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import lineb_power as lb, offsets, sources
from .io_ngl import date_to_mjd, mjd_to_date

SETTINGS = {
    "seed_split": 26001, "seed_slide": 26002, "seed_control": 26003, "seed_order": 26004,
    "workers": 4, "coverage": 0.9, "release_month": 5, "check_month": 7,
    "grid": 5, "grid_origin": 0, "durations": [6, 20, 50], "window": 30, "valid": 15,
    "season": 30, "years": 5, "other": 3, "year_days": 365.25,
    "radius_days": 1461, "minimum": 150, "span_years": 3, "mad": 1.4826, "tail": 0.95, "rayleigh": 2.448,
    "site_km": 2, "cell": 1, "ring": [250, 700], "nearest": 300, "surround": 10,
    "quadrants": 3, "per_quadrant": 3, "offset": 5, "common": 3,
    "spacing": 10, "reach": 100, "neighbours": 4, "needed": 2, "density": [25, 60],
    "region": 10, "epoch": 5, "join": 100, "development": ["cascadia", "swjapan", "hawaii", "ceurope", "boso"],
    "ladder": [3, 3.5, 4, 4.5, 5, 6, 8], "target": 20, "replicates": 10, "slide_years": 8,
    "allowance": 3, "poisson": 0.95, "share_floor": 2, "share": 0.25, "balance": [0.8, 1.25],
    "pad": 5, "edge": 60, "quake": 5, "radius_log": [0.5, -0.79], "post": 6.5,
    "post_large": 7.5, "post_days": [365, 1095], "post_radius": 2, "slope": [0.5, 2], "residual": 0.5,
    "list_tol": 5, "list_km": 50, "eruption_km": 30, "eruption_days": 365,
    "jump": 0.8, "jump_days": 3, "async_days": 3, "jump_sites": 2, "disagreement": 3,
    "complete": 0.8, "loading": 0.3, "removed": 0.5, "recur": 0.7, "repeats": 2,
    "slot": 10, "busy_units": 10, "busy_cells": 3, "busy_tail": 0.995, "centring": 0.5, "centred_sites": 2,
    "gated": [4, 5, 6, 7, 8, 9, 11], "false_check": [5, 6, 8, 9, 11],
    "match": 10, "minima": {"paired": 200, "artefact": 100, "positive": 100, "events": 30, "large": 20, "kept": 20},
    "amplitudes": [3, 5, 7, 10, 14, 20, 40], "ramps": [0, 7, 20, 40],
    "sources": {"thrust": [[20, 10, 8], [60, 30, 15], [150, 60, 25]], "strike_slip": [[20, 10, 6], [60, 20, 11], [150, 40, 21]]},
    "dip": 15, "single": [10, 40], "campaign": [5, 30], "campaign_days": 30, "campaign_sites": 3,
    "translation": [5, 20], "regional": 800, "partial": [150, 300], "gap_days": 10, "control_mm": 20,
    "transient": [20, 100], "transient_years": 3, "transient_lead": 65, "log_tau": 1, "prior_years": 2, "transient_groups": 30,
    "positive_mm": [20, 40], "extra_mm": [5, 15], "loading_scale": [0.5, 1],
    "seasonal_mm": [50, 80], "seasonal_scale": [0.55, 0.7], "seasonal_years": 5,
    "estimate_hours": {"availability": 2.7, "controls": 58.6, "thresholds": 0.5, "calibration": 7.0, "scan": 2.7},
    "bound_factor": 1.5, "speed_reference_s": 134.5, "speed_centres": 48,
    "interval": 0.95,
    "recall_mag": 6, "cm": 10, "large_mm": 20, "gcmt_seconds": 60, "gcmt_km": 100, "gcmt_mag": 0.7,
    "length_log": [-2.44, 0.59], "width_log": [-1.01, 0.32], "top_m": 1000, "min_dip": 1,
    "sensitivity": 0.5, "local_limit": 0.02, "wide_min": 0.9, "single_limit": 0.01,
    "positive": 0.8, "transient_positive": 0.9, "transient_limit": 0.02, "false_limit": 0.1,
    "recall": 0.7, "accounted": 0.5
}
C = SETTINGS
LADDER = C["ladder"]
GATED = frozenset(C["gated"])
CAL, EVAL = "calibration", "evaluation"
FIRE, ACCOUNTS, CLEAR, NA = "fires", "accounts for it", "does not fire", "not testable"
LOCAL, MIXED, WIDE = "local", "local on widespread", "widespread"
RES, UNT, RAW = "residual only", "locality not testable", "raw only"
km = lb.great_circle_km


def shift(day, years):
    d = mjd_to_date(day)
    try:
        return date_to_mjd(d.replace(year=d.year + years))
    except ValueError:
        return date_to_mjd(d.replace(year=d.year + years, day=28))


def radius(duration):
    return C["window"] + duration // 2


def norm(v):
    return np.hypot(v[..., 0], v[..., 1])


def median(v, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered")
        return np.nanmedian(v, axis=axis)


def percentile(rows, n, p):
    """Finite entries followed by NaNs after sorting. Linear interpolation."""
    rows.sort(axis=1)
    f = (n - 1) * p
    i = np.arange(len(n))
    low = rows[i, np.floor(f).astype(int)]
    high = rows[i, np.ceil(f).astype(int)]
    return low + (f - np.floor(f)) * (high - low)


def scatter(grid, values, duration, indices=None, *, factors=None):
    """Return local component scales and tail-adjusted z. Closed interval
    intersections, including one common endpoint, are excluded."""
    scale = np.full_like(values, np.nan, dtype=float)
    z = np.full(len(grid), np.nan)
    valid = np.isfinite(values).all(axis=1)
    times = grid[valid]
    v = values[valid]
    if indices is None:
        targets = np.flatnonzero(valid)
    else:
        indices = np.asarray(indices, int)
        targets = indices[valid[indices]]
    if len(times) < C["minimum"]:
        return scale, z
    for start in range(0, len(targets), 256):
        idx = targets[start:start + 256]
        t = grid[idx]
        left = times.searchsorted(t - C["radius_days"])
        right = times.searchsorted(t + C["radius_days"], side="right")
        a = times.searchsorted(t - 2 * radius(duration))
        b = times.searchsorted(t + 2 * radius(duration), side="right")
        count = a - left + right - b
        first = np.minimum(np.where(a > left, left, b), len(times) - 1)
        last = np.maximum(np.where(right > b, right, a) - 1, 0)
        good = (count >= C["minimum"]) & (times[last] - times[first] >= C["span_years"] * C["year_days"])
        if not good.any():
            continue
        ii, n = idx[good], count[good]
        cols = np.arange(n.max())
        rows = left[good, None] + cols
        rows += (rows >= a[good, None]) * (b - a)[good, None]
        u = v[np.minimum(rows, len(v) - 1)]
        u[cols >= n[:, None]] = np.nan
        for k in range(2):
            x = u[..., k].copy()
            med = percentile(x, n, .5)
            scale[ii, k] = C["mad"] * percentile(abs(x - med[:, None]), n, .5)
        ok = (scale[ii] > 0).all(axis=1)
        ii = ii[ok]
        if len(ii):
            q = percentile(norm(u[ok] / scale[ii, None, :]), n[ok], C["tail"])
            factor = np.maximum(1., q / C["rayleigh"])
            if factors is not None:
                factors[ii] = factor
            z[ii] = norm(values[ii] / scale[ii]) / factor
    return scale, z


@dataclass
class Daily:
    days: np.ndarray
    en: np.ndarray
    loading: np.ndarray | None = None

    @classmethod
    def from_arrays(cls, a, loading=None):
        en = np.column_stack((a["east"], a["north"])) * 1000.
        en[a["bad_sigma"] | ~np.isfinite(en).all(axis=1)] = np.nan
        return cls(a["mjd"], en, loading)


@dataclass
class Measure:
    raw: np.ndarray
    removed: np.ndarray
    before: np.ndarray
    after: np.ndarray
    delta: np.ndarray


class Calendar:
    def __init__(self, lo, hi):
        step = C["grid"]
        self.grid = g = np.arange(lo + (C["grid_origin"] - lo) % step, hi, step)
        self.years = np.array([mjd_to_date(d).year for d in g])
        self.moves = {}
        self.seasons = []
        for k in range(-C["slide_years"], C["slide_years"] + 1):
            days = np.array([shift(d, k) for d in g])
            m = (days - g[0] + step // 2) // step
            self.moves[k] = np.where((m >= 0) & (m < len(g)), m, -1)
            if 0 < abs(k) <= C["years"]:
                width = math.ceil(C["season"] / step)
                j = m[:, None] + np.arange(-width, width + 1)
                ok = (j >= 0) & (j < len(g)) & (abs(g[0] + j * step - days[:, None]) <= C["season"])
                self.seasons.append(np.where(ok, j, -1))
        self.seasons = np.stack(self.seasons, axis=1)

    def _windows(self, daily, duration, indices):
        # Before excludes the right endpoint, after includes its left endpoint.
        g, w = self.grid[indices], C["window"]
        left = g - radius(duration)
        right = g + duration // 2
        days = daily.days
        arr = np.full((right[-1] + w - left[0], 2), np.nan)
        lo, hi = days.searchsorted([left[0], right[-1] + w])
        arr[days[lo:hi] - left[0]] = daily.en[lo:hi]

        def window(start):
            x = arr[start[:, None] - left[0] + np.arange(w)]
            n = np.isfinite(x[:, :, 0]).sum(axis=1)
            good = n >= C["valid"]
            out = np.full((len(g), 2), np.nan)
            if good.any():
                for k in range(2):
                    out[good, k] = percentile(x[good, :, k], n[good], .5)
            return out, n

        prev, n = window(left)
        post, m = window(right)
        return post - prev, n, m

    def _centre(self, delta, rem, indices):
        r = indices[np.isfinite(delta[indices, 0])]
        rem[indices] = np.nan
        if len(r):
            other = np.vstack((delta, [np.nan, np.nan]))[self.seasons[r]]
            usable = np.isfinite(other[..., 0]).any(axis=2).sum(axis=1) >= C["other"]
            other = other[usable].reshape(usable.sum(), -1, 2) if usable.any() else None
            if other is not None:
                counts = np.isfinite(other[..., 0]).sum(axis=1)
                for k in range(2):
                    rem[r[usable], k] = percentile(other[..., k].copy(), counts, .5)

    def measure(self, daily, duration, reference=None, first_change=None):
        """Reuse only unaltered windows and their unaffected seasonal medians.

        Even a constant translation can change the last bit of a difference
        of medians. Re-evaluate the suffix and propagate *every* changed delta
        through the inverse season lookup, including years before the step.
        """
        length = len(self.grid)
        if reference is None:
            ix = np.arange(length)
            delta, n, m = self._windows(daily, duration, ix)
            rem = np.empty_like(delta)
        else:
            start = self.grid.searchsorted(first_change - radius(duration), side="right")
            end = self.grid.searchsorted(daily.days[-1] + radius(duration), side="right")
            if start >= end:
                return reference
            ix = np.arange(start, end)
            part, before, after = self._windows(daily, duration, ix)
            old = reference.delta[ix]
            changed = ~((part == old) | (np.isnan(part) & np.isnan(old))).all(axis=1)
            if not changed.any() and np.array_equal(before, reference.before[ix]) and np.array_equal(after, reference.after[ix]):
                return reference
            delta, rem = reference.delta.copy(), reference.removed.copy()
            n, m = reference.before.copy(), reference.after.copy()
            delta[ix], n[ix], m[ix] = part, before, after
            dirty = np.zeros(length + 1, bool)  # -1 is the missing-season sentinel
            dirty[ix[changed]] = True
            ix = np.flatnonzero(dirty[:-1] | dirty[self.seasons].any(axis=(1, 2)))
        self._centre(delta, rem, ix)
        return Measure(delta - rem, rem, n, m, delta)

    def single(self, daily, duration, i):
        ix = np.unique(np.append(self.seasons[i], i))
        ix = ix[ix >= 0]
        delta = np.full((len(self.grid), 2), np.nan)
        delta[ix] = self._windows(daily, duration, ix)[0]
        rem = np.empty_like(delta)
        self._centre(delta, rem, np.array([i]))
        return delta[i] - rem[i]


def cell(pos, width):
    return tuple(math.floor(float(x) / width) * width for x in pos)


def xyz(pos):
    lat, lon = np.radians(pos).T
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def chord(distance):
    return 2 * np.sin(distance / (2 * lb.EARTH_RADIUS_KM))


def owner(pos, tiles):
    # Use the registered T021 cores and T022 development flags, without
    # importing the census detector or rebuilding the tiling from data.
    lat, lon = pos
    for name, row in tiles.items():
        a, b, x, y = row["core"]
        if row["run"] and a <= lat < b and x <= lon < y:
            return name
    return "cell%+04d_%+04d" % cell(pos, C["region"])


def development(row):
    return bool(set(row.get("not_blind") or ()) & set(C["development"]))


@dataclass(frozen=True)
class Site:
    names: tuple
    pos: tuple
    start: int
    end: int
    unit: str


def sites(metadata, tiles):
    """metadata[name] = (lat, lon, first day, last day inclusive)."""
    names = sorted(metadata)
    points = xyz(np.array([metadata[x][:2] for x in names]))
    edges = cKDTree(points).query_pairs(chord(C["site_km"]), output_type="ndarray")
    adj = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(names),) * 2)
    groups = defaultdict(list)
    for i, label in enumerate(connected_components(adj, directed=False)[1]):
        groups[label].append(i)
    out = []
    for group in groups.values():
        members = tuple(names[i] for i in group)
        x, y, z = points[group].mean(axis=0)
        p = (math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x)))
        out.append(Site(members, p, min(metadata[n][2] for n in members),
                        max(metadata[n][3] for n in members), owner(p, tiles)))
    return out


class Geometry:
    def __init__(self, network):
        self.sites = network
        self.pos = np.array([s.pos for s in network])
        self.tree = cKDTree(xyz(self.pos))
        self.rings = {}
        self.by_name = {n: j for j, site in enumerate(network) for n in site.names}

    def nearby(self, point, reach):
        ids = np.asarray(self.tree.query_ball_point(xyz(point), chord(reach)), int)
        d = km(*point, *self.pos[ids].T)
        order = np.lexsort((ids, d))
        return ids[order], d[order]

    def ring(self, centre):
        key = cell(self.pos[centre], C["cell"])
        if key not in self.rings:
            point = np.array(key) + C["cell"] / 2
            ids, d = self.nearby(point, C["ring"][1])
            ids = ids[d >= C["ring"][0]][:C["nearest"]]
            lat, lon = self.pos[ids].T
            quadrants = (lat >= point[0]).astype(int) * 2 + (lb.normalise_lon(lon - point[1]) >= 0)
            self.rings[key] = ids, quadrants
        return self.rings[key]

    def neighbourhoods(self, centre, grid, duration, excluded=()):
        """Disjoint grid slices. Pick on span, never on measured amplitude."""
        s = self.sites[centre]
        ids, d = self.nearby(s.pos, C["reach"])
        r = radius(duration)
        a, b = grid.searchsorted([s.start + r, s.end - r + 1])
        if b <= a:
            return
        spans = []
        cuts = {a, b}
        for j, dist in zip(ids, d):
            if j in excluded or dist < C["spacing"]:
                continue
            other = self.sites[j]
            lo, hi = grid.searchsorted([other.start + r, other.end - r + 1])
            if lo < b and hi > a and hi > lo:
                spans.append((int(j), dist, lo, hi))
                cuts.update((max(lo, a), min(hi, b)))
        cuts = sorted(cuts)
        pending = None
        for start, end in zip(cuts, cuts[1:]):
            chosen = []
            for j, dist, lo, hi in spans:
                if lo <= start < hi and all(km(*self.pos[j], *self.pos[k]) >= C["spacing"] for k in chosen):
                    chosen.append(j)
                    if len(chosen) == C["neighbours"]:
                        break
            if len(chosen) >= C["needed"]:
                rank = (int(np.searchsorted(C["density"], dist, side="right"))
                        if len(chosen) == C["neighbours"] else len(C["density"]) + 1)
                members = (centre, *chosen)
                if pending and members == pending[0] and start == pending[2]:
                    pending = members, pending[1], end, rank
                    continue
                if pending:
                    group, lo, hi, density = pending
                    yield group, np.arange(lo, hi), f"{duration}/{density}"
                pending = members, start, end, rank
        if pending:
            group, lo, hi, density = pending
            yield group, np.arange(lo, hi), f"{duration}/{density}"


def common_motion(vectors, quadrant):
    present = np.isfinite(vectors[..., 0])
    counts = np.stack([present[quadrant == i].sum(axis=0) for i in range(4)])
    valid = ((present.sum(axis=0) >= C["surround"]) &
             ((counts >= C["per_quadrant"]).sum(axis=0) >= C["quadrants"]))
    out = np.full(vectors.shape[1:], np.nan)
    if valid.any():
        out[valid] = median(vectors[:, valid])
    return out


@dataclass
class Statistic:
    vector: np.ndarray
    z: np.ndarray
    scale: np.ndarray | None = None
    factor: np.ndarray | None = None

    def scores(self, threshold, mm=None):
        return np.minimum(norm(self.vector) / (C["offset"] if mm is None else mm), self.z / threshold)


def statistic(calendar, vector, duration, indices=None, baseline=None):
    """Reuse null MAD and tail only if every contributing vector is intact.
    Changes outside the exclusion interval include propagated seasonal effects.
    A newly valid target needs its own scatter even with unchanged references.
    """
    g = calendar.grid
    factor = np.full(len(g), np.nan)
    reusable = np.empty(0, int)
    if baseline is not None:
        original, get_null = baseline
        same = ((original == vector) | (np.isnan(original) & np.isnan(vector))).all(axis=1)
        changed = g[~same]
        ix = np.arange(len(g)) if indices is None else indices
        t = g[ix]
        outer = (changed.searchsorted(t + C["radius_days"], "right") -
                 changed.searchsorted(t - C["radius_days"]))
        excluded = (changed.searchsorted(t + 2 * radius(duration), "right") -
                    changed.searchsorted(t - 2 * radius(duration)))
        valid = np.isfinite(original[ix]).all(axis=1) & np.isfinite(vector[ix]).all(axis=1)
        reusable = ix[(outer == excluded) & valid]
        indices = ix[(outer != excluded) | ~valid]
    scale, z = scatter(g, vector, duration, indices, factors=factor)
    if len(reusable):
        null = get_null()
        scale[reusable] = null.scale[reusable]
        factor[reusable] = null.factor[reusable]
        ok = reusable[np.isfinite(factor[reusable])]
        z[ok] = norm(vector[ok] / scale[ok]) / factor[ok]
    return Statistic(vector, z, scale, factor)


class Field:
    """Bounded caches local to one field. Injected fields have their own caches."""
    def __init__(self, geometry, calendar, load, indices=None, *, reference=None, first_change=None):
        self.geo, self.cal, self.indices = geometry, calendar, indices
        self.daily = lru_cache(384)(load)
        self.reference = reference
        self.first_change = first_change
        self.measure = lru_cache(1024)(self._measure)
        self.retries = {}
        self.predictions = lru_cache(256)(self._prediction)
        self.attempts = lru_cache(256)(self._attempts)
        self.repeat_scores = lru_cache(128)(self._repeat_scores)

        self.vector = lru_cache(2048)(self._vector)
        self.raw = lru_cache(768)(self._raw)
        self.motion = lru_cache(96)(self._motion)
        self.residual = lru_cache(1024)(self._residual)

    def _attempts(self, j, when, i, duration, exclude, assigned):
        shifts = dict(assigned)
        for members, _, _ in self.geo.neighbourhoods(j, self.cal.grid[when:when+1], duration, exclude):
            times = np.array([self.cal.moves[shifts.get(k, shifts[j])][i] for k in members])
            raw, residual, _ = self.series(members, duration)
            return tuple(gather(series, times[:, None]) for series in (raw, residual))
        return ()

    def _repeat_scores(self, idx, members, d, shifts):
        raw, resid, _ = self.series(members, d)
        times = shifted(self.cal, self.cal.seasons[idx].ravel(), shifts)
        times[:, self.cal.seasons[idx].ravel() < 0] = -1
        return gather(raw, times), gather(resid, times)

    def _prediction(self, j, i, d):
        return _measured(self, j, i, d, lambda a: a.loading)

    def _measure(self, n, d):
        if self.reference is None:
            return self.cal.measure(self.daily(n), d)
        ref = self.reference.measure(n, d)
        if self.daily(n) is self.reference.daily(n):
            return ref
        return self.cal.measure(self.daily(n), d, ref, self.first_change)

    def _raw(self, j, d):
        if self.reference and self.vector(j, d) is self.reference.vector(j, d):
            return self.reference.raw(j, d)
        base = (self.reference.vector(j, d), lambda: self.reference.raw(j, d)) if self.reference else None
        return statistic(self.cal, self.vector(j, d), d, self.indices, base)

    def _vector(self, j, d):
        values = [self.measure(n, d).raw for n in self.geo.sites[j].names]
        return values[0] if len(values) == 1 else median(np.stack(values))

    def _motion(self, key, d):
        ids, quadrants = self.geo.rings[key]
        if self.reference and all(self.vector(int(j), d) is self.reference.vector(int(j), d) for j in ids):
            return self.reference.motion(key, d)
        if len(ids) < C["surround"]:
            common = np.full((len(self.cal.grid), 2), np.nan)
        else:
            common = common_motion(np.stack([self.vector(int(j), d) for j in ids]), quadrants)
        # A changed surround can alter every residual and its scatter.
        return statistic(self.cal, common, d, self.indices)

    def _residual(self, j, key, d):
        if (self.reference and self.vector(j, d) is self.reference.vector(j, d)
                and self.motion(key, d) is self.reference.motion(key, d)):
            return self.reference.residual(j, key, d)
        base = None
        if self.reference and self.motion(key, d) is self.reference.motion(key, d):
            base = (self.reference.vector(j, d) - self.motion(key, d).vector,
                    lambda: self.reference.residual(j, key, d))
        return statistic(self.cal, self.vector(j, d) - self.motion(key, d).vector, d, self.indices, base)

    def series(self, members, d):
        key = cell(self.geo.pos[members[0]], C["cell"])
        self.geo.ring(members[0])
        return ([self.raw(j, d) for j in members],
                [self.residual(j, key, d) for j in members], self.motion(key, d))

    def drop_retries(self):
        """Free the removal fields at once. Each is a reference cycle (field,
        bound cache, field) that the collector finds much later, if at all."""
        for work, _ in self.retries.values():
            vars(work).clear()
        self.retries.clear()

    def drop(self):
        """Free an injected field and its arrays. It must not be used again."""
        self.drop_retries()
        vars(self).clear()


def slides(centre, replicate):
    rng = np.random.default_rng([C["seed_slide"], centre, replicate])
    k = C["slide_years"]
    return (0, *map(int, rng.choice([j for j in range(-k, k+1) if j], C["neighbours"], replace=False)))


def shifted(calendar, times, years):
    return np.stack([calendar.moves[k][times] for k in years])


def gather(stats, times):
    """Gather each site's statistic on its own dates, with no wrap-around."""
    result = np.stack([np.stack((norm(s.vector[ix]), s.z[ix])) for s, ix in zip(stats, times)])
    result.transpose(0, 2, 1)[times < 0] = np.nan
    return result


def evaluable(values):
    ok = np.isfinite(values[:, 1])
    return ok[0] & (ok[1:].sum(axis=0) >= C["needed"])


def exceeds(values, threshold):
    ok = (values[:, 0] >= C["offset"]) & (values[:, 1] >= threshold)
    return ok[0] & (ok[1:].sum(axis=0) >= C["needed"])


class Metadata:
    """Precompute the spatial predicates once per site. Dates stay site-specific."""
    def __init__(self, geometry, events=(), matches=None, steps=None, known=(), eruptions=()):
        self.geo = geometry
        self.events = list(events)
        self.matches = matches or {}
        self.steps = steps or {}
        self.known, self.eruptions = known, eruptions
        self.periods = {}
        for region, a, b, *_ in known:
            lo, hi = self.periods.get(region, (a, b))
            self.periods[region] = min(a, lo), max(b, hi)
        self.near = defaultdict(list)
        for e in events:
            if e.mag < C["quake"]:
                continue
            r = float(lb.r0_km(e.mag))
            reach = r * (C["post_radius"] if e.mag >= C["post"] else 1)
            ids, dist = geometry.nearby((e.lat, e.lon), min(reach, math.pi * lb.EARTH_RADIUS_KM))
            for j, distance in zip(ids, dist):
                self.near[j].append((e, distance <= r))
        self.spatial = lru_cache(None)(self._spatial)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "spatial"}

    def __setstate__(self, state):
        vars(self).update(state)
        self.spatial = lru_cache(None)(self._spatial)

    def _spatial(self, j):
        p = self.geo.sites[j].pos
        return ([(reg, a, b) for reg, a, b, lat, lon, r in self.known if km(*p, lat, lon) <= r + C["list_km"]],
                [t for t, lat, lon in self.eruptions if km(*p, lat, lon) <= C["eruption_km"]])

    def flags(self, j, t, d):
        s = self.geo.sites[j]
        a, b = t - radius(d) - C["pad"], t + radius(d) + C["pad"]
        edge = ((s.start >= a - C["edge"]) & (s.start <= b + C["edge"])) | (
            (s.end >= a - C["edge"]) & (s.end <= b + C["edge"]))
        co, post, listed, outside = np.zeros((4,) + np.shape(t), bool)
        for e, inner in self.near[j]:
            if inner:
                co |= (a <= e.mjd) & (e.mjd < b + 1)
            if e.mag >= C["post"]:
                days = C["post_days"][int(e.mag >= C["post_large"])]
                post |= (a - days <= e.mjd) & (e.mjd <= a)
        patches, starts = self.spatial(j)
        for reg, start, end in patches:
            lo, hi = self.periods[reg]
            outside |= (a < lo) | (b > hi)
            listed |= (start - C["list_tol"] <= b) & (end + C["list_tol"] >= a)
        for day in starts:
            listed |= (a - C["eruption_days"] <= day) & (day <= b)
        return co, post, listed, outside, edge

    def mask(self, j, grid, d):
        return np.logical_or.reduce(self.flags(j, grid, d))


def qualifies(which):
    return bool(which[0] and np.count_nonzero(which[1:]) >= C["needed"])


def classify(raw, residual, common, surround):
    r, v = qualifies(raw), qualifies(residual)
    shared = qualifies(np.logical_and(raw, residual))
    if r and common and not shared:
        return WIDE
    if v and not shared:
        return RES
    if shared:
        return MIXED if common else LOCAL
    if r:
        return RAW if surround else UNT
    return None


@dataclass
class Hit:
    centre: int
    t: int
    d: int
    unit: str
    half: str
    masked: bool
    pop: str
    strength: float
    kind: str
    raw: bool
    witnesses: tuple                 # (site, true grid index)
    d3: float
    coherence: float
    thresholds: tuple
    members: tuple                   # all sites, including nonqualifiers
    shifts: tuple


def batch(field, meta, members, ix, d, years, bound_mask=None):
    tt = shifted(field.cal, ix, years)
    for k, j in enumerate(members):
        site = field.geo.sites[j]
        days = field.cal.grid[tt[k]]
        tt[k, (days - radius(d) < site.start) | (days + radius(d) > site.end)] = -1
    raw, resid, common = field.series(members, d)
    masked = bound_mask
    if masked is None:
        masked = np.zeros(len(ix), bool)
        for j, times in zip(members, tt):
            valid = times >= 0
            if hasattr(meta, "site_masks"):
                masked[valid] |= meta.site_masks[d][j, times[valid]]
            else:
                masked[valid] |= meta.mask(j, field.cal.grid[times[valid]], d)
    return tt, gather(raw, tt), gather(resid, tt), common, masked


def hits(field, members, d, pop, half, years, data, thresholds):
    times, raw, resid, motion, masked = data
    r, v = thresholds
    take = exceeds(raw, r) | exceeds(resid, v)
    if not take.any():
        return
    centre = members[0]
    stats, residuals, _ = field.series(members, d)
    for col in np.flatnonzero(take):
        i = times[0, col]
        qr = np.minimum(raw[:, 0, col] / C["offset"], raw[:, 1, col] / r)
        qv = np.minimum(resid[:, 0, col] / C["offset"], resid[:, 1, col] / v)
        q = np.fmax(qr, qv)
        w = np.flatnonzero(q >= 1)
        cm = np.linalg.norm(motion.vector[i])
        kind = classify(qr >= 1, qv >= 1, cm >= C["common"] and motion.z[i] >= r, np.isfinite(cm))
        vectors = np.array([(stats if qr[k] >= 1 else residuals)[k].vector[times[k, col]] for k in w])
        coherence = np.linalg.norm((vectors / norm(vectors)[:, None]).mean(axis=0))
        yield Hit(centre, int(field.cal.grid[i]), d, field.geo.sites[centre].unit, half, bool(masked[col]),
                  pop, offsets.kth_largest(q[w]), kind, qualifies(qr >= 1),
                  tuple((members[k], int(times[k, col])) for k in w), offsets.kth_largest(norm(vectors)),
                  float(coherence), thresholds, members, years)


@dataclass
class Episode:
    parts: list
    labels: dict = field(default_factory=dict)
    fired: set = field(default_factory=set)
    summary: str = ""

    def __post_init__(self):
        self.peak = min(self.parts, key=lambda h: (-h.strength, h.unit, h.t, h.centre, h.d))
        self.first = min(h.t - h.d // 2 for h in self.parts)
        self.last = max(h.t + h.d // 2 for h in self.parts)


def join(rows, geo, closed=()):
    """Sweep by left endpoint, partition before linkage, no component cap."""
    ordered = sorted((x for x in rows if x.unit not in closed), key=lambda h: h.t - radius(h.d))
    active = defaultdict(dict)
    edges = []
    for i, h in enumerate(ordered):
        group = active[h.half, h.masked]
        lo = h.t - radius(h.d)
        for j in list(group):
            if group[j] < lo:
                del group[j]
        if group:
            ids = np.fromiter(group, int)
            positions = geo.pos[[ordered[k].centre for k in ids]]
            close = km(*geo.pos[h.centre], *positions.T) <= C["join"]
            edges.extend((i, k) for k in ids[close])
        group[i] = h.t + radius(h.d)
    if not edges:
        return [Episode([r]) for r in ordered]
    graph = coo_matrix((np.ones(len(edges)), np.asarray(edges).T), shape=(len(ordered),) * 2)
    components = defaultdict(list)
    for h, label in zip(ordered, connected_components(graph, directed=False)[1]):
        components[label].append(h)
    return [Episode(hs) for hs in components.values()]


def event_prediction(g, pos):
    """T021 finite-fault convention. Both planes, without ranking on data."""
    def size(coeff):
        return 1000 * 10 ** (coeff[0] + coeff[1] * g["mw"])
    length, width = size(C["length_log"]), size(C["width_log"])
    slip = g["m0"] / (sources.RIGIDITY_PA * length * width)
    planes = []
    for strike, dip, rake in (g["plane1"], g["plane2"]):
        dip = np.clip(dip, C["min_dip"], 90.)
        depth = max(g["cdepth_km"] * 1000, C["top_m"] + width / 2 * math.sin(math.radians(dip)))
        fault = sources.RectangularFault(g["clat"], g["clon"], depth, strike, dip, rake, length, width, slip)
        planes.append(1000 * fault.displacement_at(*np.asarray(pos).T, max_distance_m=None)[:, :2])
    return planes


def _measured(field, j, i, d, values):
    parts = []
    for name in field.geo.sites[j].names:
        daily = field.daily(name)
        pred = values(daily)
        if pred is None:
            return None
        # The same windows and their other-year references must be covered.
        t = field.cal.grid[i]
        required = np.zeros(len(daily.days), bool)
        for k in range(-C["years"], C["years"] + 1):
            required |= abs(daily.days - shift(t, k)) <= radius(d) + (C["season"] if k else 0)
        if not np.isfinite(pred[required & np.isfinite(daily.en[:, 0])]).all():
            return None
        pred = np.where(np.isfinite(daily.en), pred, np.nan)
        v = field.cal.single(Daily(daily.days, pred), d, i)
        if np.isfinite(v).all():
            parts.append(v)
    return np.median(parts, axis=0) if parts else None


def coseismic(field, h, meta, event_id=None):
    obs = np.array([field.vector(j, h.d)[i] for j, i in h.witnesses])
    events = {}
    for j, i in h.witnesses:
        t = field.cal.grid[i]
        r = radius(h.d) + C["pad"]
        for e, inner in meta.near[j]:
            if event_id is not None and e.id != event_id:
                continue
            if inner and t-r <= e.mjd < t+r+1 and e.id in meta.matches:
                events[e.id] = e
    for e in events.values():
        planes = event_prediction(meta.matches[e.id], [field.geo.pos[j] for j, _ in h.witnesses])
        fits = []
        for plane in planes:
            pred = [_measured(field, j, i, h.d, lambda a: (a.days[:, None] >= e.mjd) * v)
                    for (j, i), v in zip(h.witnesses, plane)]
            if any(x is None for x in pred):
                continue
            pred = np.asarray(pred)
            if np.sum(pred ** 2) > 0:
                slope = np.sum(obs * pred) / np.sum(pred ** 2)
                fits.append((offsets.kth_largest(norm(obs - pred)), slope))
        if fits:
            resid, slope = min(fits)
            if C["slope"][0] <= slope <= C["slope"][1] and resid < C["residual"] * h.d3:
                return True
    return False


def _asynchronous(daily, lo, hi, vector):
    """Earliest largest projected change in at most three elapsed days."""
    ok = (daily.days >= lo) & (daily.days <= hi) & np.isfinite(daily.en[:, 0])
    t, y = daily.days[ok], daily.en[ok]
    if len(t) < 2:
        return None, False
    best, when = -np.inf, None
    projection = y @ vector / (vector @ vector) if vector @ vector > 0 else np.zeros(len(t))
    for k in range(1, min(C["jump_days"] + 1, len(t))):
        good = np.flatnonzero(t[k:] - t[:-k] <= C["jump_days"])
        if len(good):
            change = projection[good + k] - projection[good]
            winner = change.argmax()
            if change[winner] > best:
                best, when = change[winner], int(t[good[winner] + k])
    return (when if best >= C["jump"] else None), when is not None


def _retry_field(field, stations, subtract):
    """Reuse the transformed field for different thresholds of the same item."""
    key = frozenset(stations), subtract
    if key in field.retries:
        return field.retries[key]
    geo = field.geo
    empty = set()
    if stations:
        network = geo.sites.copy()
        for j in {geo.by_name[n] for n in stations}:
            site = network[j]
            names = tuple(n for n in site.names if n not in stations)
            if not names:
                empty.add(j)
            else:
                network[j] = Site(names, site.pos, min(field.daily(n).days[0] for n in names),
                                  max(field.daily(n).days[-1] for n in names), site.unit)
        geo = Geometry(network)

    def load(n):
        a = field.daily(n)
        if not subtract:
            return a
        en = a.en - a.loading if a.loading is not None else np.full_like(a.en, np.nan)
        return Daily(a.days, en, a.loading)

    work = Field(geo, field.cal, load, field.indices)
    if not subtract:
        work.measure = field.measure
        work.motion = field.motion
        geo.rings = field.geo.rings
    if len(field.retries) >= 8:
        field.drop_retries()
    field.retries[key] = work, empty
    return work, empty


def remeasure(field, h, dropped=(), stations=(), subtract=False):
    """Reselect each surviving witness's neighbours after removal, including
    non-witnesses and replacements. Keep the assigned shifts of slid sites."""
    work, empty = _retry_field(field, stations, subtract) if stations or subtract else (field, set())
    exclude = empty.union(dropped)
    shifts = dict(zip(h.members, h.shifts))
    i = int(field.cal.grid.searchsorted(h.t))
    testable = False
    for j, when in h.witnesses:
        if j in exclude:
            continue
        attempts = work.attempts(j, when, i, h.d, frozenset(exclude), tuple(shifts.items()))
        for data, threshold in zip(attempts, h.thresholds):
            testable |= bool(evaluable(data)[0])
            if exceeds(data, threshold)[0]:
                return FIRE
    return ACCOUNTS if testable else NA


def recurrence(field, h):
    idx = int(field.cal.grid.searchsorted(h.t))
    data = field.repeat_scores(idx, tuple(h.members), h.d, tuple(h.shifts))
    q = np.fmax(*(np.minimum(v[:, 0] / C["offset"], v[:, 1] / level)
                  for v, level in zip(data, h.thresholds)))
    valid = np.isfinite(q[0]) & (np.isfinite(q[1:]).sum(axis=0) >= C["needed"])
    repeat = valid & ((q >= C["recur"]).sum(axis=0) >= C["needed"] + 1)
    shape = field.cal.seasons[idx].shape
    return int(valid.reshape(shape).any(axis=1).sum()), int(repeat.reshape(shape).any(axis=1).sum())


def _label_context(field, meta, h, g6):
    """Return states and a separate firing set. An inconclusive removal
    cannot turn a known logged change into a negative observation."""
    states = {k: CLEAR for k in range(1, 12)}
    states[10] = NA
    logged, disagreement, gaps = set(), set(), set()
    jumps, uncentred, observed, predictions = [], [], [], []
    made = daily_sites = 0
    outside = False
    edge = False
    for j, i in h.witnesses:
        t = int(field.cal.grid[i])
        lo, hi = t - radius(h.d), t + radius(h.d)
        co, post, listed, invalid, near_edge = meta.flags(j, t, h.d)
        outside |= bool(invalid)
        edge |= bool(near_edge)
        for k, condition in ((1, co), (2, post), (3, listed), (7, near_edge)):
            if condition:
                states[k] = FIRE
        vectors, removed, days = [], [], []
        has_daily = False
        for n in field.geo.sites[j].names:
            if any(lo <= x <= hi for x in meta.steps.get(n, ())):
                logged.add(n)
            m = field.measure(n, h.d)
            if min(m.before[i], m.after[i]) < C["complete"] * C["window"]:
                gaps.add(j)
            if not np.isfinite(m.raw[i]).all():
                continue
            vectors.append(m.raw[i])
            removed.append(m.removed[i])
            day, valid = _asynchronous(field.daily(n), lo, hi, m.raw[i])
            has_daily |= valid
            if day is not None:
                days.append(day)
        daily_sites += int(has_daily)
        if days:
            jumps.append(float(np.median(days)))
        if any(np.linalg.norm(x-y) > C["disagreement"] for x, y in combinations(vectors, 2)):
            disagreement.add(j)
        v = field.vector(j, h.d)[i]
        made += int(np.linalg.norm(v) > 0 and
                    np.linalg.norm(np.median(removed, axis=0)) >= C["centring"] * np.linalg.norm(v))
        observed.append(np.linalg.norm(v))
        uncentred.append(np.linalg.norm(np.median(np.add(vectors, removed), axis=0)))
        predictions.append(field.predictions(j, i, h.d))
    fired = {k for k, state in states.items() if state == FIRE}
    if outside and 3 not in fired:
        states[3] = NA
    if 1 in fired and g6 and coseismic(field, h, meta):
        states[1] = ACCOUNTS
    tests = {}
    for k, remove in ((4, logged), (6, disagreement), (7, gaps)):
        if remove:
            fired.add(k)
            tests[k] = dict(stations=remove) if k == 4 else dict(dropped=remove)
    if daily_sites < C["jump_sites"]:
        states[5] = NA
    elif len(jumps) >= C["jump_sites"] and max(jumps) - min(jumps) > C["async_days"]:
        states[5] = FIRE
    if len(predictions) < 3 or any(v is None for v in predictions):
        states[8] = NA
    elif offsets.kth_largest(norm(np.array(predictions))) >= C["loading"] * h.d3:
        fired.add(8)
        tests[8] = dict(subtract=True)
    seasonal = (offsets.kth_largest(observed) <= (1-C["removed"]) * offsets.kth_largest(uncentred)
                if len(observed) >= 3 else None)
    if made >= C["centred_sites"]:
        states[11] = FIRE
    fired.update(k for k, v in states.items() if v in (FIRE, ACCOUNTS))
    return states, fired, tests, edge, seasonal


def label_hit(field, meta, h, g6=True, cache=None):
    """Reuse witness measurements across ladder pairs. Retry and recurrence
    depend on the pair, even when the witnesses themselves are identical."""
    key = (h.d, h.witnesses, h.d3, g6)
    if cache is None:
        cache = {}
    if key not in cache:
        cache[key] = _label_context(field, meta, h, g6)
    initial, flags, tests, edge, seasonal = cache[key]
    states, fired = initial.copy(), flags.copy()
    for k, options in tests.items():
        states[k] = remeasure(field, h, **options)
        if k == 7 and edge and states[k] == NA:
            states[k] = FIRE
    years, repeat = recurrence(field, h)
    if seasonal is None or years < C["other"]:
        states[9] = NA
    elif seasonal or repeat >= C["repeats"]:
        states[9] = FIRE
        fired.add(9)
    return states, fired


def label_episode(ep, field, meta, g6=True, known=None):
    """known: the results of label_hit by id(hit), if they exist already."""
    results = [known[id(h)] if known else label_hit(field, meta, h, g6) for h in ep.parts]
    ep.fired = set.union(*(f for _, f in results))
    for k in range(1, 12):
        states = [s[k] for s, _ in results]
        ep.labels[k] = (ACCOUNTS if all(v == ACCOUNTS for v in states) else
                        FIRE if FIRE in states or ACCOUNTS in states else NA if NA in states else CLEAR)
    return ep


def busy_dates(episodes, geo, grid):
    slots = defaultdict(list)
    for ep in episodes:
        slots[ep.first // C["slot"]].append(ep)
    counts = [len(slots[k]) for k in range(grid[0] // C["slot"], grid[-1] // C["slot"] + 1)]
    limit = np.quantile(counts, C["busy_tail"])
    for group in slots.values():
        units = {e.peak.unit for e in group}
        cells = {cell(geo.pos[e.peak.centre], C["region"]) for e in group}
        fire = len(units) >= C["busy_units"] and len(cells) >= C["busy_cells"] and len(group) > limit
        for ep in group:
            ep.labels[10] = FIRE if fire else CLEAR
            if fire:
                ep.fired.add(10)


def summarise(ep, gates, clustered=(), slid=False):
    off = GATED - set(gates["enabled"])
    missing = {k for k, state in ep.labels.items() if state == NA} | off
    if slid:
        missing.discard(10)
    peak = ep.peak
    if ep.fired:
        ep.summary = "labels fire " + str(sorted(ep.fired))
    elif (peak.kind == LOCAL and gates["G3"] and peak.half == EVAL and not peak.masked
          and peak.unit not in clustered and not missing & GATED and (slid or ep.labels[10] == CLEAR)):
        ep.summary = "cause unknown"
    else:
        ep.summary = "no label fires; not testable: " + str(sorted(missing))
    return ep.summary


def split_units(dominant, tiles):
    groups = defaultdict(list)
    for unit, rank in sorted(dominant.items()):
        groups[rank, development(tiles.get(unit, {}))].append(unit)
    rng = np.random.default_rng(C["seed_split"])
    by = {}
    for key in sorted(groups):
        units = groups[key]
        rng.shuffle(units)
        start = int(rng.integers(2))
        for i, unit in enumerate(units):
            by[unit] = (CAL, EVAL)[(i + start) % 2]
    return by


def balanced(cal, evaluation):
    return cal > 0 and evaluation > 0 and C["balance"][0] <= cal / evaluation <= C["balance"][1]


def exposure(table, populations, closed=()):
    totals = Counter()
    for unit, half, pop, years in table:
        if unit not in closed and pop in populations:
            totals[half] += years
    return totals[CAL], totals[EVAL]


def provisional(table):
    a, b = exposure(table, {r[2] for r in table})
    if not balanced(a, b):
        raise ValueError("unbalanced availability")
    return C["target"] / b


def bases(counts, rate):
    """counts[population][statistic] contains [pooled c by ladder, pooled X]."""
    out = {}
    for p, values in counts.items():
        base = []
        for key in ("raw", "residual"):
            c, x = values[key]
            level = next((i for i, n in enumerate(c) if x > 0 and (n + C["allowance"]) / x <= rate), None)
            if level is None:
                break
            base.append(level)
        if len(base) == 2:
            out[p] = base
    return out


def raised(base, step):
    return {p: tuple(LADDER[x + step] for x in pair)
            for p, pair in base.items() if max(pair) + step < len(LADDER)}


def unlabelled(episodes, enabled):
    return [e for e in episodes if e.peak.raw and not e.peak.masked and not e.fired.intersection(enabled)]


def clusters(episodes, enabled):
    pool = unlabelled(episodes, enabled)
    limit = max(C["share_floor"], C["share"] * len(pool))
    counts = Counter(e.peak.unit for e in pool)
    return sorted((u for u in counts if counts[u] > limit), key=lambda u: (-counts[u], u))


def descent(steps, table, evaluate):
    """evaluate is lazy. Rebuild and relabel after *each* removal, taking
    ownership from the rebuilt peaks. Never inspect a looser step on failure."""
    history, closed, chosen, frozen = [], [], None, []
    for s in sorted(steps, reverse=True):
        gates = steps[s]
        opened = gates["thresholds"]
        if not history and not any(min(exposure(table, {p})) > 0 for p in opened):
            continue
        row = dict(step=s, populations=sorted({x[2] for x in table} - set(opened)),
                   removed=[], checks=[], passed=False)
        history.append(row)
        while True:
            a, b = exposure(table, opened, closed)
            check = dict(E_cal=a, E_eval=b, closed=list(closed), n=None, U=None)
            row["checks"].append(check)
            if not balanced(a, b):
                row["reason"] = "balance"
                break
            if not gates["G4"]:
                row["reason"] = "G4"
                break
            episodes = evaluate(s, gates, set(closed))
            n = len(unlabelled(episodes, gates["enabled"]))
            upper = offsets.poisson_upper(n, C["poisson"])
            check.update(n=n, U=upper)
            owners = clusters(episodes, gates["enabled"])
            if owners:
                closed.append(owners[0])
                row["removed"].append(owners[0])
                continue
            row["passed"] = upper * b / a <= C["target"]
            row["reason"] = "passed" if row["passed"] else "allowance"
            break
        if not row["passed"]:
            break
        chosen, frozen = s, list(closed)
    return dict(step=chosen, history=history, closed=frozen if chosen is not None else closed,
                thresholds=steps[chosen]["thresholds"] if chosen is not None else {})


def denominators(populations, controls):
    counts = Counter()
    groups, vectors = defaultdict(set), defaultdict(set)
    for x in controls:
        kind = x["kind"]
        if kind in ("N", "E"):
            continue
        p = x["pop"]
        counts[p, kind, x.get("mm") if kind == "I" else None] += 1
        if kind == "C8":
            groups[p].add(tuple(sorted(x["members"])))
            vectors[p].add(x["seed"])
        if kind == "L9":
            counts[p, x["variant"], None] += 1
    result = {}
    for p in populations:
        minima = C["minima"]
        sets = {f"I/{a}": (counts[p, "I", a], minima["paired"]) for a in C["amplitudes"]}
        for k in range(1, 9):
            sets[f"C{k}"] = counts[p, f"C{k}", None], minima["artefact"]
        for k in (4, 6, 8, 9):
            sets[f"L{k}"] = counts[p, f"L{k}", None], minima["positive"]
        for variant in ("annual", "twice"):
            sets["L9/" + variant] = counts[p, variant, None], minima["positive"] // 2
        sets["C8/neighbourhoods"] = len(groups[p]), C["transient_groups"]
        sets["C8/vectors"] = len(vectors[p]), C["transient_groups"]
        result[p] = {k: dict(distinct=n, required=m, shortfall=max(0, m-n), evaluable=n >= m)
                     for k, (n, m) in sets.items()}
    return result


def share(k, n):
    """Two-sided Clopper-Pearson limits for a distinct-item proportion."""
    alpha = (1 - C["interval"]) / 2
    limits = None if not n else [
        float(beta.ppf(alpha, k, n-k+1)) if k else 0.,
        float(beta.isf(alpha, k+1, n-k)) if k != n else 1.]
    return dict(count=k, total=n, share=k/n if n else None, exact95=limits)


def gate_step(base, step, controls, sizes=None):
    """Select the per-item measurement at this step. Each observation is a
    target-centre hit with raw and residual qualification at a ladder pair."""
    minimum = C["minima"]
    thresholds = raised(base, step)
    by = defaultdict(list)
    for item in controls:
        if item.get("eligible", True):
            by[item["kind"]].append(item)
    counts = {}

    def outcome(item, levels):
        usable = [x for x in item["outcomes"] if x["pop"] in levels
                  and tuple(x["thresholds"]) == tuple(levels[x["pop"]])]
        return min(usable, key=lambda x: (-x["strength"], x["centre"], x["t"])) if usable else None

    def rule(key, group, accept, bound, at_least=True, need=0, small=False):
        n = len(group)
        hits = sum(bool(accept(item)) for item in group)
        counts[key] = [hits, n]
        if n < need or not n:
            return small
        return hits / n >= bound if at_least else hits / n <= bound

    def kept(item):
        return not item.get("failed") and outcome(item, thresholds) is not None

    g2, close, injections = {}, [], {}
    for p in thresholds:
        paired = [x for x in by["I"] if x["pop"] == p]
        good = {}
        for mm in C["amplitudes"]:
            items = [x for x in paired if x["mm"] == mm]
            good[mm] = rule(f"G2/{p}/{mm}", items, kept, C["sensitivity"], need=minimum["paired"])
            for ramp in C["ramps"]:
                group_items = [x for x in items if x.get("ramp", 0) == ramp]
                injections[f"{p}/{mm}/{ramp}"] = share(sum(kept(x) for x in group_items), len(group_items))
        enough = all(sum(x["mm"] == a for x in paired) >= minimum["paired"] for a in C["amplitudes"])
        g2[p] = dict(sensitive=good[C["cm"]], open=enough and good[C["large_mm"]], evaluable=enough)
        if not g2[p]["open"]:
            close.append(p)
    for p in close:
        del thresholds[p]

    def group(kind):
        return [x for x in by[kind] if x["pop"] in thresholds]

    def failed(x):
        return x.get("failed", False)

    def artefacts(kind, p):
        return [x for x in group(kind) if x["pop"] == p]

    def enough(kind):
        return bool(thresholds) and all(len(artefacts(kind, p)) >= minimum["artefact"] for p in thresholds)

    def local(item):
        return failed(item) or (kept(item) and outcome(item, thresholds)["kind"] == LOCAL)

    def wide(item):
        return not failed(item) and outcome(item, thresholds)["kind"] in (WIDE, MIXED)

    g3 = True
    for kind in ("C3", "C4"):
        ok = rule("G3/" + kind, group(kind), local, C["local_limit"], False)
        g3 &= ok and enough(kind)
    g3 &= rule("G3/wide", [x for x in group("C3") if failed(x) or kept(x)],
               wide, C["wide_min"], need=minimum["kept"], small=True)
    g4 = rule("G4", group("C1"), lambda x: failed(x) or kept(x), C["single_limit"], False) and enough("C1")
    positives = {4: "L4", 5: "C2", 6: "L6", 7: "C6", 8: "L8", 9: "L9", 11: "C8"}
    injected = [x for x in group("I") if x["mm"] >= C["cm"] and kept(x)]
    enabled = []
    for k, kind in positives.items():
        pool = group(kind)
        ok = len(pool) >= minimum["positive"] and (not kind.startswith("C") or enough(kind))
        if sizes is not None:
            ok &= all(row["evaluable"] for p in thresholds for key, row in sizes[p].items()
                      if key.split("/")[0] == kind)
        retained = [x for x in pool if kept(x) or failed(x)]
        if k == 8:
            # An item whose label 8 cannot be tested is not a miss.
            untestable = [x for x in retained if not failed(x) and state(outcome(x, thresholds), 8) == NA]
            counts["G5/8/untestable"] = [len(untestable), len(retained)]
            skip = set(map(id, untestable))
            retained = [x for x in retained if id(x) not in skip]

        def fires(x):
            return not failed(x) and k in outcome(x, thresholds)["fired"]

        if k == 11 and len(retained) < minimum["kept"]:
            ok &= rule("G5/11/sparse", pool, lambda x: kept(x) or failed(x), C["transient_limit"], False)
        else:
            ok &= rule(f"G5/{k}", retained, fires, C["transient_positive"] if k == 11 else C["positive"],
                       need=minimum["kept"])
        if k in C["false_check"]:
            ok &= rule(f"G5/{k}/false", injected, fires, C["false_limit"], False, minimum["kept"])
        if ok:
            enabled.append(k)
    large = [x for x in by["E"] if x["mm"] >= C["large_mm"]]
    matched = [x for x in by["E"] if x["matched"] and kept(x)]
    g6 = rule("G6/recall", large, kept, C["recall"], need=minimum["large"])
    g6 &= rule("G6/test", matched, lambda x: outcome(x, thresholds)["accounts"], C["accounted"],
               need=minimum["kept"])
    summary = {}
    for kind, group_items in by.items():
        classes, labels = Counter(), Counter()
        for item in group_items:
            chosen = outcome(item, thresholds)
            if chosen and not failed(item):
                classes[chosen["kind"]] += 1
                labels.update(chosen["fired"])
        summary[kind] = dict(total=len(group_items), classes=dict(classes), fired=dict(labels))
    g6 = g6 and len(by["E"]) >= minimum["events"]
    failures = [k for k, ok in (("G3", g3), ("G4", g4), ("G6", g6)) if not ok]
    failures.extend(f"G5/{k}" for k in sorted(GATED - set(enabled)))
    for p, status in g2.items():
        if not status["sensitive"]:
            failures.append(f"G2/{p}/cm")
        if not status["open"]:
            failures.append(f"G2/{p}/closed")
    return dict(thresholds=thresholds, enabled=enabled, G2=g2, G3=g3, G4=g4, G6=g6,
                counts=counts, controls=summary, failed=failures, injections=injections,
                shares={key: share(*pair) for key, pair in counts.items()})


def displaced(position, azimuth, km):
    """The point `km` from `position` (lat, lon) towards `azimuth`, all in
    degrees, on the sphere of `sources`."""
    lat, lon = np.radians(position)
    a, r = math.radians(azimuth), km * 1000 / sources.EARTH_RADIUS_M
    out = math.asin(math.sin(lat) * math.cos(r) + math.cos(lat) * math.sin(r) * math.cos(a))
    turn = math.atan2(math.sin(a) * math.sin(r) * math.cos(lat), math.cos(r) - math.sin(lat) * math.sin(out))
    return math.degrees(out), (math.degrees(lon + turn) + 180) % 360 - 180


def injection(field, meta, item, *, fast=True, indices=None):
    """Add a control to daily station records before measurement. The random
    draw is shared across the paired amplitudes. Units are mm and days."""
    rng = np.random.default_rng(item["seed"])
    kind, centre = item["kind"], item["centre"]
    members = list(item["members"])
    geo = field.geo
    sites_by_name = geo.by_name
    t0 = item.get("onset", item["t"])
    amplitude = item.get("mm", C["control_mm"])
    ramp = item.get("ramp", 0)
    steps = dict(meta.steps)
    three = list(item.get("three", members[:C["campaign_sites"]]))
    target = centre
    if kind == "L6":
        target = item.get("multi", next((j for j in members if len(geo.sites[j].names) > 1), None))
        if target is None:
            raise ValueError("multi-station site required")
        if target not in three:
            three[-1] = target
    station = item.get("station", geo.sites[target].names[0])
    first = t0 - math.ceil(ramp / 2)

    def vector(interval):
        a = rng.uniform(0, 2 * math.pi)
        return rng.uniform(*interval) * np.array([math.cos(a), math.sin(a)])

    shifts = {}
    vec = {}
    if kind == "I":
        style = item["source"]
        length, width, depth = C["sources"][style][item["size"]]
        dip, rake = (C["dip"], 90) if style == "thrust" else (90, int(rng.integers(2)) * 180)
        strike = rng.uniform(0, 360)
        origin = geo.pos[centre]
        if style == "strike_slip":
            # Amendment 3: directly above the middle of a vertical strike-slip
            # fault nothing moves. The source lies one centroid depth to the side.
            origin = displaced(origin, strike + 90, depth)
        fault = sources.RectangularFault(*origin, depth * 1000, strike, dip, rake,
                                         length * 1000, width * 1000, 1)
        full = fault.displacement_at(*geo.pos.T, max_distance_m=None)[:, :2]
        scale = offsets.kth_largest(norm(full[members]))
        if not scale:
            raise ValueError("unscalable source")
        vec = full * (amplitude / scale)
    elif kind == "C1":
        vec[target] = vector(C["single"])
    elif kind == "C2":
        days = rng.choice(C["campaign_days"], C["campaign_sites"], replace=False) - C["campaign_days"] // 2
        first = t0 + int(min(days))
        for j, delta in zip(three, days):
            vec[j], shifts[j] = vector(C["campaign"]), int(delta)
    elif kind in ("C3", "C4", "C5"):
        v = vector(C["translation"])
        if kind == "C4":
            ring, _ = geo.ring(centre)
            direction = vector((1, 1))
            en = np.column_stack(sources.local_east_north(*geo.pos[centre], *geo.pos[ring].T)[:2])
            selected = set(ring[en @ direction >= 0]) - set(members)
        else:
            reach = C["regional"] if kind == "C3" else rng.uniform(*C["partial"])
            selected = geo.nearby(geo.pos[centre], reach)[0]
        vec = dict.fromkeys(selected, v)
    elif kind == "C8":
        vec = dict.fromkeys(members, vector(C["transient"]))
    elif kind in ("C6", "C7", "L4", "L6", "L8", "L9"):
        interval = C["positive_mm"] if kind.startswith("L") else (amplitude, amplitude)
        if kind == "L9" and item.get("variant", "annual") == "annual":
            interval = C["seasonal_mm"]
        step = vector(interval)
        vec = dict.fromkeys(three, step)
        if kind == "L4":
            steps[station] = np.append(steps.get(station, ()), t0)
        elif kind == "L6":
            extra = step / np.linalg.norm(step) * rng.uniform(*C["extra_mm"])
        elif kind == "L8":
            proportion = rng.uniform(*C["loading_scale"])
        elif kind == "L9":
            years = [y for y in range(-C["years"], C["years"] + 1) if y]
            if item.get("variant", "annual") == "annual":
                fraction = rng.uniform(*C["seasonal_scale"])
            else:
                years = item["repeat_years"]
                fraction = 1.
            dates = sorted(shift(t0, y) for y in years)
            first = min(t0, dates[0])
        elif kind == "C6":
            # Keep the gap inside the before-window over the full matching
            # tolerance for the assigned duration.
            gap_end = -item["d"] // 2 - C["match"]
            first = t0 + gap_end - C["gap_days"]
        elif kind == "C7":
            first = field.cal.grid[0] - max(map(radius, C["durations"]))
    else:
        raise ValueError("unknown control")

    def load(n):
        base = field.daily(n)
        j = sites_by_name[n]
        if kind == "C1" and n != station:
            return base
        days = base.days
        if kind != "I" and j not in vec:
            return base
        dt = days - t0 - shifts.get(j, 0)
        if kind == "C8":
            limit = shift(t0, C["transient_years"]) - t0
            shape = np.log1p(np.clip(dt, 0, limit) / C["log_tau"]) / math.log1p(limit / C["log_tau"])
        elif kind == "L9":
            shape = (dt >= 0) + fraction * np.searchsorted(dates, days, side="right")
        else:
            shape = np.clip(dt / ramp + .5, 0, 1) if ramp else (dt >= 0)
        signal = shape[:, None] * vec[j]
        en = base.en + signal
        loading = base.loading
        if kind == "L6" and n == station:
            en += shape[:, None] * extra
        if kind == "L8" and loading is not None:
            loading = loading + proportion * signal
        if kind == "C6" and j == centre:
            en[(dt < gap_end) & (dt >= gap_end - C["gap_days"])] = np.nan
        if kind == "C7" and j == three[-1]:
            en[:] = np.nan
        return Daily(days, en, loading)

    from copy import copy
    md = copy(meta)
    md.steps = steps
    return Field(geo, field.cal, load, indices, reference=field if fast else None, first_change=first), md


def recall_items(field, meta, dropped=None):
    """Use the T021 base nodal plane for eligibility, independent of the observations."""
    events = [e for e in meta.events if e.mag >= C["recall_mag"]]
    dependent = lb.decluster_gk74(events)
    for e in events:
        if e.id in dependent or e.id not in meta.matches:
            continue
        g = meta.matches[e.id]
        base, _ = lb.base_plane(g["plane1"], g["plane2"])
        planes = event_prediction(g, field.geo.pos)
        predicted_mm = norm(planes[int(base != tuple(g["plane1"]))])
        possible = np.flatnonzero(predicted_mm >= C["cm"])
        if len(possible) <= C["needed"]:
            continue
        centres = set()
        for j in possible:
            centres.update(field.geo.nearby(field.geo.pos[j], C["reach"])[0])
        predicted = {}
        outside = False
        for j in sorted(map(int, centres)):
            for d in C["durations"]:
                for members, times, _ in field.geo.neighbourhoods(j, field.cal.grid, d):
                    for i in times[abs(field.cal.grid[times] - e.day) <= C["match"]]:
                        valid = [k for k in members if np.isfinite(field.raw(k, d).z[i])]
                        if j not in valid or len(valid) <= C["needed"]:
                            continue
                        value = offsets.kth_largest(predicted_mm[valid])
                        if value >= C["cm"]:
                            if not any(meta.flags(k, field.cal.grid[i], d)[0] for k in members):
                                outside = True
                                if dropped is not None:
                                    dropped["unmasked_rows"] += 1
                                continue
                            predicted[j] = max(predicted.get(j, 0), value)
        if outside and dropped is not None and not predicted:
            dropped["unmasked_items"] += 1
        if predicted:
            yield dict(kind="E", t=e.day, matched=True, event=e.id, mm=max(predicted.values()),
                       centres=predicted)


def state(outcome, k):
    labels = outcome.get("labels", {})
    return labels.get(k, labels.get(str(k)))


def loading_ready(field, spec):
    """Loading predictions exist for all three injected sites at the target."""
    three = spec.get("three", ())
    if len(three) < C["campaign_sites"]:
        return False
    i = int(np.searchsorted(field.cal.grid, spec["t"]))
    return all(field.predictions(j, i, spec["d"]) is not None for j in three)


def schedule(targets, earthquakes, centres):
    """Sample each distinct target once per set. Only paired amplitudes
    deliberately repeat a target within I. Prefer disjoint sets as well."""
    rng = np.random.default_rng(C["seed_control"])
    items = list(earthquakes)
    minimum = C["minima"]
    for pop, pools in sorted(targets.items()):
        used = set()

        def sample(kind, n, pool="all", exclude=()):
            choices = pools.get(pool, ())
            order = rng.permutation(len(choices))
            rows = {}
            for i in order:
                row = choices[i]
                key = row["centre"], row["t"], row["d"]
                if key not in exclude:
                    rows.setdefault(key, row)
            for key in sorted(rows, key=used.__contains__)[:n]:
                used.add(key)
                yield dict(rows[key], kind=kind, pop=pop, seed=int(rng.integers(2**32)))

        # One onset and vector per neighbourhood. Round robin across groups
        # and stratify the selected dates across the two pre-onset years.
        groups = pools.get("prior", ())
        groups = list(groups)[:C["transient_groups"]]
        counts = [0] * len(groups)
        for _ in range(minimum["artefact"]):
            available = [i for i, g in enumerate(groups) if counts[i] < len(g["prior"])]
            if not available:
                break
            counts[min(available, key=counts.__getitem__)] += 1
        seeds = rng.choice(2**31, len(groups), replace=False)
        for row, n, seed in zip(groups, counts, seeds):
            spec = dict(row)
            choices = spec.pop("prior")
            if n:
                for part in np.array_split(choices, n):
                    t = int(rng.choice(part))
                    items.append(dict(spec, t=t, kind="C8", pop=pop, seed=int(seed)))
                    used.add((spec["centre"], t, spec["d"]))

        items.extend(sample("L6", minimum["positive"], "multi"))
        half = minimum["positive"] // 2
        seasonal = list(sample("L9", half, "seasonal"))
        for spec in seasonal:
            years = rng.choice(spec.pop("available_years"), C["repeats"], replace=False)
            items.append(dict(spec, variant="twice", repeat_years=years.tolist()))
        annual = list(sample("L9", minimum["positive"] - half, exclude={
            (x["centre"], x["t"], x["d"]) for x in seasonal}))
        for spec in annual:
            items.append(dict(spec, variant="annual"))
        # Label 8 is testable only where loading predictions cover the three
        # injected sites; L8 draws only there and reports any shortfall.
        items.extend(sample("L4", minimum["positive"]))
        items.extend(sample("L8", minimum["positive"], "loaded"))
        for k in range(1, 8):
            items.extend(sample(f"C{k}", minimum["artefact"]))
        for k, spec in enumerate(sample("I", minimum["paired"])):
            spec.update(ramp=C["ramps"][k % len(C["ramps"])],
                        source=list(C["sources"])[(k // len(C["ramps"])) % len(C["sources"])],
                        size=(k // (len(C["ramps"]) * len(C["sources"]))) % len(C["sources"]["thrust"]))
            items.extend(dict(spec, mm=a) for a in C["amplitudes"])
    # A task covers a single centre across durations and replicates. Linkage
    # is global, after all centres have returned, separately per replicate.
    items.extend(dict(kind="N", centre=j) for j in sorted(centres))
    order = np.random.default_rng(C["seed_order"])
    order.shuffle(items)
    for i, item in enumerate(items):
        item["id"] = i
    return items


def test_item(field, meta, item, *, fast=True):
    """Evaluate every threshold pair once. No evaluation-half search here."""
    event = item["kind"] == "E"
    placed = item
    if item["kind"] == "C8":
        # Amendment 3: the plan puts the item just before the onset. The onset
        # is moved later, so that no measurement interval reaches the transient.
        placed = dict(item, onset=item["onset"] + C["transient_lead"])
    if event:
        targets = [int(j) for j, x in item["centres"].items()
                   if x >= (C["large_mm"] if item["mm"] >= C["large_mm"] else C["cm"])]
    else:
        times = np.flatnonzero(abs(field.cal.grid - item["t"]) <= C["match"])
        refs = field.cal.seasons[times].ravel()
        indices = np.unique(np.concatenate((times, refs[refs >= 0]))) if fast else None
        field, meta = injection(field, meta, placed, fast=fast, indices=indices)
        targets = [item["centre"]]
    result = dict(item, outcomes=[], failed=False)
    if event:
        result.update(dropped_rows=0, eligible=False)
    best = {}
    grid = field.cal.grid
    for j in targets:
        for d in C["durations"]:
            for members, ix, pop in field.geo.neighbourhoods(j, grid, d):
                ix = ix[abs(grid[ix] - item["t"]) <= C["match"]]
                if item["kind"] == "C8":
                    ix = ix[grid[ix] + radius(d) < placed["onset"]]
                if not len(ix):
                    continue
                if event:
                    masked = np.logical_or.reduce([meta.flags(k, grid[ix], d)[0] for k in members])
                    result["dropped_rows"] += int((~masked).sum())
                    ix = ix[masked]
                    if not len(ix):
                        continue
                    result["eligible"] = True
                years = (0,) * len(members)
                data = batch(field, meta, members, ix, d, years)
                if event and not data[-1].all():
                    raise AssertionError("recall outside label-1 mask")
                for r in LADDER:
                    if not exceeds(data[1], r).any():
                        break
                    for v in LADDER:
                        for h in hits(field, members, d, pop, CAL, years, data, (r, v)):
                            if not h.raw:
                                continue
                            key = (pop, r, v)
                            previous = best.get(key)
                            if previous is None or (-h.strength, h.centre, h.t) < (
                                    -previous.strength, previous.centre, previous.t):
                                best[key] = h
    contexts, fits = {}, {}
    for (pop, r, v), h in best.items():
        states, fired = label_hit(field, meta, h, cache=contexts)
        accounts = states[1] == ACCOUNTS
        if accounts and event:
            key = h.d, h.witnesses, h.d3
            if key not in fits:
                fits[key] = coseismic(field, h, meta, item["event"])
            accounts = fits[key]
        result["outcomes"].append(dict(pop=pop, thresholds=[r, v], centre=h.centre,
            t=h.t, kind=h.kind, strength=h.strength, fired=sorted(fired),
            labels=states, accounts=accounts))
    # The result holds no array of the field. Only caches are lost here.
    if event:
        field.drop_retries()
    else:
        field.drop()
    return result

