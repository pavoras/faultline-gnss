"""T024. Half-open calendar arithmetic throughout. No file access here.
Real data only through lock.load_station_prelock(end=58484), never catalogues.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import math
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import eye, hstack, vstack, csr_matrix

from . import lock, io_ngl

SETTINGS = dict(
    end=58484,
    seed=24024,
    radius=6371000,
    boundaries=[1, 50, 300, 1000, 5000],
    bands=["B0", "B1", "B2", "B3", "B4"],
    span_years=3,
    days=1096,
    split=30,
    year=365.25,
    periods=[365.25, 182.625],
    flank=30,
    flank_min=21,
    offset=2,
    rank=1e-10,
    iterations=20,
    huber=1.345,
    mad=1.4826,
    minimum=0.01,
    convergence=0.01,
    samples=100,
    frequencies=256,
    spectrum_periods=[730.5, 2],
    shifts=[-4, -3, -2, -1, 1, 2, 3, 4],
    anniversary_pad=30,
    shams=20,
    reference_q=0.99,
    reference_n=200,
    reference_sites=10,
    floor_q=[0.1, 0.9],
    durations=[7, 30, 90],
    coverage=0.8,
    gap_divisor=3,
    long_span=270,
    half_min=[2, 3, 3],
    levels=[[0.05, 0.65], [0.35, 0.95]],
    side=2,
    lp=1e-8,
    margin=0.98,
    return_fraction=0.25,
    multipliers=[1, 1.5, 2, 3],
    tau=[3, 14, 60, 365],
    lags=[0, 1, 3, 7, 14, 30, 60, 90, 180, 365],
    clip=4,
    products=90,
    epoch_min=90,
    ridge=0.01,
    white=0.01,
    repeats=199,
    cutoff_rank=190,
    short=[2, 4, 7, 14],
    long=[30, 60, 90, 180, 365],
    epsilon=1e-12,
    tail=0.999,
    edge_days=7,
    edge_q=0.95,
    maxima_q=[0.5, 0.9, 0.99],
    correlation_days=365,
    diagnostic_n=20,
    scores_n=1000,
    ratio_bounds=[0.5, 2],
    correlation_limit=0.2,
    shift=365,
    work_pad=2,
    height=0.001,
    sigma_factor=5,
    sigma_floor=0.00001,
    spike=8,
    remote_sites=3,
    remote_days=2,
    remote_m=1000000,
    recurrence_n=3,
    recurrence_hits=2,
    recurrence_fraction=0.5,
    preceding=365,
    trials=50,
    orientations=["H", "V"],
    ladder=[1, 2, 4, 8, 16, 32, 64],
    equal=16,
    control_ladder=[2, 4, 8, 16],
    dropout=3,
    tolerance=1e-6,
    era=2010,
    time_factor=2,
    duration_factor=2,
    targets=[0.5, 0.9],
    boot=2000,
    interval=[0.05, 0.95],
    min_sites=10,
    primary_bands=["B1", "B2"],
    primary_days=[7, 30],
    recovery_limit=16,
    confusion_limit=5,
    rate_limit=0.1,
    share_limit=0.05,
    sampled=20,
    workers=4,
    timeout=3600,
    timing_limit=600,
    synthetic_seed=240240,
    plant_years=10,
    plant_mm=[1, 20],
    outliers=0.01,
    gaps=0.1,
    noise_mm=1,
    outlier_mm=10,
)
K = SETTINGS


def rng(*suffix):
    key = "|".join(map(str, ("T024", K["seed"], *suffix)))
    return np.random.Generator(np.random.PCG64(int(sha256(key.encode()).hexdigest()[:16], 16)))


def band(m):
    return (
        "B0"
        if m < K["boundaries"][0]
        else next("B" + str(i) for i, r in enumerate(K["boundaries"][1:], 1) if m <= r)
    )


def anniversary(t, years):
    x = io_ngl.mjd_to_date(int(t))
    try:
        y = x.replace(year=x.year + years)
    except ValueError:
        y = x.replace(year=x.year + years, month=3, day=1)
    return io_ngl.date_to_mjd(y)


def quantile(x, p):
    if not len(x):
        return None
    i = math.ceil(p * len(x)) - 1
    return np.partition(x, i)[i]


def mad(x):
    return K["mad"] * np.median(abs(x - np.median(x, axis=0)), axis=0)


def frame(lat, lon):
    p, l = np.radians([lat, lon])
    a, b, c, d = np.cos(p), np.sin(p), np.cos(l), np.sin(l)
    return np.array([[-d, c, 0], [-b * c, -b * d, a], [a * c, a * d, b]])


def midpoint(a, b):
    v = a[2] + b[2]
    h = np.hypot(*v[:2])
    return frame(
        np.degrees(np.arctan2(v[2], h)),
        0 if h <= np.finfo(float).eps * 2 else np.degrees(np.arctan2(v[1], v[0])),
    )


@dataclass
class Station:
    name: str
    axes: np.ndarray
    d: np.ndarray
    x: np.ndarray  # original ENU metres
    sigma: np.ndarray
    height: np.ndarray
    bad: np.ndarray
    work: dict
    seismic: tuple

    def __post_init__(self):
        if (
            self.d.dtype.kind not in "iu"
            or np.any(self.d >= K["end"])
            or np.any(self.d[1:] <= self.d[:-1])
            or any(t >= K["end"] for t in (*self.work, *self.seismic))
        ):
            raise lock.LockViolation(self.name)

    def valid(self):
        return ~self.bad & np.isfinite(self.x).all(1) & np.isfinite(self.sigma).all(1)

    def logs(self):
        return set(self.work).union(self.seismic)

    def shifted(self):
        # Drop dates at and beyond the exclusive lock before forming any windows.
        n = self.d.searchsorted(K["end"] - K["shift"])

        def ok(t):
            return t + K["shift"] < K["end"]

        return replace(
            self,
            d=self.d[:n] + K["shift"],
            x=self.x[:n],
            sigma=self.sigma[:n],
            bad=self.bad[:n],
            height=self.height[:n],
            work={t + K["shift"]: v for t, v in self.work.items() if ok(t)},
            seismic=tuple(t + K["shift"] for t in self.seismic if ok(t)),
        )


@dataclass(frozen=True)
class Edge:
    ids: tuple
    site: str
    m: float
    lo: int
    hi: int  # exclusive
    changes: str = "-"

    def __post_init__(self):
        lock.check_range(self.lo, self.hi)
        if self.ids[0] >= self.ids[1]:
            raise ValueError("unordered or duplicate endpoint")

    @property
    def band(self):
        return band(self.m)


def common(a, b, edge):
    if (a.name, b.name) != edge.ids:
        raise ValueError("identity")
    d, i, j = np.intersect1d(a.d, b.d, assume_unique=True, return_indices=True)
    mask = (d >= edge.lo) & (d < edge.hi) & a.valid()[i] & b.valid()[j]
    d, x, y = d[mask], a.x[i[mask]], b.x[j[mask]]
    mid = midpoint(a.axes, b.axes)
    raw = (x @ (a.axes @ mid.T) - y @ (b.axes @ mid.T)) * 1000
    same = bool(len(d) and np.array_equal(x - x[0], y - y[0]))
    return d, raw, same, mid


def segments(d):
    return np.r_[0, np.cumsum(np.diff(d) > K["split"] + 1)] if len(d) else np.array([], int)


def admit(columns):
    keep, norm = [], []
    for i, x in enumerate(columns):
        n = np.linalg.norm(x)
        if n:
            trial = norm + [x / n]
            s = np.linalg.svd(np.column_stack(trial), compute_uv=False)
            if len(s) == len(trial) and s[-1] > s[0] * K["rank"]:
                norm = trial
                keep.append(i)
    return keep


def fit(d, x, logs):
    seg = segments(d)
    cols = {("segment", int(n)): seg == n for n in np.unique(seg)}
    dt = (d - d[0]).astype(float)
    cols["rate"] = dt / K["year"]
    for p in K["periods"]:
        w = 2 * np.pi * dt / p
        cols["sin" + str(p)], cols["cos" + str(p)] = np.sin(w), np.cos(w)
    base = len(cols)
    omitted = []
    for t in sorted(logs):
        l, i, r = d.searchsorted([t - K["flank"], t, t + K["flank"]])
        if min(i - l, r - i) >= K["flank_min"] and seg[l] == seg[r - 1]:
            cols[("step", t)] = (seg == seg[i]) & (d >= t)
        else:
            omitted.append(("flanks", t))
    ids = admit(cols.values())
    names = list(cols)
    omitted.extend(k for i, k in enumerate(names) if i not in ids)
    if ids[:base] != list(range(base)):
        return None, None, dict(omitted=omitted)
    X = np.column_stack(list(cols.values()))[:, ids]
    beta = np.linalg.lstsq(X, x, rcond=None)[0]
    for _ in range(K["iterations"]):
        r = x - X @ beta
        cap = K["huber"] * np.maximum(K["minimum"], mad(r))
        w = np.sqrt(cap / np.maximum(cap, abs(r)))
        prev = beta
        beta = np.column_stack(
            [np.linalg.lstsq(X * v[:, None], z * v, rcond=None)[0] for v, z in zip(w.T, x.T)]
        )
    delta = abs(X @ (beta - prev)).max(axis=0)
    if not np.isfinite(beta).all():
        raise ArithmeticError("nonfinite fit")
    return (
        x - X @ beta,
        x - X[:, :base] @ beta[:base],
        dict(
            coefficients={names[i]: b for i, b in zip(ids, beta)},
            omitted=omitted,
            delta=delta,
            unstable=delta > K["convergence"],
        ),
    )


def support(d, D, lo, hi):
    """Sequential attrition. A missing run exceeds the limit iff it contains
    a wholly missing subwindow of length floor(D/3)+1."""
    t = np.arange(lo + D, hi - 2 * D + 1)
    losses = dict(edge=hi - lo - len(t))
    seg = segments(d)
    left, right = d.searchsorted(t - D), d.searchsorted(t + 2 * D) - 1
    ok = np.zeros(len(t), bool)
    k = left <= right
    if np.any(k):
        start = np.minimum.reduceat(d, np.r_[0, np.flatnonzero(np.diff(seg)) + 1])
        stop = d[np.r_[np.flatnonzero(np.diff(seg)), len(d) - 1]]
        ok[k] = (
            (seg[left[k]] == seg[right[k]])
            & (start[seg[left[k]]] <= t[k] - D)
            & (stop[seg[right[k]]] >= t[k] + 2 * D - 1)
        )
    losses["split"] = int(np.count_nonzero(~ok))
    t = t[ok]
    bounds = d.searchsorted(t[:, None] + D * np.arange(-1, 3))
    ok = np.diff(bounds, axis=1).min(axis=1) >= math.ceil(K["coverage"] * D)
    losses["coverage"] = int(np.count_nonzero(~ok))
    t = t[ok]
    n = D // K["gap_divisor"] + 1
    grid = np.arange(lo, hi - n + 1)
    missing = grid[d.searchsorted(grid) == d.searchsorted(grid + n)]
    ok = missing.searchsorted(t - D) == missing.searchsorted(t + 2 * D - n + 1)
    losses["gap"] = int(np.count_nonzero(~ok))
    t = t[ok]
    losses["minimum"] = len(t) if len(t) < K["samples"] else 0
    return t, losses


def contrasts(d, x, t, D):
    a, b, c, e = d.searchsorted(t[:, None] + D * np.arange(-1, 3)).T
    v = np.vstack([np.zeros(3), x.cumsum(0)])
    return (v[e] - v[c]) / (e - c)[:, None] - (v[b] - v[a]) / (b - a)[:, None]


@dataclass
class Scan:
    edge: Edge
    d: np.ndarray
    raw: np.ndarray
    identical: bool
    mid: np.ndarray
    R: object
    Y: object
    model: dict
    windows: dict

    def family(self):
        return {D: w["use"] for D, w in self.windows.items()}

    def exposure(self, D=0):
        selected = [w["t"] for k, w in self.windows.items() if (not D or k == D) and w["use"].any()]
        return np.unique(np.concatenate(selected)) if selected else np.array([], int)


def scan(edge, stations, frozen=None, logged=False):
    a, b = (stations[n] for n in edge.ids)
    d, raw, same, mid = common(a, b, edge)
    R = Y = None
    model = {}
    if len(d) >= K["days"]:
        R, Y, model = fit(d, raw - np.median(raw, axis=0), a.logs() | b.logs())
    windows = {}
    for D in K["durations"]:
        t, loss = support(d, D, edge.lo, edge.hi)
        ready = R is not None and len(t) >= K["samples"]
        C = contrasts(d, Y if logged else R, t, D) if ready else None
        scale = mad(C) if ready else np.zeros(3)
        if not np.isfinite(scale).all():
            raise ArithmeticError("scale")
        use = (scale >= K["minimum"]) & (not same and edge.band != "B0" and ready)
        if frozen is not None:
            use &= frozen[D]
        loss["exclusion"] = len(t) if not use.any() and not loss["minimum"] else 0
        windows[D] = dict(t=t, C=C, scale=scale, use=use, loss=loss, clamped=(scale < K["minimum"]) & ready)
    return Scan(edge, d, raw, same, mid, R, Y, model, windows)


def floors(d, x, windows=None):
    if x is None:
        return {}
    inc = np.diff(x, axis=0)[np.diff(d) == 1]
    result = {1: mad(inc) / math.sqrt(2)} if len(inc) >= K["samples"] else {}
    for D in K["durations"]:
        t = windows[D]["t"] if windows else support(d, D, d[0], d[-1] + 1)[0]
        if len(t) >= K["samples"]:
            result[D] = mad(contrasts(d, x, t, D))
    return result


def spectrum(d, x, freq=None):
    if freq is None:
        freq = np.geomspace(*[1 / p for p in K["spectrum_periods"]], K["frequencies"])
    z = x - x.mean(0)
    ss = (z * z).sum(0)
    power, window = [], []
    for f in freq:
        # Exact Nyquist samples on the integer lattice have zero sine.
        phase = 2 * np.pi * f * (d - d[0])
        s, c = np.sin(phase), np.cos(phase)
        if f == 0.5:
            s[:] = 0
        X = np.column_stack([np.ones(len(d)), s, c])
        X = X[:, admit(X.T)]
        r = z - X @ np.linalg.lstsq(X, z, rcond=None)[0]
        p = np.zeros(3)
        np.divide(ss - (r * r).sum(0), ss, out=p, where=np.ptp(x, axis=0) > 0)
        power.append(np.maximum(0, p))
        window.append(s.mean() ** 2 + c.mean() ** 2)
    return np.array(power), np.array(window)


# Section 4. Freeze the nearest locally supported comparison across bands.
def flanks(d, t):
    b = np.asarray(t)[..., None] + np.arange(-K["offset"], K["offset"] + 1)
    i = d.searchsorted(b)
    return (
        np.minimum(i - d.searchsorted(b - K["flank"]), d.searchsorted(b + K["flank"]) - i) >= K["flank_min"]
    ).all(-1)


def nominal(p, stations):
    h = K["flank"] + K["offset"]
    d = p.d
    logs = [
        (s, t, c) for s in p.edge.ids for c, ts in [(1, stations[s].work), (2, stations[s].seismic)] for t in ts
    ]
    dates = np.array(sorted(t for _, t, _ in logs))
    bounds = np.split(d, np.flatnonzero(np.diff(d) > K["split"] + 1) + 1) if len(d) else []
    t = np.concatenate([np.arange(v[0] + h, v[-1] + 2 - h) for v in bounds] + [np.array([], int)])
    supported = t[flanks(d, t)] if p.Y is not None else t[:0]
    eligible = supported[dates.searchsorted(supported - h) == dates.searchsorted(supported + h)]
    rows = {}
    for s, x, c in logs:
        if c != 1 or not p.edge.lo <= x < p.edge.hi:
            continue
        partner = next(n for n in p.edge.ids if n != s)
        both = x in stations[partner].work
        other = any(x - h <= y < x + h and not (k == 1 and y == x) for _, y, k in logs)
        rows[s, x] = dict(
            edge=p.edge,
            partner=partner,
            kind=stations[s].work[x],
            unsupported=x not in supported,
            both=both,
            other=other,
        )
    return eligible, rows


def shifts(d, x, t):
    def one(b):
        l, i, r = d.searchsorted([b - K["flank"], b, b + K["flank"]])
        return np.median(x[i:r], 0) - np.median(x[l:i], 0)

    return np.array([one(b) for b in range(t - K["offset"], t + K["offset"] + 1)])


def winner(v, scale, t):
    score = abs(v / scale)
    i, j = np.unravel_index(score.argmax(), score.shape)
    return dict(S=score[i, j], b=t + i - K["offset"], component=j, vector=v[i])


def step_search(p, t):
    """Vector of signed shifts at each possible first-post day, reused by nearby dates."""
    if len(t) < K["samples"]:
        return None, None
    b = t[:, None] + np.arange(-K["offset"], K["offset"] + 1)
    grid, idx = np.unique(b.ravel(), return_inverse=True)
    i = p.d.searchsorted(grid)

    def levels(a, b):
        j = a[:, None] + np.arange(K["flank"])
        return np.nanmedian(
            np.where((j < b[:, None])[..., None], p.Y[np.minimum(j, len(p.d) - 1)], np.nan), axis=1
        )

    v = levels(i, p.d.searchsorted(grid + K["flank"])) - levels(p.d.searchsorted(grid - K["flank"]), i)
    v = v[idx.reshape(b.shape)]
    scale = mad(v[:, K["offset"]])
    if not (scale > 0).all():
        return None, None
    return scale, v


def match(p, t, station, partner, eligible, scale):
    h = K["flank"] + K["offset"]
    actual = shifts(p.d, p.Y, t)
    candidates = []
    for delta in K["shifts"]:
        y = anniversary(t, delta)
        for z in eligible[(abs(eligible - y) <= K["anniversary_pad"]) & (abs(eligible - t) >= 2 * h)]:
            if io_ngl.mjd_to_date(z).year != io_ngl.mjd_to_date(y).year:
                continue
            r = np.arange(-h, h)
            mask = r[np.isin(r + t, p.d) & np.isin(r + z, p.d)]
            if flanks(mask, 0):
                candidates.append((int(z), mask))
    draws = []
    if len(candidates) >= K["shams"]:
        for i in rng("sham", station, t, partner).permutation(len(candidates))[: K["shams"]]:
            z, r = candidates[i]
            row = dict(date=z, mask=r)
            if scale is not None:
                for key, x in [("real", t), ("sham", z)]:
                    row[key] = winner(shifts(r, p.Y[p.d.searchsorted(x + r)], 0), scale, x)
            draws.append(row)
    return dict(
        actual=actual,
        maximum=winner(actual, scale, t) if scale is not None else None,
        available=len(candidates),
        years=len({io_ngl.mjd_to_date(z).year for z, _ in candidates}),
        draws=draws,
        scale=scale,
    )


def choose(candidates):
    ok = [r for r in candidates if not (r["unsupported"] or r["both"] or r["other"])]
    return min(ok, key=lambda r: (r["edge"].m, r["partner"]), default=None)


def reference(values, site, weights=None):
    others = [
        np.tile(v, 1 if weights is None else weights.get(s, 0))
        for s, v in values.items()
        if s != site and len(v) and (weights is None or weights.get(s))
    ]
    if len(others) < K["reference_sites"] or sum(map(len, others)) < K["reference_n"]:
        return None
    return quantile(np.concatenate(others), K["reference_q"])


def diagnostics(p, stations, t, scale, v, threshold):
    jumps = []
    defined = threshold is not None and scale is not None
    if defined:
        hit = np.flatnonzero((abs(v / scale) > threshold).any((1, 2)))
        for g in np.split(hit, np.flatnonzero(np.diff(t[hit]) >= 2 * (K["flank"] + K["offset"])) + 1):
            if len(g):
                i = g[abs(v[g] / scale).max((1, 2)).argmax()]
                jumps.append(dict(t=t[i], **winner(v[i], scale, t[i])))
    out = dict(
        eligible=len(t),
        jumps=jumps,
        jumps_per_year=len(jumps) * K["year"] / len(t) if defined else None,
        floors={},
        spectra={},
    )
    if p.R is None:
        return out
    adjusted = p.R.copy()
    seg = segments(p.d)
    for j in jumps:
        b = j["b"]
        adjusted[(p.d >= b) & (seg == seg[p.d.searchsorted(b)])] -= j["vector"]
    for name, x in [("raw", p.raw), ("Y", p.Y), ("R", p.R), ("adjusted", adjusted if defined else None)]:
        out["floors"][name] = floors(p.d, x, p.windows)
        if name in ("R", "adjusted") and x is not None:
            out["spectra"][name] = spectrum(p.d, x)
    out["floors"]["change_" + p.edge.changes] = out["floors"]["R"]
    epochs = defaultdict(lambda: defaultdict(list))
    work = defaultdict(set)
    for s in p.edge.ids:
        for x, k in stations[s].work.items():
            if p.edge.lo <= x < p.edge.hi:
                work[x].add(k)
    bounds = sorted({p.edge.lo, p.edge.hi, *work})
    for l, r in zip(bounds, bounds[1:]):
        mask = (p.d >= l) & (p.d < r)
        if not mask.any():
            continue
        name = "+".join(sorted(work[l])) or "unknown"
        for lag, value in floors(p.d[mask], p.R[mask]).items():
            epochs[name][lag].append(value)
    for name, rows in epochs.items():
        out["floors"]["epoch_" + name] = {k: np.median(v, 0) for k, v in rows.items()}
    return out


# Sections 5 and 7
@dataclass(frozen=True)
class Hit:
    t: int
    D: int
    c: int
    S: float
    C: float

    def order(self):
        return -self.S, self.t, self.D, self.c

    def key(self):
        return self.t, self.D, self.c


def crossings(p, u, duration=0):
    for D, w in p.windows.items():
        if duration and D != duration:
            continue
        for c in np.flatnonzero(w["use"]):
            C = w["C"][:, c]
            S = abs(C) / w["scale"][c]
            for i in np.flatnonzero(S > u):
                yield Hit(int(w["t"][i]), D, int(c), float(S[i]), float(C[i]))


def episodes(hits):
    groups = []
    end = -math.inf
    for h in sorted(hits, key=Hit.key):
        if h.t >= end:
            groups.append(dict(start=h.t, members=[]))
        end = max(end, h.t + h.D)
        groups[-1]["members"].append(h)
        groups[-1]["end"] = end
    for g in groups:
        reps = {}
        for h in sorted(g["members"], key=Hit.order):
            reps.setdefault((h.D, h.c), h)
        g.update(
            reps=list(reps.values()),
            peak=next(iter(reps.values())),
            label="merged, unresolved" if g["end"] - g["start"] > K["long_span"] else "",
        )
    return groups


def site_groups(rows):
    # Connected intervals have a continuous union. Keep the shared-endpoint constraint.
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    last = {}
    for i, (edge, g) in sorted(enumerate(rows), key=lambda r: r[1][1]["start"]):
        for s in edge.ids:
            k = edge.site, s
            j = last.get(k)
            if j is not None and rows[j][1]["end"] > g["start"]:
                parent[root(j)] = root(i)
                if rows[j][1]["end"] >= g["end"]:
                    continue
            last[k] = i
    bins = defaultdict(list)
    for i in range(len(rows)):
        bins[root(i)].append(i)
    return [
        dict(members=v, span=max(rows[i][1]["end"] for i in v) - min(rows[i][1]["start"] for i in v))
        for v in bins.values()
    ]


def lad(f, y):
    # Minimize sum of absolute residuals with two unrestricted coefficients.
    X = csr_matrix(np.column_stack([np.ones(len(f)), f]))
    E = eye(len(f))
    A = vstack([hstack([X, -E]), hstack([-X, -E])])
    opt = {k + "_feasibility_tolerance": K["lp"] for k in ("primal", "dual")}
    # SciPy forwards the native HiGHS thread option verbatim.
    opt["threads"] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*", category=OptimizeWarning
        )
        res = linprog(
            np.r_[0.0, 0.0, np.ones(len(f))],
            A,
            np.r_[y, -y],
            bounds=[(None, None)] * 2 + [(0, None)] * len(f),
            method="highs",
            options=opt,
        )
    if not res.success or not np.isfinite(res.fun):
        raise ArithmeticError(res.message)
    return res.fun


def losses(d, y, t, D):
    f = (d - t) / D
    ramp, line = lad(f.clip(0, 1), y), lad(f, y)

    # Exact LAD step optimum: separate medians on either side. First integer
    # after the last pre-day wins all ties inside a hole.
    def cost(z):
        return abs(z - np.median(z)).sum()

    step, b = min(
        (cost(y[:i]) + cost(y[i:]), int(d[i - 1]) + 1) for i in range(K["side"], len(d) - K["side"] + 1)
    )
    # Verify the winning step with the same LP and tolerances as both alternatives.
    step = lad((d >= b).astype(float), y)
    alt = min(step, line)
    return dict(
        ramp=ramp,
        line=line,
        step=step,
        b=b,
        step_win=step < line,
        line_win=line < step,
        tie=step == line,
        passed=bool(alt > 0 and ramp <= K["margin"] * alt),
    )


def shape(d, y, h):
    t, D = h.t, h.D
    f = ((d - t) / D).clip(0, 1)
    pre, post = d < t, d >= t + D
    base = y[pre].mean()
    C = y[post].mean() - base
    halves = [y[(f > 0) & (f <= 0.5)], y[(f > 0.5) & (f < 1)]]
    levels = None
    if C and min(map(len, halves)) >= K["half_min"][K["durations"].index(D)]:
        levels = [(np.median(v) - base) / C for v in halves]
    ok = levels is not None and all(l <= v <= r for v, (l, r) in zip(levels, K["levels"]))
    full = losses(d, y, t, D)
    X = np.column_stack([np.ones(len(f)), f])
    # OLS case deletion by the hat diagonal.
    inv = np.linalg.inv(X.T @ X)
    influence = X @ inv
    residual = y - X @ (influence.T @ y)
    j = np.argmax(abs(influence[:, 1] * residual / (1 - (influence * X).sum(1))))
    keep = np.arange(len(y)) != j
    reduced = losses(d[keep], y[keep], t, D)
    after = y[post & keep].mean() - y[pre & keep].mean()
    sign = bool(after * C > 0)
    return dict(
        levels=levels,
        full=full,
        reduced=reduced,
        deleted=d[j],
        C=C,
        sign=sign,
        reject=[not ok, not full["passed"], not (sign and reduced["passed"])],
    )


def supported(d, t, D, blocks=3):
    grid = np.arange(t, t + blocks * D)
    if not len(d) or grid[-1] >= K["end"] or grid[0] < d[0] or grid[-1] > d[-1]:
        return False
    v = np.isin(grid, d)
    return bool(
        (v.reshape(blocks, D).sum(1) >= math.ceil(K["coverage"] * D)).all()
        and np.diff(np.flatnonzero(np.r_[True, v, True])).max() <= D // K["gap_divisor"] + 1
    )


def suspects(s, l, r):
    valid = s.valid()
    d, x, sigma = s.d[valid], s.x[valid], s.sigma[valid]
    high = (sigma > K["sigma_factor"] * np.maximum(K["sigma_floor"], np.median(sigma, 0))).any(1)
    consecutive = np.diff(d) == 1
    dx = np.diff(x, axis=0) * 1000
    spike = np.zeros(len(d), bool)
    available = consecutive.sum() >= K["samples"]
    if available:
        large = abs(dx) > K["spike"] * np.maximum(K["minimum"], mad(dx[consecutive]))
        spike[1:-1] = (
            consecutive[1:] & consecutive[:-1] & (large[1:] & large[:-1] & (dx[1:] * dx[:-1] < 0)).any(1)
        )
    mask = (d >= l) & (d < r)
    return dict(high=d[mask & high], spike=d[mask & spike], available=available)


def remote_index(rows):
    by_day = defaultdict(list)
    for site, mid, onset, component in rows:
        by_day[onset, component].append((site, mid))
    return dict(by_day)


def flags(p, h, stations, u, remote=()):
    t, D, c = h.t, h.D, h.c
    l, r = t - D, t + 2 * D
    lock.check_range(l, r)
    L, H = l - K["work_pad"], min(K["end"], r + K["work_pad"])
    sel = (p.d >= l) & (p.d < r)
    d, y = p.d[sel], p.R[sel, c]
    test = shape(d, y, h)
    reject = list(test["reject"])
    work = seismic = preceding = False
    complete = r + K["work_pad"] <= K["end"]
    details = {}
    removed = set()
    for s in p.edge.ids:
        st = stations[s]
        mask = st.valid() & (st.d >= L - 1) & (st.d < H) & np.isfinite(st.height)
        days = st.d[mask]
        changes = days[1:][(np.diff(days) == 1) & (abs(np.diff(st.height[mask].astype(float))) >= K["height"])]
        jobs = sorted(x for x in st.work if L <= x < H)
        work |= bool(len(changes) or jobs)
        complete &= len(days) == H - L + 1
        seismic |= any(L <= x < H for x in st.seismic)
        preceding |= any(t - K["preceding"] <= x < t for x in st.seismic)
        q = suspects(st, l, r)
        details[s] = dict(**q, height=changes, jobs=jobs, height_complete=len(days) == H - L + 1)
        removed.update([*q["high"], *q["spike"]])
    missing = t not in d or t - 1 not in d
    reasons = ["missing"] if missing else []
    retest = None
    if removed:
        keep = ~np.isin(d, list(removed))
        if not supported(np.setdiff1d(p.d, list(removed)), l, D):
            reasons.append("support")
        else:
            retest = shape(d[keep], y[keep], h)
            if retest["C"] * h.C <= 0:
                reasons.append("sign")
            if abs(retest["C"]) / p.windows[D]["scale"][c] <= u:
                reasons.append("cutoff")
            reasons.extend(
                k for k, a, b in zip(["levels", "margin", "deletion"], reject, retest["reject"]) if b and not a
            )
    context = remote if isinstance(remote, dict) else remote_index(remote)
    far = {
        site
        for day in range(t - K["remote_days"], t + K["remote_days"] + 1)
        for site, mid in context.get((day, c), ())
        if site != p.edge.site
        and K["radius"] * np.arccos(np.clip(p.mid[2] @ mid, -1, 1)) >= K["remote_m"]
    }
    w = p.windows[D]
    years = []
    for delta in K["shifts"]:
        z = anniversary(t, delta)
        i = w["t"].searchsorted(z)
        if i < len(w["t"]) and w["t"][i] == z and abs(z - t) >= 3 * D:
            years.append(w["C"][i, c])
    recur = sum(v * np.sign(h.C) >= abs(h.C) * K["recurrence_fraction"] for v in years) >= K["recurrence_hits"]
    back = None
    if supported(p.d, r, D, 1) and p.d[p.d.searchsorted(r)] - d[-1] <= K["split"] + 1:
        next_mean = p.R[(p.d >= r) & (p.d < r + D), c].mean()
        back = bool(abs(next_mean - y[d < t].mean()) <= abs(h.C) * K["return_fraction"])
    reject += [
        work,
        bool(reasons),
        len(far) >= K["remote_sites"],
        bool(len(years) >= K["recurrence_n"] and recur),
        seismic or preceding,
    ]
    unknown = {
        1: "half support" if test["levels"] is None else "",
        4: "height or padding" if not work and not complete else "",
        5: "increments" if not all(q["available"] for q in details.values()) else "",
        7: "anniversaries" if len(years) < K["recurrence_n"] else "",
        8: "padding" if not seismic and r + K["work_pad"] > K["end"] else "",
    }
    return dict(
        hit=h,
        reject=reject,
        unknown={k: v for k, v in unknown.items() if v},
        shape=test,
        quality=reasons,
        retest=retest,
        ends=details,
        remote=sorted(far),
        years=years,
        seismic=seismic,
        preceding=preceding,
        possible_return=back,
    )


def assess(p, g, stations, u, remote=()):
    results = []
    for h in g["reps"]:
        try:
            results.append(flags(p, h, stations, u, remote))
        except lock.LockViolation:
            raise
        except Exception as exc:
            results.append(dict(hit=h, error=repr(exc)))
    return results


def outcome(results, omit=0):
    if not results or any("error" in r for r in results):
        return 0, None
    pool = sorted(results, key=lambda r: r["hit"].order())
    for i in range(1, 6):
        if i == omit:
            continue
        rest = [r for r in pool if not r["reject"][i - 1]]
        if not rest:
            return i, pool[0]["hit"]
        pool = rest
    peak = pool[0]
    return next((i for i in range(6, 9) if i != omit and peak["reject"][i - 1]), 9), peak["hit"]


def audit(rows):
    counts = Counter(outcome(r)[0] for r in rows)
    checks, patterns = {}, Counter()
    remaining = len(rows)
    flow = []
    for i in range(10):
        flow.append((remaining, counts[i], remaining - counts[i]))
        remaining -= counts[i]
    if remaining:
        raise ValueError("episode imbalance")
    for i in range(1, 9):
        tests = [[v["reject"][i - 1] for v in r if "reject" in v] for r in rows]
        checks[i] = dict(
            unavailable=sum(not r or any("error" in v or i in v["unknown"] for v in r) for r in rows),
            any=sum(any(x) for x in tests),
            all=sum(bool(r) and len(r) == len(x) and all(x) for r, x in zip(rows, tests)),
            peak=sum(bool(r and r[0].get("reject", [False] * 8)[i - 1]) for r in rows),
            omit=sum(outcome(r, i)[0] == 9 for r in rows),
        )
    for r in rows:
        patterns[tuple(tuple(v.get("reject", ())) for v in r)] += 1
    return dict(
        flow=flow,
        checks=checks,
        patterns=patterns,
        no_context=counts[9],
        incomplete_context=sum(
            outcome(r)[0] == 9
            and any(v["hit"] == outcome(r)[1] and any(k >= 6 for k in v["unknown"]) for v in r)
            for r in rows
        ),
        seismic_overlap=sum(any(v.get("seismic") and v.get("preceding") for v in r) for r in rows),
        clean_peak=sum(bool(r and "reject" in r[0] and not any(r[0]["reject"][3:])) for r in rows),
    )
