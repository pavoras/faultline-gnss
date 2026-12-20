"""T024 section 6. One simulated endpoint per station and repeat."""

from collections import defaultdict
from dataclasses import replace
from itertools import combinations
import numpy as np
from scipy.signal import lfilter
from .colocated import K, segments, fit, mad, rng, scan, spectrum, quantile, episodes, crossings


def kernel(z):
    """Missing channels are NaN. Product weights count both lag directions."""
    mask = np.isfinite(z).astype(float)
    x = np.nan_to_num(z)
    tau = np.array(K["tau"])
    A, B = [], []
    for h in K["lags"]:

        def products(y):
            if not h:
                return y.T @ y
            v = y[h:].T @ y[:-h]
            return v + v.T

        n = products(mask)
        B.append(np.where(n >= K["products"], products(x) / np.maximum(1, n), np.nan))
        A.append(np.r_[float(h == 0), np.exp(-h / tau)])
    A, B = np.array(A), np.array(B)
    raw = np.zeros((A.shape[1], z.shape[1], z.shape[1]))
    for i in range(z.shape[1]):
        for j in range(i + 1):
            ok = np.isfinite(B[:, i, j])
            X = A[ok]
            v = np.linalg.solve(X.T @ X + K["ridge"] * np.eye(A.shape[1]), X.T @ B[ok, i, j])
            raw[:, i, j] = raw[:, j, i] = v
    w, V = np.linalg.eigh(raw)
    q = (V * np.maximum(w[:, None, :], 0)) @ V.transpose(0, 2, 1)
    q[0] += K["white"] * np.eye(z.shape[1])
    s = np.sqrt(q.sum(0).diagonal())
    q /= np.outer(s, s)
    w, V = np.linalg.eigh(q)
    roots = (V * np.sqrt(np.maximum(w[:, None, :], 0))) @ V.transpose(0, 2, 1)
    if not np.isfinite(roots).all():
        raise ArithmeticError("covariance")
    return raw, q, roots


def noise(stations, axes):
    lo = min(s.d[0] for s in stations.values())
    hi = max(s.d[-1] for s in stations.values()) + 1
    z = np.full((hi - lo, 3 * len(stations)), np.nan)
    signals = {}
    for j, (name, s) in enumerate(sorted(stations.items())):
        valid = s.valid()
        d = s.d[valid]
        x = s.x[valid] @ (s.axes @ axes.T) * 1000
        r, y, model = fit(d, x, s.logs())
        if r is None:
            raise ArithmeticError("missing nuisance fit")
        v = np.tile(np.maximum(K["minimum"], mad(r)), (len(d), 1))
        epoch = segments(d) + np.searchsorted(sorted(s.work), d, side="right")
        for k in np.unique(epoch):
            take = epoch == k
            if take.sum() >= K["epoch_min"]:
                v[take] = np.maximum(K["minimum"], mad(r[take]))
        u = (r / v).clip(-K["clip"], K["clip"])
        z[d - lo, 3 * j : 3 * j + 3] = u - u.mean(0)
        # Y retains the logged steps. Only restore the base fit, even when
        # the station supports a step that a thinner pair mask cannot fit.
        signals[name] = (x - y, v, model)
    raw, q, roots = kernel(z)
    return dict(raw=raw, q=q, roots=roots, signals=signals, lo=lo, n=len(z), axes=axes)


def generate(model, stations, site, repeat):
    roots = model["roots"]
    white = rng("null", repeat, site).standard_normal((model["n"], len(roots), roots.shape[-1]))
    total = white[:, 0] @ roots[0]
    for j, tau in enumerate(K["tau"], 1):
        a = np.exp(-1 / tau)
        x = white[:, j] @ roots[j]
        x[1:] *= np.sqrt(1 - a * a)
        total += lfilter([1.0], [1.0, -a], x, axis=0)
    out = {}
    for j, (name, (base, scale, _)) in enumerate(model["signals"].items()):
        s = stations[name]
        valid = s.valid()
        v = base + scale * total[s.d[valid] - model["lo"], 3 * j : 3 * j + 3]
        x = s.x.copy()
        x[valid] = v @ (model["axes"] @ s.axes.T) / 1000
        out[name] = replace(s, x=x)
    return out


def simulate(model, stations, site, repeat, baseline):
    synth = generate(model, stations, site, repeat)
    scans, lost = [], {}
    for old in baseline:
        p = scan(old.edge, synth, old.family())
        for D, w in p.windows.items():
            ref = old.windows[D]
            if not np.array_equal(w["t"], ref["t"]) or not np.array_equal(p.d, old.d):
                raise ArithmeticError("mask support changed")
            for c in np.flatnonzero(ref["use"] & ~w["use"]):
                lost[p.edge.ids, D, int(c)] = len(w["t"])
        scans.append(p)
    return scans, lost


def cutoff(maxima):
    if len(maxima) != K["repeats"]:
        raise ValueError("repeat denominator")
    return sorted(x if x is not None and np.isfinite(x) else np.inf for x in maxima)[K["cutoff_rank"] - 1]


def correlation(x, y):
    if len(x) >= K["correlation_days"] and np.ptp(x) and np.ptp(y):
        return abs(np.corrcoef(x, y)[0, 1])


def diagnostics(scans):
    """Additive site contributions, including exact pooled samples."""
    out = defaultdict(list)
    channels = {}

    def corr(b, key, x, y):
        v = correlation(x, y)
        if v is not None:
            for label in (b, "all"):
                out[label, key].append(v)

    for p in scans:
        b = p.edge.band
        use = np.flatnonzero(np.any(list(p.family().values()), axis=0))
        channels[p.edge] = set(use)
        if not len(use):
            continue
        freq = 1 / np.array(K["short"] + K["long"])
        power, _ = spectrum(p.d, p.R, freq)
        n = len(K["short"])
        out[b, "spectrum"].extend(
            ((power[n:].mean(0) + K["epsilon"]) / (power[:n].mean(0) + K["epsilon"]))[use]
        )
        for a, c in combinations(use, 2):
            corr(b, "within", p.R[:, a], p.R[:, c])
        peak = 0.0
        for D, w in p.windows.items():
            t = w["t"]
            if not w["use"].any():
                continue
            l, r, k = t - D, t + 2 * D, K["edge_days"]
            gappy = (p.d.searchsorted(l + k) - p.d.searchsorted(l) < k) | (
                p.d.searchsorted(r) - p.d.searchsorted(r - k) < k
            )
            split = t.searchsorted((p.edge.lo + p.edge.hi + 1) // 2)
            for c in np.flatnonzero(w["use"]):
                C = w["C"][:, c]
                S = abs(C) / w["scale"][c]
                out[b, "tail"].append(S)
                out[b, "edge"].append(S[gappy])
                peak = max(peak, S.max())
                if min(split, len(t) - split) >= K["samples"] and mad(C[split:]) > 0:
                    out[b, "half"].append(mad(C[:split]) / mad(C[split:]))
        out[b, "max"].append(peak)
    for p, q in combinations(scans, 2):
        if not set(p.edge.ids).intersection(q.edge.ids):
            continue
        _, i, j = np.intersect1d(p.d, q.d, assume_unique=True, return_indices=True)
        for c in sorted(channels[p.edge] & channels[q.edge]):
            corr(min(p.edge, q.edge, key=lambda e: e.m).band, "shared", p.R[i, c], q.R[j, c])
    return {k: np.concatenate(v) if k[1] in ("tail", "edge") else np.array(v) for k, v in out.items()}


def summaries(parts):
    pooled = defaultdict(list)
    for part in parts:
        for key, x in part.items():
            pooled[key].append(x)
    results = {}
    for b in [*K["bands"][1:], "all"]:
        for name in ["within", "shared"] + ([] if b == "all" else ["spectrum", "half", "tail", "edge", "max"]):
            values = np.concatenate(pooled[b, name] + [np.array([])])
            n = len(values)
            if name == "max":
                for p in K["maxima_q"]:
                    results[b, "max" + str(p)] = (quantile(values, p), n)
            elif name in ("tail", "edge"):
                q = K["tail"] if name == "tail" else K["edge_q"]
                results[b, name] = (quantile(values, q) if n >= K["scores_n"] else None, n)
            else:
                results[b, name] = (np.median(values) if n >= K["diagnostic_n"] else None, n)
    return results


def compare(observed, repeats):
    results = {}
    for key, (x, n) in observed.items():
        values = [r[key][0] for r in repeats if r and r[key][0] is not None]
        med = np.median(values) if values else None
        breach = rank = None
        if med is not None and x is not None:
            rank = sum(v <= x for v in values)
            if key[1] == "episodes":
                breach = x > max(values)
            elif key[1] in ("within", "shared"):
                breach = abs(x - med) > K["correlation_limit"]
            else:
                l, h = K["ratio_bounds"]
                breach = not l * med <= x <= h * med
        results[key] = dict(
            observed=x,
            n=n,
            median=med,
            valid=len(values),
            rank=rank,
            at_least=sum(v >= x for v in values) if x is not None else None,
            breach=breach,
        )
    return results


def counts(hit_lists, u):
    result = {(b, "episodes"): (0, 1) for b in [*K["bands"][1:], "all"]}
    for b, hits in hit_lists:
        if b == "B0":
            continue
        n = len(episodes(h for h in hits if h.S > u))
        for k in [b, "all"]:
            result[k, "episodes"] = (result[k, "episodes"][0] + n, 1)
    return result


def omitted_steps(scans, u):
    """Count each in-span pair date and each overlapping raw episode once."""
    out = {b: dict(dates={}, count=0, episodes=0 if np.isfinite(u) else None) for b in K["bands"][1:]}
    pad = K["work_pad"]
    for p in scans:
        e = p.edge
        if not p.model.get("omitted") or not len(p.exposure()):
            continue
        # Failed flanks and rank-dependent step columns both leave dates out.
        dates = sorted(t for kind, t in p.model["omitted"] if kind in ("flanks", "step") and e.lo <= t < e.hi)
        if not dates:
            continue
        row = out[e.band]
        row["dates"][e.ids] = dates
        row["count"] += len(dates)
        if np.isfinite(u):
            row["episodes"] += sum(
                any(h.t - h.D - pad <= t < h.t + 2 * h.D + pad for h in g["reps"] for t in dates)
                for g in episodes(crossings(p, u))
            )
    return out


def stress(p, stations):
    a, b = p.edge.ids
    s = stations[b].shifted()
    lo = max(stations[a].d[0], s.d[0]) if len(s.d) else p.edge.hi
    hi = min(stations[a].d[-1], s.d[-1]) + 1 if len(s.d) else lo
    if hi <= lo:
        return dict(common=0, lost=len(p.d))
    shifted = scan(replace(p.edge, lo=int(lo), hi=int(hi)), {a: stations[a], b: s})
    scores = [[], []]
    lost = {}
    for D, w in p.windows.items():
        z = shifted.windows[D]
        t, i, j = np.intersect1d(w["t"], z["t"], return_indices=True)
        for c in np.flatnonzero(w["use"]):
            lost[D, c] = len(w["t"]) - (len(t) if z["use"][c] else 0)
            if z["use"][c]:
                for group, v, idx in zip(scores, (w, z), (i, j)):
                    group.extend(abs(v["C"][idx, c]) / v["scale"][c])
    return dict(
        common=len(shifted.d),
        lost=len(p.d) - len(shifted.d),
        lost_indices=lost,
        summaries=[(len(v), max(v, default=None), quantile(v, K["reference_q"])) for v in scores],
    )
