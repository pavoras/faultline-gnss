"""Regional statistics of the real fields at the registered seasonal settings."""
import math

import numpy as np

from faultline import network_stage as ns
from faultline import seasonal as se


def _spread(values, starts, stops):
    """Median absolute deviation after excluding each half-open interval.

    The omitted entries are split between negative and positive infinity.
    This places the upper middle value in the same column for every row.
    """
    size = len(values)
    mid = size // 2
    counts = size - (stops - starts)
    split = starts + (mid - counts // 2)
    low = mid - (counts % 2 == 0).astype(np.intp)
    rows = np.arange(len(counts))

    def centre(a):
        for r, (start, cut, stop) in enumerate(zip(starts, split, stops)):
            a[r, start:cut] = -np.inf
            a[r, cut:stop] = np.inf
        a.partition((mid - 1, mid), axis=1)
        return (a[rows, low] + a[:, mid]) * 0.5

    med = centre(np.broadcast_to(values, (len(counts), size)).copy())
    dev = values - med[:, None]
    np.abs(dev, out=dev)
    return 1.4826 * centre(dev)


def factors(row, grid):
    """Layer 1. Locate all omitted intervals together on the sorted time grid."""
    valid = np.isfinite(row)
    years = np.unique(se.year_and_phase(grid[valid])[0])
    if len(years) < se.MIN_BIN_YEARS + 1:
        return se.seasonal_factors(row, grid)
    vals, pos = row[valid].astype(np.float64), se.knot_coordinate(grid[valid])
    knots = se._knots(pos)
    rel = np.mod(pos - knots[0], se.N_BINS)
    logf = np.zeros(len(knots))
    lower, upper = knots - se.LEAVE_OUT_SPACINGS, knots + se.LEAVE_OUT_SPACINGS
    start, stop = np.searchsorted(pos, [lower, upper])
    info = {"years": len(years), "applied": True, **se._new_tally()}
    info["knots"] = len(knots)
    for j in range(se.N_BINS):
        d = np.abs(rel - j)
        idx = np.flatnonzero(np.minimum(d, se.N_BINS - d) <= 1.0 + se._EPS)
        if len(idx) < se.MIN_BIN_VALUES:
            continue
        p = pos[idx]
        occ = np.round((p - knots[0] - j) / se.N_BINS)
        i = np.arange(j, len(knots), se.N_BINS)
        a, b = np.searchsorted(p, [lower[i], upper[i]])
        # At a knot only its own occurrence can be in the omitted
        # interval. The adjacent occurrences are at least 11 bins away.
        n_occ = len(np.unique(occ)) - (b > a).astype(int)
        use = ((len(idx) - (b - a) >= se.MIN_BIN_VALUES) & (n_occ >= se.MIN_BIN_YEARS)
               & (len(pos) - (stop[i] - start[i]) >= se.MIN_BIN_VALUES))
        if not use.any():
            continue
        i = i[use]
        sb = _spread(vals[idx], a[use], b[use])
        whole = _spread(vals, start[i], stop[i])
        for k, s, w in zip(i, sb, whole):
            if w > 0 and s > 0:
                ratio = float(s) / float(w)
                lo, hi = se.FACTOR_LIMITS
                info["clip_low"] += int(ratio < lo)
                info["clip_high"] += int(ratio > hi)
                info["knots_set"] += 1
                logf[k] = math.log(min(max(ratio, lo), hi))
    info["knots_too_few"] = len(knots) - info["knots_set"]
    f = np.full(len(row), np.nan)
    f[valid] = se._interpolate(knots, logf, pos)
    return f, info


def scaled(row, grid):
    row = np.asarray(row, dtype=np.float64)
    f, info = factors(row, grid)
    acc = se.new_summary()
    if info["applied"]:
        acc["rows_scaled"] = 1
        for k in se._new_tally():
            acc[k] = info[k]
        fv = f[np.isfinite(f)]
        acc["_sample"].append(fv[::max(1, len(fv) // 50)])
    elif np.isfinite(row).any():
        acc["rows_too_few_years"] = 1
    with np.errstate(invalid="ignore"):
        return np.clip(row / f, -se.Z_CLIP, se.Z_CLIP).astype(np.float32), acc


def _dense_group(members, matrix, valid, fields, out, group, offset):
    """Gather once per group. Keep the original member order and reduction width."""
    dof = len(fields)
    n_times = valid.shape[1]
    r, t = np.nonzero((matrix @ valid[:-1].astype(np.float32)) >= ns.MIN_VALID_SITES)
    mask = valid.ravel()
    data = [f.ravel() for f in fields]
    for base in range(0, len(r), 16384):
        i, j = r[base:base + 16384], t[base:base + 16384]
        index = members[i] * n_times + j[:, None].astype(np.int32)
        v = mask[index]
        comps = [f[index].astype(np.float64) for f in data]
        energy = comps[0] * comps[0]
        if dof == 2:
            energy += comps[1] * comps[1]
        for stat, (loo, full, n) in (("C1", ns._c1(v, comps)), ("C2", ns._c2(v, energy, dof))):
            val, whole, count = out[stat + group]
            val[i, j + offset] = np.minimum(loo, full)
            whole[i, j + offset] = full
            count[i, j + offset] = n


def dense(field, neighbourhoods, statistics, chunk=None):
    """Dense seasonal inputs. No sparse bounds, detection sorts or repeated gathers."""
    rows = {k: np.flatnonzero(nb.size >= ns.MIN_VALID_SITES) for k, nb in neighbourhoods.items()}
    if sum(map(len, rows.values())) * field.n_times * 9 * len(statistics) > ns.DENSE_MAX_BYTES:
        raise MemoryError("regional statistics exceed the dense limit")
    # Keep all-site validity counts, but gather values only for members of
    # usable neighbourhoods. Index -1 addresses the last, zero-filled row.
    zone = np.zeros(field.n_sites, bool)
    for k, nb in neighbourhoods.items():
        m = nb.members[rows[k]]
        zone[m[m >= 0]] = True
    used = np.flatnonzero(zone)
    remap = np.full(field.n_sites + 1, -1, np.int32)
    remap[used] = np.arange(len(used))
    compact = {k: (remap[nb.members[rows[k]]], nb.matrix[rows[k]][:, used]) for k, nb in neighbourhoods.items()}
    out = {}
    for k, sites in rows.items():
        shape = (len(sites), field.n_times)
        out[k] = {stat: (np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32),
                         np.zeros(shape, np.uint8)) for stat in statistics}
    valid = {g: np.zeros(field.n_times, np.int64) for g in ns.GROUPS}
    chunk = chunk or ns.default_chunk(field.n_sites)
    for start in range(0, field.n_times, chunk):
        stop = min(start + chunk, field.n_times)
        e, n, u = field.get(start, stop)
        for group, values in (("H", [e, n]), ("U", [u])):
            mask = np.isfinite(values[0])
            if len(values) == 2:
                mask &= np.isfinite(n)
            valid[group][start:stop] = mask.sum(axis=0)
            mask = np.pad(mask[used], ((0, 1), (0, 0)))
            fields = [np.pad(f[used], ((0, 1), (0, 0))) for f in values]
            for f in fields:
                f[~mask] = 0
            for k, (members, matrix) in compact.items():
                _dense_group(members, matrix, mask, fields, out[k], group, start)
    return rows, {(k, stat): a for k in out for stat, a in out[k].items()}, valid
