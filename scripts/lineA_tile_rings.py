"""Exact common mode for regional site rows."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from faultline import network_stage as ns


def membership(xyz, zone, inner, outer):
    """Keep the original radius queries and inner test, restricted to requested centres."""
    rows = np.flatnonzero(zone)
    tree = cKDTree(xyz)
    mask = np.zeros((len(rows), len(xyz)), dtype=np.uint8)
    radius = float(ns.chord_of_km(inner))
    for r, site in enumerate(rows):
        idx = np.asarray(tree.query_ball_point(xyz[site], float(ns.chord_of_km(outer))), dtype=np.intp)
        mask[r, idx] = (np.linalg.norm(xyz[site] - xyz[idx], axis=1) >= radius) & (site != idx)
    return mask


def _column(values, rows, mask, packed, minimum, step=64):
    """Locate both central ranks by counting ring members in blocks of sorted sites."""
    finite = np.isfinite(values)
    idx = np.flatnonzero(finite)
    if len(idx) < minimum or not finite[rows].any():
        return (), ()
    idx = idx[np.argsort(values[idx])]
    # Keep one bit per regional centre until the block counts are formed.
    # The last block is padded with sites that belong to no ring.
    pad = -len(idx) % step
    bits = np.empty((len(idx) + pad, packed.shape[1]), np.uint8)
    bits[:len(idx)] = packed[idx]
    bits[len(idx):] = 0
    counts = np.unpackbits(bits.reshape(-1, step, packed.shape[1]), axis=2, count=len(rows))
    prefix = counts.sum(axis=1, dtype=np.uint8).cumsum(axis=0, dtype=np.int32)
    keep = np.flatnonzero(finite[rows] & (prefix[-1] >= minimum))
    n = prefix[-1, keep]
    # For even n the upper middle rank can lie in a different block.
    even = np.flatnonzero(n % 2 == 0)
    targets = np.concatenate(((n - 1) // 2, n[even] // 2))
    rings = np.concatenate((keep, keep[even]))
    block = (prefix[:, rings].T <= targets[:, None]).sum(axis=1)
    before = np.where(block > 0, prefix[block - 1, rings], 0)
    cols = block[:, None] * step + np.arange(step)
    within = mask[rings[:, None], idx[np.minimum(cols, len(idx) - 1)]]
    rank = (within.cumsum(axis=1, dtype=np.uint8) <= (targets - before)[:, None]).sum(axis=1)
    middle = values[idx[block * step + rank]]
    left = middle[:len(n)]
    right = left.copy()
    right[even] = middle[len(n):]
    return rows[keep], 0.5 * (left + right)


def median(values, rows, mask, minimum, threads):
    """Sort once per time. Signed zero ties retain the original per-ring sort."""
    out = np.full(values.shape, np.nan, np.float32)
    if not len(rows) or not values.size:
        return out
    if len(rows) < 80 or np.isinf(values).any() or np.any((values == 0) & np.signbit(values)):
        lens = np.zeros(len(values), np.int64)
        lens[rows] = mask.sum(axis=1)
        rings = np.r_[0, lens.cumsum()], np.nonzero(mask)[1].astype(np.int32)
        return ns.ring_median(values, rings, minimum, threads, rows=lens > 0)
    packed = np.packbits(mask.T, axis=1)

    def work(start):
        for j in range(start, min(start + 64, values.shape[1])):
            sites, result = _column(np.ascontiguousarray(values[:, j]), rows, mask, packed, minimum)
            if len(sites):
                out[sites, j] = result

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(work, range(0, values.shape[1], 64)))
    return out
