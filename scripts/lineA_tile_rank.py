"""Top K of the real streams used by the global census."""
import math

import numpy as np

from faultline import network_stage as ns
from faultline import tier2 as t2


def _pairs(labels, sites, width):
    """Sorted unique (event, site) pairs, packed into one integer for sorting."""
    return np.divmod(np.unique(labels * width + sites), width)


def link_ordered(site, mjd, members, window):
    """The within-lag graph for a detection table in time order."""
    if not len(site) or np.any(mjd[1:] < mjd[:-1]):
        return ns.link_detections(site, mjd, members, window)
    # Each row contains the touches of one detection. A stable sort by
    # member preserves the time and tie order of the original touches.
    ms = members[site].ravel()
    order = np.argsort(ms, kind="stable")
    ms = ms[order]
    det = order // members.shape[1]
    times = mjd[det]
    use = (ms[:-1] >= 0) & (ms[1:] == ms[:-1]) & (np.diff(times) <= window)
    return ns._components(len(site), det[:-1][use], det[1:][use])


def merge(site, mjd, labels, n, lag, xyz, km, cap):
    """Form candidate pairs in the frozen order and apply the original capped union."""
    if not n:
        return t2.merge_fragments(site, mjd, labels, n, lag, xyz, km, cap)
    first = np.full(n, np.iinfo(np.int64).max)
    last = np.full(n, np.iinfo(np.int64).min)
    np.minimum.at(first, labels, mjd)
    np.maximum.at(last, labels, mjd)
    event, member = _pairs(labels, site, len(xyz))
    cut = np.searchsorted(event, np.arange(n + 1))
    foot = [member[a:b] for a, b in zip(cut[:-1], cut[1:])]
    lo = first - t2.SPAN_FACTOR * lag
    order = np.argsort(lo, kind="stable")
    stops = np.searchsorted(lo[order], last[order] + t2.SPAN_FACTOR * lag, side="right")
    limit = math.cos(min(km / ns.EARTH_RADIUS_KM, math.pi)) - 1e-12
    a, b = [], []
    for pos in np.flatnonzero(stops > np.arange(n) + 1):
        i = order[pos]
        for j in order[pos + 1:stops[pos]]:
            if (xyz[foot[i]] @ xyz[foot[j]].T).max() >= limit:
                a.append(i)
                b.append(j)
    comp = t2._capped_union(n, a, b, first, last, foot, xyz, lag, cap)
    keys, comp = np.unique(comp, return_inverse=True)
    return len(keys), comp[labels], np.bincount(comp, minlength=len(keys))


class TileStream(t2.StreamEvents):
    """The fine ladder for a single quota, with the original peak and tie rules."""

    def link(self, u):
        if self.options["merge_cap"] is None:
            return super().link(u)
        sel = np.flatnonzero(self.value > u)
        site, mjd = self.site[sel], self.mjd[sel]
        n, labels = link_ordered(site, mjd, self.members, self.lag)
        n, labels, frags = merge(site, mjd, labels.astype(np.int64), n, self.lag, self._xyz,
                                 self.options["merge_km"], self.options["merge_cap"])
        if n and self.options["min_footprint"] > 1:
            events, _ = _pairs(labels, site, len(self._xyz))
            keep = np.bincount(events, minlength=n) >= self.options["min_footprint"]
            new = np.full(n, -1, dtype=np.int64)
            new[keep] = np.arange(int(keep.sum()))
            labels, frags, n = new[labels], frags[keep], int(keep.sum())
        self._count[float(u)] = n
        return sel, n, labels, frags

    def threshold_for(self, k):
        if self.options["threshold_scan"] != "fine" or not len(self.value):
            return super().threshold_for(k)
        ladder = t2.fine_ladder(self.floor, float(self.value.max()))
        # A kept episode needs at least one detection per footprint site.
        # Equal selection sizes on a descending ladder imply identical sets.
        previous = 0
        for u in ladder[::-1]:
            size = np.count_nonzero(self.value > u)
            if size == previous or size < k * self.options["min_footprint"]:
                continue
            previous = size
            if self.count(u) >= k:
                return float(u), False
        return self.floor, True


def top_rows(load, lag, group, passes, k, options, steps):
    """One independent lag and component group, both passes for the common-mode label."""
    lat, lon, stations, mask = load.sites()
    centres = np.flatnonzero(mask)
    row_of = {int(s): i for i, s in enumerate(centres)}
    grid = load.grid(lag)
    if len(grid) and grid.max() >= t2.CUTOFF_MJD:
        raise ValueError("ranking grid reaches the date limit")
    rows, common = [], {}
    for pas in sorted(passes, reverse=True):
        valid = load.valid(lag, pas, group, centres)
        for name, table in load.tables(lag, pas).items():
            if not name.endswith(group):
                continue
            stream = TileStream(table, load.members(table["neighbourhood"]), grid, lag, lat, lon, options)
            u, found, flagged, events = stream.top(k)
            if pas == "B":
                sel = stream.value > u
                common[name] = stream.site[sel], stream.mjd[sel]
            t2.label_events(events, lag, grid, valid, row_of, stations, *steps,
                            common.get(name) if pas == "A" else None, lat, lon)
            for e in events:
                for p in ("first", "last", "peak"):
                    e[p + "_date"] = t2.mjd_to_date(e[p + "_mjd"]).isoformat()
            rows.append(dict(lag=lag, stream=name, u=u, found=found, flagged=flagged,
                             events=events, **{"pass": pas}))
    return rows


def edge_index(valid, grid):
    """First and last valid column of every site, including a mask for empty rows."""
    if not len(grid):
        return None
    return grid[np.argmax(valid, axis=1)], grid[-1 - np.argmax(valid[:, ::-1], axis=1)], valid.any(axis=1)


def span_edges(valid, index, rows, grid, lo, hi, shifted):
    """Edge and longest gap by footprint site, restricted to the columns in this span."""
    start = np.searchsorted(grid, lo)
    stop = np.searchsorted(grid, hi, side="right")
    first, last, any_valid = (a[rows] for a in index)
    edge = ((lo <= first) & (first <= hi)) | ((lo <= last) & (last <= hi)) | ~any_valid
    inside = valid[rows, start:stop]
    gaps = np.zeros(len(rows), dtype=int)
    # Padding each row with valid columns separates adjacent runs.
    if inside.size and not inside.all():
        change = np.diff(np.pad(~inside, ((0, 0), (1, 1))).astype(np.int8), axis=1)
        r, a = np.nonzero(change == 1)
        _, b = np.nonzero(change == -1)
        step = int(grid[1] - grid[0]) if len(grid) > 1 else 1
        np.maximum.at(gaps, r, (b - a) * step)
        gaps[~any_valid] = 0
    present = inside.any(axis=1) if shifted else np.ones(len(rows), bool)
    return [[bool(e), int(g)] if ok else None for e, g, ok in zip(edge, gaps, present)]
