#!/usr/bin/env python
"""Check of the N2 reference level on the coverage of a station-stage output.

The N2 copies of the network stage (faultline.reference) complete the gaps
of the field before the common-phase transform. The completion is not exact,
and its error depends on the coverage: on a network with many short or late
records the copies have too few detections of the coherent mean. This script
measures that error on the coverage of an actual run, so that the N2 level
can be corrected or set aside per lag, neighbourhood kind and statistic.

What is read from the run: `stations.csv` (the coordinates, for the sites and
neighbourhoods) and, per lag, `grid.npy`, `descriptive.npy` and the pattern
of missing values of `z_<c>.npy`. No value of the data is used. With
`--network DIR --pass A|B` the pattern is taken from the site-level fields
`z<pass>_<c>.npy` of a network-stage output instead (needed for pass B,
whose coverage also depends on the rings).

Method, per lag
  1. Site mask: a site is valid at a grid time in a component where one of
     its stations has a z value and is not flagged descriptive.
  2. Synthetic noise without events, stationary in time, complete (no gaps),
     three independent components. Every site's series is the sum of
       * its own noise (Gaussian, or Student t as a scale mixture),
       * one or more spatially correlated parts: white noise at nodes spread
         evenly over the sphere, weighted with a Gaussian kernel of width
         `--corr-length-km` (correlation between two sites at distance d
         about exp(-d^2 / (4 L^2))),
       * a common-mode part: three series weighted with the site's unit
         vector (correlation between two sites = cosine of their angular
         distance),
     with the variance shares given on the command line. In time each part
     is a moving average over one lag (share 0.7) plus a first-order
     autoregressive part with an e-folding time of two lags (share 0.3).
     Each site is brought to unit robust spread and clipped at the z limit
     of the station stage. Missing values are then set with the site mask:
     this is the synthetic "real" field.
     Offsets at single sites (`--offset-rate-per-year R`, default 0 = none):
     independently for every site and component, offsets occur as a Poisson
     process in time at the rate R per year. Each one adds two adjacent
     lobes of opposite sign, each one lag wide, the first before the offset
     time and the second after it (what a step in the positions gives in the
     statistic of the station stage), of a height drawn uniformly from
     `--offset-height` with a random sign. They are added after the scaling
     to unit robust spread and before the clip. Offsets shared between
     sites are not part of the noise.
  3. Thresholds: the `--percentiles` of each statistic of the first
     realisation's real field, per neighbourhood kind.
  4. Counts above each threshold (events, linked as in the network stage,
     and single detections) for the real field, for `--copies` N2 copies of
     it, and for as many oracle copies: the common-phase transform of the
     complete field, with the same phases as the N2 copy, gaps set
     afterwards. The oracle is what N2 would be if the completion were exact.
  5. Table: per lag, neighbourhood kind, statistic and percentile the ratio
     of the mean event count of the N2 copies to that of the real fields,
     the same against the oracle copies, each with a jackknife standard
     error over the realisations. A ratio of 1 means the N2 level is right;
     below 1 the copies have too few events and an excess of the real data
     over N2 is overstated by that factor. Rows `all` pool the four
     statistics.

Verdict per row
  ok            ratio N2/real at or above `--min-ratio` (0.7): the N2 event
                counts are to be divided by the ratio (`correction` = 1/ratio)
  no_reference  ratio below `--min-ratio`: no valid N2 reference there
  undetermined  fewer than `--min-count` real events in all realisations
                together, or fewer than two realisations
A statistic that cannot be evaluated anywhere at a lag (no neighbourhood
with three valid sites, e.g. a small network at a long lag) has no row; it
is listed under `streams_without_values` in the JSON file.

Form of the copies: `--rescale` is passed to faultline.reference ("unit",
"original", or "rank" = every site and component keeps its valid values
exactly, put back by rank after the phase step).

`--reference n1` checks the N1 copies instead (independent phases per site,
`reference.site_phase_arrays`; no gap completion). N1 removes every relation
between sites, so its ratio to the field says something about the copies
only when the noise has no part shared between sites: use it with
`--corr-share 0 --common-share 0`. The columns and count tables keep their
names: `n2` then stands for the N1 copies, and the oracle is the N1 copy of
the complete field (same phases, gaps set afterwards).

Output directory (default <run>/reference_check)
  reference_check.csv    the table
  reference_check.json   settings, seeds, thresholds, coverage and all counts
                         (events and detections, per realisation and copy)
Both files are rewritten after every lag.

Random numbers: the field of realisation r at a lag is drawn from the seed
list [seed, 4, r, lag]; copy k of it uses [seed, 5, r, k, lag] (and
[seed, 5, r, k, lag, round] in the gap completion); the offsets of
realisation r come from [seed, 6, r, lag], a stream of their own, so the
fields without offsets do not depend on the offset settings. The result
depends only on the settings, not on chunk sizes.

Memory: arrays of sites x grid times above 64 MB are temporary files under
<out>/tmp; one such array is held in memory while a component of the
synthetic field is made.

Example
  py scripts/lineA_reference_check.py --run D:\\Faultline\\tmp\\lineA_smoke\\d2 --realisations 8 --copies 4
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap
from scipy import signal, sparse
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from faultline import network_stage as ns  # noqa: E402
from faultline import reference as ref  # noqa: E402
from faultline.lock import LOCK_MJD  # noqa: E402
import lineA_network_stage as net  # noqa: E402

CHECK_VERSION = "lineA-reference-check-0.2"
COMPONENTS = ns.COMPONENTS
IN_MEMORY_BYTES = 64e6
FIELD_STREAM = 4                  # seed lists [seed, 4, realisation, lag]
COPY_STREAM = 5                   # seed lists [seed, 5, realisation, copy, lag]
OFFSET_STREAM = 6                 # seed lists [seed, 6, realisation, lag]
MA_SHARE = 0.7                    # share of the moving-average part of the noise in time
NODE_SPACING = 1.15               # spacing of the noise nodes in units of the correlation length
KERNEL_REACH = 3.0                # the kernel is cut at this many correlation lengths
LEVEL_CELLS = 4_000_000           # cells (sites x grid times) used for the thresholds


# ---------------------------------------------------------------------------
# arrays in memory or in temporary files
# ---------------------------------------------------------------------------

class Workspace:
    """Arrays of sites x grid times: in memory when small, else files under `tmp`."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.paths = []

    def array(self, name, shape, dtype=np.float32):
        if shape[0] * shape[1] * np.dtype(dtype).itemsize <= IN_MEMORY_BYTES:
            return np.empty(shape, dtype=dtype)
        os.makedirs(self.tmp, exist_ok=True)
        path = os.path.join(self.tmp, "check_%d_%s.npy" % (os.getpid(), name))
        self.paths.append(path)
        return open_memmap(path, mode="w+", dtype=dtype, shape=shape)

    def close(self):
        for p in self.paths:
            try:
                os.remove(p)
            except OSError:
                pass
        self.paths = []


# ---------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------

def site_mask(run, lag, sites, work, cols=1024):
    """Valid sites per grid time and component, from the station-stage output.

    A site is valid where one of its stations has a finite z and is not
    flagged descriptive for the component. Only the pattern of missing
    values is read. Returns three bool arrays (n_sites, n_times).
    """
    d = os.path.join(run, "lag%d" % lag)
    desc = np.load(os.path.join(d, "descriptive.npy"))
    n_st = len(sites.site_of_station)
    to_site = sparse.csr_matrix((np.ones(n_st, dtype=np.float32), (sites.site_of_station, np.arange(n_st))),
                                shape=(sites.n_sites, n_st))
    masks = []
    for c, comp in enumerate(COMPONENTS):
        z = np.load(os.path.join(d, "z_%s.npy" % comp), mmap_mode="r")
        if z.shape[0] != n_st or desc.shape != (n_st, 3):
            raise ValueError("lag %d: array shapes do not fit stations.csv" % lag)
        m = work.array("mask_%s" % comp, (sites.n_sites, z.shape[1]), dtype=bool)
        for t0 in range(0, z.shape[1], cols):
            v = np.isfinite(z[:, t0:t0 + cols]) & ~desc[:, c][:, None]
            m[:, t0:t0 + cols] = (to_site @ v.astype(np.float32)) > 0.5
        masks.append(m)
    return masks


def network_mask(network, lag, pas, n_sites, work, cols=1024):
    """Valid sites per grid time and component from the site-level fields of a network-stage output."""
    masks = []
    for comp in COMPONENTS:
        z = np.load(os.path.join(network, "lag%d" % lag, "z%s_%s.npy" % (pas, comp)), mmap_mode="r")
        if z.shape[0] != n_sites:
            raise ValueError("lag %d: the network output has %d sites, the run %d" % (lag, z.shape[0], n_sites))
        m = work.array("mask_%s" % comp, z.shape, dtype=bool)
        for t0 in range(0, z.shape[1], cols):
            m[:, t0:t0 + cols] = np.isfinite(z[:, t0:t0 + cols])
        masks.append(m)
    return masks


def coverage_summary(masks):
    n_sites, n_times = masks[0].shape
    out = {}
    for comp, m in zip(COMPONENTS, masks):
        per_site = np.zeros(n_sites, dtype=np.int64)
        for r0 in range(0, n_sites, 2048):
            per_site[r0:r0 + 2048] = np.asarray(m[r0:r0 + 2048]).sum(axis=1)
        have = per_site > 0
        frac = per_site[have] / max(n_times, 1)
        out[comp] = {"sites_with_data": int(have.sum()),
                     "valid_fraction_of_cells": float(per_site.sum() / max(n_sites * n_times, 1)),
                     "valid_fraction_per_site_median": float(np.median(frac)) if have.any() else None,
                     "sites_below_half_coverage": int((frac < 0.5).sum())}
    return out


# ---------------------------------------------------------------------------
# synthetic noise
# ---------------------------------------------------------------------------

def sphere_nodes(spacing_km):
    """Unit vectors of points spread evenly over the sphere (Fibonacci lattice),
    about `spacing_km` apart."""
    n = max(4, int(round(4.0 * np.pi * ns.EARTH_RADIUS_KM ** 2 / float(spacing_km) ** 2)))
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    lon = np.pi * (1.0 + 5.0 ** 0.5) * i
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    return np.column_stack([r * np.cos(lon), r * np.sin(lon), z])


def kernel_weights(xyz, length_km):
    """Sparse weights (n_sites, n_nodes) of a Gaussian kernel of width
    `length_km` on evenly spread nodes; every row has unit sum of squares, so
    white unit noise at the nodes gives unit variance at every site. Nodes
    that no site uses are left out."""
    nodes = sphere_nodes(NODE_SPACING * length_km)
    reach = float(ns.chord_of_km(KERNEL_REACH * length_km))
    d = cKDTree(xyz).sparse_distance_matrix(cKDTree(nodes), reach, output_type="coo_matrix")
    w = np.exp(-0.5 * (ns.km_of_chord(d.data) / float(length_km)) ** 2)
    used, col = np.unique(d.col, return_inverse=True)
    W = sparse.csr_matrix((w, (d.row, col)), shape=(len(xyz), len(used)))
    norm = np.sqrt(np.asarray(W.multiply(W).sum(axis=1)).ravel())
    if (norm == 0).any():
        raise ValueError("a site has no noise node within reach (correlation length too small)")
    return (sparse.diags(1.0 / norm) @ W).tocsc().astype(np.float32)


def coloured(n_rows, n_times, width, rng):
    """Unit-variance noise, coloured in time: a moving average over `width`
    grid times (share MA_SHARE) plus a first-order autoregressive series with
    an e-folding time of 2 * width grid times. Returns float64 (n_rows, n_times)."""
    width = max(1, int(width))
    rho = float(np.exp(-1.0 / (2.0 * width)))
    burn = int(20 * width) + 50
    a = rng.standard_normal((n_rows, n_times + width))
    cs = np.cumsum(a, axis=1)
    ma = (cs[:, width:] - cs[:, :-width]) / np.sqrt(width)
    b = rng.standard_normal((n_rows, n_times + burn))
    ar = signal.lfilter([1.0], [1.0, -rho], b, axis=1)[:, burn:] * np.sqrt(1.0 - rho ** 2)
    return np.sqrt(MA_SHARE) * ma + np.sqrt(1.0 - MA_SHARE) * ar


def add_offsets(x, width, rate, heights, rng):
    """Add offsets at single series to complete series, in place.

    x : float (n_series, n_times), one component of the field
    width : the lag in grid times; every lobe is `width` grid times wide
    rate : expected number of offsets per series and grid time
    heights : (lowest, highest) height of a lobe; drawn uniformly between them
    rng : numpy Generator used for nothing else

    An offset at the grid index t0 adds h to the grid times t0 - width ..
    t0 - 1 (the lobe before the offset time) and -h to t0 .. t0 + width - 1
    (the lobe after it); h is the height with a random sign. The offsets of
    a series are a Poisson process: their number is Poisson distributed with
    the mean rate x number of possible indices, and t0 is uniform over the
    indices at which a lobe touches the grid, -width + 1 .. n_times + width
    - 1, so that the first and the last grid times get as many lobes as the
    others. Lobes that overlap add. The series are independent of each
    other. All numbers are drawn at once, in the order: counts, indices,
    heights, signs. Returns the number of offsets.
    """
    n_series, n_times = x.shape
    width = max(1, int(width))
    low, high = -width + 1, n_times + width - 1
    counts = rng.poisson(float(rate) * (high - low + 1), n_series)
    series = np.repeat(np.arange(n_series), counts)
    t0 = rng.integers(low, high + 1, len(series))
    h = rng.uniform(float(heights[0]), float(heights[1]), len(series))
    h = np.where(rng.integers(0, 2, len(series)) == 1, h, -h)
    if len(series) == 0:
        return 0
    k = np.arange(width)
    rows = np.repeat(series, width)
    for cols, value in ((t0[:, None] - width + k, h), (t0[:, None] + k, -h)):
        cols = cols.ravel()
        inside = (cols >= 0) & (cols < n_times)
        np.add.at(x, (rows[inside], cols[inside]), np.repeat(value, width)[inside].astype(x.dtype))
    return int(len(series))


class NoiseModel:
    """The synthetic noise of one network: weights of the spatial parts and the settings."""

    def __init__(self, xyz, lengths_km, shares, common_share, noise="gaussian", student_df=3.0):
        lengths_km = [float(x) for x in lengths_km]
        shares = [float(x) for x in shares]
        if len(lengths_km) != len(shares):
            raise ValueError("as many correlation lengths as shares are needed")
        own = 1.0 - sum(shares) - float(common_share)
        if min(shares + [float(common_share)]) < 0 or own <= 0:
            raise ValueError("the variance shares must be positive and leave a part for the site's own noise")
        if noise not in ("gaussian", "student"):
            raise ValueError("noise must be 'gaussian' or 'student'")
        if noise == "student" and student_df <= 2:
            raise ValueError("the Student distribution needs more than 2 degrees of freedom")
        self.xyz = np.asarray(xyz, dtype=np.float64)
        self.n_sites = len(self.xyz)
        self.weights = [kernel_weights(self.xyz, L) for L in lengths_km]
        self.shares, self.common_share, self.own_share = shares, float(common_share), own
        self.noise, self.student_df = noise, float(student_df)

    def component(self, n_times, width, rng, rows=1000, cols=1024, offsets=None):
        """One component of the complete field: float32 (n_sites, n_times),
        unit robust spread per site, clipped at the z limit. The random
        numbers are drawn in blocks of `rows` series; `cols` only limits the
        size of intermediate arrays.

        offsets : None, or (rate per grid time, (lowest, highest) height,
        Generator): offsets at single sites (`add_offsets`, lobes `width`
        grid times wide), added after the scaling and before the clip. They
        use their own Generator, so `rng` is left as without them."""
        x = np.zeros((self.n_sites, n_times), dtype=np.float32)
        for r0 in range(0, self.n_sites, rows):                 # own noise
            r1 = min(r0 + rows, self.n_sites)
            g = coloured(r1 - r0, n_times, width, rng)
            if self.noise == "student":
                df = self.student_df
                g *= np.sqrt(df / rng.chisquare(df, size=g.shape)) * np.sqrt((df - 2.0) / df)
            x[r0:r1] = np.sqrt(self.own_share) * g
        for W, share in zip(self.weights, self.shares):         # spatially correlated parts
            for c0 in range(0, W.shape[1], rows):
                g = (np.sqrt(share) * coloured(min(rows, W.shape[1] - c0), n_times, width, rng)).astype(np.float32)
                block = W[:, c0:c0 + rows].tocsr()
                for t0 in range(0, n_times, cols):
                    x[:, t0:t0 + cols] += block @ g[:, t0:t0 + cols]
        if self.common_share > 0:                               # common mode
            g = np.sqrt(self.common_share) * coloured(3, n_times, width, rng)
            for t0 in range(0, n_times, cols):
                x[:, t0:t0 + cols] += (self.xyz @ g[:, t0:t0 + cols]).astype(np.float32)
        for r0 in range(0, self.n_sites, rows):
            sd = ref.robust_sd_rows(x[r0:r0 + rows])
            x[r0:r0 + rows] /= np.where(sd > 0, sd, 1.0)[:, None].astype(np.float32)
        if offsets is not None:
            add_offsets(x, width, *offsets)
        np.clip(x, -ns.Z_CLIP, ns.Z_CLIP, out=x)
        return x


# ---------------------------------------------------------------------------
# thresholds and counts
# ---------------------------------------------------------------------------

def percentile_levels(field, neighbourhoods, percentiles, max_cells=LEVEL_CELLS, cols=64):
    """Thresholds at the given percentiles of every statistic, per neighbourhood
    kind, from evenly spaced grid times of the field (all of them when the
    field has at most `max_cells` cells). Returns kind -> statistic -> array;
    a statistic that has no value anywhere (no neighbourhood with enough
    valid sites) is left out."""
    n_sites, n_times = field[0].shape
    n_cols = int(min(n_times, max(200, max_cells // max(n_sites, 1))))
    pick = np.unique(np.linspace(0, n_times - 1, n_cols).astype(np.int64))
    levels = {}
    for kind, nb in neighbourhoods.items():
        values = {s: [] for s in ns.STATISTICS}
        for c0 in range(0, len(pick), cols):
            cc = pick[c0:c0 + cols]
            d = ns.coherence_dense(*[np.asarray(f[:, cc], dtype=np.float32) for f in field], nb.members)
            for s in ns.STATISTICS:
                v = d[s].ravel()
                values[s].append(v[np.isfinite(v)].astype(np.float32))
        levels[kind] = {}
        for s in ns.STATISTICS:
            v = np.concatenate(values[s])
            if len(v) == 0:
                continue
            lev = np.percentile(v.astype(np.float64), percentiles)
            levels[kind][s] = np.maximum.accumulate(lev + 1e-9 * np.arange(len(lev)))   # strictly increasing
    return levels


def count_field(field, neighbourhoods, levels, grid, lag, chunk=None):
    """Events and detections above every threshold, per stream.

    Returns stream -> int array (2, n_levels): row 0 events (detections
    linked as in the network stage), row 1 detections.
    """
    out = {}
    for kind, nb in neighbourhoods.items():
        if not levels[kind]:
            continue
        tables, _ = ns.detect_field(ns.ArrayField(*field), {kind: nb}, levels[kind], chunk, 10 ** 12)
        for stream, t in tables.items():
            thr = levels[kind][t["stat"]]
            events = ns.event_count_curve(t, nb.members, grid, lag, thr)
            detections = [int((t["value"] > x).sum()) for x in thr]
            out[stream] = np.array([events, detections], dtype=np.int64)
    return out


def jackknife_ratio(num, den):
    """Ratio sum(num) / sum(den) over realisations with its jackknife standard error.

    num, den : (n_realisations,). Returns (ratio, standard error); NaN where
    the denominator is zero or, for the error, with fewer than two realisations.
    """
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    n = len(num)
    ratio = num.sum() / den.sum() if den.sum() > 0 else float("nan")
    if n < 2:
        return ratio, float("nan")
    rest_num, rest_den = num.sum() - num, den.sum() - den
    if (rest_den <= 0).any():
        return ratio, float("nan")
    part = rest_num / rest_den
    return ratio, float(np.sqrt((n - 1.0) / n * ((part - part.mean()) ** 2).sum()))


def table_rows(lag, counts, percentiles, min_ratio, min_count):
    """Rows of the table of one lag.

    counts : kind of field ("real", "n2", "oracle") -> stream -> array
        (n_realisations, 2, n_levels); for the copies the mean over the copies
        of a realisation.
    """
    rows = []
    streams = sorted(counts["real"])
    for kind in ns.NEIGHBOURHOODS:
        groups = [(s[len(kind) + 1:], [s]) for s in streams if s.startswith(kind + "_")]
        groups.append(("all", [s for s in streams if s.startswith(kind + "_")]))
        for stat, members in groups:
            if not members:
                continue
            for q, pct in enumerate(percentiles):
                real, n2, oracle = (sum(counts[k][s][:, :, q] for s in members) for k in ("real", "n2", "oracle"))
                ratio, se = jackknife_ratio(n2[:, 0], real[:, 0])
                ratio_o, se_o = jackknife_ratio(n2[:, 0], oracle[:, 0])
                oracle_real, _ = jackknife_ratio(oracle[:, 0], real[:, 0])
                ratio_d, _ = jackknife_ratio(n2[:, 1], real[:, 1])
                ratio_od, _ = jackknife_ratio(n2[:, 1], oracle[:, 1])
                n_real = float(real[:, 0].sum())
                if len(real) < 2 or n_real < min_count or not np.isfinite(ratio) or ratio <= 0:
                    verdict, correction = "undetermined", float("nan")
                elif ratio < min_ratio:
                    verdict, correction = "no_reference", float("nan")
                else:
                    verdict, correction = "ok", 1.0 / ratio
                rows.append({"lag": int(lag), "neighbourhood": kind, "statistic": stat, "percentile": float(pct),
                             "real_events": n_real, "n2_over_real": ratio, "n2_over_real_se": se,
                             "n2_over_oracle": ratio_o, "n2_over_oracle_se": se_o,
                             "oracle_over_real": oracle_real, "n2_over_real_detections": ratio_d,
                             "n2_over_oracle_detections": ratio_od, "verdict": verdict, "correction": correction})
    return rows


COLUMNS = ("lag", "neighbourhood", "statistic", "percentile", "real_events", "n2_over_real", "n2_over_real_se",
           "n2_over_oracle", "n2_over_oracle_se", "oracle_over_real", "n2_over_real_detections",
           "n2_over_oracle_detections", "verdict", "correction")


def json_ready(o):
    """Copy of nested lists and dicts with None for floats that are not finite."""
    if isinstance(o, dict):
        return {k: json_ready(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_ready(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def write_table(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow(["" if isinstance(r[k], float) and not np.isfinite(r[k])
                        else ("%.4g" % r[k] if isinstance(r[k], float) else r[k]) for k in COLUMNS])
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# one lag
# ---------------------------------------------------------------------------

def check_lag(run, lag, sites, neighbourhoods, model, settings, work, masks=None):
    """The check of one lag; returns its entry of reference_check.json (with the rows)."""
    t_start = time.perf_counter()
    grid = np.load(os.path.join(run, "lag%d" % lag, "grid.npy")).astype(np.int64)
    if len(grid) and grid.max() >= LOCK_MJD:
        raise RuntimeError("lag %d: grid reaches the data lock (2019-01-01); refusing to run" % lag)
    if masks is None:
        if settings["network"]:
            masks = network_mask(settings["network"], lag, settings["pass"], sites.n_sites, work)
        else:
            masks = site_mask(run, lag, sites, work)
    n_times = len(grid)
    if masks[0].shape != (sites.n_sites, n_times):
        raise ValueError("lag %d: the mask does not fit sites and grid" % lag)
    step = int(grid[1] - grid[0]) if n_times > 1 else 1
    width = max(1, int(round(lag / step)))
    shape = (sites.n_sites, n_times)
    full = [work.array("full_%s" % c, shape) for c in COMPONENTS]
    real = [work.array("real_%s" % c, shape) for c in COMPONENTS]
    copy = [work.array("copy_%s" % c, shape) for c in COMPONENTS]
    n1 = settings.get("reference", "n2") == "n1"
    completion = settings["rounds"] > 0 and not n1
    scratch = work.array("scratch", shape) if completion else None
    percentiles = settings["percentiles"]
    seed = settings["seed"]
    offset_rate = float(settings.get("offset_rate_per_year", 0.0)) * step / ref.DAYS_PER_YEAR   # per grid time
    levels = None
    acc = {k: {} for k in ("real", "n2", "oracle")}
    for r in range(settings["realisations"]):
        rng = np.random.default_rng([seed, FIELD_STREAM, r, lag])
        offsets = None
        if offset_rate > 0:
            offsets = (offset_rate, settings["offset_height"], np.random.default_rng([seed, OFFSET_STREAM, r, lag]))
        for c in range(3):
            x = model.component(n_times, width, rng, offsets=offsets)
            full[c][:] = x
            for r0 in range(0, sites.n_sites, 2048):
                real[c][r0:r0 + 2048] = np.where(masks[c][r0:r0 + 2048], x[r0:r0 + 2048], np.float32(np.nan))
            del x
        if levels is None:
            levels = percentile_levels(real, neighbourhoods, percentiles)
        got = {"real": [count_field(real, neighbourhoods, levels, grid, lag, settings["chunk"])],
               "n2": [], "oracle": []}
        gap_model = ref.fit_gap_model(real, neighbourhoods["regional"].members) if completion else None
        for k in range(settings["copies"]):
            copy_seed = [seed, COPY_STREAM, r, k, lag]
            if n1:
                ref.site_phase_arrays(real, copy_seed, copy, settings["rescale"])
            else:
                ref.n2_copy(real, gap_model, copy_seed, copy, settings["rounds"], settings["rescale"],
                            scratch=scratch)
            got["n2"].append(count_field(copy, neighbourhoods, levels, grid, lag, settings["chunk"]))
            if n1:
                ref.site_phase_arrays(full, copy_seed, copy, settings["rescale"], like=real)
            else:
                ref.surrogate_arrays(full, ref.draw_phases(n_times, copy_seed), copy, settings["rescale"],
                                     like=real)
            got["oracle"].append(count_field(copy, neighbourhoods, levels, grid, lag, settings["chunk"]))
        for kind_of_field, lst in got.items():
            for stream in lst[0]:
                acc[kind_of_field].setdefault(stream, []).append(np.stack([g[stream] for g in lst]))
    # (realisations, copies, 2, levels); the table uses the mean over the copies
    counts = {k: {s: np.stack(v) for s, v in a.items()} for k, a in acc.items()}
    means = {k: {s: v.mean(axis=1) for s, v in a.items()} for k, a in counts.items()}
    rows = table_rows(lag, means, percentiles, settings["min_ratio"], settings["min_count"])
    missing = ["%s_%s" % (kind, stat) for kind in neighbourhoods for stat in ns.STATISTICS
               if stat not in levels[kind]]
    return {"lag": int(lag), "n_times": n_times, "grid_step_days": step, "noise_width_grid_times": width,
            "offsets_per_site_and_grid_time": offset_rate,
            "coverage": coverage_summary(masks), "streams_without_values": missing,
            "thresholds": {kind: {s: v.tolist() for s, v in d.items()} for kind, d in levels.items()},
            "counts_layout": "stream -> [realisation][copy][0 = events, 1 = detections][percentile]",
            "counts": {k: {s: v.tolist() for s, v in a.items()} for k, a in counts.items()},
            "rows": rows, "seconds": round(time.perf_counter() - t_start, 1)}


def parse_floats(text):
    return [float(x) for x in str(text).split(",") if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="station-stage output directory")
    ap.add_argument("--out", default=None, help="output directory (default <run>/reference_check)")
    ap.add_argument("--lags", default=None, help="comma-separated lags (default: all found)")
    ap.add_argument("--network", default=None, help="network-stage output: take the mask from its site fields")
    ap.add_argument("--pass", dest="pas", default="A", choices=["A", "B"], help="pass of --network")
    ap.add_argument("--realisations", type=int, default=4, help="synthetic fields per lag")
    ap.add_argument("--copies", type=int, default=4, help="N2 and oracle copies per field")
    ap.add_argument("--noise", default="gaussian", choices=["gaussian", "student"], help="the site's own noise")
    ap.add_argument("--student-df", type=float, default=3.0, help="degrees of freedom of --noise student")
    ap.add_argument("--corr-length-km", default="130,30", help="kernel widths of the spatially correlated parts")
    ap.add_argument("--corr-share", default="0.20,0.15", help="their shares of the variance")
    ap.add_argument("--common-share", type=float, default=0.10, help="share of the common-mode part")
    ap.add_argument("--percentiles", default="99,99.9", help="threshold levels, percentiles of the real field")
    ap.add_argument("--rounds", type=int, default=ref.COMPLETION_ROUNDS, help="rounds of the gap completion")
    ap.add_argument("--rescale", default="unit", choices=list(ref.RESCALE_MODES),
                    help="form of the copies: unit or original robust spread, or rank (every site and "
                         "component keeps its valid values exactly)")
    ap.add_argument("--reference", default="n2", choices=["n1", "n2"],
                    help="copies to check: n2 (common phases, gaps completed) or n1 (independent phases per "
                         "site; meaningful only with noise that has no part shared between sites, i.e. "
                         "--corr-share 0 --common-share 0)")
    ap.add_argument("--offset-rate-per-year", type=float, default=0.0,
                    help="offsets at single sites per site, component and year (Poisson process); 0 = none")
    ap.add_argument("--offset-height", default="3,13",
                    help="lowest and highest height of the two lobes of an offset, in units of z before the clip")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-ratio", type=float, default=0.7, help="below it there is no valid N2 reference")
    ap.add_argument("--min-count", type=float, default=30.0, help="real events needed for a verdict")
    ap.add_argument("--chunk", type=int, default=None, help="grid times per chunk of the detection")
    args = ap.parse_args(argv)

    t_all = time.perf_counter()
    run = os.path.abspath(args.run)
    out = os.path.abspath(args.out) if args.out else os.path.join(run, "reference_check")
    lags = net.find_lags(run)
    if args.lags:
        want = [int(x) for x in args.lags.split(",")]
        missing = sorted(set(want) - set(lags))
        if missing:
            ap.error("lags not found in the run: %s" % missing)
        lags = sorted(want)
    if not lags:
        ap.error("no lag directories found in %s" % run)
    try:
        ref.check_seed(args.seed)
    except ValueError as e:
        ap.error("--seed: %s" % e)
    percentiles = parse_floats(args.percentiles)
    if not percentiles or sorted(percentiles) != percentiles or not all(0 < p < 100 for p in percentiles):
        ap.error("--percentiles must be increasing values between 0 and 100")
    if args.realisations < 1 or args.copies < 1:
        ap.error("--realisations and --copies must be at least 1")
    try:
        offset_height = parse_floats(args.offset_height)
    except ValueError:
        offset_height = []
    if len(offset_height) != 2 or not 0 <= offset_height[0] <= offset_height[1]:
        ap.error("--offset-height must be two values, lowest,highest, not negative")
    if not 0 <= args.offset_rate_per_year < float("inf"):
        ap.error("--offset-rate-per-year must not be negative")
    settings = {"version": CHECK_VERSION, "run": run,
                "network": os.path.abspath(args.network) if args.network else None,
                "pass": args.pas if args.network else "A", "seed": args.seed,
                "realisations": args.realisations, "copies": args.copies, "noise": args.noise,
                "student_df": args.student_df, "corr_length_km": parse_floats(args.corr_length_km),
                "corr_share": parse_floats(args.corr_share), "common_share": args.common_share,
                "time_colour": {"moving_average_share": MA_SHARE, "moving_average_lags": 1,
                                "autoregressive_efolding_lags": 2},
                "offset_rate_per_year": args.offset_rate_per_year, "offset_height": offset_height,
                "offset_lobes": "two adjacent lobes of opposite sign, each one lag wide, added before the clip",
                "percentiles": percentiles, "reference": args.reference, "rounds": args.rounds,
                "rescale": args.rescale,
                "min_ratio": args.min_ratio, "min_count": args.min_count, "chunk": args.chunk,
                "seed_lists": {"field": "[seed, %d, realisation, lag]" % FIELD_STREAM,
                               "copy": "[seed, %d, realisation, copy, lag]" % COPY_STREAM,
                               "completion_round": "[seed, %d, realisation, copy, lag, round]" % COPY_STREAM,
                               "offsets": "[seed, %d, realisation, lag]" % OFFSET_STREAM}}
    os.makedirs(out, exist_ok=True)
    _, lat, lon = net.read_stations(run)
    sites = ns.Sites(lat, lon)
    neighbourhoods = ns.build_neighbourhoods(sites.xyz)
    try:
        model = NoiseModel(sites.xyz, settings["corr_length_km"], settings["corr_share"], args.common_share,
                           args.noise, args.student_df)
    except ValueError as e:
        ap.error(str(e))
    settings["own_share"] = model.own_share
    summary = {"settings": settings, "n_stations": len(lat), "n_sites": sites.n_sites, "lags": {}}
    rows = []
    work = Workspace(os.path.join(out, "tmp"))
    try:
        for lag in lags:
            entry = check_lag(run, lag, sites, neighbourhoods, model, settings, work)
            work.close()
            rows.extend(entry.pop("rows"))
            summary["lags"][str(lag)] = entry
            summary["rows"] = rows
            summary["seconds"] = round(time.perf_counter() - t_all, 1)
            net.write_json(os.path.join(out, "reference_check.json"), json_ready(summary))
            write_table(os.path.join(out, "reference_check.csv"), rows)
            print("lag %d: %.1f s" % (lag, entry["seconds"]), flush=True)
    finally:
        work.close()
    print("done: %s" % os.path.join(out, "reference_check.csv"), flush=True)
    return json_ready(summary)


if __name__ == "__main__":
    main()
