#!/usr/bin/env python
"""A synthetic station-stage output that holds only a pattern of missing values.

The reference checks of Line A on a small network (ledger T008 to T012) use
this coverage: 400 sites on a lattice of 40 km (20 x 20, positions jittered
by up to 0.05 degrees) near 36 N, 118 W; grids of 25 years ending on
2018-12-31 (below the data lock) with the grid step of the design, max(1,
lag // 4) days; records that start at different times (a growing network),
15 % that end early, a quarter that are 3 to 5 years long, 30 % with one
long gap of 0.3 to 2 years, and scattered short gaps whose runs widen by the
lag. A site with fewer than 10 lags of valid days is flagged descriptive, as
the station stage does. No data values: z is 0 where valid and NaN where
missing (the checks use only the pattern).

The random numbers come from one generator (seed 20261212) in a fixed
order: positions and records first, then the lags in the order of LAGS. The
lags 7 and 120 come first so that they are the same as in the earlier
version of this coverage, which had only these two lags.

  py scripts/synthetic_coverage.py OUT_DIR
"""
import csv
import math
import os
import sys

import numpy as np

N_LAT, N_LON, SPACING_KM = 20, 20, 40.0
LAST_MJD = 58483                               # 2018-12-31, below the lock
YEARS = 25.0
SEED = 20261212
LAGS = (7, 120, 3, 14, 30, 60, 240, 480)       # in the order of drawing; grid step max(1, lag // 4)


def grid_step(lag):
    return max(1, int(lag) // 4)


def lattice(n_lat=N_LAT, n_lon=N_LON, spacing_km=SPACING_KM, lat0=36.0, lon0=-118.0):
    dlat = spacing_km / 111.19
    dlon = spacing_km / (111.19 * math.cos(math.radians(lat0 + 0.5 * n_lat * dlat)))
    la, lo = np.meshgrid(lat0 + dlat * np.arange(n_lat), lon0 + dlon * np.arange(n_lon), indexing="ij")
    return la.ravel(), lo.ravel()


def positions(rng):
    """Site positions (the first draws of the generator)."""
    lat, lon = lattice()
    lat = lat + rng.uniform(-0.05, 0.05, len(lat))
    lon = lon + rng.uniform(-0.05, 0.05, len(lon))
    return lat, lon


def site_positions():
    """The positions alone, as written to stations.csv (for tests)."""
    return positions(np.random.default_rng(SEED))


def make(out, lags=LAGS):
    rng = np.random.default_rng(SEED)
    lat, lon = positions(rng)
    n = len(lat)
    span = YEARS * 365.25
    first = LAST_MJD - span
    start = first + span * np.minimum(rng.random(n) ** 0.7 * 0.72, 0.9)
    end = np.full(n, float(LAST_MJD))
    leavers = rng.random(n) < 0.15
    end[leavers] = start[leavers] + rng.uniform(5, 15, leavers.sum()) * 365.25
    short = rng.random(n) < 0.25
    length = rng.uniform(3, 5, n) * 365.25
    s_short = first + rng.random(n) * (span - length)
    start[short] = s_short[short]
    end[short] = (s_short + length)[short]
    end = np.minimum(end, LAST_MJD)
    scatter = rng.uniform(0.01, 0.08, n)
    has_gap = rng.random(n) < 0.30
    gap_len = rng.uniform(0.3, 2.0, n) * 365.25
    gap_start = start + rng.random(n) * np.maximum(end - start - gap_len, 1.0)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "stations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "station", "lat", "lon", "height"])
        for i in range(n):
            w.writerow([i, "S%03d" % i, "%.6f" % lat[i], "%.6f" % lon[i], "100.0"])
    for lag in lags:
        step = grid_step(lag)
        n_t = int(span // step)
        grid = LAST_MJD - step * np.arange(n_t)[::-1]
        d = os.path.join(out, "lag%d" % lag)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "grid.npy"), grid.astype(np.int32))
        t = grid[None, :].astype(float)
        present = (t >= start[:, None] + lag) & (t <= end[:, None])
        present &= ~(has_gap[:, None] & (t >= gap_start[:, None]) & (t <= (gap_start + gap_len)[:, None] + lag))
        runs = rng.random((n, n_t)) < (scatter[:, None] * step / (lag + 5.0))
        k = max(1, int(round((lag + 5.0) / step)))
        miss = np.zeros((n, n_t), dtype=bool)
        for j in range(k):
            miss[:, j:] |= runs[:, :n_t - j]
        present &= ~miss
        desc = np.zeros((n, 3), dtype=bool)
        desc[present.sum(axis=1) * step < 10 * lag] = True
        np.save(os.path.join(d, "descriptive.npy"), desc)
        z = np.where(present, 0.0, np.nan).astype(np.float32)
        for comp in "ENU":
            np.save(os.path.join(d, "z_%s.npy" % comp), z)
        print("lag", lag, "n_times", n_t, "valid fraction %.3f" % present.mean(),
              "descriptive sites", int(desc[:, 0].sum()), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    make(os.path.abspath(sys.argv[1]))
