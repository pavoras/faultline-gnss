"""Signals added to the site-level z field of the Line A network stage (pass A).

Used by the injection test of the Line A revision (scripts/lineA_inject_rank.py).
A synthetic displacement d(day) in mm (east, north, up; no missing days) of
one site is turned into the increment of its z field at every grid time,

    dz(t) = D_d(t) / s(year of t),

where D_d is the kernel value of d (`station_stage.kernel_values`, the same
windows and kernel as the station stage) and s the site's yearly scale (the
median over the site's stations of the station stage's yearly scale of that
lag). The increment is added to the stored z where z is valid, and the sum
is clipped to +-Z_CLIP like z itself.

Approximations, stated once: (1) the kernel is applied to the signal alone
and added, which is exact for the window means but only approximate for the
window medians of the station stage; (2) the station stage's rate, seasonal
terms, centring median and scale are not re-estimated with the signal in the
data. A short transient barely moves these record-long estimates; a signal
that repeats every year at the same time of year would be partly absorbed by
the seasonal terms of the station stage, which this shortcut does not do, so
for such signals the test overstates what reaches the network stage before
the seasonal layers act; (3) only pass A (z of the station stage) is
changed; pass B (R minus the ring median) would need the ring medians again.
"""
import numpy as np

from . import station_stage as ss

Z_CLIP = 8.0


def site_year_scale(scale, stations):
    """(n_years, 3) scale of one site: median over its station rows (NaN-aware).

    scale : (n_stations, n_years, 3) yearly scale of the station stage (mm)
    """
    s = np.asarray(scale, dtype=np.float64)[np.asarray(stations, dtype=np.int64)]
    out = np.full(s.shape[1:], np.nan)
    ok = np.isfinite(s).any(axis=0)
    out[ok] = np.nanmedian(s[:, ok], axis=0)
    return out


def scale_on_grid(year_scale, scale_years, grid):
    """(n_times, 3) scale at every grid time: the scale of its calendar year, the nearest year
    with a finite scale where its own has none (the later one on a tie)."""
    years = np.asarray(scale_years, dtype=np.int64)
    ys = np.floor(ss.mjd_to_year(np.asarray(grid, dtype=np.float64))).astype(np.int64)
    out = np.full((len(grid), 3), np.nan)
    for c in range(3):
        ok = np.flatnonzero(np.isfinite(year_scale[:, c]))
        if len(ok) == 0:
            continue
        pos = np.clip(np.searchsorted(years[ok], ys), 0, len(ok) - 1)
        prev = np.clip(pos - 1, 0, len(ok) - 1)
        use = np.where(np.abs(years[ok][prev] - ys) < np.abs(years[ok][pos] - ys), prev, pos)
        out[:, c] = year_scale[ok[use], c]
    return out


def z_increment(disp_mm, first_day, grid, tau, s_grid, kernel="d2"):
    """(n_times, 3) increment of z from a displacement series.

    disp_mm : (n_days, 3) displacement in mm of days first_day .. first_day + n_days - 1,
        constant outside (0 before, its last value after)
    s_grid : (n_times, 3) scale at the grid times (`scale_on_grid`)
    """
    disp = np.asarray(disp_mm, dtype=np.float64)
    tau = int(tau)
    pad = 3 * tau + 2
    dense = np.concatenate([np.zeros((pad, 3)), disp, np.repeat(disp[-1:], pad, axis=0)]).T
    D = ss.kernel_values(dense, int(first_day) - pad, grid, tau, kernel)
    # outside the padded array the signal is constant, so the kernel value there is 0
    D = np.where(np.isfinite(D), D, 0.0)
    out = D / s_grid
    return np.where(np.isfinite(out), out, 0.0)


def add(z_rows, dz):
    """z (3 components, each (n_times,)) plus dz (n_times, 3), clipped; NaN stays NaN."""
    return [np.clip(np.asarray(z, dtype=np.float32) + dz[:, c].astype(np.float32), -Z_CLIP, Z_CLIP)
            for c, z in enumerate(z_rows)]


def ramp_displacement(onsets, duration, vector_mm, first_day, last_day):
    """(n_days, 3) sum of ramps (0 before each onset, vector_mm after onset + duration) for days
    first_day .. last_day; each ramp is linear over `duration` days (day midpoints)."""
    days = np.arange(int(first_day), int(last_day) + 1, dtype=np.float64)
    out = np.zeros((len(days), 3))
    for t0 in onsets:
        f = np.clip((days + 0.5 - float(t0)) / float(duration), 0.0, 1.0)
        out += f[:, None] * np.asarray(vector_mm, dtype=np.float64)[None, :]
    return out
