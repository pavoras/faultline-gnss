"""Time functions and displacement series for injection tests (Line A design,
section 5.2).

A synthetic signal is the static surface displacement of a source
(`faultline.sources`) multiplied by a dimensionless time function f(t) of the
time since onset t (days). f = 0 before onset; the source's displacement is
the full amplitude (f = 1) of the step, the ramp, the peak of
ramp-and-return and the value of the logarithmic transient at its
normalisation time `t_norm` (it keeps growing afterwards).

Time convention. A daily solution labelled with day d (integer MJD) is the
mean position over its UTC day, i.e. over [d, d + 1) in MJD. The onset t0
(MJD) may be fractional. The value injected into day d is
* for `Step`: the day mean of the step, clip(d + 1 - t0, 0, 1), so the day
  that contains the onset gets the fraction of the day after the onset;
* for all other time functions: f evaluated at the day's midpoint,
  t = d + 0.5 - t0 (exact for the linear parts of a ramp; an approximation
  only on the day that contains a kink).

This module only produces displacement arrays (metres, shape (n_days, 3) =
east, north, up); adding them to station positions and running the detector
is left to the caller.
"""
from dataclasses import dataclass

import numpy as np


def _daily_midpoint(f, mjd, t0):
    """Value of time function f for daily solutions mjd (midpoint rule)."""
    return f(np.asarray(mjd, float) + 0.5 - float(t0))


@dataclass
class Step:
    """f(t) = 0 for t < 0, 1 for t >= 0. For daily solutions (`daily`) the
    day mean clip(d + 1 - t0, 0, 1) is used (partial step on the onset day)."""

    def __call__(self, t):
        t = np.asarray(t, float)
        return (t >= 0).astype(float)

    def daily(self, mjd, t0):
        return np.clip(np.asarray(mjd, float) + 1.0 - float(t0), 0.0, 1.0)


@dataclass
class Ramp:
    """Linear ramp from 0 at t = 0 to 1 at t = duration (days), then 1."""
    duration: float

    def __post_init__(self):
        if self.duration <= 0:
            raise ValueError("duration must be positive")

    def __call__(self, t):
        t = np.asarray(t, float)
        return np.clip(t / self.duration, 0.0, 1.0)

    def daily(self, mjd, t0):
        return _daily_midpoint(self, mjd, t0)


@dataclass
class RampAndReturn:
    """Ramp up over `duration` days, hold at 1 for `hold` days, then ramp back
    to 0 over `return_duration` days (default: equal to `duration`)."""
    duration: float
    hold: float = 0.0
    return_duration: float = None

    def __post_init__(self):
        if self.return_duration is None:
            self.return_duration = self.duration
        if self.duration <= 0 or self.return_duration <= 0 or self.hold < 0:
            raise ValueError("durations must be positive and hold non-negative")

    def __call__(self, t):
        t = np.asarray(t, float)
        up = np.clip(t / self.duration, 0.0, 1.0)
        t_down = t - self.duration - self.hold
        down = np.clip(t_down / self.return_duration, 0.0, 1.0)
        return up - down

    def daily(self, mjd, t0):
        return _daily_midpoint(self, mjd, t0)


@dataclass
class LogDecay:
    """Step followed by a logarithmic transient (post-seismic-like):

        f(t) = step_fraction + (1 - step_fraction) * log(1 + t/tau) / log(1 + t_norm/tau)

    for t >= 0, 0 before. The amplitude (the source's displacement) is
    defined at t = t_norm, where f = 1; f is not bounded and keeps growing
    after t_norm (e.g. f(10 t_norm) > 1), so a recovery study must state
    t_norm together with the amplitude.
    tau: characteristic time (days); t_norm: normalisation time (days);
    step_fraction: share of the amplitude released at onset (0 = no step).
    """
    tau: float
    t_norm: float = 365.25
    step_fraction: float = 0.0

    def __post_init__(self):
        if self.tau <= 0 or self.t_norm <= 0:
            raise ValueError("tau and t_norm must be positive")
        if not 0.0 <= self.step_fraction <= 1.0:
            raise ValueError("step_fraction must be within [0, 1]")

    def __call__(self, t):
        t = np.asarray(t, float)
        tp = np.maximum(t, 0.0)
        g = np.log1p(tp / self.tau) / np.log1p(self.t_norm / self.tau)
        f = self.step_fraction + (1.0 - self.step_fraction) * g
        return np.where(t >= 0, f, 0.0)

    def daily(self, mjd, t0):
        return _daily_midpoint(self, mjd, t0)


@dataclass
class ExpAccel:
    """Accelerating growth from 0 at t = 0 to 1 at t = duration (days):

        f(t) = (exp(t / tau) - 1) / (exp(duration / tau) - 1)  for 0 <= t <= duration,

    0 before onset and 1 after `duration`. A small tau concentrates the
    motion at the end (pre-event slip accelerating towards the origin time);
    tau -> infinity gives the linear ramp.
    """
    duration: float
    tau: float

    def __post_init__(self):
        if self.duration <= 0 or self.tau <= 0:
            raise ValueError("duration and tau must be positive")

    def __call__(self, t):
        t = np.clip(np.asarray(t, float), 0.0, self.duration)
        return np.expm1(t / self.tau) / np.expm1(self.duration / self.tau)

    def daily(self, mjd, t0):
        return _daily_midpoint(self, mjd, t0)


def displacement_series(source, time_function, t0_mjd, station_lat, station_lon, mjd,
                        max_distance_m=500e3):
    """Displacement (n_days, 3) = (east, north, up) in metres of one station.

    source: object with `displacement_at(lat, lon) -> (3,)` in metres
        (any source of `faultline.sources`).
    time_function: callable f(t) of days since onset; if it has a method
        `daily(mjd, t0)` (all time functions of this module), that gives the
        value per daily solution (see the module's time convention);
        otherwise f is evaluated at the day's midpoint.
    t0_mjd: onset (MJD, may be fractional).
    station_lat, station_lon: station position (degrees).
    mjd: integer MJD labels of the daily solutions (array; a scalar is one day).
    max_distance_m: validity distance of the flat half-space sources; beyond
        it a warning is issued (values are not changed).
    """
    mjd = np.atleast_1d(np.asarray(mjd, float))
    if mjd.ndim != 1:
        raise ValueError("mjd must be a scalar or a 1-D array")
    if not np.all(np.isfinite(mjd)):
        raise ValueError("mjd contains NaN or infinite values")
    t0 = float(t0_mjd)
    if not np.isfinite(t0):
        raise ValueError("t0_mjd must be finite")
    u = np.asarray(source.displacement_at(float(station_lat), float(station_lon),
                                          max_distance_m=max_distance_m), float)
    if u.shape != (3,):
        raise ValueError("source must return a (3,) displacement for one point")
    if hasattr(time_function, "daily"):
        f = time_function.daily(mjd, t0)
    else:
        f = _daily_midpoint(time_function, mjd, t0)
    f = np.asarray(f, float)
    return f[:, None] * u[None, :]
