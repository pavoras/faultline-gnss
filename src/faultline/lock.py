"""Data lock for earthquake-conditioned analyses (pre-registration, rule 1).

Every analysis that selects, aligns or weights station data by earthquakes
(including control times drawn for such an analysis) must read station data
through `load_station_prelock`. It returns only epochs strictly before
2019-01-01 00:00 UTC and raises `LockViolation` when asked for anything later.

A daily NGL solution is labelled with its calendar day (MJD); the last day
that may be returned is 2018-12-31 (MJD 58483).
"""
import datetime as _dt
import os

import numpy as np

from . import DEFAULT_DERIVED_ROOT
from .io_ngl import Tenv3Series, date_to_mjd, load_station_file, safe_file_name

LOCK_DATETIME = _dt.datetime(2019, 1, 1, tzinfo=_dt.timezone.utc)
LOCK_MJD = 58484  # MJD of 2019-01-01; epochs must satisfy mjd < LOCK_MJD
assert date_to_mjd(LOCK_DATETIME.date()) == LOCK_MJD

DEFAULT_DAILY_DIR = os.path.join(DEFAULT_DERIVED_ROOT, "daily_v1")


class LockViolation(RuntimeError):
    """Raised when an earthquake-conditioned analysis asks for locked dates."""


def _to_mjd(value):
    """Convert an int MJD, a datetime.date or an aware/naive-UTC datetime to MJD.

    A datetime that is not exactly midnight is rounded up, so that a request
    ending at e.g. 2018-12-31T12:00 is treated as touching 2018-12-31 only.
    """
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("bool is not a valid date or MJD")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, _dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(_dt.timezone.utc).replace(tzinfo=None)
        mjd = date_to_mjd(value.date())
        if value.time() != _dt.time(0):
            mjd += 1
        return mjd
    if isinstance(value, _dt.date):
        return date_to_mjd(value)
    raise TypeError("expected int MJD, date or datetime, got %r" % type(value))


def check_range(start=None, end=None):
    """Validate a requested half-open range [start, end) against the lock.

    `end` defaults to the lock date. Returns (start_mjd or None, end_mjd).
    Raises LockViolation if the range reaches 2019-01-01 or later.
    """
    s = _to_mjd(start)
    e = _to_mjd(end)
    if e is None:
        e = LOCK_MJD
    if e > LOCK_MJD:
        raise LockViolation("requested end %s is after the data lock (2019-01-01)" % mjd_label(e))
    if s is not None and s >= LOCK_MJD:
        raise LockViolation("requested start %s is on or after the data lock (2019-01-01)" % mjd_label(s))
    return s, e


def mjd_label(mjd):
    """Human-readable label for an MJD."""
    from .io_ngl import mjd_to_date
    return "%s (MJD %d)" % (mjd_to_date(mjd).isoformat(), mjd)


def load_station_prelock(station, start=None, end=None, daily_dir=DEFAULT_DAILY_DIR):
    """Load one station's daily series, restricted to dates before the lock.

    Parameters
    ----------
    station : str
        Station ID; the file `<daily_dir>/<station>.npz` is read.
    start, end : int MJD, datetime.date or datetime, optional
        Half-open range [start, end). `end` defaults to 2019-01-01 and may not
        be later than that.
    daily_dir : str
        Directory of the per-station files written by ingest_daily.py.

    Returns
    -------
    (arrays, meta) : dict of numpy arrays (copies, already cut), dict of
    station metadata without whole-file counts (which would leak the
    length of the locked part)
    """
    s, e = check_range(start, end)
    arrays, meta = load_station_file(os.path.join(daily_dir, safe_file_name(station + ".npz")))
    mjd = arrays["mjd"]
    sel = mjd < e
    if s is not None:
        sel &= mjd >= s
    out = {name: np.array(arrays[name][sel]) for name in Tenv3Series.ARRAY_FIELDS}
    del arrays
    if len(out["mjd"]) and out["mjd"].max() >= LOCK_MJD:  # defensive, cannot happen
        raise LockViolation("internal error: locked epochs in output")
    # pass on only metadata that carries no information about locked dates
    keep = ("station", "lat", "lon", "height", "ref_e", "ref_n", "ref_u",
            "source_sha256", "parser_version")
    meta = {k: meta[k] for k in keep if k in meta}
    meta["lock_end_mjd"] = e
    return out, meta
