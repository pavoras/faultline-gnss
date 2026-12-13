"""Data lock for earthquake-conditioned analyses (pre-registration, rule 1).

Every analysis that selects, aligns or weights station data by earthquakes
(including control times drawn for such an analysis) must read station data
through `load_station_prelock`. It returns only epochs strictly before
2019-01-01 00:00 UTC and raises `LockViolation` when asked for anything later.

A daily NGL solution is labelled with its calendar day (MJD); the last day
that may be returned is 2018-12-31 (MJD 58483).

`read_catalogue_prelock` reads the stored earthquake catalogue up to the
lock and stops before the first hold-out row (pre-registration, rule 2).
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


LOCK_ISO_DAY = "2019-01-01"


def read_catalogue_prelock(csv_path, meta_path=None):
    """Read the rows of a stored ComCat CSV whose origin time is before the lock.

    The file is read in order and reading stops at the first row whose origin
    time (first column, ISO 8601 UTC) is on or after 2019-01-01; no later row
    is parsed (hold-out earthquakes are never read). The part read must be in
    ascending time order (ValueError otherwise). If `meta_path` (the JSON
    written with the retrieval) is given, the number of rows read must equal
    the sum of its `events_per_year` over the years before 2019; this proves
    that no row before the lock lies after the stop (ValueError otherwise).

    Returns a list of dicts (CSV columns as strings) with an added float
    `mjd` (origin time as fractional MJD).
    """
    import csv
    rows = []
    last = ""
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if not header or header[0] != "time":
            raise ValueError("first column of the catalogue must be 'time'")
        for rec in reader:
            if not rec:
                continue
            t = rec[0]
            if t[:10] >= LOCK_ISO_DAY:
                break  # hold-out part starts here; nothing after this is parsed
            if t < last:
                raise ValueError("catalogue not in ascending time order before the lock (%s after %s)"
                                 % (t, last))
            last = t
            row = dict(zip(header, rec))
            row["mjd"] = _iso_to_mjd(t)
            rows.append(row)
    if meta_path is not None:
        import json
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        expected = sum(int(n) for y, n in meta["events_per_year"].items() if str(y) < LOCK_ISO_DAY[:4])
        if expected != len(rows):
            raise ValueError("read %d rows before the lock, the retrieval metadata lists %d"
                             % (len(rows), expected))
    return rows


def read_gcmt_prelock(ndk_path):
    """Read the Global CMT solutions (NDK format, five lines per event) whose
    reference origin date is before the lock.

    The file is read block by block and reading stops at the first event whose
    origin date (first line, columns 6-15, YYYY/MM/DD) is on or after
    2019-01-01; the remaining lines of that block and everything after it are
    never parsed (hold-out earthquakes are never read). The part read must be
    in ascending date order (ValueError otherwise), so no earlier event can
    hide behind the stop.

    Returns a list of dicts: id (CMT event name), mjd (reference origin time,
    fractional MJD), lat, lon, depth_km (reference hypocentre), m0 (N m),
    mw, plane1 and plane2 (strike, dip, rake in degrees).
    """
    import math
    out = []
    last = ""
    with open(ndk_path, encoding="ascii", errors="replace") as f:
        while True:
            l1 = f.readline()
            if not l1:
                break
            if not l1.strip():
                continue
            date = l1[5:15]
            if date >= LOCK_ISO_DAY.replace("-", "/"):
                break  # hold-out part starts here; nothing after this is parsed
            if date < last:
                raise ValueError("GCMT file not in ascending date order before the lock (%s after %s)"
                                 % (date, last))
            last = date
            block = [f.readline() for _ in range(4)]
            if any(not x for x in block):
                raise ValueError("truncated NDK block at %s" % date)
            l2, _l3, l4, l5 = block
            hms = l1[16:26].strip()
            h, m, sec = hms.split(":")
            y, mo, d = (int(x) for x in date.split("/"))
            day = date_to_mjd(_dt.date(y, mo, d))
            mjd = day + (int(h) * 3600 + int(m) * 60 + float(sec)) / 86400.0
            expo = int(l4[0:2])
            tok = l5.split()
            m0 = float(tok[-7]) * 10.0 ** expo * 1e-7  # dyne cm -> N m
            out.append({
                "id": l2[0:16].strip(),
                "mjd": mjd,
                "lat": float(l1[27:33]),
                "lon": float(l1[34:41]),
                "depth_km": float(l1[42:47]),
                "m0": m0,
                "mw": (math.log10(m0) - 9.1) / 1.5,
                "plane1": tuple(float(x) for x in tok[-6:-3]),
                "plane2": tuple(float(x) for x in tok[-3:]),
            })
    return out


def _iso_to_mjd(text):
    """Fractional MJD of an ISO 8601 UTC time such as 1994-01-01T02:32:12.490Z."""
    s = text.strip().rstrip("Z")
    fmt = "%Y-%m-%dT%H:%M:%S.%f" if "." in s else "%Y-%m-%dT%H:%M:%S"
    t = _dt.datetime.strptime(s, fmt)
    day = date_to_mjd(t.date())
    secs = t.hour * 3600 + t.minute * 60 + t.second + t.microsecond * 1e-6
    return day + secs / 86400.0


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
