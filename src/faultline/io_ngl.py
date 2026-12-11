"""Readers for Nevada Geodetic Laboratory (NGL) daily station position files.

The `.tenv3` format (README_tenv3.txt at geodesy.unr.edu) has one header line
followed by one line per day with 23 whitespace-separated columns:

     1 station        2 date YYMMMDD    3 decimal year    4 MJD
     5 GPS week       6 day of week     7 reference meridian (deg)
     8 east int (m)   9 east frac (m)  10 north int (m)  11 north frac (m)
    12 up int (m)    13 up frac (m)    14 antenna height (m)
    15-17 sigma east/north/up (m)      18-20 correlation en/eu/nu
    21 latitude (deg) 22 longitude (deg) 23 height (m)

A position is the sum of the integer and the fractional part; NGL re-initialises
the integer part when the series moves by more than 10 m, so only the sum is
meaningful. This module returns east/north/up in metres relative to the first
epoch of the file, computed as (int_i - int_0) + (frac_i - frac_0) so that no
precision is lost on large integer parts.

Malformed lines (wrong column count, unparsable numbers, non-finite values,
wrong station name, date and MJD that disagree) are skipped and counted, never
fatal. Duplicate MJDs keep the first occurrence; out-of-order lines are sorted.
"""
import datetime as _dt
import json
import os

import numpy as np

PARSER_VERSION = "tenv3-2"
N_COLS = 23
SIGMA_VERY_LARGE = 9.99  # NGL writes 9.99999 for "very large" sigmas
SIGMA_BAD = 9.0          # threshold for the bad_sigma flag
DUP_TOL_M = 5e-7         # repeated-day positions closer than this count as equal

_MJD_EPOCH_ORDINAL = _dt.date(1858, 11, 17).toordinal()
_MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


def mjd_to_date(mjd):
    """Return the calendar date (datetime.date) of an integer Modified Julian Day."""
    return _dt.date.fromordinal(int(mjd) + _MJD_EPOCH_ORDINAL)


def date_to_mjd(date):
    """Return the integer Modified Julian Day of a datetime.date (or datetime)."""
    if isinstance(date, _dt.datetime):
        date = date.date()
    return date.toordinal() - _MJD_EPOCH_ORDINAL


def yymmmdd_to_mjd(token):
    """Convert an NGL date token such as '93JAN02' to MJD (years < 80 are 20xx)."""
    yy = int(token[:2])
    year = 2000 + yy if yy < 80 else 1900 + yy
    return date_to_mjd(_dt.date(year, _MONTHS[token[2:5].upper()], int(token[5:7])))


class Tenv3Series:
    """Parsed content of one `.tenv3` file.

    Array attributes (one element per accepted day, sorted by MJD):
        mjd (int32); east, north, up (float64, metres relative to the first
        epoch); sig_e, sig_n, sig_u, corr_en, corr_eu, corr_nu, ant_height
        (float32); bad_sigma (bool, any sigma >= 9.0 m: NGL's "very large"
        marker; such days are kept, consumers must mask them).
    Scalars: station, lat, lon, height (median of the per-line nominal
    coordinates over the whole file), ref_e, ref_n, ref_u (absolute position
    of the first epoch as (integer, fraction) tuples), n_lines, n_malformed,
    n_duplicate (repeated days, first occurrence kept), n_duplicate_differ
    (of those, repeats whose values differ from the kept line), malformed
    (list of up to 20 (line number, reason) tuples).
    """

    ARRAY_FIELDS = ("mjd", "east", "north", "up", "sig_e", "sig_n", "sig_u",
                    "corr_en", "corr_eu", "corr_nu", "ant_height", "bad_sigma")

    def __len__(self):
        return len(self.mjd)


def _iter_lines(source):
    if isinstance(source, (str, os.PathLike)):
        with open(source, "r", encoding="ascii", errors="replace") as f:
            for line in f:
                yield line
    else:
        for line in source:
            yield line


def parse_tenv3(source, station=None, max_examples=20):
    """Parse a `.tenv3` file.

    Parameters
    ----------
    source : path or iterable of str
        File path, or an iterable of lines (the first line is the header).
    station : str, optional
        Expected station ID. If None, it is taken from the first data line
        (never from the file name, which may carry a safe-name prefix).
    max_examples : int
        How many malformed lines to keep as examples.

    Returns
    -------
    Tenv3Series
    """
    rows = []
    malformed = []
    n_malformed = 0
    n_lines = 0
    for lineno, line in enumerate(_iter_lines(source), start=1):
        if lineno == 1 and line.lstrip("﻿ \t").split()[:1] == ["site"]:
            continue  # header
        if not line.strip():
            continue
        n_lines += 1
        p = line.split()
        reason = None
        if len(p) != N_COLS:
            reason = "columns=%d" % len(p)
        else:
            if station is None:
                station = p[0]
            if p[0] != station:
                reason = "station=%s" % p[0]
            else:
                try:
                    mjd = int(p[3])
                    if yymmmdd_to_mjd(p[1]) != mjd:
                        reason = "date/MJD mismatch"
                    else:
                        ie, fe = int(p[7]), float(p[8])
                        inn, fn = int(p[9]), float(p[10])
                        iu, fu = int(p[11]), float(p[12])
                        rest = [float(x) for x in p[13:23]]
                        vals = (fe, fn, fu, *rest)
                        if not all(np.isfinite(vals)):
                            reason = "non-finite"
                        else:
                            rows.append((mjd, ie, fe, inn, fn, iu, fu, *rest))
                except (ValueError, KeyError, IndexError) as exc:
                    reason = "parse: %s" % exc
        if reason is not None:
            n_malformed += 1
            if len(malformed) < max_examples:
                malformed.append((lineno, reason))

    s = Tenv3Series()
    s.station = station
    s.n_lines = n_lines
    s.n_malformed = n_malformed
    s.malformed = malformed
    if not rows:
        for name in Tenv3Series.ARRAY_FIELDS:
            dtype = {"mjd": np.int32, "bad_sigma": bool}.get(name, np.float64)
            setattr(s, name, np.zeros(0, dtype=dtype))
        s.lat = s.lon = s.height = float("nan")
        s.ref_e = s.ref_n = s.ref_u = (0, float("nan"))
        s.n_duplicate = s.n_duplicate_differ = 0
        return s

    mjd = np.array([r[0] for r in rows], dtype=np.int64)
    ints = np.array([(r[1], r[3], r[5]) for r in rows], dtype=np.int64)
    fracs = np.array([(r[2], r[4], r[6]) for r in rows], dtype=np.float64)
    rest = np.array([r[7:] for r in rows], dtype=np.float64)

    order = np.argsort(mjd, kind="stable")
    mjd, ints, fracs, rest = mjd[order], ints[order], fracs[order], rest[order]
    keep = np.ones(len(mjd), dtype=bool)
    keep[1:] = mjd[1:] != mjd[:-1]
    s.n_duplicate = int((~keep).sum())
    # duplicates whose values differ from the kept (first) line of the same day
    first = np.maximum.accumulate(np.where(keep, np.arange(len(mjd)), 0))
    dup = np.flatnonzero(~keep)
    f = first[dup]
    dpos = np.abs((ints[dup] - ints[f]).astype(np.float64) + (fracs[dup] - fracs[f]))
    differs = (dpos > DUP_TOL_M).any(axis=1) | (rest[dup] != rest[f]).any(axis=1)
    s.n_duplicate_differ = int(differs.sum())
    mjd, ints, fracs, rest = mjd[keep], ints[keep], fracs[keep], rest[keep]

    rel = (ints - ints[0]).astype(np.float64) + (fracs - fracs[0])
    s.mjd = mjd.astype(np.int32)
    s.east, s.north, s.up = rel[:, 0].copy(), rel[:, 1].copy(), rel[:, 2].copy()
    s.ant_height = rest[:, 0].astype(np.float32)
    s.sig_e, s.sig_n, s.sig_u = (rest[:, i].astype(np.float32) for i in (1, 2, 3))
    s.corr_en, s.corr_eu, s.corr_nu = (rest[:, i].astype(np.float32) for i in (4, 5, 6))
    s.bad_sigma = (rest[:, 1:4] >= SIGMA_BAD).any(axis=1)
    s.lat = float(np.median(rest[:, 7]))
    s.lon = float(np.median(rest[:, 8]))
    s.height = float(np.median(rest[:, 9]))
    s.ref_e = (int(ints[0, 0]), float(fracs[0, 0]))
    s.ref_n = (int(ints[0, 1]), float(fracs[0, 1]))
    s.ref_u = (int(ints[0, 2]), float(fracs[0, 2]))
    return s


# ---------------------------------------------------------------------------
# Compact per-station files (written by scripts/ingest_daily.py)
# ---------------------------------------------------------------------------

_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {"COM%d" % i for i in range(10)} | {"LPT%d" % i for i in range(10)}


def safe_file_name(name):
    """Local file name for a station-derived name (e.g. "COM2.npz").

    Windows device names (CON, PRN, AUX, NUL, COM0-9, LPT0-9; any case, any
    extension) cannot be used as file names, so they get a leading underscore.
    All other names are returned unchanged.
    """
    if name.split(".")[0].upper() in _WINDOWS_RESERVED:
        return "_" + name
    return name


def save_station(path, series, source_sha256, source_path=""):
    """Write a Tenv3Series to a compressed `.npz` file (atomic replace)."""
    meta = dict(station=series.station, lat=series.lat, lon=series.lon, height=series.height,
                ref_e=series.ref_e, ref_n=series.ref_n, ref_u=series.ref_u,
                n_lines=series.n_lines, n_malformed=series.n_malformed,
                n_duplicate=series.n_duplicate, n_duplicate_differ=series.n_duplicate_differ,
                source_sha256=source_sha256, source_path=source_path,
                parser_version=PARSER_VERSION)
    arrays = {name: getattr(series, name) for name in Tenv3Series.ARRAY_FIELDS}
    tmp = "%s.%d.tmp.npz" % (path, os.getpid())
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def load_station_file(path):
    """Read a file written by `save_station`. Returns (arrays dict, meta dict)."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {name: z[name] for name in Tenv3Series.ARRAY_FIELDS}
        meta = json.loads(str(z["meta"]))
    return arrays, meta
