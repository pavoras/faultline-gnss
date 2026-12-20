"""T025: fixed artefact checks, positive-evidence tests, classes and gates for measured offset episodes.

Pure functions only (no file or network access). The runner `scripts/lineA_T025.py` measures each item with the
T023 estimator and passes the numbers in. Pre-registration: prereg/T025_unattributed_followup.md; thresholds:
experiments/T025/config.json.

Sections
  date gates      raw-byte gates of every metadata or second-solution format (nothing dated 2019-01-01 or later
                  is parsed or kept)
  field           an item's measured offset field and the removals of the checks
  checks          A1 to A5 and the A-combination; the all-checks table
  classes         the class rule, check removal, survival and mislabel shares, gates, eligibility
  P1, P2          source-model test and second-solution comparison
"""
import datetime as dt
import hashlib
import itertools
import json
import math
import re

import numpy as np

from faultline import offsets as off

LOCK_DATE = dt.date(2019, 1, 1)
MJD_EPOCH = dt.date(1858, 11, 17)
LOCK_MJD = (LOCK_DATE - MJD_EPOCH).days          # 58484

A_CHECKS = ("A1", "A2", "A3", "A4")
ALL_CHECKS = A_CHECKS + ("A_comb", "A5")
A_CLASSES = A_CHECKS + ("A_comb",)
MISLABEL_CLASSES = A_CLASSES + ("A5",)
CLASS_ORDER = ("T",) + A_CHECKS + ("A_comb", "A5", "N", "U")

# thresholds (mirrored in experiments/T025/config.json; a test checks that both agree)
X_MM = 20.0
EXPLAIN_RESID_MM = 10.0
D3_TOL_MM = 0.5
A1_WINDOW_D = 90
A1_CODE1_MATCH_D = 2
A2_RADIUS_KM = 5.0
A2_SIGMA_MIN_DATES = 30
A2_DIFF_Z = 3.0
A2_PARTNER_SHARE_MAX = 0.3
A3_RADIUS_KM = 50.0
A3_SUPPORT_SHARE = 0.3
A3_SUPPORT_Z = 2.0
A3_MIN_NEIGHBOURS = 2
A3_EVAL_SITES = 2
A4_MIN_SITES = 10
A5_REACH_D = 365
A5_MIN_SIDE = 250
A5_DBIC = 10.0
A5_NULL_DATES = 30
A5_NULL_MIN_VALID = 20
A5_Q = 95.0
A5_MIN_SITES = 2
A1_EVAL_SITES = 2
A2_EVAL_SITES = 1
REMOVAL_SHARE = 0.2
SURVIVAL_MAX = 0.2
N_SHARE_MAX = 0.5
G1_MIN = 20
G1D_MIN_SHARE = 0.95
G1D_MIN = 10
G2_MIN = 20
MISLABEL_MAX = 0.3
G3_PRIMARY_MIN = 20
G3_NL_MIN = 10
G4_MIN = 10
G5_P1_MAX = 0.05
G5_P1_MIN = 20
G5_P2_CHANCE_MAX = 0.1
G5_P2_R_MIN = 10
G5_P2_TP_MIN = 0.6
G5_P2_E_MIN = 5
P1_MIN_SITES = 10
P1_STARTS = 50
P1_MAX_NFEV = 50
P1_DEPTH_KM = (0.5, 30.0)
P1_DBIC = 10.0
P1_CHI2_MAX = 2.0
P1_SUPPORT_SITES = 2
P1_SUPPORT_Z = 3.0
P1_SUPPORT_SHARE = 0.5
P2_AGREE_SHARE = 0.5
P2_AGREE_DEG = 45.0
P2_DISAGREE_SHARE = 0.25
P2_MIN_SITES = 2
ELIG_SIG_SITES = 3
ELIG_Z = 3.0


def mjd_of_date(d):
    return (d - MJD_EPOCH).days


# ---------------------------------------------------------------------------
# date gates (raw bytes; nothing dated on or after the lock is parsed)
# ---------------------------------------------------------------------------

# NGL steps.txt is read as in T023 by `tier2.read_steps` (station, date and code split off; a line dated on or
# after the lock is skipped; the event text is never parsed), so that the reproduction uses T023's data path.


# IGS site logs: blocks 3.n (receiver), 4.n (antenna), 10.n (local episodic effects)
_IGS_BLOCK = re.compile(rb'^\s*(3|4|10)\.(\d+)\s')
_IGS_ANY_HEAD = re.compile(rb'^\s*\d+\.(?:\d+|x)?\s')
_ISO_DATE = re.compile(rb'(\d{4})-(\d{2})-(\d{2})')
IGS_KIND = {b"3": "receiver", b"4": "antenna", b"10": "episodic"}


def _date_mjd(m):
    try:
        return mjd_of_date(dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
    except ValueError:
        return None


def _field_value(line):
    i = line.find(b":")
    return line[i + 1:] if i >= 0 else b""


def igs_log_blocks(raw):
    """Gated equipment and episodic-effect blocks of one IGS site log (bytes).

    A block's start date (receiver, antenna: "Date Installed"; episodic: the first date of the "Date" line) is
    read from the raw bytes before anything else; a block without a readable start or starting on or after
    2019-01-01 is discarded and its text never decoded. An end date on or after the lock, or unreadable, becomes
    None (open). Returns (blocks, counts): blocks = list of {kind, start, end, type}; counts = kept/discarded."""
    blocks, cur = [], None
    lines = raw.splitlines()

    def close(b):
        if b is not None:
            blocks.append(b)

    for line in lines:
        m = _IGS_BLOCK.match(line)
        if m:
            close(cur)
            cur = {"kind": IGS_KIND[m.group(1)], "lines": [line]}
            continue
        if _IGS_ANY_HEAD.match(line):
            close(cur)
            cur = None
            continue
        if cur is not None:
            cur["lines"].append(line)
    close(cur)
    kept, discarded = [], 0
    for b in blocks:
        start = end = None
        if b["kind"] == "episodic":
            first = b["lines"][0]
            v = _field_value(first)
            ds = list(_ISO_DATE.finditer(v))
            start = _date_mjd(ds[0]) if ds else None
            end = _date_mjd(ds[1]) if len(ds) > 1 else None
            if "/" not in v.decode("ascii", "replace"):
                end = start
        else:
            for line in b["lines"]:
                if b"Date Installed" in line:
                    ds = _ISO_DATE.search(_field_value(line))
                    start = _date_mjd(ds) if ds else None
                elif b"Date Removed" in line:
                    ds = _ISO_DATE.search(_field_value(line))
                    end = _date_mjd(ds) if ds else None
        if start is None or start >= LOCK_MJD:
            discarded += 1
            continue
        if end is not None and end >= LOCK_MJD:
            end = None
        # the head line of an episodic block holds its date range: keep no text of it
        typ = "episodic" if b["kind"] == "episodic" else _field_value(b["lines"][0]).strip().decode("ascii", "replace")
        kept.append({"kind": b["kind"], "start": int(start), "end": None if end is None else int(end), "type": typ})
    return kept, {"kept": len(kept), "discarded": discarded}


def log_covers(blocks, t0):
    """The log documents the equipment from t0 on: a receiver and an antenna block starting on or before t0."""
    ok = {"receiver": False, "antenna": False}
    for b in blocks:
        if b["kind"] in ok and b["start"] <= t0:
            ok[b["kind"]] = True
    return all(ok.values())


def log_change_dates(blocks, t0, t1, code1_dates, match_d=A1_CODE1_MATCH_D):
    """Dates in [t0, t1] of receiver or antenna changes (every block but the first of its kind) and of episodic
    effects, with no code-1 step within `match_d` days."""
    out = set()
    first = {}
    for b in sorted(blocks, key=lambda b: (b["start"], b["kind"])):
        if b["kind"] in ("receiver", "antenna") and b["kind"] not in first:
            first[b["kind"]] = b["start"]
            continue
        s = b["start"]
        if t0 <= s <= t1:
            c1 = np.asarray(code1_dates, float)
            if not (len(c1) and np.min(np.abs(c1 - s)) <= match_d):
                out.add(int(s))
    return sorted(out)


# SOPAC raw archive members: "<4-character station>r.neu", Unix-compress'ed as "<...>r.neu.Z" in the archive in
# use. Only this raw product is read ("r" = raw; whole-series-fit products such as Clean, Detrend or Filter are
# excluded by the prereg's raw-only rule, and any other member name is left unread).
_SOPAC_RAW_NAME = re.compile(r'^([A-Za-z0-9]{4})r\.neu(\.Z)?$')


def sopac_raw_member(basename):
    """(STATION, compressed) for a raw-series member name, else None (member not read)."""
    m = _SOPAC_RAW_NAME.match(basename)
    if m is None:
        return None
    return m.group(1).upper(), m.group(2) is not None


# Unix `compress` (.Z, LZW) decoder, standard library only. Format as written by compress 4.x and read by
# ncompress and gzip: magic 1F 9D; a flag byte with the maximum code width (bits 0-4, 9 to 16) and block mode
# (bit 7; code 256 = CLEAR resets the table); codes packed LSB first, starting at 9 bits. Codes are written in
# groups of 8 (one group = n_bits bytes); when the code width grows or a CLEAR is read, the rest of the current
# group is padding and is skipped.
LZW_MAGIC = b"\x1f\x9d"
LZW_BLOCK_MODE = 0x80
LZW_RESERVED = 0x60
LZW_INIT_BITS = 9
LZW_MAX_BITS = 16
LZW_CLEAR = 256
DECODE_MAX_BYTES = 64 * 2 ** 20     # a decoded member larger than this is refused (ValueError), never built


def lzw_decompress(data, max_bytes=None):
    """Decompress one Unix-compress (.Z) stream held in memory; raises ValueError on a malformed stream or once
    the output exceeds `max_bytes` (default DECODE_MAX_BYTES)."""
    max_bytes = DECODE_MAX_BYTES if max_bytes is None else max_bytes
    data = bytes(data)
    if len(data) < 3 or data[:2] != LZW_MAGIC:
        raise ValueError("not a compress (.Z) stream")
    flags = data[2]
    if flags & LZW_RESERVED:
        raise ValueError("reserved flag bits set")
    maxbits = flags & 0x1f
    if not LZW_INIT_BITS <= maxbits <= LZW_MAX_BITS:
        raise ValueError("maximum code width %d outside 9-16" % maxbits)
    block = bool(flags & LZW_BLOCK_MODE)
    maxmax = 1 << maxbits
    base = [bytes([i]) for i in range(256)] + ([b""] if block else [])     # 256 = CLEAR in block mode
    table = list(base)
    n_bits = LZW_INIT_BITS
    maxcode = (1 << n_bits) - 1          # as ncompress and gzip: the width grows once free_ent exceeds maxcode
    prev = None
    out = []
    size = 0
    pos, end = 3, len(data)
    while pos < end:
        grp = data[pos:pos + n_bits]
        ncodes = (len(grp) * 8) // n_bits
        val = int.from_bytes(grp, "little")
        mask = (1 << n_bits) - 1
        next_pos = pos + n_bits
        for k in range(ncodes):
            if len(table) > maxcode:
                # width grows: the rest of this group is padding (none if no code of the group was read yet)
                n_bits += 1
                maxcode = maxmax if n_bits == maxbits else (1 << n_bits) - 1
                if k == 0:
                    next_pos = pos
                break
            code = (val >> (k * n_bits)) & mask
            if block and code == LZW_CLEAR:
                table = list(base)
                n_bits = LZW_INIT_BITS
                maxcode = (1 << n_bits) - 1
                prev = None
                break                    # the rest of the group is padding
            if prev is None:
                if code >= 256:
                    raise ValueError("first code of a table is not a literal")
                cur = table[code]
            elif code < len(table):
                cur = table[code]
            elif code == len(table):
                cur = prev + prev[:1]   # the entry being defined (KwKwK)
            else:
                raise ValueError("code beyond the table")
            out.append(cur)
            size += len(cur)
            if size > max_bytes:
                raise ValueError("decoded size above the limit")
            if prev is not None and len(table) < maxmax:
                table.append(prev + cur[:1])
            prev = cur
        pos = next_pos
    return b"".join(out)


ZIP_MAGIC = b"PK\x03\x04"


def zip_single_member(data, expected_name, max_bytes=None):
    """The bytes of the only entry of a ZIP archive held in memory (standard library `zipfile`, stored or
    deflated, CRC checked). The entry must be a plain file named `expected_name` of at most `max_bytes` (default
    DECODE_MAX_BYTES; zipfile stops reading at the declared size and checks the CRC); anything else raises
    ValueError."""
    max_bytes = DECODE_MAX_BYTES if max_bytes is None else max_bytes
    import io
    import zipfile
    import zlib
    try:
        with zipfile.ZipFile(io.BytesIO(bytes(data))) as z:
            infos = z.infolist()
            if len(infos) != 1:
                raise ValueError("ZIP member holds %d entries, not 1" % len(infos))
            i = infos[0]
            if i.is_dir() or i.flag_bits & 0x1 or i.filename != expected_name:
                raise ValueError("ZIP entry is not the expected plain file")
            if i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("ZIP entry compression method %d not supported" % i.compress_type)
            if i.file_size > max_bytes:
                raise ValueError("decoded size above the limit")
            out = z.read(i)
            if len(out) > max_bytes:
                raise ValueError("decoded size above the limit")
            return out
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as e:
        raise ValueError("ZIP member not readable: %s" % type(e).__name__) from None


def sopac_member_bytes(basename, raw):
    """The text of a raw-series member, decompressed in memory if it is a .Z member; None if not a raw member.

    A .Z member is decoded by its leading bytes: a Unix-compress stream (1F 9D) by `lzw_decompress`; a ZIP
    archive (50 4B 03 04) holding exactly one entry named as the member without ".Z" by `zip_single_member`
    (the archive in use, GLB_Raw_TrendNeuTimeSeries_sopac_20190727.tar, holds such ZIP members under the .Z
    name). Any other content raises ValueError."""
    kind = sopac_raw_member(basename)
    if kind is None:
        return None
    if not kind[1]:
        return bytes(raw)
    head = bytes(raw[:4])
    if head[:2] == LZW_MAGIC:
        return lzw_decompress(raw)
    if head == ZIP_MAGIC:
        return zip_single_member(raw, basename[:-2])
    raise ValueError("a .Z member is neither a compress stream nor a ZIP archive")


# SOPAC raw .neu rows. The archive in use (GLB_Raw_TrendNeuTimeSeries_sopac_20190727.tar) has no year and
# day-of-year columns: a data row is seven decimal fields, decimal year then three signed positions and three
# unsigned sigmas; '#' lines are headers (they hold models fitted on later data and are skipped unread). The
# order of the three positions (taken as north, east, up as in the generic SOPAC order) and their unit (taken as
# metres) are checked by the `probe` command on aggregates only.
#
# Lock: the integer part of the decimal year is read first, from the leading bytes only; a year of 2019 or later
# rejects the row before any other field is parsed. For earlier years the day is
#     date = 1 January of Y + floor(f * L) days,   f = the fraction digits of the decimal year, L = days in Y,
# which returns day-of-year doy exactly for the mid-day convention Y + (doy - 0.5) / L used by GAMIT/GLOBK
# series (rounding error at 4 fraction digits below 0.02 day). The computed date of a year of 2018 or earlier
# is never in 2019; a row whose date is on or after 2019-01-01 is still rejected as a guard. The convention is
# enforced, because only under it is the computed date the real date: a pre-2019 row counts as outside the
# format unless its decimal year has exactly NEU_FRAC_DIGITS fraction digits and f * L lies within
# NEU_MIDDAY_TOL day of a mid-day (k + 0.5). Under any other convention (start or end of day, Julian years) most
# rows fail this and the run stops on the share of rows outside the format; a station whose kept dates repeat
# or decrease also stops the run (`neu_date_order_ok`). Only then is the rest of the row matched.
_NEU_YEAR = re.compile(rb'^\s*(\d{4})\.(\d+)(?:\s|$)')
_NEU_ROW = re.compile(rb'^\s*\d{4}\.\d+\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)'
                      rb'\s+(\d+\.\d+)\s*$')
NEU_FIRST_YEAR = 1980
NEU_FRAC_DIGITS = 4
NEU_MIDDAY_TOL = 0.1
NEU_M_TO_MM = 1e3


def neu_row_mjd(y, frac_digits):
    """MJD of a row from the integer year and the fraction digits of its decimal year (convention above)."""
    ylen = 366 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 365
    day = (int(frac_digits) * ylen) // (10 ** len(frac_digits))
    return mjd_of_date(dt.date(y, 1, 1)) + day


def neu_midday_ok(y, frac_digits):
    """True if the decimal year has NEU_FRAC_DIGITS fraction digits and lies within NEU_MIDDAY_TOL day of the
    middle of a day of year Y (exact integer arithmetic)."""
    if len(frac_digits) != NEU_FRAC_DIGITS:
        return False
    ylen = 366 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 365
    scale = 10 ** NEU_FRAC_DIGITS
    rem = (int(frac_digits) * ylen) % scale
    return abs(rem - scale // 2) <= NEU_MIDDAY_TOL * scale


def neu_date_order_ok(mjd):
    """True if the kept dates of one series strictly increase (no repeated, no decreasing date)."""
    return bool(np.all(np.diff(np.asarray(mjd, np.int64)) > 0))


def _neu_gate(raw, counts):
    """The raw-byte line gate of a .neu text: yields (mjd, match, line) for each data row dated before the lock.
    '#' header lines are skipped unread; rows of 2019 or later are counted as rejected_lock before any field
    after the year is parsed; every other line is only counted."""
    for line in raw.splitlines():
        s = line.lstrip()
        if s.startswith(b"#"):
            counts["header"] += 1
            continue
        ym = _NEU_YEAR.match(line)
        if not ym:
            if s:
                counts["other"] += 1
            continue
        y = int(ym.group(1))
        if y >= LOCK_DATE.year:
            counts["rejected_lock"] += 1
            continue
        if y < NEU_FIRST_YEAR:
            counts["other"] += 1
            continue
        t = neu_row_mjd(y, ym.group(2))
        if t >= LOCK_MJD:
            counts["rejected_lock"] += 1
            continue
        if not neu_midday_ok(y, ym.group(2)):
            counts["other"] += 1
            continue
        m = _NEU_ROW.match(line)
        if not m:
            counts["other"] += 1
            continue
        counts["kept"] += 1
        yield t, m, line


def neu_lines(raw):
    """Gated rows of one SOPAC raw .neu file (bytes); see the gate above. Returns (mjd, east_mm, north_mm,
    counts)."""
    mjd, e, n = [], [], []
    counts = {"kept": 0, "rejected_lock": 0, "header": 0, "other": 0}
    for t, m, _ in _neu_gate(raw, counts):
        mjd.append(t)
        n.append(float(m.group(1)) * NEU_M_TO_MM)
        e.append(float(m.group(2)) * NEU_M_TO_MM)
    return np.asarray(mjd, np.int64), np.asarray(e, float), np.asarray(n, float), counts


def neu_format_stats(raw):
    """Aggregates of one .neu text for the format probe, from the gated (pre-lock) rows only: counts, the year
    range, the number of fraction digits of the decimal year, the number of rows sharing a date with an earlier row, the median absolute day-to-day change of
    fields 2-4 and the median of fields 5-7 (both in mm if the unit is metres). Nothing per row is returned."""
    counts = {"kept": 0, "rejected_lock": 0, "header": 0, "other": 0}
    rows, frac = [], {}
    for t, m, line in _neu_gate(raw, counts):
        rows.append([t] + [float(m.group(k)) * NEU_M_TO_MM for k in range(1, 7)])
        k = len(_NEU_YEAR.match(line).group(2))
        frac[k] = frac.get(k, 0) + 1
    out = {"counts": counts, "frac_digits": frac, "year_min": None, "year_max": None, "dup_dates": 0,
           "date_order_ok": neu_date_order_ok([r[0] for r in rows]), "step_med": None, "sig_med": None}
    if rows:
        a = np.asarray(rows, float)
        years = [dt.date.fromordinal(MJD_EPOCH.toordinal() + int(x)).year for x in (a[:, 0].min(), a[:, 0].max())]
        out["year_min"], out["year_max"] = years
        out["dup_dates"] = int(len(a) - len(np.unique(a[:, 0])))
        out["sig_med"] = [float(np.median(a[:, k])) for k in (4, 5, 6)]
        a = a[np.argsort(a[:, 0], kind="stable")]
        one = np.diff(a[:, 0]) == 1
        if one.sum() >= 10:
            out["step_med"] = [float(np.median(np.abs(np.diff(a[:, k])[one]))) for k in (1, 2, 3)]
    return out


# ---------------------------------------------------------------------------
# lists, identities, blinding
# ---------------------------------------------------------------------------

def list_hash(records):
    """SHA-256 of compact JSON of sorted [index, owner tile, first MJD, last MJD] (as scripts/T025_extract_list.py)."""
    rows = sorted([int(r["index"])] + [str(r["key"][0]), int(r["key"][1]), int(r["key"][2])] for r in records)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def opaque_ids(n, rng):
    """n opaque identifiers in a seeded random order: element k is the id of item k."""
    perm = rng.permutation(n)
    return ["t025_%05d" % int(p) for p in perm]


# ---------------------------------------------------------------------------
# the field and removals
# ---------------------------------------------------------------------------

def km_between(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def make_field(st_vec, site_of, sigma, site_lat, site_lon, d3_hat=None, q95=None, x_mm=X_MM):
    """An item's offset field: station vectors {station: (E, N) or None}, {station: site}, null sigma {site:
    (sE, sN)}, site positions. The deciding sites and d3_hat are computed from the vectors."""
    sites = off.site_vectors(st_vec, site_of)
    d3, deciding = off.d3_of(sites)
    return {"st_vec": dict(st_vec), "site_of": dict(site_of), "sigma": {int(k): tuple(v) for k, v in sigma.items()},
            "site_lat": list(site_lat), "site_lon": list(site_lon), "sites": sites,
            "d3_hat": d3 if d3_hat is None else float(d3_hat), "deciding": list(deciding), "q95": q95,
            "x_mm": float(x_mm)}


def empty_removal():
    return {"replace": {}, "drop_sites": set(), "subtract": None}


def union(removals):
    """Union of removals: a station dropped by any removal is dropped; otherwise the first replacement holds;
    dropped sites are united; at most one subtraction (A4)."""
    u = empty_removal()
    for r in removals:
        for n, v in r["replace"].items():
            if v is None:
                u["replace"][n] = None
            elif n not in u["replace"]:
                u["replace"][n] = v
        u["drop_sites"] |= set(r["drop_sites"])
        if r["subtract"] is not None:
            u["subtract"] = r["subtract"]
    return u


def apply_removal(field, rem):
    """(residual d3, remaining sites) after a removal."""
    st = dict(field["st_vec"])
    st.update(rem["replace"])
    sites = off.site_vectors(st, field["site_of"])
    sub = None
    if rem["subtract"] is not None:
        sub = {s: rem["subtract"] for s in sites}
    return off.residual_d3(sites, drop=set(rem["drop_sites"]), subtract=sub)


def explains(field, resid):
    return bool(resid < EXPLAIN_RESID_MM and resid <= off.EXPLAIN_SHARE * field["d3_hat"])


def z_safe(v, sigma):
    """z of an (E, N) offset; 0 (not significant) if sigma is missing, zero or not finite (offsets.z_of would
    return infinity)."""
    if sigma is None or len(sigma) != 2 or not all(math.isfinite(x) and x > 0 for x in sigma):
        return 0.0
    return off.z_of(v, sigma)


def n_sig_sites(field, rest, z=ELIG_Z):
    return sum(1 for s, v in rest.items() if z_safe(v, field["sigma"].get(s)) >= z)


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def _sites_with_stations(field, stations):
    return {field["site_of"][n] for n in stations if n in field["site_of"]}


def check_a1(field, covered_stations, new_vectors):
    """A1. covered_stations: footprint stations whose pre-2019 log covers the window; new_vectors: {station:
    re-measured (E, N), or None where a log date falls inside the widened mask} for stations with unmodelled
    log dates. Evaluable if the logs cover at least A1_EVAL_SITES of the deciding sites."""
    cov = _sites_with_stations(field, covered_stations) & set(field["deciding"])
    rem = empty_removal()
    rem["replace"] = dict(new_vectors)
    return len(cov) >= A1_EVAL_SITES, rem


def robust_sigma(diffs, min_dates=A2_SIGMA_MIN_DATES):
    """(sE, sN) = 1.4826 MAD of the (E, N) differences over at least `min_dates` dates, else None."""
    d = np.asarray([x for x in diffs if x is not None], float).reshape(-1, 2)
    if len(d) < min_dates:
        return None
    med = np.median(d, axis=0)
    s = off.MAD_SCALE * np.median(np.abs(d - med), axis=0)
    return float(s[0]), float(s[1])


def check_a2(field, partners):
    """A2. partners: {station at a deciding site: {"partner": (E, N), "sigma_diff": (sE, sN) or None}} for the
    nearest partner within A2_RADIUS_KM with an estimate. Station-specific stations are dropped."""
    rem = empty_removal()
    with_partner = set()
    for n, p in partners.items():
        v = field["st_vec"].get(n)
        if v is None or p.get("partner") is None or p.get("sigma_diff") is None:
            continue
        s = field["site_of"].get(n)
        if s not in field["deciding"]:
            continue
        with_partner.add(s)
        pv = p["partner"]
        diff = (v[0] - pv[0], v[1] - pv[1])
        nv = math.hypot(*v)
        proj = (pv[0] * v[0] + pv[1] * v[1]) / nv if nv > 0 else 0.0
        if z_safe(diff, p["sigma_diff"]) >= A2_DIFF_Z and proj < A2_PARTNER_SHARE_MAX * nv:
            rem["replace"][n] = None
    return len(with_partner) >= A2_EVAL_SITES, rem


def check_a3(field):
    """A3. Neighbours of a deciding site: non-deciding sites with an estimate within A3_RADIUS_KM. A deciding
    site with at least 2 neighbours and none supporting (projection >= 0.3 |offset| and z >= 2) is dropped."""
    sites, dec = field["sites"], field["deciding"]
    rem = empty_removal()
    evaluable_sites = 0
    for s in dec:
        v = sites[s]
        nv = math.hypot(*v)
        nb = [k for k in sites if k not in dec and
              km_between(field["site_lat"][s], field["site_lon"][s], field["site_lat"][k], field["site_lon"][k])
              <= A3_RADIUS_KM]
        if len(nb) < A3_MIN_NEIGHBOURS:
            continue
        evaluable_sites += 1
        support = False
        for k in nb:
            w = sites[k]
            proj = (w[0] * v[0] + w[1] * v[1]) / nv if nv > 0 else 0.0
            if proj >= A3_SUPPORT_SHARE * nv and z_safe(w, field["sigma"].get(k)) >= A3_SUPPORT_Z:
                support = True
                break
        if not support:
            rem["drop_sites"].add(s)
    return evaluable_sites >= A3_EVAL_SITES, rem


def check_a4(field):
    """A4. The median (E, N) of the non-deciding sites with an estimate (at least 10) is subtracted from every
    site."""
    rest = [v for s, v in field["sites"].items() if s not in field["deciding"]]
    rem = empty_removal()
    if len(rest) < A4_MIN_SITES:
        return False, rem
    rem["subtract"] = (float(np.median([v[0] for v in rest])), float(np.median([v[1] for v in rest])))
    return True, rem


def a5_statistic(t, y, mask, peak, steps=()):
    """BIC(step at the mask) - BIC(continuous rate change at `peak`, no step) of one component on the fit-window
    days `t` (outside the mask, within A5_REACH_D). Both models carry offset, rate, seasonal terms and the
    nuisance steps, so they have the same number of parameters and the difference is n ln(RSS_step/RSS_hinge).
    None if a side has fewer than A5_MIN_SIDE days or a design is not identified."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if (t < mask[0]).sum() < A5_MIN_SIDE or (t > mask[1]).sum() < A5_MIN_SIDE:
        return None
    nuis = off.nuisance_steps(t, mask, steps)
    X, names = off.design_matrix(t, mask, True, nuis)
    k = names.index("step")
    Xh = X.copy()
    Xh[:, k] = np.maximum(0.0, t - float(peak)) / off.YEAR_D
    rss = []
    for M in (X, Xh):
        if not off._identified(M):
            return None
        beta, *_ = np.linalg.lstsq(M, y, rcond=None)
        r = y - M @ beta
        rss.append(float(r @ r))
    if rss[1] <= 0 or rss[0] <= 0:
        return None
    return float(len(t) * math.log(rss[0] / rss[1]))


def a5_site_counts(stat, null_stats):
    """A deciding site counts if its statistic is >= A5_DBIC and above the 95th percentile of the same statistic
    at the site over the item's own T023 null dates (at least A5_NULL_MIN_VALID valid)."""
    if stat is None:
        return False
    ns = [x for x in null_stats if x is not None]
    if len(ns) < A5_NULL_MIN_VALID:
        return False
    return bool(stat >= A5_DBIC and stat > float(np.percentile(ns, A5_Q)))


def check_a5(site_stats):
    """site_stats: {deciding site: {"stat": float or None, "null": [float or None]}}. (evaluable, fired)."""
    evaluable = sum(1 for v in site_stats.values() if v.get("stat") is not None) >= A5_MIN_SITES
    count = sum(1 for v in site_stats.values() if a5_site_counts(v.get("stat"), v.get("null") or []))
    return evaluable, bool(evaluable and count >= A5_MIN_SITES)


def subset_key(checks):
    return "+".join(c for c in A_CHECKS if c in set(checks)) or "none"


def all_checks_table(field, removals, evaluable, a5, reproduced=True):
    """The all-checks table of one item.

    removals: {check: removal} for A1-A4; evaluable: {check: bool} for A1-A4; a5: (evaluable, fired). For every
    subset of A1-A4 the residual d3 and the number of sites with z >= 3 after the union of the evaluable checks'
    removals are stored (the A-combination and eligibility under any set of checks in use)."""
    tab = {"T": not reproduced, "checks": {}, "subsets": {}}
    for c in A_CHECKS:
        if not evaluable.get(c):
            tab["checks"][c] = {"evaluable": False, "fired": False, "resid": None}
            continue
        r, _ = apply_removal(field, removals[c])
        tab["checks"][c] = {"evaluable": True, "fired": explains(field, r), "resid": float(r)}
    for k in range(len(A_CHECKS) + 1):
        for sub in itertools.combinations(A_CHECKS, k):
            rem = union([removals[c] for c in sub if evaluable.get(c)])
            r, rest = apply_removal(field, rem)
            tab["subsets"][subset_key(sub)] = {"resid": float(r), "n_sig": n_sig_sites(field, rest),
                                               "explains": explains(field, r)}
    comb = tab["subsets"][subset_key(A_CHECKS)]
    any_ev = any(evaluable.get(c) for c in A_CHECKS)
    single = any(tab["checks"][c]["fired"] for c in A_CHECKS)
    # section 5: the combination fires where no single A check fires and the union explains
    tab["checks"]["A_comb"] = {"evaluable": any_ev, "fired": bool(any_ev and comb["explains"] and not single),
                               "resid": comb["resid"] if any_ev else None}
    tab["checks"]["A5"] = {"evaluable": bool(a5[0]), "fired": bool(a5[1]), "resid": None}
    tab["station_level_evaluable"] = {"A2": bool(evaluable.get("A2")), "A3": bool(evaluable.get("A3"))}
    return tab


# ---------------------------------------------------------------------------
# classes, check removal, gates, eligibility
# ---------------------------------------------------------------------------

def classify(tab, in_use=ALL_CHECKS):
    """The class of one item from its all-checks table and the checks in use (section 5 order)."""
    in_use = set(in_use)
    if tab.get("failed"):
        return tab["failed"]
    if tab["T"]:
        return "T"
    for c in A_CHECKS:
        if c in in_use and tab["checks"][c]["fired"]:
            return c
    if "A_comb" in in_use:
        sub = [c for c in A_CHECKS if c in in_use]
        if len(sub) >= 2 and any(tab["checks"][c]["evaluable"] for c in sub) and \
                tab["subsets"][subset_key(sub)]["explains"]:
            return "A_comb"
    if "A5" in in_use and tab["checks"]["A5"]["fired"]:
        return "A5"
    if not any(tab["station_level_evaluable"][c] for c in ("A2", "A3") if c in in_use):
        return "N"
    return "U"


def fire_share(tabs, check):
    """Share of the items where `check` is evaluable on which it fires (A1-A4, A_comb); None without any."""
    ev = [t for t in tabs if not t.get("failed") and not t["T"] and t["checks"][check]["evaluable"]]
    if not ev:
        return None
    return sum(1 for t in ev if t["checks"][check]["fired"]) / len(ev)


def a5_class_share(tabs):
    """Share of class A5 under the full class rule over items not in class T or N."""
    cls = [classify(t) for t in tabs if not t.get("failed")]
    ev = [c for c in cls if c not in ("T", "N")]
    if not ev:
        return None
    return sum(1 for c in ev if c == "A5") / len(ev)


def checks_in_use(subsets):
    """subsets: {"I_primary": [tables], "E_cs": [tables]}. A check whose fire share (A5: class share) exceeds
    REMOVAL_SHARE on either set is removed. Decided once on the full-check tables. Returns (in_use, shares)."""
    shares = {}
    removed = set()
    for name, tabs in subsets.items():
        for c in A_CLASSES:
            s = fire_share(tabs, c)
            shares["%s|%s" % (c, name)] = s
            if s is not None and s > REMOVAL_SHARE:
                removed.add(c)
        s = a5_class_share(tabs)
        shares["A5|%s" % name] = s
        if s is not None and s > REMOVAL_SHARE:
            removed.add("A5")
    return tuple(c for c in ALL_CHECKS if c not in removed), shares


def failed_class(set_name):
    """Class of a failed task (conservative side of each gate): a target N, a control or random date U, an
    injection or attributed episode mislabelled."""
    if set_name == "target":
        return "N"
    if set_name in ("C_a", "C_b", "C_c", "C_d", "R"):
        return "U"
    return "A_fail"


def class_counts(classes):
    out = {c: 0 for c in CLASS_ORDER + ("A_fail",)}
    for c in classes:
        out[c] = out.get(c, 0) + 1
    return out


def survival(classes):
    """(share, n, N share): U / (U + A1-A4 + A_comb) over items not T or N."""
    cnt = class_counts(classes)
    a = sum(cnt[c] for c in A_CLASSES)
    n = cnt["U"] + a
    total = len(classes)
    return (cnt["U"] / n if n else None), n, (cnt["N"] / total if total else None)


def mislabel(classes):
    """(share, n, N share): share in A1-A4, A_comb, A5 (and failed) over items not T or N."""
    cnt = class_counts(classes)
    n = len(classes) - cnt["T"] - cnt["N"]
    hit = sum(cnt[c] for c in MISLABEL_CLASSES) + cnt["A_fail"]
    total = len(classes)
    return (hit / n if n else None), n, (cnt["N"] / total if total else None)


def gate(share, n, min_n, limit, upper=True, n_share=None):
    """State of one gate: "pass", "fail", "too few" or "N share"."""
    if n_share is not None and n_share > N_SHARE_MAX:
        return "N share"
    if share is None or n < min_n:
        return "too few"
    ok = share <= limit if upper else share >= limit
    return "pass" if ok else "fail"


def gates(sets, in_use, p1, p2):
    """All gates from the recomputed classes.

    sets: {name: [class]} for C_a, C_b, C_c, C_d, R, I_primary, I_NL, E_cs; plus "C_d_A4": [bool A4 fired, over
    the C_d items where A4 is evaluable]. p1: {"C_b"|"C_c"|"R": [cell]}; p2: {"R"|"E_cs": [cell]} with cells
    "positive", "negative", "not evaluable"."""
    g = {}
    s, n, ns = survival(sets["C_b"])
    g["G1b"] = gate(s, n, G1_MIN, SURVIVAL_MAX, n_share=ns)
    s, n, ns = survival(sets["C_a"])
    g["G1a"] = gate(s, n, G1_MIN, SURVIVAL_MAX, n_share=ns) if n >= G1_MIN else "reported only"
    g["G1c"] = "reported only"
    if "A4" in in_use:
        fired = sets["C_d_A4"]
        g["G1d"] = gate(sum(fired) / len(fired) if fired else None, len(fired), G1D_MIN, G1D_MIN_SHARE, upper=False)
    else:
        g["G1d"] = "A4 not in use"
    s, n, ns = survival(sets["R"])
    g["G2"] = gate(s, n, G2_MIN, SURVIVAL_MAX, n_share=ns)
    s, n, ns = mislabel(sets["I_primary"])
    a = gate(s, n, G3_PRIMARY_MIN, MISLABEL_MAX, n_share=ns)
    s, n, ns = mislabel(sets["I_NL"])
    b = gate(s, n, G3_NL_MIN, MISLABEL_MAX, n_share=ns)
    g["G3_I_primary"], g["G3_I_NL"] = a, b
    g["G3"] = "pass" if a == "pass" and b == "pass" else "fail"
    s, n, ns = mislabel(sets["E_cs"])
    g["G4"] = gate(s, n, G4_MIN, MISLABEL_MAX, n_share=ns)
    p1_states = {}
    for name in ("C_b", "C_c", "R"):
        cells = [c for c in p1.get(name, []) if c in ("positive", "negative")]
        share = sum(1 for c in cells if c == "positive") / len(cells) if cells else None
        p1_states[name] = gate(share, len(cells), G5_P1_MIN, G5_P1_MAX)
    g["G5_P1"] = p1_states
    g["P1_usable"] = all(v == "pass" for v in p1_states.values())
    r_cells = [c for c in p2.get("R", []) if c in ("positive", "negative")]
    e_cells = [c for c in p2.get("E_cs", []) if c in ("positive", "negative")]
    g["G5_P2_R"] = gate(sum(1 for c in r_cells if c == "positive") / len(r_cells) if r_cells else None,
                        len(r_cells), G5_P2_R_MIN, G5_P2_CHANCE_MAX)
    g["G5_P2_E_cs"] = gate(sum(1 for c in e_cells if c == "positive") / len(e_cells) if e_cells else None,
                           len(e_cells), G5_P2_E_MIN, G5_P2_TP_MIN, upper=False)
    g["P2_usable"] = g["G5_P2_R"] == "pass" and g["G5_P2_E_cs"] == "pass"
    return g


def terminal_cell(p1_cell, p2_cell, p1_usable, p2_usable):
    """One of the 16 cells: P1 and P2 each positive, negative, not evaluable or not usable."""
    a = "not usable" if not p1_usable else p1_cell
    b = "not usable" if not p2_usable else p2_cell
    return "P1 %s / P2 %s" % (a, b)


def run_informative(g):
    """False if G1d fails or has too few items (the A4 code is faulty: the run is not informative)."""
    return g.get("G1d") in ("pass", "A4 not in use")


def reading(cls, g):
    """The reading of a target's class under the gates (section 7).

    "run not informative" if G1d does not pass; a U item "not informative" unless G1b and G2 pass and G1a passes
    where C_a reaches its minimum; an A class (A1-A4, A-combination, A5) "weak, not informative" unless G3 and G4
    pass; T "not reproduced"; N "not evaluable"; else "informative"."""
    if not run_informative(g):
        return "run not informative"
    if cls == "T":
        return "not reproduced"
    if cls == "N":
        return "not evaluable"
    if cls == "U":
        ok = g.get("G1b") == "pass" and g.get("G2") == "pass" and g.get("G1a") in ("pass", "reported only")
        return "informative" if ok else "not informative"
    if cls in MISLABEL_CLASSES:
        return "informative" if g.get("G3") == "pass" and g.get("G4") == "pass" else "weak, not informative"
    return "not evaluable"


def eligible(cls, g, p1_cell, p2_cell, tab, in_use, d3_ref):
    """Eligibility for a follow-up registration (section 5); d3_ref = max(X/2, q95)."""
    if cls != "U" or reading(cls, g) != "informative":
        return False
    if not all(g.get(k) == "pass" for k in ("G1b", "G2", "G3", "G4")):
        return False
    if not (g.get("P1_usable") and p1_cell == "positive" and g.get("P2_usable") and p2_cell == "positive"):
        return False
    after = tab["subsets"][subset_key([c for c in A_CHECKS if c in set(in_use)])]
    return bool(after["n_sig"] >= ELIG_SIG_SITES and after["resid"] >= d3_ref)


# ---------------------------------------------------------------------------
# P1 source model
# ---------------------------------------------------------------------------

def local_km(lat0, lon0, lat, lon):
    """Equirectangular local (east, north) in km around (lat0, lon0); adequate within a few hundred km."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    dlon = (lon - lon0 + 180.0) % 360.0 - 180.0
    e = np.radians(dlon) * 6371.0 * math.cos(math.radians(lat0))
    n = np.radians(lat - lat0) * 6371.0
    return e, n


def _okada_unit(e_km, n_km, x0, y0, depth, strike, dip, length, width):
    """Horizontal displacement (m, 2) per metre of strike slip and of dip slip of a rectangular fault centred at
    (x0, y0) km, centroid depth `depth` km; None if the geometry reaches the surface."""
    from faultline.sources import RectangularFault
    width = min(width, 0.999 * 2.0 * depth / max(math.sin(math.radians(dip)), 1e-6))
    out = []
    for rake in (0.0, 90.0):
        try:
            f = RectangularFault(lat=0.0, lon=0.0, depth=depth * 1e3, strike=strike, dip=dip, rake=rake,
                                 length=length * 1e3, width=width * 1e3, slip=1.0)
        except ValueError:
            return None
        ue, un, _ = f.enu_local((e_km - x0) * 1e3, (n_km - y0) * 1e3)
        out.append(np.column_stack([ue, un]))
    return out


def _mogi_unit(e_km, n_km, x0, y0, depth):
    de, dn = (e_km - x0) * 1e3, (n_km - y0) * 1e3
    r3 = (de ** 2 + dn ** 2 + (depth * 1e3) ** 2) ** 1.5
    c = (1.0 - 0.25) / math.pi * 1e9            # per 1 km^3 of volume change
    return [np.column_stack([c * de / r3, c * dn / r3])]


def _linear_fit(units, obs, sig):
    """Weighted linear fit of obs (m, 2) mm by the unit fields; returns (prediction mm, chi2)."""
    w = 1.0 / sig
    A = np.column_stack([(u * w).ravel() for u in units])
    b = (obs * w).ravel()
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    pred = sum(c * u for c, u in zip(coef, units))
    r = (obs - pred) * w
    return pred, float((r ** 2).sum())


def p1_test(e_km, n_km, obs, sig, deciding_idx, rng, starts=P1_STARTS, max_nfev=P1_MAX_NFEV):
    """P1 on one field. e_km, n_km (m,), obs (m, 2) mm, sig (m, 2) mm, deciding_idx: indices of the 3 deciding
    sites. Returns dict(cell, bic, best, chi2_red, support)."""
    from scipy.optimize import least_squares
    m = len(obs)
    if m < P1_MIN_SITES:
        return {"cell": "not evaluable", "n_sites": m}
    obs, sig = np.asarray(obs, float), np.asarray(sig, float)
    if not (np.isfinite(sig).all() and (sig > 0).all()):
        return {"cell": "not evaluable", "n_sites": m, "reason": "sigma missing or zero"}
    nobs = 2 * m
    ln = math.log(nobs)
    bic = {}
    chi0 = float(((obs / sig) ** 2).sum())
    bic["M0"] = chi0
    keep = np.ones(m, bool)
    keep[list(deciding_idx)] = False
    bic["M1"] = float(((obs[keep] / sig[keep]) ** 2).sum()) + 6 * ln
    w = 1.0 / sig ** 2
    mean = (obs * w).sum(0) / w.sum(0)
    bic["M2"] = float((((obs - mean) / sig) ** 2).sum()) + 2 * ln
    ext = float(max(np.ptp(e_km), np.ptp(n_km))) + 100.0
    ce, cn = float(np.mean(e_km)), float(np.mean(n_km))
    best = {}

    def run(kind, lo, hi, unit_fn, k):
        top = None

        def res(p):
            u = unit_fn(e_km, n_km, *p)
            if u is None:
                return np.full(nobs, 1e3)
            pred, _ = _linear_fit(u, obs, sig)
            return ((obs - pred) / sig).ravel()

        for _ in range(starts):
            p0 = rng.uniform(lo, hi)
            try:
                r = least_squares(res, p0, bounds=(lo, hi), max_nfev=max_nfev)
            except (ValueError, FloatingPointError):
                continue
            chi = float((r.fun ** 2).sum())
            if np.isfinite(chi) and (top is None or chi < top[0]):
                top = (chi, r.x)
        if top is None:
            return
        u = unit_fn(e_km, n_km, *top[1])
        if u is None:
            return
        pred, chi = _linear_fit(u, obs, sig)
        best[kind] = {"bic": chi + k * ln, "chi2": chi, "k": k, "pred": pred, "params": [float(x) for x in top[1]]}

    run("okada", np.array([ce - ext, cn - ext, P1_DEPTH_KM[0], 0.0, 5.0, 1.0, 1.0]),
        np.array([ce + ext, cn + ext, P1_DEPTH_KM[1], 360.0, 90.0, 500.0, 200.0]), _okada_unit, 9)
    run("mogi", np.array([ce - ext, cn - ext, P1_DEPTH_KM[0]]), np.array([ce + ext, cn + ext, P1_DEPTH_KM[1]]),
        _mogi_unit, 4)
    out = {"bic": {k: float(v) for k, v in bic.items()}, "n_sites": m}
    if not best:
        out["cell"] = "negative"
        return out
    kind = min(best, key=lambda k: best[k]["bic"])
    b = best[kind]
    out["best"] = kind
    out["bic"].update({k: float(v["bic"]) for k, v in best.items()})
    out["chi2_red"] = b["chi2"] / max(1, nobs - b["k"])
    pred = b["pred"]
    sup = 0
    for i in np.flatnonzero(keep):
        p = pred[i]
        if z_safe(p, tuple(sig[i])) < P1_SUPPORT_Z:
            continue
        npd = math.hypot(*p)
        if npd > 0 and (obs[i] @ p) / npd >= P1_SUPPORT_SHARE * npd:
            sup += 1
    out["support"] = sup
    ok = (b["bic"] <= min(bic.values()) - P1_DBIC and out["chi2_red"] <= P1_CHI2_MAX and sup >= P1_SUPPORT_SITES)
    out["cell"] = "positive" if ok else "negative"
    return out


# ---------------------------------------------------------------------------
# P2 second solution
# ---------------------------------------------------------------------------

def p2_compare(ngl, second):
    """'agree', 'disagree' or 'neither' for one station's NGL and second-solution offsets (E, N)."""
    n = math.hypot(*ngl)
    if n <= 0:
        return "neither"
    proj = (second[0] * ngl[0] + second[1] * ngl[1]) / n
    if proj >= P2_AGREE_SHARE * n and off.angle_deg(ngl, second) <= P2_AGREE_DEG:
        return "agree"
    if proj < P2_DISAGREE_SHARE * n:
        return "disagree"
    return "neither"


def p2_cell(site_results):
    """site_results: {deciding site: 'agree'|'disagree'|'neither'} for the covered deciding sites."""
    if len(site_results) < P2_MIN_SITES:
        return "not evaluable"
    v = list(site_results.values())
    if v.count("agree") >= P2_MIN_SITES and v.count("disagree") == 0:
        return "positive"
    return "negative"
