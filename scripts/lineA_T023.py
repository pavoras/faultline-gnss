"""T023: registered follow-up of the T021 census above the measured detection limit.

Pre-registration: prereg/T023_census_followup.md (inputs bound in prereg/T023_inputs.json).

Commands
  count      selection steps 1 to 4 on the census; prints three integers only (count after step 3, amplitude
             not measurable, count after step 4) and writes the split by stratum to a file
  run        everything, gated on the registration: calibration (the full chain on the T022 thrust and
             strike-slip injections and contamination controls of S2 to S4: mislabel shares, gates, artefact
             share), accepted exposure per population tile (T022 draw functions, seeded), battery and
             outcomes of the selected episodes, statements (efficiency, rates, secondaries, the list)
  smoke      the chain on a few episodes of one development tile and two injections, output under
             D:/Faultline/tmp/T023_smoke; keeps and prints the timing and error counts only
  inputs     writes prereg/T023_inputs.json (needs the pre-registration file)

Locked data: every series is read through `lock.load_station_prelock` before 2019-01-01; the station table,
the steps file, ComCat and the known lists inside `lg.lock_cutoff()`; GCMT with the lock limit; loading
predictions read up to the limit; the GVP lists only as the derived pre-2019 files. The Line B hold-out list
is never opened.
"""
import argparse
import collections
import csv
import datetime as dt
import faulthandler
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)
from faultline import io_ngl  # noqa: E402
from faultline import lineb_look as lk  # noqa: E402
from faultline import lock  # noqa: E402
from faultline import network_stage as ns  # noqa: E402
from faultline import offsets as off  # noqa: E402
from faultline import tier2 as t2  # noqa: E402
import lineA_global as lg  # noqa: E402
import lineA_stageB as sb  # noqa: E402
import lineA_T020 as t20  # noqa: E402
import lineA_T022 as T22  # noqa: E402
import lineA_tier2 as runner  # noqa: E402

# ---------------------------------------------------------------------------
# settings (pre-registration T023, section 12)
# ---------------------------------------------------------------------------

PREREG_MD = "prereg/T023_census_followup.md"
AMEND_MD = "prereg/T023_amendment1.md"
PREREG_INPUTS = "prereg/T023_inputs.json"
CODE_FILES = ("scripts/lineA_T023.py", "src/faultline/offsets.py")
RESULTS_T021 = T22.RESULTS_T021
T022_ROOT = T22.RUN_ROOT
T022_FIT = os.path.join(T022_ROOT, "T022_fit.json")
RUN_ROOT = os.path.join("D:" + os.sep, "Faultline", "runs", "T023")
# the registered dry count (section 3 of the pre-registration) and the run configuration
DRY_COUNT = os.path.join(RUN_ROOT, "count_r6", "count_by_stratum.json")
RUN_CONFIG = os.path.join(REPO, "experiments", "T023", "config.json")
TMP_ROOT = os.path.join("D:" + os.sep, "Faultline", "tmp", "T023_smoke")
GVP_DIR = os.path.join("D:" + os.sep, "Faultline", "raw", "gvp")
GVP_VOLCANOES = os.path.join(GVP_DIR, "volcanoes_pre2019.csv")
GVP_ERUPTIONS = os.path.join(GVP_DIR, "eruptions_pre2019.csv")
GVP_MANIFEST = os.path.join(GVP_DIR, "manifest.json")
NGL_MANIFEST = os.path.join("D:" + os.sep, "Faultline", "raw", "ngl", "manifest.csv")

CUTOFF = lock.LOCK_MJD
STRATA = ("S2", "S3", "S4")
PRIMARY_DURATIONS = (3, 7)
SECONDARY_DURATIONS = (3, 7, 14)
X_MM = off.X_PRIMARY_MM
X2_MM = off.X_SECONDARY_MM
GEOMETRIES = ("thrust", "strike_slip")
EXCLUDED_TILE = "b22_009"                 # T022 run-check gap: secondary without it

RING_KM = (1500.0, 3000.0)
RING_MIN = 20
RING_FALLBACK = 200
RING_MAX = 50                             # stations fitted per date (seeded subsample; see the notes)
SHIFT_MAX_YEARS = 30
VOLCANO_KM = 30.0
VOLCANIC_CHECK = True                     # with False: "untestable (volcanic list unavailable)"
EXPOSURE_DRAWS = 2000
EXPOSURE_MIN_PER_YEAR = 20
BOOT = 1000
COVARIATE_FLAG = 0.05
ARTEFACT_GATE = 0.2
ARTEFACT_MIN = 5
WORKERS = 4
CACHE_STATIONS = 700
SELECTION_FIELDS = frozenset({"n_streams", "lags_by_tile", "owner", "peak"})


def seed_rng(purpose, *key):
    """np.random.default_rng seeded with the first 16 hex digits of sha256("T023|purpose|key...")."""
    return sb._rng("T023", purpose, *key)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    raise TypeError(type(x))


def mjd_of(y, m=1, d=1):
    return lock.date_to_mjd(dt.date(int(y), int(m), int(d))) if hasattr(lock, "date_to_mjd") else \
        t2.date_to_mjd(dt.date(int(y), int(m), int(d)))


def year_of(mjd):
    return t2.mjd_to_date(int(mjd)).year


# ---------------------------------------------------------------------------
# inputs read inside the lock
# ---------------------------------------------------------------------------

def load_stations(quality=None):
    """The station table (spans up to the lock), read inside `lg.lock_cutoff()`."""
    return T22.load_stations(quality)


def load_refs():
    """Steps (codes 1 and 2), ComCat M >= 5, known lists and station spans, all read inside the lock limit."""
    with lg.lock_cutoff():
        if t2.CUTOFF_MJD != CUTOFF:
            raise lk.GateError("the limit in force is not the lock")
        return lg.Refs.load(CUTOFF)


def load_gcmt():
    return lg.read_gcmt_centroids(lg.GCMT_NDK, CUTOFF)


def read_gvp(volcanoes=GVP_VOLCANOES, eruptions=GVP_ERUPTIONS, cutoff=CUTOFF):
    """Volcano positions and eruption start days from the derived pre-2019 files only. A missing month or day
    takes the earliest value; eruptions starting on or after the limit are skipped (none should exist)."""
    for p in (volcanoes, eruptions):
        if os.path.basename(p).lower().startswith("smithsonian"):
            raise lk.GateError("the raw GVP downloads are never read")
    vol = {}
    with open(volcanoes, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                vol[str(r["Volcano_Number"]).strip()] = (float(r["Latitude"]), float(r["Longitude"]))
            except (KeyError, ValueError):
                continue
    starts = collections.defaultdict(list)
    with open(eruptions, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                y = int(float(r["StartDateYear"]))
            except (KeyError, ValueError):
                continue
            if y < 1 or y >= 2019:
                continue
            m = int(float(r.get("StartDateMonth") or 0) or 0) or 1
            d = int(float(r.get("StartDateDay") or 0) or 0) or 1
            try:
                t = t2.date_to_mjd(dt.date(y, max(1, min(12, m)), max(1, min(28 if m == 2 else 30, d))))
            except ValueError:
                t = t2.date_to_mjd(dt.date(y, 1, 1))
            if t >= cutoff:
                continue
            starts[str(r["Volcano_Number"]).strip()].append(int(t))
    num = sorted(vol)
    return {"number": num, "lat": np.array([vol[n][0] for n in num]), "lon": np.array([vol[n][1] for n in num]),
            "starts": {n: np.array(sorted(starts.get(n, [])), dtype=np.int64) for n in num}}


# ---------------------------------------------------------------------------
# population, windows, selection steps 1 to 3
# ---------------------------------------------------------------------------

def population(design):
    """{tile: stratum} of the T022 population tiles of S2 to S4 (measurable, not development)."""
    return {t: v["stratum"] for t, v in sorted(design["tile_classes"].items())
            if v.get("class") == "population" and v.get("stratum") in STRATA}


def development_tiles(design):
    return sorted(t for t, v in design["tile_classes"].items() if v.get("class") == "development")


def episode_windows(tiles, tab, st, duration=7, cutoff=CUTOFF):
    """{tile: (start, end)}: from the earliest onset-window start of the tile's eligible core stations to the
    tile's last day (last day of data of its core stations, before the limit)."""
    out = {}
    for tid in tiles:
        core = tab[tid]["core"]
        cand = sb.centre_candidates(st, core)
        if not len(cand):
            out[tid] = None
            continue
        lo, _ = sb.onset_window(st.first[cand], st.end[cand], duration, cutoff)
        inside = np.flatnonzero(lg.in_box(st.lat, st.lon, core))
        last = min(int(st.end[inside].max()) - 1, cutoff - 1)
        out[tid] = (int(lo.min()), int(last))
    return out


class FieldGuard(dict):
    """A read-only view of an episode that records the fields read (the selection may read only those of
    SELECTION_FIELDS)."""

    def __init__(self, d, seen):
        super().__init__(d)
        self._seen = seen

    def __getitem__(self, k):
        self._seen.add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self._seen.add(k)
        return super().get(k, default)

    def values(self):
        raise lk.GateError("the selection may not read every field")

    def items(self):
        raise lk.GateError("the selection may not read every field")


def select_steps_1_3(catalogue, pop, windows, seen=None):
    """Indices of the catalogue episodes that pass steps 1 to 3 (high support; owner among the population
    tiles; peak inside the owner's episode window). Only SELECTION_FIELDS are read."""
    seen = set() if seen is None else seen
    out = []
    for i, d in enumerate(catalogue):
        g = FieldGuard(d, seen)
        if not lg.high_support(g):
            continue
        owner = g["owner"]
        if owner not in pop or windows.get(owner) is None:
            continue
        a, b = windows[owner]
        if a <= g["peak"] <= b:
            out.append(i)
    if not seen <= SELECTION_FIELDS:
        raise lk.GateError("the selection read fields outside steps 1 to 3: %s" % sorted(seen - SELECTION_FIELDS))
    return out


def printed_ten(catalogue):
    """Indices of the ten episodes printed in the T021 summary (high support, unexplained, catalogue order)."""
    return [i for i, d in enumerate(catalogue) if lg.high_support(d) and d.get("cause_v2") == "unexplained"][:10]


# ---------------------------------------------------------------------------
# station data (read through the lock), cached per process
# ---------------------------------------------------------------------------

class Series:
    __slots__ = ("mjd", "en", "valid", "load", "lat", "lon")


_CACHE = collections.OrderedDict()


def _base_series(name, daily_dir=lock.DEFAULT_DAILY_DIR):
    if name in _CACHE:
        _CACHE.move_to_end(name)
        return _CACHE[name]
    try:
        arrays, meta = lock.load_station_prelock(name, end=CUTOFF, daily_dir=daily_dir)
    except (FileNotFoundError, KeyError, OSError):
        arrays = None
    if arrays is None or not len(arrays["mjd"]):
        s = None
    else:
        s = Series()
        s.mjd = np.asarray(arrays["mjd"], dtype=np.int64)
        e, n = np.asarray(arrays["east"], float), np.asarray(arrays["north"], float)
        s.en = np.column_stack([e, n]) * 1e3
        bad = np.asarray(arrays.get("bad_sigma", np.zeros(len(s.mjd), bool)), bool)
        s.valid = np.isfinite(e) & np.isfinite(n) & ~bad
        s.lat, s.lon = float(meta["lat"]), float(meta["lon"])
        # the loading files of stations named like Windows devices (COM1, ...) are stored as "_com1"; the plain
        # name would open the serial device and block for ever
        pred = sb.loading_prediction(io_ngl.safe_file_name(name), s.mjd, CUTOFF)
        s.load = pred[:, :2] * 1e3 if np.isfinite(pred[:, 0]).any() else None
    _CACHE[name] = s
    while len(_CACHE) > CACHE_STATIONS:
        _CACHE.popitem(last=False)
    return s


class Data:
    """Series of stations, with an optional overlay of injections (signals added, metres -> mm)."""

    def __init__(self, st, refs, injections=None, daily_dir=lock.DEFAULT_DAILY_DIR):
        self.st, self.refs, self.injections, self.daily_dir = st, refs, injections, daily_dir
        self._over = {}

    def series(self, name):
        base = _base_series(name, self.daily_dir)
        if base is None or not self.injections:
            return base
        if name not in self._over:
            sig = np.zeros((len(base.mjd), 3))
            for inj in self.injections:
                sig += sb.station_signal(inj, name, base.lat, base.lon, base.mjd)
            s = Series()
            s.mjd, s.valid, s.load, s.lat, s.lon = base.mjd, base.valid, base.load, base.lat, base.lon
            s.en = base.en + sig[:, :2] * 1e3
            self._over[name] = s
        return self._over[name]

    def steps(self, name, code=None):
        a = self.refs.steps1.get(name, np.zeros(0)) if code in (None, 1) else np.zeros(0)
        b = self.refs.steps2.get(name, np.zeros(0)) if code in (None, 2) else np.zeros(0)
        return np.concatenate([np.asarray(a, float), np.asarray(b, float)])


# ---------------------------------------------------------------------------
# the estimator at one mask (footprint + frame), the null, the shifts
# ---------------------------------------------------------------------------

def site_map(data, stations, site_lat, site_lon):
    """{station: site index} by the nearest footprint site position."""
    out = {}
    la, lo = np.asarray(site_lat, float), np.asarray(site_lon, float)
    for n in stations:
        s = data.series(n)
        if s is None:
            continue
        out[n] = int(np.argmin(ns.great_circle_km(s.lat, s.lon, la, lo)))
    return out


def fit_stations(data, names, mask, matched=None):
    fits = {}
    for n in names:
        s = data.series(n)
        m = None if matched is None else matched.get(n)
        if s is None or (matched is not None and m is None):
            fits[n] = None
            continue
        fits[n] = off.station_offset(s.mjd, s.en, s.valid, mask, CUTOFF, data.steps(n),
                                     seasonal=None if m is None else m["seasonal"],
                                     pattern=None if m is None else m["pattern"], load_mm=s.load)
    return fits


class Ring:
    """Frame-correction stations of an episode: the stations 1500 to 3000 km from the centroid, else the 200
    nearest beyond 1500 km, each in a seeded order."""

    def __init__(self, st, clat, clon, key):
        d = ns.great_circle_km(clat, clon, st.lat, st.lon)
        ring = np.flatnonzero((d >= RING_KM[0]) & (d <= RING_KM[1]))
        beyond = np.flatnonzero(d > RING_KM[0])
        fb = beyond[np.argsort(d[beyond], kind="stable")[:RING_FALLBACK]]
        self.st = st
        self.pools = [ring[seed_rng("ring", *key).permutation(len(ring))],
                      fb[seed_rng("ring_fallback", *key).permutation(len(fb))]]

    def vector(self, data, mask):
        """(median (E, N) step in mm, note) of the ring at this mask."""
        need0, need1 = mask[0] - off.MIN_SIDE, mask[1] + off.MIN_SIDE
        for k, pool in enumerate(self.pools):
            names = [str(self.st.names[i]) for i in pool if self.st.first[i] <= need0 and self.st.end[i] > need1]
            vals = []
            for n in names:
                if len(vals) >= RING_MAX:
                    break
                f = fit_stations(data, [n], mask)[n]
                v = off.corrected(f)
                if v is not None:
                    vals.append(v)
            if len(vals) >= RING_MIN:
                return (float(np.median([v[0] for v in vals])), float(np.median([v[1] for v in vals]))), \
                    ("ring" if k == 0 else "fallback")
        return (0.0, 0.0), "none"


def vectors_at(data, ep, mask, ring, matched=None):
    """Station fits, frame-corrected station vectors and site vectors at one mask."""
    fits = fit_stations(data, ep["stations"], mask, matched)
    frame, note = ring.vector(data, mask)
    st_vec = {}
    for n, f in fits.items():
        v = off.corrected(f)
        st_vec[n] = None if v is None else (v[0] - frame[0], v[1] - frame[1])
    sites = off.site_vectors(st_vec, ep["site_of"])
    return fits, st_vec, sites, {"frame": frame, "frame_note": note,
                                 "no_loading": sorted(n for n, f in fits.items() if f is not None and f["load"] is None)}


def vectors_many(data, ep, masks, ring, matched=None):
    """`vectors_at` for many masks, with each station's series read once (stations in the outer loop, so an
    episode with more stations than the series cache does not reload every station at every mask)."""
    per = [{} for _ in masks]
    for n in ep["stations"]:
        s = data.series(n)
        m = None if matched is None else matched.get(n)
        steps = None if s is None or (matched is not None and m is None) else data.steps(n)
        for j, mk in enumerate(masks):
            if steps is None:
                per[j][n] = None
                continue
            per[j][n] = off.station_offset(s.mjd, s.en, s.valid, mk, CUTOFF, steps,
                                           seasonal=None if m is None else m["seasonal"],
                                           pattern=None if m is None else m["pattern"], load_mm=s.load)
    out = []
    for mk, fits in zip(masks, per):
        frame, note = ring.vector(data, mk)
        st_vec = {}
        for n, f in fits.items():
            v = off.corrected(f)
            st_vec[n] = None if v is None else (v[0] - frame[0], v[1] - frame[1])
        sites = off.site_vectors(st_vec, ep["site_of"])
        out.append((fits, st_vec, sites, {"frame": frame, "frame_note": note,
                                          "no_loading": sorted(k for k, f in fits.items()
                                                               if f is not None and f["load"] is None)}))
    return out


def episode_mask(data, ep):
    steps = np.concatenate([data.steps(n) for n in ep["stations"]] or [np.zeros(0)])
    return off.episode_mask(ep["lo"], ep["hi"], steps)


def prepare(data, d, key):
    """Episode context from a census (or injection) episode record."""
    ep = {"lo": float(d["lo"]), "hi": float(d["hi"]), "first": float(d["first"]), "last": float(d["last"]),
          "peak": d.get("peak"), "stations": list(d["stations"]), "site_lat": list(d["lat"]),
          "site_lon": list(d["lon"]), "centroid": list(d["centroid"]), "owner": d.get("owner"),
          "record": d.get("record"), "key": key}
    ep["site_of"] = site_map(data, ep["stations"], ep["site_lat"], ep["site_lon"])
    return ep


def measure(data, d, key, x_mm=X_MM, null_dates=off.NULL_DATES):
    """Step 4 for one episode: the estimate, the null, the selection. Returns a dict (no file access other than
    the series)."""
    ep = prepare(data, d, key)
    mask = episode_mask(data, ep)
    ring = Ring(data.st, ep["centroid"][0], ep["centroid"][1], key)
    fits, st_vec, sites, notes = vectors_at(data, ep, mask, ring)
    d3, deciding = off.d3_of(sites)
    out = {"key": list(key), "mask": list(mask), "d3_hat": d3, "deciding": deciding, "n_sites": len(sites),
           "notes": notes, "measurable": False, "selected": False, "reason": None}
    ctx = {"ep": ep, "mask": mask, "ring": ring, "fits": fits, "st_vec": st_vec, "sites": sites}
    if d3 is None:
        out["reason"] = "fewer than 3 sites with an estimate"
        return out, ctx
    win = lg.footprint_window(d, data.refs.spans)
    usable = off.usable_null_starts(win, ep["lo"], mask, CUTOFF)
    out["usable_days"] = off.window_days(usable)
    if out["usable_days"] < off.NULL_MIN_USABLE_D:
        out["reason"] = "usable null window shorter than 365 d"
        return out, ctx
    starts = off.draw_days(usable, seed_rng("null", *key), null_dates)
    matched = {n: f for n, f in fits.items() if f is not None}
    null_sites, null_masks = [], []
    pre = ep["lo"] - mask[0]
    for s in starts:
        m0 = int(round(s - pre))
        null_masks.append((m0, m0 + (mask[1] - mask[0])))
    null_sites = [v[2] for v in vectors_many(data, ep, null_masks, ring, matched)]
    summ = off.null_summary(null_sites, sites)
    out["null"] = {k: v for k, v in summ.items() if k != "sigma"}
    out["sigma"] = {str(k): v for k, v in summ["sigma"].items()}
    ctx.update(null_sites=null_sites, null_masks=null_masks, summary=summ, matched=matched)
    if not summ["measurable"]:
        out["reason"] = "null: fewer than 50 valid paired dates"
        return out, ctx
    out["measurable"] = True
    out["threshold"] = off.removal_threshold(x_mm, summ)
    out["selected"] = off.is_selected(d3, x_mm, summ)
    out["sites"] = {str(k): v for k, v in sites.items()}
    return out, ctx


# ---------------------------------------------------------------------------
# the battery (section 4)
# ---------------------------------------------------------------------------

def _sites_without(ctx, drop_stations=(), drop_sites=()):
    st_vec = {n: v for n, v in ctx["st_vec"].items() if n not in set(drop_stations)}
    sites = off.site_vectors(st_vec, ctx["ep"]["site_of"])
    return {s: v for s, v in sites.items() if s not in set(drop_sites)}


def _site_dist(ep, site, lat, lon):
    return float(ns.great_circle_km(ep["site_lat"][site], ep["site_lon"][site], lat, lon))


def quake_events(refs, lo, hi, min_mag=5.0):
    q = refs.quakes
    k = np.flatnonzero((q["mjd"] >= lo) & (q["mjd"] <= hi) & (q["mag"] >= min_mag))
    return [{"mjd": float(q["mjd"][i]), "lat": float(q["lat"][i]), "lon": float(q["lon"][i]),
             "mag": float(q["mag"][i])} for i in k]


def okada_sites(g, plane, ep, sites):
    f = lg.control_fault(g, g[plane])
    s = sorted(sites)
    u = np.atleast_2d(f.displacement_at(np.array([ep["site_lat"][i] for i in s]),
                                        np.array([ep["site_lon"][i] for i in s]), max_distance_m=None)) * 1e3
    return {i: (float(u[k, 0]), float(u[k, 1])) for k, i in enumerate(s)}


def strong_prediction(ep, sites, events, gcmt):
    """Okada prediction (mm) of the co-seismic events at the sites, or None if any event lacks a GCMT match or
    a computable prediction. Per event, the nodal plane with the smaller residual d3 (given the earlier
    events) is used."""
    if not events:
        return None
    matches = lg.match_gcmt(events, gcmt)
    if any(g is None for g in matches):
        return None
    total = {s: (0.0, 0.0) for s in sites}
    for g in matches:
        best = None
        for plane in ("plane1", "plane2"):
            try:
                p = okada_sites(g, plane, ep, sites)
            except (ValueError, ZeroDivisionError, FloatingPointError):
                continue
            if not all(np.isfinite(v).all() for v in p.values()):
                continue
            cand = {s: (total[s][0] + p[s][0], total[s][1] + p[s][1]) for s in sites}
            r, _ = off.residual_d3(sites, subtract=cand)
            if best is None or r < best[0]:
                best = (r, cand)
        if best is None:
            return None
        total = best[1]
    return total


def battery(data, ctx, out, gcmt, gvp, x_mm=X_MM, volcanic=VOLCANIC_CHECK):
    """The checks of section 4 for one measured episode; returns the inputs of `off.decide_outcome` and the
    per-check details."""
    ep, mask, sites = ctx["ep"], ctx["mask"], ctx["sites"]
    refs = data.refs
    d3 = out["d3_hat"]
    deciding = out["deciding"]
    thr = out["threshold"]
    r = {"threshold": thr}
    det = {}
    # 1 known lists
    vol, other, ids = lg.known_strict(ep["lo"], ep["hi"], ep["centroid"][0], ep["centroid"][1], refs.known)
    r["known"] = bool(vol or other)
    det["known_ids"] = ids
    # 2 co-seismic
    ev = quake_events(refs, mask[0], mask[1])
    # strong rule: events within r(M) of any footprint site (with or without an estimate)
    near_fp = [e for e in ev if any(_site_dist(ep, s, e["lat"], e["lon"]) <= lg.quake_radius_km(e["mag"])
                                    for s in range(len(ep["site_lat"])))]
    pred = strong_prediction(ep, sites, near_fp, gcmt) if near_fp else None
    det["coseismic_events"] = len(near_fp)
    det["strong_rule"] = pred is not None
    if pred is not None:
        res, _ = off.residual_d3(sites, subtract=pred)
        r["quake_strong"] = off.explains(res, d3, x_mm)
    near_dec = [e for e in ev if any(_site_dist(ep, s, e["lat"], e["lon"]) <= lg.quake_radius_km(e["mag"])
                                     for s in deciding)]
    drop_q = {s for e in near_dec for s in sites if _site_dist(ep, s, e["lat"], e["lon"]) <= lg.quake_radius_km(e["mag"])}
    code2 = [n for n in ep["stations"] if np.any((data.steps(n, 2) >= mask[0]) & (data.steps(n, 2) <= mask[1]))]
    code1 = [n for n in ep["stations"] if np.any((data.steps(n, 1) >= mask[0]) & (data.steps(n, 1) <= mask[1]))]
    det["code1_stations"], det["code2_stations"] = len(code1), len(code2)

    def resid(drop_st=(), drop_si=(), strong=True):
        s = _sites_without(ctx, drop_st, drop_si)
        sub = {k: v for k, v in (pred or {}).items()} if strong and pred is not None else None
        return off.residual_d3(s, subtract=sub)

    def explains_alone_or_with_strong(drop_st, drop_si):
        """A weak check explains alone or together with the strong removals (the co-seismic prediction)."""
        alone, _ = resid(drop_st, drop_si, False)
        if off.explains(alone, d3, x_mm):
            return True
        if pred is None:
            return False
        joint, _ = resid(drop_st, drop_si, True)
        return off.explains(joint, d3, x_mm)

    # strong combination (2 strong + 4 a)
    if pred is not None and code1:
        rc, rest = resid(code1, (), True)
        ra, _ = resid(code1, (), False)
        r["quake_strong_combo"] = off.combination_explains(rc, ra, len(rest), d3, x_mm)
    # 2 weak
    if near_dec or code2:
        r["quake_weak"] = explains_alone_or_with_strong(code2, drop_q)
    # 3 post-seismic
    r["post"] = False
    q = refs.quakes
    for i in np.flatnonzero((q["mag"] >= 6.5) & (q["mjd"] < mask[0]) & (q["mjd"] >= mask[0] - 1095)):
        m = float(q["mag"][i])
        if q["mjd"][i] < mask[0] - (365 if m < 7.5 else 1095):
            continue
        if not any(_site_dist(ep, s, float(q["lat"][i]), float(q["lon"][i])) <= 2 * lg.quake_radius_km(m)
                   for s in deciding):
            continue
        g = lg.match_gcmt([{"mjd": float(q["mjd"][i]), "lat": float(q["lat"][i]), "lon": float(q["lon"][i]),
                            "mag": m}], gcmt)[0]
        if g is None:
            continue
        third = deciding[2]
        best = 0.0
        for plane in ("plane1", "plane2"):
            try:
                v = okada_sites(g, plane, ep, [third])[third]
            except (ValueError, ZeroDivisionError, FloatingPointError):
                continue
            best = max(best, math.hypot(*v))
        if best >= d3:
            r["post"] = True
            break
    # 4 equipment
    if code1:
        r["equip_a"] = explains_alone_or_with_strong(code1, ())
    null_counts = [sum(1 for n in ep["stations"]
                       if np.any((data.steps(n, 1) >= nm[0]) & (data.steps(n, 1) <= nm[1])))
                   for nm in ctx["null_masks"]]
    r["equip_b"] = off.campaign(len(code1), len(ep["stations"]), null_counts)
    det["code1_null_rate"] = float(np.mean([c > 0 for c in null_counts])) if null_counts else None
    sigma = ctx["summary"]["sigma"]
    r["equip_c"] = off.incoherent(sites, sigma, lambda a, b: float(ns.great_circle_km(
        ep["site_lat"][a], ep["site_lon"][a], ep["site_lat"][b], ep["site_lon"][b])))
    # 5 recurrence
    shifted = []
    L = mask[1] - mask[0]
    reach = off.fit_reach(mask)
    shift_masks = []
    for y in [k for a in range(1, SHIFT_MAX_YEARS + 1) for k in (-a, a)]:
        m0 = int(lg.shift_mjd(mask[0], y))
        sm = (m0, m0 + L)
        rr = off.fit_reach(sm)
        if off.reaches_intersect(rr, reach) or rr[1] >= CUTOFF:
            continue
        shift_masks.append(sm)
    for _, _, ss, _ in vectors_many(data, ep, shift_masks, ctx["ring"], ctx["matched"]):
        if len(ss) >= 3:
            shifted.append(ss)
    r["recur"] = off.recurrence(sites, deciding, d3, shifted)
    # 6 volcanic
    r["volcanic_available"] = True
    r["volcanic_computable"] = True
    r["volcanic"] = False
    if gvp is None:
        # the volcano positions are always loaded; without them no episode can be cleared of a volcano nearby
        r["volcanic_available"] = False
    elif len(gvp["number"]):
        near = set()
        for s in deciding:
            dk = ns.great_circle_km(ep["site_lat"][s], ep["site_lon"][s], gvp["lat"], gvp["lon"])
            near.update(np.flatnonzero(dk <= VOLCANO_KM).tolist())
        if near:
            if not volcanic:
                r["volcanic_available"] = False
            else:
                hit = any(np.any((gvp["starts"][gvp["number"][k]] >= mask[0] - 365) &
                                 (gvp["starts"][gvp["number"][k]] <= mask[1])) for k in near)
                r["volcanic"] = bool(hit)
                r["volcanic_computable"] = bool(hit)
        det["volcanoes_near"] = len(near)
    # localisation
    jumps = {}
    by_site = collections.defaultdict(list)
    for n, f in ctx["fits"].items():
        if f is None or n not in ep["site_of"]:
            continue
        s = data.series(n)
        v = s.valid
        model = off.model_without_step(s.mjd[v], mask, f)
        j = off.station_jump(s.mjd[v], s.en[v] - model, ep["lo"], ep["hi"])
        if j is not None:
            by_site[ep["site_of"][n]].append(j)
    for s in deciding:
        js = by_site.get(s)
        jumps[s] = None if not js else (float(np.median([j[0] for j in js])), float(np.median([j[1] for j in js])))
    r["localised"] = off.localised(jumps, sites, deciding)
    # all removals
    ra, rest = resid(set(code1) | set(code2), drop_q, True)
    r["resid_all"] = ra
    r["n_sig_sites"] = sum(1 for s, v in rest.items() if off.z_of(v, sigma.get(s, (0.0, 0.0))) >= off.Z_SIG)
    return r, det


def follow(data, d, key, gcmt, gvp, x_list=(X_MM,), gates=None):
    """Measure once; per threshold X: select, run the battery and decide the outcome. Returns {"X=..": out}."""
    out, ctx = measure(data, d, key, x_list[0])
    res = {}
    for x in x_list:
        o = dict(out)
        if o["measurable"]:
            o["threshold"] = off.removal_threshold(x, ctx["summary"])
            o["selected"] = off.is_selected(o["d3_hat"], x, ctx["summary"])
        if o["selected"]:
            r, det = battery(data, ctx, o, gcmt, gvp, x)
            o["outcome"], o["decided_by"] = off.decide_outcome(r, gates)
            o["checks"] = r
            o["details"] = det
            o["any_check"] = _check_hits(r)
        res["X=%g" % x] = o
    return res


def _check_hits(r):
    """Which checks would explain the episode on their own (for the mislabel shares)."""
    rec = r.get("recur") or {}
    return {"known": bool(r.get("known")), "coseismic": bool(r.get("quake_strong")),
            "coseismic_combination": bool(r.get("quake_strong_combo")), "coseismic_weak": bool(r.get("quake_weak")),
            "postseismic": bool(r.get("post")), "equipment_a": bool(r.get("equip_a")),
            "equipment_b": bool(r.get("equip_b")), "equipment_c": bool(r.get("equip_c")),
            "recurrence_vectors": bool(rec.get("vectors")), "recurrence_size": bool(rec.get("size")),
            "volcanic": bool(r.get("volcanic"))}


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------

_W = {}


def _init_worker(full):
    _W["st"] = load_stations()
    _W["refs"] = load_refs()
    if full:
        _W["gcmt"] = load_gcmt()
        _W["gvp"] = read_gvp()          # positions are needed with the flag off too ("untestable")


def _count_task(task):
    i, d, key = task
    t = time.time()
    data = Data(_W["st"], _W["refs"])
    try:
        out, _ = measure(data, d, key)
    except Exception as e:  # noqa: BLE001 - recorded, never silent
        out = {"key": list(key), "error": "%s: %s" % (type(e).__name__, e), "measurable": False, "selected": False}
    out["index"], out["seconds"] = i, time.time() - t
    return out


def _follow_task(task):
    i, d, key, injections, x_list, gates = task
    t = time.time()
    data = Data(_W["st"], _W["refs"], injections)
    res = {"index": i, "key": list(key)}
    try:
        res.update(follow(data, d, key, _W["gcmt"], _W["gvp"], x_list, gates))
    except Exception as e:  # noqa: BLE001
        res["error"] = "%s: %s" % (type(e).__name__, e)
    res["seconds"] = time.time() - t
    return res


def episode_key(d):
    return (str(d["owner"]), int(math.floor(d["first"])), int(math.floor(d["last"])))


TASK_TIMEOUT_S = 3600      # one task (one episode, one injection or one exposure tile) longer than this is
                           # stopped and recorded as a failure, never waited on for ever
POLL_S = 5


def _task_failure(task, reason):
    """Record of a task that did not finish (timeout or a dead worker): kept as an outcome, never dropped."""
    head = task[0] if isinstance(task, tuple) else task
    key = task[2] if isinstance(task, tuple) and len(task) > 2 and isinstance(task[2], (tuple, list)) else None
    return {"index": head, "key": None if key is None else list(key), "error": reason, "failure": reason.split(":")[0],
            "measurable": False, "selected": False}


def _worker_loop(full, fn, inq, outq, stack_after=None):
    if full is not None:
        _init_worker(full)
    outq.put(("ready", os.getpid(), None))
    while True:
        item = inq.get()
        if item is None:
            return
        k, task = item
        if stack_after:
            # a task near its time limit writes its stack to stderr, so a hang can be traced afterwards
            faulthandler.dump_traceback_later(stack_after, exit=False)
        try:
            r = fn(task)
        except BaseException as e:  # noqa: BLE001 - reported to the parent, never silent
            r = _task_failure(task, "error: %s: %s" % (type(e).__name__, e))
        finally:
            if stack_after:
                faulthandler.cancel_dump_traceback_later()
        outq.put(("done", k, r))


def _task_id(task):
    t = task if isinstance(task, tuple) else (task,)
    return json.dumps([t[0], list(t[2]) if len(t) > 2 and isinstance(t[2], (tuple, list)) else None],
                      default=_json_default)


# set by `restate`: every task must come from its journal, nothing is computed again
_JOURNAL_ONLY = {"on": False}


def _pool_map(fn, tasks, full, workers=WORKERS, log=None, timeout=TASK_TIMEOUT_S, journal=None,
              failure=_task_failure):
    """Map `fn` over `tasks` in `workers` spawned processes, results in task order.

    Each worker holds one task at a time. A task running longer than `timeout` seconds has its worker stopped and
    is recorded with `failure(task, "timeout: ...")`; a worker that dies is recorded with `failure(task, "died:
    ...")`; either way a fresh worker takes its place, so the parent never waits on a lost task. With `journal`
    (a JSON-lines path) every finished task is appended at once and tasks already in the journal are not run
    again, so an interrupted map resumes. `full=None` runs the workers without `_init_worker`."""
    n = len(tasks)
    out = [None] * n
    have = {}
    if journal and os.path.exists(journal):
        with open(journal, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue                         # a line cut by an interruption is run again
                have[rec["id"]] = rec["r"]
    ids = [_task_id(t) for t in tasks]
    pending = collections.deque()
    for k, tid in enumerate(ids):
        if tid in have:
            out[k] = have[tid]
        else:
            pending.append(k)
    if _JOURNAL_ONLY["on"] and pending:
        raise lk.GateError("journal-only mode: %d of %d tasks are not in %s" % (len(pending), n, journal))
    if not pending:
        return out
    done = n - len(pending)
    jf = open(journal, "a", encoding="utf-8") if journal else None

    def finish(k, r):
        nonlocal done
        out[k] = r
        done += 1
        if jf:
            jf.write(json.dumps({"id": ids[k], "r": r}, default=_json_default) + "\n")
            jf.flush()
        if log:
            log(done, n)

    try:
        if workers <= 1:
            if full is not None:
                _init_worker(full)
            while pending:
                k = pending.popleft()
                try:
                    r = fn(tasks[k])
                except Exception as e:  # noqa: BLE001
                    r = failure(tasks[k], "error: %s: %s" % (type(e).__name__, e))
                finish(k, r)
            return out
        ctx = mp.get_context("spawn")
        outq = ctx.Queue()
        slots = []
        deaths = [0]

        def spawn():
            inq = ctx.Queue()
            proc = ctx.Process(target=_worker_loop, args=(full, fn, inq, outq, max(1.0, 0.9 * timeout)), daemon=True)
            proc.start()
            return {"p": proc, "inq": inq, "k": None, "t0": None, "ready": False}

        slots = [spawn() for _ in range(min(workers, max(1, len(pending))))]
        while pending or any(sl["k"] is not None for sl in slots):
            for sl in slots:
                if sl["ready"] and sl["k"] is None and pending:
                    sl["k"] = pending.popleft()
                    sl["t0"] = time.time()
                    sl["inq"].put((sl["k"], tasks[sl["k"]]))
            try:
                kind, a, r = outq.get(timeout=POLL_S)
            except Exception:  # noqa: BLE001 - queue.Empty
                kind = None
            if kind == "ready":
                for sl in slots:
                    if sl["p"].pid == a:
                        sl["ready"] = True
            elif kind == "done":
                for sl in slots:
                    if sl["k"] == a:
                        sl["k"], sl["t0"] = None, None
                finish(a, r)
            now = time.time()
            for j, sl in enumerate(slots):
                alive = sl["p"].is_alive()
                late = sl["k"] is not None and now - sl["t0"] > timeout
                if alive and not late:
                    continue
                if not alive and sl["k"] is None and not sl["ready"]:
                    deaths[0] += 1
                    if deaths[0] > 3 * workers:
                        raise RuntimeError("workers die during start-up (exit code %s)" % sl["p"].exitcode)
                if sl["k"] is not None:
                    k = sl["k"]
                    if late:
                        reason = "timeout: task stopped after %d s" % timeout
                    else:
                        reason = "died: worker exit code %s" % sl["p"].exitcode
                    finish(k, failure(tasks[k], reason))
                elif alive:
                    continue
                if sl["p"].is_alive():
                    sl["p"].terminate()
                sl["p"].join(10)
                slots[j] = spawn()
        for sl in slots:
            sl["inq"].put(None)
        for sl in slots:
            sl["p"].join(30)
            if sl["p"].is_alive():
                sl["p"].terminate()
        return out
    finally:
        if jf:
            jf.close()


# ---------------------------------------------------------------------------
# count-only (dry count of section 3)
# ---------------------------------------------------------------------------

def census_selection(design=None, st=None):
    design = design or T22.load_design()
    st = st if st is not None else load_stations()
    tab = _load(lg.TILE_FILE)["tiles"]
    pop = population(design)
    windows = episode_windows(pop, tab, st)
    cat = _load(RESULTS_T021)["evaluation"]["catalogue"]
    idx = select_steps_1_3(cat, pop, windows)
    return cat, idx, pop, windows


def cmd_count(a):
    root = a.root or os.path.join(RUN_ROOT, "count")
    os.makedirs(root, exist_ok=True)
    t = time.time()
    cat, idx, pop, windows = census_selection()
    tasks = sorted([(i, cat[i], episode_key(cat[i])) for i in idx], key=lambda x: (x[2][0], x[2][1]))
    logp = os.path.join(root, "progress.log")

    def log(k, n):
        if k % 10 == 0 or k == n:
            with open(logp, "a", encoding="utf-8") as f:
                f.write("%s %d/%d %.0f s\n" % (time.strftime("%H:%M:%S"), k, n, time.time() - t))

    res = _pool_map(_count_task, tasks, False, a.workers, log, timeout=a.task_timeout,
                    journal=os.path.join(root, "journal.jsonl"))
    with open(os.path.join(root, "measures.jsonl"), "w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r, default=_json_default) + "\n")
    n3 = len(idx)
    nm = sum(1 for r in res if not r.get("measurable"))
    n4 = sum(1 for r in res if r.get("selected"))
    split = collections.Counter(pop[cat[r["index"]]["owner"]] for r in res if r.get("selected"))
    write_json(os.path.join(root, "count_by_stratum.json"),
               {"after_step4_by_stratum": dict(split), "after_step3": n3, "not_measurable": nm,
                "after_step4": n4, "errors": sum(1 for r in res if r.get("error")),
                "failures": dict(collections.Counter(r["failure"] for r in res if r.get("failure"))),
                "seconds": time.time() - t, "windows": windows})
    print(n3)
    print(nm)
    print(n4)


# ---------------------------------------------------------------------------
# calibration on the T022 injections (sections 5 and 6)
# ---------------------------------------------------------------------------

def own_episodes(base_res, run_res, injections):
    """{injection id: the injection's own distinct episode (as in T022 `score_run`), or None}."""
    bm, rm = sb.eligible(base_res), sb.eligible(run_res)
    bu, ru = sb.stream_u(base_res), sb.stream_u(run_res)
    changed = sb.changed_flags(rm, ru, bm, bu)
    groups, dist = sb.distinct(rm, None)
    group_of = {m: g for g, ms in enumerate(groups) for m in ms}
    out = {}
    for inj in injections:
        hit = [j for j, e in enumerate(rm) if changed[j] and sb.hits(e, inj)]
        ds = sorted({group_of[j] for j in hit})
        if not ds:
            out[inj["id"]] = None
            continue
        own = {k: sb.own_class(rm, [j for j in hit if group_of[j] == k]) for k in ds}
        best = max(ds, key=lambda k: (lg.high_support(own[k]), own[k]["n_streams"], -dist[k]["first"]))
        out[inj["id"]] = dist[best]
    return out


def join_with_census(d, tile, census):
    """Join the injection's own episode with the T021 catalogue episodes of other tiles (no replay): the
    group of `join_episodes` that holds it; owner from the merged centroid."""
    cand = [c for c in census if set(c["tiles"]) != {tile} and c["first"] <= d["last"] and c["last"] >= d["first"]]
    if not cand:
        return d
    eps = [d] + cand
    groups = lg.join_episodes(eps)
    g = next(g for g in groups if 0 in g)
    if len(g) == 1:
        return d
    m = [eps[i] for i in g]
    sites = sorted({(la, lo) for e in m for la, lo in zip(e["lat"], e["lon"])})
    flat, flon = [s[0] for s in sites], [s[1] for s in sites]
    clat, clon = lg.centroid(flat, flon)
    out = dict(d)
    out.update(lat=flat, lon=flon, centroid=[round(clat, 4), round(clon, 4)], owner=lg.owner_tile(clat, clon),
               first=min(e["first"] for e in m), last=max(e["last"] for e in m), lo=min(e["lo"] for e in m),
               hi=max(e["hi"] for e in m), peak=int(np.median([e["peak"] for e in m])),
               stations=sorted({s for e in m for s in e["stations"]}), joined=len(g) - 1)
    return out


def presence_ok(scores, row):
    """T022 signal-presence check of a source injection passed (absent checks count as passed only for
    controls, which have none)."""
    ch = (scores["runs"].get(row["run_id"]) or {}).get("checks") or {}
    ok = (ch.get("statistic_changes_at_top_sites") or {}).get(row["id"])
    if row.get("role") == "control":
        return True
    return bool(ok) and len(ok) >= T22.MIN_SITES and all(ok)


def presence_failure_rows(tid, design, scores, sched):
    """Rows of the main thrust and strike-slip injections of runs that failed T022's signal-presence check
    (or another technical check) on every attempt. T022 left these runs out of its score files; section 6 of
    the pre-registration counts their injections as misses (amendment 1). They are rows with presence false,
    so `composite` scores them as misses; T022 did not score their occupancy, so they are kept as unoccupied."""
    scored = {r["id"] for r in scores["scores"]}
    out = {}
    for run_id, run in sorted(sched.items()):
        if not (scores["runs"].get(run_id) or {}).get("technical_failure"):
            continue
        for inj in run["injections"]:
            if (inj.get("role", run.get("job")) != "main" or (inj.get("cell") or {}).get("geometry") not in GEOMETRIES
                    or inj["id"] in scored or inj.get("dropped")):
                continue
            out[inj["id"]] = {"id": inj["id"], "tile": tid, "stratum": design["tiles"][tid]["stratum"],
                              "role": "main", "control": None, "cell": inj.get("cell"), "d3_mm": inj.get("d3_mm"),
                              "d_mm": inj.get("d_mm"), "summer": inj.get("season") == "summer", "occupied": False,
                              "run_v": None, "high_own": False, "n_sites_data": inj.get("n_sites_data"),
                              "presence": False, "presence_failure": True, "reached": False}
    return out


def calibration_tasks(design, pop, windows, census, tiles=None, limit=None):
    """(task list, row table) of the injections of S2 to S4 drawn tiles: main thrust and strike-slip rows and
    controls that reached the class."""
    tasks, rows = [], {}
    tiles = tiles or sorted(t for t in os.listdir(T022_ROOT) if t in design["tiles"])
    for tid in tiles:
        if design["tiles"][tid]["stratum"] not in STRATA:
            continue
        p = os.path.join(T022_ROOT, tid)
        if not os.path.exists(os.path.join(p, "scores.json")):
            continue
        scores = _load(os.path.join(p, "scores.json"))
        sched = {r["run_id"]: r for r in _load(os.path.join(p, "schedule.json"))["runs"]}
        base = _load(os.path.join(p, "baseline.json"))["tile_result"]
        want = [r for r in scores["scores"]
                if (r.get("role") == "main" and (r.get("cell") or {}).get("geometry") in GEOMETRIES
                    and not r.get("occupied"))
                or (r.get("role") == "control" and r.get("high_own"))]
        by_run = collections.defaultdict(list)
        for r in want:
            by_run[r["run_id"]].append(r)
        rows.update(presence_failure_rows(tid, design, scores, sched))
        for run_id, rs in sorted(by_run.items()):
            run = sched[run_id]
            res_p = os.path.join(p, "results", run_id + ".json")
            own = own_episodes(base, _load(res_p)["tile_result"], run["injections"]) if os.path.exists(res_p) else {}
            for r in rs:
                rec = {"id": r["id"], "tile": tid, "stratum": design["tiles"][tid]["stratum"], "role": r["role"],
                       "control": r.get("control"), "cell": r.get("cell"), "d3_mm": r.get("d3_mm"),
                       "d_mm": r.get("d_mm"), "summer": r.get("summer"), "occupied": r.get("occupied"),
                       "run_v": r.get("run_v"), "high_own": bool(r.get("high_own")),
                       "n_sites_data": r.get("n_sites_data"),
                       "presence": presence_ok(scores, r)}
                rows[r["id"]] = rec
                d = own.get(r["id"])
                if not rec["high_own"] or not rec["presence"] or d is None:
                    rec["reached"] = False
                    continue
                d = join_with_census(d, tid, census)
                rec["owner"] = d["owner"]
                rec["step2"] = d["owner"] in pop
                w = windows.get(d["owner"])
                rec["step3"] = bool(rec["step2"] and w is not None and w[0] <= d["peak"] <= w[1])
                rec["reached"] = rec["step3"]
                if rec["step3"]:
                    tasks.append((r["id"], d, ("inj", r["id"]), run["injections"]))
    if limit:
        tasks = tasks[:limit]
    return tasks, rows


def calibrate(design, pop, windows, census, gates=None, workers=WORKERS, tiles=None, limit=None, log=None,
              journal=None):
    tasks, rows = calibration_tasks(design, pop, windows, census, tiles, limit)
    full = [(i, d, key, inj, (X_MM, X2_MM), gates) for i, d, key, inj in tasks]
    res = _pool_map(_follow_task, full, True, workers, log, journal=journal)
    for r in res:
        rows[r["index"]]["chain"] = r
    return rows


def _gate_state(tripped):
    return "not evaluable" if tripped is None else ("tripped" if tripped else "not tripped")


def gates_from(rows):
    """Gates of section 4 from the selected thrust and strike-slip injections (X = 20 mm): check 5 (vectors)
    and check 4 (c) mislabel shares; artefact share of the controls (report only).

    Each gate has three states: tripped, not tripped, not evaluable (no selected injection). Not evaluable is
    resolved to the side that cannot shrink N_open: the vector form of check 5 becomes weak; check 4 (c) moves
    episodes only between outcomes inside N_open, so it stays in use. A control that reached the class but whose
    chain did not finish counts as unexplained; fewer than ARTEFACT_MIN controls: the artefact flag is "not
    evaluable"."""
    sel = [r for r in rows.values() if r["role"] == "main" and ((r.get("chain") or {}).get("X=20") or {}).get("selected")]
    n = len(sel)
    rec = sum(1 for r in sel if r["chain"]["X=20"]["any_check"]["recurrence_vectors"])
    inc = sum(1 for r in sel if r["chain"]["X=20"]["any_check"]["equipment_c"])
    s5, t5 = off.gate_share(rec, n, off.GATE_RECURRENCE)
    s4, t4 = off.gate_share(inc, n, off.GATE_INCOHERENCE)
    ctrl = [r for r in rows.values() if r["role"] == "control" and r.get("reached")]

    def unexplained(r):
        v = (r.get("chain") or {}).get("X=20")
        if v is None:
            return True                      # task failed: counted against the list
        return v.get("outcome") == "unexplained"

    unexp = sum(1 for r in ctrl if unexplained(r))
    if len(ctrl) < ARTEFACT_MIN:
        flag = "not evaluable"
    else:
        flag = bool(unexp / len(ctrl) > ARTEFACT_GATE)
    return {"selected_injections": n, "recurrence_vectors_share": s5, "recurrence_gate": _gate_state(t5),
            "recurrence_strong": t5 is False, "incoherence_share": s4, "incoherence_gate": _gate_state(t4),
            "incoherence": t4 is not True, "controls_reached": len(ctrl), "controls_unexplained": unexp,
            "artefact_share": (unexp / len(ctrl)) if ctrl else None, "artefact_flag": flag}


def decide_again(rows, gates):
    """Outcomes of the injections under the final gates (the checks are stored per injection)."""
    for r in rows.values():
        for k, v in (r.get("chain") or {}).items():
            if isinstance(v, dict) and v.get("selected"):
                v["outcome"], v["decided_by"] = off.decide_outcome(v["checks"], gates)


def composite(r, x_key, which):
    """eps_open / eps_cand outcome of one injection row (misses: no class, no presence, steps 2 to 4)."""
    if not r.get("high_own") or not r.get("presence") or not r.get("reached"):
        return False
    v = (r.get("chain") or {}).get(x_key) or {}
    if not v.get("selected"):
        return False
    if which == "open":
        return v.get("outcome") not in off.STRONG_OUTCOMES
    return v.get("outcome") == "unexplained"


class LiveSitesLayout(T22.Layout):
    """The T022 fit layout with one extra column: log2 of the number of sites with data at the placement
    (T022 `n_sites_data`, the live sites at onset), for the covariate fit of section 6."""

    def __init__(self):
        super().__init__(extra=("log2_live_sites",))

    def matrix(self, rows, axis):
        X = T22.Layout().matrix(rows, axis)
        return np.hstack([X, np.array([[math.log2(r["n_sites_data"])] for r in rows])])


def pooled_efficiency(rows, weights, x_mm, durations, which, x_key="X=20", boot=BOOT, drop_tiles=(),
                      strata=STRATA, layout=None):
    """Design-marginal probability at d3 = x_mm per duration, pooled over the strata with the stated weights
    (shares of T); the 5th percentile of the tile bootstrap within strata. Returns {duration: {point, low}}
    and the minimum of the lows.

    The weights are not renormalised. A stratum with fewer than 10 fit rows has no fit and contributes
    efficiency 0 with its full weight (listed in "strata_without_fit"); so does a fit that does not converge,
    in the point estimate and in each bootstrap draw. A missing stratum can only lower the efficiency."""
    lay = layout or T22.Layout()
    live = isinstance(lay, LiveSitesLayout)
    data = {}
    for s in strata:
        rs = [dict(r, eff=composite(r, x_key, which)) for r in rows.values()
              if r["role"] == "main" and r["stratum"] == s and r["tile"] not in drop_tiles and r.get("d3_mm")
              and (not live or (r.get("n_sites_data") or 0) > 0)]
        rs = T22.fit_rows(rs, "eff", {r["tile"] for r in rs})
        if len(rs) < 10:
            data[s] = None
            continue
        X = lay.matrix(rs, "d3_mm")
        y = np.array([float(r["eff"]) for r in rs])
        by = collections.defaultdict(list)
        for i, r in enumerate(rs):
            by[r["tile"]].append(i)
        data[s] = (X, y, by)

    def p_at(X, beta, d):
        Z = X.copy()
        lay.set_config(Z, d)
        lay.set_axis(Z, math.log2(x_mm), d)
        return float(np.mean(sb.expit(Z @ beta)))

    def fit_p(X, y):
        if y.sum() == 0:
            return None, 0.0
        if y.sum() == len(y):
            return None, 1.0
        beta, ok = sb.fit_logistic(X, y)
        return (beta if ok else None), None

    def value(X, y, d_list):
        beta, const = fit_p(X, y)
        out = {}
        for d in d_list:
            v = const if beta is None else p_at(X, beta, d)
            out[d] = 0.0 if v is None else v
        return out

    rng = seed_rng("boot", which, "%g" % x_mm, *durations, *sorted(drop_tiles), *strata,
                   "live" if live else "")
    point = {d: 0.0 for d in durations}
    for s in strata:
        if data[s] is None:
            continue
        X, y, _ = data[s]
        for d, v in value(X, y, durations).items():
            point[d] += weights.get(s, 0.0) * v
    draws = {d: [] for d in durations}
    for _ in range(boot):
        acc = {d: 0.0 for d in durations}
        for s in strata:
            if data[s] is None:
                continue
            X, y, by = data[s]
            tl = sorted(by)
            idx = np.concatenate([by[tl[k]] for k in rng.integers(len(tl), size=len(tl))])
            for d, v in value(X[idx], y[idx], durations).items():
                acc[d] += weights.get(s, 0.0) * v
        for d in durations:
            draws[d].append(acc[d])
    out = {d: {"point": point[d], "low": float(np.percentile(draws[d], 5)) if boot else point[d]}
           for d in durations}
    return {"by_duration": out, "low": min(v["low"] for v in out.values()),
            "strata_without_fit": [s for s in strata if data[s] is None],
            "weights": {s: weights.get(s, 0.0) for s in strata}}


# ---------------------------------------------------------------------------
# accepted exposure (section 1)
# ---------------------------------------------------------------------------

def exposure_tile(tid, tab, st, durations=PRIMARY_DURATIONS, draws=EXPOSURE_DRAWS, onset_duration=7):
    """T_tile in years: sum over calendar years of a_y times the integral over the year of n(t) / n_max."""
    row, names = T22.tile_names(tid)
    pos = {}
    for n in names:
        if n in st.index:
            i = st.index[n]
            pos[n] = (float(st.lat[i]), float(st.lon[i]))
    ts = T22.TileStations(st, pos, CUTOFF)
    cand = sb.centre_candidates(ts.st, row["core"])
    if not len(cand):
        return {"T": 0.0, "draws": 0}
    lo, hi = sb.onset_window(ts.st.first[cand], ts.st.end[cand], onset_duration, CUTOFF)
    lo, hi = lo.astype(np.int64), hi.astype(np.int64)
    a, b = int(lo.min()), int(max(hi.max(), lo.min()))
    days = np.arange(a, b + 1)
    n_t = np.searchsorted(np.sort(lo), days, side="right") - np.searchsorted(np.sort(hi), days, side="right")
    n_max = max(1, int(n_t.max()))
    years = np.array([year_of(x) for x in days])
    rng = seed_rng("exposure", tid, *durations)
    cells = [{"geometry": g, "footprint": f, "duration": d} for g in GEOMETRIES for f in sb.FOOTPRINTS
             for d in durations]
    passed, total = collections.Counter(), collections.Counter()
    for k in range(draws):
        cell = cells[k % len(cells)]
        c = T22.draw_candidate(rng, ts, cand, cell, CUTOFF)
        if c is None:
            continue
        y = year_of(c["t0"])
        total[y] += 1
        _, why = T22.evaluate_draw(ts, c, 1.0)
        if why is None:
            passed[y] += 1
    T = 0.0
    per_year = {}
    for y in sorted(set(years.tolist())):
        integ = float(n_t[years == y].sum()) / n_max / 365.25
        ay = passed[y] / total[y] if total[y] >= EXPOSURE_MIN_PER_YEAR else 0.0
        per_year[y] = {"a": ay, "draws": total[y], "integral_years": integ}
        T += ay * integ
    return {"T": T, "draws": sum(total.values()), "per_year": per_year}


def _exposure_task(args):
    tid, durations, draws = args
    try:
        if "st" not in _W:
            _W["st"] = load_stations()
        tab = _load(lg.TILE_FILE)["tiles"]
        return tid, exposure_tile(tid, tab, _W["st"], durations, draws, onset_duration=14 if 14 in durations else 7)
    except Exception as e:  # noqa: BLE001 - recorded; the tile then counts with T = 0
        return tid, {"error": "%s: %s" % (type(e).__name__, e), "failure": "error"}


def exposure(tiles, durations=PRIMARY_DURATIONS, draws=EXPOSURE_DRAWS, workers=WORKERS, journal=None):
    """{tile: exposure record}. A tile whose task fails (error, timeout, dead worker) gets a record with
    "error" and no "T"; `exposure_totals` counts it with T = 0 and lists it (lower T, higher limit)."""
    tasks = [(t, tuple(durations), draws) for t in tiles]
    res = _pool_map(_exposure_task, tasks, None, workers, journal=journal,
                    failure=lambda t, why: (t[0], {"error": why, "failure": why.split(":")[0]}))
    out = {}
    for t, r in zip(tasks, res):
        if isinstance(r, (tuple, list)) and len(r) == 2 and isinstance(r[1], dict):
            out[t[0]] = r[1]
        else:                                # e.g. the generic failure record of a worker-level error
            why = (r or {}).get("error", "no result") if isinstance(r, dict) else "no result"
            out[t[0]] = {"error": why, "failure": (r or {}).get("failure", "error") if isinstance(r, dict) else "error"}
    return out


def exposure_totals(expo, pop):
    """(T, T by stratum, failed tiles): a tile without a T (failed task) counts with T = 0."""
    T, by_s, failed = 0.0, collections.defaultdict(float), []
    for t, v in sorted(expo.items()):
        x = v.get("T") if isinstance(v, dict) and "error" not in v else None
        if x is None:
            failed.append(t)
            x = 0.0
        T += x
        by_s[pop[t]] += x
    return T, {s: by_s[s] for s in STRATA}, failed


# ---------------------------------------------------------------------------
# statements (section 7)
# ---------------------------------------------------------------------------

# census episodes whose step-4 record (amplitude, sites; no battery result, no outcome) was seen while the
# second dry count was checked; tagged on the list
SEEN_AT_COUNT = (("b08_014", 55657, 55743), ("b08_014", 56847, 56872))
STRICT_CELLS = (("S3", 7), ("S4", 3), ("S4", 14))


def rate_cells(n_open, cells):
    """Rate statement over several (efficiency, exposure) cells, e.g. durations: per cell
    N95 / (eps_low x T); the statement is the largest R95, labelled by the worst gate of any cell."""
    per = {str(k): off.rate_statement(n_open, lo, T) for k, (lo, T) in cells.items()}
    labels = [v["label"] for v in per.values()]
    if "not informative" in labels or not per:
        label, r95 = "not informative", None
    else:
        r95 = max(v["R95"] for v in per.values())
        label = "beyond validated density" if "beyond validated density" in labels else "rate limit"
    return {"n_open": int(n_open), "n95": off.poisson_upper(n_open), "R95": r95, "label": label, "cells": per}


def census_outcomes(census_out, x_key="X=20"):
    """Outcome counts of the selected census episodes. An episode whose task did not finish (timeout, dead
    worker, error) has no selection result; it counts as selected and "untestable", so it enters N_open and
    weakens the limit rather than vanishing. Returns (Counter, number of such episodes)."""
    outcomes = collections.Counter()
    failed = 0
    for r in census_out:
        v = r.get(x_key)
        if v is None:
            if r.get("error") or r.get("failure"):
                outcomes["untestable"] += 1
                failed += 1
            continue
        if v.get("selected"):
            outcomes[v["outcome"]] += 1
    return outcomes, failed


def census_counts(census_out, pop, x_key="X=20"):
    """Counts of section 7: outcomes, N_open, not measurable, dropped at step 4 ("no net offset above the
    null"), failed tasks; overall and per stratum (owner tile = key[0])."""
    def blank():
        return {"outcomes": collections.Counter(), "not_measurable": 0, "dropped_step4": 0, "failed": 0,
                "seen_before_registration_in_n_open": 0, "seen_at_count_in_n_open": 0}
    tot, per = blank(), {s: blank() for s in STRATA}
    for r in census_out:
        s = pop.get((r.get("key") or [None])[0])
        for c in (tot, per.get(s)):
            if c is None:
                continue
            v = r.get(x_key)
            if v is None:
                if r.get("error") or r.get("failure"):
                    c["outcomes"]["untestable"] += 1
                    c["failed"] += 1
                    c["seen_before_registration_in_n_open"] += int(bool(r.get("seen_before_registration")))
                    c["seen_at_count_in_n_open"] += int(bool(r.get("seen_at_count")))
                continue
            if not v.get("measurable"):
                c["not_measurable"] += 1
            elif not v.get("selected"):
                c["dropped_step4"] += 1
            else:
                c["outcomes"][v["outcome"]] += 1
                if off.in_n_open(v["outcome"]) and r.get("seen_before_registration"):
                    c["seen_before_registration_in_n_open"] += 1
                if off.in_n_open(v["outcome"]) and r.get("seen_at_count"):
                    c["seen_at_count_in_n_open"] += 1
    for c in [tot] + list(per.values()):
        c["N_open"] = sum(n for k, n in c["outcomes"].items() if off.in_n_open(k))
        c["N_unexplained"] = c["outcomes"].get("unexplained", 0)
        c["outcomes"] = dict(c["outcomes"])
    return tot, per


def mislabel_shares(rows, x_key="X=20"):
    """Section 5: on the selected thrust and strike-slip injections, the share explained (strong) and (weak),
    the share by deciding check, and the share each check would explain on its own."""
    sel = [r for r in rows.values() if r["role"] == "main" and ((r.get("chain") or {}).get(x_key) or {}).get("selected")]
    n = len(sel)
    if not n:
        return {"selected": 0}
    oc = collections.Counter(r["chain"][x_key]["outcome"] for r in sel)
    by = collections.Counter("%s:%s" % (r["chain"][x_key]["outcome"], r["chain"][x_key].get("decided_by")) for r in sel)
    hits = collections.Counter(k for r in sel for k, v in r["chain"][x_key]["any_check"].items() if v)
    return {"selected": n,
            "explained_strong": sum(oc[k] for k in off.STRONG_OUTCOMES) / n,
            "explained_weak": oc["explained_weak"] / n,
            "by_outcome": {k: v / n for k, v in sorted(oc.items())},
            "by_deciding_check": {k: v / n for k, v in sorted(by.items())},
            "check_alone": {k: v / n for k, v in sorted(hits.items())}}


def unattributed_list(census_out, x_key="X=20"):
    """Every unexplained episode, ranked by residual d3 (largest first), with the per-episode chance level of
    check 4 (a) at the random dates, the usable null-window length and the seen-before-registration tag."""
    out = []
    for r in census_out:
        v = r.get(x_key) or {}
        if v.get("selected") and v.get("outcome") == "unexplained":
            out.append({"index": r.get("index"), "key": r.get("key"), "d3_hat": v.get("d3_hat"),
                        "resid_d3": (v.get("checks") or {}).get("resid_all"), "threshold": v.get("threshold"),
                        "usable_days": v.get("usable_days"), "n_sites": v.get("n_sites"),
                        "code1_null_rate": (v.get("details") or {}).get("code1_null_rate"),
                        "seen_before_registration": bool(r.get("seen_before_registration")),
                        "seen_at_count": bool(r.get("seen_at_count"))})
    return sorted(out, key=lambda e: -(e["resid_d3"] or 0.0))


def code1_chance(census_out, x_key="X=20"):
    """Check 4 (a) chance level at random dates over the selected episodes (per episode in the census
    records; here its distribution)."""
    v = [((r.get(x_key) or {}).get("details") or {}).get("code1_null_rate") for r in census_out
         if (r.get(x_key) or {}).get("selected")]
    v = [x for x in v if x is not None]
    return {"n": len(v), "median": float(np.median(v)) if v else None, "max": float(max(v)) if v else None}


def statements(census_out, pop, expo, rows, expo14=None, x_key="X=20", boot=BOOT):
    """Section 7: the primary statement and every registered secondary, from the census outcomes, the
    exposure and the injection rows. Nothing here reads data."""
    T, by_s, failed_tiles = exposure_totals(expo, pop)
    weights = {s: (by_s[s] / T if T > 0 else 0.0) for s in STRATA}
    if expo14 is not None:
        T14, by_s14, failed14 = exposure_totals(expo14, pop)
    else:
        T14, by_s14, failed14 = 0.0, {s: 0.0 for s in STRATA}, sorted(pop)
    weights14 = {s: (by_s14[s] / T14 if T14 > 0 else 0.0) for s in STRATA}
    tot, per = census_counts(census_out, pop, x_key)
    eff_open = pooled_efficiency(rows, weights, X_MM, PRIMARY_DURATIONS, "open", x_key, boot)
    eff_cand = pooled_efficiency(rows, weights, X_MM, PRIMARY_DURATIONS, "cand", x_key, boot)
    n_open = tot["N_open"]
    primary = off.rate_statement(n_open, eff_open["low"], T)
    sec = {}
    sec["unexplained_only"] = off.rate_statement(tot["N_unexplained"], eff_cand["low"], T)
    sec["per_duration"] = {str(d): off.rate_statement(n_open, eff_open["by_duration"][d]["low"], T)
                           for d in PRIMARY_DURATIONS}
    eff_s, sec["per_stratum"] = {}, {}
    for s in STRATA:
        eff_s[s] = pooled_efficiency(rows, {s: 1.0}, X_MM, SECONDARY_DURATIONS, "open", x_key, boot, strata=(s,))
        sec["per_stratum"][s] = rate_cells(per[s]["N_open"], {d: (eff_s[s]["by_duration"][d]["low"], by_s[s])
                                                              for d in PRIMARY_DURATIONS})
    sec["strict_cells"] = {"%s %dd" % (s, d): off.rate_statement(
        per[s]["N_open"], eff_s[s]["by_duration"][d]["low"], by_s14[s] if d == 14 else by_s[s])
        for s, d in STRICT_CELLS}
    tot40, _ = census_counts(census_out, pop, "X=%g" % X2_MM)
    e40 = pooled_efficiency(rows, weights, X2_MM, PRIMARY_DURATIONS, "open", "X=%g" % X2_MM, boot)
    e40_14 = pooled_efficiency(rows, weights14, X2_MM, (14,), "open", "X=%g" % X2_MM, boot)
    cells40 = {d: (e40["by_duration"][d]["low"], T) for d in PRIMARY_DURATIONS}
    cells40[14] = (e40_14["by_duration"][14]["low"], T14)
    sec["X=40 mm, 3 to 14 d"] = dict(rate_cells(tot40["N_open"], cells40), efficiency_3_7=e40,
                                     efficiency_14=e40_14, counts=tot40)
    sec["with_not_measurable"] = off.rate_statement(n_open + tot["not_measurable"], eff_open["low"], T)
    eff_wo = pooled_efficiency(rows, weights, X_MM, PRIMARY_DURATIONS, "open", x_key, boot,
                               drop_tiles=(EXCLUDED_TILE,))
    sec["without_" + EXCLUDED_TILE] = dict(off.rate_statement(n_open, eff_wo["low"], T), efficiency=eff_wo)
    sec["without_printed_ten"] = off.rate_statement(n_open - tot["seen_before_registration_in_n_open"],
                                                    eff_open["low"], T)
    sec["without_two_seen_at_count"] = off.rate_statement(n_open - tot["seen_at_count_in_n_open"],
                                                          eff_open["low"], T)
    eff_live = pooled_efficiency(rows, weights, X_MM, PRIMARY_DURATIONS, "open", x_key, boot,
                                 layout=LiveSitesLayout())
    change = None if eff_live["low"] is None or eff_open["low"] is None else eff_live["low"] - eff_open["low"]
    sec["covariate_live_sites"] = {"efficiency": eff_live, "change_of_eps_low": change,
                                   "flag": None if change is None else bool(abs(change) > COVARIATE_FLAG)}
    return {"T_years": T, "T_by_stratum": by_s, "weights": weights, "exposure_failed_tiles": failed_tiles,
            "T14_years": T14, "T14_by_stratum": by_s14, "exposure14_failed_tiles": failed14,
            "counts": tot, "counts_by_stratum": per, "failed_as_untestable": tot["failed"],
            "N_open": n_open, "efficiency_open": eff_open, "efficiency_cand": eff_cand,
            "efficiency_by_stratum": eff_s, "primary": primary, "secondary": sec,
            "mislabel": mislabel_shares(rows, x_key), "code1_chance": code1_chance(census_out, x_key),
            "unattributed": unattributed_list(census_out, x_key)}


# ---------------------------------------------------------------------------
# inputs and the registration gate
# ---------------------------------------------------------------------------

def code_hashes():
    return {rel: lk.sha256_file(os.path.join(REPO, rel)) for rel in CODE_FILES}


def registered_files():
    files = {"T021_results": RESULTS_T021, "T022_fit": T022_FIT, "T022_design": T22.DESIGN_FILE,
             "tiles": lg.TILE_FILE, "quality": runner.QUALITY, "steps": runner.STEPS,
             "comcat": lg.COMCAT_CSV, "comcat_meta": lg.COMCAT_META, "gcmt": lg.GCMT_NDK,
             "gvp_volcanoes_pre2019": GVP_VOLCANOES, "gvp_eruptions_pre2019": GVP_ERUPTIONS,
             "gvp_manifest": GVP_MANIFEST, "ngl_manifest": NGL_MANIFEST, "dry_count": DRY_COUNT,
             "run_config": RUN_CONFIG}
    for k, p in sorted(lg.KNOWN_LISTS.items()):
        files["known_" + k] = p
    for t in sorted(os.listdir(T022_ROOT)) if os.path.isdir(T022_ROOT) else []:
        p = os.path.join(T022_ROOT, t, "schedule.json")
        if os.path.exists(p):
            files["T022_schedule_" + t] = p
            files["T022_scores_" + t] = os.path.join(T022_ROOT, t, "scores.json")
    return {k: {"path": T22.rel_path(v), "sha256": lk.sha256_file(v)} for k, v in files.items()}


def settings():
    keys = [k for k in dir(off) if k.isupper()]
    s = {k: getattr(off, k) for k in keys}
    s.update({"RING_KM": RING_KM, "RING_MIN": RING_MIN, "RING_FALLBACK": RING_FALLBACK, "RING_MAX": RING_MAX,
              "SHIFT_MAX_YEARS": SHIFT_MAX_YEARS, "VOLCANO_KM": VOLCANO_KM, "VOLCANIC_CHECK": VOLCANIC_CHECK,
              "EXPOSURE_DRAWS": EXPOSURE_DRAWS, "EXPOSURE_MIN_PER_YEAR": EXPOSURE_MIN_PER_YEAR, "BOOT": BOOT,
              "ARTEFACT_GATE": ARTEFACT_GATE, "ARTEFACT_MIN": ARTEFACT_MIN, "STRATA": STRATA,
              "PRIMARY_DURATIONS": PRIMARY_DURATIONS, "X_MM": X_MM, "X2_MM": X2_MM, "CUTOFF": CUTOFF,
              "SECONDARY_DURATIONS": SECONDARY_DURATIONS, "STRICT_CELLS": STRICT_CELLS,
              "COVARIATE_FLAG": COVARIATE_FLAG, "EXCLUDED_TILE": EXCLUDED_TILE, "GEOMETRIES": GEOMETRIES,
              "TASK_TIMEOUT_S": TASK_TIMEOUT_S})
    return json.loads(json.dumps(s, default=_json_default))


def expected_inputs(head):
    return {"test": "T023", "written_at_commit": head, "prereg": PREREG_MD,
            "prereg_sha256": lk.sha256_file(os.path.join(REPO, PREREG_MD)), "code_sha256": code_hashes(),
            "module_sha256": T22.module_hashes(), "settings": settings(), "files": registered_files(),
            "dry_count": registered_count(), "run_root": T22.rel_path(RUN_ROOT)}


def registered_count():
    """The three integers and the stratum split of the registered dry count."""
    d = _load(DRY_COUNT)
    return {k: d[k] for k in ("after_step3", "not_measurable", "after_step4", "after_step4_by_stratum", "errors")}


def cmd_inputs(a):
    code, head, _ = lk._git(REPO, "rev-parse", "HEAD")
    if code != 0:
        raise SystemExit("git rev-parse failed")
    if not os.path.exists(os.path.join(REPO, PREREG_MD)):
        raise SystemExit("%s missing: the inputs file binds the pre-registration" % PREREG_MD)
    out = a.out or os.path.join(REPO, PREREG_INPUTS)
    write_json(out, expected_inputs(head.strip()))
    print(out)


def registered_token():
    """Gate of the full run: the pre-registration and its inputs are committed and pushed with the code, the
    tree is clean, and every bound hash matches."""
    for rel in (PREREG_MD, PREREG_INPUTS):
        if not os.path.exists(os.path.join(REPO, rel)):
            raise lk.GateError("%s does not exist: T023 runs only after its registration" % rel)
    reg = _load(os.path.join(REPO, PREREG_INPUTS))
    token = lk.git_gate(REPO, [PREREG_MD, PREREG_INPUTS] + list(CODE_FILES), require_remote=True)
    if reg.get("prereg_sha256") != lk.sha256_file(os.path.join(REPO, PREREG_MD)):
        raise lk.GateError("the pre-registration differs from the registered hash")
    if reg.get("code_sha256") != code_hashes():
        raise lk.GateError("the code files differ from the registered hashes")
    mods = reg.get("module_sha256") or {}
    now = T22.module_hashes()
    if set(now) - set(mods) or any(lk.sha256_file(T22.abs_path(r)) != h for r, h in mods.items()):
        raise lk.GateError("the loaded modules differ from the registered hashes")
    if reg.get("settings") != settings():
        raise lk.GateError("the settings differ from the registered ones")
    files = reg.get("files") or {}
    for k, v in registered_files().items():
        if files.get(k) != v:
            raise lk.GateError("registered input %s differs (%s)" % (k, v["path"]))
    return token


# ---------------------------------------------------------------------------
# the full run
# ---------------------------------------------------------------------------

def cmd_run(a):
    token = registered_token()
    root = a.root or RUN_ROOT
    os.makedirs(root, exist_ok=True)
    t = time.time()
    design = T22.load_design()
    st = load_stations()
    cat, idx, pop, windows = census_selection(design, st)
    logp = os.path.join(root, "progress.log")

    def log_for(tag):
        def log(k, n):
            if k % 10 == 0 or k == n:
                with open(logp, "a", encoding="utf-8") as f:
                    f.write("%s %s %d/%d %.0f s\n" % (time.strftime("%H:%M:%S"), tag, k, n, time.time() - t))
        return log

    rows = calibrate(design, pop, windows, cat, None, a.workers, log=log_for("calibration"),
                     journal=os.path.join(root, "calibration_journal.jsonl"))
    gates = gates_from(rows)
    g = {"recurrence_strong": gates["recurrence_strong"], "incoherence": gates["incoherence"]}
    decide_again(rows, g)
    write_json(os.path.join(root, "calibration.json"), {"gates": gates, "rows": rows})
    expo = exposure(sorted(pop), PRIMARY_DURATIONS, EXPOSURE_DRAWS, a.workers,
                    journal=os.path.join(root, "exposure_journal.jsonl"))
    expo14 = exposure(sorted(pop), (14,), EXPOSURE_DRAWS, a.workers,
                      journal=os.path.join(root, "exposure14_journal.jsonl"))
    write_json(os.path.join(root, "exposure.json"), {"primary": expo, "with_14d": expo14})
    tasks = [(i, cat[i], episode_key(cat[i]), None, (X_MM, X2_MM), g) for i in idx]
    census_out = _pool_map(_follow_task, tasks, True, a.workers, log_for("census"),
                           journal=os.path.join(root, "census_journal.jsonl"))
    ten = set(printed_ten(cat))
    for r in census_out:
        r["seen_before_registration"] = r["index"] in ten
        r["seen_at_count"] = list(r.get("key") or [])[:3] in [list(k) for k in SEEN_AT_COUNT]
    # the census outcomes are kept before any statement is computed
    write_json(os.path.join(root, "census.json"), {"gates": gates, "census": census_out})
    stm = statements(census_out, pop, expo, rows, expo14)
    write_json(os.path.join(root, "T023_results.json"),
               {"gate_head": getattr(token, "head", None), "gates": gates,
                "statements": stm, "census": census_out, "seconds": time.time() - t})
    print("T023 written to %s (%.0f s)" % (root, time.time() - t))


def restate_token():
    """Gate of `restate` (amendment 1): the pre-registration, its inputs and the amendment note are committed
    and pushed, the tree is clean, the pre-registration, settings and every bound input file still match the
    registered hashes, and the only code file changed since the registration commit is the runner."""
    for rel in (PREREG_MD, PREREG_INPUTS, AMEND_MD):
        if not os.path.exists(os.path.join(REPO, rel)):
            raise lk.GateError("%s does not exist" % rel)
    reg = _load(os.path.join(REPO, PREREG_INPUTS))
    token = lk.git_gate(REPO, [PREREG_MD, PREREG_INPUTS, AMEND_MD] + list(CODE_FILES), require_remote=True)
    if reg.get("prereg_sha256") != lk.sha256_file(os.path.join(REPO, PREREG_MD)):
        raise lk.GateError("the pre-registration differs from the registered hash")
    if reg.get("settings") != settings():
        raise lk.GateError("the settings differ from the registered ones")
    files = reg.get("files") or {}
    for k, v in registered_files().items():
        if files.get(k) != v:
            raise lk.GateError("registered input %s differs (%s)" % (k, v["path"]))
    registered_commit = token.prereg_commits[PREREG_INPUTS]
    code, out, err = lk._git(REPO, "diff", "--name-only", registered_commit, token.head, "--", "src", "scripts")
    if code != 0:
        raise lk.GateError("git diff failed: %s" % err)
    changed = sorted(x for x in out.splitlines() if x.strip())
    if any(x != "scripts/lineA_T023.py" for x in changed):
        raise lk.GateError("code other than the runner changed since registration: %s" % changed)
    return token, registered_commit, changed


def cmd_restate(a):
    """Amendment 1: the statements again from the journals of the full run, with the signal-presence failures
    counted as misses. No task is computed again (journal-only); new files are written beside the old ones."""
    token, registered_commit, changed = restate_token()
    root = a.root or os.path.join(RUN_ROOT, "full")
    for j in ("calibration_journal.jsonl", "exposure_journal.jsonl", "exposure14_journal.jsonl",
              "census_journal.jsonl", "calibration.json", "T023_results.json"):
        if not os.path.exists(os.path.join(root, j)):
            raise lk.GateError("%s missing in %s" % (j, root))
    _JOURNAL_ONLY["on"] = True
    t = time.time()
    design = T22.load_design()
    st = load_stations()
    cat, idx, pop, windows = census_selection(design, st)
    rows = calibrate(design, pop, windows, cat, None, 1, journal=os.path.join(root, "calibration_journal.jsonl"))
    gates = gates_from(rows)
    as_run = _load(os.path.join(root, "calibration.json"))["gates"]
    if gates != as_run:
        raise lk.GateError("the gates differ from the full run; the census journal does not apply")
    g = {"recurrence_strong": gates["recurrence_strong"], "incoherence": gates["incoherence"]}
    decide_again(rows, g)
    added = sorted(k for k, r in rows.items() if r.get("presence_failure"))
    write_json(os.path.join(root, "calibration_amendment1.json"), {"gates": gates, "rows": rows})
    expo = exposure(sorted(pop), PRIMARY_DURATIONS, EXPOSURE_DRAWS, 1,
                    journal=os.path.join(root, "exposure_journal.jsonl"))
    expo14 = exposure(sorted(pop), (14,), EXPOSURE_DRAWS, 1, journal=os.path.join(root, "exposure14_journal.jsonl"))
    tasks = [(i, cat[i], episode_key(cat[i]), None, (X_MM, X2_MM), g) for i in idx]
    census_out = _pool_map(_follow_task, tasks, True, 1, None, journal=os.path.join(root, "census_journal.jsonl"))
    ten = set(printed_ten(cat))
    for r in census_out:
        r["seen_before_registration"] = r["index"] in ten
        r["seen_at_count"] = list(r.get("key") or [])[:3] in [list(k) for k in SEEN_AT_COUNT]
    stm = statements(census_out, pop, expo, rows, expo14)
    old = os.path.join(root, "T023_results.json")
    write_json(os.path.join(root, "T023_results_amendment1.json"),
               {"amendment": AMEND_MD, "gate_head": token.head, "registered_commit": registered_commit,
                "code_changed_since_registration": changed, "code_sha256": code_hashes(),
                "presence_failures_added_as_misses": added, "as_run_results_sha256": lk.sha256_file(old),
                "gates": gates, "statements": stm, "seconds": time.time() - t})
    print("T023 amendment 1: %d presence failures added as misses; written to %s (%.0f s)"
          % (len(added), root, time.time() - t))


# ---------------------------------------------------------------------------
# smoke (development tile and two injections; timing and errors only)
# ---------------------------------------------------------------------------

def cmd_smoke(a):
    """Runs the chain to time it and to catch errors. The outcomes are computed in memory and discarded:
    neither the development-tile episodes (no descriptive pass) nor the injections have any outcome, check
    result, amplitude or gate written or printed."""
    root = a.root or TMP_ROOT
    if not os.path.abspath(root).lower().startswith(os.path.abspath(TMP_ROOT).lower()):
        raise lk.GateError("smoke output must lie under %s" % TMP_ROOT)
    os.makedirs(root, exist_ok=True)
    design = T22.load_design()
    dev = development_tiles(design)
    tid = a.tile or dev[0]
    if tid not in dev:
        raise lk.GateError("the T023 smoke runs only on a development tile")
    t0 = time.time()
    st = load_stations()
    tab = _load(lg.TILE_FILE)["tiles"]
    windows = episode_windows([tid], tab, st)
    cat = _load(RESULTS_T021)["evaluation"]["catalogue"]
    idx = select_steps_1_3(cat, {tid: "dev"}, windows)[:a.n]
    t_sel = time.time() - t0
    _init_worker(True)
    timing, errors = [], []
    for i in idx:
        t = time.time()
        data = Data(_W["st"], _W["refs"])
        try:
            follow(data, cat[i], episode_key(cat[i]), _W["gcmt"], _W["gvp"], (X_MM, X2_MM))
        except Exception as e:  # noqa: BLE001
            errors.append("%s: %s" % (type(e).__name__, e))
        timing.append(time.time() - t)
    pop = population(design)
    pw = episode_windows(pop, tab, st)
    t = time.time()
    rows = calibrate(design, pop, pw, cat, None, 1, tiles=[a.injection_tile], limit=2)
    t_cal = time.time() - t
    n_cal = sum(1 for r in rows.values() if r.get("chain"))
    cal_errors = sum(1 for r in rows.values() if (r.get("chain") or {}).get("error"))
    del rows
    t = time.time()
    exposure_tile(tid, tab, st, PRIMARY_DURATIONS, 60)
    t_exp = time.time() - t
    write_json(os.path.join(root, "smoke.json"), {
        "tile": tid, "episodes": len(idx), "seconds_selection": t_sel, "seconds_per_episode": timing,
        "episode_errors": errors, "injections": n_cal, "injection_errors": cal_errors,
        "seconds_calibration": t_cal, "seconds_exposure_60_draws": t_exp})
    print("smoke tile %s: %d episodes, selection %.1f s" % (tid, len(idx), t_sel))
    print("seconds per episode: %s" % ", ".join("%.1f" % x for x in timing))
    print("calibration (%d injections, tile %s): %.1f s" % (n_cal, a.injection_tile, t_cal))
    print("exposure (60 draws): %.1f s" % t_exp)
    print("errors: %d episodes, %d injections" % (len(errors), cal_errors))


# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("--root")
    c.add_argument("--workers", type=int, default=WORKERS)
    c.add_argument("--task-timeout", type=float, default=TASK_TIMEOUT_S)
    r = sub.add_parser("run")
    r.add_argument("--root")
    r.add_argument("--workers", type=int, default=WORKERS)
    s = sub.add_parser("smoke")
    s.add_argument("--root")
    s.add_argument("--tile")
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--injection-tile", default="b22_013")
    rs = sub.add_parser("restate")
    rs.add_argument("--root")
    i = sub.add_parser("inputs")
    i.add_argument("--out")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    {"count": cmd_count, "run": cmd_run, "smoke": cmd_smoke, "inputs": cmd_inputs,
     "restate": cmd_restate}[a.cmd](a)


if __name__ == "__main__":
    main()
