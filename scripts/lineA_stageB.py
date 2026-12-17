#!/usr/bin/env python
"""Line A global run, stage B: full-chain injection and recovery for detector P.

Stage B measures how likely P is to rank a transient of given amplitude,
duration, footprint, source geometry and season, and how often such a signal
survives the attribution of the global census. Synthetic displacements are
added to the daily positions before the station stage, and the whole chain
runs unchanged: station stage, network stage (variant P), tier-2 ranking at
the tile's K, joining into distinct episodes, attribution. Every injected run
is paired with one unperturbed baseline of the same tile.

Design (fixed by `design`, deterministic seed; numbers in the constants below)
  Main job, crossed: amplitude (6 levels, 1 to 32 mm peak 3-D surface
  displacement, plus zero-amplitude copies), ramp duration (3, 10, 30 days),
  footprint (small, medium, large: source size and depth), geometry (Okada
  thrust, Okada strike-slip, Mogi inflation), season (local winter, local
  summer). Every primary and validation tile carries the 54 configurations
  once, each at one amplitude that rotates with the tile, plus 6 zero-amplitude
  injections. Over the 12 primary tiles each configuration meets each amplitude
  twice.
  Control job (contamination): isolated equipment-like steps at one station
  (3, 10, 30 mm), a co-located step at the stations nearest a site (10 mm),
  network upgrades (the same day at a fifth of the core stations, 5 and 15 mm),
  and a network-wide common translation (3 mm, as a step and as a 7-day ramp).
  Response job (descriptive): step, short and long ramp, ramp-and-return,
  logarithmic relaxation and a propagating source (onset moving along strike).
  Loading check (descriptive): NGL loading predictions (NTAL + NTOL + HYDL,
  centre-of-mass frame, as the position series) alone through the same chain.
  Shifted-origin repeat: the tiling moved by half a core in latitude and
  longitude, on a subset chosen by rule.

Sparse rule. At most n = clip(floor(K / 5), 2, 6) injections per run; their
onsets lie at least 365 days apart, and no station lies within the 10 per cent
contour (|u| >= 0.1 of the source's peak) of two injections of one run.

Recovery rule (scored at the census lags 3, 7, 14 on unflagged streams of
covered lags, owned episodes only). A member episode of the injected run is
CHANGED unless the baseline holds an episode of the same lag, pass and stream
whose first and last days each differ by at most the lag, whose station sets
have a Jaccard index of at least 0.5, and whose peak value (peak over u_K
times u_K) differs by at most 10 per cent. A changed member is ATTRIBUTED to
an injection if its span [first - 1.5 lag, last + 1.5 lag] overlaps the
injection's window [t0, t1] and one of its footprint sites lies within 100 km
of one of the injection's core stations (|u| >= 0.25 of the largest station
displacement). An injection is RECOVERED (any) if a distinct episode (joined
as in the census) holds an attributed member; HIGH_OWN if the attributed
members of one such distinct episode alone meet the high-support rule (8
streams of one tile, or the lags 3, 7 and 14 in one tile), so that unchanged
baseline members joined into the same distinct episode lend nothing;
SURVIVING if HIGH_OWN holds for a distinct episode whose census-v2 cause is
"unexplained" (no testable dated label). The borrowed variants (the class of
the whole distinct episode) are reported beside them. An injection is
OCCUPIED if the baseline already holds an eligible episode that meets the same
time and place rule; occupied injections are reported, not fitted. A run whose
unrelated baseline episodes are kept at a share below 0.95 is DISTURBED; its
injections are reported, not fitted.

Null bound. In the measure the injections sample (sources centred within
10 km of a core station at least 100 km inside a run core, onsets uniform over
the station-time of the onset windows), the exposure of population j
(duration, footprint, geometry, amplitude octave) is E_j = sum over the centre
stations of the exposed tiles of their onset-window years times p_tj, and the
bound is the 95 per cent Poisson upper limit of n_j (all surviving episodes
owned by the exposed tiles) divided by E_j, per station-year.

Station-stage reuse. Per tile one overlay directory of hard links to the daily
files serves both the baseline and every injected run, so the station stage's
fingerprint does not change. For a run, the files of the touched stations are
replaced in the overlay by injected copies (read only through
`faultline.lock.load_station_prelock`), their lines in a working copy of the
baseline station output are marked for reprocessing, and P's station-stage
script reruns them alone; afterwards the rows, the done list and the links are
restored from the baseline. A zero-amplitude copy reproduces the station-stage
output bitwise (test).

Locked hold-out: station data are read only through
`faultline.lock.load_station_prelock` with an end on or before 2019-01-01;
loading predictions are read up to the same end and no further; the tier-2
limit is raised only inside `lineA_global.lock_cutoff`. Runs on tiles of the
global tiling are refused unless the registration gate passes (pre-registration
committed, P frozen, stage A finished); before that only smoke runs on tuning
or control regions are possible, with output under D:\\Faultline\\tmp\\stageB.

Subcommands
  design    write the schedule (tiles, injections, runs) from metadata only
  estimate  run time and disk from the schedule and measured rates
  baseline  overlay, station stage, network stage and ranking of a tile
  inject    run the injected runs of a job on a tile (paired with the baseline)
  score     recovery and retention per injection and run
  fit       logistic curves, 50 and 90 per cent amplitudes with bootstrap,
            extrapolation model and its check on the validation tiles
  bound     null bound per population from the fit and the census survivors
  response  recall, timing bias and fragmentation of the response shapes
  loading   loading predictions alone through the chain, matched to the baseline
  shifted   shifted tiling: table, subset, run (gated) and comparison
"""
import argparse
import collections
import contextlib
import csv
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)
from faultline import inject  # noqa: E402
from faultline import lineb_look as lk  # noqa: E402
from faultline import lock  # noqa: E402
from faultline import network_stage as ns  # noqa: E402
from faultline import sources  # noqa: E402
from faultline import tier2 as t2  # noqa: E402
from faultline.io_ngl import Tenv3Series, date_to_mjd, safe_file_name, yymmmdd_to_mjd  # noqa: E402
import lineA_global as lg  # noqa: E402
import lineA_cache as cache  # noqa: E402
import lineA_station_stage as sst  # noqa: E402   (done-list layout of P's station stage; read only)
import lineA_T020 as t20  # noqa: E402
import lineA_tier2 as runner  # noqa: E402

# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

DESIGN_FILE = os.path.join(lg.EXPERIMENT, "stageB_design.json")
RUN_ROOT = os.path.join("D:" + os.sep, "Faultline", "runs", "T021_stageB")
TMP_ROOT = os.path.join("D:" + os.sep, "Faultline", "tmp", "stageB")
LOADING_DIR = os.path.join("D:" + os.sep, "Faultline", "raw", "ngl", "loadpred")
SEED = 20261216

AMPLITUDES_MM = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)   # peak 3-D surface displacement of the source
DURATIONS_D = (3, 10, 30)                          # linear ramp
FOOTPRINTS = ("small", "medium", "large")
GEOMETRIES = ("thrust", "strike_slip", "mogi")
SEASONS = ("winter", "summer")
SOURCE_SIZE_KM = {                                 # faults: (length, width, centroid depth); Mogi: depth
    "thrust": {"small": (20.0, 10.0, 8.0), "medium": (60.0, 30.0, 15.0), "large": (150.0, 60.0, 25.0)},
    "strike_slip": {"small": (20.0, 10.0, 6.0), "medium": (60.0, 20.0, 11.0), "large": (150.0, 40.0, 21.0)},
    "mogi": {"small": 10.0, "medium": 25.0, "large": 60.0}}
THRUST_DIP = 15.0
ZERO_PER_TILE = 6
TRUNC_REL = 0.01          # stations below this share of the source's peak get no signal
NEAR_REL = 0.10           # separation contour of the sparse rule
CORE_REL = 0.25           # core stations: share of the largest station displacement
COMPUTE_KM = 700.0        # stations farther than this from the source get no signal
PLACE_EDGE_KM = 100.0     # source centre at least this far inside the core
PLACE_OFFSET_KM = 10.0    # source centre within this distance of a core station
ONSET_MIN_RECORD_D = 730  # onset at least two years after the centre station's first day
ONSET_END_MARGIN_D = 180  # window end at least this long before the station's last day (or the limit)
SEP_DAYS = 365            # onsets of one run at least this far apart
K_SHARE = 0.2             # injections per run: clip(floor(K * K_SHARE), N_RUN_MIN, N_RUN_MAX)
N_RUN_MIN, N_RUN_MAX = 2, 6
LAT_SPLIT = 30.0          # latitude classes: |core centre| < 30, >= 30 degrees
PRIMARY_PER_STRATUM = 2
VALID_PER_STRATUM = 1
MIN_CENTRES = 5           # a stage-B tile needs this many core stations far enough inside the core
MATCH_KM = lg.JOIN_KM     # 100 km
CHANGE_PEAK_REL = 0.10
CHANGE_JACCARD = 0.5
UNRELATED_DAYS = 90       # baseline episodes this far from every injection window count as unrelated
SCORE_LAGS = lg.PRIMARY_LAGS
BOOT = 1000
RIDGE = 1e-3
HALVINGS = 60             # step halvings per Newton step of the per-tile offset fit (amendment 1)
TILE_BOOT = 200           # bootstrap draws of a tile's own A50
DISTURBED_KEPT = 0.95     # a run keeping a smaller share of its unrelated baseline episodes is disturbed
ZERO_ANCHOR_MM = 8.0      # every zero-amplitude injection shares a run with a nonzero one at least this large
MIN_UNCENSORED_PRIMARY = 8   # an extrapolation needs this many primary tiles with a finite A50
RMSE_LIMIT_LOG2 = 1.0     # the extrapolation is established if the upper end of the RMSE interval is below this
RMSE_CI = 0.90
FIT_OUTCOMES = ("recovered", "high_own", "surviving")           # registered outcomes
BORROWED_OUTCOMES = ("high_borrowed", "surviving_borrowed")     # reported beside them
NULL_OUTCOME = "surviving"                                      # p_tj of the null bound
AMPLITUDE_BANDS_MM = ((1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 16.0), (16.0, 32.0))   # p at the lower edge
NULL_CL = 0.95
NULL_PERCENTILES = (50, 84)   # the 84th percentile is the bound of record
VALIDATION_CI = 0.95          # predicted-count interval of the per-population check on the validation tiles
VALIDATION_SIMS = 4000
REFERENCE_CELL = {"duration": 10, "footprint": "medium", "geometry": "thrust"}   # season averaged

CONTROL_ISOLATED_MM = (3.0, 10.0, 30.0)
CONTROL_COLOCATED_MM = 10.0
CONTROL_COLOCATED_N = 3
CONTROL_UPGRADE_MM = (5.0, 15.0)
CONTROL_UPGRADE_SHARE = 0.2
CONTROL_UPGRADE_MIN = 5
CONTROL_TRANSLATION_MM = 3.0
CONTROL_TRANSLATION_SHAPES = ({"shape": "step"}, {"shape": "ramp", "duration": 7.0})

RESPONSE_AMPLITUDES_MM = (4.0, 16.0)
RESPONSE_REPEATS = 2
RESPONSE_SHAPES = {
    "step": {"shape": "step"},
    "ramp_3": {"shape": "ramp", "duration": 3.0},
    "ramp_30": {"shape": "ramp", "duration": 30.0},
    "pulse": {"shape": "pulse", "duration": 10.0, "hold": 5.0, "return_duration": 10.0},
    "log": {"shape": "log", "tau": 10.0, "t_norm": 60.0},
    "propagating": {"shape": "ramp", "duration": 10.0}}
PROPAGATING_PATCHES = 5
PROPAGATING_DELAY_D = 3.0     # per patch of 12 km: migration of 4 km per day

LOADING_COMPONENTS = ("ntal", "ntol", "hydl")      # `.cm` products: the frame of the position series
LOADING_MODES = ("alone", "corrected")

SHIFT_DLAT = 3.0
SHIFT_FRAC = 0.5              # longitude shift as a share of the band's piece width (3 degrees at the equator)
SHIFT_PER_STRATUM = 2

# measured on the T020 regions (progress logs) and the stage-B smoke on Hawaii (network stage of 95 stations: 49 s):
# station stage with 4 processes, network stage (fixed part and per input station), ranking
RATES = {"station_per_s": (7.0, 15.0), "network_s_base": (35.0, 50.0), "network_s_per_station": (0.035, 0.065),
         "rank_s_base": (15.0, 25.0), "rank_s_per_station": (0.018, 0.03),
         "run_overhead_s": (15.0, 40.0), "station_mb_per_station": 0.55, "network_mb_per_station": 1.37}

EARTH_KM = ns.EARTH_RADIUS_KM
KM_PER_DEG = math.pi * EARTH_KM / 180.0


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _hash_key(*parts):
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def _rng(*parts):
    return np.random.default_rng(int(_hash_key(*parts)[:16], 16))


def _xyz(lat, lon):
    return t2._unit_vectors(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))


def km_between(lat0, lon0, lat, lon):
    """Great-circle distance (km) from one point to many."""
    c = _xyz(np.atleast_1d(lat), np.atleast_1d(lon)) @ _xyz([lat0], [lon0])[0]
    return EARTH_KM * np.arccos(np.clip(c, -1.0, 1.0))


def min_km(lat_a, lon_a, lat_b, lon_b):
    """Smallest distance (km) between two point sets."""
    if not len(lat_a) or not len(lat_b):
        return float("inf")
    c = (_xyz(lat_a, lon_a) @ _xyz(lat_b, lon_b).T).max()
    return float(EARTH_KM * math.acos(max(-1.0, min(1.0, float(c)))))


def edge_km(lat, lon, box):
    """Distance (km) of points inside a box to its nearest edge (latitude edges only for a whole band)."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    d = np.minimum(lat - box[0], box[1] - lat) * KM_PER_DEG
    if not (box[2] == -180.0 and box[3] == 180.0):
        w0 = (lon - box[2]) % 360.0
        w1 = (box[3] - lon) % 360.0
        d = np.minimum(d, np.minimum(w0, w1) * KM_PER_DEG * np.cos(np.radians(lat)))
    return d


def offset_point(lat, lon, east_km, north_km):
    return (lat + north_km / KM_PER_DEG,
            ((lon + east_km / (KM_PER_DEG * max(1e-6, math.cos(math.radians(lat))))) + 180.0) % 360.0 - 180.0)


def months_of(mjd):
    return t20.months_of_mjd(mjd)


def season_months(season, lat):
    winter = t20.WINTER_NORTH if lat >= 0 else t20.WINTER_SOUTH
    summer = t20.WINTER_SOUTH if lat >= 0 else t20.WINTER_NORTH
    return winter if season == "winter" else summer


def n_per_run(k):
    return int(min(N_RUN_MAX, max(N_RUN_MIN, math.floor(k * K_SHARE))))


def _set_arg(cmd, flag, value):
    out = list(cmd)
    i = out.index(flag)
    out[i + 1] = value
    return out


def _dump(obj):
    return json.loads(json.dumps(obj, default=runner._json_default))


def write_json(path, obj):
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, default=runner._json_default)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# sources and time functions of an injection
# ---------------------------------------------------------------------------

def make_source(spec):
    """Source of unit size from a JSON spec: faults with 1 m slip, Mogi with 1e6 m^3."""
    if spec["type"] == "fault":
        return sources.RectangularFault(spec["lat"], spec["lon"], spec["depth_m"], spec["strike"], spec["dip"],
                                        spec["rake"], spec["length_m"], spec["width_m"], 1.0)
    if spec["type"] == "mogi":
        return sources.MogiSource(spec["lat"], spec["lon"], spec["depth_m"], 1.0e6)
    raise ValueError("unknown source type %r" % spec["type"])


def make_time(spec):
    s = spec["shape"]
    if s == "step":
        return inject.Step()
    if s == "ramp":
        return inject.Ramp(float(spec["duration"]))
    if s == "pulse":
        return inject.RampAndReturn(float(spec["duration"]), float(spec.get("hold", 0.0)),
                                    float(spec.get("return_duration", spec["duration"])))
    if s == "log":
        return inject.LogDecay(float(spec["tau"]), float(spec.get("t_norm", 365.25)))
    raise ValueError("unknown time shape %r" % s)


def time_length(spec):
    """Days from onset to the end of the time function's change (window length)."""
    s = spec["shape"]
    if s == "step":
        return 1.0
    if s == "ramp":
        return float(spec["duration"])
    if s == "pulse":
        return float(spec["duration"]) + float(spec.get("hold", 0.0)) + float(spec.get("return_duration",
                                                                                         spec["duration"]))
    if s == "log":
        return float(spec.get("t_norm", 365.25))
    raise ValueError(s)


def source_specs(geometry, footprint, lat, lon, strike, rake_sign=1):
    """[spec] of one main-design source at (lat, lon)."""
    if geometry == "mogi":
        return [{"type": "mogi", "lat": lat, "lon": lon, "depth_m": SOURCE_SIZE_KM["mogi"][footprint] * 1e3}]
    length, width, depth = SOURCE_SIZE_KM[geometry][footprint]
    dip, rake = (THRUST_DIP, 90.0) if geometry == "thrust" else (90.0, 0.0 if rake_sign > 0 else 180.0)
    return [{"type": "fault", "lat": lat, "lon": lon, "depth_m": depth * 1e3, "strike": strike, "dip": dip,
             "rake": rake, "length_m": length * 1e3, "width_m": width * 1e3}]


def propagating_specs(lat, lon, strike, footprint="medium", patches=PROPAGATING_PATCHES):
    """Thrust split along strike into equal patches, ordered along strike."""
    length, width, depth = SOURCE_SIZE_KM["thrust"][footprint]
    sl = length / patches
    se, sn = math.sin(math.radians(strike)), math.cos(math.radians(strike))
    out = []
    for k in range(patches):
        a = (k - (patches - 1) / 2.0) * sl
        plat, plon = offset_point(lat, lon, a * se, a * sn)
        out.append({"type": "fault", "lat": plat, "lon": plon, "depth_m": depth * 1e3, "strike": strike,
                    "dip": THRUST_DIP, "rake": 90.0, "length_m": sl * 1e3, "width_m": width * 1e3})
    return out


def unit_static(specs, lat, lon):
    """Sum of the static displacements (n, 3) in metres of unit-size sources."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    u = np.zeros((len(lat), 3))
    for s in specs:
        u += make_source(s).displacement_at(lat, lon, max_distance_m=None)
    return u


def _extent_km(specs):
    h = 0.0
    for s in specs:
        if s["type"] == "mogi":
            h = max(h, 3.0 * s["depth_m"] / 1e3)
        else:
            h = max(h, s["length_m"] / 2e3 + s["width_m"] / 1e3 + 3.0 * s["depth_m"] / 1e3)
    return h


def static_peak(specs, n=161):
    """Largest 3-D surface displacement (m) of the unit-size sources: grid search and one refinement."""
    lat0 = float(np.mean([s["lat"] for s in specs]))
    lon0 = float(np.degrees(np.arctan2(np.mean([math.sin(math.radians(s["lon"])) for s in specs]),
                                       np.mean([math.cos(math.radians(s["lon"])) for s in specs]))))
    half = _extent_km(specs) + 5.0
    best, ce, cn = 0.0, 0.0, 0.0
    for span in (half, 4.0 * half / (n - 1)):
        x = np.linspace(-span, span, n)
        e, nn = np.meshgrid(x + ce, x + cn)
        pla = lat0 + nn.ravel() / KM_PER_DEG
        plo = lon0 + e.ravel() / (KM_PER_DEG * math.cos(math.radians(lat0)))
        m = np.linalg.norm(unit_static(specs, pla, plo), axis=1)
        i = int(np.argmax(m))
        if m[i] > best:
            best, ce, cn = float(m[i]), float(e.ravel()[i]), float(nn.ravel()[i])
    return best


def injection_signal(inj, lat, lon, mjd):
    """Displacement (n_days, 3) in metres (east, north, up) of one injection at one station."""
    mjd = np.asarray(mjd, dtype=np.int64)
    out = np.zeros((len(mjd), 3))
    amp = float(inj["amplitude_mm"]) / 1e3
    kind = inj["kind"]
    if kind == "source":
        for comp in inj["components"]:
            u = unit_static([comp["source"]], [lat], [lon])[0] / float(inj["norm_m"])
            f = make_time(comp["time"]).daily(mjd, float(inj["t0"]) + float(comp.get("delay_d", 0.0)))
            out += amp * np.asarray(f, float)[:, None] * u[None, :]
    elif kind == "steps":
        raise ValueError("step injections are per station: use station_signal")
    elif kind == "translation":
        x = np.asarray(inj["vector_xyz_mm"], float) / 1e3
        la, lo = math.radians(lat), math.radians(lon)
        enu = np.array([-math.sin(lo) * x[0] + math.cos(lo) * x[1],
                        -math.sin(la) * math.cos(lo) * x[0] - math.sin(la) * math.sin(lo) * x[1] + math.cos(la) * x[2],
                        math.cos(la) * math.cos(lo) * x[0] + math.cos(la) * math.sin(lo) * x[1] + math.sin(la) * x[2]])
        f = make_time(inj["time"]).daily(mjd, float(inj["t0"]))
        out += np.asarray(f, float)[:, None] * enu[None, :]
    else:
        raise ValueError(kind)
    return out


def station_signal(inj, station, lat, lon, mjd):
    if inj["kind"] == "steps":
        v = inj["vectors"].get(station)
        if v is None:
            return np.zeros((len(mjd), 3))
        f = make_time(inj["time"]).daily(np.asarray(mjd, np.int64), float(inj["t0"]))
        return np.asarray(f, float)[:, None] * (np.asarray(v, float) / 1e3)[None, :]
    return injection_signal(inj, lat, lon, mjd)


def footprint_sets(inj, names, lat, lon):
    """(touched, near, core) station names of an injection; amplitude-invariant (relative contours)."""
    names = np.asarray(names)
    if inj["kind"] == "steps":
        st = sorted(inj["vectors"])
        return st, st, st
    if inj["kind"] == "translation":
        st = sorted(names.tolist())
        return st, st, st
    c = inj["components"]
    clat = float(np.mean([x["source"]["lat"] for x in c]))
    clon = float(np.mean([x["source"]["lon"] for x in c]))
    sel = np.flatnonzero(km_between(clat, clon, lat, lon) <= COMPUTE_KM)
    if not len(sel):
        return [], [], []
    mag = np.linalg.norm(unit_static([x["source"] for x in c], lat[sel], lon[sel]), axis=1) / float(inj["norm_m"])
    touched = sel[mag >= TRUNC_REL]
    near = sel[mag >= NEAR_REL]
    core = sel[mag >= CORE_REL * mag.max()] if mag.max() > 0 else sel[:0]
    return sorted(names[touched].tolist()), sorted(names[near].tolist()), sorted(names[core].tolist())


# ---------------------------------------------------------------------------
# tiles: strata, selection by rule, covariates
# ---------------------------------------------------------------------------

def tile_stratum(row):
    lat = 0.5 * (row["core"][0] + row["core"][1])
    return int(lg.density_stratum(row["stations_counted"])), int(abs(lat) >= LAT_SPLIT)


class Stations:
    """Station positions and data spans before the limit (quality table; metadata only)."""

    def __init__(self, names, lat, lon, first, end, years, noise_h=None, noise_u=None):
        self.names = np.asarray(names)
        self.lat, self.lon = np.asarray(lat, float), np.asarray(lon, float)
        self.first, self.end, self.years = np.asarray(first), np.asarray(end), np.asarray(years, float)
        self.noise_h = noise_h if noise_h is not None else np.full(len(self.names), np.nan)
        self.noise_u = noise_u if noise_u is not None else np.full(len(self.names), np.nan)
        self.index = {str(n): i for i, n in enumerate(self.names)}

    @classmethod
    def load(cls, quality=None):
        quality = quality or runner.QUALITY
        names, lat, lon, first, end, years = t2.read_station_spans(quality)
        res = {}
        with open(quality, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    res[r["station"]] = (math.hypot(float(r["pre_res_e_mm"]), float(r["pre_res_n_mm"])),
                                         float(r["pre_res_u_mm"]))
                except (KeyError, ValueError):
                    pass
        nh = np.array([res.get(str(n), (np.nan, np.nan))[0] for n in names])
        nu = np.array([res.get(str(n), (np.nan, np.nan))[1] for n in names])
        return cls(names, lat, lon, first, end, years, nh, nu)

    def subset(self, idx):
        idx = np.asarray(idx, dtype=int)
        return Stations(self.names[idx], self.lat[idx], self.lon[idx], self.first[idx], self.end[idx],
                        self.years[idx], self.noise_h[idx], self.noise_u[idx])


def centre_candidates(st, core, edge=PLACE_EDGE_KM):
    inside = lg.in_box(st.lat, st.lon, core) & ((st.end - st.first) >= t2.MIN_YEARS * 365)
    idx = np.flatnonzero(inside)
    if edge > 0:
        idx = idx[edge_km(st.lat[idx], st.lon[idx], core) >= edge]
    return idx


def tile_covariates(row, st):
    """Covariates of the extrapolation model (metadata only)."""
    core = lg.in_box(st.lat, st.lon, row["core"]) & ((st.end - st.first) >= t2.MIN_YEARS * 365)
    idx = np.flatnonzero(core)
    e = row["ext"]
    width = ((e[3] - e[2]) % 360.0) if e[2] > e[3] else (e[3] - e[2])
    area = (KM_PER_DEG ** 2 * width * (math.sin(math.radians(e[1])) - math.sin(math.radians(e[0])))
            * 180.0 / math.pi)
    spacing = None
    if len(idx) >= 2:
        x = _xyz(st.lat[idx], st.lon[idx])
        c = x @ x.T
        np.fill_diagonal(c, -1.0)
        spacing = float(np.median(EARTH_KM * np.arccos(np.clip(c.max(axis=1), -1.0, 1.0))))
    nh = st.noise_h[idx]
    return {"density_per_1e4_km2": row["stations_counted"] / area * 1e4, "spacing_km": spacing,
            "noise_h_mm": float(np.nanmedian(nh)) if np.isfinite(nh).any() else None,
            "span_years": float(np.median(st.years[idx])) if len(idx) else None,
            "core_stations": int(len(idx)), "input_stations": row.get("input_stations")}


def select_tiles(tab, st, seed=SEED, primary=PRIMARY_PER_STRATUM, valid=VALID_PER_STRATUM):
    """Primary and validation tiles: per stratum (density x latitude class) the run tiles with at least
    MIN_CENTRES centre candidates in the order of sha256(seed, tile id); the first `primary` are primary,
    the next `valid` validation. Returns {tid: {"role", "stratum", "order"}} and the count per stratum."""
    by = collections.defaultdict(list)
    for tid, row in tab.items():
        if not row.get("run"):
            continue
        if len(centre_candidates(st, row["core"])) < MIN_CENTRES:
            continue
        by[tile_stratum(row)].append(tid)
    out, available = {}, {}
    for s in sorted(by):
        order = sorted(by[s], key=lambda t: _hash_key(seed, "tile", t))
        available["%d_%d" % s] = len(order)
        for i, tid in enumerate(order[:primary + valid]):
            out[tid] = {"role": "primary" if i < primary else "validation", "stratum": list(s), "order": i}
    return out, available


def tile_roles(sel):
    """Control, response and loading tiles among the selected tiles, by rule."""
    prim = sorted([t for t, v in sel.items() if v["role"] == "primary"], key=lambda t: (sel[t]["stratum"],
                                                                                         sel[t]["order"]))
    control = [t for t in prim if sel[t]["order"] == 0]
    response = [t for t in control if tuple(sel[t]["stratum"]) in ((2, 1), (1, 0))]
    return control, response


# ---------------------------------------------------------------------------
# placement, packing and the schedule
# ---------------------------------------------------------------------------

def onset_window(first, end, length, cutoff):
    """(lo, hi) of the onset days of a station (arrays allowed): from two years after its first day (and after
    the grid origin) to its last day before the limit minus the length and ONSET_END_MARGIN_D."""
    lo = np.maximum(np.asarray(first) + ONSET_MIN_RECORD_D, sst.ss.GRID_ORIGIN_MJD + ONSET_MIN_RECORD_D)
    hi = np.minimum(np.asarray(end), cutoff) - length - ONSET_END_MARGIN_D
    return lo, hi


def window_years(st, idx, length, cutoff):
    """Onset-window years of stations idx (the station-time the placement samples)."""
    idx = np.asarray(idx, dtype=int)
    lo, hi = onset_window(st.first[idx], st.end[idx], length, cutoff)
    return np.maximum(0.0, (hi - lo).astype(float)) / 365.25


def draw_onset(rng, first, end, length, season, lat, cutoff):
    lo, hi = onset_window(first, end, length, cutoff)
    lo, hi = int(lo), int(hi)
    if hi <= lo:
        return None
    days = np.arange(lo, hi)
    if season is not None:
        days = days[np.isin(months_of(days), season_months(season, lat))]
    if not len(days):
        return None
    return int(days[rng.integers(len(days))])


def place(rng, st, cand, length, season, cutoff, tries=200):
    """(centre index, onset, lat, lon) of a source: a candidate core station drawn with probability
    proportional to its onset-window length (so that onsets are uniform over the candidates' station-time, the
    measure of the null bound), an onset in the season, the centre moved by up to PLACE_OFFSET_KM."""
    cand = np.asarray(cand, dtype=int)
    w = window_years(st, cand, length, cutoff)
    if not len(cand) or w.sum() <= 0:
        return None
    w = w / w.sum()
    for _ in range(tries):
        i = int(cand[rng.choice(len(cand), p=w)])
        t0 = draw_onset(rng, int(st.first[i]), int(st.end[i]), length, season, float(st.lat[i]), cutoff)
        if t0 is None:
            continue
        r = PLACE_OFFSET_KM * math.sqrt(rng.uniform())
        a = rng.uniform(0, 2 * math.pi)
        lat, lon = offset_point(float(st.lat[i]), float(st.lon[i]), r * math.sin(a), r * math.cos(a))
        return i, t0, lat, lon
    return None


def finish_source(inj, st, comps, cutoff):
    inj["kind"] = "source"
    inj["components"] = comps
    inj["norm_m"] = static_peak([c["source"] for c in comps])
    inj["t1"] = float(inj["t0"]) + max(float(c.get("delay_d", 0.0)) + time_length(c["time"]) for c in comps)
    return _with_sets(inj, st)


def _with_sets(inj, st):
    touched, near, core = footprint_sets(inj, st.names, st.lat, st.lon)
    inj["n_touched"], inj["n_near"] = len(touched), len(near)
    inj["_near"] = set(near)
    inj["core"] = [[n, round(float(st.lat[st.index[n]]), 5), round(float(st.lon[st.index[n]]), 5)] for n in core]
    return inj


def main_injections(tid, row, st, ordinal, cutoff, seed=SEED, edge=PLACE_EDGE_KM):
    """The 54 configurations of the crossed design, each at one amplitude ((cell + ordinal) mod 6), and
    ZERO_PER_TILE zero-amplitude copies."""
    rng = _rng(seed, "main", tid)
    cand = centre_candidates(st, row["core"], edge)
    cells = [{"duration": d, "footprint": f, "geometry": g, "season": s}
             for d in DURATIONS_D for f in FOOTPRINTS for g in GEOMETRIES for s in SEASONS]
    plan = [(c, AMPLITUDES_MM[(i + ordinal) % len(AMPLITUDES_MM)]) for i, c in enumerate(cells)]
    plan += [(cells[(9 * j + ordinal) % len(cells)], 0.0) for j in range(ZERO_PER_TILE)]
    out = []
    for j, (cell, amp) in enumerate(plan):
        p = place(rng, st, cand, cell["duration"], cell["season"], cutoff)
        if p is None:
            continue
        i, t0, lat, lon = p
        strike = float(rng.uniform(0.0, 360.0))
        sign = 1 if rng.uniform() < 0.5 else -1
        comps = [{"source": s, "time": {"shape": "ramp", "duration": float(cell["duration"])}, "delay_d": 0.0}
                 for s in source_specs(cell["geometry"], cell["footprint"], lat, lon, strike, sign)]
        inj = {"id": "main_%s_%03d" % (tid, j), "job": "main", "tile": tid, "cell": cell, "amplitude_mm": amp,
               "t0": t0, "centre_station": str(st.names[i]), "lat": lat, "lon": lon, "strike": strike}
        out.append(finish_source(inj, st, comps, cutoff))
    return out


def control_injections(tid, row, st, cutoff, inputs=None, seed=SEED, edge=PLACE_EDGE_KM):
    rng = _rng(seed, "control", tid)
    cand = centre_candidates(st, row["core"], edge)
    core_idx = np.flatnonzero(lg.in_box(st.lat, st.lon, row["core"]))
    out = []

    def vec(a):
        az = rng.uniform(0, 2 * math.pi)
        s = 1.0 if rng.uniform() < 0.5 else -1.0
        h = a / math.sqrt(2.0)
        return [round(h * math.sin(az), 4), round(h * math.cos(az), 4), round(s * h, 4)]

    def onset(idx):
        for _ in range(200):
            i = int(idx[rng.integers(len(idx))])
            t0 = draw_onset(rng, int(st.first[i]), int(st.end[i]), 1.0, None, float(st.lat[i]), cutoff)
            if t0 is not None:
                return i, t0
        return None

    for j, a in enumerate(CONTROL_ISOLATED_MM):
        p = onset(cand)
        if p:
            name = str(st.names[p[0]])
            out.append({"id": "control_%s_iso%d" % (tid, j), "control": "isolated_step", "amplitude_mm": a,
                        "kind": "steps", "time": {"shape": "step"}, "t0": p[1], "t1": p[1] + 1.0,
                        "vectors": {name: vec(a)}})
    p = onset(cand)
    if p:
        d = km_between(float(st.lat[p[0]]), float(st.lon[p[0]]), st.lat, st.lon)
        near = np.argsort(d)[:CONTROL_COLOCATED_N]
        v = vec(CONTROL_COLOCATED_MM)
        out.append({"id": "control_%s_coloc" % tid, "control": "colocated_step", "amplitude_mm": CONTROL_COLOCATED_MM,
                    "kind": "steps", "time": {"shape": "step"}, "t0": p[1], "t1": p[1] + 1.0,
                    "vectors": {str(st.names[k]): v for k in near}})
    used = set()
    for j, a in enumerate(CONTROL_UPGRADE_MM):
        p = onset(cand)
        if not p:
            continue
        t0 = p[1]
        live = [k for k in core_idx if st.first[k] <= t0 - 365 and st.end[k] >= t0 + 365 and k not in used]
        m = max(CONTROL_UPGRADE_MIN, int(round(CONTROL_UPGRADE_SHARE * len(core_idx))))
        pick = sorted(rng.choice(live, size=min(m, len(live)), replace=False).tolist()) if live else []
        used.update(pick)
        out.append({"id": "control_%s_upg%d" % (tid, j), "control": "network_upgrade", "amplitude_mm": a,
                    "kind": "steps", "time": {"shape": "step"}, "t0": t0, "t1": t0 + 1.0,
                    "vectors": {str(st.names[k]): vec(a) for k in pick}})
    for j, shape in enumerate(CONTROL_TRANSLATION_SHAPES):
        p = onset(cand)
        if not p:
            continue
        x = rng.normal(size=3)
        x = x / np.linalg.norm(x) * CONTROL_TRANSLATION_MM
        out.append({"id": "control_%s_trans%d" % (tid, j), "control": "translation_" + shape["shape"],
                    "amplitude_mm": CONTROL_TRANSLATION_MM, "kind": "translation", "time": dict(shape),
                    "t0": p[1], "t1": p[1] + time_length(shape), "vector_xyz_mm": [round(float(v), 4) for v in x]})
    n_inputs = int(row.get("input_stations") or len(st.names)) if inputs is None else len(inputs)
    for inj in out:
        inj["job"], inj["tile"] = "control", tid
        if inj["kind"] == "translation":
            inj["n_touched"] = inj["n_near"] = n_inputs
            inj["_near"] = {"*"}
            inj["core"] = "all"
        else:
            _with_sets(inj, st)
    return out


def response_injections(tid, row, st, cutoff, seed=SEED, edge=PLACE_EDGE_KM):
    rng = _rng(seed, "response", tid)
    cand = centre_candidates(st, row["core"], edge)
    out = []
    j = 0
    for name, shape in RESPONSE_SHAPES.items():
        for amp in RESPONSE_AMPLITUDES_MM:
            for rep in range(RESPONSE_REPEATS):
                patches = PROPAGATING_PATCHES if name == "propagating" else 1
                length = time_length(shape) + (patches - 1) * PROPAGATING_DELAY_D
                p = place(rng, st, cand, length, None, cutoff)
                if p is None:
                    continue
                i, t0, lat, lon = p
                strike = float(rng.uniform(0.0, 360.0))
                if name == "propagating":
                    comps = [{"source": s, "time": dict(shape), "delay_d": k * PROPAGATING_DELAY_D}
                             for k, s in enumerate(propagating_specs(lat, lon, strike))]
                else:
                    comps = [{"source": s, "time": dict(shape), "delay_d": 0.0}
                             for s in source_specs("thrust", "medium", lat, lon, strike)]
                inj = {"id": "response_%s_%03d" % (tid, j), "job": "response", "tile": tid, "shape": name,
                       "amplitude_mm": amp, "t0": t0, "centre_station": str(st.names[i]), "lat": lat, "lon": lon,
                       "strike": strike}
                out.append(finish_source(inj, st, comps, cutoff))
                j += 1
    return out


def compatible(a, b, sep_days=SEP_DAYS):
    if abs(float(a["t0"]) - float(b["t0"])) < sep_days:
        return False
    if "*" in a["_near"] or "*" in b["_near"]:
        return False
    return not (a["_near"] & b["_near"])


def _amp(inj):
    return float(inj.get("amplitude_mm") or 0.0)


def pack(injs, n_max, seed=SEED, key="", sep_days=SEP_DAYS, anchor_mm=ZERO_ANCHOR_MM):
    """First-fit packing of injections (in a seeded order) into runs under the sparse rule. Zero-amplitude
    injections (cross-talk checks) are placed first, one per run; then the injections of at least anchor_mm
    fill those runs first (one anchor per zero run), so that every zero injection shares a run with a large
    nonzero one where the sparse rule allows; then the rest by plain first fit."""
    order = sorted(range(len(injs)), key=lambda i: _hash_key(seed, "pack", key, injs[i]["id"]))
    zero = [i for i in order if _amp(injs[i]) == 0.0 and injs[i].get("kind", "source") == "source"]
    anchors = [i for i in order if _amp(injs[i]) >= anchor_mm and i not in zero]
    rest = [i for i in order if i not in zero and i not in anchors]
    runs = [[i] for i in zero]
    has_anchor = [False] * len(runs)

    def fits(i, r):
        return len(r) < n_max and all(compatible(injs[i], injs[k], sep_days) for k in r)

    for i in anchors:
        for j, r in enumerate(runs):
            if j < len(zero) and not has_anchor[j] and fits(i, r):
                r.append(i)
                has_anchor[j] = True
                break
        else:
            for r in runs:
                if fits(i, r):
                    r.append(i)
                    break
            else:
                runs.append([i])
    for i in rest:
        for r in runs:
            if fits(i, r):
                r.append(i)
                break
        else:
            runs.append([i])
    return [[injs[i] for i in r] for r in runs]


def zero_pairing(runs, anchor_mm=ZERO_ANCHOR_MM):
    """(zero-amplitude injections, those sharing their run with a nonzero injection of at least anchor_mm)."""
    n = paired = 0
    for r in runs:
        injs = r["injections"] if isinstance(r, dict) else r
        z = sum(1 for i in injs if _amp(i) == 0.0)
        n += z
        if z and any(_amp(i) >= anchor_mm for i in injs):
            paired += z
    return n, paired


def check_sparse(run, n_max, sep_days=SEP_DAYS):
    """None if a run obeys the sparse rule, else the reason."""
    if len(run) > n_max:
        return "%d injections, more than %d" % (len(run), n_max)
    for a in range(len(run)):
        for b in range(a + 1, len(run)):
            if not compatible(run[a], run[b], sep_days):
                return "%s and %s too close" % (run[a]["id"], run[b]["id"])
    return None


def make_runs(job, tid, injs, k, seed=SEED):
    runs = pack(injs, n_per_run(k), seed, key=job + tid)
    out = []
    for i, r in enumerate(runs):
        bad = check_sparse(r, n_per_run(k))
        if bad:
            raise AssertionError(bad)
        out.append({"run_id": "%s_%s_%03d" % (job, tid, i), "job": job, "tile": tid,
                    "injections": [{kk: v for kk, v in inj.items() if not kk.startswith("_")} for inj in r]})
    return out


def build_design(tab, st, cutoff=lock.LOCK_MJD, seed=SEED, tiles_only=None):
    """The whole schedule from the tile table and the station metadata."""
    sel, available = select_tiles(tab, st, seed)
    if tiles_only is not None:
        sel = {t: v for t, v in sel.items() if t in tiles_only}
    control, response = tile_roles(sel)
    prim = sorted([t for t in sel if sel[t]["role"] == "primary"], key=lambda t: (sel[t]["stratum"], sel[t]["order"]))
    valid = sorted([t for t in sel if sel[t]["role"] == "validation"], key=lambda t: sel[t]["stratum"])
    jobs = {"main": {}, "control": {}, "response": {}}
    tiles_out = {}
    for ordinal, tid in enumerate(prim + valid):
        row = tab[tid]
        injs = main_injections(tid, row, st, ordinal if tid in prim else ordinal - len(prim), cutoff, seed)
        jobs["main"][tid] = make_runs("main", tid, injs, row["K"], seed)
        if tid in control:
            jobs["control"][tid] = make_runs("control", tid, control_injections(tid, row, st, cutoff, seed=seed),
                                             row["K"], seed)
        if tid in response:
            jobs["response"][tid] = make_runs("response", tid, response_injections(tid, row, st, cutoff, seed),
                                              row["K"], seed)
        tiles_out[tid] = dict(sel[tid], K=row["K"], input_stations=row["input_stations"], passes=row["passes"],
                              core=row["core"], ext=row["ext"], not_blind=row["not_blind"],
                              blind=not row["not_blind"], covariates=tile_covariates(row, st))
    loading = []
    for d in range(3):
        c = [t for t in prim if sel[t]["stratum"][0] == d]
        if c:
            loading.append(min(c, key=lambda t: (tab[t]["input_stations"], t)))
    return {"settings": design_settings(seed), "strata_available": available, "tiles": tiles_out,
            "control_tiles": control, "response_tiles": response, "loading_tiles": loading, "jobs": jobs,
            "counts": design_counts(jobs), "exposure_tiles": exposure_table(tab, st, cutoff)}


def exposure_table(tab, st, cutoff=lock.LOCK_MJD, edge=PLACE_EDGE_KM):
    """Per run tile (metadata only): the number of centre stations (the placement's candidates), their
    onset-window years per ramp duration (the exposure measure of the null bound) and the covariates of the
    extrapolation model."""
    out = {}
    for tid, row in sorted(tab.items()):
        if not row.get("run"):
            continue
        cand = centre_candidates(st, row["core"], edge)
        out[tid] = {"centres": int(len(cand)), "K": row["K"],
                    "window_years": {str(d): round(float(window_years(st, cand, d, cutoff).sum()), 3)
                                     for d in DURATIONS_D},
                    "covariates": tile_covariates(row, st)}
    return out


def design_settings(seed=SEED):
    return {"seed": seed, "amplitudes_mm": list(AMPLITUDES_MM), "durations_d": list(DURATIONS_D),
            "footprints": list(FOOTPRINTS), "geometries": list(GEOMETRIES), "seasons": list(SEASONS),
            "source_size_km": SOURCE_SIZE_KM, "thrust_dip": THRUST_DIP, "zero_per_tile": ZERO_PER_TILE,
            "trunc_rel": TRUNC_REL, "near_rel": NEAR_REL, "core_rel": CORE_REL, "compute_km": COMPUTE_KM,
            "place_edge_km": PLACE_EDGE_KM, "place_offset_km": PLACE_OFFSET_KM,
            "onset_min_record_d": ONSET_MIN_RECORD_D, "onset_end_margin_d": ONSET_END_MARGIN_D,
            "sep_days": SEP_DAYS, "k_share": K_SHARE, "n_run": [N_RUN_MIN, N_RUN_MAX], "lat_split": LAT_SPLIT,
            "density_strata": list(lg.DENSITY_STRATA), "primary_per_stratum": PRIMARY_PER_STRATUM,
            "validation_per_stratum": VALID_PER_STRATUM, "min_centres": MIN_CENTRES, "match_km": MATCH_KM,
            "change_peak_rel": CHANGE_PEAK_REL, "change_jaccard": CHANGE_JACCARD, "score_lags": list(SCORE_LAGS),
            "unrelated_days": UNRELATED_DAYS, "boot": BOOT, "tile_boot": TILE_BOOT, "ridge": RIDGE,
            "reference_cell": REFERENCE_CELL, "disturbed_kept_share": DISTURBED_KEPT,
            "zero_anchor_mm": ZERO_ANCHOR_MM, "fit_outcomes": list(FIT_OUTCOMES),
            "borrowed_outcomes": list(BORROWED_OUTCOMES),
            "extrapolation": {"covariates": list(COVARIATES), "log_covariates": list(LOG_COVARIATES),
                              "min_uncensored_primary": MIN_UNCENSORED_PRIMARY,
                              "censoring": "no success: A50 above %g mm; all successes: A50 below %g mm"
                                           % (AMPLITUDES_MM[-1], AMPLITUDES_MM[0]),
                              "rmse_ci": RMSE_CI, "rmse_limit_log2": RMSE_LIMIT_LOG2,
                              "amplitude_ladder": "fixed; not extended after results"},
            "null_bound": {"outcome": NULL_OUTCOME, "amplitude_bands_mm": [list(b) for b in AMPLITUDE_BANDS_MM],
                           "p_at": "lower band edge", "cl": NULL_CL, "percentiles": list(NULL_PERCENTILES),
                           "bound_of_record_percentile": NULL_PERCENTILES[-1],
                           "measure": "sources centred within %g km of a core station at least %g km inside a "
                                      "run core; onsets uniform over the onset-window station-time; per "
                                      "station-year; the outer band of the core is excluded"
                                      % (PLACE_OFFSET_KM, PLACE_EDGE_KM),
                           "n": "all surviving high-support episodes owned by the exposed tiles",
                           "extrapolation_error": "one common normal shift per draw with sd = validation RMSE",
                           "validation_ci": VALIDATION_CI, "validation_sims": VALIDATION_SIMS},
            "control": {"isolated_mm": CONTROL_ISOLATED_MM, "colocated_mm": CONTROL_COLOCATED_MM,
                        "colocated_n": CONTROL_COLOCATED_N, "upgrade_mm": CONTROL_UPGRADE_MM,
                        "upgrade_share": CONTROL_UPGRADE_SHARE, "translation_mm": CONTROL_TRANSLATION_MM,
                        "translation_shapes": CONTROL_TRANSLATION_SHAPES},
            "response": {"amplitudes_mm": RESPONSE_AMPLITUDES_MM, "repeats": RESPONSE_REPEATS,
                         "shapes": RESPONSE_SHAPES, "patches": PROPAGATING_PATCHES,
                         "delay_d": PROPAGATING_DELAY_D},
            "loading_components": list(LOADING_COMPONENTS)}


def design_counts(jobs):
    out = {}
    for job, by in jobs.items():
        runs = [r for rs in by.values() for r in rs]
        injs = [i for r in runs for i in r["injections"]]
        z, paired = zero_pairing(runs)
        out[job] = {"tiles": len(by), "runs": len(runs), "injections": len(injs), "zero": z,
                    "zero_paired_with_8mm_or_more": paired}
    return out


# ---------------------------------------------------------------------------
# run context, gate and file layout
# ---------------------------------------------------------------------------

SMOKE_REGIONS = tuple(t2.REGIONS) + tuple(lg.SMOKE_CONTROLS)


class Context:
    """One tile (or smoke region) of stage B: boxes, K, passes, station list, date limit, folders."""

    def __init__(self, tid, core, ext, k, passes, names, end_date, root, token, daily_dir=lock.DEFAULT_DAILY_DIR,
                 smoke=False):
        self.tid, self.core, self.ext, self.k, self.passes = tid, tuple(core), tuple(ext), int(k), tuple(passes)
        self.names = list(names)
        self.end_date = end_date
        self.end_mjd = date_to_mjd(dt.date.fromisoformat(end_date))
        lock.check_range(None, self.end_mjd)
        self.root, self.token, self.daily_dir, self.smoke = root, token, daily_dir, smoke
        self.verify, self.verify_seed = cache.VERIFY_PERCENT, cache.VERIFY_SEED

    def cutoff(self):
        if self.end_mjd == lock.LOCK_MJD:
            return lg.lock_cutoff()
        if self.end_mjd != t2.CUTOFF_MJD:
            raise lk.GateError("the date limit is neither the lock nor the tier-2 default")
        return contextlib.nullcontext()

    def path(self, *parts):
        return os.path.join(self.root, self.tid, *parts)

    @property
    def overlay(self):
        return self.path("daily")

    @property
    def base_station(self):
        return self.path("station_base")

    @property
    def work_station(self):
        return self.path("station_work")

    def station_list(self):
        return self.path("stations.txt")


def registered_design_sha(reg):
    """sha256 of the stage-B design in the inputs file (`files.stageB_design`, written by
    `lineA_global.registered_files`), else None."""
    return ((reg.get("files") or {}).get("stageB_design") or {}).get("sha256")


def registered_token(design_path=DESIGN_FILE):
    """Gate of a run on tiles of the global tiling: the T021 pre-registration and inputs committed and pushed,
    the stage-B design committed with them, P unchanged, stage A finished. Raises GateError otherwise."""
    for rel in (lg.PREREG_MD, lg.PREREG_INPUTS):
        if not os.path.exists(os.path.join(REPO, rel)):
            raise lk.GateError("%s does not exist: stage B on tiles runs only as the registered companion "
                               "of T021" % rel)
    with open(os.path.join(REPO, lg.PREREG_INPUTS), encoding="utf-8") as f:
        reg = json.load(f)
    rel_design = os.path.relpath(design_path, REPO).replace(os.sep, "/")
    token = lk.git_gate(REPO, [lg.PREREG_MD, lg.PREREG_INPUTS, rel_design], code_commit=reg.get("code_commit"),
                        require_remote=True)
    t20.check_p_frozen(reg["code_commit"])
    lg.check_execution(reg, token)
    if registered_design_sha(reg) != lk.sha256_file(design_path):
        raise lk.GateError("the inputs file does not register this stage-B design")
    if not lk.RunLog(lg.RUN_LOG).has_result():
        raise lk.GateError("stage B runs after stage A; the stage-A run log has no result")
    return token


def smoke_context(region, root=TMP_ROOT):
    """A tuning region (data before 2018) or the quiet control (data before 2019); output under TMP_ROOT."""
    if region not in SMOKE_REGIONS:
        raise lk.GateError("smoke runs only on %s" % ", ".join(SMOKE_REGIONS))
    if not os.path.abspath(root).lower().startswith(os.path.abspath(TMP_ROOT).lower()):
        raise lk.GateError("smoke output must lie under %s" % TMP_ROOT)
    token = lk.GateToken("smoke-stageB-%s" % region, {}, {})
    if region in t2.REGIONS:
        with open(runner.K_FILE, encoding="utf-8") as f:
            k = int(json.load(f)["regions"][region]["K"])
        names = sst.read_station_list(runner.station_list_path(region))
        box = t2.REGIONS[region]
        return Context(region, box, box, k, runner.PASSES[region], names, "2018-01-01", root, token, smoke=True)
    with open(t20.K_FILE, encoding="utf-8") as f:
        k = int(json.load(f)["regions"][region]["K"])
    names = sst.read_station_list(t20.station_list_path(region))
    box = t20.REGIONS[region]
    return Context(region, box, box, k, t20.PASSES[region], names, lg.END_DATE, root, token, smoke=True)


def tile_context(tid, design, root=RUN_ROOT, design_path=DESIGN_FILE,
                 verify=cache.VERIFY_PERCENT, seed=cache.VERIFY_SEED):
    """A tile of the stage-B design; only after the registration gate."""
    if tid not in design["tiles"]:
        raise lk.GateError("%s is not a stage-B tile" % tid)
    token = registered_token(design_path)
    audit = cache.Audit(verify, seed, tid)
    tab, lists = lg.check_tiles(audit)
    row = tab[tid]
    names = [x.split("#", 1)[0].split()[0] for x in lists[tid].splitlines() if x.split("#", 1)[0].split()]
    ctx = Context(tid, row["core"], row["ext"], row["K"], row["passes"], names, lg.END_DATE, root, token)
    ctx.verify, ctx.verify_seed = verify, seed
    _progress(ctx, "tile cache " + json.dumps(audit.summary()))
    return ctx


def context_from_args(a, design=None):
    if getattr(a, "smoke", None):
        ctx = smoke_context(a.smoke, a.root or TMP_ROOT)
        ctx.verify, ctx.verify_seed = a.verify, a.verify_seed
        return ctx
    if not getattr(a, "tile", None):
        raise SystemExit("--tile or --smoke is required")
    return tile_context(a.tile, design or load_design(a.design), a.root or RUN_ROOT, a.design,
                        a.verify, a.verify_seed)


def load_design(path=None):
    with open(path or DESIGN_FILE, encoding="utf-8") as f:
        return json.load(f)


def commands(ctx, station_out, net_out=None, run_id="baseline"):
    """P's station-stage command (on the tile's overlay directory) and network-stage command."""
    st, nw = t20.stage_commands(ctx.tid, out=ctx.root, end=ctx.end_date, station_list=ctx.station_list(),
                                box=ctx.ext, passes=ctx.passes)
    st = _set_arg(st, "--out", station_out) + ["--daily-dir", ctx.overlay]
    nw = _set_arg(_set_arg(nw, "--run", os.path.join(station_out, "d2")), "--out", net_out or "")
    if ctx.daily_dir != lock.DEFAULT_DAILY_DIR:
        if not ctx.smoke:
            raise lk.GateError("registered tiles require the registered daily directory")
        return st, nw
    return lg.accelerated_commands(st, nw, ctx.tid + "/" + run_id, ctx.verify, ctx.verify_seed,
                                   injected=station_out == ctx.work_station)


def _run_logged(cmd, logf):
    if os.path.exists(logf):
        os.remove(logf)
    t20._subprocess(cmd, logf)


# ---------------------------------------------------------------------------
# overlay directory and injected files (station data only through the lock)
# ---------------------------------------------------------------------------

def build_overlay(daily_dir, overlay, names):
    """Hard links to the daily files of `names` and an index with the four columns the station stage reads.
    Falls back to copies if the file system refuses links. Returns the number of links made."""
    os.makedirs(overlay, exist_ok=True)
    want = set(names)
    rows = []
    with open(os.path.join(daily_dir, "index.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["station"] in want:
                rows.append((r["station"], r["lat"], r["lon"], r["height"]))
    missing = want - {r[0] for r in rows}
    if missing:
        raise SystemExit("%d stations are not in the daily index, e.g. %s" % (len(missing), sorted(missing)[:5]))
    tmp = os.path.join(overlay, "index.csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["station", "lat", "lon", "height"])
        w.writerows(sorted(rows))
    os.replace(tmp, os.path.join(overlay, "index.csv"))
    n = 0
    for name in sorted(want):
        relink(daily_dir, overlay, name)
        n += 1
    return n


def relink(daily_dir, overlay, name):
    """Point the overlay entry of a station at the original file again."""
    fn = safe_file_name(name + ".npz")
    dst = os.path.join(overlay, fn)
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.link(os.path.join(daily_dir, fn), dst)
    except OSError:
        shutil.copy2(os.path.join(daily_dir, fn), dst)


def injected_arrays(name, injections, lat, lon, end_mjd, daily_dir):
    """The station's arrays before `end_mjd` (read through the lock) with the summed signal added."""
    arrays, meta = lock.load_station_prelock(name, end=end_mjd, daily_dir=daily_dir)
    sig = np.zeros((len(arrays["mjd"]), 3))
    for inj in injections:
        sig += station_signal(inj, name, lat, lon, arrays["mjd"])
    out = dict(arrays)
    for c, key in enumerate(("east", "north", "up")):
        # days without signal keep their values bit for bit (x + 0.0 would turn -0.0 into 0.0)
        out[key] = np.where(sig[:, c] != 0.0, arrays[key] + sig[:, c], arrays[key])
    return out, meta, sig


def loading_arrays(name, end_mjd, daily_dir, mode, loading_dir=LOADING_DIR):
    """The station's arrays before `end_mjd` with positions replaced by the loading prediction ("alone") or
    reduced by it ("corrected"); days without a prediction are NaN in both modes."""
    arrays, meta = lock.load_station_prelock(name, end=end_mjd, daily_dir=daily_dir)
    pred = loading_prediction(name, arrays["mjd"], end_mjd, loading_dir)
    out = dict(arrays)
    for c, key in enumerate(("east", "north", "up")):
        out[key] = pred[:, c].copy() if mode == "alone" else arrays[key] - pred[:, c]
    return out, meta, int(np.isfinite(pred[:, 0]).sum())


def write_station_file(overlay, name, arrays, meta, tag):
    """Write a station file in the daily format into the overlay (atomic; replaces the link, never writes
    through it)."""
    path = os.path.join(overlay, safe_file_name(name + ".npz"))
    m = dict(meta)
    m["stage_b"] = tag
    tmp = "%s.%d.tmp.npz" % (path, os.getpid())
    np.savez_compressed(tmp, meta=np.array(json.dumps(m)), **{k: arrays[k] for k in Tenv3Series.ARRAY_FIELDS})
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# loading predictions (read up to the date limit only)
# ---------------------------------------------------------------------------

def read_loading(path, end_mjd):
    """(mjd, enu metres) of one NGL loading-prediction file, days before `end_mjd` only: reading stops at the
    first day on or after it. Days must increase."""
    lock.check_range(None, end_mjd)
    mjd, enu = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if len(p) < 6 or len(p[1]) != 7 or not p[1][:2].isdigit():
                continue
            try:
                d = yymmmdd_to_mjd(p[1])
            except (KeyError, ValueError):
                continue
            if d >= end_mjd:
                break
            if mjd and d <= mjd[-1]:
                raise ValueError("%s: days do not increase at %s" % (path, p[1]))
            mjd.append(d)
            enu.append((float(p[3]), float(p[4]), float(p[5])))
    return np.asarray(mjd, dtype=np.int64), np.asarray(enu, dtype=float).reshape(-1, 3)


def loading_prediction(name, mjd, end_mjd, loading_dir=LOADING_DIR, components=LOADING_COMPONENTS):
    """Sum of the components at the days `mjd` (NaN where a component has no value)."""
    mjd = np.asarray(mjd, dtype=np.int64)
    total = np.zeros((len(mjd), 3))
    for comp in components:
        p = os.path.join(loading_dir, comp + "_cm", name.lower())
        if not os.path.exists(p):
            return np.full((len(mjd), 3), np.nan)
        d, v = read_loading(p, end_mjd)
        i = np.searchsorted(d, mjd)
        ok = (i < len(d)) & (d[np.minimum(i, max(0, len(d) - 1))] == mjd) if len(d) else np.zeros(len(mjd), bool)
        vals = np.full((len(mjd), 3), np.nan)
        vals[ok] = v[i[ok]]
        total += vals
    return total


# ---------------------------------------------------------------------------
# station-stage reuse: redo marks, restore
# ---------------------------------------------------------------------------

SMALL_FILES = ("done.csv", sst.OUTLIER_WORK, "outliers.npz", "station_stage.json", "stations.csv")


def station_rows(d2):
    with open(os.path.join(d2, "stations.csv"), newline="", encoding="utf-8") as f:
        return {r["station"]: int(r["row"]) for r in csv.DictReader(f)}


def row_arrays(d2, n_stations):
    """Paths (relative) of the arrays with one row per station."""
    out = []
    for dirpath, _, files in os.walk(d2):
        for fn in files:
            if not fn.endswith(".npy") or fn in ("grid.npy", "scale_years.npy"):
                continue
            p = os.path.join(dirpath, fn)
            a = np.load(p, mmap_mode="r")
            if a.ndim >= 1 and a.shape[0] == n_stations:
                out.append(os.path.relpath(p, d2))
            del a
    return sorted(out)


def mark_redo(d2, names):
    """Make P's station stage process `names` again on its next run: a done-list line with status "redo"
    (the last line of a station counts) and their dropped days removed from the working outlier list."""
    rows = station_rows(d2)
    redo = [{"station": n, "row": rows[n], "status": "redo"} for n in names]
    sst.append_done(os.path.join(d2, "done.csv"), redo)
    path = os.path.join(d2, sst.OUTLIER_WORK)
    drop = {str(rows[n]) for n in names}
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    keep = [lines[0]] + [x for x in lines[1:] if x.split(",", 1)[0] not in drop]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(keep) + "\n")
    os.replace(tmp, path)
    return [rows[n] for n in names]


def copy_station_output(src, dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def restore_rows(base_d2, work_d2, rows=None):
    """Make the working copy equal to the baseline again: the given station rows of every per-station array
    (all files when rows is None) and the small files."""
    if rows is None:
        copy_station_output(base_d2, work_d2)
        return
    rows = np.asarray(sorted(set(int(r) for r in rows)), dtype=np.int64)
    n = len(station_rows(base_d2))
    for rel in row_arrays(base_d2, n):
        b = np.load(os.path.join(base_d2, rel), mmap_mode="r")
        w = np.load(os.path.join(work_d2, rel), mmap_mode="r+")
        w[rows] = b[rows]
        w.flush()
        del w, b
    for fn in SMALL_FILES:
        if os.path.exists(os.path.join(base_d2, fn)):
            shutil.copy2(os.path.join(base_d2, fn), os.path.join(work_d2, fn))
    for dirpath, _, files in os.walk(base_d2):
        for fn in ("grid.npy", "scale_years.npy"):
            if fn in files:
                rel = os.path.relpath(os.path.join(dirpath, fn), base_d2)
                shutil.copy2(os.path.join(base_d2, rel), os.path.join(work_d2, rel))


def outputs_equal(a_d2, b_d2):
    """True if every array of two station-stage outputs is equal bitwise (NaN equal to NaN) and the done
    lists agree on status per station."""
    for dirpath, _, files in os.walk(a_d2):
        for fn in files:
            if not fn.endswith(".npy"):
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), a_d2)
            x, y = np.load(os.path.join(a_d2, rel)), np.load(os.path.join(b_d2, rel))
            if x.dtype != y.dtype or x.shape != y.shape:
                return False
            if x.dtype.kind == "f":
                if not np.array_equal(x.view(np.uint8), y.view(np.uint8)):
                    return False
            elif not np.array_equal(x, y):
                return False
    oa, ob = os.path.join(a_d2, "outliers.npz"), os.path.join(b_d2, "outliers.npz")
    if os.path.exists(oa) != os.path.exists(ob):
        return False
    if os.path.exists(oa):
        with np.load(oa) as x, np.load(ob) as y:
            if sorted(x.files) != sorted(y.files) or any(not np.array_equal(x[k], y[k]) for k in x.files):
                return False
    da, db = sst.read_done(os.path.join(a_d2, "done.csv")), sst.read_done(os.path.join(b_d2, "done.csv"))
    return {k: v["status"] for k, v in da.items()} == {k: v["status"] for k, v in db.items()}


# ---------------------------------------------------------------------------
# baseline and injected runs
# ---------------------------------------------------------------------------

def _progress(ctx, msg):
    os.makedirs(ctx.path(), exist_ok=True)
    with open(ctx.path("progress.log"), "a", encoding="utf-8") as f:
        f.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg))


def _cache_progress(ctx, run_id, station, network):
    if ctx.daily_dir == lock.DEFAULT_DAILY_DIR:
        _progress(ctx, run_id + " cache " + json.dumps(lg.cache_summary(station, network)))


def rank(ctx, station_d2, net):
    with ctx.cutoff():
        if t2.CUTOFF_MJD != ctx.end_mjd:
            raise lk.GateError("the tier-2 date limit is not the run's limit")
        res = lg.rank_tile(ctx.token, ctx.tid, ctx.core, ctx.ext, ctx.k, ctx.passes, station_d2, net)
    return _dump(res)


def run_baseline(ctx):
    """Overlay, station stage, network stage and ranking of the unperturbed tile."""
    os.makedirs(ctx.path(), exist_ok=True)
    seconds = {}
    with open(ctx.station_list(), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(ctx.names) + "\n")
    t = time.time()
    build_overlay(ctx.daily_dir, ctx.overlay, ctx.names)
    seconds["overlay"] = time.time() - t
    st, nw = commands(ctx, ctx.base_station, ctx.path("network_base"))
    t = time.time()
    _run_logged(st, ctx.path("baseline_station.log"))
    seconds["station"] = time.time() - t
    t = time.time()
    if os.path.exists(ctx.path("network_base")):
        shutil.rmtree(ctx.path("network_base"))
    _run_logged(nw, ctx.path("baseline_network.log"))
    _cache_progress(ctx, "baseline", os.path.join(ctx.base_station, "d2"), ctx.path("network_base"))
    seconds["network"] = time.time() - t
    t = time.time()
    res = rank(ctx, os.path.join(ctx.base_station, "d2"), ctx.path("network_base"))
    seconds["rank"] = time.time() - t
    shutil.rmtree(ctx.path("network_base"))
    t = time.time()
    copy_station_output(ctx.base_station, ctx.work_station)
    seconds["work_copy"] = time.time() - t
    out = {"tile": ctx.tid, "K": ctx.k, "end": ctx.end_date, "seconds": seconds, "tile_result": res,
           "n_stations": len(ctx.names)}
    stage_a = os.path.join(lg.OUT, "tile_results", ctx.tid + ".json")
    if not ctx.smoke and os.path.exists(stage_a):
        with open(stage_a, encoding="utf-8") as f:
            a = json.load(f)
        out["equals_stage_a"] = bool(json.dumps(a["episodes"], sort_keys=True) == json.dumps(res["episodes"],
                                                                                              sort_keys=True))
    write_json(ctx.path("baseline.json"), out)
    _progress(ctx, "baseline: %s" % json.dumps({k: round(v, 1) for k, v in seconds.items()}))
    return out


def _dirty_path(ctx):
    return ctx.path("dirty.json")


def recover(ctx):
    """Undo an interrupted run: relink the overlay and restore the working copy."""
    p = _dirty_path(ctx)
    if not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    for name in d["stations"]:
        relink(ctx.daily_dir, ctx.overlay, name)
    restore_rows(os.path.join(ctx.base_station, "d2"), os.path.join(ctx.work_station, "d2"),
                 None if d.get("full") else d["rows"])
    if d.get("network") and os.path.exists(d["network"]):
        shutil.rmtree(d["network"])
    os.remove(p)
    return True


def run_injected(ctx, run, positions, mode="inject"):
    """One injected run (or a loading run, mode "alone"/"corrected"): write the touched stations' files,
    rerun the station stage on them alone, network stage, ranking; restore. positions: {station: (lat, lon)}."""
    out_path = ctx.path("results", run["run_id"] + ".json")
    if os.path.exists(out_path):
        return None
    recover(ctx)
    os.makedirs(ctx.path("results"), exist_ok=True)
    injs = run.get("injections", [])
    if mode == "inject":
        touched = set()
        for inj in injs:
            touched.update(run_touched(inj, positions))
    else:
        touched = set(ctx.names)
    touched = sorted(touched & set(ctx.names))
    full = len(touched) == len(ctx.names)
    base_d2, work_d2 = os.path.join(ctx.base_station, "d2"), os.path.join(ctx.work_station, "d2")
    row_by_station = station_rows(base_d2)
    rows = [row_by_station[n] for n in touched]
    net = ctx.path("network_run")
    write_json(_dirty_path(ctx), {"run": run["run_id"], "stations": touched, "rows": rows, "full": full,
                                  "network": net})
    seconds = {}
    t = time.time()
    signal_mm = {}
    n_pred = {}
    for name in touched:
        lat, lon = positions[name]
        if mode == "inject":
            arrays, meta, sig = injected_arrays(name, injs, lat, lon, ctx.end_mjd, ctx.daily_dir)
            signal_mm[name] = round(float(np.abs(sig).max()) * 1e3, 3) if len(sig) else 0.0
        else:
            arrays, meta, n_pred[name] = loading_arrays(name, ctx.end_mjd, ctx.daily_dir, mode)
        write_station_file(ctx.overlay, name, arrays, meta, run["run_id"])
    seconds["write"] = time.time() - t
    mark_redo(work_d2, touched)
    st, nw = commands(ctx, ctx.work_station, net, run["run_id"])
    t = time.time()
    _run_logged(st, ctx.path("run_station.log"))
    seconds["station"] = time.time() - t
    with open(os.path.join(work_d2, "station_stage.json"), encoding="utf-8") as f:
        processed = json.load(f)["counts"]["last_run"]["n_processed"]
    if processed != len(touched):
        raise RuntimeError("the station stage processed %d stations, %d were touched" % (processed, len(touched)))
    if os.path.exists(net):
        shutil.rmtree(net)
    t = time.time()
    _run_logged(nw, ctx.path("run_network.log"))
    _cache_progress(ctx, run["run_id"], work_d2, net)
    seconds["network"] = time.time() - t
    t = time.time()
    res = rank(ctx, work_d2, net)
    seconds["rank"] = time.time() - t
    t = time.time()
    recover(ctx)
    seconds["restore"] = time.time() - t
    out = {"run_id": run["run_id"], "mode": mode, "tile": ctx.tid, "touched": len(touched),
           "processed": processed, "seconds": seconds, "max_signal_mm": signal_mm, "loading_days": n_pred,
           "tile_result": res}
    write_json(out_path, out)
    _progress(ctx, "%s: %d touched, %s" % (run["run_id"], len(touched),
                                            json.dumps({k: round(v, 1) for k, v in seconds.items()})))
    return out


def run_touched(inj, positions):
    """Touched stations of an injection, recomputed from its spec and the station positions."""
    if inj["kind"] == "steps":
        return set(inj["vectors"])
    if inj["kind"] == "translation":
        return set(positions)
    names = sorted(positions)
    lat = np.array([positions[n][0] for n in names])
    lon = np.array([positions[n][1] for n in names])
    return set(footprint_sets(inj, names, lat, lon)[0])


def tile_positions(ctx):
    """{station: (lat, lon)} of the tile's input stations from the daily index (wrapped longitude)."""
    idx = sst.read_index(ctx.overlay if os.path.exists(os.path.join(ctx.overlay, "index.csv")) else ctx.daily_dir)
    return {n: (float(idx[n][0]), (float(idx[n][1]) + 180.0) % 360.0 - 180.0) for n in ctx.names}


# ---------------------------------------------------------------------------
# scoring (pure)
# ---------------------------------------------------------------------------

def stream_u(res):
    return {(s["lag"], s["pass"], s["stream"]): s["u"] for s in res["streams"]}


def eligible(res, lags=SCORE_LAGS):
    """Owned members of unflagged streams at covered lags among `lags` (the census input)."""
    counts = lg.flag_counts({res["tile"]: res})
    return [e for e in res["episodes"]
            if e["lag"] in lags and not e["flags"] and counts[(res["tile"], e["lag"])]["covered"]]


def peak_value(e, u):
    x = u.get((e["lag"], e["pass"], e["stream"]))
    return None if x is None or e["peak_over_u"] is None else float(e["peak_over_u"]) * float(x)


def same_episode(a, b, pa, pb):
    """The tolerance rule: same lag, pass and stream; first and last within the lag; station Jaccard >= 0.5;
    peak values within CHANGE_PEAK_REL."""
    if (a["lag"], a["pass"], a["stream"]) != (b["lag"], b["pass"], b["stream"]):
        return False
    lag = a["lag"]
    if abs(a["first"] - b["first"]) > lag or abs(a["last"] - b["last"]) > lag:
        return False
    sa, sb = set(a["stations"]), set(b["stations"])
    if not sa or not sb or len(sa & sb) / len(sa | sb) < CHANGE_JACCARD:
        return False
    if pa is None or pb is None:
        return pa is None and pb is None
    return abs(pa - pb) <= CHANGE_PEAK_REL * abs(pb)


def changed_flags(run_eps, run_u, base_eps, base_u):
    """For each member of the injected run: True unless a baseline member is the same episode."""
    idx = collections.defaultdict(list)
    for b in base_eps:
        idx[(b["lag"], b["pass"], b["stream"])].append(b)
    out = []
    for e in run_eps:
        pe = peak_value(e, run_u)
        out.append(not any(same_episode(e, b, pe, peak_value(b, base_u))
                           for b in idx[(e["lag"], e["pass"], e["stream"])]))
    return out


def window(inj):
    return float(inj["t0"]), float(inj["t1"])


def hits(e, inj):
    """Time and place rule of a member episode and an injection."""
    t0, t1 = window(inj)
    if e["hi"] < t0 or e["lo"] > t1:
        return False
    if inj.get("core") == "all":
        return True
    core = inj.get("core") or []
    if not core:
        return False
    return min_km(e["lat"], e["lon"], [c[1] for c in core], [c[2] for c in core]) <= MATCH_KM


def distinct(members, refs):
    """Groups and distinct episodes of members, attributed and annotated as in the census (refs None:
    no attribution)."""
    if not members:
        return [], []
    groups = lg.join_episodes(members)
    dist = lg.distinct_from(members, groups)
    if refs is not None:
        lg.annotate_v2(lg.attribute(dist, refs), refs)
    return groups, dist


def score_run(base_res, run_res, injections, refs=None):
    """Recovery of every injection of one run and the retention of unrelated baseline episodes."""
    bm, rm = eligible(base_res), eligible(run_res)
    bu, ru = stream_u(base_res), stream_u(run_res)
    changed = changed_flags(rm, ru, bm, bu)
    groups, dist = distinct(rm, refs)
    group_of = {}
    for g_i, g in enumerate(groups):
        for m in g:
            group_of[m] = g_i
    out = []
    hit_any = set()
    for inj in injections:
        hit = [j for j, e in enumerate(rm) if changed[j] and hits(e, inj)]
        hit_any.update(hit)
        ds = sorted({group_of[j] for j in hit})
        occupied = any(hits(b, inj) for b in bm)
        rec = {"id": inj["id"], "tile": run_res["tile"], "amplitude_mm": inj["amplitude_mm"],
               "cell": inj.get("cell"), "shape": inj.get("shape"), "control": inj.get("control"),
               "t0": inj["t0"], "t1": inj["t1"], "occupied": bool(occupied), "members": len(hit),
               "topk_slots": len(hit), "distinct": len(ds), "recovered": bool(ds)}
        own = {k: own_class(rm, [j for j in hit if group_of[j] == k]) for k in ds}
        high_own = [k for k in ds if lg.high_support(own[k])]
        high_b = [k for k in ds if lg.high_support(dist[k])]
        rec["high_own"] = bool(high_own)
        rec["high_borrowed"] = bool(high_b)
        unexplained = lambda ks: (bool(any(dist[k].get("cause_v2") == "unexplained" for k in ks))  # noqa: E731
                                  if refs is not None else None)
        rec["surviving"] = unexplained(high_own)
        rec["surviving_borrowed"] = unexplained(high_b)
        if ds:
            best = max(ds, key=lambda k: (lg.high_support(own[k]), own[k]["n_streams"], -dist[k]["first"]))
            d = dist[best]
            rec.update(best_first=d["first"], best_last=d["last"], timing_first=d["first"] - float(inj["t0"]),
                       timing_last=d["last"] - float(inj["t1"]), n_streams_own=own[best]["n_streams"],
                       lags_own=own[best]["lags"], n_streams=d["n_streams"], lags=d["lags"],
                       best_rank=d["best_rank"], peak_over_u=d["peak_over_u"],
                       others=sum(1 for m in groups[best] if not changed[m]),
                       cause=d.get("cause"), cause_v2=d.get("cause_v2"),
                       labels_v2=({k: bool(v) for k, v in d["labels_v2"].items()} if "labels_v2" in d else None),
                       untestable=d.get("untestable_labels"))
        out.append(rec)
    ret = retention(bm, bu, rm, ru, changed, injections)
    ret["changed_members"] = int(sum(changed))
    ret["changed_unattributed"] = int(sum(1 for j, c in enumerate(changed) if c and j not in hit_any))
    return out, ret


def own_class(members, idx):
    """Class counts of the injection's own (changed, attributed) members of one distinct episode, computed as
    for a distinct episode (largest single-tile stream count, lags per tile)."""
    return lg.distinct_from([members[j] for j in idx], [list(range(len(idx)))])[0]


def retention(bm, bu, rm, ru, changed, injections):
    """Unrelated baseline members (spans clear of every injection window by UNRELATED_DAYS): share present
    in the injected run and their rank changes against the number of new members ranked above them."""
    unrelated = [b for b in bm if all(b["hi"] < window(i)[0] - UNRELATED_DAYS or b["lo"] > window(i)[1] +
                                      UNRELATED_DAYS for i in injections)]
    by = collections.defaultdict(list)
    for j, e in enumerate(rm):
        by[(e["lag"], e["pass"], e["stream"])].append(j)
    kept, within, shifts = 0, 0, []
    for b in unrelated:
        pb = peak_value(b, bu)
        key = (b["lag"], b["pass"], b["stream"])
        m = [j for j in by[key] if not changed[j] and same_episode(rm[j], b, peak_value(rm[j], ru), pb)]
        if not m:
            continue
        kept += 1
        e = rm[m[0]]
        new_above = sum(1 for j in by[key] if changed[j] and rm[j]["rank"] < e["rank"])
        shift = e["rank"] - b["rank"]
        shifts.append(shift)
        within += int(abs(shift) <= new_above)
    n = len(unrelated)
    share = kept / n if n else None
    return {"unrelated": n, "kept": kept, "kept_share": share,
            "disturbed": bool(share is not None and share < DISTURBED_KEPT),
            "rank_within_new": within, "rank_shift_max": max((abs(s) for s in shifts), default=0)}


# ---------------------------------------------------------------------------
# fitting: logistic curves, bootstrap, extrapolation model
# ---------------------------------------------------------------------------

def expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def logit(p):
    return math.log(p / (1.0 - p))


def _penalised_loglik(X, y, off, pen, beta):
    z = X @ beta + off
    return float(np.sum(y * z - np.logaddexp(0.0, z)) - 0.5 * np.sum(pen * beta ** 2))


def fit_logistic(X, y, offset=None, ridge=RIDGE, iters=100, halving=False):
    """Penalised (ridge on all but the first column) maximum likelihood by Newton steps. Returns (beta,
    converged). With `halving` (used by the per-tile offset fit, amendment 1 of T021), a Newton step that
    lowers the penalised log-likelihood is halved until it does not; the maximum is the same, but the
    iteration cannot run away when the start lies where the fitted probabilities are all near 0 or 1.
    Convergence is judged on the full Newton step."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    beta = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], ridge)
    pen[0] = 0.0
    ll = _penalised_loglik(X, y, off, pen, beta) if halving else None
    for _ in range(iters):
        p = expit(X @ beta + off)
        w = p * (1 - p)
        h = X.T @ (X * w[:, None]) + np.diag(pen) + 1e-10 * np.eye(X.shape[1])
        g = X.T @ (y - p) - pen * beta
        step = np.linalg.solve(h, g)
        if np.max(np.abs(step)) < 1e-9:
            return beta + step, True
        if halving:
            for _ in range(HALVINGS):
                new = _penalised_loglik(X, y, off, pen, beta + step)
                if new >= ll - 1e-12 * (1.0 + abs(ll)):     # ascent, up to rounding
                    break
                step = step / 2.0
            else:
                return beta, False                 # no ascent along the Newton direction
            ll = new
        beta = beta + step
    return beta, False


CELL_COLUMNS = (("duration", DURATIONS_D[1:]), ("footprint", FOOTPRINTS[1:]), ("geometry", GEOMETRIES[1:]),
                ("season", SEASONS[1:]))


def cell_vector(cell):
    v = []
    for key, levels in CELL_COLUMNS:
        for lev in levels:
            v.append(float(cell.get(key) == lev) if key in cell else 0.5 if key == "season" else 0.0)
    return v


def design_matrix(rows):
    """[1, log2 A, dummies of duration, footprint, geometry, season]."""
    return np.array([[1.0, math.log2(r["amplitude_mm"])] + cell_vector(r["cell"]) for r in rows])


def column_names():
    return ["intercept", "log2_amplitude"] + ["%s=%s" % (k, lev) for k, levels in CELL_COLUMNS for lev in levels]


def amplitude_at(beta, cell, p):
    """Amplitude (mm) at which the fitted probability is p for a configuration (season 0.5: averaged)."""
    if beta[1] <= 0:
        return None
    x = np.array([1.0, 0.0] + cell_vector(cell))
    return float(2.0 ** ((logit(p) - x @ beta) / beta[1]))


def fit_rows(scores, outcome, tiles=None):
    """Nonzero, unoccupied main-job injections of undisturbed runs."""
    rows = [r for r in scores if r.get("cell") and r["amplitude_mm"] > 0 and not r["occupied"]
            and not r.get("disturbed") and r.get(outcome) is not None and (tiles is None or r["tile"] in tiles)]
    return rows


def curve(scores, outcome, tiles, boot=BOOT, seed=SEED):
    """Fit and tile-cluster bootstrap of A50 and A90 for every configuration and the reference cell."""
    rows = fit_rows(scores, outcome, tiles)
    if len(rows) < 10:
        return {"n": len(rows), "fitted": False}
    X = design_matrix(rows)
    y = np.array([float(bool(r[outcome])) for r in rows])
    beta, ok = fit_logistic(X, y)
    cells = [{"duration": d, "footprint": f, "geometry": g} for d in DURATIONS_D for f in FOOTPRINTS
             for g in GEOMETRIES]
    point = {json.dumps(c, sort_keys=True): (amplitude_at(beta, c, 0.5), amplitude_at(beta, c, 0.9)) for c in cells}
    by_tile = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_tile[r["tile"]].append(i)
    tl = sorted(by_tile)
    rng = _rng(seed, "boot", outcome)
    draws = collections.defaultdict(list)
    beta_draws = []
    for _ in range(boot):
        idx = np.concatenate([by_tile[tl[k]] for k in rng.integers(len(tl), size=len(tl))])
        b, _ = fit_logistic(X[idx], y[idx])
        beta_draws.append(b.tolist())
        for c in cells:
            key = json.dumps(c, sort_keys=True)
            draws[key].append((amplitude_at(b, c, 0.5), amplitude_at(b, c, 0.9)))

    def ci(vals):
        v = np.array([np.inf if x is None else x for x in vals], float)
        return [float(np.percentile(v, 5)), float(np.percentile(v, 95))]

    table = {}
    for key, (a50, a90) in point.items():
        d = draws[key]
        table[key] = {"A50_mm": a50, "A50_ci90": ci([x[0] for x in d]), "A90_mm": a90,
                      "A90_ci90": ci([x[1] for x in d])}
    return {"n": len(rows), "fitted": True, "converged": ok, "columns": column_names(),
            "beta": beta.tolist(), "beta_draws": beta_draws, "tiles": tl, "by_configuration": table,
            "reference": table[json.dumps(REFERENCE_CELL, sort_keys=True)], "recovered_share": float(y.mean()),
            "label": "design average over the primary tiles (2 per stratum), not a population average",
            "a90_minus_a50_log2": (float(logit(0.9) / beta[1]) if beta[1] > 0 else None)}


def percentile_inf(v, q):
    """Percentile q (numpy's linear rule) of values that may hold +-inf (draws beyond the ladder); NaN is
    left out. Where the rule interpolates towards an infinite order statistic with a positive weight, the
    result is that infinity (numpy returns NaN there, from inf - inf): the interval is unbounded on that
    side (amendment 1 of T021). Between -inf and +inf the wider side is taken: -inf below the median, +inf
    from the median up. None if no value is left."""
    v = np.sort(np.asarray(v, float)[~np.isnan(np.asarray(v, float))])
    if not len(v):
        return None
    h = (len(v) - 1) * q / 100.0
    lo, hi = int(math.floor(h)), int(math.ceil(h))
    a, b, frac = float(v[lo]), float(v[hi]), h - math.floor(h)
    if frac == 0.0 or a == b:
        return a
    if np.isinf(a) and np.isinf(b):
        return a if q < 50 else b
    if np.isinf(a):
        return a
    if np.isinf(b):
        return b
    return float(np.percentile(v, q))


def mm_of_log2(x):
    """2**x in mm for a log2 amplitude; None stays None, +inf gives inf and -inf gives 0 (no overflow)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    with np.errstate(over="ignore"):
        return float(np.exp2(x))


def tile_effects(scores, outcome, tiles, beta):
    """Per tile: log2 A50 at the reference cell with slope and configuration effects fixed (offset fit of a
    tile intercept), and a bootstrap over the tile's injections."""
    out = {}
    lo, hi = math.log2(AMPLITUDES_MM[0]), math.log2(AMPLITUDES_MM[-1])
    for tid in tiles:
        rows = fit_rows(scores, outcome, [tid])
        if len(rows) < 5:
            out[tid] = None
            continue
        X = design_matrix(rows)
        y = np.array([float(bool(r[outcome])) for r in rows])
        if y.sum() == 0 or y.sum() == len(y):
            # censored: the tile intercept diverges; the A50 lies outside the amplitude ladder
            above = y.sum() == 0
            out[tid] = {"log2_A50": None, "censored": "above" if above else "below",
                        "bound_log2_A50": hi if above else lo,
                        "statement": ("A50 above %g mm" % AMPLITUDES_MM[-1] if above
                                      else "A50 below %g mm" % AMPLITUDES_MM[0]),
                        "n": len(rows), "successes": int(y.sum())}
            continue
        off = X[:, 1:] @ beta[1:]
        a, conv = fit_logistic(np.ones((len(y), 1)), y, offset=off, ridge=0.0, halving=True)
        if not conv:
            # amendment 1: with successes and failures the offset fit has a finite maximum; a fit that still
            # does not converge gives no number, and the run stops for a decision
            raise RuntimeError("offset fit of tile %s (%s) did not converge" % (tid, outcome))
        x0 = np.array([0.0] + cell_vector(REFERENCE_CELL))
        val = lambda a0: float((-(a0 + x0 @ beta[1:]) + 0.0) / beta[1]) if beta[1] > 0 else None  # noqa: E731
        rng = _rng(SEED, "tileboot", tid, outcome)
        bs, not_conv = [], 0
        for _ in range(TILE_BOOT):
            i = rng.integers(len(y), size=len(y))
            yi = y[i]
            if yi.sum() == 0:
                bs.append(np.inf)          # a draw without success: A50 beyond any finite value
                continue
            if yi.sum() == len(yi):
                bs.append(-np.inf)
                continue
            b, ok = fit_logistic(np.ones((len(y), 1)), yi, offset=off[i], ridge=0.0, halving=True)
            if not ok:
                # amendment 1 (open choice, conservative): a draw whose fit does not converge counts as A50
                # beyond the ladder above, as a draw without success does
                not_conv += 1
                bs.append(np.inf)
                continue
            bs.append(val(b[0]))
        bs = np.array([np.nan if v is None else v for v in bs], float)
        out[tid] = {"log2_A50": val(a[0]), "censored": None, "converged": bool(conv),
                    "ci90": [percentile_inf(bs, 5), percentile_inf(bs, 95)], "draws_not_converged": not_conv,
                    "draws": [None if np.isnan(v) else float(v) if np.isinf(v) else round(float(v), 5)
                              for v in bs],
                    "n": len(rows), "successes": int(y.sum())}
    return out


COVARIATES = ("density_per_1e4_km2", "spacing_km", "noise_h_mm", "span_years")
LOG_COVARIATES = ("density_per_1e4_km2", "spacing_km")


def covariate_row(cov, names=COVARIATES):
    v = [1.0]
    for n in names:
        x = cov.get(n)
        x = float("nan") if x is None else float(x)
        v.append(math.log10(x) if n in LOG_COVARIATES and x > 0 else x)
    return v


def extrapolation(effects, covs, primary, validation, names=COVARIATES):
    """Least squares of log2 A50 (reference cell) on tile covariates over the uncensored primary tiles;
    prediction and comparison on the validation tiles. Censored tiles (A50 outside the amplitude ladder) are
    left out of the least squares and counted apart; at least MIN_UNCENSORED_PRIMARY uncensored primary tiles
    are needed, else only measured tiles are reported. The validation RMSE carries a chi-square interval;
    the extrapolation is established only if the interval's upper end is below RMSE_LIMIT_LOG2."""
    censored = {t: effects[t]["censored"] for t in primary if effects.get(t) and effects[t].get("censored")}
    tr = [t for t in primary if effects.get(t) and effects[t]["log2_A50"] is not None]
    base = {"covariates": list(names), "censored_primary": censored, "n_uncensored_primary": len(tr),
            "not_converged": sorted(t for t in tr if effects[t].get("converged") is False)}
    if len(tr) < MIN_UNCENSORED_PRIMARY:
        return dict(base, fitted=False, established=False,
                    reason="%d uncensored primary tiles, fewer than %d: measured tiles only"
                           % (len(tr), MIN_UNCENSORED_PRIMARY))
    X = np.array([covariate_row(covs[t], names) for t in tr])
    y = np.array([effects[t]["log2_A50"] for t in tr])
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    if ok.sum() <= X.shape[1] or ok.sum() < MIN_UNCENSORED_PRIMARY:
        return dict(base, fitted=False, established=False, n=int(ok.sum()),
                    reason="too few tiles with finite covariates: measured tiles only")
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    resid = y[ok] - X[ok] @ coef
    s = float(np.sqrt((resid ** 2).sum() / max(1, ok.sum() - X.shape[1])))
    lo, hi = math.log2(AMPLITUDES_MM[0]), math.log2(AMPLITUDES_MM[-1])
    val, cens_val = {}, {}
    for t in validation:
        e = effects.get(t)
        x = np.array(covariate_row(covs[t], names))
        pred = float(x @ coef) if np.isfinite(x).all() else None
        if e and e.get("censored"):
            side = e["censored"]
            cens_val[t] = {"censored": side, "predicted_A50_mm": mm_of_log2(pred),
                           "same_side": (None if pred is None else bool(pred > hi) if side == "above"
                                         else bool(pred < lo))}
            continue
        meas = e["log2_A50"] if e else None
        ci = (e or {}).get("ci90") or [None, None]
        val[t] = {"predicted_A50_mm": mm_of_log2(pred),
                  "measured_A50_mm": mm_of_log2(meas),
                  "measured_ci90_mm": None if not e else [mm_of_log2(ci[0]), mm_of_log2(ci[1])],
                  "log2_error": None if pred is None or meas is None else meas - pred,
                  "within_measured_ci": (None if pred is None or not e or None in ci else
                                         bool(ci[0] <= pred <= ci[1]))}
    errs = [v["log2_error"] for v in val.values() if v["log2_error"] is not None]
    rmse, ci = rmse_interval(errs)
    established = bool(ci is not None and ci[1] < RMSE_LIMIT_LOG2
                       and all(v["same_side"] for v in cens_val.values()))
    return dict(base, fitted=True, coef=coef.tolist(), residual_sd_log2=s, n_train=int(ok.sum()),
                validation=val, validation_censored=cens_val, validation_rmse_log2=rmse,
                validation_rmse_ci=ci, established=established,
                outcome=("established" if established else
                         "not established" if ci is None or ci[0] <= RMSE_LIMIT_LOG2 else "unreliable"))


def rmse_interval(errs, level=RMSE_CI):
    """RMSE of the validation errors and its chi-square interval (n degrees of freedom)."""
    if not errs:
        return None, None
    from scipy.stats import chi2
    n = len(errs)
    ss = float(np.sum(np.square(errs)))
    rmse = math.sqrt(ss / n)
    a = (1.0 - level) / 2.0
    return rmse, [math.sqrt(ss / chi2.ppf(1 - a, n)), math.sqrt(ss / chi2.ppf(a, n))]


def stratum_summary(effects, design_tiles, available):
    """Per stratum the mean log2 A50 (reference cell) of its uncensored primary tiles, the censored count,
    and the mean weighted by the number of eligible tiles per stratum (the population weighting the design
    average lacks)."""
    by = collections.defaultdict(list)
    cens = collections.Counter()
    for t, v in design_tiles.items():
        if v["role"] != "primary" or not effects.get(t):
            continue
        key = "%d_%d" % tuple(v["stratum"])
        if effects[t].get("censored"):
            cens[(key, effects[t]["censored"])] += 1
        else:
            by[key].append(effects[t]["log2_A50"])
    out = {}
    for key in sorted(set(by) | {k for k, _ in cens}):
        vals = by.get(key, [])
        out[key] = {"mean_log2_A50": float(np.mean(vals)) if vals else None, "tiles": len(vals),
                    "censored_above": cens[(key, "above")], "censored_below": cens[(key, "below")],
                    "eligible_tiles": available.get(key)}
    w = [(available.get(k) or 0, v["mean_log2_A50"]) for k, v in out.items() if v["mean_log2_A50"] is not None]
    tot = sum(a for a, _ in w)
    return {"strata": out, "weighted_mean_log2_A50": (sum(a * m for a, m in w) / tot) if tot else None,
            "weighted_over": [k for k, v in out.items() if v["mean_log2_A50"] is not None]}


# ---------------------------------------------------------------------------
# null bound (section 28): populations, validation of the extrapolation per population, exposure, bound
# ---------------------------------------------------------------------------

POPULATION_CELLS = tuple({"duration": d, "footprint": f, "geometry": g} for d in DURATIONS_D for f in FOOTPRINTS
                         for g in GEOMETRIES)


def band_of(amp):
    """Index of the amplitude band holding amp (lower edge inclusive, the last band closed), else None."""
    for k, (lo, hi) in enumerate(AMPLITUDE_BANDS_MM):
        if lo <= amp < hi or (k == len(AMPLITUDE_BANDS_MM) - 1 and amp == hi):
            return k
    return None


def p_tile(beta, log2_a50_ref, cell, amp):
    """Detection probability at amplitude amp for a configuration, given a tile's log2 A50 at the reference
    cell (slope and configuration effects from beta; season 0.5 if the cell has none). +inf: 0; -inf: 1."""
    beta = np.asarray(beta, float)
    if beta[1] <= 0 or log2_a50_ref is None:
        return 0.0
    if log2_a50_ref == np.inf:
        return 0.0
    if log2_a50_ref == -np.inf:
        return 1.0
    xc = np.array(cell_vector(cell)) - np.array(cell_vector(REFERENCE_CELL))
    return float(expit(beta[1] * (math.log2(amp) - log2_a50_ref) + xc @ beta[2:]))


def predicted_log2_a50(extrap, cov):
    if not extrap or not extrap.get("fitted"):
        return None
    x = np.array(covariate_row(cov, extrap["covariates"]))
    return float(x @ np.array(extrap["coef"])) if np.isfinite(x).all() else None


def validation_populations(scores, beta, extrap, covs, validation, outcome=NULL_OUTCOME,
                           sims=VALIDATION_SIMS, level=VALIDATION_CI, seed=SEED):
    """Review point (4): on the validation tiles, per footprint class and amplitude band, the number of
    successes predicted by the extrapolated A50 (main-model slope and configuration effects) against the
    number observed. A group whose observed count lies outside the central `level` interval of the predicted
    count (Poisson-binomial, simulated), or that has no injection, is "not extrapolated"."""
    groups = collections.defaultdict(lambda: {"p": [], "obs": 0})
    for t in validation:
        pred = predicted_log2_a50(extrap, covs.get(t) or {})
        if pred is None:
            continue
        for r in fit_rows(scores, outcome, [t]):
            k = band_of(float(r["amplitude_mm"]))
            if k is None:
                continue
            g = groups[(r["cell"]["footprint"], k)]
            g["p"].append(p_tile(beta, pred, r["cell"], float(r["amplitude_mm"])))
            g["obs"] += int(bool(r[outcome]))
    rng = _rng(seed, "validation", outcome)
    a = (1.0 - level) / 2.0
    out = {}
    for f in FOOTPRINTS:
        for k in range(len(AMPLITUDE_BANDS_MM)):
            g = groups.get((f, k))
            key = "%s|%g-%g" % ((f,) + AMPLITUDE_BANDS_MM[k])
            if not g or not g["p"]:
                out[key] = {"n": 0, "extrapolated": False}
                continue
            p = np.array(g["p"])
            sim = (rng.uniform(size=(sims, len(p))) < p).sum(axis=1)
            lo, hi = float(np.percentile(sim, 100 * a)), float(np.percentile(sim, 100 * (1 - a)))
            out[key] = {"n": len(p), "predicted": float(p.sum()), "interval": [lo, hi], "observed": g["obs"],
                        "extrapolated": bool(lo <= g["obs"] <= hi)}
    return out


def poisson_upper(n, cl=NULL_CL):
    """Upper limit of a Poisson mean given n observed counts (exact, chi-square form)."""
    from scipy.stats import chi2
    return float(chi2.ppf(cl, 2 * (n + 1)) / 2.0)


def null_bound(fit, design, survivors, outcome=NULL_OUTCOME, seed=SEED, draws=None):
    """Bound per population j = (cell, amplitude band) in the sampled measure (per station-year):
    UL95(n_j) / E_j with E_j = sum over exposed tiles t of W_t(duration) x p_tj, W_t the onset-window years of
    the tile's centre stations (design `exposure_tiles`) and p_tj the `outcome` probability at the band's
    lower edge. Exposed tiles: the measured stage-B tiles (censored above: p = 0; censored below: A50 = 1 mm),
    and, where the extrapolation is established and the population's footprint class and band passed the
    validation count check, every other run tile with finite covariates (predicted A50). n_j = all survivors
    (census, per owner tile) in the exposed tiles. Per draw b: slope and configuration effects from the
    tile-cluster bootstrap, each measured tile's A50 from its own bootstrap, one common normal shift (sd =
    validation RMSE) for the extrapolated tiles. Reported: the median and the 84th percentile (bound of
    record) over the draws, and whether the bound lies beyond the event density at which p was measured
    (more expected events in a tile's sampled station-time than injections per run)."""
    f = fit[outcome]
    if not f.get("fitted"):
        return {"computed": False, "reason": "no fit of %s" % outcome}
    eff, ex = f.get("tile_effects") or {}, f.get("extrapolation") or {}
    vpop = f.get("validation_populations") or {}
    exp_tiles = design["exposure_tiles"]
    measured = [t for t in design["tiles"] if eff.get(t)]
    extrap_ok = bool(ex.get("established"))
    others = {}
    if extrap_ok:
        for t, v in exp_tiles.items():
            if t in design["tiles"]:
                continue
            pred = predicted_log2_a50(ex, v["covariates"])
            if pred is not None:
                others[t] = pred
    betas = np.array(f.get("beta_draws") or [f["beta"]], float)
    nd = len(betas) if draws is None else draws
    betas = betas[np.arange(nd) % len(betas)]
    rng = _rng(seed, "bound", outcome)
    shift = rng.normal(0.0, ex.get("validation_rmse_log2") or 0.0, nd) if extrap_ok else np.zeros(nd)
    # per measured tile and draw: log2 A50 at the reference cell
    L = np.zeros((len(measured), nd))
    for i, t in enumerate(measured):
        e = eff[t]
        if e.get("censored") == "above":
            L[i] = np.inf
        elif e.get("censored") == "below":
            L[i] = 0.0
        elif e.get("draws"):
            v = np.array([np.nan if x is None else x for x in e["draws"]], float)
            L[i] = v[rng.integers(len(v), size=nd)]
            L[i][np.isnan(L[i])] = e["log2_A50"]
        else:
            L[i] = e["log2_A50"]
    ot = sorted(others)
    missing = [t for t in measured + ot if t not in survivors]
    if missing:
        raise ValueError("survivors file lacks exposed tiles (the census writes every run tile, zeros "
                         "included): %s" % ", ".join(missing[:10]))
    Lo = np.array([others[t] for t in ot], float)[:, None] + shift[None, :] if ot else np.zeros((0, nd))

    def probs(Lm, cell, amp):
        """p for a (tiles x draws) array of log2 A50 (vectorised `p_tile`)."""
        xc = np.array(cell_vector(cell)) - np.array(cell_vector(REFERENCE_CELL))
        slope = betas[:, 1][None, :]
        with np.errstate(invalid="ignore"):
            eta = slope * (math.log2(amp) - Lm) + (betas[:, 2:] @ xc)[None, :]
        p = expit(np.where(np.isfinite(eta), eta, np.where(Lm == -np.inf, 50.0, -50.0)))
        return np.where(slope > 0, p, 0.0)

    out = {}
    for cell in POPULATION_CELLS:
        d = str(cell["duration"])
        wm = np.array([exp_tiles[t]["window_years"][d] for t in measured], float)
        wo = np.array([exp_tiles[t]["window_years"][d] for t in ot], float)
        for k, (lo_mm, hi_mm) in enumerate(AMPLITUDE_BANDS_MM):
            key = "%s|%s|%s|%g-%g" % (cell["duration"], cell["footprint"], cell["geometry"], lo_mm, hi_mm)
            vkey = "%s|%g-%g" % (cell["footprint"], lo_mm, hi_mm)
            use_others = extrap_ok and bool(vpop.get(vkey, {}).get("extrapolated"))
            tiles_ = measured + (ot if use_others else [])
            n = int(sum(int(survivors.get(t, 0)) for t in tiles_))
            ul = poisson_upper(n)
            E = wm @ probs(L, cell, lo_mm) if len(measured) else np.zeros(nd)
            if use_others and len(ot):
                E = E + wo @ probs(Lo, cell, lo_mm)
            bound = np.where(E > 0, ul / np.maximum(E, 1e-300), np.inf)
            rec = {"n": n, "ul95": ul, "tiles": len(tiles_), "extrapolated": use_others,
                   "window_years": float(sum(exp_tiles[t]["window_years"][d] for t in tiles_)),
                   "exposure_median": float(np.median(E))}
            for q in NULL_PERCENTILES:
                rec["bound_p%d" % q] = float(np.percentile(bound, q))
            rec["bound_of_record"] = rec["bound_p%d" % NULL_PERCENTILES[-1]]
            rec["beyond_measured_density"] = bool(any(
                rec["bound_of_record"] * exp_tiles[t]["window_years"][d] > n_per_run(exp_tiles[t]["K"])
                for t in tiles_))
            out[key] = rec
    return {"computed": True, "outcome": outcome, "unit": "per station-year of the sampled measure",
            "extrapolation_established": extrap_ok, "draws": nd, "populations": out}


# ---------------------------------------------------------------------------
# response and loading summaries (pure)
# ---------------------------------------------------------------------------

def response_summary(scores):
    by = collections.defaultdict(list)
    for r in scores:
        by[(r["shape"], r["amplitude_mm"])].append(r)
    out = {}
    for (shape, amp), rs in sorted(by.items()):
        rec = [r for r in rs if r["recovered"] and not r["occupied"]]
        n = sum(1 for r in rs if not r["occupied"])
        out["%s@%g" % (shape, amp)] = {
            "n": n, "recall_any": len(rec) / n if n else None,
            "recall_high": sum(1 for r in rs if r["high_own"] and not r["occupied"]) / n if n else None,
            "timing_first_median_d": float(np.median([r["timing_first"] for r in rec])) if rec else None,
            "timing_last_median_d": float(np.median([r["timing_last"] for r in rec])) if rec else None,
            "fragmentation_mean": float(np.mean([r["distinct"] for r in rec])) if rec else None}
    # 2 replicates per cell: only the recall pooled over amplitudes (per shape) and over all shapes is read
    pooled = collections.defaultdict(list)
    for r in scores:
        if not r["occupied"]:
            pooled[r["shape"]].append(r)
            pooled["all"].append(r)
    for shape, rs in sorted(pooled.items()):
        out["pooled@" + shape] = {"n": len(rs), "recall_any": sum(r["recovered"] for r in rs) / len(rs),
                                  "recall_high": sum(r["high_own"] for r in rs) / len(rs)}
    return out


def match_share(a, b, shift_years=0):
    """Share of distinct episodes in `a` met by one in `b` (spans overlap after moving b by whole years,
    footprint sites within MATCH_KM)."""
    if not a:
        return None
    n = 0
    for d in a:
        for e in b:
            lo, hi = lg.shift_mjd(e["lo"], shift_years), lg.shift_mjd(e["hi"], shift_years)
            if hi < d["lo"] or lo > d["hi"]:
                continue
            if min_km(d["lat"], d["lon"], e["lat"], e["lon"]) <= MATCH_KM:
                n += 1
                break
    return n / len(a)


def loading_summary(base_res, load_res, refs=None):
    """Share of the baseline's distinct episodes (all and high-support) that the loading run reproduces, and
    the same share with the loading episodes moved by whole years (chance level)."""
    _, bd = distinct(eligible(base_res), None)
    _, ld = distinct(eligible(load_res), None)
    out = {}
    for name, sel in (("all", bd), ("high", [d for d in bd if lg.high_support(d)])):
        shifted = [match_share(sel, ld, y) for y in lg.SHIFT_YEARS]
        shifted = [s for s in shifted if s is not None]
        out[name] = {"baseline": len(sel), "loading_distinct": len(ld), "reproduced": match_share(sel, ld, 0),
                     "chance_mean": float(np.mean(shifted)) if shifted else None}
    return out


# ---------------------------------------------------------------------------
# shifted-origin tiling
# ---------------------------------------------------------------------------

def shifted_tiles(core=lg.CORE_DEG, margin=lg.MARGIN_DEG, dlat=SHIFT_DLAT, frac=SHIFT_FRAC):
    """Tiles with band edges moved by dlat and longitude pieces moved by frac of their width; same piece
    count rule and margins as `lineA_global.tiles`. Ids s<band>_<piece>."""
    edges = [-90.0] + [x for x in np.arange(-90.0 + dlat, 90.0, core).tolist()] + [90.0]
    edges = sorted(set(round(e, 6) for e in edges))
    out = collections.OrderedDict()
    for i in range(len(edges) - 1):
        la0, la1 = edges[i], edges[i + 1]
        c = math.cos(math.radians(min(abs(la0), abs(la1)) if la0 * la1 > 0 else 0.0))
        n = max(1, int(round(360.0 * c / core)))
        w = 360.0 / n
        e0, e1 = max(-90.0, la0 - margin), min(90.0, la1 + margin)
        m = margin / math.cos(math.radians(min(89.0, max(abs(e0), abs(e1)))))
        for j in range(n):
            lo0 = -180.0 + (j + frac) * w
            if n == 1:
                cb, eb = (la0, la1, -180.0, 180.0), (e0, e1, -180.0, 180.0)
            else:
                cb = (la0, la1, round(lg._wrap(lo0), 6), round(lg._wrap(lo0 + w), 6))
                eb = ((e0, e1, -180.0, 180.0) if w + 2 * m >= 360.0
                      else (e0, e1, round(lg._wrap(lo0 - m), 6), round(lg._wrap(lo0 + w + m), 6)))
            out["s%02d_%03d" % (i, j)] = {"core": cb, "ext": eb}
    return out


def shifted_owner(lat, lon, tiles_):
    for tid, b in tiles_.items():
        if lg.in_box([lat], [lon], b["core"])[0]:
            return tid
    return None


def shifted_table(st, tiles_=None):
    """Counts, K, passes and station lists of the shifted tiles (as the tile table; metadata only)."""
    tiles_ = tiles_ or shifted_tiles()
    lat, lon, first, end, years = st.lat, st.lon, st.first, st.end, st.years
    out, lists = collections.OrderedDict(), {}
    for tid, b in tiles_.items():
        core_n = int(lg.in_box(lat, lon, b["core"]).sum())
        if core_n == 0:
            continue
        ext = b["ext"]
        inside = lg.in_box(lat, lon, ext) & ((end - first) >= t2.MIN_YEARS * 365)
        sy = float(years[inside].sum())
        row = {"core": list(b["core"]), "ext": list(ext), "core_stations": core_n,
               "stations_counted": int(inside.sum()), "station_years": round(sy, 3), "K": t2.k_rule(sy),
               "not_blind": sorted(r for r, bx in lg.NOT_BLIND.items() if lg.box_overlaps(ext, bx))}
        if row["stations_counted"] < lg.MIN_TILE_STATIONS:
            row["run"] = False
        else:
            d = (lg._band_distance_km(lat, ext) if ext[2] == -180.0 and ext[3] == 180.0
                 else t2.km_to_box(lat, lon, ext))
            names = sorted(st.names[d <= t2.BUFFER_KM].tolist())
            ring = int(((d > t20.RING_KM[0]) & (d <= t20.RING_KM[1])).sum())
            lists[tid] = names
            row.update(run=True, input_stations=len(names), passes=list(t20.passes_rule(ring)))
        out[tid] = row
    return out, lists


def shifted_subset(tab, seed=SEED, per=SHIFT_PER_STRATUM):
    by = collections.defaultdict(list)
    for tid, row in tab.items():
        if row.get("run"):
            by[int(lg.density_stratum(row["stations_counted"]))].append(tid)
    out = []
    for s in sorted(by):
        out += sorted(by[s], key=lambda t: _hash_key(seed, "shifted", t))[:per]
    return out


def high_in_cores(tile_results, cores):
    """Distinct high-support episodes (census input) whose centroid lies in one of the boxes."""
    counts = lg.flag_counts(tile_results)
    eps = [e for r in tile_results.values() for e in r["episodes"]
           if e["lag"] in SCORE_LAGS and not e["flags"] and counts[(e["tile"], e["lag"])]["covered"]]
    dist = lg.distinct_from(eps, lg.join_episodes(eps)) if eps else []
    return [d for d in dist if lg.high_support(d)
            and any(lg.in_box([d["centroid"][0]], [d["centroid"][1]], c)[0] for c in cores)]


def shifted_compare(original_results, shifted_results, cores):
    a = high_in_cores(original_results, cores)
    b = high_in_cores(shifted_results, cores)
    return {"original_high": len(a), "shifted_high": len(b), "original_reproduced": match_share(a, b),
            "shifted_reproduced": match_share(b, a)}


# ---------------------------------------------------------------------------
# run-time estimate
# ---------------------------------------------------------------------------

def run_seconds(n_inputs, touched, rates=RATES, full=False):
    """(low, high) seconds of one run: station stage for the touched stations (all for a full run), network
    stage, ranking, overhead."""
    lo = hi = 0.0
    st = n_inputs if full else touched
    nb = rates.get("network_s_base", (0.0, 0.0))
    lo += st / rates["station_per_s"][1] + nb[0] + n_inputs * rates["network_s_per_station"][0]
    hi += st / rates["station_per_s"][0] + nb[1] + n_inputs * rates["network_s_per_station"][1]
    lo += rates["rank_s_base"][0] + rates["rank_s_per_station"][0] * n_inputs + rates["run_overhead_s"][0]
    hi += rates["rank_s_base"][1] + rates["rank_s_per_station"][1] * n_inputs + rates["run_overhead_s"][1]
    return lo, hi


def estimate(design, rates=RATES, shifted_inputs=None):
    tiles = design["tiles"]
    hours = collections.OrderedDict()

    def add(job, lo, hi):
        h = hours.setdefault(job, [0.0, 0.0])
        h[0] += lo / 3600.0
        h[1] += hi / 3600.0

    for tid, t in tiles.items():
        add("baseline", *run_seconds(t["input_stations"], 0, rates, full=True))
    for job in ("main", "control", "response"):
        for tid, runs in design["jobs"][job].items():
            n = tiles[tid]["input_stations"]
            for r in runs:
                full = any(i["kind"] == "translation" for i in r["injections"])
                touched = min(n, sum(i.get("n_touched", 0) for i in r["injections"]))
                add(job, *run_seconds(n, touched, rates, full=full))
    for tid in design["loading_tiles"]:
        add("loading", *run_seconds(tiles[tid]["input_stations"], 0, rates, full=True))
    for n in (shifted_inputs or []):
        add("shifted (later)", *run_seconds(n, 0, rates, full=True))
    big = max(t["input_stations"] for t in tiles.values()) if tiles else 0
    peak = big * (2 * rates["station_mb_per_station"] + rates["network_mb_per_station"]) / 1000.0
    now = [sum(v[0] for k, v in hours.items() if "later" not in k), sum(v[1] for k, v in hours.items()
                                                                         if "later" not in k)]
    return {"hours": {k: [round(v[0], 1), round(v[1], 1)] for k, v in hours.items()},
            "total_hours_without_shifted": [round(now[0], 1), round(now[1], 1)],
            "total_hours": [round(sum(v[0] for v in hours.values()), 1), round(sum(v[1] for v in hours.values()), 1)],
            "peak_disk_gb": round(peak, 1), "rates": rates}


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def cmd_design(a):
    with open(lg.TILE_FILE, encoding="utf-8") as f:
        tab = json.load(f)["tiles"]
    with lg.lock_cutoff():
        st = Stations.load(a.quality)
    d = build_design(tab, st, lock.LOCK_MJD, a.seed)
    d["tile_file_sha256"] = lk.sha256_file(lg.TILE_FILE)
    d["quality_sha256"] = lk.sha256_file(a.quality or runner.QUALITY)
    out = a.out or DESIGN_FILE
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=0, default=runner._json_default)
        f.write("\n")
    print(json.dumps({"counts": d["counts"], "tiles": {t: [v["role"], v["stratum"], v["K"], v["input_stations"],
                                                          "blind" if v["blind"] else "not blind"]
                                                       for t, v in d["tiles"].items()},
                      "control": d["control_tiles"], "response": d["response_tiles"],
                      "loading": d["loading_tiles"], "strata_available": d["strata_available"]}, indent=1))


def cmd_estimate(a):
    d = load_design(a.design)
    rates = dict(RATES)
    if a.rates:
        with open(a.rates, encoding="utf-8") as f:
            rates.update(json.load(f))
    shifted = None
    if a.shifted_plan and os.path.exists(a.shifted_plan):
        with open(a.shifted_plan, encoding="utf-8") as f:
            p = json.load(f)
        shifted = [p["table"][t]["input_stations"] for t in p["subset"]]
    print(json.dumps(estimate(d, rates, shifted), indent=1))


def smoke_runs(ctx, job, n, seed=SEED):
    """A small schedule on a smoke region (no edge margin): n main-design injections at the largest
    amplitudes, one of them zero, packed by the sparse rule."""
    with ctx.cutoff():
        st = Stations.load()
    keep = np.flatnonzero(np.isin(st.names, ctx.names))
    st = st.subset(keep)
    row = {"core": list(ctx.core), "ext": list(ctx.ext), "K": ctx.k}
    injs = main_injections(ctx.tid, row, st, 0, ctx.end_mjd, seed, edge=0.0)
    big = sorted([i for i in injs if i["amplitude_mm"] >= 8.0 and i["cell"]["footprint"] != "small"],
                 key=lambda i: i["id"])[:max(1, n - 1)]
    zero = [i for i in injs if i["amplitude_mm"] == 0.0][:1]
    return make_runs(job, ctx.tid, big + zero, ctx.k, seed)


def job_runs(a, ctx):
    if ctx.smoke:
        return smoke_runs(ctx, a.job, a.smoke_injections)
    return load_design(a.design)["jobs"][a.job].get(ctx.tid, [])


def cmd_baseline(a):
    ctx = context_from_args(a)
    print(json.dumps(run_baseline(ctx)["seconds"], indent=1))


def cmd_inject(a):
    ctx = context_from_args(a)
    if not os.path.exists(ctx.path("baseline.json")):
        raise SystemExit("no baseline for %s; run `baseline` first" % ctx.tid)
    runs = job_runs(a, ctx)
    if a.runs:
        want = set(a.runs.split(","))
        runs = [r for r in runs if r["run_id"] in want]
    write_json(ctx.path("schedule_%s.json" % a.job), runs)
    pos = tile_positions(ctx)
    for r in runs[:a.max_runs] if a.max_runs else runs:
        res = run_injected(ctx, r, pos)
        if res:
            print(r["run_id"], json.dumps({k: round(v, 1) for k, v in res["seconds"].items()}), flush=True)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def score_tile(ctx, job, refs):
    base = _load(ctx.path("baseline.json"))["tile_result"]
    runs = _load(ctx.path("schedule_%s.json" % job))
    scores, ret = [], {}
    for r in runs:
        p = ctx.path("results", r["run_id"] + ".json")
        if not os.path.exists(p):
            continue
        res = _load(p)["tile_result"]
        s, rt = score_run(base, res, r["injections"], refs)
        for x in s:
            x["run_id"] = r["run_id"]
            x["disturbed"] = rt["disturbed"]
        scores += s
        ret[r["run_id"]] = rt
    return scores, ret


def cmd_score(a):
    ctx = context_from_args(a)
    with ctx.cutoff():
        refs = lg.Refs.load(ctx.end_mjd)
        scores, ret = score_tile(ctx, a.job, refs)
    write_json(ctx.path("scores_%s.json" % a.job), {"scores": scores, "retention": ret})
    n = len(scores)
    print(json.dumps({"injections": n, "recovered": sum(s["recovered"] for s in scores),
                      "high_own": sum(s["high_own"] for s in scores),
                      "high_borrowed": sum(s["high_borrowed"] for s in scores),
                      "occupied": sum(s["occupied"] for s in scores),
                      "disturbed_runs": sum(1 for r in ret.values() if r["disturbed"]),
                      "cross_talk_recovered": sum(s["recovered"] for s in scores if s["amplitude_mm"] == 0)},
                     indent=1))
    if a.clean:
        clean_tile(ctx)


def clean_tile(ctx):
    """Delete the overlay and the station-stage outputs of a finished tile (results and scores stay)."""
    if os.path.exists(_dirty_path(ctx)):
        raise SystemExit("an injected run of %s did not finish; not cleaned" % ctx.tid)
    for d in (ctx.work_station, ctx.base_station, ctx.overlay, ctx.path("network_run"), ctx.path("network_base")):
        if os.path.exists(d):
            shutil.rmtree(d)


def cmd_fit(a):
    d = load_design(a.design)
    root = a.root or RUN_ROOT
    scores = []
    for tid in d["tiles"]:
        p = os.path.join(root, tid, "scores_main.json")
        if os.path.exists(p):
            scores += _load(p)["scores"]
    prim = [t for t, v in d["tiles"].items() if v["role"] == "primary"]
    valid = [t for t, v in d["tiles"].items() if v["role"] == "validation"]
    zero = [s for s in scores if s["amplitude_mm"] == 0]
    runs = collections.defaultdict(list)
    for s in scores:
        runs[s.get("run_id")].append(s)
    paired = [s for s in zero if any(o["amplitude_mm"] >= ZERO_ANCHOR_MM for o in runs[s.get("run_id")])]
    rec = [s for s in scores if s["recovered"] and s["amplitude_mm"] > 0]
    out = {"cross_talk_check": {"zero_injections": len(zero), "paired_with_8mm_or_more": len(paired),
                                "recovered": sum(1 for s in zero if s["recovered"]),
                                "recovered_when_paired": sum(1 for s in paired if s["recovered"])},
           "occupied": sum(1 for s in scores if s["occupied"]),
           "disturbed_runs": sorted({s["run_id"] for s in scores if s.get("disturbed")}),
           "disturbed_injections": sum(1 for s in scores if s.get("disturbed") and s["amplitude_mm"] > 0),
           "topk_slots_per_recovered_injection": ({"mean": float(np.mean([s["topk_slots"] for s in rec])),
                                                   "median": float(np.median([s["topk_slots"] for s in rec])),
                                                   "max": int(max(s["topk_slots"] for s in rec))} if rec else None)}
    covs = {t: v["covariates"] for t, v in d["tiles"].items()}
    for outcome in FIT_OUTCOMES + BORROWED_OUTCOMES:
        c = curve(scores, outcome, prim, boot=a.boot)
        out[outcome] = c
        if c.get("fitted"):
            beta = np.array(c["beta"])
            eff = tile_effects(scores, outcome, prim + valid, beta)
            out[outcome]["tile_effects"] = eff
            out[outcome]["extrapolation"] = ex = extrapolation(eff, covs, prim, valid)
            out[outcome]["strata"] = stratum_summary(eff, d["tiles"], d["strata_available"])
            out[outcome]["validation_populations"] = validation_populations(scores, beta, ex, covs, valid, outcome)
    controls = []
    for tid in d["control_tiles"]:
        p = os.path.join(root, tid, "scores_control.json")
        if os.path.exists(p):
            controls += _load(p)["scores"]
    out["controls"] = [{k: s.get(k) for k in ("id", "control", "amplitude_mm", "recovered", "high_own",
                                              "high_borrowed", "surviving", "surviving_borrowed", "cause",
                                              "cause_v2", "labels_v2")} for s in controls]
    write_json(os.path.join(root, "stageB_fit.json"), out)
    print(json.dumps({k: (v if not isinstance(v, dict) or "reference" not in v else v["reference"])
                      for k, v in out.items() if k != "controls"}, indent=1, default=str))


BOUND_CONTROL_PASS = "chain keeps large steps"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bound_gate(evaluation):
    """The registered gate of the bound (pre-registration sections 19.2.1 and 28): the bound is stated only if
    the earthquake control's reading is that the chain keeps large steps. "chain faulty" (top stratum not
    above chance) and "chance level invalid" (lowest stratum above chance, so the control is not read)
    both stop it. Returns (allowed, verdict)."""
    q = evaluation.get("quake_control") if "quake_control" in evaluation else evaluation
    verdict = ((q or {}).get("reading") or {}).get("verdict")
    if verdict is None:
        raise ValueError("no earthquake-control reading in the evaluation file")
    return verdict == BOUND_CONTROL_PASS, verdict


def survivors_from(evaluation):
    """{tile: survivors} from the census evaluation (`survivors_by_tile`, every run tile, zeros included)."""
    s = evaluation.get("survivors_by_tile")
    if s is None:
        raise ValueError("no survivors_by_tile in the evaluation file")
    return {str(k): int(v) for k, v in s.items()}


def evaluation_of(doc):
    """The census evaluation inside the stage-A results file: `T021_results.json` holds it under
    `evaluation` (beside `gate`, `code_commit`, `p_commit` and `seconds`); a bare evaluation (with
    `survivors_by_tile` at its top level) is taken as it is. Raises if neither layout is found."""
    if isinstance(doc, dict) and isinstance(doc.get("evaluation"), dict):
        return doc["evaluation"]
    if isinstance(doc, dict) and "survivors_by_tile" in doc:
        return doc
    raise ValueError("no census evaluation in the evaluation file (neither `evaluation` nor `survivors_by_tile` "
                     "at its top level)")


def cmd_bound(a):
    """Null bound per population from the stage-B fit and the census evaluation of stage A (its
    `survivors_by_tile` and the earthquake-control reading, which gates the bound)."""
    d = load_design(a.design)
    root = a.root or RUN_ROOT
    fit = _load(a.fit or os.path.join(root, "stageB_fit.json"))
    ev = evaluation_of(_load(a.evaluation))
    allowed, verdict = bound_gate(ev)
    if not allowed:
        r = {"computed": False, "reason": "earthquake control: %s; the bound is not stated" % verdict}
    else:
        r = null_bound(fit, d, survivors_from(ev))
    r["control_verdict"] = verdict
    r["evaluation_sha256"] = sha256_file(a.evaluation)
    write_json(os.path.join(root, "stageB_bound.json"), r)
    if r.get("computed"):
        print(json.dumps({k: [v["n"], round(v["bound_p50"], 6), round(v["bound_of_record"], 6),
                              v["extrapolated"], v["beyond_measured_density"]]
                          for k, v in r["populations"].items()}, indent=0))
    else:
        print(json.dumps(r))


def cmd_response(a):
    ctx = context_from_args(a)
    p = ctx.path("scores_response.json")
    if not os.path.exists(p):
        raise SystemExit("score the response job first (`score --job response`)")
    s = response_summary(_load(p)["scores"])
    write_json(ctx.path("response_summary.json"), s)
    print(json.dumps(s, indent=1))


def cmd_loading(a):
    ctx = context_from_args(a)
    if not ctx.smoke:
        d = load_design(a.design)
        if ctx.tid not in d["loading_tiles"]:
            raise lk.GateError("%s is not a loading tile of the design" % ctx.tid)
    if not os.path.exists(ctx.path("baseline.json")):
        raise SystemExit("no baseline for %s; run `baseline` first" % ctx.tid)
    run = {"run_id": "loading_%s_%s" % (a.mode, ctx.tid), "injections": []}
    res = run_injected(ctx, run, tile_positions(ctx), mode=a.mode)
    if res is None:
        res = _load(ctx.path("results", run["run_id"] + ".json"))
    base = _load(ctx.path("baseline.json"))["tile_result"]
    s = loading_summary(base, res["tile_result"])
    s["stations_with_prediction"] = sum(1 for v in res["loading_days"].values() if v)
    write_json(ctx.path("loading_summary_%s.json" % a.mode), s)
    print(json.dumps(s, indent=1))


def cmd_shifted(a):
    plan_path = a.plan_file or os.path.join(lg.EXPERIMENT, "stageB_shifted.json")
    if a.action == "plan":
        with lg.lock_cutoff():
            st = Stations.load(a.quality)
        tab, lists = shifted_table(st)
        sub = shifted_subset(tab)
        plan = {"rule": "band edges moved by %g degrees, longitude pieces by %g of their width; per density "
                        "stratum the %d run tiles first in sha256(seed, id) order" % (SHIFT_DLAT, SHIFT_FRAC,
                                                                                    SHIFT_PER_STRATUM),
                "seed": SEED, "subset": sub, "table": {t: tab[t] for t in sub},
                "lists_sha256": {t: hashlib.sha256("\n".join(lists[t]).encode("utf-8")).hexdigest() for t in sub}}
        with open(plan_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(plan, f, indent=1)
            f.write("\n")
        print(json.dumps({t: [tab[t]["input_stations"], tab[t]["K"], tab[t]["not_blind"]] for t in sub}, indent=1))
        return
    plan = _load(plan_path)
    if a.action == "run":
        token = registered_token()                     # refused until stage B is registered and stage A done
        with lg.lock_cutoff():
            st = Stations.load()
        tab, lists = shifted_table(st)
        root = a.root or os.path.join(RUN_ROOT, "shifted")
        for tid in plan["subset"]:
            row = tab[tid]
            if lg.t19._canonical(row) != plan["table"][tid]:
                raise lk.GateError("the shifted table changed since the plan")
            ctx = Context(tid, row["core"], row["ext"], row["K"], row["passes"], lists[tid], lg.END_DATE, root, token)
            ctx.verify, ctx.verify_seed = a.verify, a.verify_seed
            if not os.path.exists(ctx.path("baseline.json")):
                run_baseline(ctx)
        return
    if a.action == "compare":
        root = a.root or os.path.join(RUN_ROOT, "shifted")
        shifted = {t: _load(os.path.join(root, t, "baseline.json"))["tile_result"] for t in plan["subset"]
                   if os.path.exists(os.path.join(root, t, "baseline.json"))}
        orig = {}
        rd = os.path.join(lg.OUT, "tile_results")
        for fn in sorted(os.listdir(rd)) if os.path.isdir(rd) else []:
            orig[fn[:-5]] = _load(os.path.join(rd, fn))
        cores = [plan["table"][t]["core"] for t in shifted]
        r = shifted_compare(orig, shifted, cores)
        write_json(os.path.join(root, "shifted_compare.json"), r)
        print(json.dumps(r, indent=1))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def where(p):
        cache.add_options(p)
        g = p.add_mutually_exclusive_group()
        g.add_argument("--tile", help="stage-B tile (refused until the registration gate passes)")
        g.add_argument("--smoke", help="tuning or control region: %s" % ", ".join(SMOKE_REGIONS))
        p.add_argument("--root", help="output root (default %s; smoke: %s)" % (RUN_ROOT, TMP_ROOT))
        p.add_argument("--design", default=DESIGN_FILE)

    p = sub.add_parser("design")
    p.add_argument("--out")
    p.add_argument("--quality", default=runner.QUALITY)
    p.add_argument("--seed", type=int, default=SEED)
    p = sub.add_parser("estimate")
    p.add_argument("--design", default=DESIGN_FILE)
    p.add_argument("--rates", help="JSON with measured rates that replace the defaults")
    p.add_argument("--shifted-plan", default=os.path.join(lg.EXPERIMENT, "stageB_shifted.json"))
    p = sub.add_parser("baseline")
    where(p)
    p = sub.add_parser("inject")
    where(p)
    p.add_argument("--job", choices=("main", "control", "response"), default="main")
    p.add_argument("--runs", help="comma-separated run ids (default: all of the job on the tile)")
    p.add_argument("--max-runs", type=int)
    p.add_argument("--smoke-injections", type=int, default=2)
    p = sub.add_parser("score")
    where(p)
    p.add_argument("--job", choices=("main", "control", "response"), default="main")
    p.add_argument("--clean", action="store_true",
                   help="afterwards delete the tile's overlay and station-stage outputs (after its last job)")
    p = sub.add_parser("fit")
    p.add_argument("--design", default=DESIGN_FILE)
    p.add_argument("--root")
    p.add_argument("--boot", type=int, default=BOOT)
    p = sub.add_parser("bound")
    p.add_argument("--design", default=DESIGN_FILE)
    p.add_argument("--root")
    p.add_argument("--fit", help="stage-B fit (default <root>/stageB_fit.json)")
    p.add_argument("--evaluation", required=True,
                   help="stage-A results file T021_results.json (its evaluation: survivors_by_tile and the "
                        "earthquake-control reading)")
    p = sub.add_parser("response")
    where(p)
    p = sub.add_parser("loading")
    where(p)
    p.add_argument("--mode", choices=LOADING_MODES, default="alone")
    p = sub.add_parser("shifted")
    cache.add_options(p)
    p.add_argument("action", choices=("plan", "run", "compare"))
    p.add_argument("--plan-file")
    p.add_argument("--quality", default=runner.QUALITY)
    p.add_argument("--root")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    return {"design": cmd_design, "estimate": cmd_estimate, "baseline": cmd_baseline, "inject": cmd_inject,
            "score": cmd_score, "fit": cmd_fit, "bound": cmd_bound, "response": cmd_response, "loading": cmd_loading,
            "shifted": cmd_shifted}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
