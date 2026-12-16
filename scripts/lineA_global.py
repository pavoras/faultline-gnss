"""Line A variant P over the whole network, data before 2019-01-01: the global
census (stage A of plan step 2).

Variant P (decision D025, frozen reference at P_COMMIT) is executed by
separately registered kernels checked against that reference at startup. Only the
tiling, the ownership of episodes, the attribution to known causes and the
census are new; they read P's top-K episodes and do not change them.

Tiling
  Core tiles are bands of CORE_DEG degrees of latitude, each cut into
  round(360 cos(phi) / CORE_DEG) equal pieces of longitude, phi the band edge
  nearest the equator. P runs on the extended tile: the core widened by
  MARGIN_DEG of latitude and MARGIN_DEG / cos(phi') of longitude (phi' the
  extended edge furthest from the equator), exactly as on a T020 region: the
  station stage on the stations within 2800 km of the extended box, the
  network stage with `--region` = the extended box, the tier-2 ranking at the
  extended box's K (K = max(10, round(SY / 100))). A tile runs if its
  extended box holds at least MIN_TILE_STATIONS stations with three or more
  years of data and its core holds at least one station. An episode belongs to
  the tile whose core holds the mean position of its footprint sites. In a
  tiled run a tile also keeps an episode whose centroid lies in another core
  when that core's tile does not run, or when one of the episode's detection
  sites lies outside that tile's extended box (that tile cannot see the
  episode whole); the others are dropped. Episodes of neighbouring tiles that describe the same
  movement are joined in the census (distinct episodes).

Subcommands
  tiles     write the tile table (experiments/T021_global/tiles.json) from the
            station quality table (metadata only: positions, dates and day
            counts before 2019-01-01): boxes, K, passes, counts and the sha256
            of every tile's station list.
  inputs    write the inputs file of the pre-registration.
  run       the gated run (refuses unless the pre-registration files are
            committed and pushed, the code equals the registered commit, P's
            modules equal P_COMMIT, the tile table matches the quality table,
            every registered setting and file matches, enough disk is free and
            the run log holds no result). Per tile: station stage, network
            stage, ranking (overlapped with the next tile's station stage),
            the tile's result file, then the tile's fields are deleted.
            `--resume` continues an interrupted run of the same code commit,
            keeping the tile results whose sha256 the run log records.
            Then the evaluation: stream flags, season check, lag-30 rule,
            distinct episodes, attribution, chance counts, census, map.
  smoke     ranking, attribution and census on ONE TUNING region (data before
            2018-01-01), reusing existing station-stage and network-stage
            output of P; for timing and for the label rates on tuning data.
  estimate  run time and disk estimate from the tile table and measured rates.

Locked hold-out: no station data dated 2019-01-01 or later are read (the
station stage reads through `faultline.lock` with `--end 2019-01-01`; the
network stage and the ranking refuse grids that reach that day). The tier-2
date limit is raised to exactly 2019-01-01 inside `lock_cutoff`, never further.
The earthquake catalogue is read through `faultline.lock.read_catalogue_prelock`
(reading stops at the first row dated 2019-01-01 or later) and cut again at
the caller's limit; known-event rows starting on or after the limit are
skipped by the tier-2 reader.
"""
import argparse
import collections
import contextlib
import datetime as dt
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.pool import ThreadPool
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)
from faultline import lineb_look as lk  # noqa: E402
from faultline import lineb_power as lb  # noqa: E402   (Global CMT nodal-plane convention)
from faultline import lock  # noqa: E402
from faultline import network_stage as ns  # noqa: E402
from faultline import tier2 as t2  # noqa: E402
from faultline.sources import POISSON, RIGIDITY_PA, RectangularFault  # noqa: E402
from faultline.io_ngl import date_to_mjd  # noqa: E402
import lineA_tier2 as runner  # noqa: E402   (network-run reader, ring configuration, steps and quality paths)
import lineA_T019 as t19  # noqa: E402   (P's options and network flags)
import lineA_T020 as t20  # noqa: E402   (stage commands, gate helpers, coverage, season check)
import lineA_tile_rank as tr  # noqa: E402
import lineA_cache as cache  # noqa: E402
import lineA_equivalence as equivalence  # noqa: E402

PREREG_MD = "prereg/T021_global_census.md"
PREREG_INPUTS = "prereg/T021_inputs.json"
EXECUTION_MD = "prereg/T021_execution.md"
P_COMMIT = t20.P_COMMIT
P_FROZEN_PATHS = t20.P_FROZEN_PATHS
EXPERIMENT = os.path.join(REPO, "experiments", "T021_global")
TILE_FILE = os.path.join(EXPERIMENT, "tiles.json")
OUT = r"D:\Faultline\runs\T021_global"
RUN_LOG = r"D:\Faultline\runs\T021_global.runlog.jsonl"
SMOKE_ROOT = r"D:\Faultline\runs\T021_smoke"
END_DATE = "2019-01-01"
DISK_MIN_GB = 30.0               # largest tile: about 4.5 GB station + 11 GB network output, plus the next station stage

COMCAT_CSV = r"D:\Faultline\raw\catalogs\comcat\comcat_M5_19940101_20261212_retr20261212T011518Z.csv"
COMCAT_META = r"D:\Faultline\raw\catalogs\comcat\comcat_M5_19940101_20261212_retr20261212T011518Z.json"
KNOWN_LISTS = {"cascadia": r"D:\Faultline\raw\catalogues\T018\cascadia.csv",
               "hawaii": r"D:\Faultline\raw\catalogues\T018\hawaii.csv",
               "swjapan": r"D:\Faultline\raw\catalogues\T018\swjapan.csv",
               "guerrero_oaxaca": r"D:\Faultline\raw\catalogues\T020\guerrero_oaxaca.csv",
               "hikurangi": r"D:\Faultline\raw\catalogues\T021\hikurangi.csv",   # replaceable until the pre-registration commit
               "boso": r"D:\Faultline\raw\catalogues\T020\boso.csv"}
# A list whose systematic sources end before its last rows: rows starting after this date are left out, so its
# validity period ends with the systematic part (Hikurangi: Wallace and Beavan 2010, complete for 2002 to 2010;
# the 2014-15 offshore rows come from a non-systematic source).
LIST_COMPLETE_END = {"hikurangi": "2010-12-31"}
VOLCANIC_KINDS = ("eruption", "intrusion", "summit_deflation", "summit_inflation_onset")
NOT_BLIND = dict(t2.REGIONS, **t20.REGIONS)       # tuning and T020 regions: their tiles are marked, never blind

CORE_DEG = 6.0
MARGIN_DEG = 2.5
MIN_TILE_STATIONS = 10
LAGS = t20.LAGS                                   # 3, 7, 14, 30
PRIMARY_LAGS = t20.PRIMARY_LAGS                   # 3, 7, 14
OPTIONS_P = t20.OPTIONS_P
NETWORK_FLAGS_P = t20.NETWORK_FLAGS_P
CAP = t20.CAP

# stream flags (T020 rules without the list-based saturation flag)
COVER_NORM_MAX = t20.COVER_NORM_MAX
ABOVE_CAP_MAX = t20.ABOVE_CAP_MAX
TILE_FLAGGED_MAX_SHARE = 0.5                      # above: the tile is not covered at that lag

# attribution
JOIN_KM = t2.MATCH_KM
QUAKE_MIN_MAG = 5.0
QUAKE_RADIUS_A, QUAKE_RADIUS_B = 0.5, 0.79        # co-seismic radius 10^(a M - b) km
POST_RADIUS_FACTOR = 1.0
POST_DAYS = ((8.0, 365), (7.0, 90), (6.0, 30))       # (minimum magnitude, days after the origin)
STEP_QUAKE_BEFORE_DAYS = 30
KNOWN_TOL_DAYS = t2.CATALOGUE_TOL_DAYS
EDGE_GAP_SHARE = 0.5
SEASON_KM = 300.0
SEASON_DAYS = t2.SEASON_DAYS
SEASON_ALPHA = 0.01
LABEL_ORDER = ("known_volcanic", "known_sse", "earthquake", "equipment", "edge_gap", "common_mode", "seasonal")
DATED_LABELS = ("known_volcanic", "known_sse", "earthquake", "equipment", "edge_gap")
SHIFT_YEARS = t2.SHIFT_YEARS
SHIFT_MIN_USABLE = 6
SHIFT_MIN_PRESENT = 0.5

# census v2 (high-support class, random-date chance level, chance-corrected precision, noise rate)
HIGH_MIN_STREAMS = 8                              # in-sample limit (read off the tuning smoke)
HIGH_ALL_LAGS = (3, 7, 14)
CHANCE_DRAWS = 1000
CHANCE_SEED = 20261214
SATURATION_P = 0.3
STRICT_COVER = 0.5
STRICT_KM = 50.0
CONTRAST_MIN = 3.0
CONTRAST_SD = 2.0
QUIET_KM = 200.0                                  # quiet tile: no M >= 5 and no compiled entry this close to its box
DENSITY_STRATA = (50, 200)                        # stations counted: < 50, 50..199, >= 200
EQUIP_SHARE = 0.5                                 # class equipment label: steps at this share of footprint stations
LIST_COVER_MAX = 0.3                              # a list is testable if its median 90-day coverage is below this
LIST_COVER_SPAN = 90
LIST_COVER_KM = 100.0
LIST_VALID_MARGIN = 30                            # days: an episode is list-testable inside [first - 30, last + 30]
FP_MIN_PRESENT = 3                                # draw window: max(3, half) of the footprint stations present
QUIET_MIN_EXPECTED = 5.0                          # a density stratum carries a noise statement if its quiet tiles
QUIET_RATE_REF = 10.8                             # expect this many at the reference rate per 1000 core SY (central
                                                  # Europe and central US re-scored, 87 / 8080 SY; in-sample)
NOISE_ALPHA = 0.05                                # two-sided, Holm over the strata with a statement
CONTROL_MIN_MAG = 6.5                             # earthquake positive control: M >= 6.5 ...
CONTROL_MIN_STATIONS = 15                         # ... with this many stations with data inside r(M) at its time
GCMT_NDK = r"D:\Faultline\raw\catalogs\gcmt\jan76_dec20.ndk"   # Global CMT, read only up to 2019-01-01
GCMT_MAX_DT_S = 60.0                             # control event -> Global CMT: |origin time difference| <= 60 s,
GCMT_MAX_KM = 100.0                               # epicentre to reference hypocentre <= 100 km,
GCMT_MAX_DMAG = 0.7                               # |Mw(GCMT) - M(ComCat)| <= 0.7; nearest in time among those
DISP_K = 3                                        # displacement read at the k-th largest station (minimum footprint)
DISP_EDGES_MM = (2.0, 5.0, 20.0)                  # strata: < 2, 2-5, 5-20, >= 20 mm (horizontal, k-th station)
DISP_FALLBACK = "no_mechanism"                    # control events without a Global CMT match: r(M) only, unstratified
DISP_MIN_TOP_M = 1000.0                           # model fault lowered so that its top edge is at least 1 km deep
# Wells, D. L., and K. J. Coppersmith (1994), Bull. Seismol. Soc. Am. 84(4), 974-1002, Table 2A (p. 990), all slip
# types: log(RLD) = -2.44 + 0.59 M (167 events), log(RW) = -1.01 + 0.32 M (153 events), M 4.8 to 8.1; RLD subsurface
# rupture length (km), RW down-dip rupture width (km).
WC94_LENGTH = (-2.44, 0.59)
WC94_WIDTH = (-1.01, 0.32)

ATTRIBUTION = {
    "unit": "distinct episode (owned top-K episodes of unflagged streams joined where their detection spans "
            "overlap in time and two footprint sites lie within 100 km); its matching span is the union of "
            "its members' [first - 1.5 lag, last + 1.5 lag]",
    "order": list(LABEL_ORDER),
    "known_volcanic": "an entry of the compiled lists with kind in %s overlaps the span (dates widened by %d days) "
                      "and lies within 100 km + patch_km of a footprint site" % (list(VOLCANIC_KINDS), KNOWN_TOL_DAYS),
    "known_sse": "the same for every other entry (location-weak entries are not used)",
    "earthquake": "a ComCat event (M >= %.1f, type earthquake) with origin inside the span within 10^(%.2f M - %.2f) "
                  "km of a footprint site (co-seismic), or with origin up to D(M) days before the span within %.0f "
                  "times that distance (post-seismic; (minimum M, D) = %s), or an NGL code-2 step at a footprint "
                  "station from "
                  "%d days before the span to its end" % (QUAKE_MIN_MAG, QUAKE_RADIUS_A, QUAKE_RADIUS_B,
                                                          POST_RADIUS_FACTOR, POST_DAYS, STEP_QUAKE_BEFORE_DAYS),
    "equipment": "an NGL code-1 step at a footprint station inside the span",
    "edge_gap": "a member has at least %g of its footprint sites affected: the site's first or last valid grid "
                "time, or a run of invalid grid times longer than the lag, lies inside the member's span"
                % EDGE_GAP_SHARE,
    "common_mode": "the episode has no pass-B member and every pass-A member with the label defined carries "
                   "tier-2's common-mode label (no pass-B detection above u_k within 100 km in the span)",
    "seasonal": "of the n other distinct episodes of the same list within %.0f km that peak in other calendar "
                "years, k peak within %d days of its day of the year, and P(X >= k) < %g for X binomial "
                "(n, %d / 365.25)" % (SEASON_KM, SEASON_DAYS, SEASON_ALPHA, 2 * SEASON_DAYS + 1),
    "loading": "not checked in stage A (no amplitude in mm is attached to an episode); part of the follow-up",
    "unexplained": "first census only (described): none of the labels applies; the census statistic is census_v2",
}
MOVED_SPAN_DESCRIPTION = {
    "primary_list": "distinct episodes joined over lags 3, 7 and 14 (a lag that fails the season check is left "
                    "out), all unflagged streams of both passes and neighbourhoods, all tiles",
    "statistic": "U = the number of distinct episodes without a label; E = the sum over the episodes of the share "
                 "of usable whole-year shifts (-5..+5) at which the dated labels (%s), re-evaluated with the "
                 "episode's span moved by the shift, leave it without a label (common_mode and seasonal kept as "
                 "observed); a shift is usable if, for every member, the moved span lies inside the grid and at least "
                 "max(3, half) of its footprint sites have a valid grid time inside it (edge_gap is then judged on "
                 "those sites); "
                 "episodes with fewer than %d usable shifts are counted but left out of U and E. Reported: U, E, "
                 "U / E, and per shift the paired counts (observed and moved, same episodes)"
                 % (", ".join(DATED_LABELS), SHIFT_MIN_USABLE),
    "reading": "U / E below 1: the labels attach more often than at chance; U itself is not a count of new "
               "phenomena: top K is always filled and there is no false-alarm level",
    "secondary": "the same per lag (3, 7, 14; lag 30 only if kept) and per owner tile, described only",
}


# ---------------------------------------------------------------------------
# tiling (pure)
# ---------------------------------------------------------------------------

def _wrap(lon):
    return (float(lon) + 180.0) % 360.0 - 180.0


def band_layout(core=CORE_DEG):
    """[(lat0, lat1, n_lon)] of the latitude bands."""
    nb = int(round(180.0 / core))
    out = []
    for i in range(nb):
        la0 = -90.0 + i * core
        la1 = min(90.0, la0 + core)
        c = math.cos(math.radians(min(abs(la0), abs(la1)) if la0 * la1 > 0 else 0.0))
        out.append((la0, la1, max(1, int(round(360.0 * c / core)))))
    return out


def tiles(core=CORE_DEG, margin=MARGIN_DEG):
    """Ordered dict id -> {"core": box, "ext": box}; boxes (lat0, lat1, lon0, lon1), lon0 > lon1 across the
    date line, (-180, 180) for a whole band."""
    out = collections.OrderedDict()
    for i, (la0, la1, n) in enumerate(band_layout(core)):
        w = 360.0 / n
        e0, e1 = max(-90.0, la0 - margin), min(90.0, la1 + margin)
        m = margin / math.cos(math.radians(min(89.0, max(abs(e0), abs(e1)))))
        for j in range(n):
            lo0 = -180.0 + j * w
            if n == 1:
                cb, eb = (la0, la1, -180.0, 180.0), (e0, e1, -180.0, 180.0)
            else:
                cb = (la0, la1, round(lo0, 6), round(lo0 + w, 6))
                eb = ((e0, e1, -180.0, 180.0) if w + 2 * m >= 360.0
                      else (e0, e1, round(_wrap(lo0 - m), 6), round(_wrap(lo0 + w + m), 6)))
            out["b%02d_%03d" % (i, j)] = {"core": cb, "ext": eb}
    return out


def in_box(lat, lon, box):
    """ns.in_box with a whole-band box (-180, 180) taken as every longitude."""
    if box[2] == -180.0 and box[3] == 180.0:
        lat = np.asarray(lat, dtype=np.float64)
        return (lat >= box[0]) & (lat <= box[1])
    return ns.in_box(lat, lon, box)


def owner_tile(lat, lon, core=CORE_DEG):
    """The id of the core tile that holds a point (half-open cells, so exactly one)."""
    layout = band_layout(core)
    i = min(len(layout) - 1, max(0, int(math.floor((lat + 90.0) / core))))
    n = layout[i][2]
    j = min(n - 1, max(0, int(math.floor((_wrap(lon) + 180.0) / (360.0 / n)))))
    return "b%02d_%03d" % (i, j)


def centroid(lat, lon):
    """Mean position (degrees) of points on the sphere."""
    v = t2._unit_vectors(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)).mean(axis=0)
    v = v / np.linalg.norm(v)
    return float(math.degrees(math.asin(max(-1.0, min(1.0, v[2]))))), float(math.degrees(math.atan2(v[1], v[0])))


def box_overlaps(a, b):
    """True if two boxes share area (both may cross the date line)."""
    if a[0] > b[1] or b[0] > a[1]:
        return False

    def spans(bx):
        if bx[2] == -180.0 and bx[3] == 180.0:
            return [(-180.0, 180.0)]
        lo0, lo1 = _wrap(bx[2]), _wrap(bx[3])
        return [(lo0, lo1)] if lo0 <= lo1 else [(lo0, 180.0), (-180.0, lo1)]
    return any(p0 <= q1 and q0 <= p1 for p0, p1 in spans(a) for q0, q1 in spans(b))


def box_text(box):
    return ",".join("%g" % x for x in box)


# ---------------------------------------------------------------------------
# tile table (metadata only)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def lock_cutoff():
    with t20.lock_cutoff():
        yield


def list_text(tid, ext, stations):
    return ("# T021 %s: stations with data before %s within %g km of the box %s\n"
            % (tid, END_DATE, t2.BUFFER_KM, box_text(ext))) + "\n".join(stations) + "\n"


def quiet_refs():
    """(earthquakes M >= 5 before 2019-01-01, compiled-list positions) for the quiet-tile rule."""
    with lock_cutoff():
        q = read_comcat(COMCAT_CSV, COMCAT_META, lock.LOCK_MJD)
        k = read_known()
    return (q["lat"], q["lon"]), (k["lat"], k["lon"])


def _box_distances(lat, lon, box, limits):
    """Distances for comparisons at the specified limits, using the same edge samples as km_to_box."""
    if box[2] == -180.0 and box[3] == 180.0:
        return _band_distance_km(lat, box)
    from scipy.spatial import cKDTree
    a, b, x, y = box
    width = (y - x) % 360.0 if x > y else y - x
    step = 0.05
    xs = x + np.linspace(0.0, width, max(2, int(width / step) + 1))
    ys = np.linspace(a, b, max(2, int((b - a) / step) + 1))
    la = np.r_[np.full(len(xs), a), np.full(len(xs), b), ys, ys]
    lo = np.r_[xs, xs, np.full(len(ys), x), np.full(len(ys), x + width)]
    lo = (lo + 180.0) % 360.0 - 180.0
    # Chord and great-circle distance give the same order. Resolve possible
    # roundoff at any decision boundary by testing the whole sampled edge.
    tree = cKDTree(ns.unit_vectors(la, lo))
    _, i = tree.query(ns.unit_vectors(lat, lon), workers=4)
    d = ns.great_circle_km(lat, lon, la[i], lo[i])
    d[in_box(lat, lon, box)] = 0.0
    near = np.zeros(len(d), bool)
    for limit in limits:
        near |= np.abs(d - limit) < 1e-5
    if near.any():
        d[near] = t2.km_to_box(lat[near], lon[near], box)
    return d


def quiet_tile(ext, quakes, known, km=QUIET_KM):
    """No catalogued earthquake (M >= 5, before 2019) and no compiled-list entry within `km` of the box (the
    core in the tile table)."""
    def nearby(lat, lon):
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        if km >= 0 and in_box(lat, lon, ext).any():
            return True
        # A degree of latitude alone costs more than 110 km on this sphere.
        use = (lat >= ext[0] - km / 110) & (lat <= ext[1] + km / 110)
        return use.any() and (_box_distances(lat[use], lon[use], ext, (km,)) <= km).any()
    return bool(not nearby(*quakes) and not nearby(*known))


def tile_table(quality, refs=None):
    """Every tile with stations: boxes, counts, K, passes, the station list (sha256), the regions it is not
    blind to and the quiet flag; tiles below the station minimum are listed with the reason."""
    quakes, known = refs or quiet_refs()
    with lock_cutoff():
        names, lat, lon, first, end, years = t2.read_station_spans(quality)
        out, lists = collections.OrderedDict(), {}
        for tid, b in tiles().items():
            core_n = int(in_box(lat, lon, b["core"]).sum())
            if core_n == 0:
                continue
            ext = b["ext"]
            inside = in_box(lat, lon, ext) & ((end - first) >= t2.MIN_YEARS * 365)
            sy = float(years[inside].sum())
            csy = float(years[in_box(lat, lon, b["core"]) & ((end - first) >= t2.MIN_YEARS * 365)].sum())
            row = {"core": list(b["core"]), "ext": list(ext), "core_stations": core_n,
                   "stations_counted": int(inside.sum()), "station_years": round(sy, 3),
                   "core_station_years": round(csy, 3), "K": t2.k_rule(sy),
                   "not_blind": sorted(r for r, bx in NOT_BLIND.items() if box_overlaps(ext, bx)),
                   "quiet": quiet_tile(b["core"], quakes, known)}
            if row["stations_counted"] < MIN_TILE_STATIONS:
                row["run"] = False
                row["reason"] = "fewer than %d stations with 3 years in the extended box" % MIN_TILE_STATIONS
            else:
                d = _box_distances(lat, lon, ext, (t2.BUFFER_KM, *t20.RING_KM))
                st = sorted(names[d <= t2.BUFFER_KM].tolist())
                ring = int(((d > t20.RING_KM[0]) & (d <= t20.RING_KM[1])).sum())
                text = list_text(tid, ext, st)
                lists[tid] = text
                row.update(run=True, input_stations=len(st), ring_stations_400_1500_km=ring,
                           passes=list(t20.passes_rule(ring)),
                           list_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
            out[tid] = row
    return out, lists


def _band_distance_km(lat, box):
    """Distance to a whole-longitude band."""
    lat = np.asarray(lat, dtype=float)
    return np.where(lat < box[0], (box[0] - lat), np.where(lat > box[1], lat - box[1], 0.0)) * (
        math.pi * ns.EARTH_RADIUS_KM / 180.0)


TILE_RULE = ("core tiles: %g-degree latitude bands, each cut into round(360 cos(phi) / %g) equal longitude pieces "
             "(phi the band edge nearest the equator); extended box = core widened by %g degrees of latitude and "
             "%g / cos(phi') degrees of longitude (phi' the extended edge furthest from the equator); a tile runs if "
             "its extended box holds at least %d stations with a span of 3 years before %s and its core holds a "
             "station; K = max(%d, round(SY / %g)) of the extended box; input stations within %g km of it; pass B "
             "if at least %d stations lie %g to %g km from it; quiet if no ComCat earthquake of M >= %g (1994 to "
             "2018) and no compiled-list entry lies within %g km of the core"
             % (CORE_DEG, CORE_DEG, MARGIN_DEG, MARGIN_DEG, MIN_TILE_STATIONS, END_DATE, t2.K_MIN, t2.SY_PER_K,
                t2.BUFFER_KM, t20.PASS_B_MIN_RING_STATIONS, t20.RING_KM[0], t20.RING_KM[1], QUAKE_MIN_MAG, QUIET_KM))


def cmd_tiles(a):
    tab, _ = tile_table(a.quality)
    os.makedirs(EXPERIMENT, exist_ok=True)
    with open(TILE_FILE, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"rule": TILE_RULE, "quality_sha256": lk.sha256_file(a.quality), "tiles": tab}, f, indent=1)
        f.write("\n")
    run = [r for r in tab.values() if r["run"]]
    print("tiles with stations %d, run %d, input stations summed %d, core stations not run %d"
          % (len(tab), len(run), sum(r["input_stations"] for r in run),
             sum(r["core_stations"] for r in tab.values() if not r["run"])))


def check_tiles(audit=None):
    # Hash only the pre-lock reference coordinates used by the quiet rule.
    # The registered table itself is checked on every invocation, also on a hit.
    refs = quiet_refs()
    quality = lk.sha256_file(runner.QUALITY)
    key = cache.digest(cache.version(sys.modules[__name__], t2, ns, t20, lock), quality,
                       TILE_RULE, NOT_BLIND, lock.LOCK_MJD, t2.MIN_YEARS,
                       *(array for pair in refs for array in pair))

    def build():
        result = tile_table(runner.QUALITY, refs)
        if lk.sha256_file(runner.QUALITY) != quality:
            raise lk.GateError("station quality changed during tile calculation")
        return result

    audit = audit or cache.Audit()
    (tab, lists), _ = cache.record("tiles", key, build, audit=audit)
    print("tile cache", json.dumps(audit.summary()))
    with open(TILE_FILE, encoding="utf-8") as f:
        reg = json.load(f)
    if t19._canonical(tab) != reg["tiles"]:
        raise lk.GateError("the tile table differs from the quality table; rerun `tiles`")
    if set(lists) != {tid for tid, row in tab.items() if row["run"]} or any(
            hashlib.sha256(text.encode()).hexdigest() != tab[tid]["list_sha256"] for tid, text in lists.items()):
        raise lk.GateError("station lists differ from the tile table")
    return tab, lists


# ---------------------------------------------------------------------------
# references: earthquake catalogue, steps, compiled lists (dates before the limit only)
# ---------------------------------------------------------------------------

def read_comcat(csv_path, meta_path, cutoff_mjd):
    """ComCat events (type earthquake, M >= QUAKE_MIN_MAG) with origin before `cutoff_mjd`, sorted by time:
    dict of arrays mjd, lat, lon, mag. Read through the lock reader (stops at 2019-01-01); a limit after the
    lock is refused."""
    if cutoff_mjd > lock.LOCK_MJD:
        raise lk.GateError("earthquake catalogue limit after the data lock")
    rows = lock.read_catalogue_prelock(csv_path, meta_path)
    mjd, lat, lon, mag = [], [], [], []
    for r in rows:
        if r["mjd"] >= cutoff_mjd:
            break
        if r.get("type", "earthquake") != "earthquake" or not r.get("mag"):
            continue
        m = float(r["mag"])
        if m < QUAKE_MIN_MAG:
            continue
        mjd.append(r["mjd"])
        lat.append(float(r["latitude"]))
        lon.append(_wrap(float(r["longitude"])))
        mag.append(m)
    out = {"mjd": np.asarray(mjd, dtype=float), "lat": np.asarray(lat), "lon": np.asarray(lon),
           "mag": np.asarray(mag)}
    if len(out["mjd"]) and (out["mjd"].max() >= cutoff_mjd or np.any(np.diff(out["mjd"]) < 0)):
        raise ValueError("earthquake catalogue beyond its limit or out of order")
    return out


def read_known(paths=None):
    """Entries of the compiled lists (tier-2 reader: rows starting at or after the tier-2 limit are skipped);
    location-weak entries are left out. Arrays start, end, lat, lon, patch, volcanic, and the ids."""
    rows = []
    for name, p in sorted((paths or KNOWN_LISTS).items()):
        end = LIST_COMPLETE_END.get(name)
        end = t2.date_to_mjd(dt.date.fromisoformat(end)) if end else None
        for c in t2.read_catalogue(p):
            if c["weak"] or (end is not None and c["start_mjd"] > end):
                continue
            rows.append((c["start_mjd"], c["end_mjd"], c["lat"], c["lon"], c["patch_km"],
                         c["kind"] in VOLCANIC_KINDS, "%s:%s" % (name, c["id"])))
    if not rows:
        return {"start": np.zeros(0), "end": np.zeros(0), "lat": np.zeros(0), "lon": np.zeros(0),
                "patch": np.zeros(0), "volcanic": np.zeros(0, bool), "ids": []}
    a = list(zip(*rows))
    return {"start": np.asarray(a[0], float), "end": np.asarray(a[1], float), "lat": np.asarray(a[2], float),
            "lon": np.asarray(a[3], float), "patch": np.asarray(a[4], float), "volcanic": np.asarray(a[5], bool),
            "ids": list(a[6])}


class Refs:
    """The dated references of the attribution."""

    def __init__(self, steps1, steps2, quakes, known, list_coverage=None, spans=None):
        self.steps1, self.steps2, self.quakes, self.known = steps1, steps2, quakes, known
        self.list_coverage = list_coverage or {}
        self.periods = list_periods(known)
        self.spans = spans                                  # station -> (first day, end day exclusive) or None

    @classmethod
    def load(cls, cutoff_mjd, steps_path=None, comcat=(COMCAT_CSV, COMCAT_META), known_paths=None):
        if t2.CUTOFF_MJD != cutoff_mjd:
            raise lk.GateError("the tier-2 date limit differs from the attribution limit")
        s1, s2 = t2.read_steps(steps_path or runner.STEPS)
        known = read_known(known_paths)
        known["end"] = np.minimum(known["end"], cutoff_mjd - 1.0)   # an entry starting before the limit ends there
        known, cov = testable_lists(known, cutoff_mjd)
        names, _, _, first, end = t2.read_station_spans(runner.QUALITY)[:5]
        spans = {str(n): (int(a), int(b)) for n, a, b in zip(names, first, end)}
        return cls(s1, s2, read_comcat(comcat[0], comcat[1], cutoff_mjd), known, cov, spans)


def list_name(entry_id):
    return entry_id.split(":", 1)[0]


def list_periods(known):
    """Validity period of every compiled list: first entry start to last entry end (before the limit)."""
    out = {}
    for i, x in enumerate(known["ids"]):
        a, b = float(known["start"][i]), float(known["end"][i])
        p = out.setdefault(list_name(x), [a, b])
        p[0], p[1] = min(p[0], a), max(p[1], b)
    return out


def list_coverage(known, cutoff_mjd):
    """Per compiled list (id prefix): the median over its entries of the share of 90-day spans starting inside
    the list's validity period [first start, last end - 90 d] that overlap an entry of the same list (dates
    widened by KNOWN_TOL_DAYS) lying within 100 km + patch_km of the entry. Uses the list alone."""
    names = np.array([list_name(i) for i in known["ids"]])
    periods = list_periods(known)
    out = {}
    for name in sorted(set(names.tolist())):
        idx = np.flatnonzero(names == name)
        v0, v1 = periods[name]
        starts = np.arange(v0, min(v1, cutoff_mjd) - LIST_COVER_SPAN + 1, dtype=float)
        cov = []
        for i in idx:
            near = idx[ns.great_circle_km(known["lat"][i], known["lon"][i], known["lat"][idx], known["lon"][idx])
                       <= LIST_COVER_KM + known["patch"][idx]]
            hit = np.zeros(len(starts), dtype=bool)
            for j in near:
                hit |= ((starts <= known["end"][j] + KNOWN_TOL_DAYS)
                        & (starts + LIST_COVER_SPAN >= known["start"][j] - KNOWN_TOL_DAYS))
            cov.append(float(hit.mean()) if len(starts) else 1.0)
        out[name] = {"entries": int(len(idx)), "coverage": float(np.median(cov)),
                     "period": [t2.mjd_to_date(int(v0)).isoformat(), t2.mjd_to_date(int(v1)).isoformat()],
                     "testable": bool(np.median(cov) < LIST_COVER_MAX)}
    return out


def testable_lists(known, cutoff_mjd):
    """The compiled-list entries of testable lists only (a saturating list neither matches nor explains), and
    the coverage table."""
    cov = list_coverage(known, cutoff_mjd)
    keep = np.array([cov[list_name(i)]["testable"] for i in known["ids"]], dtype=bool)
    out = {k: (v[keep] if isinstance(v, np.ndarray) else [x for x, m in zip(v, keep) if m]) for k, v in known.items()}
    return out, cov


# ---------------------------------------------------------------------------
# labels (pure)
# ---------------------------------------------------------------------------

def quake_radius_km(mag):
    return 10.0 ** (QUAKE_RADIUS_A * np.asarray(mag, dtype=float) - QUAKE_RADIUS_B)


def post_days(mag):
    mag = np.asarray(mag, dtype=float)
    out = np.zeros(mag.shape)
    for m0, days in sorted(POST_DAYS):
        out = np.where(mag >= m0, days, out)
    return out


def quake_label(lo, hi, flat, flon, quakes):
    """'co', 'post' or None for a span and footprint positions."""
    q = quakes
    if not len(q["mjd"]):
        return None
    i0 = np.searchsorted(q["mjd"], lo - max(d for _, d in POST_DAYS))
    i1 = np.searchsorted(q["mjd"], hi, side="right")
    if i1 <= i0:
        return None
    sl = slice(i0, i1)
    t, mag = q["mjd"][sl], q["mag"][sl]
    r = quake_radius_km(mag)
    co = t >= lo
    post = (t < lo) & (t >= lo - post_days(mag))
    # Eliminate impossible dates and latitude differences before forming
    # the footprint by earthquake distance matrix.
    pad = np.where(co, r, POST_RADIUS_FACTOR * r) / 110
    keep = (co | post) & (q["lat"][sl] >= np.min(flat) - pad) & (q["lat"][sl] <= np.max(flat) + pad)
    if not keep.any():
        return None
    d = ns.great_circle_km(np.asarray(flat)[:, None], np.asarray(flon)[:, None],
                           q["lat"][sl][keep][None, :], q["lon"][sl][keep][None, :]).min(axis=0)
    if np.any(co[keep] & (d <= r[keep])):
        return "co"
    if np.any(post[keep] & (d <= POST_RADIUS_FACTOR * r[keep])):
        return "post"
    return None


def known_label(lo, hi, flat, flon, known):
    """(volcanic matched, other matched, ids)."""
    k = known
    if not len(k["start"]):
        return False, False, []
    t = (k["start"] - KNOWN_TOL_DAYS <= hi) & (lo <= k["end"] + KNOWN_TOL_DAYS)
    if not t.any():
        return False, False, []
    idx = np.flatnonzero(t)
    d = ns.great_circle_km(np.asarray(flat)[:, None], np.asarray(flon)[:, None],
                           k["lat"][idx][None, :], k["lon"][idx][None, :]).min(axis=0)
    hit = idx[d <= t2.MATCH_KM + k["patch"][idx]]
    vol = k["volcanic"][hit]
    return bool(vol.any()), bool((~vol).any()), [k["ids"][i] for i in hit]


def dated_labels(lo, hi, stations, flat, flon, refs, edge):
    """The dated labels of a span (edge given by the caller)."""
    vol, sse, _ = known_label(lo, hi, flat, flon, refs.known)
    quake = (quake_label(lo, hi, flat, flon, refs.quakes) is not None
             or t2._steps_in(stations, refs.steps2, lo - STEP_QUAKE_BEFORE_DAYS, hi))
    return {"known_volcanic": vol, "known_sse": sse, "earthquake": bool(quake),
            "equipment": bool(t2._steps_in(stations, refs.steps1, lo, hi)), "edge_gap": bool(edge)}


def site_edge(valid_row, grid, span):
    """(the site's first or last valid grid time lies in the span, longest run of invalid grid times inside the
    span in days)."""
    ok = np.flatnonzero(valid_row)
    if len(ok) == 0:
        return [True, 0]
    lo, hi = span
    first, last = int(grid[ok[0]]), int(grid[ok[-1]])
    edge = bool(lo <= first <= hi or lo <= last <= hi)
    inside = (grid >= lo) & (grid <= hi)
    bad = ~np.asarray(valid_row, dtype=bool)[inside]
    if not bad.any():
        return [edge, 0]
    step = int(grid[1] - grid[0]) if len(grid) > 1 else 1
    d = np.diff(np.r_[0, bad.astype(np.int8), 0])
    runs = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
    return [edge, int(runs.max()) * step]


def edge_rule(sites, lag):
    """edge_gap of one episode from its footprint sites' (edge, longest invalid run): a site is affected if its
    data edge or an invalid run longer than the lag lies in the span; the label fires if at least
    EDGE_GAP_SHARE of the sites are affected."""
    hit = sum(1 for s in sites if s[0] or s[1] > lag)
    return bool(hit > 0 and hit >= EDGE_GAP_SHARE * len(sites))


def shifted_edge(sites, lag):
    """edge_gap at a moved span from the footprint sites' (edge, longest invalid run), None for a site without
    data in the moved span; None (shift not usable) if fewer than max(3, SHIFT_MIN_PRESENT of the footprint)
    sites have data there; else the edge rule over all footprint sites, a site without data in the moved span
    counting as affected, as it does at the true span (its invalid run covers the span)."""
    if sites is None:
        return None
    present = [s for s in sites if s is not None]
    if len(present) < max(3, SHIFT_MIN_PRESENT * len(sites)):
        return None
    return edge_rule([s if s is not None else [True, 0] for s in sites], lag)


def primary_label(labels):
    for name in LABEL_ORDER:
        if labels.get(name):
            return name
    return "unexplained"


def shift_mjd(x, years):
    return float(t2._shift_year(int(math.floor(x)), years)) + (x - math.floor(x))


# ---------------------------------------------------------------------------
# per stream and per tile (needs the network-run reader)
# ---------------------------------------------------------------------------

def stream_flags(entry_flagged, cover_norm, above_cap, k):
    flags = []
    if entry_flagged:
        flags.append("short_or_floor")
    if (cover_norm is not None and cover_norm > COVER_NORM_MAX) or above_cap > ABOVE_CAP_MAX * k:
        flags.append("coverage")
    return flags


def run_exts():
    """Tile id -> extended box of every tile that runs (from the registered tile table)."""
    with open(TILE_FILE, encoding="utf-8") as f:
        reg = json.load(f)
    return {tid: tuple(r["ext"]) for tid, r in reg["tiles"].items() if r.get("run")}


def owns(tid, core, fp_lat, fp_lon, clat, clon, exts=None):
    """Ownership of an episode by tile `tid`. Always: the footprint centroid lies in the core. With `exts`
    (tile id -> extended box of the running tiles; a tiled run): also when the centroid's core tile does
    not run, or when a detection site of the episode lies outside that tile's extended box, so the owner
    by centroid cannot see the episode whole. Episodes kept twice are joined in the census."""
    if in_box([clat], [clon], core)[0]:
        return True
    if exts is None:
        return False
    other = owner_tile(clat, clon)
    if other == tid:
        return False
    if other not in exts:
        return True
    return not bool(np.all(in_box(fp_lat, fp_lon, exts[other])))


def _rank_group(task):
    station_d2, network, ext, lag, group, passes, k, end = task
    lock.check_range(None, end)
    with lock_cutoff() if end == lock.LOCK_MJD else contextlib.nullcontext():
        if t2.CUTOFF_MJD != end:
            raise lk.GateError("ranking worker has a different date limit")
        load = runner.NetworkRun(station_d2, network, ext)
        return tr.top_rows(load, lag, group, passes, k, OPTIONS_P, t2.read_steps(runner.STEPS))


def rank_tile(token, tid, core, ext, k, passes, station_d2, network):
    """P's tier-2 ranking of one tile at K with the stream flags and the owned episodes (`owns`; the
    tiled-run rule when `tid` is a running tile of the tile table, else the footprint centroid in the core),
    each with the shifted edge-or-gap test. The caller sets the date limit."""
    t2.check_token(token)
    exts = run_exts()
    if tid not in exts:
        exts = None
    load = runner.NetworkRun(station_d2, network, tuple(ext))
    jobs = [(station_d2, network, tuple(ext), lag, group, passes, k, t2.CUTOFF_MJD)
            for lag in LAGS for group in ns.GROUPS]
    with ProcessPoolExecutor(max_workers=t20.PROCESSES) as pool:
        rows = [row for part in pool.map(_rank_group, jobs) for row in part]
    rows.sort(key=lambda r: (r["lag"], r["pass"], r["stream"]))
    return tile_result(load, rows, tid, core, exts, k, passes, LAGS)


def tile_result(load, rows, tid, core, exts, k, passes, lags, frozen_edges=False):
    """Assemble the result shared by production and the preflight sample."""
    lat, lon, site_stations, centre_mask = load.sites()
    centres = np.flatnonzero(centre_mask)
    row_of_site = {int(s): i for i, s in enumerate(centres)}
    grids = {lag: load.grid(lag) for lag in lags}
    vcache = {}
    streams, episodes = [], []
    for row in rows:
        lag, pas, name = row["lag"], row["pass"], row["stream"]
        entry = row
        events = entry.get("events", [])
        grid = grids[lag]
        cover_days, _ = t20.coverage(events, grid)
        gdays = int(grid[-1]) - int(grid[0]) + 1 if len(grid) else 0
        cap_days = t20.cover_capacity(k, lag, gdays)
        cover_norm = cover_days / cap_days if cap_days > 0 else None
        above = t20.above_cap_any(events, lag, lat, lon)
        flags = stream_flags(entry.get("flagged"), cover_norm, above, k)
        key = (lag, pas, name[-1])
        if key not in vcache:
            vrows = load.valid(lag, pas, name[-1], centres)
            vcache[key] = vrows, None if frozen_edges else tr.edge_index(vrows, grid)
        vrows, index = vcache[key]
        owned = 0
        for e in events:
            fp = [int(s) for s in e["footprint"]]
            clat, clon = centroid(lat[fp], lon[fp])
            if not owns(tid, core, lat[fp], lon[fp], clat, clon, exts):
                continue
            owned += 1
            first, last = t19.ir.mjd(e["first_date"]), t19.ir.mjd(e["last_date"])
            lo, hi = first - t2.SPAN_FACTOR * lag, last + t2.SPAN_FACTOR * lag
            edge_sites = {}
            fp_rows = np.array([row_of_site[s] for s in fp], dtype=np.intp)
            for y in (0,) + tuple(SHIFT_YEARS):
                a, b = shift_mjd(lo, y), shift_mjd(hi, y)
                if not len(grid) or a < grid[0] or b > grid[-1]:
                    edge_sites[str(y)] = None             # moved span outside the grid
                elif frozen_edges:
                    inside = (grid >= a) & (grid <= b)
                    edge_sites[str(y)] = [site_edge(vrows[i], grid, (a, b))
                                          if not y or vrows[i, inside].any() else None for i in fp_rows]
                else:
                    edge_sites[str(y)] = tr.span_edges(vrows, index, fp_rows, grid, a, b, y != 0)
            edge_shift = {str(y): shifted_edge(edge_sites[str(y)], lag) for y in SHIFT_YEARS}
            episodes.append({"tile": tid, "lag": lag, "pass": pas, "stream": name, "flags": flags,
                             "rank": e["rank"], "peak_over_u": e["peak_value"] / entry["u"] if entry["u"] else None,
                             "first": first, "last": last, "peak": t19.ir.mjd(e["peak_date"]), "lo": lo, "hi": hi,
                             "lat": [round(float(lat[s]), 4) for s in fp], "lon": [round(float(lon[s]), 4) for s in fp],
                             "stations": sorted({st for s in fp for st in site_stations[s]}),
                             "centroid": [round(clat, 4), round(clon, 4)],
                             "labels": dict({x: e["labels"].get(x) for x in ("equipment", "earthquake",
                                                                            "common_mode", "season")},
                                            edge_gap=bool(edge_rule(edge_sites["0"], lag)) if edge_sites["0"]
                                            is not None else True, edge_gap_tier2=e["labels"].get("edge_gap")),
                             "edge_sites": edge_sites, "edge_shift": edge_shift,
                             "record": [int(grid[0]), int(grid[-1])] if len(grid) else None})
        streams.append({"lag": lag, "pass": pas, "stream": name, "u": entry["u"], "found": entry["found"],
                        "t2_flagged": bool(entry.get("flagged")), "episodes": len(events), "owned": owned,
                        "cover_norm": cover_norm, "above_cap_any": above, "flags": flags})
    return {"tile": tid, "K": k, "passes": list(passes), "centre_sites": int(len(centres)),
            "core_centre_sites": int(in_box(lat[centres], lon[centres], core).sum()),
            "streams": streams, "episodes": episodes,
            "grid": {str(lag): {"first": int(g[0]) if len(g) else None, "last": int(g[-1]) if len(g) else None,
                                "months": np.bincount(t20.months_of_mjd(g) - 1, minlength=12).tolist()
                                if len(g) else []} for lag, g in grids.items()}}


# ---------------------------------------------------------------------------
# evaluation (pure)
# ---------------------------------------------------------------------------

def join_episodes(eps, join_km=JOIN_KM):
    """Groups (lists of indices) of episodes whose detection spans [first, last] overlap and two of whose
    footprint sites lie within `join_km` (transitive)."""
    n = len(eps)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(n), key=lambda i: (eps[i]["first"], eps[i]["last"]))
    first = np.array([eps[i]["first"] for i in order], dtype=float)
    xyz = [t2._unit_vectors(np.asarray(eps[i]["lat"], float), np.asarray(eps[i]["lon"], float)) for i in order]
    cen = np.array([x.mean(axis=0) / np.linalg.norm(x.mean(axis=0)) for x in xyz])
    cos_j = math.cos(join_km / ns.EARTH_RADIUS_KM)
    cos_pre = math.cos(min(math.pi, (join_km + 2 * CAP["extent_km"]) / ns.EARTH_RADIUS_KM))
    for a in range(n):
        end = eps[order[a]]["last"]
        b1 = int(np.searchsorted(first, end, side="right"))
        if b1 <= a + 1:
            continue
        cand = np.arange(a + 1, b1)
        cand = cand[cen[cand] @ cen[a] >= cos_pre]
        for b in cand:
            if eps[order[b]]["last"] < eps[order[a]]["first"]:
                continue
            ra, rb = find(order[a]), find(order[b])
            if ra == rb:
                continue
            if float((xyz[a] @ xyz[b].T).max()) >= cos_j:
                parent[rb] = ra
    groups = collections.defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=lambda g: min(eps[i]["first"] for i in g))


def member_edge(e, y):
    """edge_gap of a member at shift y (0 = observed; None = shifted span outside the grid)."""
    if "edge_sites" in e:
        sites = e["edge_sites"][str(y)]
        if y == 0:
            return True if sites is None else edge_rule(sites, e["lag"])
        return shifted_edge(sites, e["lag"])
    return bool(e["labels"].get("edge_gap")) if y == 0 else e["edge_shift"].get(str(y))


def distinct_from(eps, groups):
    out = []
    for g in groups:
        m = [eps[i] for i in g]
        sites = sorted({(la, lo) for e in m for la, lo in zip(e["lat"], e["lon"])})
        flat, flon = [s[0] for s in sites], [s[1] for s in sites]
        clat, clon = centroid(flat, flon)
        pa = [e for e in m if e["pass"] == "A"]
        cm_def = [e["labels"]["common_mode"] for e in pa if e["labels"].get("common_mode") is not None]
        out.append({"members": len(m), "lags": sorted({e["lag"] for e in m}), "tiles": sorted({e["tile"] for e in m}),
                    "owner": owner_tile(clat, clon), "first": min(e["first"] for e in m),
                    "last": max(e["last"] for e in m), "peak": int(np.median([e["peak"] for e in m])),
                    "lo": min(e["lo"] for e in m), "hi": max(e["hi"] for e in m), "lat": flat, "lon": flon,
                    "centroid": [round(clat, 4), round(clon, 4)],
                    "stations": sorted({st for e in m for st in e["stations"]}),
                    "best_rank": min(e["rank"] for e in m),
                    "peak_over_u": max((e["peak_over_u"] or 0.0) for e in m),
                    "edge_gap": any(member_edge(e, 0) for e in m),
                    "edge_shift": {str(y): (None if any(member_edge(e, y) is None for e in m)
                                            else any(member_edge(e, y) for e in m)) for y in SHIFT_YEARS},
                    "common_mode": bool(not any(e["pass"] == "B" for e in m) and cm_def and all(cm_def)),
                    "streams": sorted({"%s/%d/%s/%s" % (e["tile"], e["lag"], e["pass"], e["stream"]) for e in m}),
                    "record": _record([e.get("record") for e in m])})
        # class counts per tile: copies of one episode kept by several tiles must not add up
        per_tile = collections.defaultdict(set)
        lags_tile = collections.defaultdict(set)
        for e in m:
            per_tile[e["tile"]].add("%d/%s/%s" % (e["lag"], e["pass"], e["stream"]))
            lags_tile[e["tile"]].add(e["lag"])
        out[-1]["streams_by_tile"] = {t: len(s) for t, s in sorted(per_tile.items())}
        out[-1]["lags_by_tile"] = {t: sorted(s) for t, s in sorted(lags_tile.items())}
        out[-1]["n_streams_all"] = len(out[-1]["streams"])
        out[-1]["n_streams"] = max(out[-1]["streams_by_tile"].values())
    return out


def _record(recs):
    recs = [r for r in recs if r]
    return [min(r[0] for r in recs), max(r[1] for r in recs)] if recs else None


def seasonal_flags(dist):
    """For each distinct episode: n = other distinct episodes within SEASON_KM that peak in other calendar years,
    k = those of them within SEASON_DAYS of its day of the year; seasonal if P(X >= k) < SEASON_ALPHA for X
    binomial (n, (2 SEASON_DAYS + 1) / 365.25), i.e. more same-season neighbours than a uniform day of the
    year gives."""
    from scipy.stats import binom
    if not dist:
        return []
    dates = [t2.mjd_to_date(int(d["peak"])) for d in dist]
    doy = np.array([x.timetuple().tm_yday for x in dates])
    year = np.array([x.year for x in dates])
    xyz = t2._unit_vectors(np.array([d["centroid"][0] for d in dist]), np.array([d["centroid"][1] for d in dist]))
    cos_s = math.cos(SEASON_KM / ns.EARTH_RADIUS_KM)
    p = (2 * SEASON_DAYS + 1) / 365.25
    out = []
    for i in range(len(dist)):
        dd = np.abs(doy - doy[i])
        dd = np.minimum(dd, 365 - dd)
        near = ((xyz @ xyz[i]) >= cos_s) & (year != year[i])
        n, k = int(near.sum()), int((near & (dd <= SEASON_DAYS)).sum())
        out.append(bool(k > 0 and binom.sf(k - 1, n, p) < SEASON_ALPHA))
    return out


def attribute(dist, refs):
    """Labels, primary cause and the shifted labels of every distinct episode (in place)."""
    seas = seasonal_flags(dist)
    for d, s in zip(dist, seas):
        lab = dated_labels(d["lo"], d["hi"], d["stations"], d["lat"], d["lon"], refs, d["edge_gap"])
        lab["common_mode"] = d["common_mode"]
        lab["seasonal"] = bool(s)
        _, _, ids = known_label(d["lo"], d["hi"], d["lat"], d["lon"], refs.known)
        d["labels"], d["known_ids"] = lab, ids
        d["quake"] = quake_label(d["lo"], d["hi"], d["lat"], d["lon"], refs.quakes)
        d["cause"] = primary_label(lab)
        sh = {}
        for y in SHIFT_YEARS:
            edge = d["edge_shift"][str(y)]
            if edge is None:
                sh[str(y)] = None
                continue
            ls = dated_labels(shift_mjd(d["lo"], y), shift_mjd(d["hi"], y), d["stations"], d["lat"], d["lon"], refs,
                              edge)
            ls["common_mode"], ls["seasonal"] = lab["common_mode"], lab["seasonal"]
            sh[str(y)] = ls
        d["shifted_labels"] = sh
    return dist


def census(dist):
    """U, E and the paired per-shift counts (CENSUS) of a list of attributed distinct episodes."""
    use = [d for d in dist if usable(d)]
    u = sum(d["cause"] == "unexplained" for d in use)
    e = 0.0
    by_shift = {}
    for d in use:
        vals = [primary_label(v) == "unexplained" for v in d["shifted_labels"].values() if v is not None]
        e += float(np.mean(vals))
    for y in SHIFT_YEARS:
        sub = [d for d in use if d["shifted_labels"][str(y)] is not None]
        by_shift[str(y)] = {"episodes": len(sub), "observed": sum(d["cause"] == "unexplained" for d in sub),
                            "moved": sum(primary_label(d["shifted_labels"][str(y)]) == "unexplained" for d in sub)}
    return {"distinct": len(dist), "usable": len(use), "U": int(u), "E": round(e, 3),
            "U_over_E": (u / e) if e > 0 else None, "U_all": sum(d["cause"] == "unexplained" for d in dist),
            "causes": dict(collections.Counter(d["cause"] for d in dist)), "by_shift": by_shift}


def usable(d):
    return sum(v is not None for v in d["shifted_labels"].values()) >= SHIFT_MIN_USABLE


def label_rates(dist):
    """Per label: share among all episodes, share among the census episodes (enough usable shifts), mean share
    at their moved spans (dated labels; same episodes), and the share among the episodes matched to a compiled
    list (rate at which a listed event carries the label)."""
    out = {}
    use = [d for d in dist if usable(d)]
    known = [d for d in dist if d["labels"]["known_sse"] or d["labels"]["known_volcanic"]]
    for name in LABEL_ORDER:
        obs = float(np.mean([bool(d["labels"][name]) for d in dist])) if dist else None
        obs_u = float(np.mean([bool(d["labels"][name]) for d in use])) if use else None
        shifted = None
        if name in DATED_LABELS and use:
            shifted = float(np.mean([np.mean([bool(v[name]) for v in d["shifted_labels"].values() if v is not None])
                                     for d in use]))
        on_known = float(np.mean([bool(d["labels"][name]) for d in known])) if known else None
        out[name] = {"observed_all": obs, "observed": obs_u, "shifted": shifted, "on_listed_events": on_known,
                     "listed_events": len(known)}
    return out


def high_support(d):
    """High-support class, counted within one tile: at least HIGH_MIN_STREAMS distinct streams of a single
    tile (n_streams = the largest single-tile count), or members at all of HIGH_ALL_LAGS in a single tile."""
    return bool(d["n_streams"] >= HIGH_MIN_STREAMS
                or any(set(HIGH_ALL_LAGS) <= set(v) for v in d["lags_by_tile"].values()))


def known_strict(lo, hi, clat, clon, known):
    """(volcanic, other, ids) of the strict match: entry [start - tol, end + tol] covers at least STRICT_COVER of
    [lo, hi] and the entry lies within patch_km + STRICT_KM of the footprint centroid."""
    k = known
    if not len(k["start"]):
        return False, False, []
    ov = np.minimum(hi, k["end"] + KNOWN_TOL_DAYS) - np.maximum(lo, k["start"] - KNOWN_TOL_DAYS)
    d = ns.great_circle_km(clat, clon, k["lat"], k["lon"])
    hit = np.flatnonzero((ov >= STRICT_COVER * (hi - lo)) & (d <= k["patch"] + STRICT_KM))
    vol = k["volcanic"][hit]
    return bool(vol.any()), bool((~vol).any()), [k["ids"][i] for i in hit]


def footprint_window(d, spans):
    """Start days at which a copy of the episode (duration and footprint kept) could have been produced: inside
    its grid record, with at least max(FP_MIN_PRESENT, half) of its footprint stations having data (station
    quality table) over the whole moved span. A list of [first, last] start-day intervals; empty if none."""
    if not d.get("record"):
        return []
    dur = int(math.ceil(d["hi"] - d["lo"]))
    a, b = int(math.ceil(d["record"][0])), int(math.floor(d["record"][1])) - dur
    if b < a:
        return []
    days = np.arange(a, b + 1)
    if spans is not None:
        sp = [spans[x] for x in d["stations"] if x in spans]
        if sp:
            f = np.sort(np.array([x[0] for x in sp]))
            last = np.sort(np.array([x[1] - 1 - dur for x in sp]))   # last start day the station covers
            n = np.searchsorted(f, days, side="right") - np.searchsorted(last, days, side="left")
            need = min(len(sp), max(FP_MIN_PRESENT, int(math.ceil(SHIFT_MIN_PRESENT * len(sp)))))
            days = days[n >= need]
    if not len(days):
        return []
    br = np.flatnonzero(np.diff(days) > 1)
    starts = np.r_[days[0], days[br + 1]]
    ends = np.r_[days[br], days[-1]]
    return [[int(x), int(y)] for x, y in zip(starts, ends)]


def clip_window(win, lo, hi):
    out = []
    for a, b in win:
        a, b = max(a, int(math.ceil(lo))), min(b, int(math.floor(hi)))
        if b >= a:
            out.append([a, b])
    return out


def window_days(win):
    return sum(b - a + 1 for a, b in win)


def draw_starts(win, rng, draws):
    """Uniform start days over the window (continuous within each day)."""
    lengths = np.array([b - a + 1 for a, b in win], dtype=float)
    u = rng.uniform(0.0, lengths.sum(), draws)
    cum = np.r_[0.0, np.cumsum(lengths)]
    i = np.minimum(np.searchsorted(cum, u, side="right") - 1, len(win) - 1)
    return np.array([w[0] for w in win], dtype=float)[i] + (u - cum[i])


def window_cover(win, t, dur):
    """Share of the window's start days whose span [s, s + dur] contains the day t (analytic chance)."""
    tot = window_days(win)
    if not tot:
        return 0.0
    c = sum(max(0.0, min(b + 1.0, t + 1e-9) - max(float(a), t - dur)) for a, b in win)
    return min(1.0, c / tot)


def relevant_period(d, refs):
    """Validity period (hull) of the testable lists with an entry within the standard match distance of the
    footprint; None if there is none."""
    k = refs.known
    if not len(k["start"]):
        return None
    flat, flon = np.asarray(d["lat"], float), np.asarray(d["lon"], float)
    near = ns.great_circle_km(flat[:, None], flon[:, None], k["lat"][None, :], k["lon"][None, :]).min(axis=0) \
        <= t2.MATCH_KM + k["patch"]
    names = sorted({list_name(k["ids"][i]) for i in np.flatnonzero(near)})
    if not names:
        return None
    return [min(refs.periods[n][0] for n in names), max(refs.periods[n][1] for n in names)]


def _quake_fired(d, refs, s0, s1):
    flat, flon = np.asarray(d["lat"], float), np.asarray(d["lon"], float)
    q = refs.quakes
    fired = np.zeros(len(s0), dtype=bool)
    if len(q["mjd"]):
        r = quake_radius_km(q["mag"])
        cd = ns.great_circle_km(d["centroid"][0], d["centroid"][1], q["lat"], q["lon"])
        cand = np.flatnonzero(cd <= r * max(1.0, POST_RADIUS_FACTOR) + 2 * CAP["extent_km"])
        if len(cand):
            dq = ns.great_circle_km(flat[:, None], flon[:, None], q["lat"][cand][None, :],
                                    q["lon"][cand][None, :]).min(axis=0)
            t, rr, pd = q["mjd"][cand], r[cand], post_days(q["mag"][cand])
            co = (dq <= rr)
            post = (dq <= POST_RADIUS_FACTOR * rr) & (pd > 0)
            if co.any():
                fired |= ((t[co][None, :] >= s0) & (t[co][None, :] <= s1)).any(axis=1)
            if post.any():
                fired |= ((t[post][None, :] < s0) & (t[post][None, :] >= s0 - pd[post][None, :])).any(axis=1)
    st = [refs.steps2[x] for x in d["stations"] if x in refs.steps2 and len(refs.steps2[x])]
    if st:
        ts = np.concatenate(st).astype(float)[None, :]
        fired |= ((ts >= s0 - STEP_QUAKE_BEFORE_DAYS) & (ts <= s1)).any(axis=1)
    return fired


def chance_rates(d, refs, rng, draws=CHANCE_DRAWS):
    """Shares of random-date copies of a distinct episode (footprint and duration kept, start uniform over its
    footprint window) at which the earthquake, the class equipment and the list labels fire; the list label
    only over the part of the window inside the validity period of the nearby testable lists. None if the
    window is empty."""
    win = footprint_window(d, refs.spans)
    if not win:
        return None
    dur = d["hi"] - d["lo"]
    s0 = draw_starts(win, rng, draws)[:, None]
    s1 = s0 + dur
    fired = _quake_fired(d, refs, s0, s1)
    hits = np.zeros(draws)
    for x in d["stations"]:
        a = refs.steps1.get(x)
        if a is not None and len(a):
            a = np.asarray(a, float)[None, :]
            hits += ((a >= s0) & (a <= s1)).any(axis=1)
    p_equip = float((hits >= max(1, EQUIP_SHARE * len(d["stations"]))).mean())
    es = [v for v in (d.get("edge_shift") or {}).values() if v is not None]
    out = {"p_quake": float(fired.mean()), "p_equip": p_equip,
           "p_edge": (float(np.mean(es)) if len(es) >= SHIFT_MIN_USABLE else None), "usable_moves": len(es),
           "window": win, "window_days": window_days(win), "p_std": None, "p_strict": None, "list_window": None}
    per = relevant_period(d, refs)
    if per is None:
        out["list_status"] = "no list"
        return out
    a, b = per[0] - LIST_VALID_MARGIN, per[1] + LIST_VALID_MARGIN
    if d["lo"] < a or d["hi"] > b:
        out["list_status"] = "outside list period"
        return out
    lwin = clip_window(win, a, b - dur)
    if not lwin:
        out["list_status"] = "outside list period"
        return out
    out["list_window"], out["list_status"] = lwin, "testable"
    s0 = draw_starts(lwin, rng, draws)[:, None]
    s1 = s0 + dur
    k = refs.known
    flat, flon = np.asarray(d["lat"], float), np.asarray(d["lon"], float)
    near = ns.great_circle_km(flat[:, None], flon[:, None], k["lat"][None, :], k["lon"][None, :]).min(axis=0) \
        <= t2.MATCH_KM + k["patch"]
    t_ok = (k["start"][None, :] - KNOWN_TOL_DAYS <= s1) & (s0 <= k["end"][None, :] + KNOWN_TOL_DAYS)
    out["p_std"] = float((t_ok & near[None, :]).any(axis=1).mean())
    cnear = ns.great_circle_km(d["centroid"][0], d["centroid"][1], k["lat"], k["lon"]) <= k["patch"] + STRICT_KM
    ov = np.minimum(s1, k["end"][None, :] + KNOWN_TOL_DAYS) - np.maximum(s0, k["start"][None, :] - KNOWN_TOL_DAYS)
    out["p_strict"] = float(((ov >= STRICT_COVER * dur) & cnear[None, :]).any(axis=1).mean())
    return out


def equipment_share(stations, steps, lo, hi):
    """Class equipment label: a listed equipment step inside [lo, hi] at no less than EQUIP_SHARE of the
    footprint stations."""
    n = sum(1 for x in stations if t2._steps_in([x], steps, lo, hi))
    return bool(n > 0 and n >= EQUIP_SHARE * len(stations))


LIST_LABELS = ("known_volcanic", "known_sse")


def annotate_v2(dist, refs, seed=CHANCE_SEED):
    """Random-date chance rates, list test, testable labels and cause of every high-support episode (in place;
    one generator in a fixed episode order). cause_v2 uses the testable dated labels only; common_mode and
    seasonal have no chance level and are reported beside it."""
    high = sorted([d for d in dist if high_support(d)], key=lambda d: (d["first"], d["centroid"][0], d["centroid"][1]))
    rng = np.random.default_rng(seed)
    for d in high:
        c = chance_rates(d, refs, rng)
        d["chance"] = c
        lab = dict(d["labels"])
        lab["equipment"] = equipment_share(d["stations"], refs.steps1, d["lo"], d["hi"])
        d["list_p"], d["list_hit"] = None, None
        if c is None:
            d["list_test"] = "no window"
        elif c["list_status"] != "testable":
            d["list_test"] = c["list_status"]
        elif c["p_std"] <= SATURATION_P:
            d["list_test"], d["list_p"] = "standard", c["p_std"]
            d["list_hit"] = bool(lab["known_sse"] or lab["known_volcanic"])
        else:
            vol, sse, ids = known_strict(d["lo"], d["hi"], d["centroid"][0], d["centroid"][1], refs.known)
            lab["known_volcanic"], lab["known_sse"] = vol, sse
            d["strict_ids"] = ids
            d["list_test"] = "strict" if c["p_strict"] <= SATURATION_P else "saturating"
            d["list_p"], d["list_hit"] = c["p_strict"], bool(vol or sse)
        d["labels_v2"] = dict(lab)
        d["cause_v2_raw"] = primary_label(lab)
        chance = {"earthquake": None if c is None else c["p_quake"], "equipment": None if c is None else c["p_equip"],
                  "edge_gap": None if c is None else c["p_edge"]}
        bad = [k for k, p in chance.items() if p is None or p > SATURATION_P]
        list_ok = d["list_test"] in ("standard", "strict")
        if not list_ok:
            bad += list(LIST_LABELS)
        d["untestable_labels"] = sorted(bad)
        ps = [chance[k] for k in chance if k not in bad] + ([d["list_p"]] if list_ok else [])
        d["p_any"] = (1.0 - float(np.prod([1.0 - x for x in ps]))) if c is not None else None
        dated = {k: (lab.get(k) and k not in bad) for k in DATED_LABELS}
        d["cause_v2"] = primary_label(dated)
        d["cause_v2_cm_season"] = primary_label(dict(dated, common_mode=lab.get("common_mode"),
                                                     seasonal=lab.get("seasonal")))
    return dist


def census_v2(dist, station_years=None):
    """The high-support census (section 17 of the pre-registration) of annotated episodes: chance-corrected
    precision of the list label against random dates, the dated labels against random dates, and the
    high-support count without a testable dated label (per 1000 station-years if given)."""
    high = [d for d in dist if high_support(d)]
    test = [d for d in high if d.get("list_test") in ("standard", "strict")]
    n = len(test)
    m = sum(bool(d["list_hit"]) for d in test)
    s = sum(d["list_p"] for d in test)
    sd = math.sqrt(sum(d["list_p"] * (1.0 - d["list_p"]) for d in test))
    rec = [d for d in high if d.get("chance")]
    u = sum(d.get("cause_v2") == "unexplained" for d in high)
    return {"distinct": len(dist), "high": len(high), "no_window": len(high) - len(rec),
            "saturating": sum(d.get("list_test") == "saturating" for d in high),
            "testable": n, "matched": int(m), "expected": round(s, 3), "null_sd_count": round(sd, 3),
            "precision": (m / n) if n else None, "precision_chance": (s / n) if n else None,
            "precision_excess": ((m - s) / n) if n else None, "null_sd": (sd / n) if n else None,
            "contrast_present": bool(n and m - s >= max(CONTRAST_MIN, CONTRAST_SD * sd)),
            "earthquake_observed": int(sum(bool(d["labels"]["earthquake"]) for d in rec)),
            "earthquake_expected": round(sum(d["chance"]["p_quake"] for d in rec), 3),
            "U_high": int(u),
            "U_high_by_owner": dict(sorted(collections.Counter(d.get("owner") for d in high
                                                               if d.get("cause_v2") == "unexplained").items(),
                                           key=lambda kv: str(kv[0]))),
            "U_high_all_labels": int(sum(d.get("cause_v2_raw") == "unexplained" for d in high)),
            "U_high_cm_season": int(sum(d.get("cause_v2_cm_season") == "unexplained" for d in high)),
            "unexplained_exposure": round(sum(1.0 - d["p_any"] for d in rec), 3),
            "labels": {k: {"observed": int(sum(bool(d.get("labels_v2", {}).get(k)) for d in rec)),
                           "chance": round(sum((d["chance"][pk] or 0.0) for d in rec), 3),
                           "untestable": int(sum(k in d.get("untestable_labels", []) for d in high))}
                       for k, pk in (("earthquake", "p_quake"), ("equipment", "p_equip"), ("edge_gap", "p_edge"))},
            "station_years": station_years,
            "U_per_1000_sy": (1000.0 * u / station_years) if station_years else None,
            "causes_high": dict(collections.Counter(d.get("cause_v2") for d in high)),
            "list_tests": dict(collections.Counter(d.get("list_test") for d in high))}


def control_events(quakes, spans, table):
    """Earthquake positive control, from the catalogue and station metadata only: M >= CONTROL_MIN_MAG before
    the limit, at least CONTROL_MIN_STATIONS stations with data (first <= t < end) within r(M) of the epicentre,
    epicentre in a run tile that is blind. Each event carries `cluster` (`control_dependence`): None for an
    independent event, else the dominant event; dependent events are left out of the control's figures."""
    names, lat, lon, first, end = spans[:5]
    q = quakes
    dependence = control_dependence(q)
    out = []
    for i in np.flatnonzero(q["mag"] >= CONTROL_MIN_MAG):
        t, r = float(q["mjd"][i]), float(quake_radius_km(q["mag"][i]))
        d = ns.great_circle_km(q["lat"][i], q["lon"][i], lat, lon)
        n = int(((d <= r) & (first <= t) & (end > t)).sum())
        tid = owner_tile(float(q["lat"][i]), float(q["lon"][i]))
        row = table.get(tid, {})
        if n >= CONTROL_MIN_STATIONS and row.get("run") and not row.get("not_blind"):
            out.append({"mjd": t, "lat": float(q["lat"][i]), "lon": float(q["lon"][i]), "mag": float(q["mag"][i]),
                        "radius_km": r, "stations": n, "tile": tid, "cluster": dependence.get(int(i))})
    return out


def control_dependence(quakes):
    """Declustering of the control by Gardner and Knopoff (1974) windows (`lineb_power.decluster_gk74`, the
    rule of the Line B event set): in decreasing magnitude (earlier first among equal magnitudes), each
    independent event makes every smaller or equal event within its distance window and within its time window
    before or after it dependent. Applied to the catalogue rows with M >= CONTROL_MIN_MAG (rows read only up to
    the limit); smaller rows cannot change the status of these events. Returns {row index: dominant event} for
    the dependent rows; the dominant event is the independent larger (or equal and earlier) event nearest in
    time whose windows hold the row, with relation 'aftershock' (dominant earlier) or 'foreshock'.
    Window formulas (`lineb_power.gk74_windows`, frozen with P): the regression fitted to the Gardner-Knopoff
    table as given by van Stiphout, Zhuang and Marsan (2012, CORSSA, doi:10.5078/corssa-52382934); the
    coefficients were checked against the GardnerKnopoffWindow of the OpenQuake hazard toolkit
    (openquake.hmtk.seismicity.declusterer.distance_time_windows): same three formulas, same M 6.5 switch."""
    q = quakes
    sel = np.flatnonzero(q["mag"] >= CONTROL_MIN_MAG)
    dep = lb.decluster_gk74([_Row(int(i), q) for i in sel])
    free = [int(i) for i in sel if int(i) not in dep]
    out = {}
    for i in sorted(dep):
        t, m = float(q["mjd"][i]), float(q["mag"][i])
        best = None
        for j in free:
            mj, tj = float(q["mag"][j]), float(q["mjd"][j])
            if not (mj > m or (mj == m and tj < t)):
                continue
            dwin, twin = (float(x) for x in lb.gk74_windows(mj))
            if abs(t - tj) > twin or float(ns.great_circle_km(q["lat"][j], q["lon"][j], q["lat"][i],
                                                               q["lon"][i])) > dwin:
                continue
            if best is None or abs(tj - t) < abs(best["mjd"] - t):
                best = {"mjd": tj, "mag": mj, "lat": float(q["lat"][j]), "lon": float(q["lon"][j]),
                        "relation": "aftershock" if tj < t else "foreshock"}
        out[i] = best or {"mjd": None, "mag": None, "lat": None, "lon": None, "relation": "dependent"}
    return out


class _Row:
    """Catalogue row in the form `lineb_power.decluster_gk74` reads (id, mag, mjd, lat, lon)."""
    __slots__ = ("id", "mag", "mjd", "lat", "lon")

    def __init__(self, i, q):
        self.id, self.mag, self.mjd = i, float(q["mag"][i]), float(q["mjd"][i])
        self.lat, self.lon = float(q["lat"][i]), float(q["lon"][i])


CONTROL_MAG_CLASSES = ((6.5, 7.0), (7.0, 7.5), (7.5, 10.0))


# ---------------------------------------------------------------------------
# earthquake control: predicted observable displacement (pure, except the reader)
# ---------------------------------------------------------------------------

def read_gcmt_centroids(ndk_path, cutoff_mjd=lock.LOCK_MJD):
    """Global CMT solutions (NDK format, five lines per event) with reference origin date before the lock and
    origin time before `cutoff_mjd`. Reading stops at the first block whose origin date (first line, columns
    6-15) is on or after 2019-01-01; the rest of that block and everything after it are never parsed. The part
    read must be in ascending date order. Returns dicts: id, mjd (reference origin time), lat, lon (reference
    hypocentre), clat, clon, cdepth_km (centroid), m0 (N m), mw, plane1, plane2 (strike, dip, rake)."""
    if cutoff_mjd > lock.LOCK_MJD:
        raise lk.GateError("Global CMT limit after the data lock")
    stop = lock.LOCK_ISO_DAY.replace("-", "/")
    out, last = [], ""
    with open(ndk_path, encoding="ascii", errors="replace") as f:
        while True:
            l1 = f.readline()
            if not l1:
                break
            if not l1.strip():
                continue
            date = l1[5:15]
            if date >= stop:
                break  # hold-out part starts here; nothing after this is parsed
            if date < last:
                raise ValueError("Global CMT file not in ascending date order (%s after %s)" % (date, last))
            last = date
            block = [f.readline() for _ in range(4)]
            if any(not x for x in block):
                raise ValueError("truncated NDK block at %s" % date)
            l2, l3, l4, l5 = block
            c = l3.split()
            if len(c) < 8 or c[0] != "CENTROID:":
                raise ValueError("unexpected centroid line at %s" % date)
            h, m, sec = l1[16:26].strip().split(":")
            y, mo, d = (int(x) for x in date.split("/"))
            t = date_to_mjd(dt.date(y, mo, d)) + (int(h) * 3600 + int(m) * 60 + float(sec)) / 86400.0
            if t >= cutoff_mjd:
                continue
            tok = l5.split()
            m0 = float(tok[-7]) * 10.0 ** int(l4[0:2]) * 1e-7   # dyne cm -> N m
            out.append({"id": l2[0:16].strip(), "mjd": t, "lat": float(l1[27:33]), "lon": _wrap(float(l1[34:41])),
                        "clat": float(c[3]), "clon": _wrap(float(c[5])), "cdepth_km": float(c[7]), "m0": m0,
                        "mw": (math.log10(m0) - 9.1) / 1.5,
                        "plane1": tuple(float(x) for x in tok[-6:-3]), "plane2": tuple(float(x) for x in tok[-3:])})
    return out


def match_gcmt(events, gcmt, max_dt_s=GCMT_MAX_DT_S, max_km=GCMT_MAX_KM, max_dmag=GCMT_MAX_DMAG):
    """Per control event the Global CMT solution nearest in time with |dt| <= max_dt_s, reference hypocentre
    within max_km of the epicentre and |Mw - M| <= max_dmag; None if there is none."""
    t = np.array([g["mjd"] for g in gcmt]) if gcmt else np.zeros(0)
    order = np.argsort(t)
    ts = t[order]
    tol = max_dt_s / 86400.0
    out = []
    for e in events:
        a, b = np.searchsorted(ts, [e["mjd"] - tol, e["mjd"] + tol + 1e-12])
        best = None
        for j in order[a:b]:
            g = gcmt[j]
            if abs(g["mjd"] - e["mjd"]) > tol or abs(g["mw"] - e["mag"]) > max_dmag:
                continue
            if float(ns.great_circle_km(e["lat"], e["lon"], g["lat"], g["lon"])) > max_km:
                continue
            if best is None or abs(g["mjd"] - e["mjd"]) < abs(best["mjd"] - e["mjd"]):
                best = g
        out.append(best)
    return out


def fault_size_m(mw):
    """Rupture length and down-dip width (m) from Wells and Coppersmith (1994), all slip types: subsurface
    rupture length log10(RLD / km) = -2.44 + 0.59 Mw, width log10(RW / km) = -1.01 + 0.32 Mw."""
    length = 10.0 ** (WC94_LENGTH[0] + WC94_LENGTH[1] * mw) * 1e3
    width = 10.0 ** (WC94_WIDTH[0] + WC94_WIDTH[1] * mw) * 1e3
    return length, width


def control_fault(g, plane):
    """Uniform-slip rectangular fault (Okada 1985) of a Global CMT solution on one nodal plane: centred on the
    centroid, size from `fault_size_m`, slip = M0 / (mu L W), mu = 30 GPa, Poisson ratio 0.25; lowered where
    needed so that the top edge is at least DISP_MIN_TOP_M deep."""
    strike, dip, rake = plane
    dip = min(max(float(dip), 1.0), 90.0)
    length, width = fault_size_m(g["mw"])
    depth = max(g["cdepth_km"] * 1e3, DISP_MIN_TOP_M + 0.5 * width * math.sin(math.radians(dip)))
    slip = g["m0"] / (RIGIDITY_PA * length * width)
    return RectangularFault(lat=g["clat"], lon=g["clon"], depth=depth, strike=float(strike), dip=dip,
                            rake=float(rake), length=length, width=width, slip=slip, nu=POISSON, mu=RIGIDITY_PA)


def kth_horizontal_mm(fault, lat, lon, k=DISP_K):
    """Predicted static horizontal displacement (mm) at the k-th largest of the stations (lat, lon); None if
    fewer than k stations. The flat half-space is used at every distance (no validity warning)."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    if len(lat) < k:
        return None
    u = fault.displacement_at(lat, lon, max_distance_m=None)
    h = np.hypot(u[:, 0], u[:, 1]) * 1e3
    h = np.where(np.isfinite(h), h, 0.0)
    return float(np.sort(h)[-k])


def displacement_stratum(d_mm, edges=DISP_EDGES_MM):
    """Stratum label of a predicted displacement: '<2', '2-5', '5-20', '>=20' (mm, edges DISP_EDGES_MM);
    DISP_FALLBACK when there is no prediction."""
    if d_mm is None:
        return DISP_FALLBACK
    for i, b in enumerate(edges):
        if d_mm < b:
            return ("<%g" % b) if i == 0 else "%g-%g" % (edges[i - 1], b)
    return ">=%g" % edges[-1]


def displacement_strata(edges=DISP_EDGES_MM):
    return [displacement_stratum(x, edges) for x in [0.0] + list(edges)] + [DISP_FALLBACK]


def control_displacement(events, spans, gcmt, k=DISP_K):
    """Adds to each control event the matched Global CMT solution, the predicted horizontal displacement at
    the k-th largest station among the stations with data at the event date (first <= t < end) within r(M)
    of the epicentre, on the base nodal plane (`lineb_power.base_plane`; the other plane's value is kept as
    a description) and the displacement stratum. Events without a match get DISP_FALLBACK."""
    names, lat, lon, first, end = spans[:5]
    out = []
    for e, g in zip(events, match_gcmt(events, gcmt)):
        e = dict(e, gcmt=None, d_k_mm=None, d_k_other_mm=None)
        if g is not None:
            d = ns.great_circle_km(e["lat"], e["lon"], lat, lon)
            sel = (d <= e["radius_km"]) & (first <= e["mjd"]) & (end > e["mjd"])
            base, other = lb.base_plane(g["plane1"], g["plane2"])
            e.update(gcmt=g["id"], gcmt_mw=round(g["mw"], 2), gcmt_depth_km=g["cdepth_km"],
                     d_k_mm=kth_horizontal_mm(control_fault(g, base), lat[sel], lon[sel], k),
                     d_k_other_mm=kth_horizontal_mm(control_fault(g, other), lat[sel], lon[sel], k))
        e["stratum"] = displacement_stratum(e["d_k_mm"])
        out.append(e)
    return out


def _control_block(rows):
    k = sum(x["hit"] for x in rows)
    p = sum(x["p"] for x in rows)
    sd = math.sqrt(sum(x["p"] * (1.0 - x["p"]) for x in rows))
    return {"events": len(rows), "hits": int(k), "expected": round(p, 2), "null_sd": round(sd, 2),
            "recall_95": _wilson(k, len(rows)), "chance_share": round(p / len(rows), 3) if rows else None,
            "above_chance": bool(rows and k - p >= max(CONTRAST_MIN, CONTRAST_SD * sd))}


def _wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 3), round(c + h, 3)]


def _windowed_high(dist):
    return [d for d in dist if high_support(d) and d.get("chance")]


def quake_control(dist, events):
    """Share of control earthquakes covered by a high-support episode (event time inside [lo, hi], a footprint
    site within r(M)) against the share expected at random dates (each episode's start uniform over its
    footprint window, footprint and duration kept; analytic). Above chance if hits - expected >= max(3, 2 sd);
    recall with its 95 % interval per magnitude class (description) and per stratum of predicted displacement
    (`control_displacement`; events without the field count as DISP_FALLBACK), each stratum with its own
    chance and above-chance reading, and the registered reading (`control_reading`). Events with a `cluster`
    (dependent: foreshock or aftershock of a larger event) are left out of every figure and only counted."""
    high = _windowed_high(dist)
    hits = exp = var = 0.0
    rows, dep = [], []
    for e in events:
        miss, hit = 1.0, False
        for d in high:
            if ns.great_circle_km(e["lat"], e["lon"], np.asarray(d["lat"]), np.asarray(d["lon"])).min() > e["radius_km"]:
                continue
            hit |= d["lo"] <= e["mjd"] <= d["hi"]
            miss *= 1.0 - window_cover(d["chance"]["window"], e["mjd"], d["hi"] - d["lo"])
        p = 1.0 - miss
        if e.get("cluster"):
            dep.append(dict(e, hit=bool(hit), p=p))
            continue
        hits += hit
        exp += p
        var += p * (1.0 - p)
        rows.append(dict(e, hit=bool(hit), p=p))
    events = rows
    sd = math.sqrt(var)
    by_mag = {}
    for a, b in CONTROL_MAG_CLASSES:
        r = [x for x in rows if a <= x["mag"] < b]
        k = sum(x["hit"] for x in r)
        by_mag["%g-%g" % (a, b)] = {"events": len(r), "hits": int(k), "expected": round(sum(x["p"] for x in r), 2),
                                    "recall_95": _wilson(k, len(r))}
    by_disp = {s: _control_block([x for x in rows if x.get("stratum", DISP_FALLBACK) == s])
               for s in displacement_strata()}
    return {"events": len(events), "hits": int(hits), "expected": round(exp, 3), "null_sd": round(sd, 3),
            "share": (hits / len(events)) if events else None, "share_chance": (exp / len(events)) if events else None,
            "passes": bool(events and hits - exp >= max(CONTRAST_MIN, CONTRAST_SD * sd)), "by_magnitude": by_mag,
            "by_displacement": by_disp, "reading": control_reading(by_disp),
            "recall_by_displacement": recall_by_displacement(rows),
            "dependent_removed": len(dep), "dependent_hits": int(sum(x["hit"] for x in dep)),
            "dependent_by_relation": dict(collections.Counter(x["cluster"]["relation"] for x in dep)),
            "rows": rows, "dependent_rows": dep}


def control_reading(by_disp):
    """Registered reading of the displacement strata: the lowest stratum is the negative control of the chance
    model (above chance there: the chance level is invalid and no stratum is read); otherwise the top stratum
    must be above chance (else the chain is faulty and the null bound is not stated); the middle strata are
    described. A pass shows only that the chain keeps large co-seismic steps at the right time and place."""
    strata = displacement_strata()
    low, top = by_disp[strata[0]], by_disp[strata[len(DISP_EDGES_MM)]]
    if low["above_chance"]:
        return {"verdict": "chance level invalid", "consequence": "no stratum is read and the null bound is not stated"}
    if not top["above_chance"]:
        return {"verdict": "chain faulty", "consequence": "the null bound is not stated"}
    return {"verdict": "chain keeps large steps",
            "consequence": "the chain (tiling, quota, ownership, join, class) keeps large co-seismic steps at the "
                           "right time and place; nothing follows for slow transients of days to weeks"}


def recall_by_displacement(rows):
    """Recall per displacement stratum in the units of the stage-B recovery curves (descriptive): predicted
    horizontal step at the rank-k station (range and median, mm), events, hits, recall with its 95 % interval,
    chance share and the excess recall (hits - expected) / events. Events without a mechanism are left out."""
    out = []
    edges = [0.0] + list(DISP_EDGES_MM) + [None]
    for i, s in enumerate(displacement_strata()[:-1]):
        r = [x for x in rows if x.get("stratum") == s]
        k, p = sum(x["hit"] for x in r), sum(x["p"] for x in r)
        out.append({"stratum": s, "d3_range_mm": [edges[i], edges[i + 1]],
                    "d3_median_mm": round(float(np.median([x["d_k_mm"] for x in r])), 2) if r else None,
                    "events": len(r), "hits": int(k), "recall": round(k / len(r), 3) if r else None,
                    "recall_95": _wilson(k, len(r)), "chance_share": round(p / len(r), 3) if r else None,
                    "excess_recall": round((k - p) / len(r), 3) if r else None})
    return out


def equipment_events(steps1, station_pos, table):
    """Negative control events: listed equipment (code-1) steps before the limit at stations whose position lies
    in the core of a blind run tile."""
    out = []
    for st, days in steps1.items():
        if st not in station_pos or days is None or not len(days):
            continue
        la, lo = station_pos[st]
        tid = owner_tile(la, lo)
        row = table.get(tid, {})
        if row.get("run") and not row.get("not_blind"):
            out += [{"station": st, "mjd": float(t), "tile": tid} for t in days]
    return out


def equipment_control(dist, events):
    """Equipment negative control: share of listed equipment steps covered by a high-support episode whose
    footprint holds the station, against the random-date share (analytic, footprint windows). Fails if the
    hits are above twice the chance count and hits - expected >= max(3, 2 sd)."""
    by_st = collections.defaultdict(list)
    for d in _windowed_high(dist):
        for x in d["stations"]:
            by_st[x].append(d)
    hits = exp = var = 0.0
    n = 0
    for e in events:
        ds = by_st.get(e["station"])
        if not ds:
            continue
        n += 1
        miss, hit = 1.0, False
        for d in ds:
            hit |= d["lo"] <= e["mjd"] <= d["hi"]
            miss *= 1.0 - window_cover(d["chance"]["window"], e["mjd"], d["hi"] - d["lo"])
        p = 1.0 - miss
        hits += hit
        exp += p
        var += p * (1.0 - p)
    sd = math.sqrt(var)
    fails = bool(hits > 2.0 * exp and hits - exp >= max(CONTRAST_MIN, CONTRAST_SD * sd))
    return {"steps": len(events), "steps_at_class_stations": n, "hits": int(hits), "expected": round(exp, 3),
            "null_sd": round(sd, 3), "passes": not fails}


def density_stratum(stations_counted):
    return sum(stations_counted >= x for x in DENSITY_STRATA)


def quiet_min_sy(rate_ref=None):
    rate = QUIET_RATE_REF if rate_ref is None else rate_ref
    return (1000.0 * QUIET_MIN_EXPECTED / rate) if rate else None


def _holm(pvals):
    """Holm-adjusted p-values of a dict."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * pvals[k]))
        out[k] = run
    return out


def noise_census(dist, table, rate_ref=None):
    """Per density stratum: high-support episodes without a testable dated label on quiet tiles and on blind
    non-quiet tiles (owner tile; core station-years; tiles not blind to a tuning region are left out). Exposure =
    core SY x mean (1 - p_any) over the class episodes of the tile set. Descriptive only, no verdict: U_blind out
    of U_blind + U_quiet against the exposure share of the blind tiles, with the binomial two-sided p and Holm as
    figures. U_high_no_quake counts the same episodes without any observed earthquake label (quiet tiles have no
    M >= 5 by definition, so co- and post-seismic episodes with an untestable earthquake label raise U_blind)."""
    from scipy.stats import binomtest
    min_sy = quiet_min_sy(rate_ref)
    out, pv = {}, {}
    for st in range(len(DENSITY_STRATA) + 1):
        rows = {tid: r for tid, r in table.items() if r.get("run") and not r.get("not_blind")
                and density_stratum(r["stations_counted"]) == st}
        sets = {"quiet": {t for t, r in rows.items() if r.get("quiet")},
                "blind": {t for t, r in rows.items() if not r.get("quiet")}}
        o = {}
        for name, ts in sets.items():
            sy = sum(rows[t]["core_station_years"] for t in ts)
            h = [d for d in dist if high_support(d) and d["owner"] in ts and d.get("chance")]
            u = sum(d.get("cause_v2") == "unexplained" for d in h)
            u_nq = sum(d.get("cause_v2") == "unexplained" and not (d.get("labels_v2") or d.get("labels") or {}).get("earthquake")
                       for d in h)
            keep = float(np.mean([1.0 - d["p_any"] for d in h])) if h else 1.0
            per = [1000.0 * sum(d.get("cause_v2") == "unexplained" for d in h if d["owner"] == t)
                   / rows[t]["core_station_years"] for t in ts if rows[t]["core_station_years"] > 0]
            o[name] = {"tiles": len(ts), "core_sy": round(sy, 1), "high": len(h), "U_high": int(u), "U_high_no_quake": int(u_nq),
                       "mean_1_minus_p_any": round(keep, 4), "exposure": sy * keep,
                       "rate_per_1000_core_sy": (1000.0 * u / sy) if sy else None,
                       "tile_rates_q10_q50_q90": ([round(float(x), 2) for x in np.percentile(per, [10, 50, 90])]
                                                  if per else None)}
        q, b = o["quiet"], o["blind"]
        o["statement"] = bool(min_sy is not None and q["core_sy"] >= min_sy)
        o["min_quiet_core_sy"] = min_sy
        n = q["U_high"] + b["U_high"]
        share = b["exposure"] / (b["exposure"] + q["exposure"]) if (b["exposure"] + q["exposure"]) > 0 else None
        o["blind_expected"] = (n * share) if share is not None else None
        o["p_two_sided"] = binomtest(b["U_high"], n, share).pvalue if (n and share and 0 < share < 1) else None
        if o["statement"] and o["p_two_sided"] is not None:
            pv[str(st)] = o["p_two_sided"]
        out[str(st)] = o
    adj = _holm(pv)
    for st, o in out.items():
        o["p_holm"] = adj.get(st)
        if not o["statement"]:
            o["reading"] = "described; quiet basis below the minimum"
        elif o["p_holm"] is None:
            o["reading"] = "described; no episodes"
        else:
            o["reading"] = "described; blind %s the exposure expectation" % (
                "above" if o["blind"]["U_high"] > o["blind_expected"] else "at or below")
    return out


def season_check(tile_results, lags=LAGS):
    """T020's combined season statistic per lag over the tiles (owned episodes of unflagged streams)."""
    out = {}
    for lag in lags:
        peaks, gm = {}, {}
        for tid, r in tile_results.items():
            spans = [[e["first"], e["last"], e["peak"], e["lat"], e["lon"]] for e in r["episodes"]
                     if e["lag"] == lag and not e["flags"]]
            peaks[tid] = t20.distinct_peaks(spans)
            m = r["grid"][str(lag)]["months"]
            gm[tid] = np.repeat(np.arange(1, 13), m) if m else np.zeros(0, dtype=np.int64)
        c = t20.c1_lag(peaks, gm)
        c.pop("regions", None)
        out[lag] = c
    return out


def flag_counts(tile_results):
    out = {}
    for tid, r in tile_results.items():
        for lag in LAGS:
            rows = [s for s in r["streams"] if s["lag"] == lag]
            bad = sum(1 for s in rows if s["flags"])
            out[(tid, lag)] = {"streams": len(rows), "flagged": bad,
                               "covered": bool(rows) and bad <= TILE_FLAGGED_MAX_SHARE * len(rows)}
    return out


def lag30_kept(tile_results, c1res):
    rows = [s for r in tile_results.values() for s in r["streams"] if s["lag"] == 30]
    if not rows:
        return False
    unflagged = sum(1 for s in rows if not s["flags"])
    c = c1res.get(30)
    return bool(unflagged >= t20.LAG30_MIN_UNFLAGGED_SHARE * len(rows) and c and c["judged"] and c["holds"])


def ownership_counts(dist, table=None):
    """Distinct episodes (all and high-support) with members from more than one tile, and (tiled run only)
    those whose owner by footprint centroid is not a running tile; the latter are in the census, the
    controls and the catalogue, but in no per-tile census and not in the noise comparison."""
    multi = [d for d in dist if len(d["tiles"]) > 1]
    out = {"distinct_multi_tile": len(multi), "high_multi_tile": sum(high_support(d) for d in multi),
           "distinct_owner_not_running": None, "high_owner_not_running": None}
    if table:
        off = [d for d in dist if not table.get(d["owner"], {}).get("run")]
        out.update(distinct_owner_not_running=len(off), high_owner_not_running=sum(high_support(d) for d in off))
    return out


def survivors_by_tile(dist, run_ids):
    """Surviving (high-support, unexplained) distinct episodes per owner tile for every run tile, zeros
    included, so that a missing tile in the null bound is an error and never a silent zero; and the number of
    survivors whose owner by centroid is a tile that does not run."""
    out = {t: 0 for t in run_ids}
    lost = 0
    for d in dist:
        if high_support(d) and d.get("cause_v2") == "unexplained":
            if d["owner"] in out:
                out[d["owner"]] += 1
            else:
                lost += 1
    return out, lost


def evaluate(tile_results, refs, table=None, station_years=None, control=None, equip_events=None):
    c1res = season_check(tile_results)
    census_lags = [lag for lag in PRIMARY_LAGS if c1res[lag]["holds"]]
    keep30 = lag30_kept(tile_results, c1res)
    counts = flag_counts(tile_results)
    eps = [e for r in tile_results.values() for e in r["episodes"]
           if not e["flags"] and counts[(e["tile"], e["lag"])]["covered"]]
    primary = [e for e in eps if e["lag"] in census_lags]
    dist = annotate_v2(attribute(distinct_from(primary, join_episodes(primary)), refs), refs)
    if station_years is None and table:
        station_years = sum(r["station_years"] for r in table.values() if r.get("run"))
    per_lag = {}
    for lag in list(PRIMARY_LAGS) + ([30] if keep30 else []):
        sub = [e for e in eps if e["lag"] == lag]
        dl = attribute(distinct_from(sub, join_episodes(sub)), refs)
        per_lag[lag] = {"census": census(dl), "label_rates": label_rates(dl)}
    by_tile = collections.defaultdict(list)
    for d in dist:
        by_tile[d["owner"]].append(d)
    tiles_out = {}
    for tid, r in tile_results.items():
        tiles_out[tid] = {"K": r["K"], "centre_sites": r["centre_sites"], "core_centre_sites": r["core_centre_sites"],
                          "covered": {str(lag): counts[(tid, lag)] for lag in LAGS},
                          "not_blind": (table or {}).get(tid, {}).get("not_blind", []),
                          "census": census(by_tile.get(tid, []))}
    survivors, surv_lost = survivors_by_tile(
        dist, [t for t, r in table.items() if r.get("run")] if table else list(tile_results))
    blind = [d for d in dist if not any((table or {}).get(t, {}).get("not_blind") for t in d["tiles"])]
    sy_blind = (sum(r["station_years"] for r in table.values() if r.get("run") and not r.get("not_blind"))
                if table else None)
    return {"season_check": c1res, "census_lags": census_lags, "lag30_kept": keep30,
            "census_v2": census_v2(dist, station_years), "census_v2_blind": census_v2(blind, sy_blind),
            "noise": noise_census(dist, table) if table else None,
            "quake_control": quake_control(dist, control) if control is not None else None,
            "equipment_control": equipment_control(dist, equip_events) if equip_events is not None else None,
            "list_coverage": refs.list_coverage, "ownership": ownership_counts(dist, table),
            "survivors_by_tile": survivors, "survivors_owner_not_running": surv_lost,
            "moved_span_census": census(dist), "label_rates": label_rates(dist),
            "per_lag": per_lag, "tiles": tiles_out,
            "catalogue": sorted(dist, key=lambda d: (not high_support(d), -d["peak_over_u"], d["first"]))}


# ---------------------------------------------------------------------------
# inputs and gate
# ---------------------------------------------------------------------------

def tile_list_path(out, tid):
    return os.path.join(out, "tiles", tid, "stations.txt")


def accelerated_commands(st, nw, scope, verify, seed, injected=False):
    st[1] = os.path.join(HERE, "lineA_tile_station.py")
    nw[1] = os.path.join(HERE, "lineA_tile_network.py")
    for cmd in (st, nw):
        cmd.extend(["--verify", str(verify), "--verify-seed", str(seed), "--verify-scope", scope])
        if injected:
            cmd.append("--injected")
    return st, nw


def tile_commands(tid, row, out=None, verify=cache.VERIFY_PERCENT, seed=cache.VERIFY_SEED):
    out = OUT if out is None else out
    st, nw = t20.stage_commands(tid, out=os.path.join(out, "tiles"), station_list=tile_list_path(out, tid),
                                box=tuple(row["ext"]), passes=tuple(row["passes"]))
    return accelerated_commands(st, nw, tid, verify, seed)


def cache_summary(station, network):
    with open(os.path.join(station, "station_stage.json"), encoding="utf-8") as f:
        stations = json.load(f)["counts"]["last_run"]["cache"]
    with open(os.path.join(network, "network_stage.json"), encoding="utf-8") as f:
        seasonal = json.load(f)["cache"]
    if stations["root"] != str(cache.ROOT) or seasonal["root"] != str(cache.ROOT):
        raise lk.GateError("worker cache version differs from the run")
    return dict(stations=stations, seasonal=seasonal)


def registered_files():
    files = {"equivalence": str(equivalence.RECORD), "execution": os.path.join(REPO, EXECUTION_MD),
             "tiles": TILE_FILE, "quality": runner.QUALITY, "steps": runner.STEPS, "ring_config": runner.RING_CONFIG,
             "comcat_csv": COMCAT_CSV, "comcat_meta": COMCAT_META, "confirm_k_values": t20.K_FILE,
             "gcmt_ndk": GCMT_NDK, "stageB_design": os.path.join(EXPERIMENT, "stageB_design.json")}
    for name, p in KNOWN_LISTS.items():
        files["known_" + name] = p
    for region in CONFIRM_REGIONS:
        files["confirm_stations_" + region] = t20.station_list_path(region)
    return files


def census_v2_settings():
    """Every setting of the registered census statistic (section 17 of the pre-registration)."""
    return {
        "unit": "distinct episode of the primary list (ATTRIBUTION.unit)",
        "class": "high-support: at least %d distinct unflagged streams (lag, pass, stream) of a single tile, or "
                 "members at all of lags %s in a single tile; copies of one episode kept by several tiles are "
                 "joined, and the class counts the tile with the most streams (n_streams = max over tiles)"
                 % (HIGH_MIN_STREAMS, list(HIGH_ALL_LAGS)),
        "ownership_report": "reported: distinct episodes (all, high-support) with members from more than one "
                            "tile, and those whose owner by footprint centroid is not a running tile; the latter "
                            "are in the census, the controls and the catalogue, but leave the per-tile census and "
                            "the noise comparison",
        "high_min_streams": HIGH_MIN_STREAMS, "high_all_lags": list(HIGH_ALL_LAGS),
        "draws": CHANCE_DRAWS, "seed": CHANCE_SEED,
        "draw_window": "start day uniform over the footprint window: inside the episode's grid record, with at least "
                       "max(%d, %g of) its footprint stations having data (quality table, first to last day before "
                       "the limit) over the whole moved span; duration and footprint kept" % (FP_MIN_PRESENT,
                                                                                         SHIFT_MIN_PRESENT),
        "list_window": "list label only for episodes whose span lies inside [first entry - %d d, last entry + %d d] "
                       "of the testable lists with an entry within the standard match distance (validity period, "
                       "list ends capped at the limit); draws restricted to that part of the footprint window"
                       % (LIST_VALID_MARGIN, LIST_VALID_MARGIN),
        "list_complete_end": dict(LIST_COMPLETE_END),
        "list_complete_rule": "rows of a list starting after its systematic window's end are left out (before the "
                              "validity period and the coverage are computed)",
        "list_valid_margin_days": LIST_VALID_MARGIN, "fp_min_present": FP_MIN_PRESENT,
        "fp_min_share": SHIFT_MIN_PRESENT,
        "list_match": "standard match (ATTRIBUTION.known_sse); if its chance > %g the strict match (entry covers %g "
                      "of the span, entry within patch_km + %g km of the footprint centroid); if that chance is also "
                      "> %g the list is saturating for the episode" % (SATURATION_P, STRICT_COVER, STRICT_KM,
                                                                      SATURATION_P),
        "saturation_p": SATURATION_P, "strict_cover": STRICT_COVER, "strict_km": STRICT_KM,
        "list_testable": "median over its entries of the share of %d-day spans starting inside the list's validity "
                         "period that overlap an entry of the same list within %g km + patch_km below %g; "
                         "untestable lists neither match nor explain" % (LIST_COVER_SPAN, LIST_COVER_KM,
                                                                          LIST_COVER_MAX),
        "list_cover_span": LIST_COVER_SPAN, "list_cover_km": LIST_COVER_KM, "list_cover_max": LIST_COVER_MAX,
        "contrast": "list label on testable class episodes: M matched, S = sum of chances, sd = sqrt(sum p(1-p)); "
                    "present if M - S >= max(%g, %g sd); confirmatory only in the confirmation run, descriptive per "
                    "region in the global run" % (CONTRAST_MIN, CONTRAST_SD),
        "contrast_min": CONTRAST_MIN, "contrast_sd": CONTRAST_SD,
        "equipment_class": "a listed code-1 step inside the span at no less than %g of the footprint stations"
                           % EQUIP_SHARE, "equip_share": EQUIP_SHARE,
        "edge_gap_chance": "share of usable whole-year moves at which the edge rule fires, over all footprint "
                           "sites (a site without data in the moved span counts as affected, as at the true span); "
                           "at least %d usable moves" % SHIFT_MIN_USABLE,
        "testable_label": "a dated label (earthquake, equipment, edge_gap) whose chance is at most %g; the list "
                          "label if the list test is standard or strict" % SATURATION_P,
        "statistic": "U = class episodes without a testable dated label (common_mode and seasonal reported beside "
                     "it, not explaining)",
        "p_any": "1 - product over the testable labels of (1 - chance)",
        "noise": "descriptive, no verdict: per density stratum %s (stations counted): quiet tiles (no M >= %g and no list entry within %g km "
                 "of the core) against blind non-quiet tiles, tiles not blind to a tuning region left out; "
                 "owner tile; core station-years; exposure = core SY x mean(1 - p_any); U_blind out of U_blind + "
                 "U_quiet against the blind exposure share, binomial two-sided p and Holm reported as figures "
                 "(alpha %g not used for a claim); U without any observed earthquake label beside it; figures if the quiet core SY reach %g expected episodes at the reference "
                 "rate %s per 1000 core SY" % (list(DENSITY_STRATA), QUAKE_MIN_MAG, QUIET_KM, NOISE_ALPHA,
                                               QUIET_MIN_EXPECTED, QUIET_RATE_REF),
        "density_strata": list(DENSITY_STRATA), "quiet_km": QUIET_KM, "noise_alpha": NOISE_ALPHA,
        "quiet_min_expected": QUIET_MIN_EXPECTED, "quiet_rate_ref": QUIET_RATE_REF, "quiet_min_core_sy": quiet_min_sy(),
        "quake_control": "ComCat M >= %g before the limit, >= %d stations with data within r(M), epicentre in a "
                         "blind run tile, independent after declustering (quake_control_decluster); hit: class episode with the date in [lo, hi] and a footprint site within "
                         "r(M); chance analytic over the footprint windows; above chance if H - P >= max(%g, %g sd); "
                         "recall per magnitude class %s" % (CONTROL_MIN_MAG, CONTROL_MIN_STATIONS, CONTRAST_MIN,
                                                            CONTRAST_SD, [list(x) for x in CONTROL_MAG_CLASSES]),
        "control_min_mag": CONTROL_MIN_MAG, "control_min_stations": CONTROL_MIN_STATIONS,
        "quake_control_displacement": (
            "control events stratified by the predicted static horizontal displacement at rank k = %d (largest "
            "first) among the stations with data at the event date within r(M) of the epicentre; strata %s mm (edges %s); "
            "model: uniform-slip rectangular fault in an elastic half-space (Okada 1985), mu %g Pa, Poisson %g, "
            "centred on the Global CMT centroid (centroid depth), base nodal plane (shallower plane for dip-slip, "
            "else the first plane), length log10(km) = %g + %g Mw and width log10(km) = %g + %g Mw (Wells and "
            "Coppersmith 1994, all slip types), slip = M0 / (mu L W), top edge at least %g m deep; Global CMT "
            "match: nearest in time with |dt| <= %g s, reference hypocentre within %g km of the epicentre, "
            "|Mw - M| <= %g, solutions before 2019-01-01 only; no match: stratum '%s' (r(M) rule only, "
            "unstratified); per stratum recall with 95 %% interval, chance analytic as above, above chance if "
            "H - P >= max(%g, %g sd); magnitude classes kept as description"
            % (DISP_K, displacement_strata(), list(DISP_EDGES_MM), RIGIDITY_PA, POISSON, WC94_LENGTH[0],
               WC94_LENGTH[1], WC94_WIDTH[0], WC94_WIDTH[1], DISP_MIN_TOP_M, GCMT_MAX_DT_S, GCMT_MAX_KM,
               GCMT_MAX_DMAG, DISP_FALLBACK, CONTRAST_MIN, CONTRAST_SD)),
        "disp_k": DISP_K, "disp_edges_mm": list(DISP_EDGES_MM), "disp_fallback": DISP_FALLBACK,
        "disp_min_top_m": DISP_MIN_TOP_M, "fault_length_wc94": list(WC94_LENGTH),
        "fault_width_wc94": list(WC94_WIDTH), "rigidity_pa": RIGIDITY_PA, "poisson": POISSON,
        "gcmt_max_dt_s": GCMT_MAX_DT_S, "gcmt_max_km": GCMT_MAX_KM, "gcmt_max_dmag": GCMT_MAX_DMAG,
        "quake_control_decluster": (
            "before any figure, the control events are declustered by Gardner and Knopoff (1974) windows on the "
            "catalogue rows with M >= %g dated before the limit (the rule of the Line B event set): in decreasing "
            "magnitude, earlier first among equal magnitudes, each independent event makes every smaller or equal "
            "event within 10^(0.1238 M + 0.983) km and within 10^(0.032 M + 2.7389) days (M >= 6.5) before or after "
            "it dependent; dependent events are left out of every figure and only counted (with their relation to "
            "the dominant event)" % CONTROL_MIN_MAG),
        "decluster": "gardner_knopoff_1974", "decluster_min_mag": CONTROL_MIN_MAG,
        "quake_control_reading": (
            "per displacement stratum: '%s' is the negative control of the chance model: above chance there, the "
            "chance level is called invalid and no stratum is read; otherwise '%s' must be above chance, else the "
            "chain is called faulty and the null bound is not stated; the middle strata are described; a pass "
            "shows only that the chain (tiling, quota, ownership, join, class) keeps large co-seismic steps at "
            "the right time and place, nothing about slow transients of days to weeks; recall per stratum is "
            "also given in the units of the stage-B recovery (predicted step at the rank-k station, mm; "
            "descriptive)" % (displacement_strata()[0], displacement_strata()[len(DISP_EDGES_MM)])),
        "equipment_control": "code-1 steps at stations in blind run tiles; hit: class episode holding the station "
                             "with the date in [lo, hi]; fails if H > 2 P and H - P >= max(%g, %g sd)"
                             % (CONTRAST_MIN, CONTRAST_SD),
        "confirmation": {"regions": list(CONFIRM_REGIONS), "min_testable": CONFIRM_MIN_TESTABLE,
                         "verdict_region": CONFIRM_VERDICT_REGION,
                         "rule": "census of the verdict region (Boso; development evidence, not an independent "
                                 "confirmation); Hikurangi and the pooled census described; fewer than %d testable: "
                                 "not testable; contrast present: confirmed; "
                                 "else not confirmed; the global run requires a recorded result"
                                 % CONFIRM_MIN_TESTABLE},
    }


def execution():
    return {"implementation_sha256": cache.implementation(), "cache_root": str(cache.ROOT),
            "verify_percent": cache.VERIFY_PERCENT, "verify_seed": cache.VERIFY_SEED,
            "protocol_sha256": lk.sha256_file(os.path.join(REPO, EXECUTION_MD)),
            "comparison_sha256": lk.sha256_file(equivalence.RECORD)}


def check_execution(reg, token):
    start = time.perf_counter()
    if reg.get("execution") != execution() or cache.ROOT != cache.cache_root():
        raise lk.GateError("registered implementation, comparison or cache version differs")
    with lock_cutoff():
        equivalence.check(sys.modules[__name__], token)
    print("P equivalence passed in %.3f s" % (time.perf_counter() - start), flush=True)


def expected_inputs(head):
    with open(TILE_FILE, encoding="utf-8") as f:
        tab = json.load(f)["tiles"]
    with lock_cutoff():
        settings = t2.settings(OPTIONS_P)
    for key in ("regions", "lags", "primary_lags"):
        settings.pop(key)
    cmds = {tid: [runner.portable(c) for c in tile_commands(tid, row)] for tid, row in tab.items() if row["run"]}
    return {"code_commit": head, "p_commit": P_COMMIT, "p_frozen_paths": list(P_FROZEN_PATHS),
            "execution": execution(),
            "settings": settings, "lags": list(LAGS), "primary_lags": list(PRIMARY_LAGS),
            "seasonal": t19.seasonal_settings(), "network_flags": list(NETWORK_FLAGS_P),
            "tiling": {"rule": TILE_RULE, "core_deg": CORE_DEG, "margin_deg": MARGIN_DEG,
                       "min_tile_stations": MIN_TILE_STATIONS, "tiles_run": len(cmds),
                       "ownership": "footprint centroid in the core; a tile also keeps an episode whose centroid "
                                    "lies in the core of a tile that does not run, or of a running tile whose "
                                    "extended box misses one of the episode's detection sites; duplicates are "
                                    "joined into distinct episodes",
                       "input_stations": sum(r["input_stations"] for r in tab.values() if r["run"])},
            "stream_flags": {"cover_norm_max": COVER_NORM_MAX, "above_cap_max_share_of_K": ABOVE_CAP_MAX,
                             "tile_flagged_max_share": TILE_FLAGGED_MAX_SHARE},
            "attribution": ATTRIBUTION, "census_v2": census_v2_settings(),
            "moved_span_description": dict(MOVED_SPAN_DESCRIPTION, status="described only; not a statistic"),
            "shift_years": list(SHIFT_YEARS),
            "commands_sha256": lk.digest_json(cmds), "command_example": cmds[sorted(cmds)[0]] if cmds else None,
            "out": OUT, "run_log": RUN_LOG, "disk_min_gb": DISK_MIN_GB,
            "files": {k: {"path": p, "sha256": lk.sha256_file(p)} for k, p in sorted(registered_files().items())}}


def cmd_inputs(a):
    head, clean = lk.code_state(REPO)
    if not clean:
        raise lk.GateError("src/ or scripts/ differ from HEAD; commit the code first")
    t20.check_p_frozen(head)
    with lock_cutoff():
        equivalence.check(sys.modules[__name__], lk.GateToken(head, {}, {}))
    check_tiles()
    out = expected_inputs(head)
    path = a.path if os.path.isabs(a.path) else os.path.join(REPO, a.path)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print("wrote %s (code %s; %d tiles)" % (path, head[:7], out["tiling"]["tiles_run"]))


def verify_inputs(reg):
    exp = t19._canonical(expected_inputs(reg["code_commit"]))
    for key in exp:
        if key in ("code_commit", "files"):
            continue
        if reg.get(key) != exp[key]:
            raise lk.GateError("registered %s differ from the code's" % key)
    if set(reg["files"]) != set(exp["files"]):
        raise lk.GateError("registered file list differs")
    for k, v in exp["files"].items():
        if reg["files"][k] != v:
            raise lk.GateError("file %s differs from its registered path or sha256" % k)


def check_disk(path=None, need_gb=DISK_MIN_GB):
    return t20.check_disk(path or OUT, need_gb)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def _rank_task(args):
    tid, row, token, out = args
    t0 = time.time()
    res = rank_tile(token, tid, row["core"], row["ext"], row["K"], tuple(row["passes"]),
                    os.path.join(out, "tiles", tid, "station", "d2"), os.path.join(out, "tiles", tid, "network"))
    res["seconds_rank"] = round(time.time() - t0, 1)
    return res


def cmd_run(a):
    run_log = lk.RunLog(RUN_LOG)
    _, head, _ = lk._git(REPO, "rev-parse", "HEAD")
    run_log.append("invoked", head=head, argv=sys.argv[1:])
    try:
        info = _run(run_log, resume=a.resume, verify=a.verify, seed=a.verify_seed)
    except lk.GateError as e:
        run_log.append("refused", head=head, error=str(e), empty_output_removed=lk.release_output(run_log))
        raise
    except BaseException as e:
        run_log.append("error", head=head, error="%s: %s" % (type(e).__name__, e),
                       empty_output_removed=lk.release_output(run_log))
        raise
    return info


def done_tiles(run_log, code_commit, out=None):
    """Tiles whose result file exists with the sha256 the run log recorded for this code commit."""
    out = OUT if out is None else out
    done = {}
    for e in run_log.entries():
        if e.get("event") == "tile_done" and e.get("code_commit") == code_commit:
            p = os.path.join(out, "tile_results", e["tile"] + ".json")
            if os.path.exists(p) and lk.sha256_file(p) == e["sha256"]:
                done[e["tile"]] = p
    return done


def _run(run_log, resume=False, verify=cache.VERIFY_PERCENT, seed=cache.VERIFY_SEED):
    for rel in (PREREG_MD, PREREG_INPUTS):
        if not os.path.exists(os.path.join(REPO, rel)):
            raise lk.GateError("%s does not exist" % rel)
    with open(os.path.join(REPO, PREREG_INPUTS), encoding="utf-8") as f:
        reg = json.load(f)
    if "code_commit" not in reg:
        raise lk.GateError("the inputs file names no code commit")
    token = lk.git_gate(REPO, [PREREG_MD, PREREG_INPUTS], code_commit=reg["code_commit"], require_remote=True)
    t20.check_p_frozen(reg["code_commit"])
    check_execution(reg, token)
    verify_inputs(reg)
    audit = cache.Audit(verify, seed, "tiles")
    tab, lists = check_tiles(audit)
    run_log.append("cache", tiles=audit.summary())
    if confirmation_result() is None:
        raise lk.GateError("the confirmation (section 19.1) has no recorded result")
    check_disk()
    done, seconds = run_tiles(run_log, reg, token, tab, lists, resume, verify, seed)
    return finish_run(run_log, reg, token, tab, done, seconds)


def run_tiles(run_log, reg, token, tab, lists, resume, verify, seed):
    """Run or resume the station, network and ranking steps after preflight."""
    t2.check_token(token)
    if resume:
        if run_log.has_result():
            raise lk.GateError("the run log already records a result")
        if not any(e.get("event") == "gate_passed" and e.get("code_commit") == reg["code_commit"]
                   for e in run_log.entries()) or not os.path.isdir(OUT):
            raise lk.GateError("nothing to resume for code %s" % reg["code_commit"][:7])
        done = done_tiles(run_log, reg["code_commit"])
        run_log.append("resumed", gate=token.as_dict(), code_commit=reg["code_commit"], tiles_kept=len(done))
    else:
        lk.claim_output(OUT, run_log)
        os.makedirs(os.path.join(OUT, "tile_results"))
        done = {}
        run_log.append("gate_passed", gate=token.as_dict(), code_commit=reg["code_commit"])
    def log(msg):
        with open(os.path.join(OUT, "progress.log"), "a", encoding="utf-8") as progress:
            progress.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg))

    todo = [tid for tid, row in tab.items() if row["run"] and tid not in done]
    for tid in todo:
        if os.path.isdir(os.path.join(OUT, "tiles", tid)):
            shutil.rmtree(os.path.join(OUT, "tiles", tid))      # partial output of an interrupted tile
    seconds = collections.Counter()

    def finish(tid, ar):
        res = ar.get()
        text = json.dumps(res, default=runner._json_default)
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        run_log.append("tile_done", tile=tid, sha256=sha, code_commit=reg["code_commit"])
        lk.write_new(os.path.join(OUT, "tile_results", tid + ".json"), text)
        shutil.rmtree(os.path.join(OUT, "tiles", tid))
        seconds["rank"] += res["seconds_rank"]
        log("ranked %s: %.0f s" % (tid, res["seconds_rank"]))

    pending = None
    with lock_cutoff(), ThreadPool(1) as pool:
        for n, tid in enumerate(todo):
            row = tab[tid]
            os.makedirs(os.path.join(OUT, "tiles", tid))
            with open(tile_list_path(OUT, tid), "w", encoding="utf-8", newline="\n") as f:
                f.write(lists[tid])
            st, nw = tile_commands(tid, row, verify=verify, seed=seed)
            t1 = time.time()
            t20._subprocess(st, os.path.join(OUT, "tiles", tid, "station.log"))
            seconds["station"] += time.time() - t1
            if pending is not None:
                finish(*pending)
                pending = None
            check_disk(need_gb=DISK_MIN_GB / 2)
            t1 = time.time()
            t20._subprocess(nw, os.path.join(OUT, "tiles", tid, "network.log"))
            folder = os.path.join(OUT, "tiles", tid)
            run_log.append("cache", tile=tid, **cache_summary(os.path.join(folder, "station", "d2"),
                                                              os.path.join(folder, "network")))
            seconds["network"] += time.time() - t1
            log("tile %d/%d %s (%d input stations): station and network done" % (n + 1, len(todo), tid,
                                                                                 row["input_stations"]))
            pending = (tid, pool.apply_async(_rank_task, ((tid, row, token, OUT),)))
        if pending is not None:
            finish(*pending)
    done = done_tiles(run_log, reg["code_commit"])
    missing = [tid for tid, row in tab.items() if row["run"] and tid not in done]
    if missing:
        raise RuntimeError("tiles without a result: %s" % ", ".join(missing[:10]))
    return done, seconds


def finish_run(run_log, reg, token, tab, done, seconds):
    results = {}
    for tid in sorted(done):
        with open(done[tid], encoding="utf-8") as f:
            results[tid] = json.load(f)
    with lock_cutoff():
        refs = Refs.load(lock.LOCK_MJD)
        spans = t2.read_station_spans(runner.QUALITY)
        control = control_displacement(control_events(refs.quakes, spans, tab), spans,
                                       read_gcmt_centroids(GCMT_NDK, lock.LOCK_MJD))
        pos ={str(n): (float(a), float(b)) for n, a, b in zip(*spans[:3])}
        ev = evaluate(results, refs, tab, control=control, equip_events=equipment_events(refs.steps1, pos, tab))
        ev["confirmation"] = confirmation_result()
    summary = summary_text("T021 Line A variant P, global census (stage A); gate HEAD %s, code %s, P %s" % (
        token.head, reg["code_commit"], P_COMMIT[:7]), dict(seconds), ev)
    text = json.dumps({"gate": token.as_dict(), "code_commit": reg["code_commit"], "p_commit": P_COMMIT,
                       "seconds": dict(seconds), "evaluation": ev}, indent=1, default=runner._json_default)
    info = {"out": OUT, "results_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "summary_sha256": hashlib.sha256(summary.encode("utf-8")).hexdigest(),
            "census_v2": {k: ev["census_v2"][k] for k in ("distinct", "high", "testable", "matched", "expected",
                                                           "U_high")}}
    run_log.append("result", **info)                   # the result line precedes the result files
    lk.write_new(os.path.join(OUT, "T021_results.json"), text)
    lk.write_new(os.path.join(OUT, "T021_summary.txt"), summary)
    print(summary, end="", flush=True)
    return info


# ---------------------------------------------------------------------------
# confirmation of the census contrast (registered, before the global run)
# ---------------------------------------------------------------------------

CONFIRM_OUT = os.path.join("D:" + os.sep, "Faultline", "runs", "T021_confirm")
CONFIRM_LOG = os.path.join("D:" + os.sep, "Faultline", "runs", "T021_confirm.runlog.jsonl")
CONFIRM_REGIONS = ("boso", "hikurangi")             # run once before stage A; not blind for P
CONFIRM_VERDICT_REGION = "boso"                     # verdict on Boso alone, reported as development evidence (Boso
                                                    # shaped the T020 result); Hikurangi and the pooled set described
CONFIRM_MIN_TESTABLE = 5


def confirmation_result(path=None):
    """The verdict line of the registered confirmation run, or None."""
    log = lk.RunLog(path or CONFIRM_LOG)
    if not os.path.exists(log.path):
        return None
    res = [e for e in log.entries() if e.get("event") == "result"]
    return {"verdict": res[-1].get("verdict"), "results_sha256": res[-1].get("results_sha256")} if res else None


def confirm_verdict(c):
    if c["testable"] < CONFIRM_MIN_TESTABLE:
        return "not testable"
    return "contrast confirmed" if c["contrast_present"] else "contrast not confirmed"


def cmd_confirm(a):
    run_log = lk.RunLog(CONFIRM_LOG)
    _, head, _ = lk._git(REPO, "rev-parse", "HEAD")
    run_log.append("invoked", head=head, argv=sys.argv[1:])
    try:
        info = _confirm(run_log)
    except lk.GateError as e:
        run_log.append("refused", head=head, error=str(e), empty_output_removed=lk.release_output(run_log))
        raise
    except BaseException as e:
        run_log.append("error", head=head, error="%s: %s" % (type(e).__name__, e),
                       empty_output_removed=lk.release_output(run_log))
        raise
    return info


def _confirm(run_log):
    """Station and network stage (P, data before 2019) on the T020 boxes of Boso and Hikurangi with T020's K
    and passes, ranking, attribution and the census v2 pooled over both regions; one run."""
    for rel in (PREREG_MD, PREREG_INPUTS):
        if not os.path.exists(os.path.join(REPO, rel)):
            raise lk.GateError("%s does not exist" % rel)
    with open(os.path.join(REPO, PREREG_INPUTS), encoding="utf-8") as f:
        reg = json.load(f)
    if "code_commit" not in reg:
        raise lk.GateError("the inputs file names no code commit")
    token = lk.git_gate(REPO, [PREREG_MD, PREREG_INPUTS], code_commit=reg["code_commit"], require_remote=True)
    t20.check_p_frozen(reg["code_commit"])
    check_execution(reg, token)
    verify_inputs(reg)
    with open(t20.K_FILE, encoding="utf-8") as f:
        kv = json.load(f)["regions"]
    lk.claim_output(CONFIRM_OUT, run_log)
    run_log.append("gate_passed", gate=token.as_dict(), code_commit=reg["code_commit"])
    per, cats, seconds = {}, [], {}
    with lock_cutoff():
        refs = Refs.load(lock.LOCK_MJD)
        for region in CONFIRM_REGIONS:
            t0 = time.time()
            st, nw = t20.stage_commands(region, out=CONFIRM_OUT)
            t20._subprocess(st, os.path.join(CONFIRM_OUT, "%s_station.log" % region))
            t20._subprocess(nw, os.path.join(CONFIRM_OUT, "%s_network.log" % region))
            box = t20.REGIONS[region]
            res = rank_tile(token, region, box, box, int(kv[region]["K"]), tuple(t20.PASSES[region]),
                            os.path.join(CONFIRM_OUT, region, "station", "d2"),
                            os.path.join(CONFIRM_OUT, region, "network"))
            res = json.loads(json.dumps(res, default=runner._json_default))
            shutil.rmtree(os.path.join(CONFIRM_OUT, region))           # stage outputs; the ranking is kept
            ev = evaluate({region: res}, refs, station_years=float(kv[region]["station_years"]))
            per[region] = ev
            cats += ev["catalogue"]
            seconds[region] = round(time.time() - t0, 1)
    pooled = census_v2(cats)
    verdict = confirm_verdict(per[CONFIRM_VERDICT_REGION]["census_v2"])
    lines = ["T021 list-contrast check before the global run (verdict on Boso, development evidence; Hikurangi and "
             "the pooled set described; data before 2019); gate HEAD %s, code %s; seconds %s"
             % (token.head, reg["code_commit"], seconds), "VERDICT: %s" % verdict, "pooled: " + _v2_line(pooled)]
    lines += ["%s: %s" % (r, _v2_line(per[r]["census_v2"])) for r in CONFIRM_REGIONS]
    summary = "\n".join(lines) + "\n"
    text = json.dumps({"gate": token.as_dict(), "code_commit": reg["code_commit"], "verdict": verdict,
                       "pooled": pooled, "regions": per, "seconds": seconds}, indent=1, default=runner._json_default)
    info = {"out": CONFIRM_OUT, "verdict": verdict,
            "results_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "summary_sha256": hashlib.sha256(summary.encode("utf-8")).hexdigest()}
    run_log.append("result", **info)                   # the result line precedes the result files
    lk.write_new(os.path.join(CONFIRM_OUT, "T021_confirm_results.json"), text)
    lk.write_new(os.path.join(CONFIRM_OUT, "T021_confirm_summary.txt"), summary)
    print(summary, end="", flush=True)
    return info


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def _f(x, nd=2):
    return "-" if x is None else ("%.*f" % (nd, x))


def _census_line(c):
    return "distinct %d, usable %d: U %d, E %s, U/E %s; causes %s; per shift observed/moved %s" % (
        c["distinct"], c["usable"], c["U"], _f(c["E"], 1), _f(c["U_over_E"]),
        ",".join("%s %d" % kv for kv in sorted(c["causes"].items())),
        " ".join("%s:%d/%d" % (y, b["observed"], b["moved"]) for y, b in c["by_shift"].items()))


def _v2_line(c):
    return ("distinct %d, high %d (no window %d, list saturating %d; tests %s); list precision %s against chance "
            "%s: excess %s (null sd %s), matched %d expected %s -> contrast %s; earthquake %d expected %s; "
            "unexplained by a testable dated label %d (%s per 1000 SY of %s; by any label %d; also without "
            "common_mode and seasonal %d; exposure sum(1 - p_any) %s); labels observed/chance/untestable %s; "
            "causes %s" % (
                c["distinct"], c["high"], c["no_window"], c["saturating"], c["list_tests"], _f(c["precision"], 3),
                _f(c["precision_chance"], 3), _f(c["precision_excess"], 3), _f(c["null_sd"], 3), c["matched"],
                _f(c["expected"], 1), "PRESENT" if c["contrast_present"] else "absent", c["earthquake_observed"],
                _f(c["earthquake_expected"], 1), c["U_high"], _f(c["U_per_1000_sy"]),
                _f(c["station_years"], 0), c["U_high_all_labels"], c["U_high_cm_season"],
                _f(c["unexplained_exposure"], 1), " ".join("%s %d/%.1f/%d" % (k, v["observed"], v["chance"], v["untestable"])
                         for k, v in c["labels"].items()), ",".join("%s %d" % kv for kv in sorted(c["causes_high"].items()))))


def summary_text(title, seconds, ev):
    L = ["%s; seconds %s" % (title, {k: round(v) for k, v in seconds.items()}),
         "season check per lag: %s" % "; ".join(
             "%s %s (S %s limit %s n %d)" % (lag, ("holds" if c["holds"] else "FAILS") if c["judged"] else
                                             "not testable", _f(c["statistic"], 3), _f(c["limit"], 3), c["n"])
             for lag, c in ev["season_check"].items()),
         "census lags %s; lag 30 %s" % (ev["census_lags"], "kept (described)" if ev["lag30_kept"] else "dropped"),
         "CENSUS v2 (high-support class): " + _v2_line(ev["census_v2"]),
         "  blind tiles only: " + _v2_line(ev["census_v2_blind"])]
    for st, v in (ev.get("noise") or {}).items():
        q, b = v["quiet"], v["blind"]
        L.append("  noise, density stratum %s: %s; quiet tiles %d, core SY %.0f (minimum %s), U_high %d of %d; blind "
                 "non-quiet tiles %d, core SY %.0f, U_high %d of %d against %s (without earthquake label: quiet %d, blind %d); descriptive p %s, Holm %s; tile rates quiet %s, "
                 "blind %s" % (st, v["reading"], q["tiles"], q["core_sy"], _f(v["min_quiet_core_sy"], 0), q["U_high"],
                               q["high"], b["tiles"], b["core_sy"], b["U_high"], b["high"], _f(v["blind_expected"], 1),
                               q["U_high_no_quake"], b["U_high_no_quake"],
                               _f(v["p_two_sided"], 4), _f(v["p_holm"], 4), q["tile_rates_q10_q50_q90"],
                               b["tile_rates_q10_q50_q90"]))
    qc = ev.get("quake_control")
    if qc is not None:
        L.append("earthquake positive control (blind tiles, M >= %g, >= %d stations in r(M), declustered): %d events, covered %d "
                 "against %s at random dates (null sd %s) -> %s" % (
                     CONTROL_MIN_MAG, CONTROL_MIN_STATIONS, qc["events"], qc["hits"], _f(qc["expected"], 1),
                     _f(qc["null_sd"], 2), "PASSES" if qc["passes"] else "fails"))
    ec = ev.get("equipment_control")
    if ec is not None:
        L.append("equipment negative control: %d steps (%d at class stations), covered %d against %s (null sd %s) -> %s"
                 % (ec["steps"], ec["steps_at_class_stations"], ec["hits"], _f(ec["expected"], 1), _f(ec["null_sd"], 2),
                    "passes" if ec["passes"] else "FAILS"))
    if qc is not None:
        L.append("  control recall by magnitude: %s" % "; ".join(
            "M %s: %d/%d (chance %s, 95%% %s)" % (k, v["hits"], v["events"], v["expected"], v["recall_95"])
            for k, v in qc["by_magnitude"].items()))
        L.append("  control recall by predicted horizontal displacement (mm, station of rank k = %d): %s" % (
            DISP_K, "; ".join("%s: %d/%d (chance %s, null sd %s, 95%% %s) %s" % (
                k, v["hits"], v["events"], v["expected"], v["null_sd"], v["recall_95"],
                "above chance" if v["above_chance"] else "not above chance")
                for k, v in (qc.get("by_displacement") or {}).items())))
        if qc.get("reading"):
            L.append("  control reading (registered): %s; %s" % (qc["reading"]["verdict"],
                                                                  qc["reading"]["consequence"]))
        L.append("  dependent control events left out (foreshocks/aftershocks): %d %s, of them covered %d" % (
            qc.get("dependent_removed", 0), qc.get("dependent_by_relation", {}), qc.get("dependent_hits", 0)))
    ow = ev.get("ownership")
    if ow is not None:
        L.append("ownership: distinct episodes with members from more than one tile %d (high-support %d); owner "
                 "not a running tile %s (high-support %s; in no per-tile census)" % (
                     ow["distinct_multi_tile"], ow["high_multi_tile"], ow["distinct_owner_not_running"],
                     ow["high_owner_not_running"]))
    if "confirmation" in ev:
        L.append("confirmation (section 19.1): %s" % ev["confirmation"])
    L.append("lists: %s" % "; ".join("%s %d entries %s coverage %.2f %s" % (k, v["entries"], v.get("period"), v["coverage"],
                                                                         "testable" if v["testable"] else "UNTESTABLE")
                                      for k, v in sorted((ev.get("list_coverage") or {}).items())))
    L.append("moved-span census (described; edge_gap chance): " + _census_line(ev["moved_span_census"]))
    L.append("label rates (all episodes / census episodes / same at moved spans / on listed events):")
    for name, v in ev["label_rates"].items():
        L.append("  %-15s %s / %s / %s / %s (n listed %d)" % (
            name, _f(v["observed_all"], 3), _f(v["observed"], 3), _f(v["shifted"], 3),
            _f(v["on_listed_events"], 3), v["listed_events"]))
    cov = collections.Counter()
    for t in ev["tiles"].values():
        for lag, c in t["covered"].items():
            cov[(lag, c["covered"])] += 1
    L.append("tiles covered per lag: %s" % " ".join("%s:%d/%d" % (lag, cov[(str(lag), True)],
                                                                  cov[(str(lag), True)] + cov[(str(lag), False)])
                                                     for lag in LAGS))
    L.append("top 10 high-support unexplained (descriptive; not candidates):")
    for d in [d for d in ev["catalogue"] if high_support(d) and d.get("cause_v2") == "unexplained"][:10]:
        L.append("  %s..%s %7.2f %8.2f sites %d streams %d lags %s peak/u %.2f owner %s" % (
            t2.mjd_to_date(int(d["first"])), t2.mjd_to_date(int(d["last"])), d["centroid"][0], d["centroid"][1],
            len(d["lat"]), d["n_streams"], d["lags"], d["peak_over_u"], d["owner"]))
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# smoke (tuning region, data before 2018-01-01) and estimate
# ---------------------------------------------------------------------------

SMOKE_STATION_ROOT = os.path.join("D:" + os.sep, "Faultline", "runs", "T018_tier2")
SMOKE_NETWORK_ROOT = os.path.join("D:" + os.sep, "Faultline", "runs", "T019_rev1", "P")
SMOKE_CONTROLS = ("central_us_control",)          # T020 quiet control (data before 2019); no list, no confirmation use


def smoke_paths(region):
    """(station d2, network, K, station-years, passes, box, date limit) of a tuning region (data before 2018,
    T018 station stage and T019 P network stage) or a quiet T020 control (data before 2019, T020 outputs)."""
    if region in t2.REGIONS:
        with open(runner.K_FILE, encoding="utf-8") as f:
            kv = json.load(f)["regions"][region]
        return (os.path.join(SMOKE_STATION_ROOT, region, "station", "d2"),
                os.path.join(SMOKE_NETWORK_ROOT, region, "network"), int(kv["K"]),
                float(kv["station_years"]), tuple(runner.PASSES[region]), t2.REGIONS[region],
                date_to_mjd(dt.date(2018, 1, 1)))
    if region in SMOKE_CONTROLS:
        with open(t20.K_FILE, encoding="utf-8") as f:
            kv = json.load(f)["regions"][region]
        return (os.path.join(t20.OUT, region, "station", "d2"), os.path.join(t20.OUT, region, "network"),
                int(kv["K"]), float(kv["station_years"]), tuple(t20.PASSES[region]), t20.REGIONS[region],
                lock.LOCK_MJD)
    raise lk.GateError("smoke runs only on a tuning region (%s) or a quiet control (%s)"
                       % (", ".join(t2.REGIONS), ", ".join(SMOKE_CONTROLS)))


def cmd_smoke(a):
    region = a.region
    station_d2, network, k, sy, passes, box, limit = smoke_paths(region)
    station_d2, network = a.station_d2 or station_d2, a.network or network
    cm = lock_cutoff() if limit == lock.LOCK_MJD else contextlib.nullcontext()
    with cm:
        if t2.CUTOFF_MJD != limit:
            raise lk.GateError("the tier-2 date limit is not the region's limit")
        if not a.from_result:
            for lag in LAGS:
                g = np.load(os.path.join(station_d2, "lag%d" % lag, "grid.npy"))
                if len(g) and int(g[-1]) >= limit:
                    raise lk.GateError("smoke: grid reaches the region's date limit")
        out = a.out or os.path.join(SMOKE_ROOT, "%s_%s" % (region, time.strftime("%Y%m%d_%H%M%S")))
        if os.path.exists(out):
            raise lk.GateError("%s exists" % out)
        os.makedirs(out)
        t0 = time.time()
        if a.from_result:
            with open(a.from_result, encoding="utf-8") as f:
                res = json.load(f)["tile_result"]
            if res["tile"] != region:
                raise lk.GateError("the stored ranking is of another region")
            if any(g["last"] is not None and g["last"] >= limit for g in res["grid"].values()):
                raise lk.GateError("smoke: the stored grid reaches the region's date limit")
        else:
            token = lk.GateToken("smoke-%s" % region, {}, {})   # tuning or control data only; not a registered run
            res = json.loads(json.dumps(rank_tile(token, region, box, box, k, passes, station_d2, network),
                                        default=runner._json_default))
        t1 = time.time()
        refs = Refs.load(limit)
        t2_ = time.time()
        ev = evaluate({region: res}, refs, station_years=sy)
        t3 = time.time()
    seconds = {"rank": t1 - t0, "references": t2_ - t1, "evaluate": t3 - t2_}
    summary = summary_text("T021 SMOKE on %s (K %d, SY %.0f), data before %s, station %s, network %s%s" % (
        region, k, sy, t2.mjd_to_date(limit), station_d2, network,
        ", ranking from %s" % a.from_result if a.from_result else ""), seconds, ev)
    lk.write_new(os.path.join(out, "smoke_summary.txt"), summary)
    lk.write_new(os.path.join(out, "smoke_evaluation.json"),
                 json.dumps({"region": region, "K": k, "station_years": sy, "seconds": seconds, "evaluation": ev,
                             "streams": res["streams"]}, indent=1, default=runner._json_default))
    if not a.from_result:
        lk.write_new(os.path.join(out, "tile_result.json"), json.dumps({"tile_result": res}))
    print(summary, end="", flush=True)


RATES = {"station_per_s": (7.0, 15.0), "network_s_per_station": (0.05, 0.07), "rank_s": (36.0, 178.0),
         "station_mb_per_station": 0.55, "network_mb_per_station": 1.37}   # measured on T020 (progress log, du)


def estimate(tab, rates=RATES):
    run = [r for r in tab.values() if r["run"]]
    n = sum(r["input_stations"] for r in run)
    big = max(r["input_stations"] for r in run) if run else 0
    st = (n / rates["station_per_s"][1], n / rates["station_per_s"][0])
    nw = (n * rates["network_s_per_station"][0], n * rates["network_s_per_station"][1])
    hours = ((st[0] + nw[0]) / 3600.0, (st[1] + nw[1]) / 3600.0)
    peak = big * (rates["station_mb_per_station"] * 2 + rates["network_mb_per_station"]) / 1000.0
    return {"tiles_run": len(run), "input_stations": n, "largest_tile_inputs": big,
            "hours_station": [round(x / 3600, 1) for x in st], "hours_network": [round(x / 3600, 1) for x in nw],
            "hours_rank_not_overlapped": [round(len(run) * x / 3600, 1) for x in rates["rank_s"]],
            "hours_total_overlapped": [round(x, 1) for x in hours], "peak_disk_gb": round(peak, 1),
            "written_gb": round(n * (rates["station_mb_per_station"] + rates["network_mb_per_station"]) / 1000.0)}


def cmd_estimate(a):
    with open(TILE_FILE, encoding="utf-8") as f:
        tab = json.load(f)["tiles"]
    print(json.dumps(estimate(tab), indent=1))
    print("free on D: %.1f GB" % (shutil.disk_usage("D:\\").free / 1e9))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tiles")
    p.add_argument("--quality", default=runner.QUALITY)
    p = sub.add_parser("inputs")
    p.add_argument("--path", default=PREREG_INPUTS)
    p = sub.add_parser("run")
    cache.add_options(p)
    p.add_argument("--resume", action="store_true")
    sub.add_parser("confirm")
    p = sub.add_parser("smoke")
    p.add_argument("--region", default="cascadia")
    p.add_argument("--station-d2")
    p.add_argument("--network")
    p.add_argument("--out")
    p.add_argument("--from-result", help="tile_result.json of an earlier smoke of the same region")
    sub.add_parser("estimate")
    a = ap.parse_args(argv)
    return {"tiles": cmd_tiles, "inputs": cmd_inputs, "run": cmd_run, "smoke": cmd_smoke,
            "estimate": cmd_estimate, "confirm": cmd_confirm}[a.cmd](a)


if __name__ == "__main__":
    main()
