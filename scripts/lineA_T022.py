#!/usr/bin/env python
"""T022: detection limit of the frozen detector P in station units (d3 over sites).

Pre-registration: prereg/T022_station_limit.md. The test reuses the stage-B machinery of T021
(`scripts/lineA_stageB.py`, imported, never changed): sources, placement, overlay, station-stage reuse,
network stage, ranking, scoring and the logistic fit. What is new here:

  amplitude   d3 = the third-largest static horizontal displacement over sites (co-located stations merged,
              2 km) that lie in the touched set and have data on at least half of the days of
              [t0 - 30, t1 + 30]; each draw is scaled so that d3 equals its rung; a draw whose scaled source
              peak exceeds 20 times the rung, or with fewer than 3 such sites, is redrawn (50 draws at most)
  sets        touched, near and core sets stay relative to the unit source peak (`norm_m`), as in T021; the
              scale is carried by `amplitude_mm` = rung x peak / d3 (the scaled source peak), so
              `injection_signal` writes exactly d3 = rung
  design      12 cells (durations 3/7/14/30 d x thrust, strike-slip, Mogi), footprint (d + m + j) mod 3,
              rungs rotated per ladder third (S1, S2) or half (S3, S4), 4 zero injections per tile
  order       baselines of all tiles; per tile a schedule (draws, cap, occupancy pre-screen against the
              tile's own baseline); a plan (run-time estimate and the pre-run drop rule); injected runs tile
              by tile; scores only after all injected runs (or the hard stop); fits per stratum
  checks      signal presence per run (written series, station-stage statistic, a zero-only run that must
              reproduce the baseline bit for bit); technical failures; value disturbance v (diagnostic)

Data: only daily series before 2019-01-01, read through the lock loader; the station table is loaded inside
`lg.lock_cutoff()`. Inputs besides the series: the T021 tile table, the T021 stage-B design and the T021
stage-A results file.

Subcommands
  classes    tile classes of the 352 run tiles and the drawable set (metadata and T021 results only)
  design     write experiments/T022/design.json (metadata only: tiles, cells, rungs, controls)
  estimate   run time and disk from the design (first draws) or from the schedules
  baseline   overlay, station stage, network stage and ranking of a tile (and the member values for v)
  schedule   draws, d3 scaling, cap, occupancy pre-screen and packing of a tile (after its baseline)
  plan       run-time estimate on the schedules and the pre-run drop rule (after all schedules)
  inject     the injected runs of a tile, with the signal-presence and technical checks
  score      recovery per injection, v, retention (after all injected runs)
  fit        per-stratum fits, labels, statements, controls, cross-talk gate
  inputs     write the T022 inputs file (registration only)
"""
import argparse
import collections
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
from faultline import lineb_look as lk  # noqa: E402
from faultline import lock  # noqa: E402
from faultline import network_stage as ns  # noqa: E402
from faultline import tier2 as t2  # noqa: E402
import lineA_global as lg  # noqa: E402
import lineA_cache as cache  # noqa: E402
import lineA_stageB as sb  # noqa: E402   (T021 stage B; read only)
import lineA_T020 as t20  # noqa: E402
import lineA_tier2 as runner  # noqa: E402

# ---------------------------------------------------------------------------
# settings (pre-registration T022)
# ---------------------------------------------------------------------------

PREREG_MD = "prereg/T022_station_amplitude_limits.md"
PREREG_INPUTS = "prereg/T022_inputs.json"
EXPERIMENT = os.path.join(REPO, "experiments", "T022")
DESIGN_FILE = os.path.join(EXPERIMENT, "design.json")
DRIVER = os.path.join(EXPERIMENT, "run_all.py")
RESULTS_T021 = os.path.join(lg.OUT, "T021_results.json")
RUN_ROOT = os.path.join("D:" + os.sep, "Faultline", "runs", "T022")
TMP_ROOT = os.path.join("D:" + os.sep, "Faultline", "tmp", "T022_smoke")
ESTIMATE_CACHE = os.path.join("D:" + os.sep, "Faultline", "tmp", "T022_estimate")

SEED_T022 = 22022
LADDER_MM = (1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 20.0, 32.0, 64.0)
THIRDS = ((1.0, 2.0, 3.0, 4.0), (5.0, 6.5, 8.0, 10.0), (13.0, 20.0, 32.0, 64.0))
HALVES = ((1.0, 2.0, 3.0, 4.0, 5.0, 6.5), (8.0, 10.0, 13.0, 20.0, 32.0, 64.0))
THIRD_NAMES = ("low", "mid", "high")
DURATIONS_D = (3, 7, 14, 30)
GEOMETRIES = ("thrust", "strike_slip", "mogi")
FOOTPRINTS = sb.FOOTPRINTS                         # small, medium, large (T021 sizes)
READING_GEOMETRIES = ("thrust", "strike_slip")     # Mogi is fitted apart and enters no statement
ZERO_PER_TILE = 4
STRATA = ("S1", "S2", "S3", "S4")
TILES_PER_STRATUM = {"S1": 8, "S2": 8, "S3": 6, "S4": 6}
SPARSE_COUNTED = 50                                # S1: fewer stations counted, K = 10
MIN_LABEL_TILES = 6
DEV_REGIONS = ("cascadia", "swjapan", "hawaii", "ceurope", "boso")
CENSUS_LAGS = tuple(lg.LAGS)

CAP_RATIO = 20.0          # scaled source peak at most this times the rung (d3 at least 5 % of the peak)
MAX_DRAWS = 50            # draws per injection, shared by the cap and the occupancy pre-screen
MIN_SITES = 3             # touched sites with data needed for d3
DATA_SHARE = 0.5          # a site has data with daily solutions on at least this share of the window
DATA_PAD_D = 30           # window [t0 - pad, t1 + pad]
SITE_KM = ns.SITE_RADIUS_KM
COUNT_MM = (1.0, 2.0, 5.0)

V_REL = 0.01              # value disturbance: peak value changed by more than 1 %, or gone
V_EXCLUDE = 0.05          # secondary fit without runs above this v
CROSSTALK_MAX = 0.10      # pooled upper 90 % limit of zero injections in the class
CP_LEVEL = 0.90
SOLVE_MM = (0.25, 256.0)
CENSOR_MM = (1.0, 64.0)
BOOT = 1000
TILE_BOOT = sb.TILE_BOOT
HARD_STOP_H = 30.0
PRE_RUN_LIMIT_H = 30.0   # pre-run rule: the model estimate with RUN_MARGIN is compared with this limit
SCORE_S = (14.0, 64.0)    # seconds per scoring job (T021 stage B)
# Run-time model fitted (non-negative least squares) on the 605 measured injected runs and 17 baselines of
# T021 stage B (seconds; median relative error of a run 16 %, stage-B total 15.2 h reproduced). The T021 rate
# table (`sb.RATES`) overestimates large tiles about fourfold (rank and network times scale with the stations
# counted, not with the input stations) and is reported beside it.
RUN_MODEL = {"intercept_s": 2.41, "per_1000_inputs_s": 13.19, "per_100_counted_s": 19.93, "per_100_touched_s": 11.10}
BASELINE_MODEL = {"per_1000_inputs_s": 23.0, "per_100_counted_s": 35.6}
RUN_MARGIN = 0.15
FIT_H = 0.1
REFERENCE = {"duration": 7, "footprint": "medium", "geometry": "thrust"}
LABEL_RULES = {"mm": (5.0, 10.0), "cm": (20.0, 40.0), "not_seen_L": 20.0, "useful_L": 5.0}
CODE_FILES = ("scripts/lineA_T022.py", "scripts/lineA_stageB.py", "experiments/T022/run_all.py")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sb.write_json(path, obj)


def _clean(inj):
    return {k: v for k, v in inj.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# station table (inside the lock limit)
# ---------------------------------------------------------------------------

def load_stations(quality=None):
    """The station table with spans up to the lock (2019-01-01): `read_station_spans` caps at the module
    limit, which is 2018-01-01 outside `lg.lock_cutoff()`."""
    with lg.lock_cutoff():
        if t2.CUTOFF_MJD != lock.LOCK_MJD:
            raise lk.GateError("the limit in force is not the lock")
        st = sb.Stations.load(quality)
    if len(st.end) and int(st.end.max()) > lock.LOCK_MJD:
        raise lk.GateError("a station span ends after the lock")
    return st


# ---------------------------------------------------------------------------
# tile classes and draw
# ---------------------------------------------------------------------------

def stratum(row):
    k = int(row["K"])
    if k > 40:
        return "S4"
    if k > 10:
        return "S3"
    return "S1" if row["stations_counted"] < SPARSE_COUNTED else "S2"


def is_development(row):
    return bool(set(row.get("not_blind") or ()) & set(DEV_REGIONS))


def covered_lags(ev_tile, lags=CENSUS_LAGS):
    return [int(lag) for lag in lags if ev_tile["covered"][str(lag)]["covered"]]


def tile_classes(tab, evaluation, st, stage_b_tiles):
    """{tid: {class, stratum, covered_lags, centres, development, fresh}} of the run tiles.
    Classes: blind (covered at no census lag), not_measurable (fewer than MIN_CENTRES centres),
    development (measurable, extended box overlaps a development region), population (the rest)."""
    out = {}
    for tid, row in sorted(tab.items()):
        if not row.get("run"):
            continue
        cov = covered_lags(evaluation[tid])
        n = len(sb.centre_candidates(st, row["core"]))
        dev = is_development(row)
        if not cov:
            cls = "blind"
        elif n < sb.MIN_CENTRES:
            cls = "not_measurable"
        elif dev:
            cls = "development"
        else:
            cls = "population"
        out[tid] = {"class": cls, "stratum": stratum(row), "covered_lags": cov, "centres": int(n),
                    "development": dev, "fresh": tid not in stage_b_tiles,
                    "drawable": cls == "population" and tid not in stage_b_tiles}
    return out


def class_table(classes):
    t = collections.Counter()
    for c in classes.values():
        t[(c["class"], c["stratum"])] += 1
        if c["drawable"]:
            t[("drawable", c["stratum"])] += 1
    rows = {}
    for cls in ("blind", "not_measurable", "development", "population", "drawable"):
        rows[cls] = {s: t[(cls, s)] for s in STRATA}
        rows[cls]["all"] = sum(rows[cls][s] for s in STRATA)
    rows["run_tiles"] = len(classes)
    return rows


def draw_tiles(classes, seed=SEED_T022, per=None):
    """{stratum: [tid, ...]} in draw order (hash order of the drawable tiles, first `per[stratum]`)."""
    per = per or TILES_PER_STRATUM
    out = {}
    for s in STRATA:
        pool = sorted((t for t, c in classes.items() if c["drawable"] and c["stratum"] == s),
                      key=lambda t: sb._hash_key(seed, "tile", t))
        out[s] = pool[:per[s]]
    return out


def interleave(drawn):
    order, i = [], 0
    while any(i < len(drawn[s]) for s in STRATA):
        order += [drawn[s][i] for s in STRATA if i < len(drawn[s])]
        i += 1
    return order


def control_tiles(drawn):
    out = [drawn[s][0] for s in STRATA if drawn[s]]
    out += [drawn[s][1] for s in ("S1", "S2") if len(drawn[s]) > 1]
    return out


# ---------------------------------------------------------------------------
# design cells and rotation (metadata only)
# ---------------------------------------------------------------------------

def third_of(rung):
    for q, part in enumerate(THIRDS):
        if rung in part:
            return q
    return None


def cell_list(j):
    """The 12 cells of tile j (position in its stratum's draw order): (index, duration, geometry, footprint)."""
    out = []
    for d, dur in enumerate(DURATIONS_D):
        for m, geo in enumerate(GEOMETRIES):
            out.append({"index": 3 * d + m, "duration": dur, "geometry": geo,
                        "footprint": FOOTPRINTS[(d + m + j) % 3]})
    return out


def rungs_for(cell_index, j, stratum_name):
    """The rungs of a cell on tile j: one per third (S1, S2; period 4) or per half (S3, S4; period 6)."""
    if stratum_name in ("S1", "S2"):
        return [part[(cell_index + j) % len(part)] for part in THIRDS]
    return [part[(cell_index + j) % len(part)] for part in HALVES]


def tile_injections(tid, j, stratum_name):
    """The nonzero and zero injections of a tile (metadata: cell, rung; placement comes later)."""
    cells = cell_list(j)
    out = []
    for c in cells:
        for r in rungs_for(c["index"], j, stratum_name):
            out.append({"id": "t22_%s_c%02d_%s" % (tid, c["index"], ("%g" % r).replace(".", "p")),
                        "tile": tid, "job": "main", "role": "main",
                        "cell": {"duration": c["duration"], "geometry": c["geometry"], "footprint": c["footprint"]},
                        "cell_index": c["index"], "d3_mm": float(r), "third": THIRD_NAMES[third_of(r)]})
    for k in range(ZERO_PER_TILE):
        c = cells[(5 * k + j) % len(cells)]
        out.append({"id": "t22_%s_z%d" % (tid, k), "tile": tid, "job": "main", "role": "zero",
                    "cell": {"duration": c["duration"], "geometry": c["geometry"], "footprint": c["footprint"]},
                    "cell_index": c["index"], "d3_mm": 0.0, "third": "high"})
    return out


def design_settings(seed=SEED_T022):
    return {"seed": seed, "ladder_mm": list(LADDER_MM), "thirds": [list(x) for x in THIRDS],
            "halves": [list(x) for x in HALVES], "durations_d": list(DURATIONS_D), "geometries": list(GEOMETRIES),
            "footprints": list(FOOTPRINTS), "footprint_rule": "(d + m + j) mod 3",
            "rung_rule": "S1, S2: one rung per third, (cell + j) mod 4; S3, S4: one per half, (cell + j) mod 6",
            "zero_per_tile": ZERO_PER_TILE, "zero_cells": "(5k + j) mod 12", "tiles_per_stratum": TILES_PER_STRATUM,
            "strata": {"S1": "K = 10, fewer than %d stations counted" % SPARSE_COUNTED,
                       "S2": "K = 10, %d or more stations counted" % SPARSE_COUNTED, "S3": "K 11 to 40",
                       "S4": "K above 40"},
            "development_regions": list(DEV_REGIONS), "census_lags": list(CENSUS_LAGS),
            "min_centres": sb.MIN_CENTRES, "cap_ratio": CAP_RATIO, "max_draws": MAX_DRAWS, "min_sites": MIN_SITES,
            "data_share": DATA_SHARE, "data_pad_d": DATA_PAD_D, "site_km": SITE_KM,
            "sets": {"trunc_rel": sb.TRUNC_REL, "near_rel": sb.NEAR_REL, "core_rel": sb.CORE_REL,
                     "compute_km": sb.COMPUTE_KM, "relative_to": "unit-source peak (norm_m)"},
            "placement": {"edge_km": sb.PLACE_EDGE_KM, "offset_km": sb.PLACE_OFFSET_KM,
                          "onset_min_record_d": sb.ONSET_MIN_RECORD_D, "onset_end_margin_d": sb.ONSET_END_MARGIN_D,
                          "season": "not designed (recorded)"},
            "sparse": {"k_share": sb.K_SHARE, "n_run": [sb.N_RUN_MIN, sb.N_RUN_MAX], "sep_days": sb.SEP_DAYS},
            "packing": "by ladder third; zero injections with the high third, one large companion first",
            "solo": "S1, S2: the first mid-third thrust or strike-slip injection placed, run alone",
            "zero_check": "one run per tile with a copy of the first zero injection placed, alone",
            "hard_stop_h": HARD_STOP_H, "pre_run_limit_h": PRE_RUN_LIMIT_H,
            "pre_run_rule": {"compared": "model estimate times (1 + margin)", "limit_h": PRE_RUN_LIMIT_H,
                             "margin": RUN_MARGIN, "run_model_s": RUN_MODEL, "baseline_model_s": BASELINE_MODEL,
                             "baselines_per_tile": 2, "measured_baselines_replace_model_at_plan": True,
                             "drop_order": ["Mogi in S4", "Mogi in S3", "S4", "S3"]},
            "v_rel": V_REL, "v_exclude": V_EXCLUDE, "crosstalk_max": CROSSTALK_MAX, "boot": BOOT,
            "ridge": sb.RIDGE, "solve_mm": list(SOLVE_MM), "censor_mm": list(CENSOR_MM), "reference": REFERENCE,
            "label_rules": LABEL_RULES, "min_label_tiles": MIN_LABEL_TILES}


def build_design(tab, evaluation, st, stage_b_tiles, seed=SEED_T022, cutoff=lock.LOCK_MJD):
    """The registered design: tile classes, the drawn tiles, cells and rungs, and the contamination
    controls (metadata only; placement of the main injections follows each tile's baseline)."""
    classes = tile_classes(tab, evaluation, st, stage_b_tiles)
    drawn = draw_tiles(classes, seed)
    order = interleave(drawn)
    ctl = control_tiles(drawn)
    tiles, injections, controls = {}, {}, {}
    for s in STRATA:
        for j, tid in enumerate(drawn[s]):
            row = tab[tid]
            tiles[tid] = {"stratum": s, "j": j, "K": row["K"], "input_stations": row["input_stations"],
                          "stations_counted": row["stations_counted"], "core": row["core"], "ext": row["ext"],
                          "passes": row["passes"], "covered_lags": classes[tid]["covered_lags"],
                          "centres": classes[tid]["centres"], "n_per_run": sb.n_per_run(row["K"]),
                          "control": tid in ctl, "order": order.index(tid)}
            injections[tid] = tile_injections(tid, j, s)
            if tid in ctl:
                controls[tid] = [_clean(i) for i in sb.control_injections(tid, row, st, cutoff, seed=seed)]
    return {"test": "T022", "settings": design_settings(seed), "classes": class_table(classes),
            "tile_classes": classes, "drawn": drawn, "tile_order": order, "control_tiles": ctl, "tiles": tiles,
            "injections": injections, "controls": controls}


def load_design(path=None):
    return _load(path or DESIGN_FILE)


# ---------------------------------------------------------------------------
# sites, d3 and the draws
# ---------------------------------------------------------------------------

class TileStations:
    """The tile's input stations: metadata spans and positions, sites, and lazily the days with data."""

    def __init__(self, st, positions, end_mjd, daily_dir=lock.DEFAULT_DAILY_DIR, days=None):
        names = sorted(positions)
        idx = np.array([st.index[n] for n in names], dtype=int)
        sub = st.subset(idx)
        sub.lat = np.array([positions[n][0] for n in names])
        sub.lon = np.array([positions[n][1] for n in names])
        self.st = sub
        self.sites = ns.Sites(sub.lat, sub.lon, SITE_KM)
        self.site_of = self.sites.site_of_station
        self.end_mjd, self.daily_dir = int(end_mjd), daily_dir
        self._days = {} if days is None else dict(days)

    def days(self, name):
        if name not in self._days:
            arrays, _ = lock.load_station_prelock(name, end=self.end_mjd, daily_dir=self.daily_dir)
            self._days[name] = np.asarray(arrays["mjd"], dtype=np.int64)
        return self._days[name]

    def site_has_data(self, members, lo, hi):
        """True if the union of the stations' days covers at least DATA_SHARE of [lo, hi]."""
        parts = []
        for i in members:
            d = self.days(str(self.st.names[i]))
            parts.append(d[(d >= lo) & (d <= hi)])
        return len(np.unique(np.concatenate(parts))) >= DATA_SHARE * (hi - lo + 1)


def unit_displacement(inj, lat, lon):
    """(n, 3) static displacement (m) of the injection's unit-slip source at the end of its ramp."""
    return sb.unit_static([c["source"] for c in inj["components"]], lat, lon)


def site_values(ts, inj, touched_idx):
    """Per touched site with data: (site, station indices, horizontal and 3-D displacement of the unit source,
    the median over the site's touched stations)."""
    lo, hi = int(inj["t0"]) - DATA_PAD_D, int(inj["t1"]) + DATA_PAD_D
    touched_idx = np.asarray(touched_idx, dtype=int)
    if not len(touched_idx):
        return [], np.zeros((0, 3))
    u = unit_displacement(inj, ts.st.lat[touched_idx], ts.st.lon[touched_idx])
    by = collections.defaultdict(list)
    for k, i in enumerate(touched_idx):
        by[int(ts.site_of[i])].append(k)
    out = []
    for site, ks in sorted(by.items()):
        members = [int(touched_idx[k]) for k in ks]
        if not ts.site_has_data(members, lo, hi):
            continue
        h = float(np.median(np.hypot(u[ks, 0], u[ks, 1])))
        d = float(np.median(np.linalg.norm(u[ks], axis=1)))
        out.append((site, members, h, d))
    return out, u


def kth(values, k):
    v = sorted(values, reverse=True)
    return v[k - 1] if len(v) >= k else 0.0


def draw_candidate(rng, ts, cand, cell, cutoff):
    """One placement draw (centre, onset, strike, rake sign) as an unscaled injection, or None."""
    p = sb.place(rng, ts.st, cand, cell["duration"], None, cutoff)
    if p is None:
        return None
    i, t0, lat, lon = p
    strike = float(rng.uniform(0.0, 360.0))
    sign = 1 if rng.uniform() < 0.5 else -1
    comps = [{"source": s, "time": {"shape": "ramp", "duration": float(cell["duration"])}, "delay_d": 0.0}
             for s in sb.source_specs(cell["geometry"], cell["footprint"], lat, lon, strike, sign)]
    return {"kind": "source", "components": comps, "t0": int(t0), "t1": float(t0) + float(cell["duration"]),
            "centre_station": str(ts.st.names[i]), "lat": lat, "lon": lon, "strike": strike,
            "rake_sign": sign if cell["geometry"] == "strike_slip" else None}


def evaluate_draw(ts, cand_inj, rung):
    """Sets, sites and d-values of a draw; scale so that d3 over sites = rung. Returns (inj, reason) with
    reason None when the draw passes the site rule and the cap."""
    inj = dict(cand_inj)
    inj["norm_m"] = sb.static_peak([c["source"] for c in inj["components"]])
    touched, near, core = sb.footprint_sets(inj, ts.st.names, ts.st.lat, ts.st.lon)
    inj["n_touched"], inj["n_near"], inj["_near"] = len(touched), len(near), set(near)
    inj["core"] = [[n, round(float(ts.st.lat[ts.st.index[n]]), 5), round(float(ts.st.lon[ts.st.index[n]]), 5)]
                   for n in core]
    tidx = [ts.st.index[n] for n in touched]
    sites, u = site_values(ts, inj, tidx)
    inj["n_sites_data"] = len(sites)
    if len(sites) < MIN_SITES:
        return inj, "sites"
    h = [s[2] for s in sites]
    d3_unit = kth(h, 3)
    if d3_unit <= 0:
        return inj, "sites"
    ratio = inj["norm_m"] / d3_unit
    inj["peak_over_d3"] = ratio
    if ratio > CAP_RATIO:
        return inj, "cap"
    scale = (rung / d3_unit) if rung > 0 else 0.0                 # mm per metre of unit-source displacement
    inj["amplitude_mm"] = scale * inj["norm_m"]                     # scaled source peak, mm (signal scale)
    inj["d3_unit_m"] = d3_unit
    hs = np.array(sorted(h, reverse=True))
    stations_h = np.hypot(u[:, 0], u[:, 1])
    has = set(i for s in sites for i in s[1])
    st_h = sorted((float(stations_h[k]) for k, i in enumerate(tidx) if i in has), reverse=True)
    unit = {"d1": kth(h, 1), "d2": kth(h, 2), "d3": d3_unit, "d8": kth(h, 8),
            "d3_stations": kth(st_h, 3), "d3_3d": kth([s[3] for s in sites], 3)}
    inj["d_unit_m"] = unit
    inj["d_mm"] = {k: v * (rung / d3_unit) for k, v in unit.items()} if rung > 0 else {k: 0.0 for k in unit}
    inj["sites_ge_mm"] = {("%g" % a): int(np.sum(hs * (rung / d3_unit) >= a)) for a in COUNT_MM} if rung > 0 else {}
    top = sorted(sites, key=lambda s: -s[2])[:3]
    inj["top_sites"] = [[str(ts.st.names[i]) for i in s[1]] for s in top]
    return inj, None


def occupied(inj, base_eligible):
    return any(sb.hits(b, inj) for b in base_eligible)


def place_injection(spec, ts, cand, base_eligible, cutoff, seed=SEED_T022, max_draws=MAX_DRAWS):
    """Draw until a placement passes the site rule, the cap and the occupancy pre-screen (MAX_DRAWS shared).
    An injection occupied at every passing draw is placed at its first passing draw (occupied, kept out of
    the fits); one without any passing draw is dropped."""
    rng = sb._rng(seed, "draw", spec["id"])
    rejected = collections.Counter()
    first_ok = None
    for k in range(max_draws):
        c = draw_candidate(rng, ts, cand, spec["cell"], cutoff)
        if c is None:
            rejected["placement"] += 1
            break
        inj, why = evaluate_draw(ts, c, spec["d3_mm"])
        if why:
            rejected[why] += 1
            continue
        occ = occupied(inj, base_eligible)
        if first_ok is None:
            first_ok = (k, inj, occ)
        if occ:
            rejected["occupied"] += 1
            continue
        return _finish(spec, inj, k, rejected, False)
    if first_ok is not None:
        k, inj, occ = first_ok
        return _finish(spec, inj, k, rejected, True)
    return {"id": spec["id"], "dropped": True, "rejected": dict(rejected), "cell": spec["cell"],
            "d3_mm": spec["d3_mm"], "role": spec["role"]}


def _finish(spec, inj, k, rejected, occ):
    out = dict(spec)
    out.update(inj)
    out["draw"] = k
    out["rejected"] = dict(rejected)
    out["occupied_at_placement"] = bool(occ)
    out["season"] = "summer" if summer(out) else "winter"
    out["dropped"] = False
    return out


def summer(inj):
    """Onset month in the summer half-year of the source latitude (as T021's season)."""
    return int(sb.months_of(np.array([int(inj["t0"])]))[0]) in sb.season_months("summer", float(inj["lat"]))


# ---------------------------------------------------------------------------
# packing, solo and zero-check runs
# ---------------------------------------------------------------------------

def pack_tile(tid, placed, k, seed=SEED_T022):
    """Runs of a tile: by ladder third, zero injections with the high third (each first given one large
    companion), the sparse rule of T021; then the solo run (S1, S2 by caller) and the zero-check run."""
    n_max = sb.n_per_run(k)
    runs = []
    for q, name in enumerate(THIRD_NAMES):
        group = [i for i in placed if i["third"] == name]
        if not group:
            continue
        packed = sb.pack(group, n_max, seed, key="main%s%s" % (tid, name), anchor_mm=1e-12)
        for r in packed:
            bad = sb.check_sparse(r, n_max)
            if bad:
                raise AssertionError(bad)
            companion = {}
            for inj in r:
                others = [o["d3_mm"] for o in r if o["id"] != inj["id"]]
                companion[inj["id"]] = max(others) if others else None
            runs.append({"run_id": "main_%s_%s_%03d" % (tid, name, len([x for x in runs if x["third"] == name])),
                         "job": "main", "tile": tid, "third": name,
                         "injections": [dict(_clean(i), companion_max_d3_mm=companion[i["id"]]) for i in r]})
    return runs


def solo_run(tid, placed):
    for i in placed:
        if i["role"] == "main" and i["third"] == "mid" and i["cell"]["geometry"] in READING_GEOMETRIES:
            inj = dict(_clean(i), id=i["id"] + "_solo", role="solo", solo_of=i["id"], companion_max_d3_mm=None)
            return {"run_id": "solo_%s" % tid, "job": "solo", "tile": tid, "third": "mid", "injections": [inj]}
    return None


def zero_check_run(tid, placed):
    for i in placed:
        if i["role"] == "zero":
            inj = dict(_clean(i), id=i["id"] + "_check", role="zero_check", companion_max_d3_mm=None)
            return {"run_id": "zcheck_%s" % tid, "job": "zcheck", "tile": tid, "third": "high", "injections": [inj]}
    return None


def control_runs(tid, controls, k, seed=SEED_T022):
    injs = []
    for c in controls:
        inj = dict(c)
        inj["_near"] = {"*"} if c["kind"] == "translation" else set(c.get("_near_list") or
                                                                   (c["vectors"] if c["kind"] == "steps" else []))
        injs.append(inj)
    runs = sb.make_runs("control", tid, injs, k, seed)
    for r in runs:
        r["third"] = None
    return runs


# ---------------------------------------------------------------------------
# contexts and the registration gate
# ---------------------------------------------------------------------------

def code_hashes():
    return {rel: lk.sha256_file(os.path.join(REPO, rel)) for rel in CODE_FILES}


def rel_path(path):
    """A path inside the repository relative to it, a path outside it absolute (forward slashes both)."""
    full, repo = os.path.normpath(os.path.abspath(path)), os.path.normpath(os.path.abspath(REPO))
    nf, nr = os.path.normcase(full), os.path.normcase(repo)
    if os.path.splitdrive(nf)[0] == os.path.splitdrive(nr)[0] and os.path.commonpath([nf, nr]) == nr:
        return os.path.relpath(full, repo).replace(os.sep, "/")
    return full.replace(os.sep, "/")


def abs_path(path):
    return path if os.path.isabs(path) else os.path.join(REPO, *path.split("/"))


def p_frozen_hashes():
    """sha256 of every tracked file of P's frozen modules (the paths of T020/T021)."""
    code, out, err = lk._git(REPO, "ls-files", "--", *t20.P_FROZEN_PATHS)
    if code != 0:
        raise lk.GateError("git ls-files failed: %s" % err)
    return {rel: lk.sha256_file(os.path.join(REPO, rel)) for rel in sorted(out.split()) if rel.endswith(".py")}


def module_hashes():
    """sha256 of every module of the repository's `scripts/` and `src/` that this process has loaded."""
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        rel = rel_path(f)
        if not os.path.isabs(rel) and rel.split("/")[0] in ("scripts", "src"):
            out[rel] = lk.sha256_file(f)
    return dict(sorted(out.items()))


def registered_files():
    """The input files the design and the run read, with their sha256 (repository paths relative)."""
    files = {"design": DESIGN_FILE, "tiles": lg.TILE_FILE, "stageB_design": sb.DESIGN_FILE,
             "T021_results": RESULTS_T021, "quality": runner.QUALITY,
             "T021_inputs": os.path.join(REPO, lg.PREREG_INPUTS)}
    return {k: {"path": rel_path(v), "sha256": lk.sha256_file(v)} for k, v in files.items()}


def registered_token(design_path=DESIGN_FILE):
    """Gate of a run on drawn tiles. Refuses unless: the T022 pre-registration and its inputs file exist and
    are committed and pushed with the design, the runner and the driver, and the working tree is clean; the
    pre-registration, the runner, stage B, the driver, every loaded module of `scripts/` and `src/`, P's
    frozen modules, the accelerated kernels and their comparison, and every registered input file (design,
    tile table, stage-B design, T021 results, station quality table, T021 inputs) have the registered sha256;
    P is unchanged since its commit; T021 stage A has a result."""
    for rel in (PREREG_MD, PREREG_INPUTS):
        if not os.path.exists(os.path.join(REPO, rel)):
            raise lk.GateError("%s does not exist: T022 runs only after its registration" % rel)
    reg = _load(os.path.join(REPO, PREREG_INPUTS))
    rel_design = rel_path(design_path)
    token = lk.git_gate(REPO, [PREREG_MD, PREREG_INPUTS, rel_design] + list(CODE_FILES), require_remote=True)
    if reg.get("prereg_sha256") != lk.sha256_file(os.path.join(REPO, PREREG_MD)):
        raise lk.GateError("the pre-registration differs from the registered hash")
    t20.check_p_frozen(token.head)
    if reg.get("p_frozen_sha256") != p_frozen_hashes():
        raise lk.GateError("P's frozen modules differ from the registered hashes")
    if reg.get("code_sha256") != code_hashes():
        raise lk.GateError("the code files differ from the registered hashes")
    mods = reg.get("module_sha256") or {}
    now = module_hashes()
    if set(now) - set(mods) or any(lk.sha256_file(abs_path(r)) != h for r, h in mods.items()):
        raise lk.GateError("the loaded modules differ from the registered hashes")
    files = reg.get("files") or {}
    if files.get("design", {}).get("path") != rel_design:
        raise lk.GateError("the inputs file does not register this design")
    want = registered_files()
    for k, v in want.items():
        if files.get(k) != v:
            raise lk.GateError("registered input %s differs (%s)" % (k, v["path"]))
    lg.check_execution(reg, token)
    if not lk.RunLog(lg.RUN_LOG).has_result():
        raise lk.GateError("T022 runs after T021 stage A; the stage-A run log has no result")
    return token


def tile_names(tid, audit=None):
    tab, lists = lg.check_tiles(audit)
    names = [x.split("#", 1)[0].split()[0] for x in lists[tid].splitlines() if x.split("#", 1)[0].split()]
    return tab[tid], names


def tile_context(tid, design, root=RUN_ROOT, design_path=DESIGN_FILE, verify=cache.VERIFY_PERCENT,
                 seed=cache.VERIFY_SEED):
    if tid not in design["tiles"]:
        raise lk.GateError("%s is not a T022 tile" % tid)
    token = registered_token(design_path)
    audit = cache.Audit(verify, seed, tid)
    row, names = tile_names(tid, audit)
    ctx = sb.Context(tid, row["core"], row["ext"], row["K"], row["passes"], names, lg.END_DATE, root, token)
    ctx.verify, ctx.verify_seed = verify, seed
    sb._progress(ctx, "tile cache " + json.dumps(audit.summary()))
    return ctx


def smoke_candidates(tab=None, classes=None):
    """Development tiles (excluded from the draw), smallest first: the only tiles a smoke may use."""
    tab = tab or _load(lg.TILE_FILE)["tiles"]
    out = [t for t, r in tab.items() if r.get("run") and is_development(r)]
    if classes is not None:
        out = [t for t in out if classes[t]["class"] == "development"]
    return sorted(out, key=lambda t: (tab[t]["input_stations"], t))


def smoke_context(tid, root=TMP_ROOT, verify=cache.VERIFY_PERCENT, seed=cache.VERIFY_SEED):
    """A development tile (never drawn by T022), output under TMP_ROOT, data before 2019 through the lock."""
    if not os.path.abspath(root).lower().startswith(os.path.abspath(TMP_ROOT).lower()):
        raise lk.GateError("smoke output must lie under %s" % TMP_ROOT)
    tab = _load(lg.TILE_FILE)["tiles"]
    if tid not in tab or not tab[tid].get("run") or not is_development(tab[tid]):
        raise lk.GateError("a T022 smoke runs only on a development tile")
    row, names = tile_names(tid, cache.Audit(verify, seed, tid))
    token = lk.GateToken("smoke-T022-%s" % tid, {}, {})
    ctx = sb.Context(tid, row["core"], row["ext"], row["K"], row["passes"], names, lg.END_DATE, root, token,
                     smoke=True)
    ctx.verify, ctx.verify_seed = verify, seed
    return ctx


def context_from_args(a, design=None):
    if getattr(a, "smoke", None):
        return smoke_context(a.smoke, a.root or TMP_ROOT, a.verify, a.verify_seed)
    if not getattr(a, "tile", None):
        raise SystemExit("--tile or --smoke is required")
    return tile_context(a.tile, design or load_design(a.design), a.root or RUN_ROOT, a.design, a.verify,
                        a.verify_seed)


# ---------------------------------------------------------------------------
# network-stage values of the baseline members (value disturbance v)
# ---------------------------------------------------------------------------

def member_values(station_d2, network, ext, members):
    """Largest network-stage statistic (before the top-K cut) of each member's stream at the member's own
    sites and days; None where no detection is left."""
    load = runner.NetworkRun(station_d2, network, tuple(ext))
    _, _, stations, _ = load.sites()
    site_of = {s: i for i, sts in enumerate(stations) for s in sts}
    vals = [None] * len(members)
    groups = collections.defaultdict(list)
    for i, e in enumerate(members):
        groups[(e["lag"], e["pass"])].append(i)
    for (lag, pas), idx in sorted(groups.items()):
        grid = load.grid(lag)
        tables = load.tables(lag, pas)
        for i in idx:
            e = members[i]
            t = tables.get(e["stream"])
            if t is None or not len(t["value"]):
                continue
            sites = np.array(sorted({site_of[s] for s in e["stations"] if s in site_of}), dtype=np.int64)
            mjd = grid[np.asarray(t["t"], dtype=np.int64)]
            sel = np.isin(np.asarray(t["site"], dtype=np.int64), sites) & (mjd >= e["first"]) & (mjd <= e["last"])
            if sel.any():
                vals[i] = float(np.asarray(t["value"])[sel].max())
    return vals


def network_problems(network, passes, lags=lg.LAGS):
    """Technical check of a network-stage output: every stream file present, values finite."""
    bad = []
    for lag in lags:
        for pas in passes:
            p = os.path.join(network, "lag%d" % lag, "detections_real_%s.npz" % pas)
            if not os.path.exists(p):
                bad.append("missing %s" % os.path.relpath(p, network))
                continue
            with np.load(p) as f:
                for k in f.files:
                    if k.endswith("__value") and not np.all(np.isfinite(f[k])):
                        bad.append("non-finite values in %s %s" % (os.path.relpath(p, network), k))
    return bad


# ---------------------------------------------------------------------------
# baseline, schedule, plan
# ---------------------------------------------------------------------------

def _baseline_pass(ctx, tag):
    """Station stage, network stage and ranking of the unperturbed tile, and the member values for v; the
    network output is removed afterwards, the station output is kept."""
    seconds = {}
    net = ctx.path("network_base")
    st, nw = sb.commands(ctx, ctx.base_station, net)
    t = time.time()
    sb._run_logged(st, ctx.path("%s_station.log" % tag))
    seconds["station"] = time.time() - t
    if os.path.exists(net):
        shutil.rmtree(net)
    t = time.time()
    sb._run_logged(nw, ctx.path("%s_network.log" % tag))
    sb._cache_progress(ctx, tag, os.path.join(ctx.base_station, "d2"), net)
    seconds["network"] = time.time() - t
    problems = network_problems(net, ctx.passes)
    if problems:
        raise RuntimeError("%s network output: %s" % (tag, problems[:3]))
    t = time.time()
    res = sb.rank(ctx, os.path.join(ctx.base_station, "d2"), net)
    seconds["rank"] = time.time() - t
    t = time.time()
    vals = member_values(os.path.join(ctx.base_station, "d2"), net, ctx.ext, sb.eligible(res))
    seconds["member_values"] = time.time() - t
    shutil.rmtree(net)
    return res, vals, seconds


def run_baseline(ctx, keep_station=False):
    """Overlay, station stage, network stage, ranking (as T021), plus the member values for v. The station
    output is deleted afterwards (disk: all baselines run before the first injected run) and rebuilt before
    the tile's injected runs (`rebuild_baseline`)."""
    os.makedirs(ctx.path(), exist_ok=True)
    with open(ctx.station_list(), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(ctx.names) + "\n")
    t = time.time()
    sb.build_overlay(ctx.daily_dir, ctx.overlay, ctx.names)
    t_overlay = time.time() - t
    res, vals, seconds = _baseline_pass(ctx, "baseline")
    seconds["overlay"] = t_overlay
    out = {"tile": ctx.tid, "K": ctx.k, "end": ctx.end_date, "seconds": seconds, "tile_result": res,
           "n_stations": len(ctx.names), "member_values": vals}
    stage_a = os.path.join(lg.OUT, "tile_results", ctx.tid + ".json")
    if os.path.exists(stage_a):
        a = _load(stage_a)
        out["equals_stage_a"] = bool(json.dumps(a["episodes"], sort_keys=True)
                                     == json.dumps(res["episodes"], sort_keys=True))
    write_json(ctx.path("baseline.json"), out)
    if not keep_station:
        shutil.rmtree(ctx.base_station)
    sb._progress(ctx, "baseline: %s" % json.dumps({k: round(v, 1) for k, v in seconds.items()}))
    return out


def rebuild_baseline(ctx, base):
    """Rebuild the tile's baseline station output before its injected runs; the ranking and the member values
    must equal the first baseline's (otherwise the run stops: the baseline is not reproducible)."""
    for d in (ctx.base_station, ctx.work_station):
        if os.path.exists(d):
            shutil.rmtree(d)
    if os.path.exists(sb._dirty_path(ctx)):
        raise SystemExit("%s: an interrupted run is recorded but the station output is gone" % ctx.tid)
    res, vals, seconds = _baseline_pass(ctx, "rebuild")
    same = json.dumps(res, sort_keys=True) == json.dumps(base["tile_result"], sort_keys=True)
    same_v = vals == base["member_values"]
    write_json(ctx.path("baseline_rebuild.json"), {"seconds": seconds, "tile_result_equal": same,
                                                   "member_values_equal": same_v})
    sb._progress(ctx, "baseline rebuilt: %s, equal %s/%s" % (json.dumps({k: round(v, 1) for k, v in seconds.items()}),
                                                             same, same_v))
    if not (same and same_v):
        raise SystemExit("%s: the rebuilt baseline differs from the first baseline" % ctx.tid)


def tile_stations(ctx, st=None):
    st = st if st is not None else load_stations()
    return TileStations(st, sb.tile_positions(ctx), ctx.end_mjd, ctx.daily_dir)


def build_schedule(ctx, specs, controls, stratum_name, base, st=None, seed=SEED_T022, solo=None):
    """Placement of every injection of a tile against its baseline, packing, and the extra runs."""
    ts = tile_stations(ctx, st)
    cand = sb.centre_candidates(ts.st, ctx.core)
    base_el = sb.eligible(base["tile_result"])
    placed, dropped = [], []
    for spec in specs:
        r = place_injection(spec, ts, cand, base_el, ctx.end_mjd, seed)
        (dropped if r.get("dropped") else placed).append(r)
    runs = pack_tile(ctx.tid, placed, ctx.k, seed)
    if solo if solo is not None else stratum_name in ("S1", "S2"):
        r = solo_run(ctx.tid, placed)
        if r:
            runs.append(r)
    z = zero_check_run(ctx.tid, placed)
    if z:
        runs.append(z)
    if controls:
        runs += control_runs(ctx.tid, controls, ctx.k, seed)
    rej = collections.Counter()
    for i in placed + dropped:
        rej.update(i.get("rejected") or {})
    return {"tile": ctx.tid, "stratum": stratum_name, "seed": seed, "placed": len(placed),
            "dropped": [{"id": d["id"], "cell": d["cell"], "d3_mm": d["d3_mm"], "rejected": d["rejected"]}
                        for d in dropped],
            "occupied_at_placement": sum(1 for i in placed if i["occupied_at_placement"]),
            "rejected_draws": dict(rej), "runs": runs,
            "baseline_sha256": lk.sha256_file(ctx.path("baseline.json"))}


def schedule_sha(path):
    return lk.sha256_file(path)


def run_touched_count(run, n_inputs):
    if any(i.get("kind") == "translation" for i in run["injections"]):
        return n_inputs
    return min(n_inputs, sum(int(i.get("n_touched", 0)) for i in run["injections"]))


def model_run_s(n_inputs, counted, touched, model=RUN_MODEL):
    return (model["intercept_s"] + model["per_1000_inputs_s"] * n_inputs / 1000.0
            + model["per_100_counted_s"] * counted / 100.0 + model["per_100_touched_s"] * touched / 100.0)


def model_baseline_s(n_inputs, counted, model=BASELINE_MODEL):
    return model["per_1000_inputs_s"] * n_inputs / 1000.0 + model["per_100_counted_s"] * counted / 100.0


def estimate_tiles(per_tile, baseline_s=None):
    """Hours per stratum and part from the runs per tile ({tid: (stratum, n_inputs, counted, runs)}): the
    model fitted on T021 stage B's measured runs (RUN_MODEL, BASELINE_MODEL), with the 15 % margin, and the T021
    rate table (`sb.RATES`, low and high) beside it. A tile's baseline counts twice (the first baseline, and
    the rebuild of its station output before its injected runs); measured baselines are used where given.
    Peak disk: one tile's station output, working copy and network output at a time."""
    parts, table = collections.OrderedDict(), [0.0, 0.0]

    def add(key, s):
        parts[key] = parts.get(key, 0.0) + s / 3600.0

    peak = 0.0
    for tid, (s, n, counted, runs) in per_tile.items():
        b = baseline_s[tid] if baseline_s and tid in baseline_s else model_baseline_s(n, counted)
        add("%s baseline (twice)" % s, 2 * b)
        lo, hi = sb.run_seconds(n, 0, sb.RATES, full=True)
        table[0] += 2 * lo / 3600.0
        table[1] += 2 * hi / 3600.0
        jobs = set()
        for r in runs:
            touched = run_touched_count(r, n)
            add("controls" if r["job"] == "control" else s, model_run_s(n, counted, touched))
            lo, hi = sb.run_seconds(n, touched, sb.RATES, full=touched == n)
            table[0] += lo / 3600.0
            table[1] += hi / 3600.0
            jobs.add(r["job"])
        add("scoring", len(jobs) * SCORE_S[1])
        table[0] += len(jobs) * SCORE_S[0] / 3600.0
        table[1] += len(jobs) * SCORE_S[1] / 3600.0
        peak = max(peak, n * (2 * sb.RATES["station_mb_per_station"] + sb.RATES["network_mb_per_station"]) / 1000.0)
    add("fit", FIT_H * 3600)
    total = sum(parts.values())
    return {"hours": {k: round(v, 2) for k, v in parts.items()}, "total_hours": round(total, 2),
            "with_margin_hours": round(total * (1 + RUN_MARGIN), 2),
            "rate_table_hours": [round(table[0] + FIT_H, 2), round(table[1] + FIT_H, 2)],
            "peak_disk_gb": round(peak, 1)}


def apply_drop_rule(per_tile, limit_h=PRE_RUN_LIMIT_H, baseline_s=None):
    """The pre-run rule (section 10): while the model estimate with the 15 % margin (`with_margin_hours`)
    exceeds the limit (30 h), drop the Mogi injections in S4, then in S3, then S4 as a stratum, then S3. At plan
    time the measured baselines replace the modelled ones. Returns (per_tile after the rule, steps, estimate)."""
    cur = {t: (s, n, c, [dict(r) for r in runs]) for t, (s, n, c, runs) in per_tile.items()}
    steps = []

    def drop_mogi(strat):
        for t, (s, n, c, runs) in cur.items():
            if s != strat:
                continue
            new = []
            for r in runs:
                if r["job"] in ("main", "solo", "zcheck"):
                    keep = [i for i in r["injections"] if i["cell"]["geometry"] != "mogi"]
                    if not keep:
                        continue
                    r = dict(r, injections=keep)
                new.append(r)
            cur[t] = (s, n, c, new)

    est = estimate_tiles(cur, baseline_s)
    for step, fn in (("drop Mogi in S4", lambda: drop_mogi("S4")), ("drop Mogi in S3", lambda: drop_mogi("S3")),
                     ("drop S4", "S4"), ("drop S3", "S3")):
        if est["with_margin_hours"] <= limit_h:
            break
        if callable(fn):
            fn()
        else:
            for t in [t for t, v in cur.items() if v[0] == fn]:
                del cur[t]
        steps.append(step)
        est = estimate_tiles(cur, baseline_s)
    return cur, steps, est


# ---------------------------------------------------------------------------
# injected runs with the checks
# ---------------------------------------------------------------------------

def written_signal_error(overlay, name, original_dir, end_mjd, sig):
    """Largest |written - original - signal| (m) over finite days; NaN days must stay NaN in both."""
    path = os.path.join(overlay, sb.safe_file_name(name + ".npz"))
    with np.load(path) as f:
        w = {k: f[k] for k in ("mjd", "east", "north", "up")}
    o, _ = lock.load_station_prelock(name, end=end_mjd, daily_dir=original_dir)
    if not np.array_equal(w["mjd"], o["mjd"]):
        return float("inf")
    err = 0.0
    for c, key in enumerate(("east", "north", "up")):
        fin = np.isfinite(o[key])
        if not np.array_equal(fin, np.isfinite(w[key])):
            return float("inf")
        if fin.any():
            err = max(err, float(np.max(np.abs((w[key][fin] - o[key][fin]) - sig[fin, c]))))
    return err


def statistic_differs(base_d2, work_d2, rows, lo, hi):
    """True if the station-stage statistic z of any of the rows differs from the baseline at a grid time in
    [lo, hi] at any lag and component (NaN equal to NaN)."""
    rows = np.asarray(sorted(rows), dtype=np.int64)
    for lag in lg.LAGS:
        d = os.path.join("lag%d" % lag)
        grid = np.load(os.path.join(base_d2, d, "grid.npy")).astype(np.int64)
        cols = np.flatnonzero((grid >= lo - lag) & (grid <= hi + lag))
        if not len(cols):
            continue
        for c in ("E", "N", "U"):
            a = np.load(os.path.join(base_d2, d, "z_%s.npy" % c), mmap_mode="r")[rows][:, cols]
            b = np.load(os.path.join(work_d2, d, "z_%s.npy" % c), mmap_mode="r")[rows][:, cols]
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            if not same.all():
                return True
    return False


def run_injected(ctx, run, positions, base):
    """One injected run as in T021 stage B, with the checks of the pre-registration (section 9): the written
    series equal the designed signal, the statistic changes at the three largest sites of every nonzero
    injection, a zero-check run reproduces the baseline bit for bit; the network output is complete and
    finite; the member values for v are taken before the network output is removed."""
    out_path = ctx.path("results", run["run_id"] + ".json")
    if os.path.exists(out_path):
        return None
    sb.recover(ctx)
    if not os.path.exists(ctx.work_station):
        sb.copy_station_output(ctx.base_station, ctx.work_station)
    os.makedirs(ctx.path("results"), exist_ok=True)
    injs = run["injections"]
    touched = set()
    for inj in injs:
        touched.update(sb.run_touched(inj, positions))
    touched = sorted(touched & set(ctx.names))
    full = len(touched) == len(ctx.names)
    base_d2, work_d2 = os.path.join(ctx.base_station, "d2"), os.path.join(ctx.work_station, "d2")
    row_by_station = sb.station_rows(base_d2)
    rows = [row_by_station[n] for n in touched]
    net = ctx.path("network_run")
    sb.write_json(sb._dirty_path(ctx), {"run": run["run_id"], "stations": touched, "rows": rows, "full": full,
                                        "network": net})
    seconds, checks, failure = {}, {}, []
    t = time.time()
    err = 0.0
    for name in touched:
        lat, lon = positions[name]
        arrays, meta, sig = sb.injected_arrays(name, injs, lat, lon, ctx.end_mjd, ctx.daily_dir)
        sb.write_station_file(ctx.overlay, name, arrays, meta, run["run_id"])
        err = max(err, written_signal_error(ctx.overlay, name, ctx.daily_dir, ctx.end_mjd, sig))
    checks["written_minus_signal_max_mm"] = err * 1e3
    if not err * 1e3 < 1e-6:
        failure.append("written series differ from the designed signal (%.3g mm)" % (err * 1e3))
    seconds["write"] = time.time() - t
    sb.mark_redo(work_d2, touched)
    st, nw = sb.commands(ctx, ctx.work_station, net, run["run_id"])
    t = time.time()
    sb._run_logged(st, ctx.path("run_station.log"))
    seconds["station"] = time.time() - t
    with open(os.path.join(work_d2, "station_stage.json"), encoding="utf-8") as f:
        processed = json.load(f)["counts"]["last_run"]["n_processed"]
    if processed != len(touched):
        failure.append("the station stage processed %d stations, %d were touched" % (processed, len(touched)))
    t = time.time()
    presence = {}
    for inj in injs:
        if float(inj.get("d3_mm") or 0.0) <= 0.0 or inj.get("kind") != "source":
            continue
        ok = []
        for site in inj.get("top_sites") or []:
            r = [row_by_station[n] for n in site if n in row_by_station]
            ok.append(bool(r) and statistic_differs(base_d2, work_d2, r, int(inj["t0"]), int(math.ceil(inj["t1"]))))
        presence[inj["id"]] = ok
        if len(ok) < MIN_SITES or not all(ok):
            failure.append("statistic unchanged at a top site of %s" % inj["id"])
    checks["statistic_changes_at_top_sites"] = presence
    if run["job"] == "zcheck":
        eq = sb.outputs_equal(base_d2, work_d2)
        checks["zero_check_station_output_equal"] = eq
        if not eq:
            failure.append("zero-check run: station-stage output differs from the baseline")
    seconds["checks"] = time.time() - t
    if os.path.exists(net):
        shutil.rmtree(net)
    t = time.time()
    sb._run_logged(nw, ctx.path("run_network.log"))
    sb._cache_progress(ctx, run["run_id"], work_d2, net)
    seconds["network"] = time.time() - t
    problems = network_problems(net, ctx.passes)
    if problems:
        failure.append("network output: %s" % "; ".join(problems[:3]))
    t = time.time()
    res = sb.rank(ctx, work_d2, net) if not problems else None
    seconds["rank"] = time.time() - t
    vals = None
    if res is not None:
        t = time.time()
        vals = member_values(work_d2, net, ctx.ext, sb.eligible(base["tile_result"]))
        seconds["member_values"] = time.time() - t
        if run["job"] == "zcheck":
            same = json.dumps(res, sort_keys=True) == json.dumps(base["tile_result"], sort_keys=True)
            checks["zero_check_ranking_equal"] = same
            checks["zero_check_values_equal"] = vals == base["member_values"]
            if not same or vals != base["member_values"]:
                failure.append("zero-check run: ranking or member values differ from the baseline")
    t = time.time()
    sb.recover(ctx)
    seconds["restore"] = time.time() - t
    out = {"run_id": run["run_id"], "job": run["job"], "tile": ctx.tid, "touched": len(touched),
           "processed": processed, "seconds": seconds, "checks": checks,
           "technical_failure": "; ".join(failure) or None, "member_values": vals, "tile_result": res}
    sb.write_json(out_path, out)
    sb._progress(ctx, "%s: %d touched, %s%s" % (run["run_id"], len(touched),
                                                 json.dumps({k: round(v, 1) for k, v in seconds.items()}),
                                                 (" FAILURE " + out["technical_failure"]) if failure else ""))
    return out


def run_with_retry(ctx, run, positions, base):
    """A run with a technical failure (a failed check, or a failing step) is rerun once; after the second
    failure it is kept as a failure record and left out of the fits."""
    path = ctx.path("results", run["run_id"] + ".json")
    attempts_path = ctx.path("results", run["run_id"] + ".attempts.json")
    attempts = _load(attempts_path) if os.path.exists(attempts_path) else []
    while True:
        try:
            res = run_injected(ctx, run, positions, base)
        except (RuntimeError, subprocess.CalledProcessError, OSError, ValueError) as e:
            sb.recover(ctx)
            res = {"run_id": run["run_id"], "job": run["job"], "tile": ctx.tid,
                   "technical_failure": "%s: %s" % (type(e).__name__, e), "tile_result": None,
                   "member_values": None, "checks": {}, "seconds": {}}
            sb._progress(ctx, "%s: %s" % (run["run_id"], res["technical_failure"]))
        if res is None:
            return None
        if not res.get("technical_failure"):
            return res
        attempts.append(res["technical_failure"])
        sb.write_json(attempts_path, attempts)
        if len(attempts) >= 2:
            if not os.path.exists(path):
                sb.write_json(path, res)
            return res
        if os.path.exists(path):
            os.remove(path)


# ---------------------------------------------------------------------------
# scoring (after all injected runs)
# ---------------------------------------------------------------------------

def unrelated_idx(members, injections):
    return [k for k, b in enumerate(members)
            if all(b["hi"] < sb.window(i)[0] - sb.UNRELATED_DAYS or b["lo"] > sb.window(i)[1] + sb.UNRELATED_DAYS
                   for i in injections)]


def value_disturbance(base_res, base_vals, run_res, run_vals, injections):
    """v: share of the unrelated baseline members whose value changed by more than V_REL or is gone; members
    that keep their value but are no longer ranked are displaced (not disturbed)."""
    bm, rm = sb.eligible(base_res), sb.eligible(run_res)
    bu, ru = sb.stream_u(base_res), sb.stream_u(run_res)
    changed = sb.changed_flags(rm, ru, bm, bu)
    by = collections.defaultdict(list)
    for j, e in enumerate(rm):
        by[(e["lag"], e["pass"], e["stream"])].append(j)
    idx = unrelated_idx(bm, injections)
    dist = disp = 0
    for k in idx:
        b0, r0 = base_vals[k], run_vals[k]
        bad = r0 is None or b0 is None or abs(r0 - b0) > V_REL * abs(b0)
        if bad:
            dist += 1
            continue
        b = bm[k]
        pb = sb.peak_value(b, bu)
        kept = any(not changed[j] and sb.same_episode(rm[j], b, sb.peak_value(rm[j], ru), pb)
                   for j in by[(b["lag"], b["pass"], b["stream"])])
        disp += int(not kept)
    n = len(idx)
    return {"unrelated": n, "value_disturbed": dist, "displaced": disp,
            "v": (dist / n) if n else 0.0, "displaced_share": (disp / n) if n else 0.0}


def score_tile(ctx, schedule, refs):
    base = _load(ctx.path("baseline.json"))
    scores, runs_out = [], {}
    for r in schedule["runs"]:
        p = ctx.path("results", r["run_id"] + ".json")
        if not os.path.exists(p):
            continue
        res = _load(p)
        info = {"job": r["job"], "technical_failure": res.get("technical_failure"), "checks": res.get("checks")}
        if res.get("tile_result") is None or res.get("technical_failure"):
            runs_out[r["run_id"]] = info
            continue
        s, ret = sb.score_run(base["tile_result"], res["tile_result"], r["injections"], refs)
        v = value_disturbance(base["tile_result"], base["member_values"], res["tile_result"],
                              res["member_values"], r["injections"])
        info.update(retention=ret, value_disturbance=v)
        by_id = {i["id"]: i for i in r["injections"]}
        for x in s:
            inj = by_id[x["id"]]
            x.update(run_id=r["run_id"], job=r["job"], role=inj.get("role", r["job"]),
                     d3_mm=inj.get("d3_mm"), source_peak_mm=inj.get("amplitude_mm"), d_mm=inj.get("d_mm"),
                     sites_ge_mm=inj.get("sites_ge_mm"), n_touched=inj.get("n_touched"),
                     n_sites_data=inj.get("n_sites_data"), third=inj.get("third"),
                     companion_max_d3_mm=inj.get("companion_max_d3_mm"), summer=inj.get("season") == "summer",
                     occupied_at_placement=inj.get("occupied_at_placement"), draw=inj.get("draw"),
                     solo_of=inj.get("solo_of"), run_v=v["v"], kept_share_t021=ret["kept_share"],
                     disturbed_t021=ret["disturbed"])
        scores += s
        runs_out[r["run_id"]] = info
    return scores, runs_out


# ---------------------------------------------------------------------------
# fits
# ---------------------------------------------------------------------------

class Layout:
    """Columns of a fit: intercept, log2 axis (one, or one per duration), duration 3/14/30, strike-slip
    (unless Mogi), footprint small/large, summer, extra covariates."""

    def __init__(self, mechanism=True, slope_by_duration=False, extra=()):
        self.mechanism, self.slope_by_duration, self.extra = mechanism, slope_by_duration, tuple(extra)
        names = ["intercept"]
        names += ["log2_axis@%d" % d for d in DURATIONS_D] if slope_by_duration else ["log2_axis"]
        names += ["duration=%d" % d for d in DURATIONS_D if d != REFERENCE["duration"]]
        names += ["geometry=strike_slip"] if mechanism else []
        names += ["footprint=small", "footprint=large", "summer"] + list(extra)
        self.names = names
        self.col = {n: i for i, n in enumerate(names)}

    def matrix(self, rows, axis):
        X = np.zeros((len(rows), len(self.names)))
        X[:, 0] = 1.0
        for i, r in enumerate(rows):
            self.set_config(X[i:i + 1], r["cell"]["duration"], r["cell"]["geometry"], r["cell"]["footprint"])
            self.set_axis(X[i:i + 1], math.log2(r[axis] if axis == "d3_mm" else r["d_mm"][axis]),
                          r["cell"]["duration"])
            X[i, self.col["summer"]] = float(bool(r.get("summer")))
            for e in self.extra:
                X[i, self.col[e]] = extra_value(r, e)
        return X

    def set_axis(self, X, x, duration=None):
        if self.slope_by_duration:
            for d in DURATIONS_D:
                X[:, self.col["log2_axis@%d" % d]] = 0.0
            if duration is None:
                raise ValueError("a per-duration slope needs the duration")
            X[:, self.col["log2_axis@%d" % duration]] = x
        else:
            X[:, self.col["log2_axis"]] = x

    def set_config(self, X, duration=None, geometry=None, footprint=None):
        if duration is not None:
            for d in DURATIONS_D:
                if d != REFERENCE["duration"]:
                    X[:, self.col["duration=%d" % d]] = float(duration == d)
            if self.slope_by_duration:
                cur = X[:, [self.col["log2_axis@%d" % d] for d in DURATIONS_D]].sum(axis=1)
                self._move_axis(X, cur, duration)
        if geometry is not None and self.mechanism:
            X[:, self.col["geometry=strike_slip"]] = float(geometry == "strike_slip")
        if footprint is not None:
            X[:, self.col["footprint=small"]] = float(footprint == "small")
            X[:, self.col["footprint=large"]] = float(footprint == "large")

    def _move_axis(self, X, cur, duration):
        for d in DURATIONS_D:
            X[:, self.col["log2_axis@%d" % d]] = 0.0
        X[:, self.col["log2_axis@%d" % duration]] = cur

    def slope(self, beta, duration):
        return beta[self.col["log2_axis@%d" % duration]] if self.slope_by_duration else beta[self.col["log2_axis"]]


def extra_value(r, name):
    if name == "log2_d1_over_d3":
        return math.log2(r["d_mm"]["d1"] / r["d_mm"]["d3"])
    raise ValueError(name)


def marginal_log2(beta, layout, X, p, duration, geometry=None, footprint=None, lo=SOLVE_MM[0], hi=SOLVE_MM[1]):
    """log2 amplitude (mm) at which the design-marginal probability (the mean over the rows' mix, with the
    duration and optionally the mechanism or footprint set) equals p: +inf above the solve range or for a slope
    that is not positive, -inf below the solve range."""
    if layout.slope(beta, duration) <= 0:
        return float("inf")
    Z = X.copy()
    layout.set_config(Z, duration, geometry, footprint)

    def f(x):
        layout.set_axis(Z, x, duration)
        return float(np.mean(sb.expit(Z @ beta))) - p

    a, b = math.log2(lo), math.log2(hi)
    if f(a) >= 0:
        return float("-inf")
    if f(b) < 0:
        return float("inf")
    for _ in range(60):
        m = 0.5 * (a + b)
        if f(m) < 0:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def fit_rows(scores, outcome, strat_tiles, geometries=READING_GEOMETRIES, max_v=None, axis="d3_mm"):
    out = []
    for r in scores:
        if r.get("role") != "main" or r["tile"] not in strat_tiles or r["occupied"]:
            continue
        if r["cell"]["geometry"] not in geometries or not r.get("d3_mm") or r.get(outcome) is None:
            continue
        if max_v is not None and r["run_v"] > max_v:
            continue
        if axis != "d3_mm" and not (r.get("d_mm") or {}).get(axis):
            continue
        out.append(r)
    return out


def targets(layout, extended):
    """(name, duration, mechanism, footprint) of the reported amplitudes; None = the rows' own mix."""
    t = [("duration=%d" % d, d, None, None) for d in DURATIONS_D]
    if extended:
        t += [("duration=%d footprint=%s" % (d, f), d, None, f) for d in DURATIONS_D for f in FOOTPRINTS]
        if layout.mechanism:
            t += [("duration=%d geometry=%s" % (d, g), d, g, None) for d in DURATIONS_D for g in READING_GEOMETRIES]
        t += [("reference", REFERENCE["duration"], REFERENCE["geometry"] if layout.mechanism else None,
               REFERENCE["footprint"])]
    return t


def stratum_curve(rows, outcome, layout, axis="d3_mm", boot=BOOT, seed=SEED_T022, key="", extended=True):
    """Fit on the rows of one stratum; A50 and A90 (log2 mm) on the design-marginal curve per target, with the
    90 % tile-cluster bootstrap (a draw without success or with only successes lies beyond the solve range in
    that direction; a draw without convergence counts as +inf)."""
    tg = targets(layout, extended)
    if len(rows) < 10:
        return {"n": len(rows), "fitted": False}
    X = layout.matrix(rows, axis)
    y = np.array([float(bool(r[outcome])) for r in rows])
    tl = sorted({r["tile"] for r in rows})
    out = {"n": len(rows), "tiles": tl, "successes": int(y.sum()), "columns": layout.names, "fitted": True,
           "censored": None}
    if y.sum() == 0 or y.sum() == len(y):
        above = y.sum() == 0
        v = float("inf") if above else float("-inf")
        out["censored"] = "above" if above else "below"
        out["statement"] = ("A50 above %g mm" % CENSOR_MM[1]) if above else ("A50 below %g mm" % CENSOR_MM[0])
        out["by_target"] = {n: {"log2_A50": v, "log2_A50_ci90": [v, v], "log2_A90": v, "log2_A90_ci90": [v, v],
                                "point_undetermined": None} for n, _, _, _ in tg}
        _add_mm(out["by_target"])
        out["labels"] = curve_labels(out)
        return out
    beta, ok = sb.fit_logistic(X, y)
    point = {n: (marginal_log2(beta, layout, X, 0.5, d, g, f), marginal_log2(beta, layout, X, 0.9, d, g, f))
             for n, d, g, f in tg}
    by_tile = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_tile[r["tile"]].append(i)
    rng = sb._rng(seed, "boot", key, outcome, axis)
    draws = collections.defaultdict(list)
    not_conv = 0
    for _ in range(boot):
        idx = np.concatenate([by_tile[tl[k]] for k in rng.integers(len(tl), size=len(tl))])
        yi = y[idx]
        if yi.sum() == 0 or yi.sum() == len(yi):
            v = float("inf") if yi.sum() == 0 else float("-inf")
            for n, _, _, _ in tg:
                draws[n].append((v, v))
            continue
        b, conv = sb.fit_logistic(X[idx], yi)
        if not conv:
            not_conv += 1
            for n, _, _, _ in tg:
                draws[n].append((float("inf"), float("inf")))
            continue
        Xi = X[idx]
        for n, d, g, f in tg:
            draws[n].append((marginal_log2(b, layout, Xi, 0.5, d, g, f), marginal_log2(b, layout, Xi, 0.9, d, g, f)))
    table = {}
    for n, _, _, _ in tg:
        v50 = np.array([x[0] for x in draws[n]], float)
        v90 = np.array([x[1] for x in draws[n]], float)
        table[n] = {"log2_A50": point[n][0], "log2_A50_ci90": [sb.percentile_inf(v50, 5), sb.percentile_inf(v50, 95)],
                    "log2_A90": point[n][1], "log2_A90_ci90": [sb.percentile_inf(v90, 5), sb.percentile_inf(v90, 95)]}
    for n, d, _, _ in tg:
        table[n]["point_undetermined"] = point_problem(beta, layout, ok, d)
    _add_mm(table)
    out.update(beta=beta.tolist(), converged=bool(ok), draws_not_converged=not_conv, by_target=table,
               recovered_share=float(y.mean()))
    out["labels"] = curve_labels(out)
    return out


def point_problem(beta, layout, converged, duration):
    """Why the point fit gives no reading at a duration: it did not converge, or its slope is not positive (the
    curve is flat or falls with amplitude). Such an A50 is "undetermined", never "not seen"; None if fine."""
    if not converged:
        return "not converged"
    if layout.slope(beta, duration) <= 0:
        return "slope not positive"
    return None


def curve_labels(curve):
    """Labels per duration of a fitted curve (section 11), carried in every summary."""
    if not curve.get("fitted"):
        return None
    return {d: label(curve["by_target"]["duration=%d" % d], curve.get("censored")) for d in DURATIONS_D}


def _add_mm(table):
    for e in table.values():
        e["A50_mm"] = sb.mm_of_log2(e["log2_A50"])
        e["A50_ci90_mm"] = [sb.mm_of_log2(x) for x in e["log2_A50_ci90"]]
        e["A90_mm"] = sb.mm_of_log2(e["log2_A90"])
        e["A90_ci90_mm"] = [sb.mm_of_log2(x) for x in e["log2_A90_ci90"]]


def label(entry, censored=None):
    """Reading label of one A50 with its interval [L, U] (section 11). Values between 0.25 and 1 mm read as
    below 1 mm, values between 64 and 256 mm as above 64 mm (censored above). A point fit that did not converge
    or whose slope is not positive is "undetermined"; "not seen" needs zero recoveries, L > 20 mm, or a
    positive-slope A50 above 64 mm."""
    if censored == "above":
        return "not_seen"
    if censored == "below":
        return "mm"
    if entry.get("point_undetermined"):
        return "undetermined"
    a = entry["A50_mm"]
    lo, hi = entry["A50_ci90_mm"]
    if a <= LABEL_RULES["mm"][0] and hi <= LABEL_RULES["mm"][1]:
        return "mm"
    if a <= LABEL_RULES["cm"][0] and hi <= LABEL_RULES["cm"][1]:
        return "cm"
    if lo > LABEL_RULES["not_seen_L"] or a > CENSOR_MM[1]:
        return "not_seen"
    return "undetermined"


def lower_mm(curve, duration):
    """L of the A50 at a duration; +inf when censored above, 0 when censored below, NaN when the point fit is
    undetermined (no "not useful" statement can then be made from that duration)."""
    if curve.get("censored") == "above":
        return float("inf")
    if curve.get("censored") == "below":
        return 0.0
    e = curve["by_target"]["duration=%d" % duration]
    if e.get("point_undetermined"):
        return float("nan")
    return float("inf") if e["A50_mm"] > CENSOR_MM[1] else e["A50_ci90_mm"][0]


def clopper_pearson(k, n, level=CP_LEVEL):
    from scipy.stats import beta as _beta
    if n == 0:
        return [0.0, 1.0]
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(_beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(_beta.ppf(1 - a, k + 1, n - k))
    return [lo, hi]


def statements(curves, completed, design, gate_ok):
    """Per-stratum labels and statements and the global wording (section 11)."""
    out, useful_tiles, labelled = {}, 0, []
    pop = design["classes"]["population"]
    for s in STRATA:
        n_done = len(completed.get(s, []))
        c = curves.get(s)
        if n_done < MIN_LABEL_TILES or not c or not c.get("fitted"):
            out[s] = {"completed_tiles": n_done, "reading": "described, no label"}
            continue
        labelled.append(s)
        labs = curve_labels(c)

        st = "per duration"
        if labs[7] == "mm" and labs[14] == "mm":
            if gate_ok:
                st = "useful for mm-scale slow slip"
                useful_tiles += pop[s]
            else:
                st = "not established (cross-talk)"
        elif lower_mm(c, 7) > LABEL_RULES["useful_L"] and lower_mm(c, 14) > LABEL_RULES["useful_L"]:
            st = "not useful for mm-scale slow slip"
            if lower_mm(c, 7) > LABEL_RULES["not_seen_L"] and lower_mm(c, 14) > LABEL_RULES["not_seen_L"]:
                st = "does not see slow slip within the ladder"
        out[s] = {"completed_tiles": n_done, "labels": labs, "statement": st,
                  "undetermined_point_fit": {d: c["by_target"]["duration=%d" % d].get("point_undetermined")
                                             for d in DURATIONS_D}}
    none_useful = (len(labelled) >= 3 and all(out[s]["statement"] in ("not useful for mm-scale slow slip",
                                                                      "does not see slow slip within the ladder")
                                              for s in labelled))
    cls = design["classes"]
    out["global"] = {"useful_on_run_tiles": useful_tiles, "of_run_tiles": cls["run_tiles"],
                     "not_useful_on_any_measured_tile": none_useful,
                     "blind": cls["blind"]["all"], "not_measurable": cls["not_measurable"]["all"],
                     "development": cls["development"]["all"], "population": cls["population"]["all"]}
    return out


def tile_a50(rows, outcome, layout, beta, axis="d3_mm", seed=SEED_T022):
    """Per-tile A50 at the reference configuration (summer averaged): the offset fit of a tile intercept with
    the stratum's slope and effects fixed, 200 draws (amendment 1 of T021)."""
    out = {}
    by = collections.defaultdict(list)
    for r in rows:
        by[r["tile"]].append(r)
    x0 = np.zeros(len(layout.names))
    layout.set_config(x0[None, :], REFERENCE["duration"], REFERENCE["geometry"], REFERENCE["footprint"])
    x0[layout.col["summer"]] = 0.5
    b1 = layout.slope(beta, REFERENCE["duration"])
    for tid, rs in sorted(by.items()):
        if len(rs) < 5:
            out[tid] = None
            continue
        X = layout.matrix(rs, axis)
        y = np.array([float(bool(r[outcome])) for r in rs])
        if y.sum() == 0 or y.sum() == len(y):
            out[tid] = {"censored": "above" if y.sum() == 0 else "below", "n": len(rs), "successes": int(y.sum())}
            continue
        off = X[:, 1:] @ beta[1:]
        a, conv = sb.fit_logistic(np.ones((len(y), 1)), y, offset=off, ridge=0.0, halving=True)
        if not conv:
            # recorded, not fatal; counted conservatively as censored above (amendment 1: a fit without
            # convergence counts as +inf); descriptive, enters no statement
            out[tid] = {"converged": False, "censored": "above", "counted_as": "A50 above %g mm" % CENSOR_MM[1],
                        "n": len(rs), "successes": int(y.sum())}
            continue
        val = lambda a0: (-(a0 + x0[1:] @ beta[1:]) / b1) if b1 > 0 else float("inf")  # noqa: E731
        rng = sb._rng(seed, "tileboot", tid, outcome, axis)
        bs, nc = [], 0
        for _ in range(TILE_BOOT):
            i = rng.integers(len(y), size=len(y))
            yi = y[i]
            if yi.sum() == 0:
                bs.append(np.inf)
                continue
            if yi.sum() == len(yi):
                bs.append(-np.inf)
                continue
            b, ok = sb.fit_logistic(np.ones((len(y), 1)), yi, offset=off[i], ridge=0.0, halving=True)
            if not ok:
                nc += 1
                bs.append(np.inf)
                continue
            bs.append(val(b[0]))
        bs = np.array(bs, float)
        out[tid] = {"A50_mm": sb.mm_of_log2(val(a[0])),
                    "ci90_mm": [sb.mm_of_log2(sb.percentile_inf(bs, 5)), sb.mm_of_log2(sb.percentile_inf(bs, 95))],
                    "converged": True, "draws_not_converged": nc, "n": len(rs), "successes": int(y.sum())}
    return out


def mislabel(scores, strata_of):
    out = collections.defaultdict(lambda: {"class_recoveries": 0, "not_unexplained": 0,
                                           "labels": collections.Counter()})
    for r in scores:
        if r.get("role") != "main" or not r.get("d3_mm") or not r.get("high_own"):
            continue
        o = out[strata_of[r["tile"]]]
        o["class_recoveries"] += 1
        if r.get("cause_v2") not in (None, "unexplained"):
            o["not_unexplained"] += 1
        for k, v in (r.get("labels_v2") or {}).items():
            if v:
                o["labels"][k] += 1
    return {s: dict(v, labels=dict(v["labels"]),
                    rate=(v["not_unexplained"] / v["class_recoveries"]) if v["class_recoveries"] else None)
            for s, v in out.items()}


def fit_all(scores, design, completed, boot=BOOT, schedules=None):
    """Everything of section 8 to 11 from the scores of the completed tiles."""
    strata_of = {t: v["stratum"] for t, v in design["tiles"].items()}
    tiles_of = {s: set(completed.get(s, [])) for s in STRATA}
    zeros = [r for r in scores if r.get("role") == "zero" and r["tile"] in set().union(*tiles_of.values())]
    k = sum(1 for r in zeros if r["high_own"])
    gate = clopper_pearson(k, len(zeros))
    cross = {"zero_injections": len(zeros), "high_own": k, "high_own_ci90": gate,
             "recovered": sum(1 for r in zeros if r["recovered"]),
             "recovered_ci90": clopper_pearson(sum(1 for r in zeros if r["recovered"]), len(zeros)),
             "gate_passes": bool(gate[1] <= CROSSTALK_MAX),
             "per_stratum": {s: {"n": sum(1 for r in zeros if strata_of[r["tile"]] == s),
                                 "high_own": sum(1 for r in zeros if strata_of[r["tile"]] == s and r["high_own"])}
                             for s in STRATA}}
    primary, secondary, mogi, per_tile = {}, collections.defaultdict(dict), {}, {}
    lay = Layout()
    for s in STRATA:
        rows = fit_rows(scores, "high_own", tiles_of[s])
        primary[s] = stratum_curve(rows, "high_own", lay, boot=boot, key="primary" + s)
        if primary[s].get("beta"):
            per_tile[s] = tile_a50(rows, "high_own", lay, np.array(primary[s]["beta"]))
        for outcome in ("recovered", "surviving"):
            secondary["outcome=" + outcome][s] = stratum_curve(fit_rows(scores, outcome, tiles_of[s]), outcome, lay,
                                                               boot=boot, key=outcome + s, extended=False)
        secondary["free_slope_per_duration"][s] = stratum_curve(rows, "high_own", Layout(slope_by_duration=True),
                                                                boot=boot, key="slope" + s, extended=False)
        secondary["without_v_above_%g" % V_EXCLUDE][s] = stratum_curve(
            fit_rows(scores, "high_own", tiles_of[s], max_v=V_EXCLUDE), "high_own", lay, boot=boot, key="v" + s,
            extended=False)
        secondary["covariate_log2_d1_over_d3"][s] = stratum_curve(rows, "high_own",
                                                                  Layout(extra=("log2_d1_over_d3",)),
                                                                  boot=boot, key="d1" + s, extended=False)
        for ax in ("d8", "d3_3d", "d3_stations"):
            secondary["axis=" + ax][s] = stratum_curve(fit_rows(scores, "high_own", tiles_of[s], axis=ax), "high_own",
                                                       lay, axis=ax, boot=boot, key=ax + s, extended=False)
        mrows = fit_rows(scores, "high_own", tiles_of[s], geometries=("mogi",))
        mogi[s] = {"horizontal_d3": stratum_curve(mrows, "high_own", Layout(mechanism=False), boot=boot,
                                                  key="mogi" + s, extended=False),
                   "d3_3d": stratum_curve(fit_rows(scores, "high_own", tiles_of[s], geometries=("mogi",),
                                                   axis="d3_3d"), "high_own", Layout(mechanism=False),
                                          axis="d3_3d", boot=boot, key="mogi3d" + s, extended=False)}
    reading = statements(primary, completed, design, cross["gate_passes"])
    fitted = [r for s in STRATA for r in fit_rows(scores, "high_own", tiles_of[s])]
    ratio = [r["d_mm"]["d1"] / r["d_mm"]["d3"] for r in fitted if r.get("d_mm")]
    shares = {}
    for s in STRATA:
        rs = [r for r in scores if r.get("role") == "main" and r["tile"] in tiles_of[s] and r.get("d3_mm")]
        shares[s] = {"injections": len(rs), "occupied": sum(1 for r in rs if r["occupied"]),
                     "occupied_share": (sum(1 for r in rs if r["occupied"]) / len(rs)) if rs else None,
                     "footprint_mix": dict(collections.Counter(r["cell"]["footprint"] for r in rs
                                                               if r["cell"]["geometry"] in READING_GEOMETRIES))}
    placement = placement_shares(schedules or {}, design, tiles_of)
    solo = []
    by_id = {r["id"]: r for r in scores}
    for r in scores:
        if r.get("role") == "solo" and r.get("solo_of") in by_id:
            o = by_id[r["solo_of"]]
            solo.append({"id": r["solo_of"], "tile": r["tile"], "d3_mm": r["d3_mm"], "solo_high_own": r["high_own"],
                         "packed_high_own": o["high_own"], "solo_recovered": r["recovered"],
                         "packed_recovered": o["recovered"]})
    per_tile_nc = {s: sum(1 for v in per_tile.get(s, {}).values() if v and v.get("converged") is False)
                   for s in STRATA}
    return {"primary": primary, "per_tile_A50": per_tile, "per_tile_not_converged": per_tile_nc,
            "secondary": dict(secondary), "mogi": mogi,
            "reading": reading, "cross_talk": cross, "mislabel": mislabel(scores, strata_of),
            "median_d1_over_d3": float(np.median(ratio)) if ratio else None, "shares": shares,
            "placement": placement, "solo": solo,
            "label_note": "values between 0.25 and 1 mm read as below 1 mm, between 64 and 256 mm as above 64 mm; "
                          "both are extrapolations, never measured amplitudes"}


def placement_shares(schedules, design, tiles_of):
    """Per stratum: injections dropped after MAX_DRAWS draws ("placement not sampled by three sites" when the
    site rule or the cap rejected them), by rung, mechanism and footprint; rejected draws by reason; injections
    placed although occupied at every passing draw."""
    out = {}
    for s in STRATA:
        tiles = [t for t in tiles_of[s] if t in schedules]
        n = sum(1 for t in tiles for i in design["injections"][t] if i["role"] == "main")
        drop = [d for t in tiles for d in schedules[t]["dropped"] if d["d3_mm"]]
        rej = collections.Counter()
        for t in tiles:
            rej.update(schedules[t]["rejected_draws"])
        out[s] = {"designed": n, "dropped": len(drop), "dropped_share": (len(drop) / n) if n else None,
                  "dropped_by_rung": dict(collections.Counter("%g" % d["d3_mm"] for d in drop)),
                  "dropped_by_geometry": dict(collections.Counter(d["cell"]["geometry"] for d in drop)),
                  "dropped_by_footprint": dict(collections.Counter(d["cell"]["footprint"] for d in drop)),
                  "rejected_draws": dict(rej),
                  "placed_occupied": sum(schedules[t]["occupied_at_placement"] for t in tiles)}
    return out


def controls_summary(scores):
    out = collections.defaultdict(lambda: {"n": 0, "high_own": 0, "surviving": 0})
    for r in scores:
        if r.get("job") != "control":
            continue
        o = out[r.get("control")]
        o["n"] += 1
        o["high_own"] += int(bool(r["high_own"]))
        o["surviving"] += int(bool(r.get("surviving")))
    return {k: dict(v, false_positive_path=v["surviving"] > 0.5 * v["n"]) for k, v in out.items()}


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def design_inputs():
    tab = _load(lg.TILE_FILE)["tiles"]
    evaluation = _load(RESULTS_T021)["evaluation"]["tiles"]
    stage_b = set(_load(sb.DESIGN_FILE)["tiles"])
    return tab, evaluation, stage_b


def cmd_classes(a):
    tab, ev, stage_b = design_inputs()
    st = load_stations(a.quality)
    cl = tile_classes(tab, ev, st, stage_b)
    print(json.dumps({"classes": class_table(cl), "drawn": draw_tiles(cl),
                      "smoke_candidates": smoke_candidates(tab, cl)[:5]}, indent=1))


def cmd_design(a):
    tab, ev, stage_b = design_inputs()
    st = load_stations(a.quality)
    d = build_design(tab, ev, st, stage_b, a.seed)
    d["inputs_sha256"] = {"tiles": lk.sha256_file(lg.TILE_FILE), "stageB_design": lk.sha256_file(sb.DESIGN_FILE),
                          "T021_results": lk.sha256_file(RESULTS_T021),
                          "quality": lk.sha256_file(a.quality or runner.QUALITY)}
    out = a.out or DESIGN_FILE
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=0, sort_keys=True, default=runner._json_default)
        f.write("\n")
    print(json.dumps({"classes": d["classes"], "drawn": d["drawn"], "controls": d["control_tiles"],
                      "injections": {t: len(v) for t, v in d["injections"].items()}}, indent=1))


def first_draw_runs(tid, t, specs, controls, st, cutoff=lock.LOCK_MJD):
    """Runs of a tile from the first passing draw of every injection on metadata alone (no data shares, no
    occupancy): the input of the design-time estimate."""
    names_in = np.flatnonzero(lg.in_box(st.lat, st.lon, t["ext"]))
    sub = st.subset(names_in)
    ts = TileStations.__new__(TileStations)
    ts.st, ts.sites = sub, ns.Sites(sub.lat, sub.lon, SITE_KM)
    ts.site_of = ts.sites.site_of_station
    ts.site_has_data = lambda members, lo, hi: True
    cand = sb.centre_candidates(sub, t["core"])
    placed = []
    for spec in specs:
        rng = sb._rng(SEED_T022, "draw", spec["id"])
        for _ in range(MAX_DRAWS):
            c = draw_candidate(rng, ts, cand, spec["cell"], cutoff)
            if c is None:
                break
            inj, why = evaluate_draw(ts, c, spec["d3_mm"])
            if not why:
                placed.append(_finish(spec, inj, 0, {}, False))
                break
    runs = pack_tile(tid, placed, t["K"])
    if t["stratum"] in ("S1", "S2"):
        r = solo_run(tid, placed)
        runs += [r] if r else []
    z = zero_check_run(tid, placed)
    runs += [z] if z else []
    if controls:
        runs += control_runs(tid, controls, t["K"])
    return runs


def cmd_estimate(a):
    d = load_design(a.design)
    root = a.root or RUN_ROOT
    per_tile, base_s, source = {}, {}, {}
    cache_path = os.path.join(ESTIMATE_CACHE, "first_draws_%s.json" % lk.sha256_file(a.design)[:16])
    cached = _load(cache_path) if os.path.exists(cache_path) else {}
    st = None
    for tid in d["tile_order"]:
        t = d["tiles"][tid]
        sp = os.path.join(root, tid, "schedule.json")
        if os.path.exists(sp):
            runs = _load(sp)["runs"]
            source[tid] = "schedule"
        else:
            if tid not in cached:
                st = st if st is not None else load_stations()
                cached[tid] = first_draw_runs(tid, t, d["injections"][tid], d["controls"].get(tid), st)
            runs = cached[tid]
            source[tid] = "first draws (metadata)"
        bp = os.path.join(root, tid, "baseline.json")
        if os.path.exists(bp):
            base_s[tid] = sum(_load(bp)["seconds"].values())
        per_tile[tid] = (t["stratum"], t["input_stations"], t["stations_counted"], runs)
    write_json(cache_path, cached)
    est = estimate_tiles(per_tile, base_s)
    kept, steps, final = apply_drop_rule(per_tile, PRE_RUN_LIMIT_H, base_s)
    by_tile = {t: round((2 * (base_s.get(t) or model_baseline_s(n, c)) + sum(model_run_s(n, c, run_touched_count(r, n))
                                                                          for r in runs)) / 3600.0, 2)
               for t, (s, n, c, runs) in per_tile.items()}
    print(json.dumps({"estimate": est, "runs": {t: len(v[3]) for t, v in per_tile.items()}, "hours_by_tile": by_tile,
                      "drop_rule_steps": steps, "after_rule": final, "source": collections.Counter(source.values())},
                     indent=1))


def cmd_baseline(a):
    ctx = context_from_args(a)
    out = run_baseline(ctx)
    if out.get("equals_stage_a") is False:
        raise SystemExit("%s: baseline episodes differ from T021 stage A" % ctx.tid)
    print(json.dumps({k: round(v, 1) for k, v in out["seconds"].items()}, indent=1))


def smoke_specs(ctx, n):
    """A few injections of the smoke tile: the first thrust or strike-slip injection of each ladder third
    (S1/S2 rotation), up to n - 1, and one zero injection."""
    specs = tile_injections(ctx.tid, 0, "S1")
    pick = []
    for name in THIRD_NAMES:
        for s in specs:
            if s["role"] == "main" and s["third"] == name and s["cell"]["geometry"] in READING_GEOMETRIES:
                pick.append(s)
                break
    pick = pick[:max(1, n - 1)]
    return pick + [s for s in specs if s["role"] == "zero"][:1]


def cmd_schedule(a):
    ctx = context_from_args(a)
    base = _load(ctx.path("baseline.json"))
    if ctx.smoke:
        specs, controls, strat, solo = smoke_specs(ctx, a.smoke_injections), None, "smoke", True
    else:
        d = load_design(a.design)
        specs, controls = d["injections"][ctx.tid], d["controls"].get(ctx.tid)
        strat, solo = d["tiles"][ctx.tid]["stratum"], None
    t = time.time()
    sched = build_schedule(ctx, specs, controls, strat, base, solo=solo)
    sched["seconds"] = time.time() - t
    path = ctx.path("schedule.json")
    write_json(path, sched)
    sha = schedule_sha(path)
    sb._progress(ctx, "schedule sha256 %s: %d placed, %d dropped, %d runs, rejected %s, %.0f s"
                 % (sha, sched["placed"], len(sched["dropped"]), len(sched["runs"]),
                    json.dumps(sched["rejected_draws"]), sched["seconds"]))
    print(json.dumps({"sha256": sha, "placed": sched["placed"], "dropped": len(sched["dropped"]),
                      "runs": len(sched["runs"]), "rejected_draws": sched["rejected_draws"],
                      "occupied_at_placement": sched["occupied_at_placement"],
                      "seconds": round(sched["seconds"], 1)}, indent=1))


def plan_path(root):
    return os.path.join(root, "plan.json")


def cmd_plan(a):
    d = load_design(a.design)
    root = a.root or RUN_ROOT
    per_tile, base_s, shas = {}, {}, {}
    for tid in d["tile_order"]:
        sp = os.path.join(root, tid, "schedule.json")
        if not os.path.exists(sp):
            raise SystemExit("schedule of %s missing; the plan needs every schedule" % tid)
        shas[tid] = schedule_sha(sp)
        base_s[tid] = sum(_load(os.path.join(root, tid, "baseline.json"))["seconds"].values())
        t = d["tiles"][tid]
        per_tile[tid] = (t["stratum"], t["input_stations"], t["stations_counted"], _load(sp)["runs"])
    est = estimate_tiles(per_tile, base_s)
    kept, steps, final = apply_drop_rule(per_tile, PRE_RUN_LIMIT_H, base_s)
    plan = {"schedules_sha256": shas, "estimate_before_rule": est, "drop_rule_steps": steps,
            "estimate": final, "tiles": [t for t in d["tile_order"] if t in kept],
            "dropped_tiles": [t for t in d["tile_order"] if t not in kept],
            "runs": {t: [r["run_id"] for r in kept[t][3]] for t in kept},
            "dropped_injections": {t: sorted({i["id"] for r in per_tile[t][3] for i in r["injections"]}
                                             - {i["id"] for r in kept[t][3] for i in r["injections"]})
                                   for t in kept}}
    write_json(plan_path(root), plan)
    print(json.dumps({"estimate_h": final["total_hours"], "with_margin_h": final["with_margin_hours"],
                      "limit_h": PRE_RUN_LIMIT_H, "steps": steps, "tiles": len(plan["tiles"]),
                      "plan_sha256": lk.sha256_file(plan_path(root))}, indent=1))


def planned_runs(ctx, root, smoke):
    sched = _load(ctx.path("schedule.json"))
    if smoke:
        return sched["runs"]
    plan = _load(plan_path(root))
    if ctx.tid not in plan["runs"]:
        return []
    keep = set(plan["runs"][ctx.tid])
    drop = set(plan["dropped_injections"].get(ctx.tid, []))
    out = []
    for r in sched["runs"]:
        if r["run_id"] in keep:
            out.append(dict(r, injections=[i for i in r["injections"] if i["id"] not in drop]))
    return out


def cmd_inject(a):
    ctx = context_from_args(a)
    root = a.root or (TMP_ROOT if ctx.smoke else RUN_ROOT)
    base = _load(ctx.path("baseline.json"))
    runs = planned_runs(ctx, root, ctx.smoke)
    if a.runs:
        want = set(a.runs.split(","))
        runs = [r for r in runs if r["run_id"] in want]
    if a.max_runs:
        runs = runs[:a.max_runs]
    if runs and not os.path.exists(os.path.join(ctx.base_station, "d2", "station_stage.json")):
        rebuild_baseline(ctx, base)
    pos = sb.tile_positions(ctx)
    deadline = None
    if a.deadline:
        deadline = float(a.deadline)
    for r in runs:
        if deadline is not None and time.time() > deadline:
            sb._progress(ctx, "hard stop reached before %s" % r["run_id"])
            print("hard stop", flush=True)
            return 5
        res = run_with_retry(ctx, r, pos, base)
        if res:
            print(r["run_id"], json.dumps({k: round(v, 1) for k, v in res["seconds"].items()}),
                  "FAILURE: " + res["technical_failure"] if res.get("technical_failure") else "", flush=True)
    if a.clean:
        clean_tile(ctx)
    return 0


def clean_tile(ctx):
    if os.path.exists(sb._dirty_path(ctx)):
        raise SystemExit("an injected run of %s did not finish; not cleaned" % ctx.tid)
    for d in (ctx.work_station, ctx.base_station, ctx.overlay, ctx.path("network_run"), ctx.path("network_base")):
        if os.path.exists(d):
            shutil.rmtree(d)


def cmd_score(a):
    ctx = context_from_args(a)
    sched = _load(ctx.path("schedule.json"))
    with ctx.cutoff():
        refs = lg.Refs.load(ctx.end_mjd)
        scores, runs = score_tile(ctx, sched, refs)
    write_json(ctx.path("scores.json"), {"scores": scores, "runs": runs})
    main = [s for s in scores if s.get("role") == "main"]
    print(json.dumps({"injections": len(scores), "main": len(main),
                      "recovered": sum(s["recovered"] for s in main), "high_own": sum(s["high_own"] for s in main),
                      "occupied": sum(s["occupied"] for s in main),
                      "zero_high_own": sum(s["high_own"] for s in scores if s.get("role") == "zero"),
                      "technical_failures": [k for k, v in runs.items() if v.get("technical_failure")],
                      "v_max": max((v["value_disturbance"]["v"] for v in runs.values() if "value_disturbance" in v),
                                   default=None)}, indent=1))


def completed_tiles(design, root):
    """Tiles whose planned runs all have results and that were scored, per stratum."""
    plan = _load(plan_path(root))
    out = collections.defaultdict(list)
    for tid in plan["tiles"]:
        res = [os.path.join(root, tid, "results", r + ".json") for r in plan["runs"][tid]]
        if all(os.path.exists(p) for p in res) and os.path.exists(os.path.join(root, tid, "scores.json")):
            out[design["tiles"][tid]["stratum"]].append(tid)
    return dict(out)


def cmd_fit(a):
    d = load_design(a.design)
    root = a.root or RUN_ROOT
    completed = completed_tiles(d, root)
    scores = []
    for s in STRATA:
        for tid in completed.get(s, []):
            scores += _load(os.path.join(root, tid, "scores.json"))["scores"]
    schedules = {t: _load(os.path.join(root, t, "schedule.json")) for v in completed.values() for t in v}
    fit = fit_all(scores, d, completed, a.boot, schedules)
    fit["controls"] = controls_summary(scores)
    fit["completed_tiles"] = completed
    fit["dropped_tiles"] = [t for t in d["tile_order"] if t not in {x for v in completed.values() for x in v}]
    write_json(os.path.join(root, "T022_fit.json"), fit)
    print(json.dumps({"reading": fit["reading"], "cross_talk": fit["cross_talk"]}, indent=1, default=str))


def expected_inputs(head):
    return {"test": "T022", "written_at_commit": head, "p_commit": t20.P_COMMIT,
            "p_frozen_paths": list(t20.P_FROZEN_PATHS), "p_frozen_sha256": p_frozen_hashes(),
            "prereg": PREREG_MD, "prereg_sha256": lk.sha256_file(os.path.join(REPO, PREREG_MD)),
            "code_sha256": code_hashes(), "module_sha256": module_hashes(),
            "execution": lg.execution(), "settings": design_settings(), "files": registered_files(),
            "run_root": rel_path(RUN_ROOT)}


def cmd_inputs(a):
    code, head, _ = lk._git(REPO, "rev-parse", "HEAD")
    if code != 0:
        raise SystemExit("git rev-parse failed")
    if not os.path.exists(os.path.join(REPO, PREREG_MD)):
        raise SystemExit("%s missing: the inputs file binds the pre-registration" % PREREG_MD)
    out = a.out or os.path.join(REPO, PREREG_INPUTS)
    write_json(out, expected_inputs(head.strip()))
    print(out)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def where(p):
        cache.add_options(p)
        g = p.add_mutually_exclusive_group()
        g.add_argument("--tile", help="T022 tile (refused until the registration gate passes)")
        g.add_argument("--smoke", help="development tile for a smoke (output under %s)" % TMP_ROOT)
        p.add_argument("--root", help="output root (default %s; smoke: %s)" % (RUN_ROOT, TMP_ROOT))
        p.add_argument("--design", default=DESIGN_FILE)

    p = sub.add_parser("classes")
    p.add_argument("--quality", default=runner.QUALITY)
    p = sub.add_parser("design")
    p.add_argument("--out")
    p.add_argument("--quality", default=runner.QUALITY)
    p.add_argument("--seed", type=int, default=SEED_T022)
    p = sub.add_parser("estimate")
    p.add_argument("--design", default=DESIGN_FILE)
    p.add_argument("--root")
    p = sub.add_parser("baseline")
    where(p)
    p = sub.add_parser("schedule")
    where(p)
    p.add_argument("--smoke-injections", type=int, default=4)
    p = sub.add_parser("plan")
    p.add_argument("--design", default=DESIGN_FILE)
    p.add_argument("--root")
    p = sub.add_parser("inject")
    where(p)
    p.add_argument("--runs", help="comma-separated run ids (default: all planned runs of the tile)")
    p.add_argument("--max-runs", type=int)
    p.add_argument("--deadline", help="epoch seconds of the hard stop (set by the driver)")
    p.add_argument("--clean", action="store_true", help="afterwards delete the tile's overlay and station outputs")
    p = sub.add_parser("score")
    where(p)
    p = sub.add_parser("fit")
    p.add_argument("--design", default=DESIGN_FILE)
    p.add_argument("--root")
    p.add_argument("--boot", type=int, default=BOOT)
    p = sub.add_parser("inputs")
    p.add_argument("--out")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    return {"classes": cmd_classes, "design": cmd_design, "estimate": cmd_estimate, "baseline": cmd_baseline,
            "schedule": cmd_schedule, "plan": cmd_plan, "inject": cmd_inject, "score": cmd_score, "fit": cmd_fit,
            "inputs": cmd_inputs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
