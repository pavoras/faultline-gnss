"""Line A variant P on fresh regions: ledger T020, pre-registration
`prereg/T020_fresh_regions.md`.

Variant P (seasonal scaling in both layers and the tier-2 rules R, decision
D025) is applied unchanged to five regions that were not used to build it:
Guerrero/Oaxaca, Hikurangi, Alaska (Cook Inlet), Boso/Kanto and a fifth,
quiet region in the central United States. Every module that P consists of
must be identical to the frozen code commit P_COMMIT; the run refuses
otherwise. Only the evaluation (season check, span coverage, paired recall)
is new; it reads P's top-K episodes and does not change them.

Subcommands
  stations  write the station lists, K and the pass choice per region from
            the station quality table (metadata only: station positions,
            dates and day counts before 2019-01-01).
  inputs    write the inputs file (default `prereg/T020_inputs.json`): the
            code commit (HEAD, with src/ and scripts/ clean), the frozen P
            commit, the settings of P, the regions, K, passes, the
            known-event lists split into the scored and the descriptive
            entries, the criteria, the commands, the output folder, the run
            log and the sha256 of every input file.
  run       the check, once. Every invocation is appended to an append-only
            run log (RUN_LOG). Refuses unless both pre-registration files are
            committed in ancestors of HEAD, the working tree is clean, src/ and
            scripts/ equal the registered code commit, P's modules equal
            P_COMMIT, HEAD is pushed, every registered setting, command and
            file matches, enough disk space is free, the run log holds no
            result and the output folder does not exist. Then per region the
            station stage (data before 2019-01-01) and the network stage of P
            (lags 3, 7, 14, 30), the tier-2 ranking with the rules R, and the
            evaluation (C1, span coverage, recall per lag, outcome). The run
            log's result line (with the sha256 of the result files) is written
            before the result files; the capped summary is printed only when
            everything is computed.
  smoke     the ranking and evaluation on ONE TUNING region (data before
            2018-01-01, the T018 lists and K), optionally reusing an existing
            station-stage and network-stage output of P, into a new folder
            under SMOKE_ROOT, where its summary and evaluation are kept.
            Refuses the fresh regions.

Locked hold-out: no station data dated 2019-01-01 or later are read (the
station stage reads through `faultline.lock` with `--end 2019-01-01`; the
network stage and the ranking refuse grids that reach that day). Within this
script the tier-2 module's date limit is raised from 2018-01-01 to exactly
2019-01-01 (`lock_cutoff`), never further. Known-event rows starting on or
after 2019-01-01 are skipped before any field other than the start date is
interpreted; rows ending on or after that day are not scored. No earthquake
catalogue is read; earthquake episodes are recognised by the NGL step list's
code-2 entries before 2019-01-01.
"""
import argparse
import collections
import contextlib
import csv
import datetime as dt
import hashlib
import json
import math
import multiprocessing
import os
import re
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
from faultline import seasonal as se  # noqa: E402
from faultline import tier2 as t2  # noqa: E402
from faultline.io_ngl import date_to_mjd  # noqa: E402
import lineA_tier2 as runner  # noqa: E402   (network-run reader, ring configuration, steps and quality paths)
import lineA_T019 as t19  # noqa: E402   (P's options and network flags, episode description)

PREREG_MD = "prereg/T020_fresh_regions.md"
PREREG_INPUTS = "prereg/T020_inputs.json"
P_COMMIT = "2a2c17d501a04a30e7b3977f44965bdd126a3ed6"
P_FROZEN_PATHS = ("src", "scripts/lineA_station_stage.py", "scripts/lineA_network_stage.py",
                  "scripts/lineA_tier2.py", "scripts/lineA_T019.py", "scripts/lineA_inject_rank.py")
EXPERIMENT = os.path.join(REPO, "experiments", "T020_fresh")
K_FILE = os.path.join(EXPERIMENT, "k_values.json")
CATALOGUE_DIR = r"D:\Faultline\raw\catalogues\T020"
OUT = r"D:\Faultline\runs\T020_fresh"
RUN_LOG = r"D:\Faultline\runs\T020_fresh.runlog.jsonl"
SMOKE_ROOT = r"D:\Faultline\runs\T020_smoke"
END_DATE = "2019-01-01"                                 # the lock date itself: data strictly before it
DISK_MIN_GB = 25.0

REGIONS = {                                             # lat_min, lat_max, lon_min, lon_max (boxes.csv of the lists)
    "guerrero_oaxaca": (15.5, 18.5, -102.0, -95.0),
    "hikurangi": (-42.5, -37.5, 173.5, 179.5),
    "alaska": (58.0, 62.5, -155.0, -146.0),
    "boso": (34.0, 36.0, 139.5, 141.5),
    "central_us_control": (41.0, 46.0, -98.0, -91.0),
}
CATALOGUES = {"guerrero_oaxaca": "guerrero_oaxaca.csv", "hikurangi": "hikurangi.csv", "boso": "boso.csv",
              "alaska": None, "central_us_control": None}
CATALOGUE_FILES = ("boxes.csv", "README.md", "T020_all_full.csv")   # bound by sha256, not read by the run
WINDOWS = {"guerrero_oaxaca": ("1997-01-01", "2018-12-31"),          # catalogue-complete windows of the sources
           "hikurangi": ("2002-01-01", "2010-12-31"),
           "boso": ("1996-01-01", "2018-12-31")}
LOCATION_KM = {"guerrero_oaxaca": 100.0, "hikurangi": 60.0, "boso": 50.0}   # added to patch_km
SOUTH = ("hikurangi",)
WINTER_NORTH = (11, 12, 1, 2, 3)
WINTER_SOUTH = (5, 6, 7, 8, 9)
PASSES = {"guerrero_oaxaca": ("A", "B"), "hikurangi": ("A",), "alaska": ("A", "B"), "boso": ("A", "B"),
          "central_us_control": ("A", "B")}
RING_KM = (400.0, 1500.0)
PASS_B_MIN_RING_STATIONS = 50
RANK_ORDER = ("central_us_control", "hikurangi", "guerrero_oaxaca", "boso", "alaska")

LAGS = (3, 7, 14, 30)
PRIMARY_LAGS = (3, 7, 14)
SEASONAL_MAX_LAG = t19.SEASONAL_MAX_LAG
OPTIONS_P = t19.RULES_R
NETWORK_FLAGS_P = t19.NETWORK_FLAGS["site+region"]
CAP = t19.CAP
PROCESSES = 4
THREADS = 4

SEASON_WINDOW_MONTHS = 5
SEASON_TOLERANCE = 0.05                 # over the null quantile; set on the tuning regions thinned to the fresh K
SEASON_NULL_DRAWS = 4000
SEASON_NULL_QUANTILE = 0.95
SEASON_NULL_SEED = 20200
SEASON_MIN_EPISODES = 10
SEASON_MIN_TOTAL = 120                  # distinct episodes over the included regions; below: not testable
SEASON_JOIN_KM = t2.MATCH_KM
C1_FAIL_LAGS_NOT_CONFIRMED = 2
SATURATION_MAX = 0.5
COVER_NORM_MAX = 0.5
ABOVE_CAP_MAX = 0.10
COVER_FLAGGED_MAX_SHARE = 0.25
LAG30_MIN_UNFLAGGED_SHARE = 0.5
RECALL_MIN_PAIRED = 5
RECALL_MIN_SHIFTS = 6
RECALL_MIN_DISTINCT = 3
RECALL_PASS_LAGS = 2
OVERLAP_TOL_DAYS = t2.CATALOGUE_TOL_DAYS
NY_DAYS = ("12-15", "12-30", "01-15")
NY_MIN_ABS_Z = 0.1

CRITERIA = {
    "stream_flags": {
        "rule": "a stream (region, lag, pass, statistic) is flagged at K if tier 2 flags it (fewer than K episodes "
                "or u_K at the floor), if in a region with scored entries at the lag the mean of its 11 paired "
                "recalls at K (true dates and the 10 shifts, earthquake episodes removed) exceeds 0.5, or if its "
                "top-K episodes cover more than 0.5 of the most they could cover (the union of their detection "
                "spans over min(grid span, K (2 lag + 91) days)) or more than 0.10 K of them lie above the merge "
                "cap (span 2 lag + 90 days or extent 600 km)",
        "saturation_max": SATURATION_MAX, "cover_norm_max": COVER_NORM_MAX, "above_cap_max_share_of_K": ABOVE_CAP_MAX,
        "primary_lags": "flagged streams of lags 3, 7, 14 are left out of the recall test only",
        "lag_30": "lag 30 is kept only if at least half of its streams are unflagged and C1, computed on its "
                  "unflagged streams, is judged and holds at lag 30; otherwise it is dropped; it never enters the "
                  "outcome"},
    "C1": {"lags": list(LAGS), "window_months": SEASON_WINDOW_MONTHS, "tolerance": SEASON_TOLERANCE,
           "null_draws": SEASON_NULL_DRAWS, "null_quantile": SEASON_NULL_QUANTILE, "null_seed": SEASON_NULL_SEED,
           "min_episodes_per_region": SEASON_MIN_EPISODES, "min_episodes_total": SEASON_MIN_TOTAL,
           "join_km": SEASON_JOIN_KM,
           "rule": "per region and lag, the top-K episodes of all its streams (lag 30: unflagged streams) are "
                   "joined into distinct episodes where their detection spans overlap in time and two of their "
                   "footprint sites lie within 100 km; E_r = the largest excess, over the 12 windows of 5 "
                   "consecutive calendar months, of the share of distinct-episode peaks in the window over the "
                   "share of the region's grid times in it. Per lag, S = the mean of E_r over the regions with at "
                   "least 10 distinct episodes, weighted by their numbers n_r. C1 holds if S <= q + 0.05, q = the "
                   "95 % quantile of S when every included region's n_r peaks are drawn uniformly from its grid "
                   "times (4000 joint draws, fixed seeds). C1 is not testable at a lag if the included regions "
                   "hold fewer than 120 distinct episodes",
           "consequence": "a primary lag that fails C1 is excluded; 'P not confirmed' if 2 or more primary lags "
                          "fail; a primary lag where C1 is not testable gives at most 'P partly confirmed'"},
    "coverage": {"lags": list(PRIMARY_LAGS), "flagged_max_share": COVER_FLAGGED_MAX_SHARE,
                 "rule": "per primary lag, at most a quarter of the streams (all regions and passes) may carry the "
                         "coverage flag; otherwise the outcome is at most 'P partly confirmed'"},
    "recall": {"lags": list(PRIMARY_LAGS), "regions": sorted(WINDOWS), "min_paired": RECALL_MIN_PAIRED,
               "min_shifts": RECALL_MIN_SHIFTS, "overlap_tol_days": OVERLAP_TOL_DAYS,
               "scored_entries": "firm, inside the region's window, and lasting at most 2 lag + 90 days",
               "copies": "a shifted copy (whole calendar years, -5 to +5) is used only if it lies inside the "
                         "region's window and its date range widened by 5 days overlaps no listed row of the "
                         "region (any confidence) whose match zone (100 km + patch_km) meets its own",
               "episodes": "top-K episodes with an NGL code-2 step at a footprint station inside their matching "
                           "span are removed (judged version); the raw version is printed",
               "rule": "per lag and shift y, over the unflagged streams of the regions with scored entries: the "
                       "entries eligible at both the true and the shifted date with a usable copy form the paired "
                       "set; H_y = matched at the true date, C_y = copies matched, within the paired set; a shift "
                       "is usable if the summed per-region maximum (over streams) of the paired set is >= 5; the "
                       "lag is judged if >= 6 shifts are usable, and passes if H_y > C_y at every usable shift "
                       "and at least 3 distinct scored entries are matched at their true dates. Lag 30 is described "
                       "only"},
    "outcome": {"rule": "'P not confirmed' if C1 fails at 2 or more primary lags; 'P confirmed' if C1 is "
                        "testable and holds at every primary lag, coverage holds at every primary lag and recall "
                        "passes at >= 2 primary lags; otherwise 'P partly confirmed' with the failing parts named (a "
                        "recall that is not shown, or not testable, and a C1 that is not testable give at most "
                        "'partly')",
                "partly_permits": "a full-network run with P at the primary lags that did not fail C1, reported "
                                  "as a described census of top episodes only: no stream, episode or list is "
                                  "called a detection or a candidate, and any later claim needs its own "
                                  "registered check",
                "recall_pass_lags": RECALL_PASS_LAGS, "c1_fail_lags_not_confirmed": C1_FAIL_LAGS_NOT_CONFIRMED},
    "described_only": ["descriptive entries (weak, outside the window, longer than 2 lag + 90 days)",
                       "tier-2's own unpaired recall and baseline", "per-region recall", "recall with earthquake "
                       "episodes kept", "pooled winter share (hemisphere winters)", "lag-30 recall",
                       "episode classes per region (artefact, earthquake, unexplained, matched)",
                       "New Year factor quotient of layer 1 relative to the unscaled field (A0)"],
}


# ---------------------------------------------------------------------------
# the date limit of the tier-2 module
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def lock_cutoff():
    """Within the block, the tier-2 module's date limit is the data lock (2019-01-01) instead of 2018-01-01."""
    if date_to_mjd(dt.date.fromisoformat(END_DATE)) != lock.LOCK_MJD:
        raise lk.GateError("END_DATE differs from the data lock")
    old = t2.CUTOFF_MJD
    t2.CUTOFF_MJD = lock.LOCK_MJD
    try:
        yield
    finally:
        t2.CUTOFF_MJD = old


def check_p_frozen(commit, repo=None):
    """Refuse unless every module of P at `commit` equals P_COMMIT."""
    code, out, err = lk._git(repo or REPO, "diff", "--name-only", P_COMMIT, commit, "--", *P_FROZEN_PATHS)
    if code != 0:
        raise lk.GateError("git diff against the P commit failed: %s" % err)
    if out.strip():
        raise lk.GateError("P's modules changed since %s: %s" % (P_COMMIT[:7], out.replace("\n", ", ")))


# ---------------------------------------------------------------------------
# stations, K, passes (metadata only)
# ---------------------------------------------------------------------------

def station_list_path(region):
    return os.path.join(EXPERIMENT, "stations_%s.txt" % region)


def catalogue_path(region):
    name = CATALOGUES[region]
    return None if name is None else os.path.join(CATALOGUE_DIR, name)


def ring_stations(lat, lon, box):
    d = t2.km_to_box(lat, lon, box)
    return int(((d > RING_KM[0]) & (d <= RING_KM[1])).sum())


def passes_rule(n_ring):
    return ("A", "B") if n_ring >= PASS_B_MIN_RING_STATIONS else ("A",)


def station_table(quality):
    """Per region: station list, K and ring count from the quality table (under the lock cutoff)."""
    with lock_cutoff():
        names, lat, lon, first, end, years = t2.read_station_spans(quality)
        out = {}
        for region, box in REGIONS.items():
            n, sy, k = t2.region_k(lat, lon, first, end, years, box)
            out[region] = {"stations": t2.region_stations(names, lat, lon, box), "counted": n, "sy": sy, "K": k,
                           "ring": ring_stations(lat, lon, box)}
    return out


def cmd_stations(a):
    tab = station_table(a.quality)
    os.makedirs(EXPERIMENT, exist_ok=True)
    ks = {}
    for region, box in REGIONS.items():
        r = tab[region]
        if passes_rule(r["ring"]) != PASSES[region]:
            raise lk.GateError("%s: passes %s differ from the ring rule (%d stations)" % (region, PASSES[region],
                                                                                         r["ring"]))
        with open(station_list_path(region), "w", encoding="utf-8", newline="\n") as f:
            f.write("# T020 %s: stations with data before %s within %g km of the box %s\n"
                    % (region, END_DATE, t2.BUFFER_KM, ",".join("%g" % x for x in box)))
            f.write("\n".join(r["stations"]) + "\n")
        ks[region] = {"box": list(box), "stations_counted": r["counted"], "station_years": round(r["sy"], 3),
                      "K": r["K"], "k_values": list(t2.k_values(r["K"])), "input_stations": len(r["stations"]),
                      "ring_stations_400_1500_km": r["ring"], "passes": list(PASSES[region])}
        print("%-19s input stations %5d; ring %4d; K from %d stations, %.0f station-years: K = %d"
              % (region, len(r["stations"]), r["ring"], r["counted"], r["sy"], r["K"]))
    with open(K_FILE, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"rule": "K = max(%d, round(SY / %g)); SY = data years before %s of stations in the box with a "
                           "span of at least %g years; pass B if at least %d stations lie %g to %g km from the box"
                           % (t2.K_MIN, t2.SY_PER_K, END_DATE, t2.MIN_YEARS, PASS_B_MIN_RING_STATIONS, RING_KM[0],
                              RING_KM[1]),
                   "quality_sha256": lk.sha256_file(a.quality), "regions": ks}, f, indent=1)
        f.write("\n")


# ---------------------------------------------------------------------------
# known-event lists
# ---------------------------------------------------------------------------

_CONF = re.compile(r"\s*conf=(firm|weak);")


def confidence(source):
    m = _CONF.match(source)
    if not m:
        raise ValueError("source must start with 'conf=firm;' or 'conf=weak;': %r" % source[:40])
    return m.group(1)


def read_catalogue(path, region):
    """Known-event list of a fresh region (tier-2 columns; confidence as the `source` prefix).

    Rows starting on or after 2019-01-01 are skipped before any field other
    than the start date is interpreted; rows ending on or after it are listed
    and not used as entries (they still count as listed rows for the copy
    rule). An entry is in-window firm (a candidate for scoring) if it is firm
    and lies inside the region's catalogue-complete window; every other entry
    is descriptive (tier-2 'weak': matched in time only, anywhere in the box).
    patch_km is widened by the region's location uncertainty.
    Returns (entries, info); info["rows"] holds every row read (for the copy
    rule), the other keys the id lists."""
    w0, w1 = (date_to_mjd(dt.date.fromisoformat(x)) for x in WINDOWS[region])
    entries = []
    info = {"primary": [], "descriptive": [], "ends_after_lock": [], "skipped_after_lock": 0, "rows": []}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != t2.CATALOGUE_COLUMNS:
            raise ValueError("%s: columns must be %s" % (path, ",".join(t2.CATALOGUE_COLUMNS)))
        seen = set()
        for r in reader:
            start = date_to_mjd(dt.date.fromisoformat(r["start"]))
            if start >= lock.LOCK_MJD:
                info["skipped_after_lock"] += 1
                continue
            end = date_to_mjd(dt.date.fromisoformat(r["end"]))
            if end < start:
                raise ValueError("%s: entry %s ends before it starts" % (path, r["id"]))
            if r["id"] in seen:
                raise ValueError("%s: duplicate id %s" % (path, r["id"]))
            seen.add(r["id"])
            if r["tremor"] not in t2.TREMOR_VALUES:
                raise ValueError("%s: entry %s: tremor must be one of %s" % (path, r["id"], t2.TREMOR_VALUES))
            patch = float(r["patch_km"] or 0.0)
            if patch < 0:
                raise ValueError("%s: entry %s: negative patch_km" % (path, r["id"]))
            conf = confidence(r["source"])
            lat, lon = float(r["lat"]), (float(r["lon"]) + 180.0) % 360.0 - 180.0
            info["rows"].append({"id": r["id"], "start_mjd": start, "end_mjd": end, "lat": lat, "lon": lon,
                                 "patch_km": patch + LOCATION_KM[region]})
            if end >= lock.LOCK_MJD:
                info["ends_after_lock"].append(r["id"])
                continue
            primary = conf == "firm" and w0 <= start and end <= w1
            entries.append({"id": r["id"], "start_mjd": start, "end_mjd": end, "lat": lat, "lon": lon,
                            "patch_km": patch + LOCATION_KM[region], "kind": r["kind"], "tremor": r["tremor"],
                            "source": r["source"], "confidence": conf, "weak": not primary})
            info["primary" if primary else "descriptive"].append(r["id"])
    return entries, info


def window_mjd(region):
    if region not in WINDOWS:
        return None
    return tuple(date_to_mjd(dt.date.fromisoformat(x)) for x in WINDOWS[region])


def max_entry_days(lag, cap=CAP):
    return cap["span_lags"] * lag + cap["span_days"]


def scored_entries(entries, lag):
    """In-window firm entries lasting at most the merge cap's span (2 lag + 90 days)."""
    return [c for c in entries if not c.get("weak") and c["end_mjd"] - c["start_mjd"] <= max_entry_days(lag)]


def copy_usable(entries, years, rows, window, tol=OVERLAP_TOL_DAYS):
    """bool per entry: its copy shifted by `years` lies inside the window (if any) and overlaps, in time
    widened by `tol` days on both sides and in match zone (100 km + patch_km each), no listed row."""
    out = np.ones(len(entries), dtype=bool)
    if not entries:
        return out
    copies = t2.shift_catalogue(entries, years)
    rlat = np.array([r["lat"] for r in rows])
    rlon = np.array([r["lon"] for r in rows])
    rpatch = np.array([r["patch_km"] for r in rows])
    r0 = np.array([r["start_mjd"] for r in rows])
    r1 = np.array([r["end_mjd"] for r in rows])
    for j, c in enumerate(copies):
        if window is not None and (c["start_mjd"] < window[0] or c["end_mjd"] > window[1]):
            out[j] = False
            continue
        if not rows:
            continue
        timed = (c["start_mjd"] - tol <= r1 + tol) & (r0 - tol <= c["end_mjd"] + tol)
        if timed.any():
            d = ns.great_circle_km(rlat, rlon, c["lat"], c["lon"])
            out[j] = not bool((timed & (d <= 2 * t2.MATCH_KM + c["patch_km"] + rpatch)).any())
    return out


def catalogue_info():
    out = {}
    for region in REGIONS:
        if catalogue_path(region):
            info = dict(read_catalogue(catalogue_path(region), region)[1])
            info.pop("rows")
            out[region] = info
    return out


# ---------------------------------------------------------------------------
# commands and inputs
# ---------------------------------------------------------------------------

def stage_commands(region, out=None, end=END_DATE, station_list=None, box=None, passes=None):
    """The station-stage and network-stage (variant P, lags 3 to 30) commands of one region."""
    out = OUT if out is None else out
    station_out = os.path.join(out, region, "station")
    net_out = os.path.join(out, region, "network")
    st = [sys.executable, os.path.join(HERE, "lineA_station_stage.py"), "--out", station_out, "--kernel", "d2",
          "--stations", station_list or station_list_path(region), "--end", end, "--processes", str(PROCESSES)]
    box = REGIONS[region] if box is None else box
    nw = ([sys.executable, os.path.join(HERE, "lineA_network_stage.py"), "--run", os.path.join(station_out, "d2"),
           "--out", net_out, "--lags", ",".join(str(x) for x in LAGS),
           "--passes", ",".join(passes or PASSES[region]), "--threads", str(THREADS), "--processes", str(PROCESSES),
           "--ring-config", runner.RING_CONFIG, "--region=" + ",".join("%g" % x for x in box),
           "--seasonal-max-lag", str(SEASONAL_MAX_LAG)] + list(NETWORK_FLAGS_P))
    return st, nw


def registered_files():
    files = {"k_values": K_FILE, "quality": runner.QUALITY, "steps": runner.STEPS, "ring_config": runner.RING_CONFIG}
    for region in REGIONS:
        files["stations_" + region] = station_list_path(region)
        if catalogue_path(region):
            files["catalogue_" + region] = catalogue_path(region)
    for name in CATALOGUE_FILES:
        files["catalogue_" + name] = os.path.join(CATALOGUE_DIR, name)
    return files


def expected_inputs(head):
    with open(K_FILE, encoding="utf-8") as f:
        kv = json.load(f)
    with lock_cutoff():
        settings = t2.settings(OPTIONS_P)
    for key in ("regions", "lags", "primary_lags"):          # the tuning values; T020's are registered below
        settings.pop(key)
    return {"code_commit": head, "p_commit": P_COMMIT, "p_frozen_paths": list(P_FROZEN_PATHS),
            "settings": settings, "lags": list(LAGS), "primary_lags": list(PRIMARY_LAGS),
            "seasonal": t19.seasonal_settings(), "network_flags": list(NETWORK_FLAGS_P),
            "regions": {r: list(b) for r, b in REGIONS.items()},
            "K": {r: kv["regions"][r]["K"] for r in REGIONS},
            "passes": {r: list(p) for r, p in PASSES.items()},
            "pass_b_rule": {"ring_km": list(RING_KM), "min_stations": PASS_B_MIN_RING_STATIONS},
            "catalogues": {"windows": {r: list(w) for r, w in WINDOWS.items()}, "location_km": LOCATION_KM,
                           "max_entry_days": {str(lag): max_entry_days(lag) for lag in LAGS},
                           "entries": catalogue_info()},
            "criteria": CRITERIA,
            "commands": {r: [runner.portable(c) for c in stage_commands(r)] for r in REGIONS},
            "out": OUT, "run_log": RUN_LOG, "disk_min_gb": DISK_MIN_GB,
            "files": {k: {"path": p, "sha256": lk.sha256_file(p)} for k, p in sorted(registered_files().items())}}


def check_station_files():
    tab = station_table(runner.QUALITY)
    with open(K_FILE, encoding="utf-8") as f:
        kv = json.load(f)
    for region in REGIONS:
        if tab[region]["K"] != kv["regions"][region]["K"]:
            raise lk.GateError("K of %s differs from the K file; rerun `stations`" % region)
        if tab[region]["stations"] != runner.read_list(station_list_path(region)):
            raise lk.GateError("station list of %s differs from the quality table; rerun `stations`" % region)
        if passes_rule(tab[region]["ring"]) != PASSES[region]:
            raise lk.GateError("passes of %s differ from the ring rule" % region)


def cmd_inputs(a):
    head, clean = lk.code_state(REPO)
    if not clean:
        raise lk.GateError("src/ or scripts/ differ from HEAD; commit the code first")
    check_p_frozen(head)
    check_station_files()
    out = expected_inputs(head)
    path = a.path if os.path.isabs(a.path) else os.path.join(REPO, a.path)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print("wrote %s (code %s; %d files)" % (path, head[:7], len(out["files"])))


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
    free = shutil.disk_usage(os.path.splitdrive(path or OUT)[0] + os.sep).free / 1e9
    if free < need_gb:
        raise lk.GateError("%.1f GB free on the output drive, %.0f GB needed" % (free, need_gb))
    return free


# ---------------------------------------------------------------------------
# per-stream description (pure)
# ---------------------------------------------------------------------------

def winter_months(region):
    return WINTER_SOUTH if region in SOUTH else WINTER_NORTH


def months_of_mjd(mjd):
    days = np.asarray(mjd, dtype=np.int64).astype("timedelta64[D]") + np.datetime64("1858-11-17", "D")
    return days.astype("datetime64[M]").astype(np.int64) % 12 + 1


def grid_winter_share(grid, region):
    grid = np.asarray(grid)
    if len(grid) == 0:
        return None
    return float(np.isin(months_of_mjd(grid), winter_months(region)).mean())


def coverage(events, grid):
    """(days covered by the union of the episodes' detection spans, that over the grid span in days)."""
    iv = sorted((t19.ir.mjd(e["first_date"]), t19.ir.mjd(e["last_date"]) + 1) for e in events)
    total, cur = 0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur is not None:
                total += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur is not None:
        total += cur[1] - cur[0]
    span = int(grid[-1]) - int(grid[0]) + 1 if len(grid) else 0
    return int(total), (total / span if span > 0 else None)


def cover_capacity(k, lag, grid_days, cap=CAP):
    """The most days K capped episodes can cover: min(grid span, K (2 lag + 91))."""
    return min(grid_days, k * (cap["span_lags"] * lag + cap["span_days"] + 1))


def above_cap_any(events, lag, lat, lon, cap=CAP):
    """Episodes above the merge cap in span (detection days) or in footprint extent."""
    max_span = cap["span_lags"] * lag + cap["span_days"]
    cos_ext = math.cos(min(cap["extent_km"] / ns.EARTH_RADIUS_KM, math.pi)) - 1e-12
    xyz = t2._unit_vectors(lat, lon)
    n = 0
    for e in events:
        f = np.asarray(e["footprint"], dtype=np.int64)
        span = t19.ir.mjd(e["last_date"]) - t19.ir.mjd(e["first_date"])
        wide = len(f) > 1 and float((xyz[f] @ xyz[f].T).min()) < cos_ext
        n += bool(span > max_span or wide)
    return n


def row_extras(events, lag, lat, lon, grid, region, k):
    x = t19.episode_extras(events, lag, lat, lon)
    x["winter"] = int(sum(x["months"][m - 1] for m in winter_months(region)))
    x["winter_months"] = list(winter_months(region))
    x["cover_days"], x["cover_share"] = coverage(events, grid)
    x["grid_days"] = int(grid[-1]) - int(grid[0]) + 1 if len(grid) else 0
    cap_days = cover_capacity(k, lag, x["grid_days"])
    x["cover_norm"] = x["cover_days"] / cap_days if cap_days > 0 else None
    x["above_cap_any"] = above_cap_any(events, lag, lat, lon)
    x["grid_winter_share"] = grid_winter_share(grid, region)
    x["spans"] = [[t19.ir.mjd(e["first_date"]), t19.ir.mjd(e["last_date"]), t19.ir.mjd(e["peak_date"]),
                   [round(float(lat[s]), 4) for s in e["footprint"]], [round(float(lon[s]), 4) for s in e["footprint"]]]
                  for e in events]
    return x


# ---------------------------------------------------------------------------
# paired recall per stream (needs the network-run reader)
# ---------------------------------------------------------------------------

def earthquake_episode(e, lag, site_stations, steps2):
    """True if a code-2 step of a footprint station lies inside the episode's matching span."""
    lo = t19.ir.mjd(e["first_date"]) - t2.SPAN_FACTOR * lag
    hi = t19.ir.mjd(e["last_date"]) + t2.SPAN_FACTOR * lag
    stations = [st for s in e["footprint"] for st in site_stations[int(s)]]
    return t2._steps_in(stations, steps2, lo, hi)


def as_match_events(events, lag):
    return [{"span": (t19.ir.mjd(e["first_date"]) - t2.SPAN_FACTOR * lag,
                      t19.ir.mjd(e["last_date"]) + t2.SPAN_FACTOR * lag),
             "footprint": np.asarray(e["footprint"], dtype=np.int64)} for e in events]


def paired_counts(events, scored, copies, elig, elig_copy, usable, site_lat, site_lon, lag):
    """Per shift: the paired set size, the true-date matches and the copy matches within it; and the
    unpaired true-date recall."""
    ev = as_match_events(events, lag)
    if scored:
        m = t2.match_matrix(ev, scored, site_lat, site_lon)
        hit = m.any(axis=0) if m.size else np.zeros(len(scored), dtype=bool)
    else:
        hit = np.zeros(0, dtype=bool)
    out = {"eligible": int(elig.sum()), "matched": int((hit & elig).sum()), "by_shift": [],
           "matched_ids": [c["id"] for c, h, e in zip(scored, hit, elig) if h and e]}
    for y in t2.SHIFT_YEARS:
        paired = elig & elig_copy[y] & usable[y]
        if copies[y]:
            ms = t2.match_matrix(ev, copies[y], site_lat, site_lon)
            hc = ms.any(axis=0) if ms.size else np.zeros(len(scored), dtype=bool)
        else:
            hc = np.zeros(0, dtype=bool)
        out["by_shift"].append({"years": y, "paired": int(paired.sum()),
                                "true": int((hit & paired).sum()) if len(hit) else 0,
                                "copy": int((hc & paired).sum()) if len(hc) else 0})
    return out


def stream_recall(res, k, load, catalogue, rows_listed, window, steps2):
    """Add to every row of `res` the paired recall at K (judged version without earthquake episodes, and the
    raw version) and return the per-lag entry bookkeeping."""
    site_lat, site_lon, site_stations, centre_mask = load.sites()
    centres = np.flatnonzero(centre_mask)
    book = {}
    for lag in sorted({r["lag"] for r in res["rows"]}):
        grid = load.grid(lag)
        scored = scored_entries(catalogue or [], lag)
        copies = {y: t2.shift_catalogue(scored, y) for y in t2.SHIFT_YEARS}
        usable = {y: copy_usable(scored, y, rows_listed, window) for y in t2.SHIFT_YEARS}
        cache = {}
        book[str(lag)] = {"scored": [c["id"] for c in scored],
                          "usable_copies": {str(y): int(u.sum()) for y, u in usable.items()}}
        for row in res["rows"]:
            if row["lag"] != lag:
                continue
            entry = row["by_k"][str(k)]
            events = entry.get("events", [])
            eq = [earthquake_episode(e, lag, site_stations, steps2) for e in events]
            row["extras"]["earthquake_episodes"] = int(sum(eq))
            if not scored:
                continue
            key = (row["pass"], row["stream"][-1])
            if key not in cache:
                vrows = load.valid(lag, row["pass"], key[1], centres)
                cache[key] = (t2.eligible(scored, lag, grid, vrows, centres, site_lat, site_lon),
                              {y: t2.eligible(c, lag, grid, vrows, centres, site_lat, site_lon)
                               for y, c in copies.items()})
            elig, elig_copy = cache[key]
            kept = [e for e, q in zip(events, eq) if not q]
            row["t20"] = {"judged": paired_counts(kept, scored, copies, elig, elig_copy, usable, site_lat,
                                                  site_lon, lag),
                          "raw": paired_counts(events, scored, copies, elig, elig_copy, usable, site_lat,
                                               site_lon, lag)}
    return book


# ---------------------------------------------------------------------------
# flags, criteria and outcome (pure)
# ---------------------------------------------------------------------------

def at_k(row, k):
    return row["by_k"][str(k)]


def stream_rows(res, lags=None):
    return {(r["lag"], r["pass"], r["stream"]): r for r in res["rows"] if lags is None or r["lag"] in lags}


def paired_mean(t):
    """Mean of the true-date recall and the 10 paired copy recalls (None if none is defined)."""
    vals = []
    if t["eligible"]:
        vals.append(t["matched"] / t["eligible"])
    vals += [b["copy"] / b["paired"] for b in t["by_shift"] if b["paired"]]
    return float(np.mean(vals)) if vals else None


def stream_flags(row, k):
    e, x = at_k(row, k), row["extras"]
    flags = []
    if e.get("flagged"):
        flags.append("short_or_floor")
    t = row.get("t20")
    if t is not None:
        mean = paired_mean(t["judged"])
        if mean is not None and mean > SATURATION_MAX:
            flags.append("saturated")
    if (x["cover_norm"] is not None and x["cover_norm"] > COVER_NORM_MAX) or x["above_cap_any"] > ABOVE_CAP_MAX * k:
        flags.append("coverage")
    return flags


def all_flags(results, K):
    return {(region, lag, pas, stream): stream_flags(row, K[region])
            for region, res in results.items() for (lag, pas, stream), row in stream_rows(res).items()}


def distinct_peaks(spans, join_km=SEASON_JOIN_KM):
    """Peaks of the distinct episodes. Episodes [first, last, peak(, footprint lats, footprint lons)] are
    joined (transitively) where their detection spans overlap in time and, if footprints are given, two of
    their footprint sites lie within `join_km`; the peak of a joined episode is the median of its members'
    peaks. Returned in time order."""
    n = len(spans)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    xyz = [t2._unit_vectors(np.asarray(s[3], dtype=float), np.asarray(s[4], dtype=float)) if len(s) > 3 and len(s[3])
           else None for s in spans]
    cos_j = math.cos(join_km / ns.EARTH_RADIUS_KM)
    order = sorted(range(n), key=lambda i: (spans[i][0], spans[i][1]))
    for a, i in enumerate(order):
        for j in order[a + 1:]:
            if spans[j][0] > spans[i][1]:
                break
            if find(i) == find(j):
                continue
            if xyz[i] is None or xyz[j] is None or float((xyz[i] @ xyz[j].T).max()) >= cos_j:
                parent[find(j)] = find(i)
    groups = collections.defaultdict(list)
    for i in range(n):
        groups[find(i)].append(spans[i][2])
    return sorted(int(np.median(p)) for p in groups.values())


def _window_masks(width=SEASON_WINDOW_MONTHS):
    return np.array([[((m - s) % 12) < width for m in range(12)] for s in range(12)])   # (start, month)


def season_excess(months, grid_months, width=SEASON_WINDOW_MONTHS):
    """(max, min, start month of the max) over the 12 windows of `width` consecutive months of the peak share
    minus the grid share."""
    w = _window_masks(width).astype(float)
    pk = np.bincount(np.asarray(months) - 1, minlength=12) / max(len(months), 1)
    gr = np.bincount(np.asarray(grid_months) - 1, minlength=12) / max(len(grid_months), 1)
    d = w @ pk - w @ gr
    return float(d.max()), float(d.min()), int(np.argmax(d)) + 1


def season_null_draws(grid_months, n, draws=SEASON_NULL_DRAWS, seed=SEASON_NULL_SEED, width=SEASON_WINDOW_MONTHS):
    """E for n peaks drawn uniformly from the grid times, `draws` times (seeded by `seed` and n)."""
    rng = np.random.default_rng([seed, n])
    gm = np.asarray(grid_months) - 1
    gr = np.bincount(gm, minlength=12) / len(gm)
    w = _window_masks(width).astype(float)
    idx = rng.integers(0, len(gm), size=(draws, n))
    counts = np.zeros((draws, 12))
    np.add.at(counts, (np.repeat(np.arange(draws), n), gm[idx].ravel()), 1)
    d = (counts / n) @ w.T - (w @ gr)[None, :]
    return d.max(axis=1)


def season_null_quantile(grid_months, n, draws=SEASON_NULL_DRAWS, q=SEASON_NULL_QUANTILE, seed=SEASON_NULL_SEED):
    return float(np.quantile(season_null_draws(grid_months, n, draws, seed), q))


def region_peaks(res, flags, region, lag):
    spans = []
    for (lg, pas, stream), row in sorted(stream_rows(res, (lag,)).items()):
        if lag not in PRIMARY_LAGS and flags[(region, lg, pas, stream)]:
            continue
        spans += row["extras"]["spans"]
    return distinct_peaks(spans)


def c1_lag(peaks, grid_months, tol=SEASON_TOLERANCE):
    """C1 at one lag from the distinct peaks and the grid months of every region (dicts by region)."""
    regions, used = {}, []
    for i, r in enumerate(sorted(peaks)):
        n, gm = len(peaks[r]), grid_months[r]
        v = {"distinct": n, "included": bool(n >= SEASON_MIN_EPISODES and len(gm) > 0)}
        if n and len(gm):
            e, dmin, start = season_excess(months_of_mjd(peaks[r]), gm)
            v.update(excess=e, deficit=dmin, window_start=start,
                     null_q95=season_null_quantile(gm, n, seed=SEASON_NULL_SEED + i))
        else:
            v.update(excess=None, deficit=None, window_start=None, null_q95=None)
        regions[r] = v
        if v["included"]:
            used.append((i, r))
    out = {"regions": regions, "included": [r for _, r in used], "n": int(sum(regions[r]["distinct"] for _, r in used))}
    if not used:
        out.update(statistic=None, null_q95=None, limit=None, judged=False, holds=True)
        return out
    w = np.array([regions[r]["distinct"] for _, r in used], dtype=float)
    stat = float(np.dot(w, [regions[r]["excess"] for _, r in used]) / w.sum())
    null = sum(wi * season_null_draws(grid_months[r], regions[r]["distinct"], seed=SEASON_NULL_SEED + i)
               for wi, (i, r) in zip(w, used)) / w.sum()
    q = float(np.quantile(null, SEASON_NULL_QUANTILE))
    judged = out["n"] >= SEASON_MIN_TOTAL
    out.update(statistic=stat, null_q95=q, limit=q + tol, judged=bool(judged),
               holds=bool((not judged) or stat <= q + tol))
    return out


def c1(results, K, flags, grid_months, lags=LAGS):
    """Per lag: the combined season statistic (the registered rule), each region's excess (description) and
    the pooled hemisphere-winter share (description)."""
    out = {}
    for lag in lags:
        peaks = {r: region_peaks(res, flags, r, lag) for r, res in results.items()}
        c = c1_lag(peaks, {r: grid_months[r][lag] for r in results})
        w = n = 0
        for region, res in results.items():
            for (lg, pas, stream), row in stream_rows(res, (lag,)).items():
                if lag not in PRIMARY_LAGS and flags[(region, lg, pas, stream)]:
                    continue
                w += row["extras"]["winter"]
                n += row["extras"]["episodes"]
        c.update(lag=lag, pooled_winter_share=(w / n if n else None), pooled_n=n)
        out[lag] = c
    return out


def coverage_check(results, flags, lags=PRIMARY_LAGS):
    out = {}
    for lag in lags:
        keys = [key for key in flags if key[1] == lag]
        bad = [key for key in keys if "coverage" in flags[key]]
        vals = [stream_rows(results[key[0]], (lag,))[key[1:]]["extras"]["cover_norm"] for key in keys]
        vals = [v for v in vals if v is not None]
        out[lag] = {"streams": len(keys), "flagged": len(bad), "limit": COVER_FLAGGED_MAX_SHARE * len(keys),
                    "holds": len(bad) <= COVER_FLAGGED_MAX_SHARE * len(keys),
                    "cover_norm_median": float(np.median(vals)) if vals else None,
                    "cover_norm_max": float(max(vals)) if vals else None,
                    "flagged_streams": ["%s/%d/%s/%s" % key for key in sorted(bad)]}
    return out


def recall_lag(results, K, flags, lag, version="judged", regions=None):
    """Paired recall per shift over the unflagged streams of the regions with scored entries (CRITERIA)."""
    true, copy, paired = collections.Counter(), collections.Counter(), collections.Counter()
    best = collections.defaultdict(lambda: collections.Counter())
    hit = elig = used = 0
    distinct = set()
    for region, res in results.items():
        if regions is not None and region not in regions:
            continue
        for (lg, pas, stream), row in sorted(stream_rows(res, (lag,)).items()):
            t = row.get("t20")
            if t is None or flags[(region, lg, pas, stream)]:
                continue
            t = t[version]
            used += 1
            hit += t["matched"]
            elig += t["eligible"]
            distinct.update((region, i) for i in t.get("matched_ids", []))
            for b in t["by_shift"]:
                y = b["years"]
                true[y] += b["true"]
                copy[y] += b["copy"]
                paired[y] += b["paired"]
                best[region][y] = max(best[region][y], b["paired"])
    entries = {y: sum(best[r][y] for r in best) for y in t2.SHIFT_YEARS}
    usable = [y for y in t2.SHIFT_YEARS if entries[y] >= RECALL_MIN_PAIRED]
    judged = len(usable) >= RECALL_MIN_SHIFTS
    return {"lag": lag, "version": version, "streams": used, "matched": hit, "eligible": elig,
            "recall": hit / elig if elig else None,
            "by_shift": {str(y): {"entries": entries[y], "paired": paired[y], "true": true[y], "copy": copy[y]}
                         for y in t2.SHIFT_YEARS},
            "usable_shifts": usable, "judged": bool(judged), "distinct_matched": len(distinct),
            "pass": bool(judged and all(true[y] > copy[y] for y in usable) and len(distinct) >= RECALL_MIN_DISTINCT),
            "shifts_won": sum(1 for y in usable if true[y] > copy[y])}


def recall_all(results, K, flags):
    out = {"by_lag": {lag: recall_lag(results, K, flags, lag) for lag in LAGS},
           "raw_by_lag": {lag: recall_lag(results, K, flags, lag, "raw") for lag in LAGS}, "by_region": {}}
    for region, res in results.items():
        if any("t20" in r for r in res["rows"]):
            out["by_region"][region] = {lag: recall_lag(results, K, flags, lag, regions=(region,)) for lag in LAGS}
    return out


def tier2_described(results, K):
    """Per region and lag: medians over streams of tier 2's own (unpaired) recall and baseline, of the
    in-window firm and the descriptive entries."""
    out = {}
    for region, res in results.items():
        if not res.get("catalogue_entries"):
            continue
        for lag in LAGS:
            cells = {"primary": ([], []), "weak": ([], [])}
            for row in stream_rows(res, (lag,)).values():
                e = at_k(row, K[region])
                for name, blk in (("primary", e), ("weak", e.get("weak") or {})):
                    if blk.get("recall") is not None:
                        cells[name][0].append(blk["recall"])
                    if blk.get("baseline_mean") is not None:
                        cells[name][1].append(blk["baseline_mean"])
            out["%s/%d" % (region, lag)] = {name: {"recall_median": float(np.median(r)) if r else None,
                                                   "baseline_median": float(np.median(b)) if b else None}
                                            for name, (r, b) in cells.items()}
    return out


def classes_described(results, K):
    out = {}
    for region, res in results.items():
        for lag in LAGS:
            c = collections.Counter()
            eq = 0
            for row in stream_rows(res, (lag,)).values():
                c.update(at_k(row, K[region]).get("classes", {}))
                eq += row["extras"].get("earthquake_episodes", 0)
            out["%s/%d" % (region, lag)] = dict(c, earthquake_step_in_span=eq)
    return out


def lag30_kept(flags, c1res):
    keys = [key for key in flags if key[1] == 30]
    if not keys:
        return False
    unflagged = sum(1 for key in keys if not flags[key])
    c = c1res.get(30)
    return bool(unflagged >= LAG30_MIN_UNFLAGGED_SHARE * len(keys) and c is not None and c["judged"] and c["holds"])


def decide(c1res, cover, rec, keep30=False):
    """The outcome of the pre-registration (section 5)."""
    c1_fail = [lag for lag in PRIMARY_LAGS if not c1res[lag]["holds"]]
    c1_untested = [lag for lag in PRIMARY_LAGS if not c1res[lag]["judged"]]
    kept = [lag for lag in PRIMARY_LAGS if lag not in c1_fail]
    cover_fail = [lag for lag in kept if not cover[lag]["holds"]]
    judged = [lag for lag in kept if rec[lag]["judged"]]
    passed = [lag for lag in judged if rec[lag]["pass"]]
    reasons = []
    if len(c1_fail) >= C1_FAIL_LAGS_NOT_CONFIRMED:
        outcome = "P not confirmed"
        reasons.append("C1 fails at lags %s" % c1_fail)
    elif not c1_fail and not c1_untested and not cover_fail and len(passed) >= RECALL_PASS_LAGS:
        outcome = "P confirmed"
    else:
        outcome = "P partly confirmed"
        if c1_fail:
            reasons.append("C1 fails at lag %s (excluded)" % c1_fail)
        if c1_untested:
            reasons.append("C1 not testable at lag %s (too few distinct episodes)" % c1_untested)
        if cover_fail:
            reasons.append("coverage fails at lag %s" % cover_fail)
        if not judged:
            reasons.append("recall not testable at any primary lag")
        elif len(passed) < RECALL_PASS_LAGS:
            reasons.append("recall not shown on these lists: passes at %s of the judged lags %s" % (passed, judged))
    return {"outcome": outcome, "reasons": reasons, "c1_fail": c1_fail, "c1_untested": c1_untested,
            "excluded_lags": c1_fail,
            "coverage_fail": cover_fail, "recall_judged": judged, "recall_passed": passed,
            "lag30_dropped": not keep30}


def evaluate(results, K, grid_months):
    flags = all_flags(results, K)
    c1res = c1(results, K, flags, grid_months)
    cover = coverage_check(results, flags)
    rec = recall_all(results, K, flags)
    keep30 = lag30_kept(flags, c1res)
    return {"flags": {"%s/%d/%s/%s" % key: v for key, v in sorted(flags.items()) if v},
            "flag_counts": {str(lag): {"streams": sum(1 for key in flags if key[1] == lag),
                                       "flagged": sum(1 for key, v in flags.items() if key[1] == lag and v)}
                            for lag in LAGS},
            "C1": c1res, "coverage": cover, "recall": rec, "tier2_described": tier2_described(results, K),
            "classes": classes_described(results, K), "decision": decide(c1res, cover, rec["by_lag"], keep30)}


# ---------------------------------------------------------------------------
# New Year factor quotient (descriptive): layer 1 relative to the unscaled field
# ---------------------------------------------------------------------------

def ny_quotients(z, q, grid, days=NY_DAYS, min_abs=NY_MIN_ABS_Z):
    """Quotients f(30 Dec) / sqrt(f(15 Dec) f(15 Jan)) of the layer-1 factor f = z / q (rows x grid times,
    unclipped values only), per row and winter."""
    grid = np.asarray(grid, dtype=np.int64)
    if len(grid) < 2:
        return np.zeros(0)
    y0 = int(str(np.datetime64("1858-11-17", "D") + np.timedelta64(int(grid[0]), "D"))[:4])
    y1 = int(str(np.datetime64("1858-11-17", "D") + np.timedelta64(int(grid[-1]), "D"))[:4])
    step = int(np.median(np.diff(grid)))
    out = []
    for y in range(y0, y1):
        dates = [t19.ir.mjd("%d-%s" % (y if i < 2 else y + 1, d)) for i, d in enumerate(days)]
        idx = [int(np.searchsorted(grid, m)) for m in dates]
        if any(i >= len(grid) or abs(int(grid[i]) - m) > step for i, m in zip(idx, dates)):
            continue
        f = []
        for i in idx:
            zc, qc = np.asarray(z[:, i], dtype=np.float64), np.asarray(q[:, i], dtype=np.float64)
            ok = np.isfinite(zc) & np.isfinite(qc) & (np.abs(qc) < se.Z_CLIP * (1 - 1e-6)) & \
                (np.abs(zc) >= min_abs) & (np.abs(qc) > 0)
            fi = np.full(len(zc), np.nan)
            fi[ok] = zc[ok] / qc[ok]
            f.append(fi)
        quo = f[1] / np.sqrt(f[0] * f[2])
        out.append(quo[np.isfinite(quo)])
    return np.concatenate(out) if out else np.zeros(0)


def ny_factor(network, grids, lags=LAGS):
    out = {}
    for lag in lags:
        if lag > SEASONAL_MAX_LAG:
            continue
        vals = []
        for c in ("E", "N", "U"):
            d = os.path.join(network, "lag%d" % lag)
            z = np.load(os.path.join(d, "zA_%s.npy" % c), mmap_mode="r")
            q = np.load(os.path.join(d, "qA_%s.npy" % c), mmap_mode="r")
            vals.append(ny_quotients(z, q, grids[lag]))
        v = np.concatenate(vals) if vals else np.zeros(0)
        out[str(lag)] = {"n": int(len(v)), "median": float(np.median(v)) if len(v) else None,
                         "p05": float(np.quantile(v, 0.05)) if len(v) else None,
                         "p95": float(np.quantile(v, 0.95)) if len(v) else None}
    return out


# ---------------------------------------------------------------------------
# ranking
# ---------------------------------------------------------------------------

def rank_region(token, region, k, station_d2, network, box, passes, catalogue, rows_listed, window):
    """Tier-2 ranking of P with the per-stream description and the paired recall; the caller sets the
    date limit."""
    load = runner.NetworkRun(station_d2, network, box)
    steps1, steps2 = t2.read_steps(runner.STEPS)
    res = t2.analyse_region(token, region, LAGS, passes, load, catalogue, steps1, steps2, k, OPTIONS_P)
    lat, lon, _, _ = load.sites()
    grids = {lag: load.grid(lag) for lag in LAGS}
    for row in res["rows"]:
        row["extras"] = row_extras(at_k(row, k).get("events", []), row["lag"], lat, lon, grids[row["lag"]],
                                   region, k)
    res["t20_entries"] = stream_recall(res, k, load, catalogue, rows_listed, window, steps2)
    res["grid_months"] = {str(lag): np.bincount(months_of_mjd(g) - 1, minlength=12).tolist() if len(g) else []
                          for lag, g in grids.items()}
    res["ny_factor"] = ny_factor(network, grids)
    return res


def grid_months_of(results):
    """Per region and lag, the month of every grid time, rebuilt from the stored month counts."""
    return {r: {lag: np.repeat(np.arange(1, 13), res["grid_months"][str(lag)]) if res["grid_months"][str(lag)]
                else np.zeros(0, dtype=np.int64) for lag in LAGS} for r, res in results.items()}


def fresh_catalogue(region):
    if not catalogue_path(region):
        return None, [], None
    entries, info = read_catalogue(catalogue_path(region), region)
    return entries, info["rows"], window_mjd(region)


def _rank_task(args):
    region, k, token = args
    with lock_cutoff():
        t0 = time.time()
        cat, rows, window = fresh_catalogue(region)
        res = rank_region(token, region, k, os.path.join(OUT, region, "station", "d2"),
                          os.path.join(OUT, region, "network"), REGIONS[region], PASSES[region], cat, rows, window)
    return region, res, round(time.time() - t0, 1)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def _f(x, nd=2):
    return "-" if x is None else ("%.*f" % (nd, x))


def summary_text(title, seconds, ev, results, K):
    d = ev["decision"]
    L = ["%s; seconds %s" % (title, seconds),
         "OUTCOME: %s%s; lag 30 %s" % (d["outcome"], " (%s)" % "; ".join(d["reasons"]) if d["reasons"] else "",
                                       "dropped" if d["lag30_dropped"] else "kept (unflagged streams)")]
    L.append("streams flagged per lag: %s" % ", ".join("%s %d/%d" % (lag, c["flagged"], c["streams"])
                                                       for lag, c in ev["flag_counts"].items()))
    L.append("C1: S = n-weighted mean over regions of the largest 5-month excess of distinct-episode peaks over "
             "the grid share; limit = joint null q95 + %.3f; not testable below %d episodes. Per region E/null q95 n:"
             % (SEASON_TOLERANCE, SEASON_MIN_TOTAL))
    for lag, c in ev["C1"].items():
        cells = " ".join("%s %s/%s n%d%s" % (r, _f(v["excess"], 3), _f(v["null_q95"], 3), v["distinct"],
                                              "" if v["included"] else " (not included)")
                         for r, v in c["regions"].items())
        L.append("  lag %3s S %s limit %s n %d -> %s; pooled hemisphere-winter share %s (n %d)  %s" % (
            lag, _f(c["statistic"], 3), _f(c["limit"], 3), c["n"],
            ("holds" if c["holds"] else "FAILS") if c["judged"] else "not testable",
            _f(c["pooled_winter_share"], 3), c["pooled_n"], cells))
    L.append("coverage (flag: cover over capacity above %.2f or above-cap episodes above %.0f%% of K):"
             % (COVER_NORM_MAX, 100 * ABOVE_CAP_MAX))
    for lag, c in ev["coverage"].items():
        L.append("  lag %3s flagged %d/%d (limit %.1f) -> %s; cover/capacity median %s max %s" % (
            lag, c["flagged"], c["streams"], c["limit"], "holds" if c["holds"] else "FAILS",
            _f(c["cover_norm_median"]), _f(c["cover_norm_max"])))
    for name, key in (("judged (earthquake episodes removed)", "by_lag"), ("raw", "raw_by_lag")):
        L.append("paired recall, %s: per shift entries true/copy:" % name)
        for lag, r in ev["recall"][key].items():
            L.append("  lag %3s streams %3d unpaired %s; shifts %s -> %s (won %d of %d usable)" % (
                lag, r["streams"], _f(r["recall"]), " ".join(
                    "%s:%d %d/%d" % (y, b["entries"], b["true"], b["copy"]) for y, b in r["by_shift"].items()),
                ("pass" if r["pass"] else "no") if r["judged"] else "not judged", r["shifts_won"],
                len(r["usable_shifts"])) + "; %d distinct entries matched" % r["distinct_matched"])
    for region, by in ev["recall"]["by_region"].items():
        L.append("  %-16s %s" % (region, "  ".join("%s:%d/%d won %d/%d" % (
            lag, sum(b["true"] for b in r["by_shift"].values()), sum(b["copy"] for b in r["by_shift"].values()),
            r["shifts_won"], len(r["usable_shifts"])) for lag, r in by.items())))
    for key, v in ev["tier2_described"].items():
        L.append("  tier-2 unpaired %s: in-window firm %s/%s, descriptive %s/%s" % (
            key, _f(v["primary"]["recall_median"]), _f(v["primary"]["baseline_median"]),
            _f(v["weak"]["recall_median"]), _f(v["weak"]["baseline_median"])))
    L.append("classes at K summed over streams: %s" % "; ".join(
        "%s %s" % (key, ",".join("%s %d" % kv for kv in sorted(v.items()))) for key, v in ev["classes"].items()))
    for region, res in results.items():
        cells = []
        for lag in LAGS:
            xs = [row["extras"] for row in res["rows"] if row["lag"] == lag]
            if xs:
                cells.append("%d:%s/%d/%d" % (lag, _f(float(np.median([x["cover_norm"] or 0 for x in xs]))),
                                              max(x["span_days_max"] for x in xs),
                                              sum(x["above_cap_any"] for x in xs)))
        L.append("episodes %-16s K %d: lag:cover-over-capacity median/max span days/above cap  %s; "
                 "scored entries %s; NY factor quotient %s" % (
                     region, K[region], " ".join(cells),
                     " ".join("%s:%d" % (lag, len(b["scored"])) for lag, b in res.get("t20_entries", {}).items()),
                     " ".join("%s:%s[%s,%s]" % (lag, _f(v["median"], 3), _f(v["p05"]), _f(v["p95"]))
                              for lag, v in res.get("ny_factor", {}).items())))
        for lag in PRIMARY_LAGS:
            top = res["top"].get(lag) or res["top"].get(str(lag)) or []
            for e in top[:3]:
                L.append("    lag %2d %s..%s %6.2f %7.2f n=%d %s %s %s" % (
                    lag, e["first_date"], e["last_date"], e["lat"], e["lon"], e["footprint_sites"], e["class"],
                    ",".join(e["labels"]), ",".join(e["matched_ids"])))
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def cmd_run(a):
    run_log = lk.RunLog(RUN_LOG)
    _, head, _ = lk._git(REPO, "rev-parse", "HEAD")
    run_log.append("invoked", head=head, argv=sys.argv[1:])
    try:
        info = _run(run_log)
    except lk.GateError as e:
        run_log.append("refused", head=head, error=str(e), empty_output_removed=lk.release_output(run_log))
        raise
    except BaseException as e:
        run_log.append("error", head=head, error="%s: %s" % (type(e).__name__, e),
                       empty_output_removed=lk.release_output(run_log))
        raise
    return info


def _subprocess(cmd, logf):
    with open(logf, "x", encoding="utf-8") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if r.returncode != 0:
        raise RuntimeError("%s failed (see %s)" % (os.path.basename(cmd[1]), logf))


def _run(run_log):
    for rel in (PREREG_MD, PREREG_INPUTS):
        if not os.path.exists(os.path.join(REPO, rel)):
            raise lk.GateError("%s does not exist" % rel)
    with open(os.path.join(REPO, PREREG_INPUTS), encoding="utf-8") as f:
        reg = json.load(f)
    if "code_commit" not in reg:
        raise lk.GateError("the inputs file names no code commit")
    token = lk.git_gate(REPO, [PREREG_MD, PREREG_INPUTS], code_commit=reg["code_commit"], require_remote=True)
    check_p_frozen(reg["code_commit"])
    check_station_files()
    verify_inputs(reg)
    check_disk()
    lk.claim_output(OUT, run_log)
    run_log.append("gate_passed", gate=token.as_dict(), code_commit=reg["code_commit"])
    progress = open(os.path.join(OUT, "progress.log"), "x", encoding="utf-8")

    def log(msg):
        progress.write("%s %s\n" % (time.strftime("%H:%M:%S"), msg))
        progress.flush()

    K = {r: int(k) for r, k in reg["K"].items()}
    seconds = {}
    for region in REGIONS:
        for cmd, stage in zip(stage_commands(region), ("station", "network")):
            t1 = time.time()
            _subprocess(cmd, os.path.join(OUT, "%s_%s.log" % (region, stage)))
            seconds["%s %s" % (stage, region)] = round(time.time() - t1, 1)
            log("%s stage %s: %.0f s" % (stage, region, time.time() - t1))
    t0 = time.time()
    results = {}
    with multiprocessing.Pool(PROCESSES) as pool:
        for region, res, sec in pool.imap_unordered(_rank_task, [(r, K[r], token) for r in RANK_ORDER]):
            results[region] = res
            seconds["rank %s" % region] = sec
            log("ranked %s: %.0f s" % (region, sec))
    results = {r: results[r] for r in REGIONS}
    seconds["ranking"] = round(time.time() - t0, 1)
    ev = evaluate(results, K, grid_months_of(results))
    summary = summary_text("T020 Line A variant P on fresh regions; gate HEAD %s, code %s, P %s" % (
        token.head, reg["code_commit"], P_COMMIT[:7]), seconds, ev, results, K)
    text = json.dumps({"gate": token.as_dict(), "code_commit": reg["code_commit"], "p_commit": P_COMMIT,
                       "seconds": seconds, "K": K, "evaluation": ev, "results": results},
                      indent=1, default=runner._json_default)
    info = {"out": OUT, "seconds": seconds, "decision": ev["decision"],
            "results_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "summary_sha256": hashlib.sha256(summary.encode("utf-8")).hexdigest()}
    run_log.append("result", **info)                   # the result line precedes the result files
    lk.write_new(os.path.join(OUT, "T020_results.json"), text)
    lk.write_new(os.path.join(OUT, "T020_summary.txt"), summary)
    progress.close()
    print(summary, end="", flush=True)                 # nothing is printed before everything is computed
    return info


# ---------------------------------------------------------------------------
# smoke test on a tuning region (plumbing, run time, calibration on tuning data)
# ---------------------------------------------------------------------------

def tuning_catalogue(region):
    """T018 list of a tuning region: non-weak entries are the in-window firm ones; no window."""
    if runner.catalogue_path(region) is None:
        return None, [], None
    cat = t2.read_catalogue(runner.catalogue_path(region))
    rows = [{k: c[k] for k in ("id", "start_mjd", "end_mjd", "lat", "lon", "patch_km")} for c in cat]
    return cat, rows, None


def cmd_smoke(a):
    """The ranking and evaluation on one tuning region with the T018 date limit (2018-01-01), lists and K.
    Never on a fresh region; the tier-2 date limit is left at 2018-01-01. Keeps the summary and the
    evaluation in the output folder; network fields made by the smoke run are deleted afterwards."""
    region = a.region
    if region in REGIONS or region not in t2.REGIONS:
        raise lk.GateError("smoke runs only on a tuning region (%s)" % ", ".join(t2.REGIONS))
    if t2.CUTOFF_MJD != date_to_mjd(dt.date(2018, 1, 1)):
        raise lk.GateError("the tier-2 date limit is not 2018-01-01")
    name = "%s%s_%s" % (region, "_nolist" if a.no_list else "", time.strftime("%Y%m%d_%H%M%S"))
    out = a.out or os.path.join(SMOKE_ROOT, name)
    if os.path.exists(out):
        raise lk.GateError("%s exists" % out)
    os.makedirs(out)
    seconds = {}
    st, nw = stage_commands(region, out=out, end="2018-01-01", station_list=runner.station_list_path(region),
                            box=t2.REGIONS[region], passes=runner.PASSES[region])
    if a.station_d2:                                    # reuse an existing station-stage output (pre-2018)
        nw[nw.index("--run") + 1] = a.station_d2
        station_d2 = a.station_d2
    else:
        t1 = time.time()
        _subprocess(st, os.path.join(out, "station.log"))
        seconds["station"] = round(time.time() - t1, 1)
        station_d2 = os.path.join(out, region, "station", "d2")
    for lag in LAGS:
        g = np.load(os.path.join(station_d2, "lag%d" % lag, "grid.npy"))
        if len(g) and int(g[-1]) >= t2.CUTOFF_MJD:
            raise lk.GateError("smoke: grid reaches 2018-01-01")
    if a.network:                                       # reuse an existing network-stage output of P
        network = a.network
    else:
        network = os.path.join(out, region, "network")
        t1 = time.time()
        _subprocess(nw, os.path.join(out, "network.log"))
        seconds["network"] = round(time.time() - t1, 1)
    with open(runner.K_FILE, encoding="utf-8") as f:
        k = int(json.load(f)["regions"][region]["K"])
    cat, rows, window = (None, [], None) if a.no_list else tuning_catalogue(region)
    token = lk.GateToken("smoke-tuning-region", {}, {})  # tuning data only; not a registered run
    t1 = time.time()
    res = rank_region(token, region, k, station_d2, network, t2.REGIONS[region], runner.PASSES[region], cat,
                      rows, window)
    seconds["ranking"] = round(time.time() - t1, 1)
    results, K = {region: res}, {region: k}
    ev = evaluate(results, K, grid_months_of(results))
    summary = summary_text("T020 SMOKE on tuning region %s%s, data before 2018-01-01, station %s, network %s" % (
        region, " without its list" if a.no_list else "", station_d2, network), seconds, ev, results, K)
    lk.write_new(os.path.join(out, "smoke_summary.txt"), summary)
    lk.write_new(os.path.join(out, "smoke_evaluation.json"),
                 json.dumps({"region": region, "K": k, "seconds": seconds, "evaluation": ev,
                             "t20_entries": res.get("t20_entries"),
                             "rows": [{kk: r.get(kk) for kk in ("lag", "pass", "stream", "extras", "t20")}
                                      for r in res["rows"]]}, indent=1, default=runner._json_default))
    if not a.network and not a.keep_fields:
        shutil.rmtree(os.path.join(out, region, "network"))
    print(summary, end="", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stations")
    p.add_argument("--quality", default=runner.QUALITY)
    p = sub.add_parser("inputs")
    p.add_argument("--path", default=PREREG_INPUTS, help="where to write the inputs file")
    sub.add_parser("run")
    p = sub.add_parser("smoke")
    p.add_argument("--region", required=True, help="a tuning region")
    p.add_argument("--out", help="new folder (default under %s)" % SMOKE_ROOT)
    p.add_argument("--station-d2", help="reuse this station-stage output of the region (data before 2018)")
    p.add_argument("--network", help="reuse this network-stage output of P of the region (lags 3 to 30 at least)")
    p.add_argument("--no-list", action="store_true", help="rank and evaluate without the region's list")
    p.add_argument("--keep-fields", action="store_true", help="keep network fields made by the smoke run")
    a = ap.parse_args(argv)
    {"stations": cmd_stations, "inputs": cmd_inputs, "run": cmd_run, "smoke": cmd_smoke}[a.cmd](a)


if __name__ == "__main__":
    main()
