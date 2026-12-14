"""Line A variant P on fresh regions: ledger T020, pre-registration
`prereg/T020_fresh_regions.md`.

Variant P (seasonal scaling in both layers and the tier-2 rules R, decision
D025) is applied unchanged to five regions that were not used to build it:
Guerrero/Oaxaca, Hikurangi, Alaska (Cook Inlet), Boso/Kanto and a quiet
control in the central United States. Every module that P consists of must be
identical to the frozen code commit P_COMMIT; the run refuses otherwise.

Subcommands
  stations  write the station lists, K and the pass choice per region from
            the station quality table (metadata only: station positions,
            dates and day counts before 2019-01-01).
  inputs    write the inputs file (default `prereg/T020_inputs.json`): the
            code commit (HEAD, with src/ and scripts/ clean), the frozen P
            commit, the settings of P, the regions, K, passes, the
            known-event lists split into the scored (primary) and the
            descriptive entries, the criteria, the commands, the output
            folder, the run log and the sha256 of every input file.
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
  smoke     plumbing test on ONE TUNING region (data before 2018-01-01, the
            T018 lists): the same stage commands, ranking and evaluation into
            a new folder under D:\\Faultline\\tmp. Refuses the fresh regions.

Locked hold-out: no station data dated 2019-01-01 or later are read (the
station stage reads through `faultline.lock` with `--end 2019-01-01`; the
network stage and the ranking refuse grids that reach that day). Within this
script the tier-2 module's date limit is raised from 2018-01-01 to exactly
2019-01-01 (`lock_cutoff`), never further. Known-event rows starting on or
after 2019-01-01 are skipped before any other field is parsed; rows ending on
or after that day are not scored. No earthquake catalogue is read; the
earthquake label uses the NGL step list's code-2 entries before 2019-01-01.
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
SMOKE_ROOT = r"D:\Faultline\tmp"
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

C1_MAX = 0.50
C1_LOWER_OFFSET = round(C1_MAX - t19.GRID_WINTER_SHARE, 3)          # 0.086
SATURATION_MAX = 0.5
COVER_MAX = 0.40
ABOVE_CAP_MAX = 0.10
COVER_FLAGGED_MAX_SHARE = 0.25
RECALL_MIN_ENTRIES = 5
RECALL_MIN_SHIFTS = 8
RECALL_PASS_LAGS = 2
NY_DAYS = ("12-15", "12-30", "01-15")
NY_MIN_ABS_Z = 0.1

CRITERIA = {
    "stream_flags": {
        "rule": "a stream (region, lag, pass, statistic) is flagged at K if tier 2 flags it (fewer than K episodes "
                "or u_K at the floor), if its mean shift baseline at K exceeds 0.5 (regions with scored entries), "
                "or if its top-K episodes cover more than 0.40 of the grid span or more than 0.10 K of them lie "
                "above the merge cap (span 2 lag + 90 days or extent 600 km)",
        "saturation_max": SATURATION_MAX, "cover_max": COVER_MAX, "above_cap_max_share_of_K": ABOVE_CAP_MAX,
        "lag_30": "flagged streams of lag 30 are left out of every criterion and described only; lag 30 is dropped "
                  "if all its streams are flagged",
        "primary_lags": "flagged streams of lags 3, 7, 14 are left out of the recall test only"},
    "C1": {"lags": list(LAGS), "winter_north": list(WINTER_NORTH), "winter_south": list(WINTER_SOUTH),
           "south": list(SOUTH), "upper": C1_MAX, "lower": "p0 - %.3f" % C1_LOWER_OFFSET,
           "p0": "episode-weighted mean over the streams of the share of grid times in the region's winter months",
           "rule": "per lag, the winter share of the peaks of the top-K episodes pooled over the five regions, both "
                   "passes and all statistics (lag 30: unflagged streams only) must lie in [p0 - %.3f, %.2f]; a "
                   "failure of the upper limit at lag 3, 7 or 14 means 'P not confirmed', at lag 30 that lag 30 is "
                   "dropped; a failure of the lower limit at lag 3, 7 or 14 limits the outcome to 'P partly "
                   "confirmed'" % (C1_LOWER_OFFSET, C1_MAX)},
    "coverage": {"lags": list(PRIMARY_LAGS), "flagged_max_share": COVER_FLAGGED_MAX_SHARE,
                 "rule": "per primary lag, at most a quarter of the streams (all regions and passes) may carry the "
                         "coverage flag; otherwise the outcome is at most 'P partly confirmed'"},
    "recall": {"lags": list(PRIMARY_LAGS), "regions": sorted(WINDOWS), "min_entries": RECALL_MIN_ENTRIES,
               "min_shifts": RECALL_MIN_SHIFTS,
               "rule": "per lag, over the unflagged streams of the scored regions: R = sum of matched / sum of "
                       "eligible primary entries at K, R_y the same for each calendar shift y with eligible "
                       "entries; the lag is judged if the summed per-region maximum of eligible entries over the "
                       "streams is >= 5 and >= 8 shifts have eligible entries; it passes if R exceeds every R_y "
                       "(ties fail). Lag 30 is described only"},
    "outcome": {"rule": "'P not confirmed' if the C1 upper limit fails at a primary lag, or if at least one primary "
                        "lag is judged for recall and none passes; 'P confirmed' if C1 holds at every primary lag, "
                        "coverage holds at every primary lag and recall passes at >= 2 primary lags; otherwise "
                        "'P partly confirmed' (also when no primary lag is judged for recall)",
                "recall_pass_lags": RECALL_PASS_LAGS},
    "described_only": ["weak and out-of-window entries (matched in time only, anywhere in the box)",
                       "per-region recall", "per-statistic C1 shares", "lag-30 recall",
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

    Rows starting on or after 2019-01-01 are skipped before any other field is
    parsed; rows ending on or after it are listed and not used. An entry is
    primary (scored) if it is firm and lies inside the region's
    catalogue-complete window; every other entry is descriptive (tier-2 'weak':
    matched in time only, anywhere in the box). patch_km is widened by the
    region's location uncertainty. Returns (entries, info)."""
    w0, w1 = (date_to_mjd(dt.date.fromisoformat(x)) for x in WINDOWS[region])
    entries = []
    info = {"primary": [], "descriptive": [], "ends_after_lock": [], "skipped_after_lock": 0}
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
            if end >= lock.LOCK_MJD:
                info["ends_after_lock"].append(r["id"])
                continue
            primary = conf == "firm" and w0 <= start and end <= w1
            entries.append({"id": r["id"], "start_mjd": start, "end_mjd": end, "lat": float(r["lat"]),
                            "lon": (float(r["lon"]) + 180.0) % 360.0 - 180.0,
                            "patch_km": patch + LOCATION_KM[region], "kind": r["kind"], "tremor": r["tremor"],
                            "source": r["source"], "confidence": conf, "weak": not primary})
            info["primary" if primary else "descriptive"].append(r["id"])
    return entries, info


def catalogue_info():
    return {region: read_catalogue(catalogue_path(region), region)[1] for region in REGIONS if catalogue_path(region)}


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


def row_extras(events, lag, lat, lon, grid, region):
    x = t19.episode_extras(events, lag, lat, lon)
    x["winter"] = int(sum(x["months"][m - 1] for m in winter_months(region)))
    x["winter_months"] = list(winter_months(region))
    x["cover_days"], x["cover_share"] = coverage(events, grid)
    x["above_cap_any"] = above_cap_any(events, lag, lat, lon)
    x["grid_winter_share"] = grid_winter_share(grid, region)
    x["grid_days"] = int(grid[-1]) - int(grid[0]) + 1 if len(grid) else 0
    return x


def at_k(row, k):
    return row["by_k"][str(k)]


def stream_rows(res, lags=None):
    return {(r["lag"], r["pass"], r["stream"]): r for r in res["rows"] if lags is None or r["lag"] in lags}


def scored(res):
    return res.get("catalogue_entries", 0) - res.get("weak_entries", 0) > 0


def stream_flags(row, k, is_scored):
    e, x = at_k(row, k), row["extras"]
    flags = []
    if e.get("flagged"):
        flags.append("short_or_floor")
    if is_scored and e.get("baseline_mean") is not None and e["baseline_mean"] > SATURATION_MAX:
        flags.append("saturated")
    if (x["cover_share"] is not None and x["cover_share"] > COVER_MAX) or x["above_cap_any"] > ABOVE_CAP_MAX * k:
        flags.append("coverage")
    return flags


def all_flags(results, K):
    return {(region, lag, pas, stream): stream_flags(row, K[region], scored(res))
            for region, res in results.items() for (lag, pas, stream), row in stream_rows(res).items()}


# ---------------------------------------------------------------------------
# criteria and outcome (pure)
# ---------------------------------------------------------------------------

def c1(results, K, flags, lags=LAGS):
    """Per lag: winter share of the top-K peaks pooled over regions, passes and statistics, its grid
    expectation p0 and the limits; lag 30 with unflagged streams only."""
    out = {}
    for lag in lags:
        w = n = 0
        p0sum = 0.0
        cells, by_region = {}, {}
        for region, res in results.items():
            for (lg, pas, stream), row in sorted(stream_rows(res, (lag,)).items()):
                if lag not in PRIMARY_LAGS and flags[(region, lg, pas, stream)]:
                    continue
                x = row["extras"]
                ne = x["episodes"]
                if not ne:
                    continue
                w += x["winter"]
                n += ne
                p0sum += ne * x["grid_winter_share"]
                for key, d in ((stream, cells), (region, by_region)):
                    c = d.setdefault(key, [0, 0])
                    c[0] += x["winter"]
                    c[1] += ne
        share = w / n if n else None
        p0 = p0sum / n if n else None
        lower = None if p0 is None else p0 - C1_LOWER_OFFSET
        out[lag] = {"lag": lag, "winter": w, "n": n, "share": share, "p0": p0, "lower": lower, "upper": C1_MAX,
                    "judged": bool(n), "upper_ok": share is None or share <= C1_MAX,
                    "lower_ok": share is None or share >= lower,
                    "by_stream": {s: (a / b if b else None) for s, (a, b) in sorted(cells.items())},
                    "by_region": {r: (a / b if b else None) for r, (a, b) in sorted(by_region.items())}}
    return out


def coverage_check(results, flags, lags=PRIMARY_LAGS):
    out = {}
    for lag in lags:
        keys = [key for key in flags if key[1] == lag]
        bad = [key for key in keys if "coverage" in flags[key]]
        shares = [stream_rows(results[key[0]], (lag,))[key[1:]]["extras"]["cover_share"] for key in keys]
        shares = [s for s in shares if s is not None]
        out[lag] = {"streams": len(keys), "flagged": len(bad), "limit": COVER_FLAGGED_MAX_SHARE * len(keys),
                    "holds": len(bad) <= COVER_FLAGGED_MAX_SHARE * len(keys),
                    "cover_share_median": float(np.median(shares)) if shares else None,
                    "cover_share_max": float(max(shares)) if shares else None,
                    "flagged_streams": ["%s/%d/%s/%s" % key for key in sorted(bad)]}
    return out


def recall_lag(results, K, flags, lag, regions=None):
    """Recall at K of the primary entries over the unflagged streams of the scored regions, and per calendar
    shift; judged and pass as in CRITERIA['recall']."""
    hit = elig = n_entries = 0
    hy, ey = collections.Counter(), collections.Counter()
    used = 0
    for region, res in results.items():
        if (regions is not None and region not in regions) or not scored(res):
            continue
        best = 0
        for (lg, pas, stream), row in sorted(stream_rows(res, (lag,)).items()):
            if flags[(region, lg, pas, stream)]:
                continue
            e = at_k(row, K[region])
            if not e.get("eligible"):
                continue
            used += 1
            hit += e["matched"]
            elig += e["eligible"]
            best = max(best, e["eligible"])
            for b in e.get("baseline_by_shift", []):
                if b["eligible"]:
                    hy[b["years"]] += b["matched"]
                    ey[b["years"]] += b["eligible"]
        n_entries += best
    r = hit / elig if elig else None
    ry = {y: hy[y] / ey[y] for y in sorted(ey) if ey[y]}
    judged = r is not None and n_entries >= RECALL_MIN_ENTRIES and len(ry) >= RECALL_MIN_SHIFTS
    return {"lag": lag, "streams": used, "entries": n_entries, "matched": hit, "eligible": elig, "recall": r,
            "shift_recall": {str(y): v for y, v in ry.items()},
            "shift_mean": float(np.mean(list(ry.values()))) if ry else None,
            "shift_max": float(max(ry.values())) if ry else None,
            "excess": (r - float(np.mean(list(ry.values())))) if (r is not None and ry) else None,
            "judged": bool(judged), "pass": bool(judged and all(r > v for v in ry.values()))}


def recall_all(results, K, flags):
    out = {"by_lag": {lag: recall_lag(results, K, flags, lag) for lag in LAGS}, "by_region": {}}
    for region, res in results.items():
        if scored(res):
            out["by_region"][region] = {lag: recall_lag(results, K, flags, lag, (region,)) for lag in LAGS}
    return out


def weak_described(results, K):
    """Per scored region and lag: median over streams of the descriptive entries' recall and baseline."""
    out = {}
    for region, res in results.items():
        if not res.get("weak_entries"):
            continue
        for lag in LAGS:
            rs, bs = [], []
            for row in stream_rows(res, (lag,)).values():
                w = at_k(row, K[region]).get("weak") or {}
                if w.get("recall") is not None:
                    rs.append(w["recall"])
                if w.get("baseline_mean") is not None:
                    bs.append(w["baseline_mean"])
            out["%s/%d" % (region, lag)] = {"recall_median": float(np.median(rs)) if rs else None,
                                            "baseline_median": float(np.median(bs)) if bs else None,
                                            "streams": len(rs)}
    return out


def decide(c1res, cover, rec):
    """The outcome of the pre-registration (section 5)."""
    upper_fail = [lag for lag in PRIMARY_LAGS if c1res[lag]["judged"] and not c1res[lag]["upper_ok"]]
    lower_fail = [lag for lag in PRIMARY_LAGS if c1res[lag]["judged"] and not c1res[lag]["lower_ok"]]
    cover_fail = [lag for lag in PRIMARY_LAGS if not cover[lag]["holds"]]
    judged = [lag for lag in PRIMARY_LAGS if rec[lag]["judged"]]
    passed = [lag for lag in judged if rec[lag]["pass"]]
    reasons = []
    if upper_fail:
        reasons.append("C1 upper limit fails at lag %s" % upper_fail)
    if judged and not passed:
        reasons.append("recall passes at no judged primary lag %s" % judged)
    if reasons:
        outcome = "P not confirmed"
    elif not lower_fail and not cover_fail and len(passed) >= RECALL_PASS_LAGS:
        outcome = "P confirmed"
    else:
        outcome = "P partly confirmed"
        if lower_fail:
            reasons.append("C1 lower limit fails at lag %s" % lower_fail)
        if cover_fail:
            reasons.append("coverage fails at lag %s" % cover_fail)
        if not judged:
            reasons.append("recall not testable at any primary lag")
        elif len(passed) < RECALL_PASS_LAGS:
            reasons.append("recall passes at %s of the judged lags %s" % (passed, judged))
    lag30 = c1res.get(30)
    drop30 = bool(lag30 is None or not lag30["judged"] or not lag30["upper_ok"])
    return {"outcome": outcome, "reasons": reasons, "c1_upper_fail": upper_fail, "c1_lower_fail": lower_fail,
            "coverage_fail": cover_fail, "recall_judged": judged, "recall_passed": passed, "lag30_dropped": drop30}


def evaluate(results, K):
    flags = all_flags(results, K)
    c1res = c1(results, K, flags)
    cover = coverage_check(results, flags)
    rec = recall_all(results, K, flags)
    return {"flags": {"%s/%d/%s/%s" % key: v for key, v in sorted(flags.items()) if v},
            "flag_counts": {str(lag): {"streams": sum(1 for key in flags if key[1] == lag),
                                       "flagged": sum(1 for key, v in flags.items() if key[1] == lag and v)}
                            for lag in LAGS},
            "C1": c1res, "coverage": cover, "recall": rec, "weak_described": weak_described(results, K),
            "decision": decide(c1res, cover, rec["by_lag"])}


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

def rank_region(token, region, k, station_d2, network, box, passes, catalogue):
    """Tier-2 ranking of P with the per-stream description; the caller sets the date limit."""
    load = runner.NetworkRun(station_d2, network, box)
    steps1, steps2 = t2.read_steps(runner.STEPS)
    res = t2.analyse_region(token, region, LAGS, passes, load, catalogue, steps1, steps2, k, OPTIONS_P)
    lat, lon, _, _ = load.sites()
    grids = {lag: load.grid(lag) for lag in LAGS}
    for row in res["rows"]:
        row["extras"] = row_extras(at_k(row, k).get("events", []), row["lag"], lat, lon, grids[row["lag"]], region)
    res["ny_factor"] = ny_factor(network, grids)
    return res


def _rank_task(args):
    region, k, token = args
    with lock_cutoff():
        t0 = time.time()
        cat = read_catalogue(catalogue_path(region), region)[0] if catalogue_path(region) else None
        res = rank_region(token, region, k, os.path.join(OUT, region, "station", "d2"),
                          os.path.join(OUT, region, "network"), REGIONS[region], PASSES[region], cat)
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
    L.append("C1 winter share of the top-K peaks per lag (limits [p0 - %.3f, %.2f]):" % (C1_LOWER_OFFSET, C1_MAX))
    for lag, c in ev["C1"].items():
        L.append("  lag %3s share %s n %4d p0 %s lower %s -> %s; by region %s" % (
            lag, _f(c["share"], 3), c["n"], _f(c["p0"], 3), _f(c["lower"], 3),
            "-" if not c["judged"] else ("holds" if c["upper_ok"] and c["lower_ok"] else
                                         "FAILS (%s)" % ("upper" if not c["upper_ok"] else "lower")),
            " ".join("%s %s" % (r, _f(s)) for r, s in c["by_region"].items())))
        L.append("           by statistic %s" % " ".join("%s %s" % (s, _f(v)) for s, v in c["by_stream"].items()))
    L.append("coverage of the top-K spans (flag above %.2f of the grid span or %.0f%% of K above the cap):"
             % (COVER_MAX, 100 * ABOVE_CAP_MAX))
    for lag, c in ev["coverage"].items():
        L.append("  lag %3s flagged %d/%d (limit %.1f) -> %s; share median %s max %s" % (
            lag, c["flagged"], c["streams"], c["limit"], "holds" if c["holds"] else "FAILS",
            _f(c["cover_share_median"]), _f(c["cover_share_max"])))
    L.append("recall at K of the primary entries, unflagged streams, vs calendar shifts:")
    for lag, r in ev["recall"]["by_lag"].items():
        L.append("  lag %3s entries %2d streams %3d recall %s shifts mean %s max %s excess %s -> %s" % (
            lag, r["entries"], r["streams"], _f(r["recall"]), _f(r["shift_mean"]), _f(r["shift_max"]),
            _f(r["excess"]), ("pass" if r["pass"] else "no") if r["judged"] else "not judged"))
    for region, by in ev["recall"]["by_region"].items():
        L.append("  %-16s %s" % (region, "  ".join("%s:%s/%s(%d)" % (lag, _f(r["recall"]), _f(r["shift_mean"]),
                                                                       r["entries"]) for lag, r in by.items())))
    if ev["weak_described"]:
        L.append("descriptive entries (time only), median recall/baseline over streams: %s" % " ".join(
            "%s %s/%s" % (k_, _f(v["recall_median"]), _f(v["baseline_median"]))
            for k_, v in ev["weak_described"].items()))
    for region, res in results.items():
        cells = []
        for lag in LAGS:
            xs = [row["extras"] for row in res["rows"] if row["lag"] == lag]
            if xs:
                cells.append("%d:%s/%d/%d" % (lag, _f(float(np.median([x["cover_share"] or 0 for x in xs]))),
                                              max(x["span_days_max"] for x in xs),
                                              sum(x["above_cap_any"] for x in xs)))
        L.append("episodes %-16s K %d: lag:cover median/max span days/above cap  %s; NY factor quotient %s" % (
            region, K[region], " ".join(cells), " ".join("%s:%s[%s,%s]" % (lag, _f(v["median"], 3), _f(v["p05"]),
                                                                            _f(v["p95"]))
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
    ev = evaluate(results, K)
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
# smoke test on a tuning region (plumbing and run time only)
# ---------------------------------------------------------------------------

def cmd_smoke(a):
    """The stage commands, ranking and evaluation on one tuning region with the T018 date limit (2018-01-01)
    and lists. Never on a fresh region; the tier-2 date limit is left at 2018-01-01."""
    region = a.region
    if region in REGIONS or region not in t2.REGIONS:
        raise lk.GateError("smoke runs only on a tuning region (%s)" % ", ".join(t2.REGIONS))
    if t2.CUTOFF_MJD != date_to_mjd(dt.date(2018, 1, 1)):
        raise lk.GateError("the tier-2 date limit is not 2018-01-01")
    out = a.out or os.path.join(SMOKE_ROOT, "T020_smoke_%s_%s" % (region, time.strftime("%Y%m%d_%H%M%S")))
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
    t1 = time.time()
    _subprocess(nw, os.path.join(out, "network.log"))
    seconds["network"] = round(time.time() - t1, 1)
    with open(runner.K_FILE, encoding="utf-8") as f:
        k = int(json.load(f)["regions"][region]["K"])
    cat = t2.read_catalogue(runner.catalogue_path(region)) if runner.catalogue_path(region) else None
    token = lk.GateToken("smoke-tuning-region", {}, {})  # tuning data only; not a registered run
    t1 = time.time()
    res = rank_region(token, region, k, station_d2, os.path.join(out, region, "network"), t2.REGIONS[region],
                      runner.PASSES[region], cat)
    seconds["ranking"] = round(time.time() - t1, 1)
    results, K = {region: res}, {region: k}
    ev = evaluate(results, K)
    summary = summary_text("T020 SMOKE (plumbing only) on tuning region %s, data before 2018-01-01" % region,
                           seconds, ev, results, K)
    lk.write_new(os.path.join(out, "smoke_summary.txt"), summary)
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
    a = ap.parse_args(argv)
    {"stations": cmd_stations, "inputs": cmd_inputs, "run": cmd_run, "smoke": cmd_smoke}[a.cmd](a)


if __name__ == "__main__":
    main()
