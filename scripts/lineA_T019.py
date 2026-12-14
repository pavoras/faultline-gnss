"""Line A revision 1 on the four tuning regions: ledger T019, pre-registration
`prereg/T019_rev1_tuning.md`.

Subcommands
  inputs    write the inputs file (default `prereg/T019_inputs.json`): the
            code commit (HEAD, with src/ and scripts/ clean), the tier-2
            settings, the seasonal layers, the variants, K per region, the
            passes, the criteria, the injection cases, the network-stage
            commands of P and A1, the output folder, the run log, and the
            C2 judged set (fixed from the T018 results alone), the
            sha256 of the T018 files reused (checked against
            `prereg/T018_tier2_inputs.json`), of the T018 results file and of
            two manifests (path, bytes, sha256 per file) written to
            MANIFEST_DIR: the T018 station-stage output read here (lags 3 to
            120) and the T018 network-stage output used by variant A0.
  run       the diagnostic, once. Every invocation is appended to an
            append-only run log (RUN_LOG). Refuses unless both
            pre-registration files are committed in ancestors of HEAD, the
            working tree is clean, src/ and scripts/ equal the registered
            code commit, HEAD is pushed, every registered setting, command,
            file and manifest matches (the manifests are recomputed from the
            files), the run log holds no result and the output folder does
            not exist. Then: the network stage of P (both seasonal layers)
            and A1 (layer 1) per region from the T018 station-stage output;
            the tier-2 diagnostic of the variants P, A1, A0 and A2; the
            injection cases (with a check that the injection path's
            amplitude-0 top K equals the main run's); C1, C2 and the
            outcome ('P adopted' or 'rework'; A1, A0 and A2 are described
            only). The run log's result line (with the sha256 of the result
            files) is written before the result files; the capped summary is
            printed only when everything is computed and is stored with the
            full results (never overwritten).

Variants: P = both layers, rules R; A1 = layer 1, R; A0 = the T018 network
output, R; A2 = P's network output with the T018 rules (and the per-shift
baseline). R = merging within 100 km with the cap (span 2 lag + 90 days,
extent 600 km), minimum footprint 3, fine threshold scan, per-shift baseline.

No station data dated 2018-01-01 or later are read: the station-stage output
of T018 ends before that day and its grids are checked. No earthquake list
is read; the slow-slip lists of T018 are matched as in T018.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)
from faultline import field_inject as fi  # noqa: E402
from faultline import lineb_look as lk  # noqa: E402
from faultline import network_stage as ns  # noqa: E402
from faultline import seasonal as se  # noqa: E402
from faultline import tier2 as t2  # noqa: E402
import lineA_tier2 as runner  # noqa: E402   (T018 constants, file list and network-run reader)
import lineA_inject_rank as ir  # noqa: E402   (field injection and ranking helpers)

PREREG_MD = "prereg/T019_rev1_tuning.md"
PREREG_INPUTS = "prereg/T019_inputs.json"
T018_INPUTS = "prereg/T018_tier2_inputs.json"
T018 = r"D:\Faultline\runs\T018_tier2"
T018_RESULTS = os.path.join(T018, "T018_results.json")
OUT = r"D:\Faultline\runs\T019_rev1"
RUN_LOG = r"D:\Faultline\runs\T019_rev1.runlog.jsonl"
MANIFEST_DIR = r"D:\Faultline\runs\T019_rev1_inputs"
LAGS = (3, 7, 14, 30, 60, 120)
SEASONAL_MAX_LAG = 60
PROCESSES = 4
THREADS = 4

CAP = {"span_lags": 2.0, "span_days": 90.0, "extent_km": 600.0}
RULES_R = {"merge_km": t2.MATCH_KM, "min_footprint": 3, "baseline_by_shift": True, "threshold_scan": "fine",
           "merge_cap": CAP}
RULES_T018 = {"baseline_by_shift": True}
NETWORK_FLAGS = {"site+region": ["--seasonal-scale", "site", "--seasonal-stat", "region"],
                 "site": ["--seasonal-scale", "site"]}
VARIANTS = {"P": {"network": "site+region", "network_run": "P", "options": RULES_R},
            "A1": {"network": "site", "network_run": "A1", "options": RULES_R},
            "A0": {"network": "T018", "network_run": "T018", "options": RULES_R},
            "A2": {"network": "site+region", "network_run": "P", "options": RULES_T018}}
RERUNS = ("P", "A1")                                    # variants whose network stage is run here

WINTER = (11, 12, 1, 2, 3)
C1_LAGS = (7, 14, 30)
C1_MAX = 0.50
C1_OVER = 0.33
GRID_WINTER_SHARE = 0.414
SATURATION_MAX = 0.5
SATURATION_MIN_SHARE = 0.5
C2_LAGS = {"cascadia": (3, 7, 14, 30), "hawaii": (3, 7, 14, 30, 60, 120)}
C2_STEP = 0.11
C2_MEDIAN_MIN = -0.06
C2_NET_MIN = 3
C2_NET_SHARE = 0.25
C2_SATURATED_SHARE = 0.25
CRITERIA = {"C2_judged_set": {"from": "T018 alone", "baseline_mean_max": SATURATION_MAX,
                              "lag_min_judged_share": SATURATION_MIN_SHARE,
                              "rule": "a stream (lag, pass, statistic) of a C2 lag is judged if its T018 mean shift "
                                      "baseline at K is known and <= 0.5 and its T018 excess is known; a lag is "
                                      "judged if at least half of its streams are; the list is fixed in the inputs "
                                      "file (c2_judged) before the run"},
            "C1": {"lags": list(C1_LAGS), "winter_months": list(WINTER), "grid_share": GRID_WINTER_SHARE,
                   "max_share": C1_MAX, "over_correction_below": C1_OVER},
            "C2": {"regions": {k: list(v) for k, v in C2_LAGS.items()}, "step": C2_STEP,
                   "median_min": C2_MEDIAN_MIN, "net_losses_min": C2_NET_MIN, "net_losses_share": C2_NET_SHARE,
                   "saturated_in_variant": "baseline mean at K above 0.5 or unknown in the variant; such a "
                                           "judged stream keeps its d where the excess is known",
                   "saturated_max_share": C2_SATURATED_SHARE,
                   "no_judged_streams": "C2 does not hold"},
            "decision": "'P adopted' only if, in P, the C1 shares hold, C2 holds in cascadia and hawaii, NY passes "
                        "in every NY-testable region (NY not testable overall does not block) and LG passes; "
                        "otherwise 'rework'. A1, A0 and A2 are described only."}

DIRECTION = (0.6, -0.8, 0.0)                            # unit horizontal vector towards south-east
CENTRES = {"swjapan": (33.6, 133.3), "ceurope": (50.0, 10.0)}
INJ_VARIANTS = {"P": "site+region", "A0": "none"}       # injection variants and their field form
FREE_TOL = 5
S_BINS = ("02-15", "04-15", "06-15", "08-15", "10-15")
AN_DATES = tuple("%d-01-20" % y for y in range(2006, 2017))
NY_DAYS = ("12-15", "12-30", "01-15")
NY_FIRST, NY_LAST, NY_N = 2006, 2016, 3
NY_RANGE = (0.8, 1.25)
LG_FIRST_CHOICE = "2012-08-01"
LG_YEARS = tuple(range(2008, 2017))
LG_TOP = 3
LG_MIN_RATIO = 0.8
AN_FLAG_SHARE = 0.5
AN_STREAMS = ("C1H", "C2H")                             # statistic suffix of the streams of the AN medians
CASES = {
    "S4": {"region": "swjapan", "lags": [3, 7], "n_sites": 4, "amplitudes": [1.0, 2.0, 4.0, 8.0], "duration": 5,
           "onsets": "bins", "rule": "describe; threshold = smallest amplitude with >= half of the used onsets "
                                     "in the top K"},
    "S15": {"region": "swjapan", "lags": [7], "n_sites": 15, "amplitudes": [1.0, 2.0, 4.0, 8.0], "duration": 5,
            "onsets": "bins", "rule": "as S4"},
    "AN": {"region": "swjapan", "lags": [7], "n_sites": 15, "amplitudes": [4.0], "duration": 5,
           "onsets": list(AN_DATES), "free_window_rule": False,
           "rule": "describe; flag if P's median ratio increase from 0 to 4 mm < 0.5 x A0's in a C1H or C2H "
                   "stream"},
    "NY": {"regions": {"swjapan": 15, "ceurope": 10}, "lags": [7], "amplitudes": [8.0], "duration": 5,
           "onsets": "winters", "rule": "a region is testable only with 3 free winters; per testable region pass "
                                        "if the median over the winters of r(30 Dec) / mean(r(15 Dec), r(15 Jan)) "
                                        "in P lies in [0.8, 1.25] (r: highest ratio over the streams; the "
                                        "quotient per stream is reported); NY passes if every testable region "
                                        "passes, and is not testable if no region is"},
    "LG": {"region": "ceurope", "lags": [14], "n_sites": 10, "amplitudes": [8.0], "duration": 14,
           "onsets": "first free of 2012-08-01, then 1 August 2008 to 2016",
           "rule": "pass if in P the best stream (highest ratio) ranks it in the top 3 and its ratio is >= 0.8 x "
                   "A0's best ratio (the ratio per stream is reported); no free onset: fails"},
}
INJECTION = {"direction": list(DIRECTION), "kernel": "d2", "z_clip": se.Z_CLIP, "valid_share_min": 0.8,
             "variants": list(INJ_VARIANTS), "centres": {k: list(v) for k, v in CENTRES.items()},
             "free_window_tol_days": FREE_TOL, "free_window_variants": list(INJ_VARIANTS),
             "free_window_at_every_case_lag": True, "sites_valid_over": "all candidate onsets of the case",
             "s_bins": list(S_BINS), "s_years": "bin i (0..4): 2006+i, 2011+i, 2016; each year used once; first free",
             "ny_days": list(NY_DAYS), "ny_winters": [NY_FIRST, NY_LAST, NY_N], "ny_range": list(NY_RANGE),
             "lg_first_choice": LG_FIRST_CHOICE, "lg_years": list(LG_YEARS), "lg_top": LG_TOP,
             "lg_min_ratio": LG_MIN_RATIO, "an_flag_share": AN_FLAG_SHARE, "an_streams": list(AN_STREAMS),
             "ratio_when_nothing_near": 0.0, "cases": CASES, "ny_min_winters": NY_N,
             "ny_not_testable": "fewer than 3 free winters: the region is reported as not testable and neither "
                                "passes nor fails NY",
             "consistency_check": "the amplitude-0 top-K episodes (peak date, footprint) of the injection path "
                                  "per stream equal the pass-A top K of the main run of the same variant at "
                                  "the case lags (P and A0); reported, not a criterion",
             "known_cost": "Shikoku January: top-K matches of the AN dates at amplitude 0, P and A0"}


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def network_dir(run, region):
    """Network-stage output of a variant's network run ('P', 'A1' or 'T018')."""
    if run == "T018":
        return os.path.join(T018, region, "network")
    return os.path.join(OUT, run, region, "network")


def station_dir(region):
    return os.path.join(T018, region, "station", "d2")


def network_command(variant, region):
    box = ",".join("%g" % x for x in t2.REGIONS[region])
    return ([sys.executable, os.path.join(HERE, "lineA_network_stage.py"), "--run", station_dir(region),
             "--out", network_dir(variant, region), "--lags", ",".join(str(x) for x in LAGS),
             "--passes", ",".join(runner.PASSES[region]), "--threads", str(THREADS), "--processes", str(PROCESSES),
             "--ring-config", runner.RING_CONFIG, "--region=" + box, "--seasonal-max-lag", str(SEASONAL_MAX_LAG)]
            + NETWORK_FLAGS[VARIANTS[variant]["network"]])


def manifest_roots(kind):
    """(root, relative directories) of the files bound by a manifest: the top-level files of each
    region's directory and every file of its lag directories 3 to 120."""
    rels = []
    for region in t2.REGIONS:
        base = os.path.join(region, "station", "d2") if kind == "station" else os.path.join(region, "network")
        rels.append(base)
    return T018, rels


def manifest_text(root, rels, lags=LAGS):
    """CSV text (path relative to root, bytes, sha256), one line per file, sorted by path."""
    rows = []
    for rel in rels:
        top = os.path.join(root, rel)
        if not os.path.isdir(top):
            raise lk.GateError("%s does not exist" % top)
        for name in sorted(os.listdir(top)):
            p = os.path.join(top, name)
            if os.path.isfile(p):
                rows.append(os.path.join(rel, name))
        for lag in lags:
            d = os.path.join(top, "lag%d" % lag)
            if not os.path.isdir(d):
                raise lk.GateError("%s does not exist" % d)
            for name in sorted(os.listdir(d)):
                if os.path.isfile(os.path.join(d, name)):
                    rows.append(os.path.join(rel, "lag%d" % lag, name))
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["path", "bytes", "sha256"])
    for rel in sorted(rows):
        p = os.path.join(root, rel)
        w.writerow([rel.replace("\\", "/"), os.path.getsize(p), lk.sha256_file(p)])
    return buf.getvalue()


def manifest_path(kind):
    return os.path.join(MANIFEST_DIR, "t018_%s_manifest.csv" % kind)


def bind_manifests(write):
    """Recompute both manifests. With `write`, (re)write the manifest files; else refuse unless the
    files on disk equal the recomputed text."""
    for kind in ("station", "network"):
        root, rels = manifest_roots(kind)
        text = manifest_text(root, rels)
        path = manifest_path(kind)
        if write:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
        else:
            if not os.path.isfile(path):
                raise lk.GateError("manifest %s does not exist" % path)
            with open(path, encoding="utf-8", newline="") as f:
                if f.read() != text:
                    raise lk.GateError("the T018 %s-stage output differs from its manifest %s" % (kind, path))


def registered_files():
    files = dict(runner.registered_files())
    files["t018_results"] = T018_RESULTS
    files["t018_station_manifest"] = manifest_path("station")
    files["t018_network_manifest"] = manifest_path("network")
    return files


def seasonal_settings():
    return {"n_bins": se.N_BINS, "bin_spacing_days": se.BIN_SPACING_DAYS,
            "leave_out_spacings": se.LEAVE_OUT_SPACINGS,
            "layer1": {"min_bin_values": se.MIN_BIN_VALUES, "min_bin_years": se.MIN_BIN_YEARS,
                       "factor_limits": list(se.FACTOR_LIMITS), "min_row_years": se.MIN_BIN_YEARS + 1,
                       "rules": se.RULES},
            "layer2": {"quantile": se.STAT_QUANTILE, "min_bin_values": se.STAT_MIN_BIN_VALUES,
                       "factor_limits": list(se.STAT_FACTOR_LIMITS), "rules": se.STAT_RULES},
            "z_clip": se.Z_CLIP, "max_lag": SEASONAL_MAX_LAG}


def expected_inputs(head):
    with open(runner.K_FILE, encoding="utf-8") as f:
        kv = json.load(f)
    return {"code_commit": head, "settings": t2.settings(), "lags": list(LAGS), "seasonal": seasonal_settings(),
            "variants": {v: {"network": d["network"], "network_run": d["network_run"],
                             "options": t2.check_options(d["options"])} for v, d in VARIANTS.items()},
            "K": {r: kv["regions"][r]["K"] for r in t2.REGIONS},
            "passes": {r: list(p) for r, p in runner.PASSES.items()},
            "criteria": CRITERIA, "injection": INJECTION, "c2_judged": registered_judged(),
            "commands": {v: {r: runner.portable(network_command(v, r)) for r in t2.REGIONS} for v in RERUNS},
            "t018_out": T018, "out": OUT, "run_log": RUN_LOG,
            "files": {k: {"path": p, "sha256": lk.sha256_file(p)} for k, p in sorted(registered_files().items())}}


def registered_judged():
    """The C2 judged set from T018's results alone, in the form written to the inputs file."""
    with open(runner.K_FILE, encoding="utf-8") as f:
        kv = json.load(f)
    with open(T018_RESULTS, encoding="utf-8") as f:
        t018 = json.load(f)["results"]
    return judged_to_json(judged_streams(t018, {r: kv["regions"][r]["K"] for r in t2.REGIONS}))


def check_t018_files():
    """The reused T018 files must have the hashes registered for T018."""
    with open(os.path.join(REPO, T018_INPUTS), encoding="utf-8") as f:
        reg = json.load(f)["files"]
    for k, p in runner.registered_files().items():
        if k not in reg or reg[k]["path"] != p or reg[k]["sha256"] != lk.sha256_file(p):
            raise lk.GateError("T018 file %s differs from %s" % (k, T018_INPUTS))


def _canonical(obj):
    return json.loads(json.dumps(obj))


def cmd_inputs(a):
    head, clean = lk.code_state(REPO)
    if not clean:
        raise lk.GateError("src/ or scripts/ differ from HEAD; commit the code first")
    check_t018_files()
    check_lock()
    bind_manifests(write=True)
    out = expected_inputs(head)
    path = a.path if os.path.isabs(a.path) else os.path.join(REPO, a.path)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print("wrote %s (code %s; %d files)" % (path, head[:7], len(out["files"])))


def verify_inputs(reg):
    bind_manifests(write=False)
    exp = _canonical(expected_inputs(reg["code_commit"]))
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


def check_lock():
    """No grid of the station-stage output reaches 2018-01-01."""
    for region in t2.REGIONS:
        for lag in LAGS:
            g = np.load(os.path.join(station_dir(region), "lag%d" % lag, "grid.npy"))
            if len(g) and int(g[-1]) >= t2.CUTOFF_MJD:
                raise lk.GateError("%s lag %d: grid reaches 2018-01-01" % (region, lag))


# ---------------------------------------------------------------------------
# per-stream description, C2 judged set, C1, C2, outcome (pure)
# ---------------------------------------------------------------------------

def month_of(date):
    return int(date[5:7])


def is_winter(date):
    return month_of(date) in WINTER


def episode_extras(events, lag, lat, lon, cap=CAP):
    """Sizes, spans, joined fragments, episodes above the cap and the month histogram of the top-K
    episodes of one stream (events as stored by `analyse_region`)."""
    n_sites = [len(e["footprint"]) for e in events]
    spans = [ir.mjd(e["last_date"]) - ir.mjd(e["first_date"]) for e in events]
    max_span = cap["span_lags"] * lag + cap["span_days"]
    cos_ext = math.cos(min(cap["extent_km"] / ns.EARTH_RADIUS_KM, math.pi)) - 1e-12
    xyz = t2._unit_vectors(lat, lon)
    above_span = above_ext = 0
    for e, s in zip(events, spans):
        f = np.asarray(e["footprint"], dtype=np.int64)
        wide = len(f) > 1 and float((xyz[f] @ xyz[f].T).min()) < cos_ext
        above_span += s > max_span
        above_ext += wide
    months = [0] * 12
    for e in events:
        months[month_of(e["peak_date"]) - 1] += 1
    return {"episodes": len(events),
            "n_sites_median": float(np.median(n_sites)) if events else None,
            "n_sites_max": int(max(n_sites, default=0)),
            "span_days_median": float(np.median(spans)) if events else None,
            "span_days_max": int(max(spans, default=0)),
            "fragments_joined": int(sum(e.get("n_fragments", 1) - 1 for e in events)),
            "above_span_cap": int(above_span), "above_extent_cap": int(above_ext),
            "months": months, "winter": int(sum(months[m - 1] for m in WINTER))}


def at_k(row, k):
    return row["by_k"][str(k)]


def stream_rows(res, lags=None):
    """{(lag, pass, stream): row} of one region's results."""
    return {(r["lag"], r["pass"], r["stream"]): r for r in res["rows"] if lags is None or r["lag"] in lags}


def judged_streams(t018_res, K):
    """C2 judged set from T018 alone. Per region of C2_LAGS: per (lag, pass, stream) of its C2 lags whether
    the stream is judged (T018 baseline mean at K known and <= 0.5, T018 excess known), and per lag whether
    at least half of its streams are judged."""
    out = {}
    for region, lags_ in C2_LAGS.items():
        if region not in t018_res or not t018_res[region].get("catalogue_entries"):
            continue
        k = K[region]
        streams, lags = {}, {}
        for key, row in sorted(stream_rows(t018_res[region], lags_).items()):
            b = at_k(row, k)
            streams[key] = bool(b.get("baseline_mean") is not None and b["baseline_mean"] <= SATURATION_MAX
                                and b.get("excess") is not None)
        for lag in sorted({key[0] for key in streams}):
            flags = [v for key, v in streams.items() if key[0] == lag]
            lags[lag] = sum(flags) >= SATURATION_MIN_SHARE * len(flags)
        out[region] = {"streams": streams, "lags": lags}
    return out


def judged_to_json(judged):
    """{region: {"judged": ["lag/pass/stream", ...], "not_judged": [...], "lags": {"lag": bool}}}."""
    return {r: {"judged": ["%d/%s/%s" % key for key, ok in sorted(j["streams"].items()) if ok],
                "not_judged": ["%d/%s/%s" % key for key, ok in sorted(j["streams"].items()) if not ok],
                "lags": {str(lag): bool(ok) for lag, ok in sorted(j["lags"].items())}}
            for r, j in sorted(judged.items())}


def judged_from_json(reg):
    out = {}
    for r, j in reg.items():
        streams = {}
        for name, ok in [(x, True) for x in j["judged"]] + [(x, False) for x in j["not_judged"]]:
            lag, pas, stream = name.split("/", 2)
            streams[(int(lag), pas, stream)] = ok
        out[r] = {"streams": streams, "lags": {int(lag): ok for lag, ok in j["lags"].items()}}
    return out


def c1(results, K, lags=C1_LAGS):
    """Winter share of the top-K peaks per stream kind and lag, pooled over regions and passes."""
    cells = {}
    for region, res in results.items():
        k = K[region]
        for (lag, pas, stream), row in stream_rows(res, lags).items():
            ev = at_k(row, k).get("events", [])
            w = sum(is_winter(e["peak_date"]) for e in ev)
            c = cells.setdefault((stream, lag), {"stream": stream, "lag": lag, "winter": 0, "n": 0,
                                                  "by_region": {}})
            c["winter"] += w
            c["n"] += len(ev)
            r = c["by_region"].setdefault(region, [0, 0])
            r[0] += w
            r[1] += len(ev)
    out = []
    for key in sorted(cells):
        c = cells[key]
        c["share"] = c["winter"] / c["n"] if c["n"] else None
        c["by_region"] = {r: (w / n if n else None) for r, (w, n) in sorted(c["by_region"].items())}
        out.append(c)
    holds = all(c["share"] is None or c["share"] <= C1_MAX for c in out)
    over = [[c["stream"], c["lag"]] for c in out if c["share"] is not None and c["share"] < C1_OVER]
    return {"cells": out, "shares_hold": bool(holds), "over_correction": over,
            "failing": [[c["stream"], c["lag"]] for c in out if c["share"] is not None and c["share"] > C1_MAX]}


def c2(var_res, t018_res, K, judged):
    """C2 per region of C2_LAGS: d = excess(variant) - excess(T018) over the judged streams of judged lags
    (the set fixed from T018). A judged stream whose baseline mean at K is above 0.5 or unknown in the
    variant is 'saturated'; it keeps its d where the variant's excess is known. C2 fails in a region if
    more than a quarter of its judged streams are saturated in the variant."""
    out = {}
    for region, lags in C2_LAGS.items():
        if region not in var_res or region not in judged:
            out[region] = {"n": 0, "holds": False, "reason": "region missing"}
            continue
        k = K[region]
        v_rows, t_rows = stream_rows(var_res[region], lags), stream_rows(t018_res[region], lags)
        ds, missing, saturated, n_judged = [], 0, [], 0
        for key, ok in sorted(judged[region]["streams"].items()):
            if key[0] not in lags or not ok or not judged[region]["lags"].get(key[0], False):
                continue
            n_judged += 1
            e = at_k(v_rows[key], k) if key in v_rows else {}
            bm, ev = e.get("baseline_mean"), e.get("excess")
            if bm is None or bm > SATURATION_MAX:
                saturated.append("%d/%s/%s" % key)
            if ev is None:
                missing += 1
                continue
            ds.append(ev - at_k(t_rows[key], k)["excess"])
        if n_judged == 0:
            out[region] = {"n": 0, "n_judged": 0, "missing": 0, "saturated": [], "holds": False,
                           "reason": "no judged streams"}
            continue
        fail_sat = len(saturated) > C2_SATURATED_SHARE * n_judged
        n = len(ds)
        losses = sum(d <= -C2_STEP for d in ds)
        gains = sum(d >= C2_STEP for d in ds)
        limit = max(C2_NET_MIN, C2_NET_SHARE * n)
        med = float(np.median(ds)) if ds else None
        fail_median = med is None or med < C2_MEDIAN_MIN
        fail_net = (losses - gains) >= limit
        out[region] = {"n": n, "n_judged": n_judged, "missing": missing, "saturated": saturated,
                       "n_saturated": len(saturated), "saturated_limit": C2_SATURATED_SHARE * n_judged,
                       "median_d": med, "losses": int(losses), "gains": int(gains), "net_limit": limit,
                       "fail_saturation": bool(fail_sat), "fail_median": bool(fail_median),
                       "fail_net": bool(fail_net), "holds": not (fail_sat or fail_median or fail_net), "d": ds}
    return out


def decide(c1_shares_p, c2_p, ny_status, lg_pass):
    """The outcome of the pre-registration (section 5): 'P adopted' if every check of P passes, else 'rework'."""
    checks = {"C1": bool(c1_shares_p), "C2": bool(c2_p), "NY": ny_status in ("pass", "not testable"),
              "LG": bool(lg_pass)}
    failed = [name for name, ok in checks.items() if not ok]
    return {"outcome": "rework" if failed else "P adopted", "failed": failed, "checks": checks,
            "NY_status": ny_status}


def recall_ranges(results, K):
    """Per region and lag: median, minimum and maximum over streams of recall, baseline mean and excess at K."""
    out = {}
    for region, res in results.items():
        if not res.get("catalogue_entries"):
            continue
        k = K[region]
        for lag in LAGS:
            vals = {"recall": [], "baseline_mean": [], "excess": []}
            for (lg, _, _), row in stream_rows(res, (lag,)).items():
                e = at_k(row, k)
                for key in vals:
                    if e.get(key) is not None:
                        vals[key].append(e[key])
            out["%s/%d" % (region, lag)] = {key: ([float(np.median(v)), float(min(v)), float(max(v))] if v else None)
                                            for key, v in vals.items()}
    return out


# ---------------------------------------------------------------------------
# injection rules (pure)
# ---------------------------------------------------------------------------

def window_free(rankings, onset, duration, near, tol=FREE_TOL):
    """True if no top-K episode of any ranking (dict stream -> {'events': [...]}) matches
    [onset - tol, onset + duration + tol] (span overlap and a footprint site in `near`)."""
    a0, a1 = ir.mjd(onset) - tol, ir.mjd(onset) + duration + tol
    for ranked in rankings:
        for r in ranked.values():
            for (pk, ps, span, fp, val) in r["events"]:
                if ir._matches(span, fp, a0, a1, near):
                    return False
    return True


def s_onsets(is_free, bins=S_BINS):
    """Onsets of S4/S15: per bin i the first free candidate of the years 2006+i, 2011+i, 2016, each year once."""
    used_years, used, per_bin = set(), [], []
    for i, b in enumerate(bins):
        pick = None
        for y in (2006 + i, 2011 + i, 2016):
            if y in used_years:
                continue
            d = "%d-%s" % (y, b)
            if is_free(d):
                pick = d
                used_years.add(y)
                break
        per_bin.append({"bin": b, "onset": pick})
        if pick:
            used.append(pick)
    return used, per_bin


def s_candidates(bins=S_BINS):
    return sorted({"%d-%s" % (y, b) for i, b in enumerate(bins) for y in (2006 + i, 2011 + i, 2016)})


def ny_dates(y):
    return ["%d-%s" % (y, NY_DAYS[0]), "%d-%s" % (y, NY_DAYS[1]), "%d-%s" % (y + 1, NY_DAYS[2])]


def ny_winters(is_free, first=NY_FIRST, last=NY_LAST, n=NY_N):
    """The first n winters y/y+1 (y from `first` to `last`) in which all three onsets are free."""
    out = []
    for y in range(first, last + 1):
        if all(is_free(d) for d in ny_dates(y)):
            out.append(y)
            if len(out) == n:
                break
    return out


def lg_onset(is_free):
    if is_free(LG_FIRST_CHOICE):
        return LG_FIRST_CHOICE
    for y in LG_YEARS:
        d = "%d-08-01" % y
        if d != LG_FIRST_CHOICE and is_free(d):
            return d
    return None


def lg_candidates():
    return sorted({LG_FIRST_CHOICE} | {"%d-08-01" % y for y in LG_YEARS})


def ratio_of(entry):
    """Ratio of a `match_by_stream` entry ([rank, ratio] or None; nothing near the injection = 0)."""
    return 0.0 if entry is None or entry[1] is None else float(entry[1])


def best_ratio(by_stream):
    """(stream, rank, ratio) of the stream with the highest ratio (ties: better rank, then name)."""
    best = None
    for s in sorted(by_stream):
        e = by_stream[s]
        key = (ratio_of(e), -(e[0] if e is not None and e[0] is not None else 10 ** 9))
        if best is None or key > best[0]:
            best = (key, s, None if e is None else e[0], ratio_of(e))
    return (None, None, 0.0) if best is None else best[1:]


def threshold_mm(matches_by_amp, amplitudes):
    """Smallest amplitude at which at least half of the onsets have a top-K match, else None."""
    for a in sorted(amplitudes):
        m = matches_by_amp["%g" % a]
        n = len(m)
        hits = sum(1 for x in m if x is not None and x[0] is not None)
        if n and 2 * hits >= n:
            return a
    return None


def ny_rule(r_by_winter):
    """r_by_winter: {winter: [r(15 Dec), r(30 Dec), r(15 Jan)]}. (median quotient or None, quotients, pass)."""
    q = {}
    for y, (a, b, c) in sorted(r_by_winter.items()):
        den = 0.5 * (a + c)
        q[y] = b / den if den > 0 else None
    vals = [v for v in q.values() if v is not None]
    med = float(np.median(vals)) if vals else None
    return med, q, bool(med is not None and NY_RANGE[0] <= med <= NY_RANGE[1])


def ny_region_status(winters, rule_pass):
    """'not testable' with fewer than NY_N free winters, else 'pass' or 'fail'."""
    if len(winters) < NY_N:
        return "not testable"
    return "pass" if rule_pass else "fail"


def ny_overall(statuses):
    """NY over the regions: 'fail' if a testable region fails, 'pass' if at least one is testable and all
    testable ones pass, 'not testable' if none is testable."""
    statuses = list(statuses)
    if "fail" in statuses:
        return "fail"
    return "pass" if "pass" in statuses else "not testable"


def per_stream_quotients(r_stream):
    """{stream: {winter: [r(15 Dec), r(30 Dec), r(15 Jan)]}} -> {stream: median quotient or None}."""
    return {s: ny_rule(by_w)[0] for s, by_w in sorted(r_stream.items())}


def lg_rule(by_stream_p, by_stream_a0):
    sp, rank_p, ratio_p = best_ratio(by_stream_p)
    sa, rank_a, ratio_a = best_ratio(by_stream_a0)
    ok = rank_p is not None and rank_p <= LG_TOP and ratio_p >= LG_MIN_RATIO * ratio_a
    per = {st: {"P": ratio_of(by_stream_p.get(st)), "A0": ratio_of(by_stream_a0.get(st)),
                "rank_P": None if by_stream_p.get(st) is None else by_stream_p[st][0],
                "rank_A0": None if by_stream_a0.get(st) is None else by_stream_a0[st][0]}
           for st in sorted(set(by_stream_p) | set(by_stream_a0))}
    return {"P": {"stream": sp, "rank": rank_p, "ratio": ratio_p},
            "A0": {"stream": sa, "rank": rank_a, "ratio": ratio_a}, "per_stream": per, "pass": bool(ok)}


def an_medians(by_stream_list):
    """Median over the dates of the ratio in each stream whose statistic is in AN_STREAMS."""
    streams = sorted({s for d in by_stream_list for s in d if s.split("_")[-1] in AN_STREAMS})
    return {s: float(np.median([ratio_of(d.get(s)) for d in by_stream_list])) for s in streams}


def an_flag(med0, med4):
    """Per stream: increase from 0 to 4 mm in P and A0, and the flag (P < AN_FLAG_SHARE x A0)."""
    out = {}
    for s in sorted(med0["P"]):
        ip, ia = med4["P"][s] - med0["P"][s], med4["A0"][s] - med0["A0"][s]
        out[s] = {"increase_P": ip, "increase_A0": ia, "flag": bool(ip < AN_FLAG_SHARE * ia)}
    return out


def top_k_matches(match):
    return sum(1 for x in match if x is not None and x[0] is not None)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def _rank_task(args):
    variant, region, k, token = args
    d = VARIANTS[variant]
    load = runner.NetworkRun(station_dir(region), network_dir(d["network_run"], region), t2.REGIONS[region])
    cat = t2.read_catalogue(runner.catalogue_path(region)) if runner.catalogue_path(region) else None
    steps1, steps2 = t2.read_steps(runner.STEPS)
    t0 = time.time()
    res = t2.analyse_region(token, region, LAGS, runner.PASSES[region], load, cat, steps1, steps2, k,
                            d["options"])
    lat, lon, _, _ = load.sites()
    for row in res["rows"]:
        row["extras"] = episode_extras(at_k(row, k).get("events", []), row["lag"], lat, lon)
    return variant, region, res, round(time.time() - t0, 1)


class Injection:
    """The injection cases on the T018 pass-A fields (P: both layers re-applied; A0: none)."""

    def __init__(self, K, log):
        self.K, self.log = K, log
        self.regions, self.base, self.fields = {}, {}, {}

    def region(self, name):
        if name not in self.regions:
            self.regions[name] = ir.Region(T018, name, os.path.join(OUT, "inject_cache"), PROCESSES)
        return self.regions[name]

    def field(self, region, lag, variant):
        key = (region, lag, variant)
        if key not in self.fields:
            reg = self.region(region)
            if (region, lag, "z") not in self.fields:
                self.fields[(region, lag, "z")] = reg.z(lag)
            self.fields[key] = self.fields[(region, lag, "z")] if variant == "A0" else reg.q(lag)
        return self.fields[key]

    def rank(self, region, lag, variant, unit=None, amp=0.0):
        reg = self.region(region)
        base = self.field(region, lag, variant)
        if unit is None or amp == 0:
            key = (region, lag, variant)
            if key not in self.base:
                t0 = time.time()
                self.base[key] = ir.detect_and_rank(reg, lag, base, INJ_VARIANTS[variant], self.K[region], RULES_R)
                self.log("base %s lag %d %s: %.0f s" % (region, lag, variant, time.time() - t0))
            return self.base[key]
        z = self.field(region, lag, "A0")
        field = [b.copy() for b in base]
        for s, dz in unit.items():
            zs = fi.add([z[c][s] for c in range(3)], amp * dz)
            if variant == "P":
                zs = list(se.apply(np.array(zs, dtype=np.float64), reg.ctx.grid(lag))[0])
            for c in range(3):
                field[c][s] = zs[c]
        return ir.detect_and_rank(reg, lag, field, INJ_VARIANTS[variant], self.K[region], RULES_R)

    def describe(self, ranked, base, onsets, duration, sites, reg):
        out = {"match": ir.match(ranked, onsets, duration, sites, reg.lat, reg.lon),
               "by_stream": ir.match_by_stream(ranked, onsets, duration, sites, reg.lat, reg.lon)}
        if ranked is not base:
            out["others_changed"] = ir.others_changed(ranked, base, onsets, duration, sites, reg.lat, reg.lon)
        return out

    @staticmethod
    def check_onsets(onsets, duration, lag):
        for o in onsets:
            if ir.mjd(o) + duration + 3 * lag >= t2.CUTOFF_MJD:
                raise ValueError("onset %s reaches 2018" % o)

    def sites(self, region, n, lag, candidates):
        reg = self.region(region)
        s = reg.pick_sites(CENTRES[region], n, lag, candidates)
        return s, ir._near_sites(s, reg.lat, reg.lon)

    def free_fn(self, region, lags, near_by_lag, duration):
        def free(d):
            return all(window_free([self.rank(region, lag, v) for v in INJ_VARIANTS], d, duration, near_by_lag[lag])
                       for lag in lags)
        return free

    def site_record(self, region, sites):
        reg = self.region(region)
        return {"sites": [int(s) for s in sites],
                "site_lat_lon": [[round(float(reg.lat[s]), 3), round(float(reg.lon[s]), 3)] for s in sites]}

    def amplitude_rows(self, region, lag, sites, onsets, duration, amplitudes):
        reg = self.region(region)
        self.check_onsets(onsets, duration, lag)
        unit = reg.increments(sites, lag, onsets, duration, DIRECTION)
        per = {}
        for v in INJ_VARIANTS:
            base = self.rank(region, lag, v)
            rows = {"0": self.describe(base, base, onsets, duration, sites, reg)}
            for amp in amplitudes:
                t0 = time.time()
                ranked = self.rank(region, lag, v, unit, amp)
                rows["%g" % amp] = self.describe(ranked, base, onsets, duration, sites, reg)
                self.log("%s lag %d %s %g mm: %.0f s" % (region, lag, v, amp, time.time() - t0))
            per[v] = rows
        return per

    def case_s(self, name):
        c = CASES[name]
        region, lags, dur = c["region"], c["lags"], c["duration"]
        cands = s_candidates()
        sites, near = {}, {}
        for lag in lags:
            sites[lag], near[lag] = self.sites(region, c["n_sites"], lag, cands)
        used, per_bin = s_onsets(self.free_fn(region, lags, near, dur))
        out = {"region": region, "K": self.K[region], "onsets": used, "per_bin": per_bin,
               "too_few_onsets": len(used) < len(S_BINS), "lags": {}, "threshold_mm": {}}
        for lag in lags:
            res = self.site_record(region, sites[lag])
            if used:
                res["variants"] = self.amplitude_rows(region, lag, sites[lag], used, dur, c["amplitudes"])
                out["threshold_mm"][str(lag)] = {
                    v: threshold_mm({a: r["match"] for a, r in rows.items()}, c["amplitudes"])
                    for v, rows in res["variants"].items()}
            out["lags"][str(lag)] = res
        return out

    def case_an(self):
        c = CASES["AN"]
        region, lag, dur = c["region"], c["lags"][0], c["duration"]
        onsets = list(c["onsets"])
        sites, _ = self.sites(region, c["n_sites"], lag, onsets)
        rows = self.amplitude_rows(region, lag, sites, onsets, dur, c["amplitudes"])
        med0 = {v: an_medians(rows[v]["0"]["by_stream"]) for v in INJ_VARIANTS}
        med4 = {v: an_medians(rows[v]["%g" % c["amplitudes"][0]]["by_stream"]) for v in INJ_VARIANTS}
        flags = an_flag(med0, med4)
        out = {"region": region, "K": self.K[region], "onsets": onsets, **self.site_record(region, sites),
               "variants": rows,
               "top_k_matches": {v: {a: top_k_matches(r["match"]) for a, r in rows[v].items()} for v in rows},
               "median_ratio": {"0": med0, "%g" % c["amplitudes"][0]: med4}, "streams": flags,
               "flag": any(f["flag"] for f in flags.values())}
        out["shikoku_january"] = {v: out["top_k_matches"][v]["0"] for v in INJ_VARIANTS}
        return out

    def case_ny(self):
        c = CASES["NY"]
        lag, dur, amp = c["lags"][0], c["duration"], c["amplitudes"][0]
        out = {}
        for region, n in c["regions"].items():
            reg = self.region(region)
            cands = [d for y in range(NY_FIRST, NY_LAST + 1) for d in ny_dates(y)]
            sites, near = self.sites(region, n, lag, cands)
            winters = ny_winters(self.free_fn(region, (lag,), {lag: near}, dur))
            r = {v: {} for v in INJ_VARIANTS}
            r_stream = {v: {} for v in INJ_VARIANTS}
            detail = {}
            for y in winters:
                for d in ny_dates(y):
                    self.check_onsets([d], dur, lag)
                    unit = reg.increments(sites, lag, [d], dur, DIRECTION)
                    detail[d] = {}
                    for v in INJ_VARIANTS:
                        base = self.rank(region, lag, v)
                        ranked = self.rank(region, lag, v, unit, amp)
                        desc = self.describe(ranked, base, [d], dur, sites, reg)
                        detail[d][v] = desc
                        r[v].setdefault(y, []).append(best_ratio(desc["by_stream"][0])[2])
                        for st, e in desc["by_stream"][0].items():
                            r_stream[v].setdefault(st, {}).setdefault(y, []).append(ratio_of(e))
                    self.log("NY %s %s done" % (region, d))
            rules = {v: ny_rule(r[v]) for v in INJ_VARIANTS}
            status = ny_region_status(winters, rules["P"][2])
            out[region] = {"K": self.K[region], **self.site_record(region, sites), "winters": winters,
                           "testable": len(winters) >= NY_N, "status": status, "onsets": detail,
                           "r": {v: {str(y): x for y, x in r[v].items()} for v in INJ_VARIANTS},
                           "median_quotient": {v: rules[v][0] for v in INJ_VARIANTS},
                           "quotients": {v: {str(y): q for y, q in rules[v][1].items()} for v in INJ_VARIANTS},
                           "median_quotient_per_stream": {v: per_stream_quotients(r_stream[v])
                                                          for v in INJ_VARIANTS},
                           "pass": None if status == "not testable" else status == "pass"}
        overall = ny_overall(x["status"] for x in out.values())
        return {"regions": out, "status": overall, "pass": overall == "pass"}

    def case_lg(self):
        c = CASES["LG"]
        region, lag, dur, amp = c["region"], c["lags"][0], c["duration"], c["amplitudes"][0]
        reg = self.region(region)
        sites, near = self.sites(region, c["n_sites"], lag, lg_candidates())
        onset = lg_onset(self.free_fn(region, (lag,), {lag: near}, dur))
        out = {"region": region, "K": self.K[region], **self.site_record(region, sites), "onset": onset}
        if onset is None:
            out.update({"pass": False, "reason": "no free onset"})
            return out
        self.check_onsets([onset], dur, lag)
        unit = reg.increments(sites, lag, [onset], dur, DIRECTION)
        desc = {}
        for v in INJ_VARIANTS:
            base = self.rank(region, lag, v)
            desc[v] = self.describe(self.rank(region, lag, v, unit, amp), base, [onset], dur, sites, reg)
        rule = lg_rule(desc["P"]["by_stream"][0], desc["A0"]["by_stream"][0])
        out.update({"variants": desc, **rule})
        return out

    def run_all(self):
        out = {}
        for name in ("S4", "S15"):
            t0 = time.time()
            out[name] = self.case_s(name)
            self.log("%s: %.0f s" % (name, time.time() - t0))
        t0 = time.time()
        out["AN"] = self.case_an()
        self.log("AN: %.0f s" % (time.time() - t0))
        t0 = time.time()
        out["NY"] = self.case_ny()
        self.log("NY: %.0f s" % (time.time() - t0))
        t0 = time.time()
        out["LG"] = self.case_lg()
        self.log("LG: %.0f s" % (time.time() - t0))
        return out


def check_injection_settings():
    """The injection path ranks with the settings of the main run of the same variant."""
    case_lags = {lag for c in CASES.values() for lag in c["lags"]}
    ok = (INJ_VARIANTS == {"P": "site+region", "A0": "none"}
          and VARIANTS["P"]["network"] == "site+region" and VARIANTS["A0"]["network"] == "T018"
          and t2.check_options(VARIANTS["P"]["options"]) == t2.check_options(RULES_R)
          and t2.check_options(VARIANTS["A0"]["options"]) == t2.check_options(RULES_R)
          and max(case_lags) <= SEASONAL_MAX_LAG)
    if not ok:
        raise lk.GateError("the injection settings differ from the main run's")


def topk_consistency(results, bases, K):
    """Per (region, lag, variant) of the injection path's amplitude-0 rankings: the streams whose top-K
    episodes (peak date, footprint, in rank order) equal the pass-A top K of the main run."""
    out, all_same = {}, True
    for (region, lag, v), ranked in sorted(bases.items()):
        rows = stream_rows(results[v][region], (lag,))
        same, differ = 0, []
        for stream, r in sorted(ranked.items()):
            row = rows.get((lag, "A", stream))
            main = None if row is None else [(e["peak_date"], sorted(int(x) for x in e["footprint"]))
                                             for e in at_k(row, K[region]).get("events", [])]
            inj = [(t2.mjd_to_date(int(pk)).isoformat(), sorted(int(x) for x in fp))
                   for (pk, ps, span, fp, val) in r["events"]]
            if main == inj:
                same += 1
            else:
                differ.append(stream)
        all_same = all_same and not differ
        out["%s/%d/%s" % (region, lag, v)] = {"streams": len(ranked), "identical": same, "differ": differ}
    return {"cells": out, "all_identical": bool(all_same)}


def evaluate(results, t018, K, injection, judged):
    """Saturation, C1, C2 and the outcome from the ranked variants, the injection results and the judged
    set fixed from T018 (`judged_streams` form)."""
    c1_all = {v: c1(results[v], K) for v in VARIANTS}
    c1_t018 = c1(t018, K)
    c1_ok = {v: bool(c1_all[v]["shares_hold"]) for v in VARIANTS}
    c2_all = {v: c2(results[v], t018, K, judged) for v in VARIANTS}
    c2_ok = {v: all(r["holds"] for r in c2_all[v].values()) for v in VARIANTS}
    decision = decide(c1_ok["P"], c2_ok["P"], injection["NY"]["status"], injection["LG"]["pass"])
    return {"c2_judged": judged_to_json(judged),
            "C1": c1_all, "C1_T018": c1_t018, "C1_shares_hold": c1_ok,
            "C2": c2_all, "C2_holds": c2_ok, "NY_status": injection["NY"]["status"],
            "LG_pass": bool(injection["LG"]["pass"]), "decision": decision,
            "recall_ranges": {**{v: recall_ranges(results[v], K) for v in VARIANTS},
                              "T018": recall_ranges(t018, K)}}


def _f(x, nd=2):
    return "-" if x is None else ("%.*f" % (nd, x))


def summary_text(head, code, seconds, ev, injection, results, K):
    L = ["T019 Line A revision 1, tuning diagnostic; gate HEAD %s, code %s; seconds %s" % (head, code, seconds)]
    d = ev["decision"]
    L.append("OUTCOME: %s%s; checks of P: %s; NY %s" % (d["outcome"], " (failed: %s)" % ", ".join(d["failed"])
                                                     if d["failed"] else "", d["checks"], d["NY_status"]))
    L.append("described only (not used for the outcome): C1 shares hold %s; C2 holds %s" % (
        ev["C1_shares_hold"], ev["C2_holds"]))
    L.append("C1 winter share of the top-K peaks (limit %.2f, grid %.3f): stream lag  %s  T018"
             % (C1_MAX, GRID_WINTER_SHARE, "  ".join("%5s" % v for v in VARIANTS)))
    t_cells = {(c["stream"], c["lag"]): c for c in ev["C1_T018"]["cells"]}
    for c in ev["C1"]["P"]["cells"]:
        key = (c["stream"], c["lag"])
        others = [{(x["stream"], x["lag"]): x for x in ev["C1"][v]["cells"]}.get(key, {}).get("share")
                  for v in VARIANTS]
        L.append("  %-13s %3d  %s  %5s  (n=%d)" % (c["stream"], c["lag"], "  ".join("%5s" % _f(x) for x in others),
                                                  _f(t_cells.get(key, {}).get("share")), c["n"]))
    for v in VARIANTS:
        if ev["C1"][v]["over_correction"]:
            L.append("  over-correction (< %.2f) in %s: %s" % (C1_OVER, v, ev["C1"][v]["over_correction"]))
    for v in VARIANTS:
        for region, r in ev["C2"][v].items():
            L.append("C2 %s %-8s judged %2s with d %2d median d %s losses %s gains %s limit %s saturated %s/%s "
                     "-> %s%s" % (
                         v, region, r.get("n_judged", "-"), r["n"], _f(r.get("median_d"), 3), r.get("losses", "-"),
                         r.get("gains", "-"), _f(r.get("net_limit"), 1), r.get("n_saturated", "-"),
                         _f(r.get("saturated_limit"), 2), "holds" if r["holds"] else "FAILS",
                         " (%s)" % r["reason"] if r.get("reason") else ""))
    for region, j in ev["c2_judged"].items():
        L.append("C2 judged set (T018) %-8s judged %d, not judged %d; lags %s" % (
            region, len(j["judged"]), len(j["not_judged"]), j["lags"]))
    L.append("recall / baseline / excess at K, median [min, max] over streams:")
    for key in ev["recall_ranges"]["P"]:
        parts = []
        for v in list(VARIANTS) + ["T018"]:
            r = ev["recall_ranges"][v].get(key)
            if r and r["excess"]:
                parts.append("%s %s/%s/%s[%s,%s]" % (v, _f(r["recall"][0]), _f(r["baseline_mean"][0]),
                                                      _f(r["excess"][0]), _f(r["excess"][1]), _f(r["excess"][2])))
        L.append("  %-12s %s" % (key, "  ".join(parts)))
    L.append("episodes at K per variant, region, lag: median sites, max span days, fragments joined, above cap "
             "(span/extent)")
    for v in VARIANTS:
        for region, res in results[v].items():
            cells = []
            for lag in LAGS:
                xs = [row["extras"] for row in res["rows"] if row["lag"] == lag]
                if not xs:
                    continue
                med = [x["n_sites_median"] for x in xs if x["n_sites_median"] is not None]
                cells.append("%d:%s/%d/%d/%d/%d" % (lag, _f(float(np.median(med)) if med else None, 0),
                                                    max(x["span_days_max"] for x in xs),
                                                    sum(x["fragments_joined"] for x in xs),
                                                    sum(x["above_span_cap"] for x in xs),
                                                    sum(x["above_extent_cap"] for x in xs)))
            L.append("  %-2s %-8s %s" % (v, region, " ".join(cells)))
    L.append("injection (pass A; rank in top K or ratio to u_K; thresholds in mm):")
    for name in ("S4", "S15"):
        c = injection[name]
        L.append("  %s onsets %s%s; thresholds %s" % (name, c["onsets"], " (too few)" if c["too_few_onsets"] else "",
                                                     c["threshold_mm"]))
    an = injection["AN"]
    L.append("  AN top-K matches of 11 dates %s; flag %s; Shikoku January (amplitude 0) P %d, A0 %d" % (
        an["top_k_matches"], an["flag"], an["shikoku_january"]["P"], an["shikoku_january"]["A0"]))
    for region, x in injection["NY"]["regions"].items():
        per = x["median_quotient_per_stream"]["P"]
        L.append("  NY %-8s winters %s median quotient P %s A0 %s -> %s; P per stream: %s" % (
            region, x["winters"], _f(x["median_quotient"]["P"]), _f(x["median_quotient"]["A0"]), x["status"],
            " ".join("%s %s" % (st, _f(q)) for st, q in per.items())))
    L.append("  NY overall: %s" % injection["NY"]["status"])
    lg = injection["LG"]
    L.append("  LG onset %s P %s A0 %s -> %s" % (lg["onset"], lg.get("P"), lg.get("A0"),
                                               "pass" if lg["pass"] else "FAIL"))
    if lg.get("per_stream"):
        L.append("  LG per stream (ratio P/A0, rank P): %s" % " ".join(
            "%s %s/%s/%s" % (st, _f(x["P"]), _f(x["A0"]), x["rank_P"]) for st, x in lg["per_stream"].items()))
    cons = injection.get("consistency")
    if cons:
        L.append("  injection path vs main run, amplitude-0 top K identical: %s (%s)" % (
            cons["all_identical"], ", ".join("%s %d/%d" % (k_, c["identical"], c["streams"])
                                             for k_, c in cons["cells"].items())))
    return "\n".join(L) + "\n"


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


def _run(run_log):
    for rel in (PREREG_MD, PREREG_INPUTS):
        if not os.path.exists(os.path.join(REPO, rel)):
            raise lk.GateError("%s does not exist" % rel)
    with open(os.path.join(REPO, PREREG_INPUTS), encoding="utf-8") as f:
        reg = json.load(f)
    if "code_commit" not in reg:
        raise lk.GateError("the inputs file names no code commit")
    token = lk.git_gate(REPO, [PREREG_MD, PREREG_INPUTS], code_commit=reg["code_commit"], require_remote=True)
    check_lock()
    verify_inputs(reg)
    check_injection_settings()
    lk.claim_output(OUT, run_log)
    run_log.append("gate_passed", gate=token.as_dict(), code_commit=reg["code_commit"])
    progress = open(os.path.join(OUT, "progress.log"), "x", encoding="utf-8")

    def log(msg):
        progress.write("%s %s\n" % (time.strftime("%H:%M:%S"), msg))
        progress.flush()

    K = {r: int(k) for r, k in reg["K"].items()}
    seconds = {}
    t0 = time.time()
    for v in RERUNS:                                       # network stage of P and A1
        for region in t2.REGIONS:
            t1 = time.time()
            cmd = network_command(v, region)
            logf = os.path.join(OUT, "%s_%s_network.log" % (v, region))
            with open(logf, "x", encoding="utf-8") as f:
                r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO,
                                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            if r.returncode != 0:
                raise RuntimeError("%s %s: network stage failed (see %s)" % (v, region, logf))
            log("network %s %s: %.0f s" % (v, region, time.time() - t1))
    seconds["network"] = round(time.time() - t0, 1)
    t0 = time.time()
    order = ("swjapan", "cascadia", "ceurope", "hawaii")
    tasks = [(v, region, K[region], token) for region in order for v in VARIANTS]
    results = {v: {} for v in VARIANTS}
    with multiprocessing.Pool(PROCESSES) as pool:
        for v, region, res, sec in pool.imap_unordered(_rank_task, tasks):
            results[v][region] = res
            seconds["rank %s %s" % (v, region)] = sec
            log("ranked %s %s: %.0f s" % (v, region, sec))
    results = {v: {r: results[v][r] for r in t2.REGIONS} for v in VARIANTS}
    seconds["ranking"] = round(time.time() - t0, 1)
    t0 = time.time()
    inj = Injection(K, log)
    injection = inj.run_all()
    injection["consistency"] = topk_consistency(results, inj.base, K)
    seconds["injection"] = round(time.time() - t0, 1)
    with open(T018_RESULTS, encoding="utf-8") as f:
        t018 = json.load(f)["results"]
    ev = evaluate(results, t018, K, injection, judged_from_json(reg["c2_judged"]))
    summary = summary_text(token.head, reg["code_commit"], seconds, ev, injection, results, K)
    text = json.dumps({"gate": token.as_dict(), "code_commit": reg["code_commit"], "seconds": seconds,
                       "K": K, "evaluation": ev, "injection": injection, "results": results},
                      indent=1, default=runner._json_default)
    info = {"out": OUT, "seconds": seconds, "decision": ev["decision"],
            "results_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "summary_sha256": hashlib.sha256(summary.encode("utf-8")).hexdigest()}
    run_log.append("result", **info)                   # the result line precedes the result files
    lk.write_new(os.path.join(OUT, "T019_results.json"), text)
    lk.write_new(os.path.join(OUT, "T019_summary.txt"), summary)
    progress.close()
    print(summary, end="", flush=True)                 # nothing is printed before everything is computed
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inputs")
    p.add_argument("--path", default=PREREG_INPUTS, help="where to write the inputs file")
    sub.add_parser("run")
    a = ap.parse_args(argv)
    {"inputs": cmd_inputs, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
