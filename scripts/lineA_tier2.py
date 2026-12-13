"""Line A tier 2 on the four tuning regions: ledger T018, pre-registration
`prereg/T018_tier2_tuning.md` (rules in faultline.tier2).

Subcommands
  stations  from the station quality table only (dates and day counts, no
            series): the station list of every region (all stations with
            data before 2018-01-01 within 2800 km of the box) and K per
            region, written to experiments/T018_tier2/.
  inputs    write `prereg/T018_tier2_inputs.json`: the code commit (HEAD,
            with src/ and scripts/ clean), the settings of faultline.tier2,
            K per region, the commands of the station and network stages,
            and the sha256 of the station lists, the K file, the catalogues,
            the steps file, the station quality table and the ring
            configuration. Part of the pre-registration.
  run       the diagnostic, once. Every invocation is appended to an
            append-only run log (RUN_LOG). Refuses unless both
            pre-registration files are committed in ancestors of HEAD, the
            working tree is clean, src/ and scripts/ equal the registered
            code commit, HEAD is pushed, every registered file and setting
            matches, the run log holds no result and the output folder does
            not exist. Then, per region: the station stage (kernel d2,
            `--end 2018-01-01`) on the registered list, the network stage
            with `--region` (lags 3 to 480; pass A and B, Hawaii pass A
            only), and the tier-2 diagnostic; prints the capped summary and
            stores it with the full results (never overwritten).

No real field is scored outside `run`. Station data are read by the station
stage through the lock; nothing dated on or after 2018-01-01 is used.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)
from faultline import DEFAULT_DERIVED_ROOT, DEFAULT_RAW_ROOT  # noqa: E402
from faultline import lineb_look as lk  # noqa: E402
from faultline import network_stage as ns  # noqa: E402
from faultline import tier2 as t2  # noqa: E402

PREREG_MD = "prereg/T018_tier2_tuning.md"
PREREG_INPUTS = "prereg/T018_tier2_inputs.json"
EXPERIMENT = os.path.join(REPO, "experiments", "T018_tier2")
K_FILE = os.path.join(EXPERIMENT, "k_values.json")
RING_CONFIG = os.path.join(REPO, "experiments", "T004_cm_scale", "ring_config.json")
CATALOGUE_DIR = r"D:\Faultline\raw\catalogues\T018"
CATALOGUES = {"cascadia": "cascadia.csv", "swjapan": "swjapan.csv", "hawaii": "hawaii.csv", "ceurope": None}
PASSES = {"cascadia": ("A", "B"), "swjapan": ("A", "B"), "hawaii": ("A",), "ceurope": ("A", "B")}
QUALITY = os.path.join(DEFAULT_DERIVED_ROOT, "station_quality.csv")
STEPS = os.path.join(DEFAULT_RAW_ROOT, "meta", "steps.txt")
RUN_LOG = r"D:\Faultline\runs\T018_tier2.runlog.jsonl"
OUT = r"D:\Faultline\runs\T018_tier2"
PROCESSES = 4
THREADS = 4


def station_list_path(region):
    return os.path.join(EXPERIMENT, "stations_%s.txt" % region)


def catalogue_path(region):
    name = CATALOGUES[region]
    return None if name is None else os.path.join(CATALOGUE_DIR, name)


def stage_commands(region, out):
    """The station-stage and network-stage commands of one region."""
    station_out = os.path.join(out, region, "station")
    net_out = os.path.join(out, region, "network")
    st = [sys.executable, os.path.join(HERE, "lineA_station_stage.py"), "--out", station_out, "--kernel", "d2",
          "--stations", station_list_path(region), "--end", "2018-01-01", "--processes", str(PROCESSES)]
    box = ",".join("%g" % x for x in t2.REGIONS[region])
    nw = [sys.executable, os.path.join(HERE, "lineA_network_stage.py"), "--run", os.path.join(station_out, "d2"),
          "--out", net_out, "--lags", ",".join(str(x) for x in t2.LAGS), "--passes", ",".join(PASSES[region]),
          "--threads", str(THREADS), "--ring-config", RING_CONFIG, "--region=" + box]
    return st, nw


def portable(cmd):
    """A command without the interpreter path (for the registered inputs)."""
    return [os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd)]


# ---------------------------------------------------------------------------

def cmd_stations(a):
    names, lat, lon, first, end, years = t2.read_station_spans(a.quality)
    os.makedirs(EXPERIMENT, exist_ok=True)
    ks = {}
    for region, box in t2.REGIONS.items():
        lst = t2.region_stations(names, lat, lon, box)
        with open(station_list_path(region), "w", encoding="utf-8", newline="\n") as f:
            f.write("# T018 %s: stations with data before 2018-01-01 within %g km of the box %s\n"
                    % (region, t2.BUFFER_KM, ",".join("%g" % x for x in box)))
            f.write("\n".join(lst) + "\n")
        n, sy, k = t2.region_k(lat, lon, first, end, years, box)
        ks[region] = {"box": list(box), "stations_counted": n, "station_years": round(sy, 3), "K": k,
                      "k_values": list(t2.k_values(k)), "input_stations": len(lst)}
        print("%-9s input stations %5d; K from %d stations, %.0f station-years: K = %d" % (region, len(lst), n, sy, k))
    with open(K_FILE, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"rule": "K = max(%d, round(SY / %g)); SY = data years before 2018-01-01 of stations in the box "
                           "with a span of at least %g years" % (t2.K_MIN, t2.SY_PER_K, t2.MIN_YEARS),
                   "quality_sha256": lk.sha256_file(a.quality), "regions": ks}, f, indent=1)
        f.write("\n")


def registered_files():
    files = {"k_values": K_FILE, "quality": QUALITY, "steps": STEPS, "ring_config": RING_CONFIG}
    for region in t2.REGIONS:
        files["stations_" + region] = station_list_path(region)
        if catalogue_path(region):
            files["catalogue_" + region] = catalogue_path(region)
    return files


def expected_inputs(head):
    with open(K_FILE, encoding="utf-8") as f:
        kv = json.load(f)
    return {"code_commit": head, "settings": t2.settings(),
            "K": {r: kv["regions"][r]["K"] for r in t2.REGIONS},
            "passes": {r: list(p) for r, p in PASSES.items()},
            "commands": {r: [portable(c) for c in stage_commands(r, OUT)] for r in t2.REGIONS},
            "out": OUT, "run_log": RUN_LOG,
            "files": {k: {"path": p, "sha256": lk.sha256_file(p)} for k, p in sorted(registered_files().items())}}


def cmd_inputs(a):
    head, clean = lk.code_state(REPO)
    if not clean:
        raise lk.GateError("src/ or scripts/ differ from HEAD; commit the code first")
    names, lat, lon, first, end, years = t2.read_station_spans(QUALITY)
    with open(K_FILE, encoding="utf-8") as f:
        kv = json.load(f)
    for region, box in t2.REGIONS.items():
        if t2.region_k(lat, lon, first, end, years, box)[2] != kv["regions"][region]["K"]:
            raise lk.GateError("K of %s differs from the K file; rerun `stations`" % region)
        if t2.region_stations(names, lat, lon, box) != read_list(station_list_path(region)):
            raise lk.GateError("station list of %s differs from the quality table; rerun `stations`" % region)
    for region in t2.REGIONS:
        if catalogue_path(region):
            t2.read_catalogue(catalogue_path(region))            # format check
    out = expected_inputs(head)
    path = os.path.join(REPO, PREREG_INPUTS)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print("wrote %s (code %s; %d files)" % (path, head[:7], len(out["files"])))


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return [ln.split()[0] for ln in f if ln.strip() and not ln.startswith("#")]


# ---------------------------------------------------------------------------

class NetworkRun:
    """Access to one region's station-stage and network-stage output."""

    def __init__(self, station_d2, network, box):
        self.station_d2, self.network, self.box = station_d2, network, box
        import lineA_network_stage as nsc
        self._nsc = nsc
        self._members = {}

    def sites(self):
        import csv
        lat, lon, stations = [], [], []
        with open(os.path.join(self.network, "sites.csv"), newline="", encoding="utf-8") as f:
            for i, r in enumerate(csv.DictReader(f)):
                if int(r["site"]) != i:
                    raise ValueError("sites.csv out of order")
                lat.append(float(r["lat"]))
                lon.append(float(r["lon"]))
                stations.append(r["stations"].split(";"))
        lat = np.array(lat)
        lon = (np.array(lon) + 180.0) % 360.0 - 180.0
        return lat, lon, stations, ns.in_box(lat, lon, self.box)

    def members(self, kind):
        if kind not in self._members:
            self._members[kind] = np.load(os.path.join(self.network, "members_%s.npy" % kind))
        return self._members[kind]

    def grid(self, lag):
        return np.load(os.path.join(self.station_d2, "lag%d" % lag, "grid.npy")).astype(np.int64)

    def tables(self, lag, pas):
        return self._nsc.load_tables(os.path.join(self.network, "lag%d" % lag, "detections_real_%s.npz" % pas))

    def valid(self, lag, pas, group, centres):
        comps = ("E", "N") if group == "H" else ("U",)
        ok = None
        for c in comps:
            a = np.load(os.path.join(self.network, "lag%d" % lag, "z%s_%s.npy" % (pas, c)), mmap_mode="r")
            v = np.isfinite(np.asarray(a[centres]))
            ok = v if ok is None else (ok & v)
        return ok


def verify_inputs(reg, head_code):
    exp = expected_inputs(reg["code_commit"])
    for key in ("settings", "K", "passes", "commands", "out", "run_log"):
        if reg.get(key) != exp[key]:
            raise lk.GateError("registered %s differ from the code's" % key)
    if set(reg["files"]) != set(exp["files"]):
        raise lk.GateError("registered file list differs")
    for k, v in exp["files"].items():
        if reg["files"][k] != v:
            raise lk.GateError("file %s differs from its registered path or sha256" % k)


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
    run_log.append("result", **info)


def _run(run_log):
    if not os.path.exists(os.path.join(REPO, PREREG_MD)):
        raise lk.GateError("%s does not exist" % PREREG_MD)
    if not os.path.exists(os.path.join(REPO, PREREG_INPUTS)):
        raise lk.GateError("%s does not exist" % PREREG_INPUTS)
    with open(os.path.join(REPO, PREREG_INPUTS), encoding="utf-8") as f:
        reg = json.load(f)
    if "code_commit" not in reg:
        raise lk.GateError("the inputs file names no code commit")
    token = lk.git_gate(REPO, [PREREG_MD, PREREG_INPUTS], code_commit=reg["code_commit"], require_remote=True)
    verify_inputs(reg, reg["code_commit"])
    lk.claim_output(OUT, run_log)
    run_log.append("gate_passed", gate=token.as_dict(), code_commit=reg["code_commit"])
    steps1, steps2 = t2.read_steps(STEPS)
    results, texts, seconds = {}, [], {}
    for region, box in t2.REGIONS.items():
        t0 = time.time()
        for cmd in stage_commands(region, OUT):
            log = os.path.join(OUT, "%s_%s.log" % (region, os.path.basename(cmd[1]).split(".")[0]))
            with open(log, "x", encoding="utf-8") as f:
                r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO,
                                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            if r.returncode != 0:
                raise RuntimeError("%s: %s failed (see %s)" % (region, os.path.basename(cmd[1]), log))
        cat = t2.read_catalogue(catalogue_path(region)) if catalogue_path(region) else None
        load = NetworkRun(os.path.join(OUT, region, "station", "d2"), os.path.join(OUT, region, "network"), box)
        res = t2.analyse_region(token, region, t2.LAGS, PASSES[region], load, cat, steps1, steps2,
                                reg["K"][region])
        results[region] = res
        texts.append(t2.format_region(res))
        seconds[region] = round(time.time() - t0, 1)
    header = "T018 tier-2 tuning diagnostic; gate HEAD %s, code %s; seconds %s" % (
        token.head, reg["code_commit"], seconds)
    summary = header + "\n" + "\n".join(texts) + "\n"
    print(summary, end="", flush=True)                 # nothing is printed before all regions are done
    lk.write_new(os.path.join(OUT, "T018_summary.txt"), summary)
    lk.write_new(os.path.join(OUT, "T018_results.json"),
                 json.dumps({"gate": token.as_dict(), "code_commit": reg["code_commit"], "seconds": seconds,
                             "results": results}, indent=1, default=_json_default))
    return {"out": OUT, "seconds": seconds}


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stations")
    p.add_argument("--quality", default=QUALITY)
    sub.add_parser("inputs")
    sub.add_parser("run")
    a = ap.parse_args(argv)
    {"stations": cmd_stations, "inputs": cmd_inputs, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
