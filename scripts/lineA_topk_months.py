"""Month distribution of the top-K episodes of Line A, with and without the seasonal layers.

Tuning diagnostic of the Line A revision (decision D024, point 1): in the
four tuning regions before 2018, how many of the K highest-ranked episodes
of each stream peak in November to March, compared with the share of the
grid days there (about 5/12)? Nothing is matched to any event list and no
earthquake catalogue is read.

Variants (one network-stage output directory each):
  t018      the T018 run as registered (peak dates from T018_results.json);
  rules     the T018 network output ranked with the revised tier-2 rules
            (`--options`, default merge 100 km, footprint 3, fine scan);
  site      the network stage rerun with the site-level seasonal scale
            (layer 1) at the lags given, ranked with the revised rules;
  site+region  the same with layer 2 (the stream factor pooled over the
            region), ranked with the revised rules.
The network stage of `site` and `site+region` is rerun here from the T018
station-stage output (`--run` of each region), with the same ring
configuration, passes and region boxes; K is the registered K of each region.

Output: topk_months.json (per region, lag, pass, stream and variant: the
month histogram of the peak dates of the top K, the winter count, K found)
and topk_months.txt (pooled per stream and lag over regions and passes).

Example
  py scripts/lineA_topk_months.py --t018 D:\\Faultline\\runs\\T018_tier2 --out D:\\Faultline\\runs\\rev1_topk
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
from faultline import tier2 as t2  # noqa: E402
import lineA_tier2 as runner  # noqa: E402   (constants and the network-run reader only)

WINTER = (11, 12, 1, 2, 3)
_EPOCH = np.datetime64("1858-11-17", "D")
VARIANTS = ("t018", "rules", "site", "site+region")
RERUN = {"site": ["--seasonal-scale", "site"], "site+region": ["--seasonal-scale", "site", "--seasonal-stat", "region"]}
DEFAULT_OPTIONS = {"merge_km": t2.MATCH_KM, "min_footprint": 3, "threshold_scan": "fine"}


def month_of(mjd):
    d = np.asarray(mjd, dtype=np.int64).astype("timedelta64[D]") + _EPOCH
    return (d.astype("datetime64[M]").astype(np.int64) % 12) + 1


def mjd_of_date(s):
    return int((np.datetime64(s, "D") - _EPOCH).astype(np.int64))


def histogram(mjds):
    h = np.zeros(12, dtype=np.int64)
    if len(mjds):
        np.add.at(h, month_of(mjds) - 1, 1)
    return h.tolist()


def winter(h):
    return int(sum(h[m - 1] for m in WINTER))


def rerun(region, variant, t018, out, lags, threads, processes, log):
    station = os.path.join(t018, region, "station", "d2")
    net = os.path.join(out, variant.replace("+", "_"), region, "network")
    if os.path.isfile(os.path.join(net, "network_stage.json")):
        return station, net
    box = ",".join("%g" % x for x in t2.REGIONS[region])
    cmd = [sys.executable, os.path.join(HERE, "lineA_network_stage.py"), "--run", station, "--out", net,
           "--lags", ",".join(str(x) for x in lags), "--passes", ",".join(runner.PASSES[region]),
           "--threads", str(threads), "--processes", str(processes), "--ring-config", runner.RING_CONFIG,
           "--region=" + box, "--seasonal-max-lag", str(max(lags))] + RERUN[variant]
    t0 = time.time()
    with open(os.path.join(out, "%s_%s_network.log" % (variant.replace("+", "_"), region)), "w") as f:
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
    log("%s %s: network stage %.0f s" % (region, variant, time.time() - t0))
    return station, net


def rank(station, net, region, lags, k, options):
    run = runner.NetworkRun(station, net, t2.REGIONS[region])
    lat, lon, _, centre = run.sites()
    res = {"n_centre_sites": int(np.count_nonzero(centre))}
    for lag in lags:
        grid = run.grid(lag)
        if len(grid) and int(grid[-1]) >= t2.CUTOFF_MJD:
            raise RuntimeError("lag %d: grid reaches 2018-01-01" % lag)
        for pas in runner.PASSES[region]:
            for stream, t in run.tables(lag, pas).items():
                se = t2.StreamEvents(t, run.members(t["neighbourhood"]), grid, lag, lat, lon, options)
                t1 = time.time()
                u, found, flagged, ev = se.top(k)
                h = histogram([e["peak_mjd"] for e in ev])
                res["%d/%s/%s" % (lag, pas, stream)] = {
                    "months": h, "winter": winter(h), "found": found, "flagged": bool(flagged), "u": u,
                    "seconds": round(time.time() - t1, 2),
                    "n_sites_p50_max": [float(np.median([len(e["footprint"]) for e in ev])) if ev else None,
                                        int(max((len(e["footprint"]) for e in ev), default=0))],
                    "span_days_p50_max": [float(np.median([e["last_mjd"] - e["first_mjd"] for e in ev]))
                                          if ev else None,
                                          int(max((e["last_mjd"] - e["first_mjd"] for e in ev), default=0))],
                    "n_sites": [int(len(e["footprint"])) for e in ev],
                    "span_days": [int(e["last_mjd"] - e["first_mjd"]) for e in ev]}
        res["grid_winter_share/%d" % lag] = float(np.isin(month_of(grid), WINTER).mean())
    return res


def from_t018(results, region, lags, k):
    res = {}
    for row in results[region]["rows"]:
        if row["lag"] not in lags:
            continue
        ev = row["by_k"][str(k)]["events"]
        h = histogram([mjd_of_date(e["peak_date"]) for e in ev])
        res["%d/%s/%s" % (row["lag"], row["pass"], row["stream"])] = {
            "months": h, "winter": winter(h), "found": len(ev), "flagged": row["by_k"][str(k)]["flagged"]}
    return res


def pooled_text(out, lags):
    lines = ["winter share (Nov-Mar) of the peak dates of the top K, pooled over regions and passes",
             "%-16s %4s  %s" % ("stream", "lag", "  ".join("%12s" % v for v in VARIANTS))]
    streams = sorted({key.split("/")[2] for reg in out.values() for var in reg.values() if isinstance(var, dict)
                      for key in var
                      if key.count("/") == 2})
    for stream in streams:
        for lag in lags:
            cells = []
            for v in VARIANTS:
                w = n = 0
                for reg in out.values():
                    for key, r in reg.get(v, {}).items():
                        parts = key.split("/")
                        if len(parts) == 3 and parts[2] == stream and int(parts[0]) == lag:
                            w += r["winter"]
                            n += r["found"]
                cells.append("%5.2f (%4d)" % (w / n, n) if n else "%12s" % "-")
            lines.append("%-16s %4d  %s" % (stream, lag, "  ".join(cells)))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t018", required=True, help="T018 run directory (station and network output, results)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--regions", default=",".join(t2.REGIONS))
    ap.add_argument("--lags", default="7,14,30")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--options", default=json.dumps(DEFAULT_OPTIONS), help="revised tier-2 options (JSON)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args(argv)
    lags = tuple(int(x) for x in a.lags.split(","))
    variants = a.variants.split(",")
    options = t2.check_options(json.loads(a.options))
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "topk_months.log"), "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    with open(os.path.join(runner.REPO, runner.PREREG_INPUTS), encoding="utf-8") as f:
        ks = json.load(f)["K"]
    with open(os.path.join(a.t018, "T018_results.json"), encoding="utf-8") as f:
        t018 = json.load(f)["results"]
    out = {}
    for region in a.regions.split(","):
        k = int(ks[region])
        out[region] = {"K": k}
        for v in variants:
            t0 = time.time()
            if v == "t018":
                out[region][v] = from_t018(t018, region, lags, k)
                continue
            if v == "rules":
                station, net = os.path.join(a.t018, region, "station", "d2"), os.path.join(a.t018, region, "network")
            else:
                station, net = rerun(region, v, a.t018, a.out, lags, a.threads, a.processes, log)
            out[region][v] = rank(station, net, region, lags, k, options)
            log("%s %s: ranked (%.0f s)" % (region, v, time.time() - t0))
    lines = pooled_text(out, lags)
    with open(os.path.join(a.out, "topk_months.json"), "w", encoding="utf-8") as f:
        json.dump({"options": options, "lags": lags, "winter_months": WINTER, "results": out}, f, indent=1)
    with open(os.path.join(a.out, "topk_months.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("\n".join(lines))
    return out


if __name__ == "__main__":
    main()
