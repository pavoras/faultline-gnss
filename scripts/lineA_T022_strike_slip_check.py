#!/usr/bin/env python
"""T022: strike-slip injections that barely move their centre site (post hoc check, not registered).

Reproduces the two statements of `docs/T022_results.md`, bullet "Strike-slip injections":

1. how many of the strike-slip injections of T022 move their centre site horizontally by less than d3 (the
   third-largest site displacement, the amplitude unit of T022);
2. whether a refit of the primary A50 without those injections changes a registered label.

Inputs, all from the saved T022 run: per tile `stations.txt`, `schedule.json` and `scores.json`, the published
`T022_fit.json`, the repository's `experiments/T022/design.json` and the station quality table (spans, positions
and noise). No station series is opened and nothing from 2019 on is read: the station loaders are replaced by
functions that raise, and `faultline.release` cannot be imported.

Centre-site ratio: the static horizontal displacement of the injected source at the site of the centre station
(co-located stations merged within 2 km, median per site), divided by the saved d3 of the injection. Sites are
those with data from 30 days before to 30 days after the ramp, within 500 km of the source. Displacements below
1 % of the source peak are set to zero, as in the injection sets. The saved run does not hold the data days, so
station spans stand in for them.

Outputs (default `experiments/T022/strike_slip_check/`): `counts.json` and `a50_refit.csv`.

Run time is about 4 minutes, almost all of it the bootstrap of the refit.

    python scripts/lineA_T022_strike_slip_check.py [--root RUN_ROOT] [--quality TABLE] [--out DIR]
"""
import argparse
import csv
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.modules["faultline.release"] = None          # any import of the release module raises
sys.path[:0] = [os.path.join(REPO, "src"), os.path.join(REPO, "scripts")]

import numpy as np  # noqa: E402

from faultline import io_ngl, lock  # noqa: E402


def _blocked(*args, **kwargs):
    raise RuntimeError("this check must not open station series")


lock.load_station_prelock = _blocked
lock.load_station_file = _blocked
io_ngl.load_station_file = _blocked

from faultline import network_stage as ns  # noqa: E402
import lineA_stageB as sb  # noqa: E402
import lineA_T022 as t22  # noqa: E402

OUT_DIR = os.path.join(REPO, "experiments", "T022", "strike_slip_check")
MERGE_KM = 2.0
RADIUS_KM = 500.0
MARGIN_DAYS = 30
ZERO_SHARE = 0.01
# A ratio below this counts as "below d3"; the margin keeps a centre site that is itself the third-largest out.
BELOW = 0.999
BOOT_CHECK = 20          # draws of the control fit; only its point estimate is used


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tile_stations(root, tile, stations):
    with open(os.path.join(root, tile, "stations.txt"), encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    return stations.subset([stations.index[n] for n in names if n in stations.index])


def centre_ratio(sub, injection):
    """Horizontal displacement at the centre site over the saved d3; None if the injection cannot be placed
    (fewer than 3 sites, or third-largest displacement zero), NaN if the centre station has no data."""
    spec = injection["components"][0]["source"]
    ok = (sub.first <= injection["t0"] - MARGIN_DAYS) & (sub.end >= injection["t1"] + MARGIN_DAYS)
    near = sb.km_between(spec["lat"], spec["lon"], sub.lat, sub.lon) <= RADIUS_KM
    i = np.flatnonzero(ok & near)
    if len(i) < 3:
        return None
    site = np.asarray(ns.Sites(sub.lat[i], sub.lon[i], MERGE_KM).site_of_station)
    u = sb.unit_static([spec], sub.lat[i], sub.lon[i])
    u[np.linalg.norm(u, axis=1) < ZERO_SHARE * injection["norm_m"]] = 0
    per_site = np.array([np.median(u[site == k], axis=0) for k in range(site.max() + 1)])
    h = np.hypot(per_site[:, 0], per_site[:, 1])
    if len(h) < 3 or np.sort(h)[-3] <= 0:
        return None
    centre = np.flatnonzero(sub.names[i] == injection["centre_station"])
    return float(h[site[centre[0]]] / injection["d3_unit_m"]) if len(centre) else float("nan")


def centre_ratios(root, design, stations):
    """{injection id: (geometry, ratio)} of the placed thrust and strike-slip main injections."""
    out = {}
    for tile in design["tiles"]:
        sub = tile_stations(root, tile, stations)
        for run in load_json(os.path.join(root, tile, "schedule.json"))["runs"]:
            for inj in run["injections"]:
                if inj.get("role") != "main" or inj["cell"]["geometry"] == "mogi":
                    continue
                ratio = centre_ratio(sub, inj)
                if ratio is not None:
                    out[inj["id"]] = (inj["cell"]["geometry"], ratio)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", default=t22.RUN_ROOT, help="saved T022 run (default %(default)s)")
    p.add_argument("--quality", default=t22.runner.QUALITY, help="station quality table (default %(default)s)")
    p.add_argument("--out", default=OUT_DIR, help="output folder")
    a = p.parse_args()

    design = t22.load_design()
    ratios = centre_ratios(a.root, design, t22.load_stations(a.quality))
    scores = [s for tile in design["tiles"]
              for s in load_json(os.path.join(a.root, tile, "scores.json"))["scores"]]
    ss = {k: r for k, (g, r) in ratios.items() if g == "strike_slip"}
    th = {k: r for k, (g, r) in ratios.items() if g == "thrust"}
    near_null = {k for k, r in ss.items() if r < BELOW}
    fitted = [s for s in scores if s["id"] in near_null and not s["occupied"]]
    counts = {
        "strike_slip_placed": len(ss),
        "strike_slip_centre_below_d3": len(near_null),
        "strike_slip_centre_below_half_d3": sum(r < 0.5 for r in ss.values()),
        "strike_slip_centre_without_data": int(sum(np.isnan(r) for r in ss.values())),
        "thrust_placed": len(th),
        "thrust_centre_below_d3": sum(r < BELOW for r in th.values()),
        "below_d3_in_fit": len(fitted),
        "below_d3_in_fit_reaching_high_support_class": int(sum(bool(s["high_own"]) for s in fitted)),
    }
    print(json.dumps(counts, indent=1), flush=True)

    published = load_json(os.path.join(a.root, "T022_fit.json"))["primary"]
    layout = t22.Layout()
    rows = []
    for stratum in t22.STRATA:
        tiles = {t for t, v in design["tiles"].items() if v["stratum"] == stratum}
        fit = t22.fit_rows(scores, "high_own", tiles)
        key = "primary" + stratum                 # the bootstrap seed key of the registered fit
        control = t22.stratum_curve(fit, "high_own", layout, boot=BOOT_CHECK, key=key)
        without = t22.stratum_curve([r for r in fit if r["id"] not in near_null], "high_own", layout,
                                    boot=t22.BOOT, key=key)
        for d in t22.DURATIONS_D:
            target = "duration=%d" % d
            pub = published[stratum]["by_target"][target]
            new = without["by_target"][target]
            label = published[stratum]["labels"][str(d)]
            point = control["by_target"][target]["A50_mm"]
            rows.append({
                "stratum": stratum, "duration_d": d,
                "published_A50_mm": pub["A50_mm"], "published_ci90_low_mm": pub["A50_ci90_mm"][0],
                "published_ci90_high_mm": pub["A50_ci90_mm"][1], "published_label": label,
                "without_A50_mm": new["A50_mm"], "without_ci90_low_mm": new["A50_ci90_mm"][0],
                "without_ci90_high_mm": new["A50_ci90_mm"][1], "without_label": without["labels"][d],
                "label_changed": without["labels"][d] != label,
                # refit of all rows minus the published value: shows that the refit code is the published one
                "point_check_diff_mm": 0.0 if point == pub["A50_mm"] else point - pub["A50_mm"],
            })
            print(stratum, d, label, without["labels"][d], flush=True)
    counts["labels"] = len(rows)
    counts["labels_changed"] = sum(r["label_changed"] for r in rows)
    counts["point_check_max_abs_diff_mm"] = max(abs(r["point_check_diff_mm"]) for r in rows)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "a50_refit.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "counts.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(counts, f, indent=1)
        f.write("\n")
    print("labels changed: %d of %d" % (counts["labels_changed"], len(rows)))


if __name__ == "__main__":
    main()
