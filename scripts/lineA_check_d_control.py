#!/usr/bin/env python
"""Synthetic control of check (d) (scripts/lineA_check_d.py) on a part of the real coverage.

Question: does the rule of check (d) fail, or leave undetermined, the fields on
which the first-form copies give too few large values (copies / field below
0.7 at a percentile tier 1 uses, D008), and does it pass the fields on which
the copies are valid?

Coverage. The sites within `--radius-km` of `--centre` in a station-stage
output (default: the run of T003); only the pattern of valid values of lag 3
is read (finite z, not flagged descriptive), at the grid times whose window
ends before 2018-01-01. No value of the data is used. Stations closer than
2 km are merged into sites as in the network stage; the synthetic output has
one station per site.

Noise. The noise models of `lineA_reference_check.NoiseModel` with the
spatial structure of the synthetic battery T012/T013 (correlated parts with
lengths 1100 and 100 km, shares 0.45 and 0.10, no common mode; coloured over
one lag):
  M1  Gaussian;  M2  Student t (3 d.f.) own noise;  M5  M2 with offsets at
  single sites (0.035 per site and year, heights 3 to 13);  M7  M2 with the
  model-B fractions of T010 at lag 120;  B  model B at every site;
  M6  scale factors sqrt(5 / chi-square(5)) shared by the sites of each of
      four quadrants of the cut-out (median latitude and longitude), white in
      time, all components (`--regional-tail-df 5`);
  S<c>  M1 (or M7: S<c>-M7) with a two-point variance scale 1 - c or 1 + c,
      equally likely, drawn per quadrant and grid time, white in time, shared
      by the three components;
  S<c>-q  the same in one quadrant only (the others plain M1);
  S<c>-e  the same in the last 3/8 of the grid times only.
With `--full-coverage` (a diagnostic) every site is valid at every grid time
and the output tags end in "_full".
The scale enters through the `regional` factors of `NoiseModel.component`
(each site brought back to unit robust spread afterwards).

Each field is written as a station-stage output (z = R; pass A is checked)
and checked with `lineA_check_d.py run` and `judge` (lag 3, pass A, 8 copies,
seed 14, all grid times for the bulk values). Summary per field, block and
class: the verdicts of E and bulk, and the copies / field ratio of the
detection values at the 99.9th, 99.99th and 99.999th percentiles (smallest
over the four streams of the class), per block and over all blocks together.

Usage
  py scripts/lineA_check_d_control.py --out D:/Faultline/runs/T014_control --models M1,S0.2 --seeds 21,22
  py scripts/lineA_check_d_control.py --out D:/Faultline/runs/T014_control --summary
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from faultline import network_stage as ns  # noqa: E402
import lineA_check_d as chk  # noqa: E402
import lineA_reference_check as rc  # noqa: E402
import lineA_additivity_diagnostic as add  # noqa: E402

RUN_DEFAULT = r"D:\Faultline\derived\lineA_v0\d2"
B_FILE = r"D:\Faultline\runs\T010_additivity\T010_result.json"
LAG = 3
FIELD_STREAM = 31                       # seeds [seed, 31, model index, lag]
SCALE_STREAM = 32
WIDE = dict(lengths_km=[1100.0, 100.0], shares=[0.45, 0.10], common_share=0.0)
MODELS = ("M1", "M2", "M5", "M7", "B", "M6", "S0.05", "S0.1", "S0.2", "S0.3", "S0.5", "S0.2-M7", "S0.5-M7",
          "S0.3-q", "S0.5-e")


def coverage(run, centre, radius_km, lag=LAG):
    """Sites within radius_km of centre and their valid pattern before 2018-01-01:
    (lat, lon, three bool arrays (n_sites, n_times), grid)."""
    names, lat, lon = [], [], []
    with open(os.path.join(run, "stations.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names.append(row["station"])
            lat.append(float(row["lat"]))
            lon.append(float(row["lon"]))
    lat, lon = np.array(lat), np.array(lon)
    d = ns.great_circle_km(centre[0], centre[1], lat, lon)
    sel = np.flatnonzero(d <= radius_km)
    d_lag = os.path.join(run, "lag%d" % lag)
    grid = np.load(os.path.join(d_lag, "grid.npy"))
    n_t = add.kept_times(grid, add.window_end_days(run, lag), chk.CUTOFF_MJD)
    desc = np.load(os.path.join(d_lag, "descriptive.npy"))[sel]
    sites = ns.Sites(lat[sel], lon[sel])
    masks = []
    for c, comp in enumerate(ns.COMPONENTS):
        z = np.load(os.path.join(d_lag, "z_%s.npy" % comp), mmap_mode="r")
        v = np.isfinite(np.asarray(z[sel, :n_t])) & ~desc[:, c][:, None]
        m = np.zeros((sites.n_sites, n_t), dtype=bool)
        np.logical_or.at(m, sites.site_of_station, v)
        masks.append(m)
    keep = np.flatnonzero(np.any(masks[0] | masks[2], axis=1))
    return sites.lat[keep], sites.lon[keep], [m[keep] for m in masks], grid[:n_t]


def model_spec(name):
    """(base model, scale c, scale kind 'all' | 'quadrant' | 'episode' | None)."""
    if name.startswith("S"):
        parts = name[1:].split("-")
        c = float(parts[0])
        base = "M7" if "M7" in parts[1:] else "M1"
        kind = "quadrant" if "q" in parts[1:] else "episode" if "e" in parts[1:] else "all"
        return base, c, kind
    return name, 0.0, None


def make_field(name, seed, xyz, masks, width, b_fractions):
    base, c, kind = model_spec(name)
    noise = "gaussian" if base in ("M1", "M6") else "student"
    model = rc.NoiseModel(xyz, WIDE["lengths_km"], WIDE["shares"], WIDE["common_share"], noise=noise,
                          regional_tail_df=5.0 if base == "M6" else 0.0)
    n_t = masks[0].shape[1]
    idx = MODELS.index(name)
    rng = np.random.default_rng([seed, FIELD_STREAM, idx, LAG])
    regional = model.regional_scale(n_t, np.random.default_rng([seed, SCALE_STREAM, idx, LAG]))
    if c > 0:
        srng = np.random.default_rng([seed, SCALE_STREAM, idx, LAG, 1])
        s = np.where(srng.random((rc.N_REGIONS, n_t)) < 0.5, 1.0 - c, 1.0 + c)
        if kind == "quadrant":
            s[1:] = 1.0
        elif kind == "episode":
            s[:, :n_t * 5 // 8] = 1.0
        regional = np.sqrt(s).astype(np.float32)
    offsets = (0.035 / 365.25, (3.0, 13.0), np.random.default_rng([seed, FIELD_STREAM + 100, idx, LAG])) \
        if base == "M5" else None
    b_rows, b_rng = {"H": None, "U": None}, None
    if base in ("M7", "B"):
        fr = b_fractions if base == "M7" else {"H": 1.0, "U": 1.0}
        b_rng = np.random.default_rng([seed, FIELD_STREAM + 200, idx, LAG])
        b_rows = model.b_sites(fr, b_rng)
    out = []
    for comp in range(3):
        x = model.component(n_t, width, rng, offsets=offsets, regional=regional,
                            b_rows=b_rows["U" if comp == 2 else "H"], b_rng=b_rng)
        x[~masks[comp]] = np.nan
        out.append(x)
    return out, model.region


def write_stage(path, lat, lon, grid, arrays):
    d = os.path.join(path, "lag%d" % LAG)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(path, "stations.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "station", "lat", "lon", "height"])
        for i in range(len(lat)):
            w.writerow([i, "S%05d" % i, "%.6f" % lat[i], "%.6f" % lon[i], "0.0"])
    with open(os.path.join(path, "station_stage.json"), "w", encoding="utf-8") as f:
        json.dump({"end_mjd": chk.CUTOFF_MJD, "synthetic": True}, f)
    np.save(os.path.join(d, "grid.npy"), np.asarray(grid, dtype=np.int32))
    np.save(os.path.join(d, "descriptive.npy"), np.zeros((len(lat), 3), dtype=bool))
    for comp, x in zip(ns.COMPONENTS, arrays):
        np.save(os.path.join(d, "z_%s.npy" % comp), x)
        np.save(os.path.join(d, "R_%s.npy" % comp), x)


def check_args(args):
    return ["--lags", str(LAG), "--passes", "A", "--copies", str(args.copies), "--bulk-cells", "0"]


def run_one(args, name, seed, cov, b_fractions):
    lat, lon, masks, grid = cov
    tag = "%s_s%d%s" % (name, seed, "_full" if args.full_coverage else "")
    base = os.path.join(args.out, tag)
    if os.path.isfile(os.path.join(base, "out", "T014_result.json")):
        return
    shutil.rmtree(base, ignore_errors=True)
    t0 = time.perf_counter()
    width = int(round(LAG / max(int(grid[1] - grid[0]), 1)))
    arrays, _ = make_field(name, seed, ns.unit_vectors(lat, lon), masks, width, b_fractions)
    write_stage(os.path.join(base, "stage"), lat, lon, grid, arrays)
    del arrays
    chk.main(["run", "--run", os.path.join(base, "stage"), "--out", os.path.join(base, "out"), "--ring-config", "",
              "--processes", str(args.processes), "--threads", "2"] + check_args(args))
    chk.main(["judge", "--out", os.path.join(base, "out")] + check_args(args))
    shutil.rmtree(os.path.join(base, "stage"), ignore_errors=True)
    shutil.rmtree(os.path.join(base, "out", "network"), ignore_errors=True)
    print("%s: %.0f s" % (tag, time.perf_counter() - t0), flush=True)


def true_ratios(res, key, cls):
    """Smallest copies/field ratio over the streams of a class at the tail percentiles."""
    pct = [float(q) for q in res["percentiles"]]
    out = []
    for q in chk.TAIL_PERCENTILES:
        qi = pct.index(q)
        vals = []
        for stream, levels in res["field"]["levels"][key].items():
            if stream.endswith(cls):
                r = chk.bulk_row(levels[qi], [c["shares"][key][stream][qi] for c in res["copies"]])
                if r["ratio"] is not None:
                    vals.append(r["ratio"])
        out.append(min(vals) if vals else None)
    return out


def summary(out_dir):
    lines = ["field  block class  verdict  E_whole dE(se) | E_q75 dE(se) | bulk worst  | true ratio 99.9/99.99/99.999 "
             "block | all blocks"]
    table = []
    for tag in sorted(os.listdir(out_dir)):
        path = os.path.join(out_dir, tag, "out", "T014_result.json")
        if not os.path.isfile(path):
            continue
        result = json.load(open(path, encoding="utf-8"))
        res = json.load(open(os.path.join(out_dir, tag, "out", "lag%d_A.json" % LAG), encoding="utf-8"))
        for v in result["rows"]:
            b, cls = str(v["block"]), v["class"]
            tr_b, tr_all = true_ratios(res, b, cls), true_ratios(res, "all", cls)
            e = v["E"]
            worst = min((x for x in v["bulk"] if x["ratio"] is not None), key=lambda x: x["ratio"] - 2.4 * x["se"],
                        default=None)
            bulk_v = chk.combine([x["verdict"] for x in v["bulk"]])
            row = {"field": tag, "block": v["block"], "class": cls, "verdict": v["verdict"],
                   "E_verdict": e["verdict"], "bulk_verdict": bulk_v,
                   "E_whole": [e["whole"]["dE"], e["whole"]["se"]], "E_q75": [e["q75"]["dE"], e["q75"]["se"]],
                   "bulk_worst": None if worst is None else [worst["stream"], worst["percentile"], worst["ratio"],
                                                              worst["se"]],
                   "true_block": tr_b, "true_all": tr_all}
            table.append(row)

            def f(x):
                return "%.4f" % x if x is not None else "-"

            def g(x):
                return "%.2f" % x if x is not None else "-"

            lines.append("%-12s %3d %s  %-12s E %-12s %s(%s) | %s(%s) | bulk %-12s %s | %s | %s" % (
                tag, v["block"], cls, v["verdict"], e["verdict"], f(e["whole"]["dE"]), f(e["whole"]["se"]),
                f(e["q75"]["dE"]), f(e["q75"]["se"]), bulk_v,
                "-" if worst is None else "%s q%g %.2f+-%.2f" % (worst["stream"], worst["percentile"],
                                                                 worst["ratio"], worst["se"]),
                "/".join(g(x) for x in tr_b), "/".join(g(x) for x in tr_all)))
    with open(os.path.join(out_dir, "control_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "control_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(table, fh, indent=1)
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default=RUN_DEFAULT, help="station-stage output whose coverage is used")
    ap.add_argument("--centre", default="36.0,-119.0")
    ap.add_argument("--radius-km", type=float, default=550.0)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default="21,22")
    ap.add_argument("--copies", type=int, default=chk.COPIES_DEFAULT)
    ap.add_argument("--processes", type=int, default=3)
    ap.add_argument("--geometry-only", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--full-coverage", action="store_true",
                    help="diagnostic: every site valid at every grid time (the real pattern is not used)")
    args = ap.parse_args(argv)
    if args.summary:
        summary(args.out)
        return
    centre = [float(x) for x in args.centre.split(",")]
    os.makedirs(args.out, exist_ok=True)
    cov = coverage(args.run, centre, args.radius_km)
    lat, lon, masks, grid = cov
    if args.full_coverage:
        masks = [np.ones_like(m) for m in masks]
        cov = (lat, lon, masks, grid)
    xyz = ns.unit_vectors(lat, lon)
    members = {k: ns.neighbourhood_members(xyz, r, s) for k, (r, s) in ns.NEIGHBOURHOODS.items()}
    geo = chk.Geometry(xyz, members)
    info = {"centre": centre, "radius_km": args.radius_km, "sites": int(len(lat)), "grid_times": int(len(grid)),
            "grid_first_last": [int(grid[0]), int(grid[-1])], "dense": int(geo.dense.sum()),
            "judged": int(len(geo.rows)), "blocks": [int((geo.block == b).sum()) for b in range(geo.n_blocks)],
            "valid_share": [float(m.mean()) for m in masks]}
    print(json.dumps(info), flush=True)
    with open(os.path.join(args.out, "coverage.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    if args.geometry_only:
        return
    b_fractions = rc.b_fractions_from_file(B_FILE, [120])[120]
    for name in args.models.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            run_one(args, name, seed, cov, b_fractions)
    summary(args.out)


if __name__ == "__main__":
    main()
