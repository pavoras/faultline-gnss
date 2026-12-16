"""Network stage for the regional real-data commands of T021.

All site fields, detection tables, reference counts and summaries use the
station and network layouts of variant P. Each invocation has a fresh output
directory. Only independent rows and independent lag/pass jobs run concurrently.
"""
import argparse
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path
import time

import numpy as np

import lineA_cache as cache
import lineA_network_stage as nw
import lineA_station_stage as st
import lineA_tile_rings as rings
import lineA_tile_statistics as stats
from faultline import lock, network_stage as ns, seasonal as se


def site_sources(run, sites):
    """Source identities in station order within each site, including grouped stations."""
    done = st.read_done(os.path.join(run, "done.csv"))
    names = nw.read_stations(run)[0]
    groups = [[] for _ in range(sites.n_sites)]
    for name, site in zip(names, sites.site_of_station):
        row = done[name]
        if row["status"] not in st.FINISHED or not row["source_sha256"]:
            raise RuntimeError("missing station provenance for " + name)
        groups[site].append((name, row["source_sha256"]))
    return groups


def _scale_block(task, audit=None):
    path, lag, grid, pas, rows, identities, version, publish = task
    desc = None
    if pas == "B":
        residual = [np.load(path / ("resB_%s.npy" % c), mmap_mode="r")[rows] for c in ns.COMPONENTS]
        z, desc = ns.scale_sites(grid, residual, lag)
    else:
        z = np.stack([np.load(path / ("zA_%s.npy" % c), mmap_mode="r")[rows] for c in ns.COMPONENTS])
    q = z.copy()
    sums = [se.new_summary() for _ in ns.COMPONENTS]
    for c, acc in enumerate(sums):
        for i, row in enumerate(z[c]):
            if not np.isfinite(row).any():
                continue
            if pas == "A":
                key = cache.digest(version, identities[i], lag, c, row)
                (values, add), _ = cache.record("seasonal", key, lambda: stats.scaled(row, grid),
                                                publish=publish, audit=audit)
            else:
                values, add = stats.scaled(row, grid)
            q[c, i] = values
            for name in acc:
                acc[name] += add[name]
    return rows, q, z if pas == "B" else None, desc, sums


def _worker(task):
    block, options = task
    audit = cache.Audit(*options)
    return _scale_block(block, audit), audit


def scale_fields(ctx, pool, lag, grid, pas, sources, version, publish, audit):
    """Only member sites need the seasonal calculation. Collect samples in site order."""
    path = Path(ctx.lag_out(lag))
    zone = np.flatnonzero(ctx.zone)
    shape = (3, ctx.n_sites, len(grid))
    if pas == "A":
        q = np.stack([np.load(path / ("zA_%s.npy" % c), mmap_mode="r") for c in ns.COMPONENTS])
    else:
        z_b = np.full(shape, np.nan, np.float32)
        desc = np.ones((ctx.n_sites, 3), bool)
        q = z_b.copy()
    acc = [se.new_summary() for _ in ns.COMPONENTS]
    tasks = [(path, lag, grid, pas, rows, [sources[i] for i in rows], version, publish)
             for rows in (zone[i:i + 24] for i in range(0, len(zone), 24))]
    options = audit.rate, audit.seed, audit.scope
    for (rows, block, z, d, sums), counts in pool.imap(_worker, ((t, options) for t in tasks)):
        audit.merge(counts)
        q[:, rows] = block
        if pas == "B":
            z_b[:, rows] = z
            desc[rows] = d
        for total, add in zip(acc, sums):
            for name in total:
                total[name] += add[name]
    for i, c in enumerate(ns.COMPONENTS):
        np.save(path / ("q%s_%s.npy" % (pas, c)), q[i])
        if pas == "B":
            np.save(path / ("zB_%s.npy" % c), z_b[i])
    if pas == "B":
        np.save(path / "descriptiveB.npy", desc)
    return {"%s_%s" % (pas, c): se.finish_summary(a) for c, a in zip(ns.COMPONENTS, acc)}


def reduce_field(sites, path, omit=None):
    """Read in station order once, retaining the original grouped medians."""
    data = np.load(path, mmap_mode="c")
    if omit is not None:
        data[omit] = np.nan
    return sites.reduce(data)


def build_fields(ctx, sites, pool, lag, passes, config, masks, sources, version, publish, threads, audit):
    start = time.perf_counter()
    grid = ctx.grid(lag)
    if len(grid) and grid.max() >= lock.LOCK_MJD:
        raise lock.LockViolation("network grid reaches the date lock")
    src, dst = Path(ctx.lag_in(lag)), Path(ctx.lag_out(lag))
    dst.mkdir()
    cfg = {g: ns.ring_settings(config, lag, g) for g in ns.GROUPS}
    info = {"key": nw._fields_key(ctx, lag, passes, cfg), "lag": lag, "n_times": len(grid), "ring": cfg}
    if "A" in passes:
        desc = np.load(src / "descriptive.npy")
        for i, c in enumerate(ns.COMPONENTS):
            np.save(dst / ("zA_%s.npy" % c), reduce_field(sites, src / ("z_%s.npy" % c), desc[:, i]))
    if "B" in passes:
        rows = np.flatnonzero(ctx.zone)
        share = {}
        for group, comps in ns.GROUPS.items():
            spec = cfg[group]
            key = spec["inner_km"], spec["outer_km"]
            if spec["enabled"] and key not in masks:
                masks[key] = rings.membership(sites.xyz, ctx.zone, *key)
            valid = ring = 0
            for c in comps:
                r = reduce_field(sites, src / ("R_%s.npy" % c))
                med = (rings.median(r, rows, masks[key], spec["min_sites"], threads)
                       if spec["enabled"] else np.full_like(r, np.nan))
                valid += int(np.isfinite(r).sum())
                ring += int(np.isfinite(med).sum())
                np.save(dst / ("ring_%s.npy" % c), med)
                np.save(dst / ("resB_%s.npy" % c), r - med)
                del r, med
            share[group] = ring / valid if valid else None
        info["ring_share_of_valid_values"] = share
    seasonal = {}
    for pas in passes:
        seasonal.update(scale_fields(ctx, pool, lag, grid, pas, sources, cache.digest(version, grid), publish, audit))
    if "B" in passes:
        desc = np.load(dst / "descriptiveB.npy")
        info["sites_counting_in_pass_B"] = {c: int((~desc[:, i]).sum()) for i, c in enumerate(ns.COMPONENTS)}
    info["seasonal"] = seasonal
    info["seconds"] = round(time.perf_counter() - start, 2)
    nw.write_json(str(dst / "fields.json"), info)
    return info


def detect(field, neighbourhoods, thresholds, grid, maximum):
    rows, dense, valid = stats.dense(field, neighbourhoods, tuple(thresholds))
    del field
    tables, season = {}, {}
    for name, stat in list(dense):
        v, f, n = dense.pop((name, stat))
        stream = name + "_" + stat
        factor, season[stream] = se.pooled_factor(v, grid)
        g = factor.astype(np.float32)[None, :]
        v /= g
        f /= g
        ladder = thresholds[stat]
        level = 0
        while level < len(ladder) - 1 and int((v > ladder[level]).sum()) > maximum:
            level += 1
        floor = float(ladder[level])
        # Column first, then ascending centre index, including tied values.
        c, r = np.nonzero((v > floor).T)
        tables[stream] = dict(site=rows[name][r].astype(np.int32), t=c.astype(np.int32), value=v[r, c],
                              full=f[r, c], n=n[r, c], floor=floor, stat=stat, neighbourhood=name)
    return tables, valid, season


def run_pass(task):
    run, out, settings, lag, pas, fields = task
    ctx = nw.Context(run, out, settings)
    path = Path(ctx.lag_out(lag))
    grid = ctx.grid(lag)
    if len(grid) and grid.max() >= lock.LOCK_MJD:
        raise lock.LockViolation("detection grid reaches the date lock")
    start = time.perf_counter()
    tables, valid, season = detect(ctx.field(lag, pas), ctx.neighbourhoods, ctx.thresholds, grid,
                                   settings["max_detections"])
    nw.save_tables(path / ("detections_real_%s.npz" % pas), tables)
    counts = ctx.stream_counts(tables, grid, lag)
    seconds = {"real": round(time.perf_counter() - start, 2), **dict.fromkeys(nw.KINDS, 0.0)}
    summary = {"streams": {}, "seconds": seconds, "season_factors": season}
    arrays = {"valid_H": valid["H"], "valid_U": valid["U"]}
    for stream, t in tables.items():
        real = counts[stream]
        summary["streams"][stream] = {"thresholds": ctx.thresholds[t["stat"]], "floor": t["floor"],
                                       "n_detections": len(t["site"]),
                                       "real": [None if x < 0 else int(x) for x in real]}
        arrays["real__" + stream] = real
    summary = json.loads(json.dumps(summary, default=nw._json_default))
    key = nw.reference_key(ctx, lag, pas, fields)
    np.savez_compressed(path / ("reference_%s.npz" % pas), key=key, summary=json.dumps(summary), **arrays)
    return lag, pas, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "out", "region", "ring-config", "lags", "passes"):
        parser.add_argument("--" + arg, required=True)
    for arg in ("processes", "threads", "seasonal-max-lag"):
        parser.add_argument("--" + arg, required=True, type=int)
    parser.add_argument("--seasonal-scale", required=True, choices=["site"])
    parser.add_argument("--seasonal-stat", required=True, choices=["region"])
    parser.add_argument("--injected", action="store_true", help="read the baseline cache without adding records")
    cache.add_options(parser)
    parser.add_argument("--verify-scope", default="")
    args = parser.parse_args(argv)
    audit = cache.Audit(args.verify, args.verify_seed, args.verify_scope)
    start = time.perf_counter()
    run, out = os.path.abspath(args.run), os.path.abspath(args.out)
    lags = sorted(map(int, args.lags.split(",")))
    passes = args.passes.split(",")
    if not set(lags) <= set(nw.find_lags(run)) or max(lags) > args.seasonal_max_lag:
        parser.error("expected seasonally scaled lags present in the station run")
    if passes not in (["A"], ["A", "B"]):
        parser.error("expected A or A,B")
    region = list(map(float, args.region.split(",")))
    config = nw.read_json(args.ring_config)
    settings = dict(seed=1, n1=0, n2=0, n1_shift=0, n2_rounds=nw.ref.COMPLETION_ROUNDS,
                    n1_rescale="unit", n2_rescale="unit", chunk=None, max_detections=2_000_000,
                    thresholds={k: list(map(float, v)) for k, v in ns.DEFAULT_THRESHOLDS.items()},
                    seasonal_scale=args.seasonal_scale, seasonal_stat=args.seasonal_stat,
                    seasonal_max_lag=args.seasonal_max_lag, region=region)
    station_json = (Path(run) / "station_stage.json").read_bytes()
    meta = json.loads(station_json)
    lock.check_range(None, meta["end_mjd"])
    if meta["state"] != "complete":
        raise RuntimeError("incomplete station stage")
    os.makedirs(out)
    sites = nw.build_geometry(run, out)
    ctx = nw.Context(run, out, settings)
    sources = site_sources(run, sites)
    version = cache.digest(cache.version(stats, se, ns, nw), Path(__file__).read_bytes(), meta["end_mjd"],
                           meta["code_sha256"], meta["method"], meta["kernel"], meta["lags"],
                           args.seasonal_scale, args.seasonal_max_lag)
    summary = {
        "stage_version": nw.STAGE_VERSION, "run": run, "seed": settings["seed"],
        "n1_copies": 0, "n2_copies": 0, "n1_shift_copies": 0,
        "n2_rounds": settings["n2_rounds"], "n2_rescale": settings["n2_rescale"],
        "n1_rescale": settings["n1_rescale"], "split_limit": None, "split_move": None, "n2_split_move": None,
        "passes": passes, "lags": {}, "n_stations": len(sites.site_of_station), "n_sites": sites.n_sites,
        "sites_with_several_stations": int((sites.n_stations > 1).sum()),
        "neighbourhoods": {name: {"radius_km": r, "size": k,
                                  "usable": int((ctx.neighbourhoods[name].size >= ns.MIN_VALID_SITES).sum())}
                           for name, (r, k) in ns.NEIGHBOURHOODS.items()},
        "ring_config": config, "max_detections": settings["max_detections"],
        "score": "none", "score_rules": None, "gap_members": "regional",
        "seasonal_scale": ctx.seasonal, "seasonal_stat": ctx.seasonal_stat,
        "seasonal_stat_rules": se.STAT_RULES, "seasonal_max_lag": args.seasonal_max_lag,
        "seasonal_rules": se.RULES, "region": region, "region_centre_sites": int(ctx.centres.sum()),
        "region_pass_b_sites": int(ctx.zone.sum()),
        "station_stage_json_sha256": hashlib.sha256(station_json).hexdigest(),
    }
    jobs, masks = [], {}
    with Pool(args.processes) as pool:
        for lag in lags:
            grid = ctx.grid(lag)
            info = build_fields(ctx, sites, pool, lag, passes, config, masks, sources, version,
                                not args.injected, args.threads, audit)
            print("lag %d: fields ready (%.1f s)" % (lag, info["seconds"]), flush=True)
            summary["lags"][str(lag)] = {
                "n_times": len(grid), "first_mjd": int(grid[0]) if len(grid) else None,
                "step_days": int(grid[1] - grid[0]) if len(grid) > 1 else None,
                "fields": {k: v for k, v in info.items() if k != "key"}, "passes": {}}
            jobs.extend((run, out, settings, lag, pas, info) for pas in passes)
        masks.clear()
        for lag, pas, result in pool.imap(run_pass, jobs):
            summary["lags"][str(lag)]["passes"][pas] = result
            print("lag %d pass %s: %s" % (lag, pas, result["seconds"]), flush=True)
    summary["seconds_total"] = round(time.perf_counter() - start, 2)
    summary["cache"] = audit.summary()
    nw.write_json(os.path.join(out, "network_stage.json"), summary)
    return summary


if __name__ == "__main__":
    main()
