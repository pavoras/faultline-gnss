"""Assemble a T021 station stage from independently verified station records.

The cache contains all lags. The ordinary station script can therefore redo
individual stations in a working copy during an injection.
"""
import argparse
import csv
import datetime as dt
from functools import partial
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path
import time

import numpy as np

import lineA_cache as cache
import lineA_station_stage as st
from faultline import station_stage as ss
from faultline import lock, io_ngl


def settings_for(names, end_mjd, daily_dir):
    """The frozen station layout and fingerprint used by the working copy."""
    lags = ss.LAGS

    code_sha = st.sha256_file(ss.__file__)
    settings = dict(
        stage_version=ss.STAGE_VERSION, code_sha256=code_sha,
        other_code_sha256=dict(script=st.sha256_file(st.__file__),
                               executed_script=st.sha256_file(__file__),
                               lock=st.sha256_file(lock.__file__),
                               io_ngl=st.sha256_file(io_ngl.__file__)),
        numpy_version=np.__version__,
        lags=list(lags), grid_origin_mjd=ss.GRID_ORIGIN_MJD, end_mjd=end_mjd,
        end_date=io_ngl.mjd_to_date(end_mjd).isoformat(), daily_dir=daily_dir,
        n_stations=len(names),
        stations_sha256=hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest(),
        method=dict(
            clean_window_days=ss.CLEAN_WINDOW_DAYS, clean_n_sigma=ss.CLEAN_N_SIGMA,
            clean_floor_mm=list(ss.CLEAN_FLOOR_MM), clean_max_run_days=ss.CLEAN_MAX_RUN_DAYS,
            clean_run_max_step_days=ss.CLEAN_RUN_MAX_STEP_DAYS,
            rate_separation_days=ss.RATE_SEPARATION_DAYS, rate_span_factor=ss.RATE_SPAN_FACTOR,
            rate_short_divisor=ss.RATE_SHORT_DIVISOR,
            rate_min_pairs=ss.RATE_MIN_PAIRS,
            rate_fallback_min_pairs=ss.RATE_FALLBACK_MIN_PAIRS,
            seasonal_window_days=ss.SEASONAL_WINDOW_DAYS, periods_days=list(ss.PERIODS_DAYS),
            phase_epoch_mjd=ss.PHASE_EPOCH_MJD, seasonal_min_years=ss.SEASONAL_MIN_YEARS,
            reject_n_sigma=ss.REJECT_N_SIGMA, seasonal_max_passes=ss.SEASONAL_MAX_PASSES,
            seasonal_tol_mm=ss.SEASONAL_TOL_MM, window_centre_tol=ss.WINDOW_CENTRE_TOL,
            scale_min_years=ss.SCALE_MIN_YEARS, scale_tau_factor=ss.SCALE_TAU_FACTOR,
            scale_floor_mm=ss.SCALE_FLOOR_MM, scale_min_points=ss.SCALE_MIN_POINTS,
            descriptive_tau_factor=ss.DESCRIPTIVE_TAU_FACTOR, z_clip=ss.Z_CLIP),
        units=dict(R="mm", z="1", center="mm", scale="mm", rate="mm/yr", seasonal_coef="mm",
                   outlier_dev="mm", grid="MJD"))
    settings["fingerprint"] = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return settings


def manifest(directory):
    with open(Path(directory) / "index.csv", newline="", encoding="utf-8") as f:
        result = {}
        for row in csv.DictReader(f):
            name, sha = row["station"], row["source_sha256"]
            if name in result or len(sha) != 64 or len(bytes.fromhex(sha)) != 32:
                raise ValueError("invalid daily manifest entry for " + name)
            result[name] = sha
        return result


def station_key(name, sha, end, method, arrays):
    # The source checksum alone does not distinguish an overlay from its
    # parent. Include every input to compute_station, after the date cut.
    return cache.digest(name, sha, end, method,
                        *(arrays[k] for k in ("mjd", "east", "north", "up", "bad_sigma")))


def station(task, publish=True, audit=None, use_cache=True):
    name, sha, end, directory, method = task
    start = time.perf_counter()
    arrays, meta = lock.load_station_prelock(name, end=end, daily_dir=directory)
    if sha != meta.get("source_sha256"):
        raise RuntimeError("daily manifest checksum differs for " + name)
    key = station_key(name, sha, end, method, arrays)

    def build():
        enu = np.stack([arrays[k] for k in ("east", "north", "up")], axis=1)
        res = ss.compute_station(arrays["mjd"], enu, arrays["bad_sigma"], "d2", ss.LAGS,
                                 ss.GRID_ORIGIN_MJD, end)
        for p in res["per_lag"].values():
            del p["D"], p["grid"]
        return res

    if not use_cache:
        return build(), False, time.perf_counter() - start
    res, hit = cache.record("stations", key, build, publish=publish, audit=audit)
    res["per_lag"] = {int(k): p for k, p in res["per_lag"].items()}
    return res, hit, time.perf_counter() - start


def _worker(task, publish, options):
    audit = cache.Audit(*options)
    res, _, elapsed = station(task, publish, audit)
    return res, audit, elapsed


def allocate(root, specs, files):
    """Every row is written before the stage is marked complete."""
    for fn, (shape, dtype, *_) in files.items():
        np.lib.format.open_memmap(root / fn, mode="w+", shape=shape, dtype=dtype)
    for lag, (grid, years, layout) in specs.items():
        dst = root / ("lag%d" % lag)
        dst.mkdir()
        np.save(dst / "grid.npy", grid)
        np.save(dst / "scale_years.npy", years.astype(np.int16))
        for fn, (shape, dtype, _) in layout.items():
            np.lib.format.open_memmap(dst / fn, mode="w+", shape=shape, dtype=dtype)


def redo_rows(root, settings, stations, coords, specs, files, source):
    """Check the existing working copy and return the rows marked by the injection."""
    if not (root / "station_stage.json").is_file():
        raise RuntimeError("no baseline to update")
    done = st.prepare_root(root, "d2", settings, stations, coords, specs, files, False, print)
    pending = []
    for name, row in stations.items():
        status = done[name]["status"]
        if status == "redo":
            pending.append(row)
        elif status not in st.FINISHED or done[name]["source_sha256"] != source[name]:
            raise RuntimeError("baseline station differs from manifest: " + name)
    return pending


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--injected", action="store_true")
    cache.add_options(parser)
    parser.add_argument("--verify-scope", default="")
    mode, rest = parser.parse_known_args(argv)
    args = st.parse_args(rest)
    start = time.perf_counter()
    _, end = lock.check_range(None, dt.date.fromisoformat(args.end))
    if args.kernel != "d2" or not args.stations or end <= ss.GRID_ORIGIN_MJD or args.restart:
        raise ValueError("expected a global d2 tile")
    root = Path(args.out) / "d2"
    directory = os.path.abspath(args.daily_dir)
    coords = st.read_index(directory)
    names = st.read_station_list(args.stations)
    if not names or len(set(names)) != len(names):
        raise ValueError("empty or duplicate station list")
    source = manifest(lock.DEFAULT_DAILY_DIR)
    settings = settings_for(names, end, directory)
    method = cache.digest(cache.version(st, ss, lock, io_ngl), st.sha256_file(__file__),
                          "d2", settings["method"], ss.LAGS, ss.GRID_ORIGIN_MJD)
    specs = st.array_specs(len(names), ss.LAGS, ss.GRID_ORIGIN_MJD, end)
    files = st.station_specs(len(names))
    stations = {name: i for i, name in enumerate(names)}
    if mode.injected:
        pending = redo_rows(root, settings, stations, coords, specs, files, source)
    else:
        pending = range(len(names))
        lines = ["row,station,lat,lon,height"]
        lines += ["%d,%s,%s,%s,%s" % ((i, name) + coords[name]) for i, name in enumerate(names)]
        root.mkdir(parents=True)
        st.write_text_atomic(str(root / "stations.csv"), "\n".join(lines) + "\n")
        st.write_text_atomic(str(root / st.OUTLIER_WORK), st.OUTLIER_HEADER)
        st.write_stage_json(root, "d2", settings, "running", None)
        allocate(root, specs, files)
    tasks = [(names[i], source[names[i]], end, directory, method) for i in pending]
    options = (mode.verify, mode.verify_seed, mode.verify_scope)
    work = partial(_worker, publish=not mode.injected, options=options)
    audit, seconds = cache.Audit(*options), 0.0
    with Pool(args.processes) as pool:
        for base in range(0, len(tasks), 512):
            batch, rows = [], []
            for i, (res, counts, elapsed) in zip(pending[base:base + 512], pool.imap(work, tasks[base:base + 512])):
                audit.merge(counts)
                seconds += elapsed
                for lag, (grid, years, _) in specs.items():
                    p = res["per_lag"][lag]
                    if p["R"].shape != (len(grid), 3) or not np.array_equal(p["scale_years"], years):
                        raise RuntimeError("station layout mismatch for " + names[i])
                batch.append((i, res))
                rows.append(st.done_row(names[i], i, res, source[names[i]], elapsed, ""))
            st.write_batch(root, specs, files, batch)
            st.append_outliers(root / st.OUTLIER_WORK, batch)
            st.append_done(root / "done.csv", rows)
            print("%d / %d stations (%d cached)" % (base + len(batch), len(tasks), audit.hits), flush=True)
    counts = st.collect_counts(root, specs, stations)
    counts["last_run"] = dict(n_processed=len(tasks), n_error=0, processes=args.processes, cache=audit.summary(),
                              wall_seconds=round(time.perf_counter() - start, 1), worker_seconds=round(seconds, 1))
    st.write_stage_json(root, "d2", settings, "complete", counts)


if __name__ == "__main__":
    main()
