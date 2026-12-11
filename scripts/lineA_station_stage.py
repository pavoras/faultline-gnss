#!/usr/bin/env python
"""Line A, per-station stage: lagged kernels, residuals and z for many stations.

For every station and every lag of the ladder the functions of
`faultline.station_stage` (docs/lineA_design.md, section 1) clean the daily
positions, remove a robust rate and seasonal terms from them, and give the
kernel value D, the residual R = D minus its median over the record, and the
standardised residual z, on a time grid that is the same for all stations.
The limits of these steps (short records, the seasonal estimate near steps,
D not being strictly local) are stated in the docstring of that module.
This script runs them for a list of stations and writes the result as arrays
that later stages read as memory maps.

Station data are read only through `faultline.lock.load_station_prelock`: no
epoch on or after 2019-01-01 can enter. `--end` may make the limit earlier,
never later. Neither the earthquake catalogue nor the step list is read. Of
the station index only the columns station, lat, lon, height are used.

Output, one directory per kernel (`d2`, `d1`):
  <out>/<kernel>/stations.csv        row,station,lat,lon,height
  <out>/<kernel>/station_stage.json  settings, lags, kernel, date limit, code
                                     version, counts, and under
                                     `time_convention` the days that the value
                                     at a grid time rests on
  <out>/<kernel>/done.csv            one line per finished station (resume list)
  <out>/<kernel>/lag<tau>/grid.npy           int32 (n_times,) grid times, MJD
  <out>/<kernel>/lag<tau>/R_<c>.npy          float32 (n_stations, n_times), mm
  <out>/<kernel>/lag<tau>/z_<c>.npy          float32 (n_stations, n_times)
                                             c = E, N, U; NaN where invalid
  <out>/<kernel>/lag<tau>/descriptive.npy    bool (n_stations, 3)
  and, small, per lag: center.npy (n_stations, 3) the median of D that was
  subtracted, in mm (D = R + center), n_valid.npy, record_sd.npy
  (n_stations, 3), scale.npy (n_stations, n_years, 3) the yearly scale s in
  mm, scale_years.npy.
What was removed from the positions of each station, per kernel directory:
  rate.npy              float32 (n_stations, 3)     robust rate, mm/yr
  rate_flag.npy         int8 (n_stations,)          0 median of one-year
                        differences, 1 shorter separation (span below three
                        years, or few pairs one year apart), 2 no rate
                        removed, -1 not processed
  seasonal_coef.npy     float32 (n_stations, 3, 9)  constant (not removed) and
                        cosine, sine coefficients of the four periods, mm
  seasonal_applied.npy  bool (n_stations,)          False: no seasonal terms
                        removed (less than three years of data)
  seasonal_passes.npy   int8 (n_stations, 3)        estimates of the seasonal
                        terms made per component (0 none)
  seasonal_converged.npy  bool (n_stations, 3)      True: the last estimate
                        changed no coefficient by 0.02 mm or more. False where
                        seasonal terms were removed: they had not settled
                        within the limit of estimates and are uncertain
  seasonal_last_change.npy  float32 (n_stations, 3) that last change, mm
  outliers.npz          the days dropped as isolated outliers: row (int32,
                        station row), mjd (int32), dev (float32 (n, 3), mm,
                        difference from the 31-day running median, E N U)
  outliers_work.csv     the same, as appended during the run

A station without usable days before the date limit keeps NaN rows (status
`no_data`). Rows of stations not yet processed are NaN as well.

Resumable: after each batch of stations the arrays are flushed, the dropped
days are appended to outliers_work.csv, and then the stations are appended to
done.csv; a later run with the same settings, code and station list skips
them (stations that failed are tried again). outliers.npz is rebuilt at the
end of every run from the stations of the done list. If anything of that
differs (the code includes this script, the modules that read the data, and
the numpy version) the run stops; `--restart` discards the existing output of
the kernel and starts again.

Memory: workers return one station at a time; the parent is the only writer
and holds one batch of stations, never a whole (n_stations, n_times) array.

Examples
  py scripts/lineA_station_stage.py
  py scripts/lineA_station_stage.py --stations docs/sample_stations.txt --out D:\\Faultline\\tmp\\lineA_smoke
"""
import os

# one thread per process: the work is spread over processes
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
from numpy.lib.format import open_memmap  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import DEFAULT_DERIVED_ROOT  # noqa: E402
from faultline import io_ngl as io_ngl_module  # noqa: E402
from faultline import lock as lock_module  # noqa: E402
from faultline import station_stage as ss  # noqa: E402
from faultline.io_ngl import mjd_to_date  # noqa: E402
from faultline.lock import DEFAULT_DAILY_DIR, LOCK_MJD, check_range, load_station_prelock  # noqa: E402

DEFAULT_OUT = os.path.join(DEFAULT_DERIVED_ROOT, "lineA_v0")
BATCH = 48                     # stations written per flush
FILL_ROWS = 512                # rows per chunk when an empty array is created
DONE_FIELDS = ["station", "row", "status", "n_days", "n_nonfinite", "n_bad_sigma", "n_outliers",
               "n_flagged_kept", "n_used", "first_mjd", "last_mjd", "rate_flag", "rate_separation",
               "rate_n_pairs", "seasonal_applied", "n_seasonal_days", "seasonal_passes",
               "seasonal_not_converged", "source_sha256", "seconds", "message"]
OUTLIER_WORK = "outliers_work.csv"
OUTLIER_HEADER = "row,mjd,dev_e,dev_n,dev_u\n"
FINISHED = ("ok", "no_data")


# ----------------------------------------------------------------------------
# small file helpers
# ----------------------------------------------------------------------------

def _tmp(path):
    return "%s.tmp%d" % (path, os.getpid())


def write_text_atomic(path, text):
    tmp = _tmp(path)
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def save_npy_atomic(path, array):
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def create_filled(path, shape, dtype, fill):
    """Create a .npy file of the given shape filled with `fill`, chunk by chunk."""
    tmp = _tmp(path)
    m = open_memmap(tmp, mode="w+", dtype=dtype, shape=shape)
    for i in range(0, shape[0], FILL_ROWS):
        m[i:i + FILL_ROWS] = fill
    m.flush()
    del m
    os.replace(tmp, path)


def array_ok(path, shape, dtype):
    """True if `path` is a .npy file with exactly this shape and dtype."""
    if not os.path.exists(path):
        return False
    try:
        m = np.load(path, mmap_mode="r")
    except (ValueError, OSError):
        return False
    ok = m.shape == tuple(shape) and m.dtype == np.dtype(dtype)
    del m
    return ok


# ----------------------------------------------------------------------------
# station list
# ----------------------------------------------------------------------------

def read_index(daily_dir):
    """{station: (lat, lon, height)} from the index of the daily files.

    Only these four columns are read; the others describe whole records.
    """
    out = {}
    with open(os.path.join(daily_dir, "index.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["station"]] = (row["lat"], row["lon"], row["height"])
    return out


def read_station_list(path):
    """Station names: first word of every line that is not empty or a comment."""
    names = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].split()
            if line:
                names.append(line[0])
    return names


# ----------------------------------------------------------------------------
# layout of one kernel directory
# ----------------------------------------------------------------------------

def array_specs(n_stations, lags, grid_origin, end_mjd):
    """{lag: (grid, years, {file name: (shape, dtype, fill)})}."""
    out = {}
    for tau in lags:
        grid = ss.grid_times(tau, grid_origin, end_mjd)
        years = np.arange(int(ss.mjd_to_year(grid[0])), int(ss.mjd_to_year(grid[-1])) + 1)
        files = {}
        for c in ss.COMPONENTS:
            files["R_%s.npy" % c] = ((n_stations, len(grid)), np.float32, np.nan)
            files["z_%s.npy" % c] = ((n_stations, len(grid)), np.float32, np.nan)
        files["descriptive.npy"] = ((n_stations, 3), np.bool_, False)
        files["center.npy"] = ((n_stations, 3), np.float32, np.nan)
        files["n_valid.npy"] = ((n_stations, 3), np.int32, 0)
        files["record_sd.npy"] = ((n_stations, 3), np.float32, np.nan)
        files["scale.npy"] = ((n_stations, len(years), 3), np.float32, np.nan)
        out[tau] = (grid, years, files)
    return out


def station_specs(n_stations):
    """{file name: (shape, dtype, fill, key of the station result)}: per-station values."""
    return {
        "rate.npy": ((n_stations, 3), np.float32, np.nan, "rate"),
        "rate_flag.npy": ((n_stations,), np.int8, -1, "rate_flag"),
        "seasonal_coef.npy": ((n_stations, 3, ss.N_SEASONAL_COEF), np.float32, np.nan, "seasonal_coef"),
        "seasonal_applied.npy": ((n_stations,), np.bool_, False, "seasonal_applied"),
        "seasonal_passes.npy": ((n_stations, 3), np.int8, 0, "seasonal_passes"),
        "seasonal_converged.npy": ((n_stations, 3), np.bool_, False, "seasonal_converged"),
        "seasonal_last_change.npy": ((n_stations, 3), np.float32, np.nan, "seasonal_last_change"),
    }


def cut_incomplete_line(path):
    """Remove an incomplete last line (interrupted write) from a text file."""
    with open(path, "rb") as f:
        data = f.read()
    whole = data[:data.rfind(b"\n") + 1]
    if len(whole) != len(data):
        with open(_tmp(path), "wb") as f:
            f.write(whole)
        os.replace(_tmp(path), path)
    return whole


def read_done(path):
    """{station: row dict} from the done list; the last line of a station counts.

    An incomplete last line (interrupted write) is cut off.
    """
    if not os.path.exists(path):
        return {}
    whole = cut_incomplete_line(path)
    done = {}
    for row in csv.DictReader(whole.decode("utf-8").splitlines()):
        if row.get("status"):
            done[row["station"]] = row
    return done


def append_done(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DONE_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())


def append_outliers(path, batch):
    """Append the dropped days of a batch of station results to the working list."""
    lines = []
    for row, res in batch:
        for mjd, dev in zip(res["outlier_mjd"].tolist(), res["outlier_dev"].tolist()):
            lines.append("%d,%d,%.3f,%.3f,%.3f\n" % (row, mjd, dev[0], dev[1], dev[2]))
    with open(path, "a", encoding="utf-8", newline="") as f:
        f.write("".join(lines))
        f.flush()
        os.fsync(f.fileno())


def consolidate_outliers(root, finished_rows):
    """Write outliers.npz from the working list; returns the number of days listed.

    Only stations of the done list count (a batch whose arrays were written but
    which did not reach the done list is processed again), and a day listed
    twice for a station is kept once.
    """
    path = os.path.join(root, OUTLIER_WORK)
    text = cut_incomplete_line(path).decode("utf-8")
    lines = text.splitlines()[1:]
    if lines:
        table = np.loadtxt(lines, delimiter=",", ndmin=2, dtype=np.float64)
    else:
        table = np.zeros((0, 5))
    row = table[:, 0].astype(np.int64)
    mjd = table[:, 1].astype(np.int64)
    use = np.isin(row, np.asarray(sorted(finished_rows), dtype=np.int64))
    row, mjd, dev = row[use], mjd[use], table[use, 2:]
    # the last entry of a (row, day) pair counts
    order = np.lexsort((np.arange(len(row)), mjd, row))
    row, mjd, dev = row[order], mjd[order], dev[order]
    last = np.ones(len(row), dtype=bool)
    last[:-1] = (row[1:] != row[:-1]) | (mjd[1:] != mjd[:-1])
    tmp = _tmp(os.path.join(root, "outliers.npz"))
    with open(tmp, "wb") as f:
        np.savez(f, row=row[last].astype(np.int32), mjd=mjd[last].astype(np.int32),
                 dev=dev[last].astype(np.float32))
    os.replace(tmp, os.path.join(root, "outliers.npz"))
    return int(last.sum())


def prepare_root(root, kernel, settings, stations, coords, specs, root_files, restart, log):
    """Create or check one kernel directory. Returns the done list {station: row}."""
    os.makedirs(root, exist_ok=True)
    json_path = os.path.join(root, "station_stage.json")
    done_path = os.path.join(root, "done.csv")
    fresh = True
    if os.path.exists(json_path) and not restart:
        with open(json_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("fingerprint") != settings["fingerprint"]:
            raise SystemExit("%s was written with other settings, code, data directory or station "
                             "list; use --restart to discard it, or another --out" % root)
        fresh = False
    outlier_path = os.path.join(root, OUTLIER_WORK)
    if fresh:
        for path in (done_path, outlier_path, os.path.join(root, "outliers.npz")):
            if os.path.exists(path):
                os.remove(path)
    done = read_done(done_path)
    if not os.path.exists(outlier_path):
        if done:
            raise SystemExit("%s is missing although stations are marked done; use --restart" % outlier_path)
        write_text_atomic(outlier_path, OUTLIER_HEADER)
    for name, row in done.items():
        if name not in stations or int(row["row"]) != stations[name]:
            raise SystemExit("%s: done list does not match the station list; use --restart" % root)

    lines = ["row,station,lat,lon,height"]
    for name, row in sorted(stations.items(), key=lambda kv: kv[1]):
        lines.append("%d,%s,%s,%s,%s" % ((row, name) + coords[name]))
    write_text_atomic(os.path.join(root, "stations.csv"), "\n".join(lines) + "\n")
    write_stage_json(root, kernel, settings, "running", None)

    n_created = 0

    def ensure(path, shape, dtype, fill):
        if not fresh and array_ok(path, shape, dtype):
            return 0
        if done:
            raise SystemExit("%s is missing or has another shape although stations are marked "
                             "done; use --restart" % path)
        create_filled(path, shape, dtype, fill)
        return 1

    for fname, (shape, dtype, fill, _key) in root_files.items():
        n_created += ensure(os.path.join(root, fname), shape, dtype, fill)
    for tau, (grid, years, files) in specs.items():
        lag_dir = os.path.join(root, "lag%d" % tau)
        os.makedirs(lag_dir, exist_ok=True)
        save_npy_atomic(os.path.join(lag_dir, "grid.npy"), grid)
        save_npy_atomic(os.path.join(lag_dir, "scale_years.npy"), years.astype(np.int16))
        for fname, (shape, dtype, fill) in files.items():
            n_created += ensure(os.path.join(lag_dir, fname), shape, dtype, fill)
    log("%s: %d array files created, %d stations already done" % (kernel, n_created, len(done)))
    return done


def write_batch(root, specs, root_files, batch):
    """Write the rows of a batch of station results, file by file, and flush."""
    for fname, (_shape, _dtype, _fill, key) in root_files.items():
        m = np.load(os.path.join(root, fname), mmap_mode="r+")
        for row, res in batch:
            m[row] = res[key]
        m.flush()
        del m
    for tau, (grid, years, files) in specs.items():
        lag_dir = os.path.join(root, "lag%d" % tau)
        for fname in files:
            m = np.load(os.path.join(lag_dir, fname), mmap_mode="r+")
            for row, res in batch:
                p = res["per_lag"][tau]
                if fname[:2] in ("R_", "z_"):
                    m[row] = p[fname[0]][:, ss.COMPONENTS.index(fname[2])]
                else:
                    m[row] = p[fname[:-4]]
            m.flush()
            del m


def time_convention(kernel, lags):
    """For station_stage.json: which days the value at a grid time rests on."""
    days = {}
    for tau in lags:
        first = -(tau // 2) - tau if kernel == "d2" else -tau
        last = -(tau // 2) + 2 * tau - 1 if kernel == "d2" else tau - 1
        days[str(tau)] = [first, last]
    return dict(
        grid_time="centre of the kernel; the value at grid time t uses days before and after t",
        days_used_relative_to_grid_time=days,
        days_used_in_words=("d2: [t - 1.5 lag, t + 1.5 lag)" if kernel == "d2" else "d1: [t - lag, t + lag)"),
        consequence=("a step on day E shows in R and z from the first grid time after E - %s on, "
                     "that is before E; station_stage.last_time_before(E, lag, kernel) is the last "
                     "grid time whose windows end before E" % ("1.5 lag" if kernel == "d2" else "lag")),
        whole_record_quantities=(
            "rate, seasonal terms, centring median and scale are estimated from all data before "
            "end_mjd; the scale of a year comes from a window of max(5 years, 20 lags) around it. "
            "A step or transient therefore raises the scale of the years before it (z is lowered "
            "there) and shifts R slightly at all times. Values that are to describe the time "
            "before an event need a run with end_mjd <= the day of the event."))


def write_stage_json(root, kernel, settings, state, counts):
    doc = dict(settings)
    doc["kernel"] = kernel
    doc["time_convention"] = time_convention(kernel, settings["lags"])
    doc["state"] = state
    doc["written_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc["counts"] = counts
    write_text_atomic(os.path.join(root, "station_stage.json"), json.dumps(doc, indent=1) + "\n")


def collect_counts(root, specs, stations):
    """Counts for station_stage.json, from the done list and the small arrays."""
    done = read_done(os.path.join(root, "done.csv"))
    status = {}
    for row in done.values():
        status[row["status"]] = status.get(row["status"], 0) + 1
    ok = [r for r in done.values() if r["status"] == "ok"]
    ok_rows = np.array(sorted(int(r["row"]) for r in ok), dtype=np.int64)
    n_listed = consolidate_outliers(root, [int(r["row"]) for r in done.values() if r["status"] in FINISHED])
    counts = dict(
        n_stations=len(stations), n_ok=status.get("ok", 0), n_no_data=status.get("no_data", 0),
        n_error=status.get("error", 0), n_not_processed=len(stations) - len(done),
        n_days_used=sum(int(r["n_used"] or 0) for r in done.values() if r["status"] == "ok"),
        n_days_dropped_bad_sigma=sum(int(r["n_bad_sigma"] or 0) for r in done.values() if r["status"] == "ok"),
        n_days_dropped_outlier=sum(int(r["n_outliers"] or 0) for r in done.values() if r["status"] == "ok"),
        n_days_dropped_nonfinite=sum(int(r["n_nonfinite"] or 0) for r in done.values() if r["status"] == "ok"),
        n_days_flagged_but_kept=sum(int(r["n_flagged_kept"] or 0) for r in ok),
        n_outliers_listed=n_listed,
        n_stations_rate_one_year=sum(r["rate_flag"] == "0" for r in ok),
        n_stations_rate_fallback=sum(r["rate_flag"] == "1" for r in ok),
        n_stations_no_rate=sum(r["rate_flag"] == "2" for r in ok),
        n_stations_seasonal_applied=sum(r["seasonal_applied"] == "1" for r in ok),
        n_stations_seasonal_not_converged=sum(int(r["seasonal_not_converged"] or 0) > 0 for r in ok),
        n_components_seasonal_not_converged=sum(int(r["seasonal_not_converged"] or 0) for r in ok),
        data_sha256=hashlib.sha256("".join(
            "%s:%s\n" % (name, done[name]["source_sha256"]) for name in sorted(done)
            if done[name]["status"] in FINISHED).encode("utf-8")).hexdigest(),
        per_lag={})
    for tau, (grid, years, files) in specs.items():
        lag_dir = os.path.join(root, "lag%d" % tau)
        n_valid = np.load(os.path.join(lag_dir, "n_valid.npy"), mmap_mode="r")[ok_rows]
        descriptive = np.load(os.path.join(lag_dir, "descriptive.npy"), mmap_mode="r")[ok_rows]
        has = n_valid > 0
        counts["per_lag"][str(tau)] = dict(
            n_times=int(len(grid)), grid_step_days=int(ss.grid_step(tau)),
            first_mjd=int(grid[0]), last_mjd=int(grid[-1]),
            n_series_with_values=int(has.sum()),                     # station x component
            n_series_descriptive=int((descriptive & has).sum()),
            n_valid_values=int(n_valid.sum()))
    return counts


# ----------------------------------------------------------------------------
# worker
# ----------------------------------------------------------------------------

_W = {}


def _init_worker(daily_dir, end_mjd, lags, grid_origin):
    _W.update(daily_dir=daily_dir, end_mjd=end_mjd, lags=lags, grid_origin=grid_origin)


def _work(task):
    """Load one station and run the stage for the kernels asked for."""
    row, station, kernels = task
    t0 = time.perf_counter()
    try:
        arrays, meta = load_station_prelock(station, end=_W["end_mjd"], daily_dir=_W["daily_dir"])
        enu = np.stack([arrays["east"], arrays["north"], arrays["up"]], axis=1)
        results = {}
        for kernel in kernels:
            res = ss.compute_station(arrays["mjd"], enu, arrays["bad_sigma"], kernel, _W["lags"],
                                     _W["grid_origin"], _W["end_mjd"])
            for p in res["per_lag"].values():
                del p["D"], p["grid"]
            results[kernel] = res
        return row, station, results, meta.get("source_sha256", ""), time.perf_counter() - t0, ""
    except Exception as exc:  # reported in the done list; the run goes on
        return row, station, None, "", time.perf_counter() - t0, "%s: %s" % (type(exc).__name__, exc)


def done_row(station, row, res, sha, seconds, message):
    if res is None:
        return dict(station=station, row=row, status="error", seconds="%.3f" % seconds,
                    message=message.replace("\n", " ")[:300])
    return dict(station=station, row=row, status="ok" if res["n_used"] else "no_data",
                n_days=res["n_days"], n_nonfinite=res["n_nonfinite"], n_bad_sigma=res["n_bad_sigma"],
                n_outliers=res["n_outliers"], n_flagged_kept=res["n_flagged_kept"], n_used=res["n_used"],
                rate_flag=res["rate_flag"], rate_separation=res["rate_separation"],
                rate_n_pairs=res["rate_n_pairs"], seasonal_applied=int(res["seasonal_applied"]),
                n_seasonal_days=res["n_seasonal_days"], seasonal_passes=int(res["seasonal_passes"].max()),
                seasonal_not_converged=(int((~res["seasonal_converged"]).sum())
                                        if res["seasonal_applied"] else 0),
                first_mjd="" if res["first_mjd"] is None else res["first_mjd"],
                last_mjd="" if res["last_mjd"] is None else res["last_mjd"],
                source_sha256=sha, seconds="%.3f" % seconds, message="")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT, help="output root (default %(default)s)")
    ap.add_argument("--kernel", choices=("d2", "d1", "both"), default="both")
    ap.add_argument("--stations", help="text file, one station per line (first word; # starts a "
                                       "comment); default: all stations of the daily index")
    ap.add_argument("--end", default="2019-01-01",
                    help="exclusive end date YYYY-MM-DD; default and latest allowed 2019-01-01")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--daily-dir", default=DEFAULT_DAILY_DIR)
    ap.add_argument("--restart", action="store_true",
                    help="discard existing output of the chosen kernel(s) in --out and start again")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()

    def log(msg):
        print("[%7.1f s] %s" % (time.time() - t_start, msg), flush=True)

    # date limit: the lock decides, not this script
    _, end_mjd = check_range(None, dt.date.fromisoformat(args.end))
    if end_mjd <= ss.GRID_ORIGIN_MJD:
        raise SystemExit("--end must be after %s" % mjd_to_date(ss.GRID_ORIGIN_MJD).isoformat())
    assert end_mjd <= LOCK_MJD

    daily_dir = os.path.abspath(args.daily_dir)
    index = read_index(daily_dir)
    names = sorted(index) if args.stations is None else read_station_list(args.stations)
    if len(set(names)) != len(names):
        raise SystemExit("station list has duplicates")
    missing = [n for n in names if n not in index]
    if missing:
        raise SystemExit("%d stations are not in the daily index, e.g. %s" % (len(missing), missing[:5]))
    if not names:
        raise SystemExit("no stations")
    stations = {name: row for row, name in enumerate(names)}
    kernels = ss.KERNELS if args.kernel == "both" else (args.kernel,)
    lags = ss.LAGS
    specs = array_specs(len(names), lags, ss.GRID_ORIGIN_MJD, end_mjd)
    root_files = station_specs(len(names))

    code_sha = sha256_file(ss.__file__)
    settings = dict(
        stage_version=ss.STAGE_VERSION, code_sha256=code_sha,
        other_code_sha256=dict(script=sha256_file(os.path.abspath(__file__)),
                               lock=sha256_file(lock_module.__file__),
                               io_ngl=sha256_file(io_ngl_module.__file__)),
        numpy_version=np.__version__,
        lags=list(lags), grid_origin_mjd=ss.GRID_ORIGIN_MJD, end_mjd=end_mjd,
        end_date=mjd_to_date(end_mjd).isoformat(), daily_dir=daily_dir,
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
    settings["fingerprint"] = hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()

    log("%d stations, kernels %s, data before %s, output %s"
        % (len(names), ",".join(kernels), settings["end_date"], args.out))
    roots = {k: os.path.join(args.out, k) for k in kernels}
    done = {k: prepare_root(roots[k], k, settings, stations, index, specs, root_files, args.restart, log)
            for k in kernels}

    tasks = []
    for name in names:
        need = tuple(k for k in kernels if done[k].get(name, {}).get("status") not in FINISHED)
        if need:
            tasks.append((stations[name], name, need))
    need_of = {t[0]: t[2] for t in tasks}
    log("%d stations to process" % len(tasks))

    n_done = 0
    n_error = 0
    cpu_seconds = 0.0
    pending = {k: [] for k in kernels}          # kernel -> [(row, result)]
    pending_rows = {k: [] for k in kernels}     # kernel -> done-list rows

    def flush():
        for k in kernels:
            if pending[k]:
                write_batch(roots[k], specs, root_files, pending[k])
                append_outliers(os.path.join(roots[k], OUTLIER_WORK), pending[k])
            if pending_rows[k]:
                append_done(os.path.join(roots[k], "done.csv"), pending_rows[k])
            pending[k] = []
            pending_rows[k] = []

    if tasks:
        with Pool(max(1, args.processes), initializer=_init_worker,
                  initargs=(daily_dir, end_mjd, lags, ss.GRID_ORIGIN_MJD)) as pool:
            for row, name, results, sha, seconds, message in pool.imap_unordered(_work, tasks, chunksize=1):
                cpu_seconds += seconds
                for k in need_of[row]:
                    res = None if results is None else results[k]
                    if res is not None:
                        for tau, (grid, years, files) in specs.items():
                            p = res["per_lag"][tau]
                            if p["R"].shape != (len(grid), 3) or not np.array_equal(p["scale_years"], years):
                                raise RuntimeError("station %s: result does not fit the layout" % name)
                        pending[k].append((row, res))
                    pending_rows[k].append(done_row(name, row, res, sha, seconds, message))
                n_done += 1
                if results is None:
                    n_error += 1
                    log("ERROR %s: %s" % (name, message))
                if n_done % BATCH == 0:
                    flush()
                if n_done % (BATCH * 10) == 0:
                    log("%d / %d stations" % (n_done, len(tasks)))
            flush()

    elapsed = time.time() - t_start
    for k in kernels:
        counts = collect_counts(roots[k], specs, stations)
        counts["last_run"] = dict(n_processed=n_done, n_error=n_error, processes=args.processes,
                                  wall_seconds=round(elapsed, 1), worker_seconds=round(cpu_seconds, 1))
        complete = counts["n_not_processed"] == 0 and counts["n_error"] == 0
        write_stage_json(roots[k], k, settings, "complete" if complete else "incomplete", counts)
        log("%s: ok %d, no data %d, error %d, not processed %d"
            % (k, counts["n_ok"], counts["n_no_data"], counts["n_error"], counts["n_not_processed"]))
    log("done: %d stations in %.1f s" % (n_done, elapsed))
    return 1 if n_error else 0


if __name__ == "__main__":
    sys.exit(main())
