#!/usr/bin/env python
"""Network stage of the Line A detector, run on a station-stage output.

Input (written by scripts/lineA_station_stage.py): a directory <run> with
`stations.csv` (row, station, lat, lon, height) and, per lag, `lag<tau>/`
with `grid.npy`, `R_<c>.npy`, `z_<c>.npy` (c = E, N, U; stations x grid
times, memory maps) and `descriptive.npy`.

Steps (docs/lineA_design.md, sections 2 and 3)
  1. Sites, neighbourhoods and rings from the station coordinates.
  2. Per lag the site-level fields: pass A (z of the station stage) and
     pass B (R minus the ring median, scaled again).
  3. Per lag and pass: detections of the real field, of `--n1` copies with
     independent random phases per site (N1), of `--n2` common-phase Fourier
     surrogates of the gap-completed field (N2) and, optionally, of
     `--n1-shift` copies with circular whole-year shifts; events linked
     within the lag; number of events as a function of the threshold.
  4. Optional (`--event-thresholds`): events of the real data linked across
     adjacent lags, with the R vectors of their sites at the peak.

Output directory (default <run>/network)
  sites.csv                      site, lat, lon, n_stations, stations
  site_of_station.npy, members_local.npy, members_regional.npy
  lag<tau>/zA_<c>.npy            site z, pass A (sites x grid times, float32)
  lag<tau>/ring_<c>.npy          ring median of R in mm (kept for other uses)
  lag<tau>/resB_<c>.npy          site R minus ring median, mm
  lag<tau>/zB_<c>.npy            site z, pass B
  lag<tau>/descriptiveB.npy      sites x 3, pass B descriptive flag
  lag<tau>/fields.json           settings and counts of step 2
  lag<tau>/detections_real_<pass>.npz   per stream: site, t (grid index),
                                 value (used for detection), full, n, floor
  lag<tau>/reference_<pass>.npz  event counts per threshold: real, every
                                 copy (n1__, n2__, n1_shift__<stream>); valid
                                 sites per time
  network_stage.json             settings, seed, and per lag, pass and stream
                                 the event counts per threshold: real, and
                                 mean, standard deviation, minimum and maximum
                                 over the copies of each kind (n1, n2, n1_shift);
                                 null at thresholds below the floor of the
                                 real field or of any copy of the kind
  events_<pass>.json             step 4

A stream is a neighbourhood kind with a statistic, e.g. `regional_C1H`.
Ring settings can be given per lag and component group (H = east and north,
U = up) with `--ring-config`, a JSON file of the form
  {"default": {"inner_km": 400, "outer_km": 1500, "min_sites": 8},
   "lags": {"30": {"U": {"outer_km": 900}, "H": {"enabled": false}}}}
A disabled group has no pass B at that lag (its pass-B z is NaN).

The random numbers of copy i depend only on `--seed`, the kind of reference,
i and (except for the whole-year shifts) the lag, so results do not depend
on the number of processes: the seeds are [seed, 1, i, lag] for N1,
[seed, 2, i, lag] for N2 (and [seed, 2, i, lag, r] for round r = 1, 2, ...
of its gap completion) and [seed, 3, i] for the shifts. `--seed` must be
below 2^32. The form of the N1 and N2 copies is set with `--n1-rescale` and
`--n2-rescale` (faultline.reference): every site at unit robust spread
("unit", the default), at its own robust spread ("original"), with exactly
its own valid values, put back by rank ("rank"; not to be used as a
reference level, because real coherent events come back in such copies), or
in one of the split forms. In "split" and "split_censor" every value beyond
+-3 is moved whole by a circular move within the site's valid times that is
drawn for every site on its own from [seed, 7, 1 or 2 (N1 or N2), i, lag],
and replaces the copy's value where it lands; the bulk goes through the
phases as in "unit", with the value clipped to +-3 at the original time of a
moved value ("split") or with that value missing and filled by the gap
completion ("split_censor"). In "split_residual" what moves is the part of a
value that the site's regional neighbours do not explain, where that part is
beyond 3 of its robust standard deviations; it lands on top of what the
neighbours of the copy explain there (faultline.reference). The last two
forms need the neighbours and are for N2 only: with them the N1 copies are
"split" unless said otherwise, and they are refused as `--n1-rescale`. The
limit and the kind of move are recorded as `split_limit`, `split_move` and
`n2_split_move`.
Predictors of the N2 gap model (`--gap-members regional|radius`, default
regional; decision D020): the mean of the valid regional neighbours, or of
all sites within 300 km, at most 60 members (`reference.gap_members`).
One output directory holds one choice.
Normal scores (`--score site|pooled`, default none; faultline.scores,
decision D019): the detections, the copies and the event counts use
rank-based normal scores of the site fields instead of their z: per site and
component, clipped at 3 ("site"), or one map per component for all sites,
clipped at 4 ("pooled"); ties get mid-ranks, gaps stay gaps, a site and
component with fewer than 30 valid values is not scored. The scored fields
are written next to the fields as `lag<tau>/sA_<c>.npy` and `sB_<c>.npy`.
The N1 and N2 copies are made from the scored field and are scored again;
the copies with whole-year shifts move the scored values and are not scored
again (a shift keeps the values of a site, apart from those shifted out of
its record). The thresholds keep their values and are then in units of the
scored statistic. One output directory holds one choice of scores.
Seasonal noise scale (`--seasonal-scale site`, default none;
faultline.seasonal, decision D024 point 1): the field of each pass is
divided, per site and component, by the leave-one-year-out factor by which
its robust spread at that time of year differs from its spread over the
year, and clipped at 8; written as `lag<tau>/qA_<c>.npy` and `qB_<c>.npy`
for the lags up to `--seasonal-max-lag` (default 60 days; longer lags keep
z). The detections and the copies use it; the copies are not scaled again.
With `--score`, the normal scores are taken of the scaled field. One output
directory holds one choice.
Seasonal scale of the statistic (`--seasonal-stat region`, default none;
second layer, faultline.seasonal): for the lags up to `--seasonal-max-lag`,
every statistic is computed densely for the neighbourhoods, and each
stream's values are divided by one factor per time of year pooled over all
neighbourhoods of the run (the ratio of the 0.9 quantile of the pooled
values in a two-month bin to that of all pooled values, leaving out every
value within about seven months of the time scaled), then detected above
the floor (`network_stage.detect_field(season_grid=...)`); every copy is
scaled by its own factors. Meant for region runs (the pooled
neighbourhoods are the region's centre sites); needs memory for the dense
statistics. The factor summaries (knots set, knots with too few values,
clip hits, quantiles) are written into the summary of each lag and pass
(`season_factors`) and of the fields (`seasonal`). One output directory
holds one choice.
Regional runs (`--region LAT_MIN,LAT_MAX,LON_MIN,LON_MAX`): detections
(of the real field and of every copy) are made only for the neighbourhoods
centred on sites inside the box (edges included, longitudes in [-180, 180),
LON_MIN > LON_MAX crosses the date line), and the ring median and the pass-B
scaling are computed only for the sites that are members of these
neighbourhoods (pass B is NaN at all other sites; pass A is computed
everywhere). A detection depends only on the z of its members, and the ring
median of a site uses the R of all sites in its ring, so the detections of
the centres are identical to those of a run without `--region` on the same
stations above the higher of the two floors (a floor raised by
`--max-detections` depends on the number of detections of the whole field,
so a regional run can keep a lower floor). The input must hold all stations within the largest ring radius
plus 300 km of the box, else the ring medians near the box edge differ from
a global run. What is not identical: the copies (they are made from the
regional field, with pass B NaN outside the member sites) and pooled normal
scores of pass B (`--score pooled`: one map over the sites that have values).
The N2 level is to be used only with the correction measured by
scripts/lineA_reference_check.py on the coverage of the run (see
faultline.reference). An N2 copy needs, besides its three output
arrays, one more array of sites x grid times (float32); arrays above 64 MB
are temporary files under <out>/tmp.
Finished parts are kept and reused unless the settings changed or `--force`
is given. One output directory holds one form of the N1 copies and one form
of the N2 copies: a run is refused when a stored reference in the directory
(any lag and pass) was made with another form; `--force` replaces the stored
references of the lags and passes of the run, the others still have to
agree.

Example
  py scripts/lineA_network_stage.py --run D:\\Faultline\\tmp\\lineA_smoke\\d2 --n1 5 --n2 5
"""
import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import network_stage as ns  # noqa: E402
from faultline import reference as ref  # noqa: E402
from faultline import scores as sc  # noqa: E402
from faultline import seasonal as se  # noqa: E402
from faultline.lock import LOCK_MJD  # noqa: E402

STAGE_VERSION = "lineA-network-0.3"
COMPONENTS = ns.COMPONENTS
IN_MEMORY_BYTES = 64e6            # copies of smaller components are held in memory
KINDS = ("n1", "n2", "n1_shift")  # reference kinds; the settings hold the number of copies of each


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        if o.dtype.kind == "f":                               # NaN is not JSON: null
            return _finite_list(o)
        return o.tolist()
    raise TypeError(type(o))


def _finite_list(a):
    """Nested list of a float array with None for values that are not finite."""
    if a.ndim == 1:
        return [float(x) if np.isfinite(x) else None for x in a]
    return [_finite_list(x) for x in a]


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_lags(run):
    lags = []
    for name in os.listdir(run):
        if name.startswith("lag") and name[3:].isdigit() and os.path.isfile(os.path.join(run, name, "grid.npy")):
            lags.append(int(name[3:]))
    return sorted(lags)


def read_stations(run):
    names, lat, lon = [], [], []
    with open(os.path.join(run, "stations.csv"), newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if int(row["row"]) != i:
                raise ValueError("stations.csv: rows are not in order")
            names.append(row["station"])
            lat.append(float(row["lat"]))
            lon.append(float(row["lon"]))
    return names, np.array(lat), np.array(lon)


class Context:
    """Paths, geometry and settings shared by all steps (rebuilt in worker processes)."""

    def __init__(self, run, out, settings):
        self.run, self.out, self.settings = run, out, settings
        self.thresholds = {k: np.asarray(v, dtype=np.float64) for k, v in settings["thresholds"].items()}
        self.members = {name: np.load(os.path.join(out, "members_%s.npy" % name)) for name in ns.NEIGHBOURHOODS}
        self.n_sites = len(self.members["local"])
        self.centres, self.zone = None, None
        if settings.get("region") is not None:                  # `--region`: detections at centres in the box
            _, lat, lon = read_stations(run)
            sites = ns.Sites(lat, lon)
            self.centres = ns.in_box(sites.lat, sites.lon, settings["region"])
            self.zone = ns.zone_of_centres(self.members, self.centres)
        self.neighbourhoods = {name: ns.Neighbourhood(name, m if self.centres is None
                                                      else ns.centre_members(m, self.centres))
                               for name, m in self.members.items()}
        self._gap_models = {}

    def lag_in(self, lag):
        return os.path.join(self.run, "lag%d" % lag)

    def lag_out(self, lag):
        return os.path.join(self.out, "lag%d" % lag)

    def grid(self, lag):
        return np.load(os.path.join(self.lag_in(lag), "grid.npy")).astype(np.int64)

    @property
    def score(self):
        return self.settings.get("score", "none")

    @property
    def seasonal(self):
        return self.settings.get("seasonal_scale", "none")

    @property
    def seasonal_stat(self):
        return self.settings.get("seasonal_stat", "none")

    def season_grid(self, lag):
        """The grid for the seasonal scale of the statistic at this lag, or None."""
        if self.seasonal_stat != "none" and lag <= self.settings["seasonal_max_lag"]:
            return self.grid(lag)
        return None

    def seasonal_at(self, lag):
        """True if the field of this lag is seasonally scaled (`--seasonal-scale`)."""
        return self.seasonal != "none" and lag <= self.settings["seasonal_max_lag"]

    def field(self, lag, pas):
        """The field that the statistics see: z of the pass, its seasonally
        scaled form (`--seasonal-scale`), or the normal scores of either (`--score`)."""
        prefix = "s" if self.score != "none" else ("q" if self.seasonal_at(lag) else "z")
        return ns.ArrayField(*[np.load(os.path.join(self.lag_out(lag), "%s%s_%s.npy" % (prefix, pas, c)),
                                       mmap_mode="r") for c in COMPONENTS])

    def gap_members(self):
        """Predictor sites of the gap model: the regional neighbourhoods, or (`--gap-members radius`)
        all sites within reference.GAP_RADIUS_KM, at most reference.GAP_MAX_MEMBERS members."""
        mode = self.settings.get("gap_members", "regional")
        if mode == "regional":
            return self.members["regional"]
        _, lat, lon = read_stations(self.run)
        return ref.gap_members(ns.Sites(lat, lon).xyz, self.members["regional"], mode)

    def gap_model(self, lag, pas):
        """Regression of every site on its neighbours (`gap_members`), for the gaps of N2 (kept per lag and pass)."""
        if (lag, pas) not in self._gap_models:
            bulk = ref.gap_model_settings(self.settings["n2_rescale"])     # the model of the bulk of a split form
            arrays = self.field(lag, pas).arrays
            scratch, path = None, None
            if bulk.get("residual") and arrays[0].shape[0] * arrays[0].shape[1] * 4 > IN_MEMORY_BYTES:
                tmp = os.path.join(self.out, "tmp")                         # work array of the residual form
                os.makedirs(tmp, exist_ok=True)
                path = os.path.join(tmp, "gap_model_%d.npy" % os.getpid())
                scratch = open_memmap(path, mode="w+", dtype=np.float32, shape=arrays[0].shape)
            try:
                self._gap_models = {(lag, pas): ref.fit_gap_model(arrays, self.gap_members(), scratch=scratch,
                                                                  **bulk)}
            finally:
                if path is not None:
                    del scratch
                    try:
                        os.remove(path)
                    except OSError:
                        pass
        return self._gap_models[(lag, pas)]

    def stream_counts(self, tables, grid, lag):
        return {stream: ns.event_count_curve(t, self.members[t["neighbourhood"]], grid, lag,
                                             self.thresholds[t["stat"]])
                for stream, t in tables.items()}


# ---------------------------------------------------------------------------
# step 1: geometry
# ---------------------------------------------------------------------------

def build_geometry(run, out):
    names, lat, lon = read_stations(run)
    sites = ns.Sites(lat, lon)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "site_of_station.npy"), sites.site_of_station)
    for name, (radius, size) in ns.NEIGHBOURHOODS.items():
        np.save(os.path.join(out, "members_%s.npy" % name), ns.neighbourhood_members(sites.xyz, radius, size))
    order = np.argsort(sites.site_of_station, kind="stable")
    bounds = np.r_[0, np.cumsum(sites.n_stations)]
    with open(os.path.join(out, "sites.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["site", "lat", "lon", "n_stations", "stations"])
        for s in range(sites.n_sites):
            st = order[bounds[s]:bounds[s + 1]]
            w.writerow([s, "%.6f" % sites.lat[s], "%.6f" % sites.lon[s], len(st), ";".join(names[i] for i in st)])
    return sites


# ---------------------------------------------------------------------------
# step 2: site-level fields
# ---------------------------------------------------------------------------

def _fields_key(ctx, lag, passes, rings_cfg):
    src = os.path.join(ctx.lag_in(lag), "z_E.npy")
    key = {"version": STAGE_VERSION, "passes": sorted(passes), "ring": rings_cfg,
           "n_sites": ctx.n_sites, "source_mtime": os.path.getmtime(src), "source_bytes": os.path.getsize(src)}
    if ctx.score != "none":                                     # absent without scores: stored fields stay valid
        key.update(score=ctx.score, score_rules=sc.SCORE_RULES)
    if ctx.settings.get("region") is not None:                  # likewise
        key.update(region=[float(x) for x in ctx.settings["region"]])
    if ctx.seasonal_at(lag):                                    # likewise
        key.update(seasonal_scale=ctx.seasonal, seasonal_rules=se.RULES)
    return key


def _seasonal_block(task):
    """Layer-1 seasonal scale of rows r0..r1 of one field file (also in worker processes)."""
    path, r0, r1, grid, mask = task
    src = np.load(path, mmap_mode="r")
    acc = se.new_summary()
    part, _ = se.apply(np.array(src[r0:r1], dtype=np.float64), grid, row_mask=mask, acc=acc)
    return r0, r1, part, acc


def build_fields(ctx, sites, lag, passes, ring_config, ring_cache, force=False, chunk=None, threads=1,
                 processes=1):
    """Write the site-level fields of one lag; returns the content of fields.json."""
    din, dout = ctx.lag_in(lag), ctx.lag_out(lag)
    os.makedirs(dout, exist_ok=True)
    rings_cfg = {g: ns.ring_settings(ring_config, lag, g) for g in ns.GROUPS}
    key = _fields_key(ctx, lag, passes, rings_cfg)
    marker = os.path.join(dout, "fields.json")
    if not force and os.path.isfile(marker):
        old = read_json(marker)
        if old.get("key") == key:
            return old
    t_start = time.perf_counter()
    grid = ctx.grid(lag)
    if len(grid) and grid.max() >= LOCK_MJD:
        raise RuntimeError("lag %d: grid reaches the data lock (2019-01-01); refusing to run" % lag)
    z_in = [np.load(os.path.join(din, "z_%s.npy" % c), mmap_mode="r") for c in COMPONENTS]
    r_in = [np.load(os.path.join(din, "R_%s.npy" % c), mmap_mode="r") for c in COMPONENTS]
    desc = np.load(os.path.join(din, "descriptive.npy"))
    n_st, n_t = z_in[0].shape
    if n_st != len(sites.site_of_station) or n_t != len(grid) or desc.shape != (n_st, 3):
        raise ValueError("lag %d: array shapes do not fit stations.csv and grid.npy" % lag)
    shape = (sites.n_sites, n_t)
    chunk = ns.default_chunk(max(n_st, 1)) if chunk is None else chunk
    info = {"key": key, "lag": lag, "n_times": n_t, "ring": rings_cfg}

    def new(name):
        return open_memmap(os.path.join(dout, name), mode="w+", dtype=np.float32, shape=shape)

    if "A" in passes:
        z_a = [new("zA_%s.npy" % c) for c in COMPONENTS]
        for t0 in range(0, n_t, chunk):
            t1 = min(t0 + chunk, n_t)
            for c in range(3):
                zc = np.array(z_in[c][:, t0:t1], dtype=np.float32)
                zc[desc[:, c]] = np.nan
                z_a[c][:, t0:t1] = sites.reduce(zc)
        for a in z_a:
            a.flush()
        del z_a
    if "B" in passes:
        ring_out = [new("ring_%s.npy" % c) for c in COMPONENTS]
        res_out = [new("resB_%s.npy" % c) for c in COMPONENTS]
        z_b = [new("zB_%s.npy" % c) for c in COMPONENTS]
        rings = {}
        for g, cfg in rings_cfg.items():
            if cfg["enabled"]:
                rk = (cfg["inner_km"], cfg["outer_km"])
                if rk not in ring_cache:
                    ring_cache[rk] = ns.ring_lists(sites.xyz, *rk)
                rings[g] = ring_cache[rk]
        n_valid = {g: 0 for g in ns.GROUPS}
        n_ring = {g: 0 for g in ns.GROUPS}
        for t0 in range(0, n_t, chunk):
            t1 = min(t0 + chunk, n_t)
            r_site = [sites.reduce(np.array(r_in[c][:, t0:t1], dtype=np.float32)) for c in range(3)]
            for g, comps in ns.GROUPS.items():
                for c in (COMPONENTS.index(name) for name in comps):
                    n_valid[g] += int(np.isfinite(r_site[c]).sum())
                    if g in rings:
                        med = ns.ring_median(r_site[c], rings[g], rings_cfg[g]["min_sites"], threads,
                                             rows=ctx.zone)
                    else:
                        med = np.full(r_site[c].shape, np.nan, dtype=np.float32)
                    n_ring[g] += int(np.isfinite(med).sum())
                    ring_out[c][:, t0:t1] = med
                    res_out[c][:, t0:t1] = r_site[c] - med
        desc_b = np.ones((sites.n_sites, 3), dtype=bool)
        for r0 in range(0, sites.n_sites, 256):
            r1 = min(r0 + 256, sites.n_sites)
            z, d = ns.scale_sites(grid, [np.array(res_out[c][r0:r1]) for c in range(3)], lag)
            desc_b[r0:r1] = d
            for c in range(3):
                z_b[c][r0:r1] = z[c]
        np.save(os.path.join(dout, "descriptiveB.npy"), desc_b)
        for a in ring_out + res_out + z_b:
            a.flush()
        del ring_out, res_out, z_b
        info["ring_share_of_valid_values"] = {g: (n_ring[g] / n_valid[g] if n_valid[g] else None) for g in ns.GROUPS}
        info["sites_counting_in_pass_B"] = {c: int((~desc_b[:, i]).sum()) for i, c in enumerate(COMPONENTS)}
    if ctx.seasonal_at(lag):
        info["seasonal"] = {}
        pool = multiprocessing.Pool(processes) if processes > 1 else None
        for pas in passes:
            for c in COMPONENTS:
                src = np.load(os.path.join(dout, "z%s_%s.npy" % (pas, c)), mmap_mode="r")
                dst = new("q%s_%s.npy" % (pas, c))
                acc = se.new_summary()
                path = os.path.join(dout, "z%s_%s.npy" % (pas, c))
                tasks = [(path, r0, min(r0 + 64, shape[0]), grid,
                          None if ctx.zone is None else ctx.zone[r0:min(r0 + 64, shape[0])])
                         for r0 in range(0, shape[0], 64)]
                if pool is not None:
                    results = pool.imap(_seasonal_block, tasks)
                else:
                    results = map(_seasonal_block, tasks)
                for r0, r1, part, a in results:
                    dst[r0:r1] = part
                    for k, v in a.items():
                        acc[k] = acc[k] + v
                info["seasonal"]["%s_%s" % (pas, c)] = se.finish_summary(acc)
                dst.flush()
                del src, dst
        if pool is not None:
            pool.close()
            pool.join()
    if ctx.score != "none":
        base = "q" if ctx.seasonal_at(lag) else "z"
        for pas in passes:
            src = [np.load(os.path.join(dout, "%s%s_%s.npy" % (base, pas, c)), mmap_mode="r") for c in COMPONENTS]
            dst = [new("s%s_%s.npy" % (pas, c)) for c in COMPONENTS]
            sc.normal_scores(src, ctx.score, out=dst)
            info.setdefault("scored_sites", {})[pas] = {
                c: int(np.isfinite(np.asarray(dst[i])).any(axis=1).sum()) for i, c in enumerate(COMPONENTS)}
            for a in dst:
                a.flush()
            del src, dst
    info["seconds"] = round(time.perf_counter() - t_start, 2)
    write_json(marker, info)
    return info


# ---------------------------------------------------------------------------
# step 3: detections, reference copies, event counts
# ---------------------------------------------------------------------------

def save_tables(path, tables):
    arrays = {}
    for stream, t in tables.items():
        for k in ("site", "t", "value", "full", "n"):
            arrays["%s__%s" % (stream, k)] = t[k]
        arrays["%s__floor" % stream] = np.float64(t["floor"])
    np.savez_compressed(path, **arrays)


def load_tables(path):
    tables = {}
    with np.load(path) as f:
        for stream in sorted({k.split("__")[0] for k in f.files}):
            t = {k: f["%s__%s" % (stream, k)] for k in ("site", "t", "value", "full", "n")}
            name, stat = stream.rsplit("_", 1)
            t.update(floor=float(f["%s__floor" % stream]), stat=stat, neighbourhood=name)
            tables[stream] = t
    return tables


def run_copy(ctx, lag, pas, kind, copy, real_valid, keep_tables=False):
    """One reference copy: returns (event counts per stream, extra information)."""
    s = ctx.settings
    grid = ctx.grid(lag)
    step = int(grid[1] - grid[0]) if len(grid) > 1 else ns_grid_step(lag)
    field = ctx.field(lag, pas)
    extra = {}
    tmp_paths = []
    out = None
    if kind == "n1_shift":
        first, last = ref.field_spans(field)
        kmax = ref.max_year_shift(first, last, step)
        k, info = ref.draw_year_shifts(kmax, [s["seed"], ref.N1_SHIFT_KIND, copy], ctx.members["regional"])
        steps = np.where(k > 0, ref.year_steps(k, step), 0)
        copy_field = ref.ShiftedField(field, first, last, steps, -(-lag // step))
        extra.update(info)
        extra["sites_with_data"] = int((first >= 0).sum())
    else:
        shape = (field.n_sites, field.n_times)
        names = list(COMPONENTS) + (["work"] if kind == "n2" and s["n2_rounds"] > 0 else [])
        if shape[0] * shape[1] * 4 <= IN_MEMORY_BYTES:
            arrays = [np.empty(shape, dtype=np.float32) for _ in names]
        else:
            tmp = os.path.join(ctx.out, "tmp")
            os.makedirs(tmp, exist_ok=True)
            tmp_paths = [os.path.join(tmp, "%s_%d_%s.npy" % (kind, os.getpid(), c)) for c in names]
            arrays = [open_memmap(p, mode="w+", dtype=np.float32, shape=shape) for p in tmp_paths]
        out = arrays[:3]
        if kind == "n1":
            ref.site_phase_arrays(field.arrays, [s["seed"], ref.N1_KIND, copy, lag], out,
                                  s.get("n1_rescale", s["n2_rescale"]),
                                  move_seed=[s["seed"], ref.MOVE_KIND, ref.N1_KIND, copy, lag])
        else:
            model = ctx.gap_model(lag, pas) if s["n2_rounds"] > 0 or s["n2_rescale"] == "split_residual" else None
            ref.n2_copy(field.arrays, model, [s["seed"], ref.N2_KIND, copy, lag], out, s["n2_rounds"],
                        s["n2_rescale"], scratch=arrays[3] if len(arrays) > 3 else None,
                        move_seed=[s["seed"], ref.MOVE_KIND, ref.N2_KIND, copy, lag])
        if ctx.score != "none":                                 # a copy of the scored field is scored again
            sc.normal_scores(out, ctx.score, out=out)
        copy_field = ns.ArrayField(*out)
        del arrays
    tables, valid = ns.detect_field(copy_field, ctx.neighbourhoods, ctx.thresholds,
                                    s["chunk"], s["max_detections"], season_grid=ctx.season_grid(lag))
    if kind == "n1_shift":
        extra["valid_sites"] = {g: ref.compare_valid_counts(real_valid[g], valid[g]) for g in ("H", "U")}
    counts = ctx.stream_counts(tables, grid, lag)
    if keep_tables:
        save_tables(os.path.join(ctx.lag_out(lag), "detections_%s_%03d_%s.npz" % (kind, copy, pas)), tables)
    if tmp_paths:
        del copy_field, out
        for p in tmp_paths:
            try:
                os.remove(p)
            except OSError:
                pass
    return counts, extra


def ns_grid_step(lag):
    return max(1, int(lag) // 4)


_WORKER = {}


def _init_worker(run, out, settings):
    _WORKER["ctx"] = Context(run, out, settings)


def _copy_task(task):
    lag, pas, kind, copy, real_valid, keep = task
    return run_copy(_WORKER["ctx"], lag, pas, kind, copy, real_valid, keep)


def copy_statistics(counts):
    """Mean, standard deviation (n - 1), minimum and maximum over the copies,
    per threshold. counts: (copies, thresholds), negative = not available
    (the threshold is below the floor to which the copy's stream was raised).

    The statistics are given only at thresholds at which every copy has a
    count, and are NaN elsewhere: the copies that raised their floor are the
    ones with the most detections, so a mean over the remaining copies would
    be too low. `copies_counted` says how many copies have a count.
    """
    c = np.asarray(counts, dtype=np.float64)
    n = c.shape[0]
    ok = c >= 0
    have = ok.sum(axis=0)
    full = (have == n) & (n > 0)
    cz = np.where(full[None, :], c, 0.0)
    mean = np.where(full, cz.sum(axis=0) / max(n, 1), np.nan)
    ss = ((cz - np.where(full, mean, 0.0)[None, :]) ** 2).sum(axis=0)
    sd = np.where(full & (n > 1), np.sqrt(ss / max(n - 1, 1)), np.nan)
    low = np.where(full, cz.min(axis=0) if n else 0.0, np.nan)
    high = np.where(full, cz.max(axis=0) if n else 0.0, np.nan)
    return {"copies_counted": have, "mean": mean, "sd": sd, "min": low, "max": high}


def reference_key(ctx, lag, pas, fields_info):
    """The settings on which the stored reference of one lag and pass depends.
    The form of the N1 copies is listed only where it differs from that of
    the N2 copies, and the limit and the kind of move of the split forms
    only where such a form is used, so that parts stored before these
    settings existed stay valid."""
    s = ctx.settings
    key = {"version": STAGE_VERSION, "seed": s["seed"], "n1": s["n1"], "n2": s["n2"],
           "n1_shift": s["n1_shift"], "n2_rounds": s["n2_rounds"],
           "n2_rescale": s["n2_rescale"], "max_detections": s["max_detections"],
           "thresholds": {k: list(map(float, v)) for k, v in ctx.thresholds.items()},
           "fields": fields_info["key"]}
    if s.get("n1_rescale", s["n2_rescale"]) != s["n2_rescale"]:
        key["n1_rescale"] = s["n1_rescale"]
    if set(ref.SPLIT_FORMS) & {s["n2_rescale"], s.get("n1_rescale", s["n2_rescale"])}:
        key["split_limit"] = ref.SPLIT_LIMIT
        key["split_move"] = ref.SPLIT_MOVE
    if ref.SPLIT_MOVES.get(s["n2_rescale"], ref.SPLIT_MOVE) != ref.SPLIT_MOVE:
        key["n2_split_move"] = ref.SPLIT_MOVES[s["n2_rescale"]]
    if s.get("score", "none") != "none":
        key["score"] = s["score"]
    if s.get("seasonal_scale", "none") != "none":
        key["seasonal_scale"] = s["seasonal_scale"]
        key["seasonal_max_lag"] = s["seasonal_max_lag"]
    if s.get("seasonal_stat", "none") != "none":
        key["seasonal_stat"] = s["seasonal_stat"]
        key["seasonal_stat_rules"] = se.STAT_RULES
        key["seasonal_max_lag"] = s["seasonal_max_lag"]
    if s.get("gap_members", "regional") != "regional" and s["n2"] > 0:
        key["gap_members"] = s["gap_members"]
    return json.dumps(key, sort_keys=True, default=_json_default)


def stored_forms(key):
    """Forms of the copies behind a stored reference, from its key: kind of
    copy ("n1", "n2") -> form, for the kinds of which it holds copies. A
    split form stored without the present kind of move (`split_move`) is
    given as e.g. "split (move: excess)", so that it never counts as the
    present split form."""
    k = json.loads(key)
    n2_form = k.get("n2_rescale", "unit")
    forms = {"n1": k.get("n1_rescale", n2_form), "n2": n2_form}
    move = k.get("split_move", "excess")
    forms = {kind: form if form not in ref.SPLIT_FORMS or move == ref.SPLIT_MOVE else "%s (move: %s)" % (form, move)
             for kind, form in forms.items()}
    return {kind: form for kind, form in forms.items() if k.get(kind, 0) > 0}


def other_forms(out, settings, replaced=()):
    """Stored references of the output directory whose copies have another
    form than the settings ask for.

    Every `lag<tau>/reference_<pass>.npz` under `out` is looked at, whatever
    the lags and passes of the present run, except the (lag, pass) pairs in
    `replaced`. A kind of copy is compared only where both the stored
    reference and the settings have copies of it. Returns a list of
    (file, kind, stored form, form of the settings).
    """
    want = {"n1": settings.get("n1_rescale", settings["n2_rescale"]), "n2": settings["n2_rescale"]}
    found = []
    names = sorted(os.listdir(out)) if os.path.isdir(out) else []
    for lag in (int(name[3:]) for name in names if name.startswith("lag") and name[3:].isdigit()):
        for pas in ("A", "B"):
            path = os.path.join(out, "lag%d" % lag, "reference_%s.npz" % pas)
            if (lag, pas) in replaced or not os.path.isfile(path):
                continue
            with np.load(path, allow_pickle=False) as f:
                key = str(f["key"])
            forms = stored_forms(key)
            found += [(path, kind, form, want[kind]) for kind, form in sorted(forms.items())
                      if settings[kind] > 0 and form != want[kind]]
            stored_score = json.loads(key).get("score", "none")
            if stored_score != settings.get("score", "none"):
                found.append((path, "score", stored_score, settings.get("score", "none")))
            stored_k = json.loads(key)
            for name in ("seasonal_scale", "seasonal_stat"):
                if stored_k.get(name, "none") != settings.get(name, "none"):
                    found.append((path, name, stored_k.get(name, "none"), settings.get(name, "none")))
            if "seasonal_max_lag" in settings and stored_k.get("seasonal_max_lag") not in (
                    None, settings["seasonal_max_lag"]):
                found.append((path, "seasonal_max_lag", json.loads(key).get("seasonal_max_lag"),
                              settings["seasonal_max_lag"]))
            stored_gap = json.loads(key).get("gap_members", "regional")
            if settings["n2"] > 0 and stored_gap != settings.get("gap_members", "regional"):
                found.append((path, "gap_members", stored_gap, settings.get("gap_members", "regional")))
    return found


def run_lag_pass(ctx, lag, pas, fields_info, pool, force=False, keep_tables=False):
    """Real detections and reference copies of one lag and pass; returns a summary dict."""
    s = ctx.settings
    dout = ctx.lag_out(lag)
    path = os.path.join(dout, "reference_%s.npz" % pas)
    det_path = os.path.join(dout, "detections_real_%s.npz" % pas)
    key = reference_key(ctx, lag, pas, fields_info)
    if not force and os.path.isfile(path) and os.path.isfile(det_path):
        with np.load(path, allow_pickle=False) as f:
            if str(f["key"]) == key:
                return json.loads(str(f["summary"]))
    grid = ctx.grid(lag)
    seconds = {}
    t0 = time.perf_counter()
    season_info = {}
    tables, valid = ns.detect_field(ctx.field(lag, pas), ctx.neighbourhoods, ctx.thresholds,
                                    s["chunk"], s["max_detections"], season_grid=ctx.season_grid(lag),
                                    season_info=season_info)
    save_tables(det_path, tables)
    real = ctx.stream_counts(tables, grid, lag)
    seconds["real"] = round(time.perf_counter() - t0, 2)
    arrays = {"valid_H": valid["H"], "valid_U": valid["U"]}
    summary = {"streams": {}, "seconds": seconds}
    if season_info:
        summary["season_factors"] = season_info
    results = {}
    for kind in KINDS:
        t0 = time.perf_counter()
        tasks = [(lag, pas, kind, i, valid if kind == "n1_shift" else None, keep_tables) for i in range(s[kind])]
        if pool is not None and len(tasks) > 1:
            results[kind] = pool.map(_copy_task, tasks, chunksize=1)
        else:
            results[kind] = [run_copy(ctx, *t[:4], t[4], t[5]) for t in tasks]
        seconds[kind] = round(time.perf_counter() - t0, 2)
    for stream, t in tables.items():
        thr = ctx.thresholds[t["stat"]]
        entry = {"thresholds": thr, "floor": t["floor"], "n_detections": len(t["site"]),
                 "real": [None if c < 0 else int(c) for c in real[stream]]}
        arrays["real__" + stream] = real[stream]
        for kind in KINDS:
            if not results[kind]:
                continue
            c = np.array([r[0][stream] for r in results[kind]], dtype=np.float64)
            arrays["%s__%s" % (kind, stream)] = c.astype(np.int64)
            entry[kind] = copy_statistics(c)
        summary["streams"][stream] = entry
    if results["n1_shift"]:
        ex = [r[1] for r in results["n1_shift"]]
        summary["n1_shift"] = {
            "sites_with_data": ex[0]["sites_with_data"],
            "sites_not_shifted": ex[0]["sites_not_shifted"],
            "neighbour_pairs": ex[0]["neighbour_pairs"],
            "pairs_same_shift_first_draw_mean": float(np.mean([e["pairs_same_shift_first_draw"] for e in ex])),
            "pairs_same_shift_mean": float(np.mean([e["pairs_same_shift"] for e in ex])),
            "valid_sites_per_time": {
                g: {k: float(np.mean([e["valid_sites"][g][k] for e in ex])) for k in ex[0]["valid_sites"][g]}
                for g in ("H", "U")},
        }
    summary = json.loads(json.dumps(summary, default=_json_default))
    np.savez_compressed(path, key=key, summary=json.dumps(summary), **arrays)
    return summary


# ---------------------------------------------------------------------------
# step 4: events of the real data across lags
# ---------------------------------------------------------------------------

def describe_events(ctx, sites, lags, pas, event_thresholds, max_events):
    """Events of the real data linked across adjacent lags, per stream."""
    grids = {lag: ctx.grid(lag) for lag in lags}
    tables = {lag: load_tables(os.path.join(ctx.lag_out(lag), "detections_real_%s.npz" % pas)) for lag in lags}
    out = {}
    columns = {}

    def site_r(lag, t):
        """Site R (mm) of all sites at one grid time: (n_sites, 3)."""
        if (lag, t) not in columns:
            if pas == "A":
                cols = [sites.reduce(np.array(np.load(os.path.join(ctx.lag_in(lag), "R_%s.npy" % c),
                                                      mmap_mode="r")[:, t:t + 1], dtype=np.float32))[:, 0]
                        for c in COMPONENTS]
            else:
                cols = [np.array(np.load(os.path.join(ctx.lag_out(lag), "resB_%s.npy" % c), mmap_mode="r")[:, t])
                        for c in COMPONENTS]
            columns[(lag, t)] = np.column_stack(cols)
        return columns[(lag, t)]

    for stream in sorted(tables[lags[0]]):
        stat = tables[lags[0]][stream]["stat"]
        if stat not in event_thresholds:
            continue
        thr = event_thresholds[stat]
        members = ctx.members[tables[lags[0]][stream]["neighbourhood"]]
        dets, cat = {}, {"site": [], "mjd": [], "lag": [], "value": []}
        for lag in lags:
            t = tables[lag][stream]
            if thr < t["floor"]:
                raise ValueError("%s, lag %d: threshold %g is below the stored floor %g" % (stream, lag, thr, t["floor"]))
            sel = t["value"] > thr
            mjd = grids[lag][t["t"][sel]]
            dets[lag] = (t["site"][sel], mjd)
            cat["site"].append(t["site"][sel])
            cat["mjd"].append(mjd)
            cat["lag"].append(np.full(int(sel.sum()), lag))
            cat["value"].append(t["value"][sel])
        n_events, labels = ns.link_across_lags(dets, members, ladder=ns.LAG_LADDER)
        events = ns.summarise_events(n_events, np.concatenate([labels[lag] for lag in lags]),
                                     np.concatenate(cat["site"]), np.concatenate(cat["mjd"]),
                                     np.concatenate(cat["lag"]), np.concatenate(cat["value"]), members)
        for ev in events[:max_events]:
            t = int(np.searchsorted(grids[ev["peak_lag"]], ev["peak_mjd"]))
            ev["R_mm"] = np.round(site_r(ev["peak_lag"], t)[ev["sites"]].astype(np.float64), 3)
        out[stream] = {"threshold": thr, "n_events": n_events, "events": events[:max_events]}
    return out


# ---------------------------------------------------------------------------

def parse_thresholds(text):
    out = {}
    for part in text.split(","):
        name, value = part.split("=")
        if name.strip() not in ns.STATISTICS:
            raise ValueError("unknown statistic %r" % name)
        out[name.strip()] = float(value)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="station-stage output directory (<out>/<kernel>)")
    ap.add_argument("--out", default=None, help="output directory (default <run>/network)")
    ap.add_argument("--lags", default=None, help="comma-separated lags (default: all found)")
    ap.add_argument("--passes", default="A,B", help="A, B or A,B")
    ap.add_argument("--n1", type=int, default=0, help="number of N1 copies (independent phases per site)")
    ap.add_argument("--n2", type=int, default=0, help="number of N2 copies (common phases, gaps completed)")
    ap.add_argument("--n1-shift", type=int, default=0, help="number of copies with circular whole-year shifts")
    ap.add_argument("--n2-rounds", type=int, default=ref.COMPLETION_ROUNDS,
                    help="rounds of the gap completion of N2; 0 = zeros in the gaps")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ring-config", default=None, help="JSON file with ring settings per lag and group")
    ap.add_argument("--n2-rescale", default="unit", choices=list(ref.RESCALE_MODES),
                    help="form of the N2 copies: every site at unit robust spread, at its original robust "
                         "spread, (rank) with exactly its own valid values, put back by rank, or a split form: "
                         "values beyond +-%g moved whole in time per site, the bulk through the phases, at their "
                         "original times clipped (split) or filled by the gap completion (split_censor); or "
                         "(split_residual) the part of a value not explained by the regional neighbours moved "
                         "where it is beyond %g of its robust standard deviations"
                         % (ref.SPLIT_LIMIT, ref.SPLIT_LIMIT))
    ap.add_argument("--n1-rescale", default=None,
                    choices=[m for m in ref.RESCALE_MODES if m not in ref.N2_ONLY_FORMS],
                    help="the same for the N1 copies (default: as --n2-rescale; split for split_censor and "
                         "split_residual)")
    ap.add_argument("--chunk", type=int, default=None, help="grid times per chunk")
    ap.add_argument("--max-detections", type=int, default=2_000_000,
                    help="per stream; above it the floor is raised to the next threshold")
    ap.add_argument("--processes", type=int, default=1,
                    help="processes for the reference copies and the seasonal site scale")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="threads for the ring median (the result does not depend on it)")
    ap.add_argument("--keep-reference-tables", action="store_true")
    ap.add_argument("--event-thresholds", default=None, help="e.g. C1H=60,C1U=40,C2H=12,C2U=12")
    ap.add_argument("--max-events", type=int, default=1000)
    ap.add_argument("--gap-members", default="regional", choices=list(ref.GAP_MEMBER_MODES),
                    help="predictor sites of the gap model of the N2 copies: the regional neighbourhoods, or all "
                         "sites within %g km, at most %d members (decision D020)" % (ref.GAP_RADIUS_KM, ref.GAP_MAX_MEMBERS))
    ap.add_argument("--score", default="none", choices=list(sc.SCORE_VARIANTS),
                    help="statistics on rank-based normal scores: per site and component, clipped at %g (site), "
                         "or one map per component for all sites, clipped at %g (pooled); none = on z"
                         % (sc.SCORE_CLIP["site"], sc.SCORE_CLIP["pooled"]))
    ap.add_argument("--seasonal-scale", default="none", choices=list(se.SEASONAL_VARIANTS),
                    help="divide each site's field by its leave-one-year-out seasonal spread factor (site); "
                         "none = unchanged (decision D024)")
    ap.add_argument("--seasonal-stat", default="none", choices=list(se.STAT_VARIANTS),
                    help="divide each stream's statistic by its seasonal factor pooled over the region's "
                         "neighbourhoods (region); none = unchanged (decision D024)")
    ap.add_argument("--seasonal-max-lag", type=int, default=se.MAX_LAG_DEFAULT,
                    help="largest lag (days) with the seasonal scales (default %(default)s)")
    ap.add_argument("--region", default=None,
                    help="LAT_MIN,LAT_MAX,LON_MIN,LON_MAX: detections only of neighbourhoods centred on sites "
                         "in this box, and pass B only at their member sites (identical values there)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    t_all = time.perf_counter()
    run = os.path.abspath(args.run)
    out = os.path.abspath(args.out) if args.out else os.path.join(run, "network")
    passes = [p.strip() for p in args.passes.split(",") if p.strip()]
    if not passes or set(passes) - {"A", "B"}:
        ap.error("--passes must be A, B or A,B")
    lags = find_lags(run)
    if args.lags:
        want = [int(x) for x in args.lags.split(",")]
        missing = sorted(set(want) - set(lags))
        if missing:
            ap.error("lags not found in the run: %s" % missing)
        lags = sorted(want)
    if not lags:
        ap.error("no lag directories found in %s" % run)
    try:
        ref.check_seed(args.seed)
    except ValueError as e:
        ap.error("--seed: %s" % e)
    ring_config = read_json(args.ring_config) if args.ring_config else None
    settings = {"seed": args.seed, "n1": args.n1, "n2": args.n2, "n1_shift": args.n1_shift,
                "n2_rounds": args.n2_rounds, "n2_rescale": args.n2_rescale,
                "n1_rescale": args.n1_rescale or ("split" if args.n2_rescale in ref.N2_ONLY_FORMS
                                                   else args.n2_rescale),
                "chunk": args.chunk, "max_detections": args.max_detections,
                "thresholds": {k: [float(x) for x in v] for k, v in ns.DEFAULT_THRESHOLDS.items()}}
    if args.score != "none":
        settings["score"] = args.score
    if args.gap_members != "regional":
        settings["gap_members"] = args.gap_members
    if args.seasonal_scale != "none":
        settings["seasonal_scale"] = args.seasonal_scale
    if args.seasonal_stat != "none":
        settings["seasonal_stat"] = args.seasonal_stat
    if args.seasonal_scale != "none" or args.seasonal_stat != "none":
        settings["seasonal_max_lag"] = args.seasonal_max_lag
    if args.region:
        try:
            box = [float(x) for x in args.region.split(",")]
            if len(box) != 4:
                raise ValueError
            ns.in_box([0.0], [0.0], box)
        except ValueError:
            ap.error("--region must be LAT_MIN,LAT_MAX,LON_MIN,LON_MAX with LAT_MIN <= LAT_MAX")
        settings["region"] = box
    split =bool(set(ref.SPLIT_FORMS) & {settings["n1_rescale"], settings["n2_rescale"]})
    split_limit = ref.SPLIT_LIMIT if split else None
    mixed = other_forms(out, settings, [(lag, pas) for lag in lags for pas in passes] if args.force else ())
    if mixed:
        ap.error("the output directory holds reference copies of another form (%s); use another --out, or "
                 "--force to replace those of the lags and passes of this run"
                 % "; ".join("%s: %s copies '%s', asked for '%s'" % (os.path.relpath(p, out), kind, form, want)
                             for p, kind, form, want in mixed[:4]))

    sites = build_geometry(run, out)
    ctx = Context(run, out, settings)
    summary = {
        "stage_version": STAGE_VERSION, "run": run, "seed": args.seed,
        "n1_copies": args.n1, "n2_copies": args.n2, "n1_shift_copies": args.n1_shift,
        "n2_rounds": args.n2_rounds, "n2_rescale": args.n2_rescale,
        "n1_rescale": settings["n1_rescale"], "split_limit": split_limit,
        "split_move": ref.SPLIT_MOVE if split else None,
        "n2_split_move": ref.SPLIT_MOVES.get(args.n2_rescale),
        "passes": passes, "lags": {},
        "n_stations": int(len(sites.site_of_station)), "n_sites": sites.n_sites,
        "sites_with_several_stations": int((sites.n_stations > 1).sum()),
        "neighbourhoods": {name: {"radius_km": r, "size": k,
                                  "usable": int((ctx.neighbourhoods[name].size >= ns.MIN_VALID_SITES).sum())}
                           for name, (r, k) in ns.NEIGHBOURHOODS.items()},
        "ring_config": ring_config, "max_detections": args.max_detections,
        "score": args.score, "score_rules": sc.SCORE_RULES if args.score != "none" else None,
        "gap_members": args.gap_members,
        "seasonal_scale": args.seasonal_scale,
        "seasonal_stat": args.seasonal_stat,
        "seasonal_stat_rules": se.STAT_RULES if args.seasonal_stat != "none" else None,
        "seasonal_max_lag": settings.get("seasonal_max_lag"),
        "seasonal_rules": se.RULES if args.seasonal_scale != "none" else None,
        "region": settings.get("region"),
    }
    if ctx.centres is not None:
        summary["region_centre_sites"] = int(ctx.centres.sum())
        summary["region_pass_b_sites"] = int(ctx.zone.sum())
    station_json = os.path.join(run, "station_stage.json")
    if os.path.isfile(station_json):
        with open(station_json, "rb") as f:
            summary["station_stage_json_sha256"] = hashlib.sha256(f.read()).hexdigest()

    ring_cache = {}
    fields = {}
    for lag in lags:
        fields[lag] = build_fields(ctx, sites, lag, passes, ring_config, ring_cache, args.force, args.chunk,
                                   args.threads, args.processes)
        print("lag %d: fields ready (%.1f s)" % (lag, fields[lag]["seconds"]), flush=True)
    del ring_cache

    pool = None
    if args.processes > 1 and max(args.n1, args.n2, args.n1_shift) > 1:
        pool = multiprocessing.Pool(args.processes, initializer=_init_worker, initargs=(run, out, settings))
    try:
        for lag in lags:
            grid = ctx.grid(lag)
            entry = {"n_times": len(grid), "first_mjd": int(grid[0]) if len(grid) else None,
                     "step_days": int(grid[1] - grid[0]) if len(grid) > 1 else None,
                     "fields": {k: v for k, v in fields[lag].items() if k != "key"}, "passes": {}}
            for pas in passes:
                entry["passes"][pas] = run_lag_pass(ctx, lag, pas, fields[lag], pool, args.force,
                                                    args.keep_reference_tables)
                print("lag %d pass %s: %s" % (lag, pas, entry["passes"][pas]["seconds"]), flush=True)
            summary["lags"][str(lag)] = entry
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    if args.event_thresholds:
        thr = parse_thresholds(args.event_thresholds)
        for pas in passes:
            write_json(os.path.join(out, "events_%s.json" % pas),
                       describe_events(ctx, sites, lags, pas, thr, args.max_events))
    summary["seconds_total"] = round(time.perf_counter() - t_all, 2)
    write_json(os.path.join(out, "network_stage.json"), summary)
    print("done: %s" % os.path.join(out, "network_stage.json"))
    return summary


if __name__ == "__main__":
    main()
