"""Injection test of the Line A revision: rank of a synthetic episode with and without the seasonal layers.

A synthetic transient (linear ramps of a fixed displacement vector at a few
centre sites of a tuning region) is added to the real pass-A z field of the
T018 network stage (before 2018; `faultline.field_inject`). The field is then
detected as in the network stage, in three variants:
  none         the field as it is;
  site         layer 1: every zone row divided by its seasonal factor
               (`faultline.seasonal.apply`);
  site+region  layer 1 and layer 2 (each stream divided by its factor pooled
               over the region, `network_stage.detect_field(season_grid=...)`),
and ranked per stream with the revised tier-2 rules (`--options`) at the
region's registered K. For every onset of the case the result is the best
rank over the streams of an episode that overlaps the injected ramp in time
(episode span = first to last detection day widened by 1.5 lag) and has a
footprint site within 100 km of an injected site; if none is in the top K,
the largest detection value near the injection over the stream's top-K
threshold u_K (best over the streams). The
same is recorded at amplitude 0 (the field unchanged), so that a real
episode at the same place and time is not taken for the injected one, and
the number of the other top-K episodes that differ from those at amplitude 0.

Cases (`CASES`): short-term events over 5 days in SW Japan, 1 to 8 mm at
4 sites and 1 to 4 mm at 15 sites; season-locked annual events (the same
ramp every 20 January) and one event across New Year, 4 mm at 4 and at 15
sites; one large rare episode
(10 sites, 8 mm over 14 days) in central Europe. Pass A only; no catalogue
is read.

Example
  py scripts/lineA_inject_rank.py --t018 D:\\Faultline\\runs\\T018_tier2 --out D:\\Faultline\\runs\\rev1_inject --cases swj_short
"""
import argparse
import json
import multiprocessing
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)
from faultline import field_inject as fi  # noqa: E402
from faultline import network_stage as ns  # noqa: E402
from faultline import seasonal as se  # noqa: E402
from faultline import station_stage as ss  # noqa: E402
from faultline import tier2 as t2  # noqa: E402
import lineA_network_stage as nsc  # noqa: E402
import lineA_tier2 as runner  # noqa: E402

COMPONENTS = ("E", "N", "U")
VARIANTS = ("none", "site", "site+region")
OPTIONS = {"merge_km": t2.MATCH_KM, "min_footprint": 3, "threshold_scan": "fine"}
SE_DIRECTION = (0.6, -0.8, 0.0)          # unit horizontal vector towards south-east
CASES = {
    "swj_short": {"region": "swjapan", "centre": (33.6, 133.3), "n_sites": 4, "onsets": ["2012-06-15"],
                  "duration": 5, "direction": SE_DIRECTION, "amplitudes": (1.0, 2.0, 4.0, 8.0), "lags": (3, 7)},
    "swj_short15": {"region": "swjapan", "centre": (33.6, 133.3), "n_sites": 15, "onsets": ["2012-06-15"],
                    "duration": 5, "direction": SE_DIRECTION, "amplitudes": (1.0, 2.0, 4.0), "lags": (7,)},
    "swj_annual": {"region": "swjapan", "centre": (33.6, 133.3), "n_sites": 4,
                   "onsets": ["%d-01-20" % y for y in range(2006, 2017)], "duration": 5,
                   "direction": SE_DIRECTION, "amplitudes": (4.0,), "lags": (7,)},
    "swj_newyear": {"region": "swjapan", "centre": (33.6, 133.3), "n_sites": 4, "onsets": ["2010-12-30"],
                    "duration": 5, "direction": SE_DIRECTION, "amplitudes": (4.0,), "lags": (7,)},
    "swj_annual15": {"region": "swjapan", "centre": (33.6, 133.3), "n_sites": 15,
                     "onsets": ["%d-01-20" % y for y in range(2006, 2017)], "duration": 5,
                     "direction": SE_DIRECTION, "amplitudes": (4.0,), "lags": (7,)},
    "swj_newyear15": {"region": "swjapan", "centre": (33.6, 133.3), "n_sites": 15, "onsets": ["2010-12-30"],
                      "duration": 5, "direction": SE_DIRECTION, "amplitudes": (4.0,), "lags": (7,)},
    # 2010-12-30 meets a coherent pre-existing episode of near-opposite direction at the same sites;
    # a second New Year in a quieter year
    "swj_newyear15b": {"region": "swjapan", "centre": (33.6, 133.3), "n_sites": 15, "onsets": ["2012-12-30"],
                       "duration": 5, "direction": SE_DIRECTION, "amplitudes": (4.0,), "lags": (7,)},
    # the same event at New Year and in summer, same sites (SW Japan winters are too noisy at 4 mm)
    "ce_newyear": {"region": "ceurope", "centre": (50.0, 10.0), "n_sites": 10, "onsets": ["2012-12-30"],
                   "duration": 5, "direction": SE_DIRECTION, "amplitudes": (2.0, 4.0), "lags": (7,)},
    "ce_summer": {"region": "ceurope", "centre": (50.0, 10.0), "n_sites": 10, "onsets": ["2012-06-30"],
                  "duration": 5, "direction": SE_DIRECTION, "amplitudes": (2.0, 4.0), "lags": (7,)},
    "ce_large": {"region": "ceurope", "centre": (50.0, 10.0), "n_sites": 10, "onsets": ["2012-08-01"],
                 "duration": 14, "direction": SE_DIRECTION, "amplitudes": (8.0,), "lags": (14,)},
}
_EPOCH = np.datetime64("1858-11-17", "D")


def mjd(date):
    return int((np.datetime64(date, "D") - _EPOCH).astype(np.int64))


def _layer1_block(task):
    path_tpl, c, r0, r1, grid, mask = task
    src = np.load(path_tpl % c, mmap_mode="r")
    part, _ = se.apply(np.array(src[r0:r1], dtype=np.float64), grid, row_mask=mask)
    return c, r0, r1, part


class Region:
    """The T018 pass-A field of one region at one lag, with its layer-1 form cached."""

    def __init__(self, t018, region, cache, processes):
        self.region = region
        self.station = os.path.join(t018, region, "station", "d2")
        self.net = os.path.join(t018, region, "network")
        with open(os.path.join(self.net, "network_stage.json"), encoding="utf-8") as f:
            stage = json.load(f)
        settings = {"thresholds": {k: [float(x) for x in v] for k, v in ns.DEFAULT_THRESHOLDS.items()},
                    "region": list(t2.REGIONS[region]), "max_detections": stage["max_detections"],
                    "chunk": None}
        self.ctx = nsc.Context(self.station, self.net, settings)
        self.run = runner.NetworkRun(self.station, self.net, t2.REGIONS[region])
        self.lat, self.lon, _, self.centre_mask = self.run.sites()
        self.site_of_station = np.load(os.path.join(self.net, "site_of_station.npy"))
        self.cache, self.processes = cache, processes
        self.k = None

    def z(self, lag):
        return [np.array(np.load(os.path.join(self.net, "lag%d" % lag, "zA_%s.npy" % c), mmap_mode="r"),
                         dtype=np.float32) for c in COMPONENTS]

    def q(self, lag):
        """Layer-1 form of the zone rows (other rows unchanged, i.e. empty in a region run)."""
        out = os.path.join(self.cache, self.region, "lag%d" % lag)
        paths = [os.path.join(out, "qA_%s.npy" % c) for c in COMPONENTS]
        if all(os.path.isfile(p) for p in paths):
            return [np.load(p) for p in paths]
        os.makedirs(out, exist_ok=True)
        grid = self.ctx.grid(lag)
        z = self.z(lag)
        q = [a.copy() for a in z]
        tpl = os.path.join(self.net, "lag%d" % lag, "zA_%s.npy")
        tasks = [(tpl, c, r0, min(r0 + 32, len(z[0])), grid, self.ctx.zone[r0:min(r0 + 32, len(z[0]))])
                 for c in COMPONENTS for r0 in range(0, len(z[0]), 32)]
        with multiprocessing.Pool(self.processes) as pool:
            for c, r0, r1, part in pool.imap_unordered(_layer1_block, tasks):
                q[COMPONENTS.index(c)][r0:r1] = part
        for p, a in zip(paths, q):
            np.save(p, a)
        return q

    def pick_sites(self, centre, n, lag, onsets):
        """The n centre sites nearest to `centre` whose pass-A E value is valid at >= 80 % of the onsets."""
        grid = self.ctx.grid(lag)
        zE = np.load(os.path.join(self.net, "lag%d" % lag, "zA_E.npy"), mmap_mode="r")
        idx = np.clip(np.searchsorted(grid, [mjd(o) for o in onsets]), 0, len(grid) - 1)
        cand = np.flatnonzero(self.centre_mask)
        ok = np.isfinite(np.asarray(zE[cand][:, idx])).mean(axis=1) >= 0.8
        cand = cand[ok]
        d = ns.great_circle_km(self.lat[cand], self.lon[cand], centre[0], centre[1])
        return cand[np.argsort(d, kind="stable")[:n]]

    def increments(self, sites, lag, onsets, duration, vector):
        grid = self.ctx.grid(lag)
        scale = np.load(os.path.join(self.station, "lag%d" % lag, "scale.npy"), mmap_mode="r")
        years = np.load(os.path.join(self.station, "lag%d" % lag, "scale_years.npy"))
        on = [mjd(o) for o in onsets]
        first, last = min(on) - 2, max(on) + int(duration) + 2
        disp = fi.ramp_displacement(on, duration, vector, first, last)
        out = {}
        for s in sites:
            sy = fi.site_year_scale(scale, np.flatnonzero(self.site_of_station == s))
            out[int(s)] = fi.z_increment(disp, first, grid, lag, fi.scale_on_grid(sy, years, grid))
        return out


def detect_and_rank(reg, lag, field, variant, k, options):
    grid = reg.ctx.grid(lag)
    tables, _ = ns.detect_field(ns.ArrayField(*field), reg.ctx.neighbourhoods, reg.ctx.thresholds, None,
                                reg.ctx.settings["max_detections"],
                                season_grid=grid if variant == "site+region" else None)
    out = {}
    for stream, t in tables.items():
        st = t2.StreamEvents(t, reg.run.members(t["neighbourhood"]), grid, lag, reg.lat, reg.lon, options)
        u, found, flagged, ev = st.top(k)
        out[stream] = {"u": u, "found": found, "flagged": bool(flagged), "stream_events": st, "lag": lag,
                       "events": [(e["peak_mjd"], int(e["peak_site"]), e["span"], e["footprint"].tolist(),
                                   e["peak_value"]) for e in ev]}
    return out


def _near_sites(sites, lat, lon):
    near = set()
    for s in sites:
        d = ns.great_circle_km(lat, lon, lat[s], lon[s])
        near |= set(np.flatnonzero(d <= t2.MATCH_KM).tolist())
    return near


def _matches(span, fp, a0, a1, near):
    return span[0] <= a1 and span[1] >= a0 and bool(near.intersection(fp))


def peak_ratio(r, a0, a1, near):
    """Largest detection value of one stream near the injection (centre site within 100 km of an
    injected site, grid time within 1.5 lag of the ramp) over the stream's u_K, or None.

    Beyond the top K no rank is given: at thresholds well below u_K the fragment merging joins
    unrelated episodes, so a rank there would not be comparable with the top-K ranks."""
    st, lag = r["stream_events"], r["lag"]
    w = 1.5 * lag
    sel = (np.isin(st.site, list(near)) & (st.mjd >= a0 - w) & (st.mjd <= a1 + w))
    if not sel.any():
        return None
    return round(float(st.value[sel].max()) / r["u"], 3)


def match(ranked, onsets, duration, sites, lat, lon):
    """Per onset: [rank, stream, peak value / u_K] of the best-ranked matching episode in the top K over
    the streams, or [None, stream, largest `peak_ratio`] if none is in the top K, or None if no
    detection is near the injection."""
    near = _near_sites(sites, lat, lon)
    res = []
    for o in onsets:
        a0, a1 = mjd(o), mjd(o) + duration
        best = None
        for stream, r in ranked.items():
            for rank, (pk, ps, span, fp, val) in enumerate(r["events"], 1):
                if _matches(span, fp, a0, a1, near):
                    if best is None or rank < best[0]:
                        best = [rank, stream, round(val / r["u"], 3)]
                    break
        if best is None:
            for stream, r in ranked.items():
                pr = peak_ratio(r, a0, a1, near)
                if pr is not None and (best is None or pr > best[2]):
                    best = [None, stream, pr]
        res.append(best)
    return res


def match_by_stream(ranked, onsets, duration, sites, lat, lon):
    """Per onset and stream: [rank, peak value / u_K] of the stream's best-ranked matching top-K episode,
    or [None, largest `peak_ratio`], or None. Shows an injection in its own stream even where an
    unrelated episode of another stream already matches the window (so `match` cannot change)."""
    near = _near_sites(sites, lat, lon)
    res = []
    for o in onsets:
        a0, a1 = mjd(o), mjd(o) + duration
        per = {}
        for stream, r in ranked.items():
            hit = None
            for rank, (pk, ps, span, fp, val) in enumerate(r["events"], 1):
                if _matches(span, fp, a0, a1, near):
                    hit = [rank, round(val / r["u"], 3)]
                    break
            if hit is None:
                pr = peak_ratio(r, a0, a1, near)
                hit = None if pr is None else [None, pr]
            per[stream] = hit
        res.append(per)
    return res


def others_changed(ranked, base, onsets, duration, sites, lat, lon):
    """Number of top-K episodes (all streams) not matching the injection that are absent at amplitude 0."""
    def keyset(r):
        return {(s, pk, ps) for s, x in r.items() for (pk, ps, span, fp, val) in x["events"]}
    inj = set()
    for s, x in ranked.items():
        for (pk, ps, span, fp, val) in x["events"]:
            if any(span[0] <= mjd(o) + duration and span[1] >= mjd(o) for o in onsets):
                inj.add((s, pk, ps))
    return len(keyset(ranked) - keyset(base) - inj)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t018", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(runner.REPO, runner.PREREG_INPUTS), encoding="utf-8") as f:
        ks = json.load(f)["K"]
    logf = open(os.path.join(a.out, "inject_rank.log"), "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    regions = {}
    results = {}
    path = os.path.join(a.out, "inject_rank.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            results = json.load(f)
    for name in a.cases.split(","):
        case = CASES[name]
        reg = regions.get(case["region"]) or Region(a.t018, case["region"], os.path.join(a.out, "cache"),
                                                    a.processes)
        regions[case["region"]] = reg
        k = int(ks[case["region"]])
        for o in case["onsets"]:
            if mjd(o) + case["duration"] + 3 * max(case["lags"]) >= t2.CUTOFF_MJD:
                raise ValueError("onset %s reaches 2018" % o)
        res = {"region": case["region"], "K": k, "onsets": case["onsets"], "duration": case["duration"],
               "direction": case["direction"], "lags": {}}
        for lag in case["lags"]:
            sites = reg.pick_sites(case["centre"], case["n_sites"], lag, case["onsets"])
            res["sites"] = [int(s) for s in sites]
            res["site_lat_lon"] = [[round(float(reg.lat[s]), 3), round(float(reg.lon[s]), 3)] for s in sites]
            unit = reg.increments(sites, lag, case["onsets"], case["duration"], case["direction"])
            z = reg.z(lag)
            q = reg.q(lag) if any(v != "none" for v in a.variants.split(",")) else None
            per = {}
            for variant in a.variants.split(","):
                base_field = z if variant == "none" else q
                t0 = time.time()
                base = detect_and_rank(reg, lag, base_field, variant, k, OPTIONS)
                row = {"0": {"match": match(base, case["onsets"], case["duration"], sites, reg.lat, reg.lon),
                             "by_stream": match_by_stream(base, case["onsets"], case["duration"], sites,
                                                          reg.lat, reg.lon)}}
                for amp in case["amplitudes"]:
                    field = [b.copy() for b in base_field]
                    for s, dz in unit.items():
                        zs = fi.add([z[c][s] for c in range(3)], amp * dz)
                        if variant != "none":
                            zs = list(se.apply(np.array(zs, dtype=np.float64), reg.ctx.grid(lag))[0])
                        for c in range(3):
                            field[c][s] = zs[c]
                    ranked = detect_and_rank(reg, lag, field, variant, k, OPTIONS)
                    row["%g" % amp] = {
                        "match": match(ranked, case["onsets"], case["duration"], sites, reg.lat, reg.lon),
                        "by_stream": match_by_stream(ranked, case["onsets"], case["duration"], sites,
                                                     reg.lat, reg.lon),
                        "others_changed": others_changed(ranked, base, case["onsets"], case["duration"], sites,
                                                         reg.lat, reg.lon)}
                per[variant] = row
                log("%s lag %d %s: %.0f s  %s" % (name, lag, variant, time.time() - t0,
                                                  json.dumps({k_: v["match"] for k_, v in row.items()})))
            res["lags"][str(lag)] = per
        results[name] = res
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
    return results


if __name__ == "__main__":
    main()
