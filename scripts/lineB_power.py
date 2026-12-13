"""Line B power study: synthetic pre-event slip injected at control times,
passed through the multi-earthquake stack (PLAN section 7, "Power first").

Subcommands
  plan     read the catalogue before the lock, select events, station sets per
           window (from station first/last dates only), screen; write
           events.csv and settings.json to --out.
  run      per event and window: control times, window measures with and
           without injection, per-event estimates; one .npz per event under
           --out/events/. Resumes (existing files are skipped).
  summary  stacks, null thresholds, power curves, detection limits against
           the number of events; summary.json, power.csv, summary.txt.

No real earthquake window is evaluated: every window ends at a control time
(<= 2018-01-01) that the screen keeps clear of the year before and the
post-seismic period of every nearby earthquake, the event's own included.
Station data are read through faultline.lock.load_station_prelock only.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import DEFAULT_DERIVED_ROOT, DEFAULT_RAW_ROOT  # noqa: E402
from faultline import lineb_power as lp  # noqa: E402
from faultline.lock import DEFAULT_DAILY_DIR, read_catalogue_prelock  # noqa: E402
from faultline.sources import mw_from_moment  # noqa: E402

CAT_DIR = r"D:\Faultline\raw\catalogs\comcat"
CAT_NAME = "comcat_M5_19940101_20261212_retr20261212T011518Z"
DEFAULTS = {
    "catalogue": os.path.join(CAT_DIR, CAT_NAME + ".csv"),
    "meta": os.path.join(CAT_DIR, CAT_NAME + ".json"),
    "quality": os.path.join(DEFAULT_DERIVED_ROOT, "station_quality.csv"),
    "steps": os.path.join(DEFAULT_RAW_ROOT, "meta", "steps.txt"),
}


def load_inputs(a):
    rows = read_catalogue_prelock(a.catalogue, a.meta)
    cat = lp.events_from_rows(rows)
    table = lp.read_station_table(a.quality)
    steps = lp.read_equipment_steps_prelock(a.steps)
    return rows, cat, table, steps


def settings_from(a):
    s = lp.PowerSettings()
    if getattr(a, "windows", None):
        s.windows = tuple(int(x) for x in a.windows.split(","))
    if getattr(a, "n_controls", None):
        s.n_controls = a.n_controls
    return s


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def cmd_plan(a):
    os.makedirs(a.out, exist_ok=True)
    s = settings_from(a)
    rows, cat, table, steps = load_inputs(a)
    events = [e for e in cat if e.mag >= s.min_mag and e.depth_km <= s.max_depth_km]
    out_rows = []
    for ev in events:
        mech = lp.proxy_mechanism(ev.id, s.seed)
        screen = lp.Screen.near(ev, cat, s)
        rec = {"id": ev.id, "mjd": "%.6f" % ev.mjd, "lat": ev.lat, "lon": ev.lon,
               "depth_km": ev.depth_km, "mag": ev.mag, "mag_type": ev.mag_type,
               "strike": "%.1f" % mech[0], "dip": mech[1], "rake": mech[2], "mech_class": mech[3]}
        for w in s.windows:
            idx, g = lp.signal_set(ev, mech, table, w, s)
            rec["n_sig_%d" % w] = len(idx)
            rec["clean_%d" % w] = int(lp.event_is_clean(ev, w, screen, s))
            rec["nominal_info_%d" % w] = "%.4g" % float(np.sum((g / lp.SIGMA_NOMINAL_MM) ** 2))
        out_rows.append(rec)
    with open(os.path.join(a.out, "events.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        wr.writeheader()
        wr.writerows(out_rows)
    meta = {"settings": s.to_json(), "catalogue": a.catalogue, "catalogue_rows_before_lock": len(rows),
            "earthquakes_before_lock": len(cat), "selected_events": len(events),
            "stations_with_prelock_data": len(table), "equipment_step_stations": len(steps)}
    counts = {}
    for w in s.windows:
        el = [r for r in out_rows if r["n_sig_%d" % w] >= s.n_signal_min]
        cl = [r for r in el if r["clean_%d" % w]]
        counts[w] = {"eligible": len(el), "eligible_and_clean": len(cl)}
    meta["counts"] = counts
    with open(os.path.join(a.out, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "settings"}, indent=1))


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

_G = {}


def _init_worker(a_dict):
    a = argparse.Namespace(**a_dict)
    _, cat, table, steps = load_inputs(a)
    _G.update(cat=cat, table=table, steps=steps, settings=settings_from(a),
              cache=lp.StationCache(daily_dir=a.daily_dir), out=a.out)


def _event_from_rec(rec):
    ev = lp.Event(id=rec["id"], mjd=float(rec["mjd"]), lat=float(rec["lat"]), lon=float(rec["lon"]),
                  depth_km=float(rec["depth_km"]), mag=float(rec["mag"]), mag_type=rec["mag_type"])
    mech = (float(rec["strike"]), float(rec["dip"]), float(rec["rake"]), rec["mech_class"])
    return ev, mech


def _job(item):
    rec, windows = item
    s, table, steps, cache, cat = _G["settings"], _G["table"], _G["steps"], _G["cache"], _G["cat"]
    ev, mech = _event_from_rec(rec)
    path = os.path.join(_G["out"], "events", ev.id + ".npz")
    if os.path.exists(path):
        return ev.id, "exists", 0.0
    t0 = time.time()
    screen = lp.Screen.near(ev, cat, s)
    seed = int.from_bytes(ev.id.encode()[:8].ljust(8, b"\0"), "big") ^ s.seed
    rng = np.random.default_rng(seed)
    store, info = {}, {"id": ev.id, "mag": ev.mag, "windows": {}}
    for w in windows:
        diag = {}
        res = lp.run_event_window(ev, mech, w, table, steps, screen, cache, s, rng, diag)
        if res is None:
            info["windows"][str(w)] = {"failed": True, "diag": diag}
            continue
        for k, v in res.items():
            store["w%d_%s" % (w, k)] = v
        info["windows"][str(w)] = {"n_controls": int(len(res["control_days"])),
                                   "info_total": res["info_total"],
                                   "max_template_mm": res["max_template_mm"], "diag": diag}
    tmp = path + ".tmp.npz"
    np.savez(tmp, info=json.dumps(info), **store)
    os.replace(tmp, path)
    return ev.id, "done", time.time() - t0


def cmd_run(a):
    import multiprocessing as mp
    s = settings_from(a)
    os.makedirs(os.path.join(a.out, "events"), exist_ok=True)
    with open(os.path.join(a.out, "events.csv"), encoding="utf-8") as f:
        recs = list(csv.DictReader(f))
    items = []
    for r in recs:
        ws = [w for w in s.windows if int(r["n_sig_%d" % w]) >= s.n_signal_min
              and (a.include_unclean or int(r["clean_%d" % w]))]
        if ws:
            items.append((r, ws))
    rng = np.random.default_rng(s.seed)
    if a.max_events and len(items) > a.max_events:
        pick = np.sort(rng.choice(len(items), size=a.max_events, replace=False))
        items = [items[i] for i in pick]
    with open(os.path.join(a.out, "run_settings.json"), "w", encoding="utf-8") as f:
        json.dump({"settings": s.to_json(), "n_jobs": len(items), "max_events": a.max_events,
                   "include_unclean": a.include_unclean, "daily_dir": a.daily_dir,
                   "events": [it[0]["id"] for it in items]}, f, indent=1)
    print("jobs:", len(items), flush=True)
    t0 = time.time()
    a_dict = vars(a).copy()
    a_dict.pop("func", None)
    if a.processes <= 1:
        _init_worker(a_dict)
        results = map(_job, items)
    else:
        pool = mp.Pool(a.processes, initializer=_init_worker, initargs=(a_dict,))
        results = pool.imap_unordered(_job, items)
    for n, (eid, state, dt) in enumerate(results, 1):
        print("%d/%d %s %s %.1fs elapsed %.0fs" % (n, len(items), eid, state, dt, time.time() - t0),
              flush=True)
    if a.processes > 1:
        pool.close()
        pool.join()


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def _load_results(out, w, only=None):
    res = []
    for fn in sorted(os.listdir(os.path.join(out, "events"))):
        if not fn.endswith(".npz") or fn.endswith(".tmp.npz"):
            continue
        if only is not None and fn[:-4] not in only:
            continue
        z = np.load(os.path.join(out, "events", fn), allow_pickle=False)
        key = "w%d_phi_hat" % w
        if key not in z.files:
            continue
        info = json.loads(str(z["info"]))
        res.append({"id": info["id"], "mag": info["mag"], "phi_hat": z[key],
                    "max_template_mm": float(info["windows"][str(w)]["max_template_mm"])})
    return res


def cmd_summary(a):
    s = settings_from(a)
    rs = os.path.join(a.out, "run_settings.json")
    if os.path.exists(rs):
        # the injection ladder and shapes are those the run used
        with open(rs, encoding="utf-8") as f:
            stored = json.load(f)["settings"]
        for k in ("phi_levels", "shapes", "phi_ref", "clip_z", "exp_tau_fraction"):
            v = stored[k]
            setattr(s, k, tuple(v) if isinstance(v, list) else v)
    labels = lp.column_labels(s)
    levels = np.array(s.phi_levels)
    rng = np.random.default_rng(s.seed + 1)
    summary = {"settings": s.to_json(), "only_clean": a.only_clean, "windows": {}}
    csv_rows = []
    clean = {}
    if a.only_clean:
        with open(os.path.join(a.out, "events.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for w in s.windows:
                    if int(r.get("clean_%d" % w, 0)):
                        clean.setdefault(w, set()).add(r["id"])
    for w in s.windows:
        res = _load_results(a.out, w, clean.get(w, set()) if a.only_clean else None)
        if len(res) < 2:
            continue
        ph = [r["phi_hat"] for r in res]
        n_ev = len(ph)
        n_list = sorted(set([n for n in (5, 10, 20, 40, 80, 160) if n < n_ev] + [n_ev]))
        wsum = {"n_events": n_ev, "by_n": {}}
        for n in n_list:
            reps = 1 if n == n_ev else a.subsets
            lims = {}
            for _ in range(reps):
                sub = np.arange(n_ev) if n == n_ev else rng.choice(n_ev, size=n, replace=False)
                # capped: no event above s_max (equal shares when N * s_max < 1);
                # uncapped: plain inverse-variance weights, for comparison
                for cap_name, cap in (("cap", s.s_max), ("nocap", 1.0)):
                    pc = lp.power_curves([ph[i] for i in sub], labels, s, rng, s_max=cap)
                    for si, shape in enumerate(s.shapes):
                        cols = slice(1 + si * len(levels), 1 + (si + 1) * len(levels))
                        for al in s.alphas:
                            for tg in s.power_targets:
                                key = "%s_%s_a%g_p%g" % (cap_name, shape, al, tg)
                                lims.setdefault(key, []).append(
                                    lp.detection_limit(levels, pc["power"][al][cols], tg))
                    if n == n_ev and cap_name == "cap":
                        full = pc
            wsum["by_n"][str(n)] = {k: {"median": float(np.nanmedian(v)) if np.any(np.isfinite(v)) else None,
                                        "min": float(np.nanmin(v)) if np.any(np.isfinite(v)) else None,
                                        "max": float(np.nanmax(v)) if np.any(np.isfinite(v)) else None,
                                        "n_subsets": len(v), "n_not_reached": int(np.sum(~np.isfinite(v)))}
                                    for k, v in lims.items()}
        # full set: power table, response, physical translation
        wsum["null_sd"] = full["null_sd"]
        wsum["null_mean"] = full["null_mean"]
        wsum["thresholds"] = {str(k): v for k, v in full["thresholds"].items()}
        wsum["max_share"] = float(np.max(full["shares"]))
        wsum["top_events"] = [res[i]["id"] for i in np.argsort(-full["shares"])[:5]]
        mags = np.array([r["mag"] for r in res])
        gmax = np.array([r["max_template_mm"] for r in res])
        phys = {}
        for si, shape in enumerate(s.shapes):
            cols = slice(1 + si * len(levels), 1 + (si + 1) * len(levels))
            wsum["response_" + shape] = [float(x) for x in full["response"][cols.start - 1:cols.stop - 1]]
            for al in s.alphas:
                for k, lev in enumerate(levels):
                    csv_rows.append({"window": w, "shape": shape, "alpha": al, "phi": lev,
                                     "power": float(full["power"][al][cols][k]), "n_events": n_ev})
            lim = wsum["by_n"][str(n_ev)]["cap_%s_a0.01_p0.5" % shape]["median"]
            if lim is not None:
                mw_pre = mw_from_moment(lim * lp.moment_from_mw(mags))
                phys[shape] = {"phi_50_a0.01": lim,
                               "preslip_mw_median": float(np.median(mw_pre)),
                               "preslip_mw_p10_p90": [float(np.percentile(mw_pre, 10)),
                                                      float(np.percentile(mw_pre, 90))],
                               "max_station_mm_median_linear": float(np.median(lim * gmax))}
        wsum["physical"] = phys
        wsum["event_mag_median"] = float(np.median(mags))
        summary["windows"][str(w)] = wsum
    tag = "_clean" if a.only_clean else ""
    with open(os.path.join(a.out, "summary%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    if csv_rows:
        with open(os.path.join(a.out, "power%s.csv" % tag), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            wr.writeheader()
            wr.writerows(csv_rows)
    lines = []
    for w, ws in summary["windows"].items():
        lines.append("W=%s d: %d events, null sd %.3g, max share %.2f" % (w, ws["n_events"], ws["null_sd"],
                                                                         ws["max_share"]))
        for n, d in ws["by_n"].items():
            parts = []
            for cap_name in ("cap", "nocap"):
                for shape in s.shapes:
                    v = d["%s_%s_a0.01_p0.5" % (cap_name, shape)]["median"]
                    parts.append("%s %s %s" % (cap_name, shape, "n/r" if v is None else "%.3g" % v))
            lines.append("  N=%s phi50(a=0.01, median over subsets): %s" % (n, ", ".join(parts)))
        for shape, p in ws["physical"].items():
            lines.append("  %s: preslip Mw median %.2f (p10-p90 %.2f-%.2f), max-station signal %.2f mm"
                         % (shape, p["preslip_mw_median"], *p["preslip_mw_p10_p90"],
                            p["max_station_mm_median_linear"]))
    with open(os.path.join(a.out, "summary%s.txt" % tag), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("plan", cmd_plan), ("run", cmd_run), ("summary", cmd_summary)):
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        p.add_argument("--out", required=True)
        p.add_argument("--windows", default=None, help="comma list of window lengths (days)")
        p.add_argument("--n-controls", type=int, default=None)
        for k, v in DEFAULTS.items():
            p.add_argument("--" + k, default=v)
        p.add_argument("--daily-dir", default=DEFAULT_DAILY_DIR)
        if name == "run":
            p.add_argument("--processes", type=int, default=3)
            p.add_argument("--max-events", type=int, default=0)
            p.add_argument("--include-unclean", action="store_true")
        if name == "summary":
            p.add_argument("--subsets", type=int, default=20)
            p.add_argument("--only-clean", action="store_true",
                           help="use only events flagged clean for the window in events.csv")
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
