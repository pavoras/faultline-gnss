"""Line B power study: synthetic pre-event slip injected at control times,
passed through the multi-earthquake stack (PLAN section 7, "Power first").

Subcommands
  plan     read the catalogue and the Global CMT solutions before the lock,
           decluster, attach mechanisms, build the station sets of each
           event's real window from metadata only (station table, catalogue,
           equipment steps), flag eligible and clean events per window; write
           events.csv and plan.json to --out. This fixes the event set before
           any station value is read.
  run      per eligible event and window: test controls (one year apart),
           noise windows, window measures with and without injection (base
           template and a perturbed source), per-event estimates; one .npz
           per event under --out/events/. Resumes (existing files are
           skipped).
  summary  rank-based stack (all eligible events, and the clean subset),
           null thresholds, power, detection limits, N_eff, the
           leave-one-control-out checks; summary.json, power.csv,
           events_<W>.csv, summary.txt.

No real earthquake window is evaluated: every window ends at a control time
(<= 2018-01-01) that is not a real pre-earthquake window at event level nor,
per station, at station level. Station data are read through
faultline.lock.load_station_prelock only; the catalogues through
faultline.lock.read_catalogue_prelock and read_gcmt_prelock only.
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
from faultline.lock import DEFAULT_DAILY_DIR, read_catalogue_prelock, read_gcmt_prelock  # noqa: E402
from faultline.sources import mw_from_moment  # noqa: E402

CAT_DIR = r"D:\Faultline\raw\catalogs\comcat"
CAT_NAME = "comcat_M5_19940101_20261212_retr20261212T011518Z"
DEFAULTS = {
    "catalogue": os.path.join(CAT_DIR, CAT_NAME + ".csv"),
    "meta": os.path.join(CAT_DIR, CAT_NAME + ".json"),
    "gcmt": r"D:\Faultline\raw\catalogs\gcmt\jan76_dec20.ndk",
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


def _f(x):
    return "%.6g" % x


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def cmd_plan(a):
    os.makedirs(a.out, exist_ok=True)
    s = settings_from(a)
    rows, cat, table, steps = load_inputs(a)
    gcmt = read_gcmt_prelock(a.gcmt)
    big = [e for e in cat if e.mag >= s.min_mag]
    dependent = lp.decluster_gk74(big)
    events = [e for e in big if e.depth_km <= s.max_depth_km]
    match = lp.match_gcmt(events, gcmt, s)
    out_rows = []
    for ev in events:
        g = match.get(ev.id)
        rec = {"id": ev.id, "mjd": "%.6f" % ev.mjd, "lat": ev.lat, "lon": ev.lon,
               "depth_km": ev.depth_km, "mag": ev.mag, "mag_type": ev.mag_type,
               "dependent": int(ev.id in dependent), "gcmt_id": g["id"] if g else ""}
        if g:
            base, other = lp.base_plane(g["plane1"], g["plane2"])
            mech = (base[0], base[1], base[2], lp.mechanism_class(base[2]))
            ev_t, mech_t, size_t = lp.mismatch_truth(ev, base, other, s, s.seed)
            rec.update({"strike": base[0], "dip": base[1], "rake": base[2], "mech_class": mech[3],
                        "strike2": other[0], "dip2": other[1], "rake2": other[2], "gcmt_mw": "%.2f" % g["mw"],
                        "mm_lat": "%.4f" % ev_t.lat, "mm_lon": "%.4f" % ev_t.lon,
                        "mm_depth_km": "%.1f" % ev_t.depth_km, "mm_strike": "%.1f" % mech_t[0],
                        "mm_dip": "%.1f" % mech_t[1], "mm_rake": "%.1f" % mech_t[2], "mm_size": size_t})
        else:
            mech = None
            rec.update({k: "" for k in ("strike", "dip", "rake", "mech_class", "strike2", "dip2", "rake2",
                                        "gcmt_mw", "mm_lat", "mm_lon", "mm_depth_km", "mm_strike", "mm_dip",
                                        "mm_rake", "mm_size")})
        screen = lp.Screen.near(ev, cat, s)
        for w in s.windows:
            nf, pf = lp.foreshock_stats(ev, w, screen, s)
            rec["fore_n_%d" % w] = nf
            rec["fore_phi_%d" % w] = _f(pf)
            if mech is None or rec["dependent"]:
                rec.update({"n_sig_all_%d" % w: "", "n_sig_%d" % w: 0, "n_ring_%d" % w: 0,
                            "mask_info_frac_%d" % w: "", "nominal_info_%d" % w: "",
                            "why_%d" % w: "no_gcmt" if mech is None else "dependent",
                            "eligible_%d" % w: 0, "clean_%d" % w: 0})
                continue
            sets, why = lp.event_station_sets(ev, mech, w, table, steps, screen, s)
            el = int(why is None)
            rec.update({"n_sig_all_%d" % w: sets["n_sig_all"], "n_sig_%d" % w: len(sets["sig_idx"]),
                        "n_ring_%d" % w: len(sets["ring_idx"]),
                        "mask_info_frac_%d" % w: _f(sets["mask_info_frac"]),
                        "nominal_info_%d" % w: _f(float(np.sum((sets["g"] / lp.SIGMA_NOMINAL_MM) ** 2))),
                        "why_%d" % w: why or "", "eligible_%d" % w: el, "clean_%d" % w: int(el and nf == 0)})
        out_rows.append(rec)
    with open(os.path.join(a.out, "events.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        wr.writeheader()
        wr.writerows(out_rows)
    meta = {"settings": s.to_json(), "catalogue": a.catalogue, "gcmt": a.gcmt,
            "catalogue_rows_before_lock": len(rows), "earthquakes_before_lock": len(cat),
            "gcmt_solutions_before_lock": len(gcmt), "events_m_min_all_depths": len(big),
            "dependent_gk74": len(dependent), "selected_events_depth": len(events),
            "gcmt_matched": sum(1 for e in events if e.id in match),
            "stations_with_prelock_data": len(table), "equipment_step_stations": len(steps)}
    counts = {}
    for w in s.windows:
        why = {}
        for r in out_rows:
            why[r["why_%d" % w] or "eligible"] = why.get(r["why_%d" % w] or "eligible", 0) + 1
        counts[w] = {"eligible": sum(int(r["eligible_%d" % w]) for r in out_rows),
                     "clean": sum(int(r["clean_%d" % w]) for r in out_rows), "reasons": why}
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
    ev_t = lp.Event(id=ev.id, mjd=ev.mjd, lat=float(rec["mm_lat"]), lon=float(rec["mm_lon"]),
                    depth_km=float(rec["mm_depth_km"]), mag=ev.mag, mag_type=ev.mag_type)
    rk = float(rec["mm_rake"])
    truth = (ev_t, (float(rec["mm_strike"]), float(rec["mm_dip"]), rk, lp.mechanism_class(rk)),
             float(rec["mm_size"]))
    return ev, mech, truth


def _job(item):
    rec, windows = item
    s, table, steps, cache, cat = _G["settings"], _G["table"], _G["steps"], _G["cache"], _G["cat"]
    ev, mech, truth = _event_from_rec(rec)
    path = os.path.join(_G["out"], "events", ev.id + ".npz")
    if os.path.exists(path):
        return ev.id, "exists", 0.0
    t0 = time.time()
    screen = lp.Screen.near(ev, cat, s)
    seed = int.from_bytes(ev.id.encode()[:8].ljust(8, b"\0"), "big") ^ s.seed
    rng = np.random.default_rng(seed)
    store, info = {}, {"id": ev.id, "mag": ev.mag, "day": ev.day, "windows": {}}
    for w in windows:
        diag = {}
        res = lp.run_event_window(ev, mech, w, table, steps, screen, cache, s, rng, diag, truth=truth)
        if res is None:
            info["windows"][str(w)] = {"failed": True, "diag": diag}
            continue
        for k, v in res.items():
            store["w%d_%s" % (w, k)] = v
        info["windows"][str(w)] = {"n_controls": int(len(res["control_days"])),
                                   "n_noise": int(len(res["noise_days"])),
                                   "info_total": res["info_total"], "info_eff": res["info_eff"],
                                   "mask_info_frac": res["mask_info_frac"],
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
        ws = [w for w in s.windows if int(r["eligible_%d" % w])]
        if ws:
            items.append((r, ws))
    rng = np.random.default_rng(s.seed)
    if a.max_events and len(items) > a.max_events:
        pick = np.sort(rng.choice(len(items), size=a.max_events, replace=False))
        items = [items[i] for i in pick]
    # largest jobs first (many stations), so the pool finishes evenly
    items.sort(key=lambda it: -max(int(it[0]["n_sig_%d" % w]) + int(it[0]["n_ring_%d" % w]) for w in it[1]))
    with open(os.path.join(a.out, "run_settings.json"), "w", encoding="utf-8") as f:
        json.dump({"settings": s.to_json(), "n_jobs": len(items), "max_events": a.max_events,
                   "daily_dir": a.daily_dir, "events": [it[0]["id"] for it in items]}, f, indent=1)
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

def _load_results(out, w, only):
    res = []
    for eid in sorted(only):
        fn = os.path.join(out, "events", eid + ".npz")
        if not os.path.exists(fn):
            continue
        z = np.load(fn, allow_pickle=False)
        key = "w%d_phi_hat" % w
        if key not in z.files:
            continue
        info = json.loads(str(z["info"]))
        wi = info["windows"][str(w)]
        res.append({"id": info["id"], "mag": info["mag"], "day": info["day"], "phi_hat": z[key],
                    "control_days": z["w%d_control_days" % w],
                    "info_eff": float(wi["info_eff"]), "max_template_mm": float(wi["max_template_mm"]),
                    "max_station_share": float(np.max(z["w%d_station_share" % w])),
                    "n_stations": int(len(z["w%d_stations" % w]))})
    return res


def _limits(levels, power, s, labels, prefix):
    out = {}
    for shape in s.shapes:
        for var in ("base", "mm"):
            cols = [j for j, lab in enumerate(labels) if lab[0] == shape and lab[2] == var]
            if not cols:
                continue
            for al in s.alphas:
                for tg in s.power_targets:
                    out["%s_%s_%s_a%g_p%g" % (prefix, var, shape, al, tg)] = \
                        lp.detection_limit(levels, power[al][cols], tg)
    return out


def _response(ph, labels, var, max_level=1e-2):
    """Mean response per unit phi of the variant's ramp columns at levels <= max_level
    (median over those levels)."""
    r = []
    for j, (shape, lev, v) in enumerate(labels):
        if v == var and shape == "ramp" and 0 < lev <= max_level:
            r.append(np.mean(ph[:, j] - ph[:, 0]) / lev)
    return float(np.median(r)) if r else float("nan")


def cmd_summary(a):
    rs = os.path.join(a.out, "run_settings.json")
    with open(rs, encoding="utf-8") as f:
        stored = json.load(f)["settings"]
    s = lp.PowerSettings(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in stored.items()})
    labels = lp.column_labels(s, mismatch=True)
    levels = np.array(s.phi_levels)
    with open(os.path.join(a.out, "events.csv"), encoding="utf-8") as f:
        recs = {r["id"]: r for r in csv.DictReader(f)}
    summary = {"settings": s.to_json(), "sets": {}}
    csv_rows, lines = [], []
    for set_name in ("all", "clean"):
        summary["sets"][set_name] = {}
        for w in s.windows:
            rng = np.random.default_rng(s.seed + 7 * w + (0 if set_name == "all" else 1))
            flag = "eligible_%d" % w if set_name == "all" else "clean_%d" % w
            ids = {i for i, r in recs.items() if int(r[flag])}
            res = _load_results(a.out, w, ids)
            ws = {"n_eligible": len(ids), "n_events": len(res), "n_lost_controls": len(ids) - len(res)}
            summary["sets"][set_name][str(w)] = ws
            if len(res) < 2:
                lines.append("%s W=%d: %d of %d eligible events with enough controls; no stack"
                             % (set_name, w, len(res), len(ids)))
                continue
            ph = [r["phi_hat"] for r in res]
            zm = [lp.loo_rank_z(p) for p in ph]
            info = np.array([r["info_eff"] for r in res])
            ws["K_median"] = float(np.median([p.shape[0] for p in ph]))
            for cap_name, cap in (("cap", s.s_max), ("nocap", 1.0)):
                sh = lp.stouffer_shares(info, cap)
                ws["n_eff_" + cap_name] = lp.n_eff(sh)
                ws["max_share_" + cap_name] = float(sh.max())
                pw = lp.rank_power(zm, sh, s, rng)
                ws["thresholds_" + cap_name] = {str(k): v for k, v in pw["thresholds"].items()}
                ws["loco_rank_" + cap_name] = {str(al): float(pw["power"][al][0]) for al in s.alphas}
                ws["limits_" + cap_name] = _limits(levels, pw["power"], s, labels, cap_name)
                for al in s.alphas:
                    for j, (shape, lev, var) in enumerate(labels[1:], 1):
                        csv_rows.append({"set": set_name, "window": w, "weights": cap_name, "variant": var,
                                         "shape": shape, "alpha": al, "phi": lev,
                                         "power": float(pw["power"][al][j]), "n_events": len(res),
                                         "n_eff": ws["n_eff_" + cap_name]})
                if cap_name == "cap":
                    shares_cap = sh
            # validity checks
            loco = lp.loco_rank(zm, shares_cap, s, rng)
            ws["loco_rank"] = {str(k): v for k, v in loco["rate"].items()}
            ws["loco_rank_attained"] = {str(k): v for k, v in loco["attained"].items()}
            # pass: no inflation beyond alpha * f, and no deficit below attained / f (the
            # attained level of the discrete null is <= alpha)
            ws["loco_rank_pass"] = bool(all(loco["attained"][al] / s.validity_factor <= v <= al * s.validity_factor
                                            for al, v in loco["rate"].items()))
            ws["loco_weighted_mean_t015"] = {str(k): v for k, v in
                                             lp.loco_weighted_mean(ph, s, rng, n_rep=a.loco_old_reps).items()}
            ws["nearest_control"] = lp.nearest_control_check(zm, [r["control_days"] for r in res],
                                                             [r["day"] for r in res], shares_cap, s, rng)
            # limits against the number of events (capped, base template)
            n_ev = len(res)
            by_n = {}
            for n in sorted(set([n for n in (5, 10, 20, 40, 80) if n < n_ev])):
                lims = {}
                for _ in range(a.subsets):
                    sub = rng.choice(n_ev, size=n, replace=False)
                    shs = lp.stouffer_shares(info[sub], s.s_max)
                    pw = lp.rank_power([zm[i] for i in sub], shs, s, rng, n_null=50000)
                    for k, v in _limits(levels, pw["power"], s, labels, "cap").items():
                        if "_base_ramp_" in k:
                            lims.setdefault(k, []).append(v)
                by_n[str(n)] = {k: {"median": float(np.nanmedian(v)) if np.any(np.isfinite(v)) else None,
                                    "n_not_reached": int(np.sum(~np.isfinite(v)))} for k, v in lims.items()}
            ws["by_n"] = by_n
            # per-event table
            resp_b = np.array([_response(p, labels, "base") for p in ph])
            resp_m = np.array([_response(p, labels, "mm") for p in ph])
            ratio = resp_m / resp_b
            ws["mismatch_response_ratio"] = {"median": float(np.nanmedian(ratio)),
                                             "p10": float(np.nanpercentile(ratio, 10)),
                                             "p90": float(np.nanpercentile(ratio, 90)),
                                             "share_weighted_mean": float(np.nansum(shares_cap * ratio))}
            lim50 = ws["limits_cap"].get("cap_base_ramp_a0.01_p0.5")
            order = np.argsort(-shares_cap)
            ev_rows = []
            for k in order:
                r = res[k]
                rec = recs[r["id"]]
                ev_rows.append({"id": r["id"], "mag": r["mag"], "share_cap": _f(shares_cap[k]),
                                "info_eff": _f(r["info_eff"]), "K": r["phi_hat"].shape[0],
                                "n_stations": r["n_stations"], "max_station_share": _f(r["max_station_share"]),
                                "mismatch_ratio": _f(ratio[k]), "fore_phi": rec["fore_phi_%d" % w],
                                "clean": rec["clean_%d" % w], "mech_class": rec["mech_class"],
                                "max_template_mm_per_unit_phi": _f(r["max_template_mm"]),
                                "max_station_mm_at_stack_phi50": _f(lim50 * r["max_template_mm"])
                                if lim50 is not None and np.isfinite(lim50) else ""})
            with open(os.path.join(a.out, "events_%s_%d.csv" % (set_name, w)), "w", newline="",
                      encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=list(ev_rows[0].keys()))
                wr.writeheader()
                wr.writerows(ev_rows)
            ws["top_events"] = [res[k]["id"] for k in order[:10]]
            mags = np.array([r["mag"] for r in res])
            fphi = np.array([float(recs[r["id"]]["fore_phi_%d" % w]) for r in res])
            ws["foreshock_phi"] = {"n_with_listed": int(np.sum(fphi > 0)),
                                   "n_above_1e-3": int(np.sum(fphi > 1e-3)),
                                   "n_above_1e-2": int(np.sum(fphi > 1e-2))}
            # dependence: pairs of used events within 400 km and 30 days
            lat = np.array([float(recs[r["id"]]["lat"]) for r in res])
            lon = np.array([float(recs[r["id"]]["lon"]) for r in res])
            t = np.array([float(recs[r["id"]]["mjd"]) for r in res])
            npair = 0
            for i in range(n_ev):
                d = lp.great_circle_km(lat[i], lon[i], lat[i + 1:], lon[i + 1:])
                npair += int(np.sum((d <= 400) & (np.abs(t[i + 1:] - t[i]) <= 30)))
            ws["pairs_400km_30d"] = npair
            if lim50 is not None and np.isfinite(lim50):
                mw_pre = mw_from_moment(lim50 * lp.moment_from_mw(mags))
                ws["preslip_mw_at_phi50_median"] = float(np.median(mw_pre))
                ws["mainshock_mw_median"] = float(np.median(mags))
            # text
            L = ws["limits_cap"]
            N = ws["limits_nocap"]
            lines.append("%s W=%d: %d events (of %d eligible; %d lost for too few controls or noise windows), "
                         "K median %.0f, N_eff %.1f capped / %.1f uncapped, max share %.2f / %.2f"
                         % (set_name, w, n_ev, len(ids), len(ids) - n_ev, ws["K_median"], ws["n_eff_cap"],
                            ws["n_eff_nocap"], ws["max_share_cap"], ws["max_share_nocap"]))

            def g(d, k):
                v = d.get(k)
                return "n/r" if v is None or not np.isfinite(v) else "%.3g" % v
            for al in s.alphas:
                lines.append("  a=%g  phi50/phi80 ramp: capped base %s/%s, capped mismatch %s/%s, "
                             "uncapped base %s/%s; exp capped base %s/%s"
                             % (al, g(L, "cap_base_ramp_a%g_p0.5" % al), g(L, "cap_base_ramp_a%g_p0.8" % al),
                                g(L, "cap_mm_ramp_a%g_p0.5" % al), g(L, "cap_mm_ramp_a%g_p0.8" % al),
                                g(N, "nocap_base_ramp_a%g_p0.5" % al), g(N, "nocap_base_ramp_a%g_p0.8" % al),
                                g(L, "cap_base_exp_a%g_p0.5" % al), g(L, "cap_base_exp_a%g_p0.8" % al)))
            lines.append("  LOCO false-alarm rate, rank stack: %s (%s); T015 weighted mean: %s"
                         % (", ".join("a=%s: %.4f (attained %.4f)" % (k, v, ws["loco_rank_attained"][k])
                                      for k, v in ws["loco_rank"].items()),
                            "pass" if ws["loco_rank_pass"] else "FAIL",
                            ", ".join("a=%s: %.4f" % (k, v) for k, v in ws["loco_weighted_mean_t015"].items())))
            nc = ws["nearest_control"]
            lines.append("  nearest-in-time control as tested window: mean z %.3f +- %.3f, Stouffer %.2f, p %.3f"
                         % (nc["mean_z"], nc["se_mean_z"], nc["stouffer"], nc["p_value"]))
            mr = ws["mismatch_response_ratio"]
            lines.append("  mismatch response ratio: median %.2f (p10 %.2f, p90 %.2f), share-weighted %.2f"
                         % (mr["median"], mr["p10"], mr["p90"], mr["share_weighted_mean"]))
            if "preslip_mw_at_phi50_median" in ws:
                lines.append("  at capped phi50 (a=0.01, ramp): preslip Mw median %.2f for mainshock Mw median %.2f"
                             % (ws["preslip_mw_at_phi50_median"], ws["mainshock_mw_median"]))
            lines.append("  foreshocks listed (M>=5, 100 km, in window): %d events; pairs within 400 km and 30 d: %d"
                         % (ws["foreshock_phi"]["n_with_listed"], ws["pairs_400km_30d"]))
            for n, d in by_n.items():
                lines.append("  N=%s capped phi50 (a=0.01, median over %d subsets): %s"
                             % (n, a.subsets, g({k: (v["median"] if v["median"] is not None else float("nan"))
                                                 for k, v in d.items()}, "cap_base_ramp_a0.01_p0.5")))
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    if csv_rows:
        with open(os.path.join(a.out, "power.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            wr.writeheader()
            wr.writerows(csv_rows)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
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
            p.add_argument("--processes", type=int, default=7)
            p.add_argument("--max-events", type=int, default=0)
        if name == "summary":
            p.add_argument("--subsets", type=int, default=20)
            p.add_argument("--loco-old-reps", type=int, default=1000)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
