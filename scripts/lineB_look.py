"""Line B: the single pre-registered look at the real pre-event windows of the
exploration-set earthquakes, and the upper bound on pre-event slip it gives
(pre-registration `prereg/B1_bound.md`).

Subcommands
  inputs   write `prereg/B1_bound_inputs.json`: the code commit (HEAD, with
           src/ and scripts/ clean), sha256 of every file of the T016 run
           that the look uses and of the catalogue, its metadata, the
           station table and the step file, a digest of the pre-lock series
           of every station the look can load, and the settings of the look.
           This file is part of the pre-registration.
  preview  everything that needs no real window: event sets after the rules
           of the pre-registration, design shares, N_eff, null thresholds of
           the look's statistic, expected bounds, detection limits,
           translation shares, pair conflicts, the stations' validity at the
           T016 control windows (reads control-window station data only),
           and optionally (--replay) a bit-for-bit replay of the T016
           per-control estimates. Never reads a real pre-event window.
  rehearse the look's stack, bound and print path with a T016 control in
           place of each real window (no real window is read).
  look     the look itself, once. Every invocation is appended to an
           append-only run log (RUN_LOG). Refuses to run unless the
           pre-registration files are committed in ancestors of HEAD, the
           working tree is clean, src/ and scripts/ equal the registered code
           commit, HEAD is on a remote-tracking branch, all paths are the
           defaults, every registered file and setting matches, the run log
           holds no result and the output folder does not exist. Station
           series are checked against their registered digests as they
           load. Then evaluates the real windows, applies the acceptance
           rule, and prints and stores everything listed in the
           pre-registration; output files are never overwritten.

Locks: station data through faultline.lock.load_station_prelock only, the
catalogue through faultline.lock.read_catalogue_prelock only; every window
ends before 2019-01-01 and every event is from before 2019-01-01.
"""
import argparse
import csv
import dataclasses
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from faultline import DEFAULT_DERIVED_ROOT, DEFAULT_RAW_ROOT  # noqa: E402
from faultline import lineb_look as lk  # noqa: E402
from faultline import lineb_power as lp  # noqa: E402
from faultline.lock import DEFAULT_DAILY_DIR, LOCK_MJD, read_catalogue_prelock  # noqa: E402
from faultline.sources import moment_from_mw, mw_from_moment  # noqa: E402

PREREG_MD = "prereg/B1_bound.md"
PREREG_INPUTS = "prereg/B1_bound_inputs.json"
CAT_DIR = r"D:\Faultline\raw\catalogs\comcat"
CAT_NAME = "comcat_M5_19940101_20261212_retr20261212T011518Z"
DEFAULTS = {
    "t016": r"D:\Faultline\runs\T016_lineB_power",
    "catalogue": os.path.join(CAT_DIR, CAT_NAME + ".csv"),
    "meta": os.path.join(CAT_DIR, CAT_NAME + ".json"),
    "quality": os.path.join(DEFAULT_DERIVED_ROOT, "station_quality.csv"),
    "steps": os.path.join(DEFAULT_RAW_ROOT, "meta", "steps.txt"),
}
SET_NAMES = ("clean", "all")
AUX_KEYS = ("catalogue", "meta", "quality", "steps")
# append-only record of every invocation of `look` (outside the output folder)
RUN_LOG = r"D:\Faultline\runs\B1_lineB_bound.runlog.jsonl"
LOOK_OUT = r"D:\Faultline\runs\B1_lineB_bound"  # the registered output folder of the look


def _f(x):
    return "n/r" if x is None or not np.isfinite(x) else "%.3g" % x


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def power_settings(t016):
    with open(os.path.join(t016, "run_settings.json"), encoding="utf-8") as f:
        stored = json.load(f)["settings"]
    return lp.PowerSettings(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in stored.items()})


def read_events(t016):
    with open(os.path.join(t016, "events.csv"), encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def event_of(rec):
    ev = lp.Event(id=rec["id"], mjd=float(rec["mjd"]), lat=float(rec["lat"]), lon=float(rec["lon"]),
                  depth_km=float(rec["depth_km"]), mag=float(rec["mag"]), mag_type=rec["mag_type"])
    if ev.mjd >= LOCK_MJD:
        raise RuntimeError("event at or after the lock")
    return ev


def used_files(t016, recs, look):
    """Relative names of the T016 files the look reads: events, settings and
    the per-event files of every event in a set of the look."""
    ids = set()
    for w in look.windows:
        for r in recs.values():
            if int(r["eligible_%d" % w]) and os.path.exists(os.path.join(t016, "events", r["id"] + ".npz")):
                ids.add(r["id"])
    return ["events.csv", "run_settings.json", "plan.json"] + ["events/%s.npz" % i for i in sorted(ids)]


def look_stations(sets, table):
    """Names of every station the look can load: the signal stations and the
    real-window ring candidates of every event of every set (metadata only)."""
    names = set()
    for items in sets.values():
        for d in items:
            names.update(table.names[d["sig_idx"]])
            names.update(table.names[d["ring_candidates"]])
    return sorted(str(n) for n in names)


def station_digests(names, daily_dir):
    """Digest of each station's pre-lock series as the look's cache holds it
    (days and positions after the bad-sigma screen), through the lock loader."""
    cache = lp.StationCache(daily_dir=daily_dir, max_items=1)
    out = {}
    for n in names:
        v = cache.get(n)
        out[n] = "missing" if v is None else lk.digest_arrays(v[0], v[1])
    return out


def cmd_inputs(a):
    """Write the inputs file. Refuses unless src/ and scripts/ are clean at
    HEAD, which is recorded as the code commit the look is bound to."""
    head, clean = lk.code_state(REPO)
    if not clean:
        raise lk.GateError("src/ or scripts/ differ from HEAD; commit the code first")
    look, s, labels, recs, cat, table, steps, cache = setup(a)
    files = {rel: lk.sha256_file(os.path.join(a.t016, rel)) for rel in used_files(a.t016, recs, look)}
    aux = {k: {"path": getattr(a, k), "sha256": lk.sha256_file(getattr(a, k))} for k in AUX_KEYS}
    sets, _ = build_sets(a, s, look, recs, table, cat)
    names = look_stations(sets, table)
    t0 = time.time()
    digests = station_digests(names, a.daily_dir)
    out = {"code_commit": head, "t016_dir": a.t016, "files": files, "auxiliary": aux,
           "daily_dir": a.daily_dir, "station_digest": "sha256 of dtype, shape and bytes of the pre-lock "
           "(mjd, east/north/up mm) arrays after the bad-sigma screen, as loaded by StationCache",
           "stations": digests, "look_settings": look.to_json(), "power_settings": s.to_json()}
    path = os.path.join(REPO, PREREG_INPUTS)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print("wrote %s (code %s; %d T016 files, %d auxiliary files, %d stations in %.0f s, %d missing)"
          % (path, head[:7], len(files), len(aux), len(digests), time.time() - t0,
             sum(v == "missing" for v in digests.values())))


def read_inputs():
    with open(os.path.join(REPO, PREREG_INPUTS), encoding="utf-8") as f:
        return json.load(f)


def verify_inputs(a, look, s, reg):
    """Refuse unless the paths are the defaults and the registered ones, and
    every registered file and setting matches."""
    for k in ("t016",) + AUX_KEYS:
        if getattr(a, k) != DEFAULTS[k]:
            raise lk.GateError("--%s differs from the default path" % k)
    if a.daily_dir != DEFAULT_DAILY_DIR or a.daily_dir != reg["daily_dir"]:
        raise lk.GateError("--daily-dir differs from the default or registered path")
    if a.t016 != reg["t016_dir"]:
        raise lk.GateError("T016 folder differs from the registered one")
    bad = [rel for rel, h in reg["files"].items() if lk.sha256_file(os.path.join(a.t016, rel)) != h]
    if bad:
        raise lk.GateError("T016 files differ from the registered sha256: %s" % bad[:5])
    if set(reg["auxiliary"]) != set(AUX_KEYS):
        raise lk.GateError("registered auxiliary files incomplete")
    for k in AUX_KEYS:
        r = reg["auxiliary"][k]
        if r["path"] != getattr(a, k) or lk.sha256_file(r["path"]) != r["sha256"]:
            raise lk.GateError("auxiliary file %s differs from its registered path or sha256" % k)
    if reg["look_settings"] != look.to_json():
        raise lk.GateError("look settings differ from the registered ones")
    if reg["power_settings"] != s.to_json():
        raise lk.GateError("T016 settings differ from the registered ones")
    return reg


# ---------------------------------------------------------------------------
# Event sets
# ---------------------------------------------------------------------------

def load_event_window(t016, rec, w, table):
    fn = os.path.join(t016, "events", rec["id"] + ".npz")
    if not os.path.exists(fn):
        return None
    z = np.load(fn, allow_pickle=False)
    key = "w%d_" % w
    if key + "phi_hat" not in z.files:
        return None
    names = [str(x) for x in z[key + "stations"]]
    pos = {n: i for i, n in enumerate(table.names)}
    return {"id": rec["id"], "ev": event_of(rec), "rec": rec,
            "phi_hat": np.array(z[key + "phi_hat"]), "control_days": np.array(z[key + "control_days"]),
            "sig_idx": np.array([pos[n] for n in names], int), "stations": names,
            "g": np.array(z[key + "template_mm"]), "sigma": np.array(z[key + "sigma_mm"]),
            "a": np.array(z[key + "station_factor"]), "info_eff": float(z[key + "info_eff"]),
            "n_signal_valid": np.array(z[key + "n_signal_valid"])}


def build_sets(a, s, look, recs, table, cat):
    """Per (set, window): the events of the look after the volcanic rule
    (primary set only) and the pair rule, with their T016 data. Metadata and
    control-time quantities only."""
    sets, notes = {}, {}
    for set_name in SET_NAMES:
        for w in look.windows:
            flag = ("clean_%d" if set_name == "clean" else "eligible_%d") % w
            items, dropped = [], {}
            for rid in sorted(recs):
                if not int(recs[rid][flag]):
                    continue
                d = load_event_window(a.t016, recs[rid], w, table)
                if d is None:
                    continue
                d["volcanic"] = rid in look.volcanic_ids
                if set_name == look.primary_set and d["volcanic"]:
                    dropped[rid] = "volcanic"
                    continue
                ev = d["ev"]
                d["t_end"] = lk.real_end_day(ev, look.early_utc_hours)
                span = w + s.ref_span(w)
                d["span"] = (d["t_end"] - span, d["t_end"])
                d["screen"] = lp.Screen.near(ev, cat, s)
                ring = lk.ring_for_real(ev, d["t_end"], w, table, d["screen"], s)
                d["ring_candidates"] = ring
                items.append(d)
            if items:
                sh = lp.stouffer_shares(np.array([d["info_eff"] for d in items]), s.s_max)
                pairs, drop = lk.pair_conflicts([
                    {"id": d["id"], "span": d["span"], "share": float(q), "mjd": d["ev"].mjd,
                     "stations": set(table.names[d["sig_idx"]]) | set(table.names[d["ring_candidates"]])}
                    for d, q in zip(items, sh)])
                for rid in drop:
                    dropped[rid] = "pair"
                items = [d for d in items if d["id"] not in drop]
            else:
                pairs = []
            sets[(set_name, w)] = items
            notes[(set_name, w)] = {"dropped": dropped, "pairs": pairs,
                                    "control_overlaps": control_overlaps(items, w, s)}
    return sets, notes


def control_overlaps(items, w, s):
    """Pairs of events of one set whose signal stations overlap, with the
    number of control-window pairs whose spans overlap in time (a source of
    dependence between the events' null scores). Metadata only."""
    span = w + s.ref_span(w)
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            shared = set(items[i]["stations"]) & set(items[j]["stations"])
            if not shared:
                continue
            ti = items[i]["control_days"][:, None]
            tj = items[j]["control_days"][None, :]
            n = int(np.sum(np.abs(ti - tj) < span))
            out.append({"pair": (items[i]["id"], items[j]["id"]), "shared_stations": len(shared),
                        "overlapping_control_pairs": n,
                        "control_pairs": int(ti.size * tj.size)})
    return out


def shares_of(items, s):
    return lp.stouffer_shares(np.array([d["info_eff"] for d in items]), s.s_max)


# ---------------------------------------------------------------------------
# Shared computations (no real window)
# ---------------------------------------------------------------------------

def control_fractions(items, w, table, steps, cache, s):
    """Per event: validity of signal stations at each T016 control, the
    information fraction per control, and the check of the valid counts
    against the stored T016 counts."""
    for d in items:
        val = lk.control_validity(d["ev"], w, d["control_days"], d["sig_idx"], table, steps, d["screen"],
                                  cache, s)
        info = lk.station_information(d["g"], d["sigma"])
        d["f_controls"] = np.array([lk.information_fraction(v, info, d["a"]) for v in val])
        d["valid_count_match"] = bool(np.array_equal(val.sum(axis=1), d["n_signal_valid"]))
        d["translation_share"] = lk.translation_share(d["g"], d["sigma"], d["a"])


def design_block(items, w, s, look, labels, rng):
    """Null, thresholds, expected bounds and detection limits of one set and
    window from control-time quantities only."""
    sh = shares_of(items, s)
    ks = [d["phi_hat"].shape[0] for d in items]
    zm = [lp.loo_rank_z(d["phi_hat"]) for d in items]
    null = lk.stack_null(ks, sh, look.n_null, rng)
    med = float(np.median(null))
    out = {"n_events": len(items), "ids": [d["id"] for d in items], "K": ks,
           "shares": [float(x) for x in sh], "n_eff": lp.n_eff(sh), "null_median": med,
           "threshold_upper_window": float(np.quantile(null, 1 - look.alpha_window)),
           "threshold_lower_window": float(np.quantile(null, look.alpha_window)),
           "threshold_upper_family_alpha": float(np.quantile(null, 1 - look.alpha_family)),
           "expected_bounds": {}}
    for al_name, al in (("a%g" % look.alpha_bound, look.alpha_bound),
                        ("a%g_simultaneous" % look.alpha_bound, look.alpha_window)):
        for var, shape in (("base", "ramp"), ("mm", "ramp"), ("base", "exp")):
            b = lk.bound_summary(zm, sh, labels, med, med, al, look.n_draws, rng, var, shape)
            out["expected_bounds"]["%s_%s_%s" % (al_name, var, shape)] = b["expected"]
    s2 = dataclasses.replace(s, alphas=(look.alpha_window,), n_null=200000, n_draws=look.n_draws)
    pw = lp.rank_power(zm, sh, s2, rng)
    lim = {}
    for var, shape in (("base", "ramp"), ("mm", "ramp")):
        cols, levels = lk.columns_for(labels, var, shape)
        for tg in (0.5, 0.8):
            lim["%s_%s_p%g" % (var, shape, tg)] = lp.detection_limit(levels, pw["power"][look.alpha_window][cols], tg)
    out["detection_limits_single_drop_alpha_window"] = lim
    return out, zm, sh, null


def event_rows(items):
    rows = []
    for d in items:
        rows.append({"id": d["id"], "mag": d["ev"].mag, "origin_mjd": round(d["ev"].mjd, 5),
                     "t_end": d["t_end"], "K": int(d["phi_hat"].shape[0]),
                     "n_stations": len(d["stations"]), "info_eff": d["info_eff"],
                     "volcanic": d["volcanic"], "clean": d["rec"].get("clean_%d" % d["w"], ""),
                     "fore_n": d["rec"].get("fore_n_%d" % d["w"], ""),
                     "translation_share": d.get("translation_share"),
                     "f_controls_median": float(np.median(d["f_controls"])) if "f_controls" in d else None,
                     "f_controls_min": float(np.min(d["f_controls"])) if "f_controls" in d else None,
                     "f_controls_q25": float(np.quantile(d["f_controls"], 0.25)) if "f_controls" in d else None,
                     "info_frac_threshold": float(np.quantile(d["f_controls"], lk.LookSettings.info_quantile)
                                                  - lk.LookSettings.info_tolerance)
                     if "f_controls" in d else None,
                     "valid_count_match": d.get("valid_count_match"),
                     "n_ring_candidates_real": int(len(d["ring_candidates"]))})
    return rows


def setup(a):
    look = lk.LookSettings()
    s = power_settings(a.t016)
    labels = lp.column_labels(s, mismatch=True)
    recs = read_events(a.t016)
    cat = lp.events_from_rows(read_catalogue_prelock(a.catalogue, a.meta))
    table = lp.read_station_table(a.quality)
    steps = lp.read_equipment_steps_prelock(a.steps)
    cache = lp.StationCache(daily_dir=a.daily_dir)
    return look, s, labels, recs, cat, table, steps, cache


# ---------------------------------------------------------------------------
# preview
# ---------------------------------------------------------------------------

def replay_t016(a, s, recs, table, steps, cache, cat, ids):
    """Recompute the T016 per-control estimates of the given events with the
    T016 code and seeds and compare with the stored ones."""
    out = {}
    for rid in ids:
        rec = recs[rid]
        ev = event_of(rec)
        mech = (float(rec["strike"]), float(rec["dip"]), float(rec["rake"]), rec["mech_class"])
        ev_t = lp.Event(id=ev.id, mjd=ev.mjd, lat=float(rec["mm_lat"]), lon=float(rec["mm_lon"]),
                        depth_km=float(rec["mm_depth_km"]), mag=ev.mag, mag_type=ev.mag_type)
        rk = float(rec["mm_rake"])
        truth = (ev_t, (float(rec["mm_strike"]), float(rec["mm_dip"]), rk, lp.mechanism_class(rk)),
                 float(rec["mm_size"]))
        screen = lp.Screen.near(ev, cat, s)
        seed = int.from_bytes(ev.id.encode()[:8].ljust(8, b"\0"), "big") ^ s.seed
        rng = np.random.default_rng(seed)
        z = np.load(os.path.join(a.t016, "events", rid + ".npz"), allow_pickle=False)
        res_ev = {}
        for w in [w for w in s.windows if int(rec["eligible_%d" % w])]:
            if w > max(lk.LookSettings().windows):
                break
            res = lp.run_event_window(ev, mech, w, table, steps, screen, cache, s, rng, {}, truth=truth)
            key = "w%d_phi_hat" % w
            if res is None:
                res_ev[str(w)] = key not in z.files
            else:
                res_ev[str(w)] = bool(key in z.files and np.array_equal(res["phi_hat"], z[key])
                                      and np.array_equal(res["control_days"], z["w%d_control_days" % w]))
        out[rid] = res_ev
    return out


def cmd_preview(a):
    look, s, labels, recs, cat, table, steps, cache = setup(a)
    sets, notes = build_sets(a, s, look, recs, table, cat)
    rng = np.random.default_rng(look.seed)
    summary = {"look_settings": look.to_json(), "sets": {}}
    lines = []
    for (set_name, w), items in sets.items():
        for d in items:
            d["w"] = w
        control_fractions(items, w, table, steps, cache, s)
        key = "%s_%d" % (set_name, w)
        blk = {"notes": notes[(set_name, w)], "events": event_rows(items)}
        if len(items) >= 2:
            dsg, _, _, _ = design_block(items, w, s, look, labels, rng)
            blk["design"] = dsg
            e = dsg["expected_bounds"]
            lines.append("%s W=%d: %d events, K %s, N_eff %.1f; dropped %s; pairs %s"
                         % (set_name, w, len(items), dsg["K"], dsg["n_eff"], notes[(set_name, w)]["dropped"],
                            notes[(set_name, w)]["pairs"]))
            lines.append("  signal-station sharing with overlapping control spans: %s"
                         % notes[(set_name, w)]["control_overlaps"])
            lines.append("  null median %.3f; window thresholds lower %.3f upper %.3f (alpha %.4g each)"
                         % (dsg["null_median"], dsg["threshold_lower_window"], dsg["threshold_upper_window"],
                            look.alpha_window))
            lines.append("  expected bound (a=%g): base ramp %s, mismatch ramp %s, base exp %s; simultaneous "
                         "(a=%.4g): base ramp %s"
                         % (look.alpha_bound, _f(e["a%g_base_ramp" % look.alpha_bound]),
                            _f(e["a%g_mm_ramp" % look.alpha_bound]), _f(e["a%g_base_exp" % look.alpha_bound]),
                            look.alpha_window, _f(e["a%g_simultaneous_base_ramp" % look.alpha_bound])))
            dl = dsg["detection_limits_single_drop_alpha_window"]
            lines.append("  detection phi50/phi80 at alpha %.4g (single-drop statistic): base %s/%s, "
                         "mismatch %s/%s" % (look.alpha_window, _f(dl["base_ramp_p0.5"]), _f(dl["base_ramp_p0.8"]),
                                            _f(dl["mm_ramp_p0.5"]), _f(dl["mm_ramp_p0.8"])))
        else:
            lines.append("%s W=%d: %d events; no stack" % (set_name, w, len(items)))
        for r in blk["events"]:
            lines.append("  %-12s M%.2f K=%d st=%d info=%.3g trans=%.2f f_c med/q25/min %.2f/%.2f/%.2f "
                         "accept>=%.2f count_match=%s ring_cand=%d volcanic=%s"
                         % (r["id"], r["mag"], r["K"], r["n_stations"], r["info_eff"], r["translation_share"],
                            r["f_controls_median"], r["f_controls_q25"], r["f_controls_min"],
                            r["info_frac_threshold"], r["valid_count_match"],
                            r["n_ring_candidates_real"], r["volcanic"]))
        summary["sets"][key] = blk
    if a.replay:
        ids = sorted({d["id"] for items in sets.values() for d in items})
        summary["replay"] = replay_t016(a, s, recs, table, steps, cache, cat, ids)
        lines.append("replay of T016 per-control estimates (True = identical): %s" % summary["replay"])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "preview.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=_json_default)
    with open(os.path.join(a.out, "preview.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


# ---------------------------------------------------------------------------
# look
# ---------------------------------------------------------------------------

def stack_report(events, xs, phis, s, look, labels, rng, primary):
    """Statistic, p-values, verdict, bounds, bootstrap interval and
    leave-one-event-out influence of one stack. events: the per-event dicts
    (id, info_eff, ev); xs: the tested window's estimate per event; phis:
    the per-event control estimates (K, ncol) of T016. Returns (dict, lines)."""
    sh = shares_of(events, s)
    w_st = lk.stouffer_weights(sh)
    ks = [ph.shape[0] for ph in phis]
    zm = [lp.loo_rank_z(ph) for ph in phis]
    zbar = np.array([lk.drop_average_score(x, ph[:, 0]) for x, ph in zip(xs, phis)])
    z_obs = float(np.sum(w_st * zbar))
    null = lk.stack_null(ks, sh, look.n_null, rng)
    med = float(np.median(null))
    p_up, p_lo = lk.p_values(z_obs, null)
    thr_up = float(np.quantile(null, 1 - look.alpha_window))
    thr_lo = float(np.quantile(null, look.alpha_window))
    if p_up <= look.alpha_window:
        verdict = "SIGNAL (above the band): no claim; artefact checks of the pre-registration follow"
    elif p_lo <= look.alpha_window:
        verdict = "NEGATIVE EXCURSION (below the band): no preslip reading; artefact checks follow"
    else:
        verdict = "inside the null band"
    stat = {"ids": [d["id"] for d in events], "K": ks, "shares": sh.tolist(), "n_eff": lp.n_eff(sh),
            "zbar": zbar.tolist(), "Z": z_obs, "p_upper": p_up, "p_lower": p_lo,
            "threshold_upper": thr_up, "threshold_lower": thr_lo, "null_median": med,
            "verdict": verdict if primary else "descriptive (not tested): " + verdict}
    bounds = {}
    for al_name, al in (("a%g" % look.alpha_bound, look.alpha_bound),
                        ("a%g_simultaneous" % look.alpha_bound, look.alpha_window)):
        for var, shape in (("base", "ramp"), ("mm", "ramp"), ("base", "exp")):
            bounds["%s_%s_%s" % (al_name, var, shape)] = lk.bound_summary(zm, sh, labels, z_obs, med, al,
                                                                          look.n_draws, rng, var, shape)
    bo, br = lk.bootstrap_bound(phis, xs, sh, labels, med, look.alpha_bound, look.n_boot, look.n_draws_boot, rng)
    qlo, qhi = look.boot_quantiles
    stat["bounds"] = bounds
    stat["bootstrap"] = {"observed": [float(np.nanquantile(bo, qlo)), float(np.nanquantile(bo, qhi))]
                         if np.any(np.isfinite(bo)) else None,
                         "reported": [float(np.nanquantile(br, qlo)), float(np.nanquantile(br, qhi))]
                         if np.any(np.isfinite(br)) else None,
                         "n_not_reached": int(np.sum(~np.isfinite(br)))}
    main_b = bounds["a%g_base_ramp" % look.alpha_bound]
    mags = np.array([d["ev"].mag for d in events])
    if np.isfinite(main_b["reported"]):
        stat["preslip_mw_at_bound_median"] = float(np.median(mw_from_moment(main_b["reported"]
                                                                             * moment_from_mw(mags))))
    loo = {}
    for k in range(len(events)):
        rest = [j for j in range(len(events)) if j != k]
        if len(rest) < 2:
            break
        sh_r = lp.stouffer_shares(np.array([events[j]["info_eff"] for j in rest]), s.s_max)
        z_r = float(np.sum(lk.stouffer_weights(sh_r) * zbar[rest]))
        nl = lk.stack_null([ks[j] for j in rest], sh_r, 200000, rng)
        loo[events[k]["id"]] = {"Z": z_r, "p_upper": lk.p_values(z_r, nl)[0]}
    stat["leave_one_event_out"] = loo
    lines = ["  K %s, N_eff %.1f, Z = %.3f, p upper %.4g, p lower %.4g; band [%.3f, %.3f] at %.4g each side"
             % (ks, stat["n_eff"], z_obs, p_up, p_lo, thr_lo, thr_up, look.alpha_window),
             "  verdict: %s" % stat["verdict"]]
    for nm, b in bounds.items():
        lines.append("  bound %-28s observed %s, expected %s, reported %s"
                     % (nm, _f(b["observed"]), _f(b["expected"]), _f(b["reported"])))
    bs = stat["bootstrap"]
    lines.append("  bootstrap over controls (%d): reported bound %s-%s quantiles %s; not reached %d"
                 % (look.n_boot, qlo, qhi, bs["reported"], bs["n_not_reached"]))
    if "preslip_mw_at_bound_median" in stat:
        lines.append("  preslip Mw at the reported bound: median %.2f (mainshock Mw median %.2f)"
                     % (stat["preslip_mw_at_bound_median"], float(np.median(mags))))
    lines.append("  leave one event out: %s" % ", ".join("%s Z %.2f p %.3g" % (k, v["Z"], v["p_upper"])
                                                       for k, v in loo.items()))
    return stat, lines


def cmd_rehearse(a):
    """The look's stack, bound and print path with a T016 control standing in
    for each event's real window (that control removed from the reference
    set). Uses no real window; checks the code path and shows the spread of
    the bound under the null."""
    look, s, labels, recs, cat, table, steps, cache = setup(a)
    sets, _ = build_sets(a, s, look, recs, table, cat)
    rng = np.random.default_rng(look.seed + 1)
    lines, out = [], {}
    for (set_name, w), items in sets.items():
        if set_name != look.primary_set or len(items) < 2:
            continue
        for rep in range(a.n_rep):
            xs, phis = [], []
            for d in items:
                c0 = int(rng.integers(0, d["phi_hat"].shape[0]))
                xs.append(float(d["phi_hat"][c0, 0]))
                phis.append(np.delete(d["phi_hat"], c0, axis=0))
            stat, st_lines = stack_report(items, xs, phis, s, look, labels, rng, True)
            out["%s_%d_rep%d" % (set_name, w, rep)] = stat
            lines.append("%s W=%d rehearsal %d (a control as the tested window):" % (set_name, w, rep))
            lines.extend(st_lines)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "rehearsal.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=_json_default)
    with open(os.path.join(a.out, "rehearsal.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_look(a):
    """The look, once. Every invocation is appended to RUN_LOG first; the
    gate, the input checks and the single-run guarantee follow; a closing
    line records the refusal, the error or the result."""
    run_log = lk.RunLog(RUN_LOG)
    _, head, _ = lk._git(REPO, "rev-parse", "HEAD")
    run_log.append("invoked", head=head, argv=sys.argv[1:], out=a.out)
    try:
        info = _look(a, run_log)
    except lk.GateError as e:
        run_log.append("refused", head=head, error=str(e), empty_output_removed=lk.release_output(run_log))
        raise
    except BaseException as e:
        run_log.append("error", head=head, error="%s: %s" % (type(e).__name__, e),
                       empty_output_removed=lk.release_output(run_log))
        raise
    run_log.append("result", **info)


def _look(a, run_log):
    if not os.path.exists(os.path.join(REPO, PREREG_INPUTS)):
        raise lk.GateError("%s does not exist" % PREREG_INPUTS)
    reg = read_inputs()
    if "code_commit" not in reg:
        raise lk.GateError("the inputs file names no code commit")
    token = lk.git_gate(REPO, [PREREG_MD, PREREG_INPUTS], code_commit=reg["code_commit"], require_remote=True)
    look, s, labels, recs, cat, table, steps, cache = setup(a)
    verify_inputs(a, look, s, reg)
    cache = lk.CheckedCache(cache, reg["stations"])
    if os.path.normcase(os.path.normpath(a.out)) != os.path.normcase(LOOK_OUT):
        raise lk.GateError("--out differs from the registered output folder %s" % LOOK_OUT)
    lk.claim_output(a.out, run_log)
    t0 = time.time()
    sets, notes = build_sets(a, s, look, recs, table, cat)
    rng = np.random.default_rng(look.seed)
    summary = {"gate": token.as_dict(), "code_commit": reg["code_commit"], "look_settings": look.to_json(),
               "t016_dir": a.t016, "registered_files": len(reg["files"]),
               "registered_stations": len(reg["stations"]), "sets": {}}
    lines = ["gate: HEAD %s; code as registered (%s); %s" % (token.head, reg["code_commit"], token.prereg_commits),
             "inputs: %d T016 files and %d auxiliary files match their registered sha256; station series are "
             "checked against %d registered digests as they load" % (len(reg["files"]), len(reg["auxiliary"]),
                                                                      len(reg["stations"]))]
    run_log.append("gate_passed", gate=token.as_dict(), code_commit=reg["code_commit"], out=a.out)
    for (set_name, w), items in sets.items():
        primary = set_name == look.primary_set
        key = "%s_%d" % (set_name, w)
        for d in items:
            d["w"] = w
        control_fractions(items, w, table, steps, cache, s)
        # real windows: acceptance from coverage counts, then estimates
        accepted, rejected = [], {}
        for d in items:
            ring_rng = np.random.default_rng([look.seed, w, int.from_bytes(d["id"].encode()[:8], "big")])
            res = lk.real_window_estimate(token, d["ev"], w, d["t_end"], d["sig_idx"], d["g"], d["sigma"], d["a"],
                                          table, steps, d["screen"], cache, s, ring_rng)
            d["real"] = res
            ok, why = lk.accept_real_window(res, d["f_controls"], s, look)
            if ok:
                accepted.append(d)
            else:
                rejected[d["id"]] = why
        blk = {"primary": primary, "notes": notes[(set_name, w)], "rejected_real_window": rejected}
        rows = event_rows(items)
        for r, d in zip(rows, items):
            res = d["real"]
            ph = d["phi_hat"][:, 0]
            r.update({"real_nominal_frac": res["nominal_frac"], "real_info_frac": res["info_frac"],
                      "real_n_valid": res["n_valid"], "real_n_ring": res["n_ring"],
                      "real_ring_gap_deg": res["ring_gap_deg"], "accepted": d["id"] not in rejected,
                      "phi_hat_real": res["phi_hat"],
                      "n_controls_below": int(np.sum(ph < res["phi_hat"])) if np.isfinite(res["phi_hat"]) else None,
                      "robust_z_vs_controls": float((res["phi_hat"] - np.median(ph)) / max(lp.robust_sd(ph), 1e-300))
                      if np.isfinite(res["phi_hat"]) else None})
        blk["events"] = rows
        lines.append("%s W=%d (%s): %d events, %d accepted; dropped before %s; real-window rejections %s"
                     % (set_name, w, "primary" if primary else "descriptive", len(items), len(accepted),
                        notes[(set_name, w)]["dropped"], rejected))
        lines.append("  signal-station sharing with overlapping control spans: %s"
                     % notes[(set_name, w)]["control_overlaps"])
        if len(accepted) < 2:
            lines.append("  fewer than 2 accepted events: no stack")
            summary["sets"][key] = blk
            continue
        stat, st_lines = stack_report(accepted, [d["real"]["phi_hat"] for d in accepted],
                                      [d["phi_hat"] for d in accepted], s, look, labels, rng, primary)
        blk["stack"] = stat
        summary["sets"][key] = blk
        lines.extend(st_lines)
        for r in rows:
            lines.append("  %-12s M%.2f t_end %d K=%d accepted=%s nominal %.2f info %.2f (accept >= %.2f) "
                         "ring %d gap %.0f trans %.2f phi_real %s below %s/%d z_rob %s"
                         % (r["id"], r["mag"], r["t_end"], r["K"], r["accepted"], r["real_nominal_frac"],
                            r["real_info_frac"], r["info_frac_threshold"], r["real_n_ring"], r["real_ring_gap_deg"],
                            r["translation_share"], _f(r["phi_hat_real"]), r["n_controls_below"], r["K"],
                            _f(r["robust_z_vs_controls"])))
    lines.append("stations loaded and matched to their registered digest: %d" % len(cache.seen))
    lines.append("run time %.0f s" % (time.time() - t0))
    summary["stations_checked"] = len(cache.seen)
    lk.write_new(os.path.join(a.out, "look.json"), json.dumps(summary, indent=1, default=_json_default) + "\n")
    lk.write_new(os.path.join(a.out, "look.txt"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return {"head": token.head, "out": a.out,
            "look_json_sha256": lk.sha256_file(os.path.join(a.out, "look.json")),
            "look_txt_sha256": lk.sha256_file(os.path.join(a.out, "look.txt"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("inputs", cmd_inputs), ("preview", cmd_preview), ("rehearse", cmd_rehearse),
                     ("look", cmd_look)):
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        for k, v in DEFAULTS.items():
            p.add_argument("--" + k, default=v)
        p.add_argument("--daily-dir", default=DEFAULT_DAILY_DIR)
        if name in ("preview", "rehearse", "look"):
            p.add_argument("--out", required=True)
        if name == "rehearse":
            p.add_argument("--n-rep", type=int, default=3)
        if name == "preview":
            p.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
