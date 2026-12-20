"""T025: fixed examination of the T023 census episodes without attribution, with comparison sets.

Pre-registration prereg/T025_unattributed_followup.md; settings experiments/T025/config.json; checks, classes
and gates in src/faultline/attribution.py.

Commands
  inputs        writes the registration inputs file (default prereg/T025_inputs.json; --out elsewhere)
  probe         gate tests on synthetic files and blind format counts of the downloaded metadata (counts only)
  availability  (registered) downloads the IGS site logs and the SOPAC raw series with manifests, builds the
                items, runs pass 1 (T023 estimator and chain, availability of every check) and writes
                availability.json
  bind          writes prereg/T025_binding.json (hashes of pass 1, the label map and the downloads); it is
                committed and pushed before `run`
  run           (registered and bound) pass 2: checks, check removal, P1, P2, classes, gates; the per-item
                tables are written and hashed before the label map is joined
  smoke         development tile b18_003 and synthetic items: timing and errors only

Locked data: every NGL series through `lock.load_station_prelock` before 2019-01-01 (as T023); steps, station
table, earthquake lists and GVP files as bound by T023; IGS site logs and SOPAC series only through the
raw-byte gates of `attribution` (nothing dated 2019-01-01 or later is parsed or kept). No output of any
command except `run` names an item, a site, a station or a date.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import pickle
import re
import sys
import tarfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)
from faultline import attribution as at  # noqa: E402
from faultline import lineb_look as lk  # noqa: E402
from faultline import lock  # noqa: E402
from faultline import offsets as off  # noqa: E402
import lineA_global as lg  # noqa: E402
import lineA_stageB as sb  # noqa: E402
import lineA_T022 as T22  # noqa: E402
import lineA_T023 as T23  # noqa: E402
from faultline import tier2 as t2  # noqa: E402

PREREG_MD = "prereg/T025_unattributed_followup.md"
PREREG_INPUTS = "prereg/T025_inputs.json"
BINDING = "prereg/T025_binding.json"
CODE_FILES = ("scripts/lineA_T025.py", "src/faultline/attribution.py", "scripts/T025_extract_list.py")
RUN_CONFIG = os.path.join(REPO, "experiments", "T025", "config.json")
DATA_ROOT = os.path.join("D:" + os.sep, "Faultline")
RUN_ROOT = os.path.join(DATA_ROOT, "runs", "T025")
RAW_ROOT = os.path.join(DATA_ROOT, "raw", "T025")
TMP_ROOT = os.path.join(DATA_ROOT, "tmp", "T025_smoke")
T023_ROOT = os.path.join(DATA_ROOT, "runs", "T023", "full")
CENSUS_JSON = os.path.join(T023_ROOT, "census.json")
CALIBRATION_JSON = os.path.join(T023_ROOT, "calibration_amendment1.json")
FORBIDDEN = (os.path.join(DATA_ROOT, "runs", "T024", "tasks.sqlite"),)

IGS_LOG_URL = "https://files.igs.org/pub/station/log/"
SOPAC_URL = ("http://garner.ucsd.edu/pub/timeseries/measures/ats/inputFiles/"
             "GLB_Raw_TrendNeuTimeSeries_sopac_20190727.tar")
USER_AGENT = "faultline-research-client/1.0"

CUTOFF = lock.LOCK_MJD
X_MM = at.X_MM
CHECK_D3_MIN = 10.0                 # checks run on items that are selected or have d3_hat >= 10 mm
TARGET = ("not_localised", "not_significant", "below_threshold_after_removals")
ATTRIBUTED = ("explained_strong", "explained_strong_combination", "explained_weak")
COSEISMIC = ("coseismic", "coseismic_weak")
SIZES_MM = (10.0, 15.0, 20.0, 30.0, 40.0)
DATES = {"C_b": 3, "C_c": 3, "C_d": 2, "R": 30}
OVERLAY_STATIONS = {"C_b": 3, "C_c": 3}
WORKERS = 4
TASK_TIMEOUT_S = 3600
SOPAC_BYTES = 42354176                      # size at the access probe (section 6); another size stops the run
SOPAC_SHA256 = "c49890a6812a5f85ca657c6a19cfadeaa872e0df94c4a229dac92d92c4a01ce2"   # manifest; another stops it
SOPAC_OTHER_SHARE_MAX = 0.001               # rows outside the line format above this share of dated rows stop the run
SMOKE_TILE = "b18_003"


def seed_rng(purpose, *key):
    return sb._rng("T025", purpose, *key)


def config():
    with open(RUN_CONFIG, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    T23.write_json(path, obj)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def guard_path(p):
    for f in FORBIDDEN:
        if os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(f)):
            raise lk.GateError("this file is never opened by T025")
    return p


# ---------------------------------------------------------------------------
# downloads (blind: whole listings, never chosen by item) with manifests
# ---------------------------------------------------------------------------

def fetch(url, dest, session=None):
    """Download `url` to `dest` (streamed) and return its manifest entry {url, bytes, last_modified, sha256}. An
    existing file with a matching manifest entry is kept (resume)."""
    import requests
    s = session or requests.Session()
    h = hashlib.sha256()
    n = 0
    tmp = dest + ".part"
    with s.get(url, stream=True, timeout=120, headers={"User-Agent": USER_AGENT}) as r:
        r.raise_for_status()
        lm = r.headers.get("Last-Modified")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
                h.update(chunk)
                n += len(chunk)
    os.replace(tmp, dest)
    return {"url": url, "bytes": n, "last_modified": lm, "sha256": h.hexdigest(),
            "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _manifest(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"files": {}}


IGS_LOG_NAME = re.compile(r'href="([a-z0-9]{4}(?:[0-9]{2}[a-z]{3})?_\d{8}\.log)"')


def igs_log_names(html):
    return sorted(set(IGS_LOG_NAME.findall(html)))


def download_igs_logs(root, pause=0.2):
    import requests
    d = os.path.join(root, "igs_logs")
    os.makedirs(d, exist_ok=True)
    mpath = os.path.join(root, "igs_logs_manifest.json")
    man = _manifest(mpath)
    s = requests.Session()
    r = s.get(IGS_LOG_URL, timeout=120, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    names = igs_log_names(r.text)
    man["listing"] = {"url": IGS_LOG_URL, "bytes": len(r.content), "sha256": sha256_bytes(r.content),
                      "last_modified": r.headers.get("Last-Modified"), "n_logs": len(names)}
    for name in names:
        dest = os.path.join(d, name)
        if name in man["files"] and os.path.exists(dest) and lk.sha256_file(dest) == man["files"][name]["sha256"]:
            continue
        man["files"][name] = fetch(IGS_LOG_URL + name, dest, s)
        time.sleep(pause)
    write_json(mpath, man)
    return len(names)


def download_sopac(root):
    d = os.path.join(root, "sopac")
    os.makedirs(d, exist_ok=True)
    mpath = os.path.join(root, "sopac_manifest.json")
    man = _manifest(mpath)
    name = SOPAC_URL.rsplit("/", 1)[1]
    dest = os.path.join(d, name)
    if not (name in man["files"] and os.path.exists(dest) and lk.sha256_file(dest) == man["files"][name]["sha256"]):
        man["files"][name] = fetch(SOPAC_URL, dest)
    write_json(mpath, man)
    check_sopac_archive(dest, man["files"][name])
    return dest


def check_sopac_archive(path, entry):
    """Stop unless the archive has the registered size and SHA-256 (manifest entry and file on disk)."""
    if entry["bytes"] != SOPAC_BYTES or os.path.getsize(path) != SOPAC_BYTES:
        raise lk.GateError("the second-solution archive differs in size from the registered one")
    if entry["sha256"] != SOPAC_SHA256 or lk.sha256_file(path) != SOPAC_SHA256:
        raise lk.GateError("the second-solution archive differs in SHA-256 from the registered one")


def gate_igs_logs(root):
    """{STATION: blocks} from the downloaded logs, through the raw-byte gate. A 4-character name shared by more
    than one log is ambiguous and not covered. Writes igs_logs_gated.pkl; returns counts."""
    d = os.path.join(root, "igs_logs")
    by = collections.defaultdict(list)
    counts = collections.Counter()
    for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not name.endswith(".log"):
            continue
        with open(os.path.join(d, name), "rb") as f:
            blocks, c = at.igs_log_blocks(f.read())
        counts.update(c)
        by[name[:4].upper()].append(blocks)
    out = {k: v[0] for k, v in by.items() if len(v) == 1}
    counts["ambiguous"] = sum(1 for v in by.values() if len(v) > 1)
    counts["stations"] = len(out)
    with open(os.path.join(root, "igs_logs_gated.pkl"), "wb") as f:
        pickle.dump(out, f)
    return dict(counts)


def sopac_members(tar_path):
    """Yields (STATION, text) for every raw-series member of the archive (`<4 chars>r.neu`, `.Z` decompressed in
    memory; nothing is extracted) and counts the members: read, not a raw-series name (left unread), not
    decodable. The text goes only to the line gate."""
    counts = collections.Counter()

    def gen():
        with tarfile.open(tar_path, "r:*") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                base = os.path.basename(m.name)
                kind = at.sopac_raw_member(base)
                if kind is None:
                    counts["excluded_name"] += 1
                    continue
                try:
                    text = at.sopac_member_bytes(base, tf.extractfile(m).read())
                except ValueError:
                    counts["decode_error"] += 1
                    continue
                counts["members"] += 1
                counts["compressed"] += int(kind[1])
                yield kind[0], text
    return gen(), counts


def sopac_stop_reason(c):
    """Why the gated second solution is unusable (the run stops), or None. Stops on: no raw-series member read; a
    member that cannot be decoded; no station with gated rows; rows outside the line format (counter "other")
    above SOPAC_OTHER_SHARE_MAX of the dated rows (kept + rejected at the lock + other)."""
    if c.get("members", 0) == 0:
        return "no raw-series member read"
    if c.get("decode_error", 0) > 0:
        return "%d members could not be decoded" % c["decode_error"]
    if c.get("stations", 0) == 0:
        return "0 stations with gated rows"
    rows = c.get("kept", 0) + c.get("rejected_lock", 0) + c.get("other", 0)
    if c.get("date_order", 0):
        return "members whose kept dates repeat or decrease: %d" % c["date_order"]
    if rows == 0 or c.get("other", 0) > SOPAC_OTHER_SHARE_MAX * rows:
        return "rows outside the line format: %d of %d" % (c.get("other", 0), rows)
    return None


def gate_sopac(root, tar_path):
    """Per-station gated SOPAC series from the tar (members read in memory, never extracted). Writes
    sopac_gated.pkl {STATION: (mjd, e_mm, n_mm)}; a station with more than one raw-series member is ambiguous
    and left out. Stops (GateError, nothing written) if `sopac_stop_reason` gives a reason. Returns counts."""
    by = collections.defaultdict(list)
    gen, counts = sopac_members(tar_path)
    for name, text in gen:
        t, e, n, c = at.neu_lines(text)
        counts.update(c)
        if not at.neu_date_order_ok(t):
            counts["date_order"] += 1
        if len(t):
            by[name].append((t, e, n))
    out = {k: v[0] for k, v in by.items() if len(v) == 1}
    for t, _, _ in out.values():
        if len(t) and int(t.max()) >= CUTOFF:
            raise lk.GateError("a gated second-solution series reaches the lock")
    counts["ambiguous"] = sum(1 for v in by.values() if len(v) > 1)
    counts["stations"] = len(out)
    why = sopac_stop_reason(counts)
    if why:
        raise lk.GateError("second solution unusable: %s" % why)
    with open(os.path.join(root, "sopac_gated.pkl"), "wb") as f:
        pickle.dump(out, f)
    return dict(counts)


_META = {}


def metadata(root=RAW_ROOT):
    """(gated logs, gated second solution) for the workers; empty if not present."""
    if "logs" not in _META:
        for k, name in (("logs", "igs_logs_gated.pkl"), ("sopac", "sopac_gated.pkl")):
            p = os.path.join(root, name)
            if os.path.exists(p):
                with open(p, "rb") as f:
                    _META[k] = pickle.load(f)
            else:
                _META[k] = {}
        for t, _, _ in _META["sopac"].values():
            if len(t) and int(t.max()) >= CUTOFF:
                raise lk.GateError("a gated second-solution series reaches the lock")
    return _META["logs"], _META["sopac"]


# ---------------------------------------------------------------------------
# items (blind construction; the set label goes only to the label map)
# ---------------------------------------------------------------------------

class OverlayData(T23.Data):
    """T023 data with unlogged synthetic steps: overlay {station: [day, dE_mm, dN_mm]} added on and after `day`."""

    def __init__(self, st, refs, injections=None, overlay=None):
        super().__init__(st, refs, injections)
        self.overlay = overlay or {}
        self._ov = {}

    def series(self, name):
        base = super().series(name)
        if base is None or name not in self.overlay:
            return base
        if name not in self._ov:
            day, de, dn = self.overlay[name]
            s = T23.Series()
            s.mjd, s.valid, s.load, s.lat, s.lon = base.mjd, base.valid, base.load, base.lat, base.lon
            s.en = base.en + np.outer(base.mjd >= int(day), [float(de), float(dn)])
            self._ov[name] = s
        return self._ov[name]


def make_data(spec, st, refs):
    return OverlayData(st, refs, spec.get("injections"), spec.get("overlay"))


def shifted(d, delta):
    out = dict(d)
    for k in ("lo", "hi", "first", "last"):
        out[k] = float(d[k]) + delta
    if d.get("peak") is not None:
        out["peak"] = float(d["peak"]) + delta
    return out


def census_lists(census, cfg):
    """(targets, attributed, coseismic) census records, re-derived by the registered rule; stops on a hash
    mismatch."""
    sel = [r for r in census["census"] if (r.get("X=20") or {}).get("selected")]
    tg = [r for r in sel if r["X=20"]["outcome"] in TARGET]
    attr = [r for r in sel if r["X=20"]["outcome"] in ATTRIBUTED]
    cs = [r for r in attr if r["X=20"].get("decided_by") in COSEISMIC]
    inp = cfg["inputs"]
    for name, rows, key in (("target", tg, "target_list_sha256"), ("attributed", attr, "attributed_list_sha256"),
                            ("coseismic", cs, "coseismic_list_sha256")):
        if at.list_hash(rows) != inp[key]:
            raise lk.GateError("the %s list differs from the registered hash" % name)
    return tg, attr, cs


def footprint_mask(d, refs):
    steps = [np.asarray(refs.steps1.get(n, np.zeros(0)), float) for n in d["stations"]] + \
            [np.asarray(refs.steps2.get(n, np.zeros(0)), float) for n in d["stations"]]
    return off.episode_mask(d["lo"], d["hi"], np.concatenate(steps) if steps else np.zeros(0))


def _with_data(names, st, mask):
    a, b = mask[0] - off.FIT_REACH_D, mask[1] + off.FIT_REACH_D
    out = []
    for n in names:
        i = st.index.get(str(n))
        if i is not None and st.first[i] <= a and st.end[i] > b:
            out.append(str(n))
    return out


def overlay_for(kind, d, mask, st, rng):
    """{station: [day, dE, dN]} of a C item, or None if no footprint station has data across the windows."""
    names = _with_data(sorted(d["stations"]), st, mask)
    if not names:
        return None
    day = int(math.floor(d["peak"] if d.get("peak") is not None else 0.5 * (d["lo"] + d["hi"])))
    size = float(rng.choice(SIZES_MM))
    if kind == "C_b":
        pick = [names[i] for i in sorted(rng.choice(len(names), min(3, len(names)), replace=False))]
        out = {}
        for n in pick:
            a = rng.uniform(0.0, 2 * math.pi)
            out[n] = [day, size * math.sin(a), size * math.cos(a)]
        return out
    a = rng.uniform(0.0, 2 * math.pi)
    vec = (size * math.sin(a), size * math.cos(a))
    if kind == "C_c":
        seed = names[int(rng.integers(len(names)))]
        i0 = st.index[seed]
        dist = sorted((at.km_between(st.lat[i0], st.lon[i0], st.lat[st.index[n]], st.lon[st.index[n]]), n)
                      for n in names if n != seed)
        pick = [seed] + [n for _, n in dist[:2]]
    else:
        pick = names
    return {n: [day, vec[0], vec[1]] for n in pick}


def build_items(cfg, census, cat, refs, st, cal_tasks, cal_rows):
    """(items, labels): items = list of specs {kind, d, key, injections, overlay, record}; labels {position:
    label}. The set label is not part of any spec."""
    tg, attr, cs = census_lists(census, cfg)
    cs_idx = {int(r["index"]) for r in cs}
    items, labels = [], []

    def add(spec, label):
        items.append(spec)
        labels.append(label)

    for rows, name in ((tg, "target"), (attr, "E")):
        for r in rows:
            d = cat[int(r["index"])]
            add({"kind": "census", "d": d, "key": list(r["key"]),
                 "record": {"d3_hat": r["X=20"]["d3_hat"], "selected": True}},
                {"set": name, "E_cs": int(r["index"]) in cs_idx, "census_index": int(r["index"]),
                 "census_key": list(r["key"])})
    for tid, d, key, inj in cal_tasks:
        row = cal_rows[tid]
        o = (row.get("chain") or {}).get("X=20") or {}
        if not o.get("selected"):
            continue
        name = "I" if row["role"] == "main" else "C_a"
        add({"kind": "inj", "d": d, "key": list(key), "injections": inj},
            {"set": name, "t023_outcome": o.get("outcome"), "injection": tid})
    footprints = sorted(tg + attr, key=lambda r: int(r["index"]))
    no_window = collections.Counter()
    for r in footprints:
        d = cat[int(r["index"])]
        mask = footprint_mask(d, refs)
        usable = off.usable_null_starts(lg.footprint_window(d, refs.spans), d["lo"], mask, CUTOFF)
        if not usable:
            no_window["footprints"] += 1
            continue
        for name in ("C_b", "C_c", "C_d", "R"):
            rng = seed_rng(name, int(r["index"]))
            for j, s in enumerate(off.draw_days(usable, rng, DATES[name])):
                delta = float(s) - float(d["lo"])
                dd = shifted(d, delta)
                spec = {"kind": "shift", "d": dd, "key": None}
                if name != "R":
                    m2 = (mask[0] + int(round(delta)), mask[1] + int(round(delta)))
                    ov = overlay_for(name, dd, m2, st, seed_rng(name + "_overlay", int(r["index"]), j))
                    if ov is None:
                        no_window[name] += 1
                        continue
                    spec["overlay"] = ov
                add(spec, {"set": name, "footprint": int(r["index"]), "draw": j})
    ids = at.opaque_ids(len(items), seed_rng("opaque_ids", len(items)))
    for oid, spec in zip(ids, items):
        spec["oid"] = oid
        if spec["key"] is None:
            spec["key"] = ["item", oid]
    order = sorted(range(len(items)), key=lambda k: ids[k])
    return [items[k] for k in order], {ids[k]: labels[k] for k in order}, dict(no_window)


# ---------------------------------------------------------------------------
# pass 1: the T023 estimator and chain, and the availability of every check
# ---------------------------------------------------------------------------

_GATES = {}


def t023_gates():
    if "g" not in _GATES:
        with open(CENSUS_JSON, encoding="utf-8") as f:
            g = json.load(f)["gates"]
        _GATES["g"] = {"recurrence_strong": g["recurrence_strong"], "incoherence": g["incoherence"]}
    return _GATES["g"]


def field_of(ctx, out):
    summ = ctx.get("summary") or {}
    return at.make_field(ctx["st_vec"], ctx["ep"]["site_of"], summ.get("sigma") or {}, ctx["ep"]["site_lat"],
                         ctx["ep"]["site_lon"], out["d3_hat"], summ.get("q95"))


def _a5_station(data, field, site, mask):
    """The station of a deciding site used by A5: most valid days in the A5 window (ties by name)."""
    best = None
    for n in sorted(k for k, s in field["site_of"].items() if s == site and field["st_vec"].get(k) is not None):
        s = data.series(n)
        if s is None:
            continue
        sel = s.valid & (s.mjd >= mask[0] - at.A5_REACH_D) & (s.mjd <= mask[1] + at.A5_REACH_D) & (s.mjd < CUTOFF)
        c = int(sel.sum())
        if best is None or c > best[0]:
            best = (c, n)
    return None if best is None else best[1]


def _a5_series(data, n, mask, u):
    s = data.series(n)
    sel = s.valid & (s.mjd >= mask[0] - at.A5_REACH_D) & (s.mjd <= mask[1] + at.A5_REACH_D) & (s.mjd < CUTOFF)
    sel &= (s.mjd < mask[0]) | (s.mjd > mask[1])
    return s.mjd[sel].astype(float), s.en[sel] @ np.asarray(u, float)


def partners_of(st, n, radius_km=at.A2_RADIUS_KM):
    i = st.index.get(str(n))
    if i is None:
        return []
    dk = np.array([at.km_between(st.lat[i], st.lon[i], st.lat[j], st.lon[j]) if abs(st.lat[j] - st.lat[i]) < 0.1
                   else 1e9 for j in range(len(st.names))])
    near = [j for j in np.argsort(dk, kind="stable") if dk[j] <= radius_km and j != i]
    return [str(st.names[j]) for j in near]


def availability(data, field, ctx, st, logs, sopac):
    """Which checks are evaluable (pass 1), and the partner chosen per deciding station."""
    mask = ctx["mask"]
    dec = set(field["deciding"])
    dec_st = [n for n, s in field["site_of"].items() if s in dec and field["st_vec"].get(n) is not None]
    # A1
    covered = [n for n in field["st_vec"] if n in logs and at.log_covers(logs[n], mask[0] - at.A1_WINDOW_D)]
    a1 = len({field["site_of"][n] for n in covered} & dec) >= at.A1_EVAL_SITES
    # A2: nearest partner with an estimate at the mask
    frame = ctx.get("frame", (0.0, 0.0))
    partner = {}
    for n in sorted(dec_st):
        for p in partners_of(st, n):
            f = T23.fit_stations(data, [p], mask)[p]
            v = off.corrected(f)
            if v is not None:
                partner[n] = {"name": p, "vec": (v[0] - frame[0], v[1] - frame[1]),
                              "sigma_diff": partner_sigma(data, n, p, ctx["null_masks"])}
                break
    a2 = len({field["site_of"][n] for n, p in partner.items() if p["sigma_diff"] is not None}) >= at.A2_EVAL_SITES
    a3, _ = at.check_a3(field)
    a4, _ = at.check_a4(field)
    # A5: valid days on each side at the chosen station
    a5_sites = 0
    for s in field["deciding"]:
        n = _a5_station(data, field, s, mask)
        if n is None:
            continue
        t, _ = _a5_series(data, n, mask, (1.0, 0.0))
        if (t < mask[0]).sum() >= at.A5_MIN_SIDE and (t > mask[1]).sum() >= at.A5_MIN_SIDE:
            a5_sites += 1
    a5 = a5_sites >= at.A5_MIN_SITES
    # P1, P2
    p1 = sum(1 for s in field["sites"] if s in field["sigma"]) >= at.P1_MIN_SITES
    p2_sites = set()
    for n in dec_st:
        sec = sopac.get(n)
        if sec is None:
            continue
        b = ((sec[0] >= mask[0] - off.FIT_REACH_D) & (sec[0] < mask[0])).sum()
        a = ((sec[0] > mask[1]) & (sec[0] <= mask[1] + off.FIT_REACH_D)).sum()
        if b >= off.MIN_SIDE and a >= off.MIN_SIDE:
            p2_sites.add(field["site_of"][n])
    p2 = len(p2_sites) >= at.P2_MIN_SITES
    return {"A1": a1, "A2": a2, "A3": bool(a3), "A4": bool(a4), "A5": a5, "P1": p1, "P2": p2}, partner, covered


def pass1_item(spec, st, refs, gcmt, gvp, logs, sopac, ctx_dir):
    data = make_data(spec, st, refs)
    out, ctx = T23.measure(data, spec["d"], tuple(spec["key"]))
    res = {"oid": spec["oid"], "measurable": bool(out["measurable"]), "selected": bool(out["selected"]),
           "d3_hat": out["d3_hat"], "t023_outcome": None, "relevant": False}
    rec = spec.get("record")
    res["reproduced"] = True                # items without a T023 record have nothing to reproduce
    if rec is not None:
        res["reproduced"] = bool(out["d3_hat"] is not None and abs(out["d3_hat"] - rec["d3_hat"]) <= at.D3_TOL_MM
                                 and bool(out["selected"]) == bool(rec["selected"]))
    if not out["measurable"] or out["d3_hat"] is None:
        return res
    if not (out["selected"] or out["d3_hat"] >= CHECK_D3_MIN):
        return res
    r, _ = T23.battery(data, ctx, out, gcmt, gvp, X_MM)
    res["t023_outcome"], _ = off.decide_outcome(r, t023_gates())
    res["relevant"] = True
    field = field_of(ctx, out)
    ctx["frame"] = out["notes"]["frame"]
    avail, partner, covered = availability(data, field, ctx, st, logs, sopac)
    res["available"] = avail
    keep = {"field": field, "mask": tuple(ctx["mask"]), "frame": tuple(ctx["frame"]),
            "null_masks": [tuple(m) for m in ctx["null_masks"]],
            "peak": spec["d"].get("peak") if spec["d"].get("peak") is not None
            else 0.5 * (spec["d"]["lo"] + spec["d"]["hi"]),
            "partner": partner, "covered": covered, "available": avail, "reproduced": res["reproduced"]}
    with open(os.path.join(ctx_dir, spec["oid"] + ".pkl"), "wb") as f:
        pickle.dump(keep, f)
    return res


def _failure(task, reason):
    return {"oid": task[0], "error": reason.split(":")[0], "failed": True}


def _pass1_task(task):
    oid, spec, _, ctx_dir, meta_root = task
    t = time.time()
    logs, sopac = metadata(meta_root)
    try:
        res = pass1_item(spec, T23._W["st"], T23._W["refs"], T23._W["gcmt"], T23._W["gvp"], logs, sopac, ctx_dir)
    except Exception as e:  # noqa: BLE001 - recorded, never silent
        res = {"oid": oid, "error": type(e).__name__, "failed": True}
    res["seconds"] = time.time() - t
    return res


# ---------------------------------------------------------------------------
# pass 2: the checks
# ---------------------------------------------------------------------------

def _vec(data, n, mask, frame, steps=None):
    s = data.series(n)
    if s is None:
        return None
    f = off.station_offset(s.mjd, s.en, s.valid, mask, CUTOFF, data.steps(n) if steps is None else steps,
                           load_mm=s.load)
    v = off.corrected(f)
    return None if v is None else (v[0] - frame[0], v[1] - frame[1])


def a1_vectors(data, keep, logs):
    mask, frame, field = keep["mask"], keep["frame"], keep["field"]
    out = {}
    for n in keep["covered"]:
        dates = at.log_change_dates(logs[n], mask[0] - at.A1_WINDOW_D, mask[1] + at.A1_WINDOW_D, data.steps(n, 1))
        if not dates:
            continue
        if any(mask[0] - off.STEP_WIDEN_D <= x <= mask[1] + off.STEP_WIDEN_D for x in dates):
            out[n] = None
            continue
        if field["st_vec"].get(n) is None:
            continue
        out[n] = _vec(data, n, mask, frame, np.concatenate([data.steps(n), np.asarray(dates, float)]))
    return out


def partner_sigma(data, n, p, null_masks):
    """Robust sigma of the station-minus-partner difference over all T023 null dates (at least 30 valid), else
    None. Computed in pass 1, so that A2's evaluability is fixed in the bound availability table."""
    diffs = []
    for m in null_masks:
        a, b = _vec(data, n, m, (0.0, 0.0)), _vec(data, p, m, (0.0, 0.0))
        diffs.append(None if a is None or b is None else (a[0] - b[0], a[1] - b[1]))
    return at.robust_sigma(diffs)


def a2_partners(keep):
    return {n: {"partner": p["vec"], "sigma_diff": p["sigma_diff"]} for n, p in keep["partner"].items()}


def a5_sites(data, keep):
    field, mask, peak = keep["field"], keep["mask"], keep["peak"]
    out = {}
    for s in field["deciding"]:
        v = field["sites"][s]
        nv = math.hypot(*v)
        n = _a5_station(data, field, s, mask)
        if n is None or nv <= 0:
            out[s] = {"stat": None, "null": []}
            continue
        u = (v[0] / nv, v[1] / nv)
        t, y = _a5_series(data, n, mask, u)
        stat = at.a5_statistic(t, y, mask, peak, data.steps(n))
        null = []
        for m in keep["null_masks"][:at.A5_NULL_DATES]:
            tn, yn = _a5_series(data, n, m, u)
            null.append(at.a5_statistic(tn, yn, m, peak + (m[0] - mask[0]), data.steps(n)))
        out[s] = {"stat": stat, "null": null}
    return out


def p2_sites(data, keep, sopac):
    field, mask = keep["field"], keep["mask"]
    res = {}
    for s in field["deciding"]:
        for n in sorted(k for k, x in field["site_of"].items() if x == s):
            sec, ser = sopac.get(n), data.series(n)
            if sec is None or ser is None:
                continue
            a = off.station_offset(ser.mjd, ser.en, ser.valid, mask, CUTOFF, data.steps(n))
            b = off.station_offset(sec[0], np.column_stack([sec[1], sec[2]]), np.ones(len(sec[0]), bool), mask,
                                   CUTOFF, data.steps(n))
            if a is None or b is None:
                continue
            res[s] = at.p2_compare(a["step"], b["step"])
            break
    return res


def pass2_item(spec, st, refs, logs, sopac, ctx_dir):
    with open(os.path.join(ctx_dir, spec["oid"] + ".pkl"), "rb") as f:
        keep = pickle.load(f)
    data = make_data(spec, st, refs)
    field, avail = keep["field"], keep["available"]
    rem, ev = {}, {}
    ev["A1"], rem["A1"] = at.check_a1(field, keep["covered"], a1_vectors(data, keep, logs) if avail["A1"] else {})
    ev["A1"] = ev["A1"] and avail["A1"]
    ev["A2"], rem["A2"] = at.check_a2(field, a2_partners(keep) if avail["A2"] else {})
    ev["A2"] = ev["A2"] and avail["A2"]
    ev["A3"], rem["A3"] = at.check_a3(field)
    ev["A4"], rem["A4"] = at.check_a4(field)
    a5 = at.check_a5(a5_sites(data, keep)) if avail["A5"] else (False, False)
    tab = at.all_checks_table(field, rem, ev, a5, keep.get("reproduced", True))
    p2 = p2_sites(data, keep, sopac) if avail["P2"] else {}
    keep["removals"] = rem
    with open(os.path.join(ctx_dir, spec["oid"] + ".pass2.pkl"), "wb") as f:
        pickle.dump({"removals": rem, "evaluable": ev}, f)
    return {"oid": spec["oid"], "table": tab, "p2_sites": {str(k): v for k, v in p2.items()},
            "p2_cell": at.p2_cell(p2) if avail["P2"] else "not evaluable"}


def _pass2_task(task):
    oid, spec, _, ctx_dir, meta_root = task
    t = time.time()
    logs, sopac = metadata(meta_root)
    try:
        res = pass2_item(spec, T23._W["st"], T23._W["refs"], logs, sopac, ctx_dir)
    except Exception as e:  # noqa: BLE001
        res = {"oid": oid, "error": type(e).__name__, "failed": True}
    res["seconds"] = time.time() - t
    return res


def _sigma_ok(sigma):
    return sigma is not None and len(sigma) == 2 and all(math.isfinite(x) and x > 0 for x in sigma)


def _p1_sites(keep, removals, in_use, evaluable):
    """Site vectors after the removals of the evaluable A1-A3 in use (no A4 subtraction)."""
    field = keep["field"]
    rem = at.union([removals[c] for c in ("A1", "A2", "A3") if c in in_use and evaluable.get(c)])
    st = dict(field["st_vec"])
    st.update(rem["replace"])
    return {s: v for s, v in off.site_vectors(st, field["site_of"]).items() if s not in rem["drop_sites"]}


def p1_blocker(keep, removals, in_use, evaluable):
    """Reason why P1 is not evaluable on this item, or None: a deciding site that remains after the removals
    has no valid sigma (missing, zero or not finite), or fewer than P1_MIN_SITES sites with a valid sigma
    remain. Sites other than the deciding ones without a valid sigma are left out of the fit."""
    field = keep["field"]
    sites = _p1_sites(keep, removals, in_use, evaluable)
    if any(not _sigma_ok(field["sigma"].get(s)) for s in field["deciding"] if s in sites):
        return "deciding site without valid sigma"
    if sum(1 for s in sites if _sigma_ok(field["sigma"].get(s))) < at.P1_MIN_SITES:
        return "too few sites with valid sigma"
    return None


def p1_inputs(keep, removals, in_use, evaluable):
    """Site positions, offsets and sigma for P1 after the removals of the evaluable A1-A3 in use (no A4
    subtraction); only sites with a valid sigma. The deciding sites are those of the field (selected for size),
    not recomputed after removals."""
    field = keep["field"]
    sites = {s: v for s, v in _p1_sites(keep, removals, in_use, evaluable).items()
             if _sigma_ok(field["sigma"].get(s))}
    order = sorted(sites)
    dec = [s for s in field["deciding"] if s in sites]
    lat = [field["site_lat"][s] for s in order]
    lon = [field["site_lon"][s] for s in order]
    if not order:
        return None
    e, n = at.local_km(float(np.mean(lat)), float(np.mean(lon)), lat, lon)
    obs = np.array([sites[s] for s in order], float)
    sig = np.array([field["sigma"][s] for s in order], float)
    return e, n, obs, sig, [order.index(s) for s in dec]


def _p1_task(task):
    oid, _, _, ctx_dir, in_use = task
    t = time.time()
    try:
        with open(os.path.join(ctx_dir, oid + ".pkl"), "rb") as f:
            keep = pickle.load(f)
        with open(os.path.join(ctx_dir, oid + ".pass2.pkl"), "rb") as f:
            p2k = pickle.load(f)
        why = p1_blocker(keep, p2k["removals"], in_use, p2k["evaluable"]) if keep["available"]["P1"] else None
        x = None if why else p1_inputs(keep, p2k["removals"], in_use, p2k["evaluable"])
        if x is None or not keep["available"]["P1"]:
            res = {"oid": oid, "cell": "not evaluable", "reason": why or "not available"}
        else:
            r = at.p1_test(*x, seed_rng("P1", oid))
            res = {"oid": oid, "cell": r["cell"], "best": r.get("best"), "support": r.get("support"),
                   "chi2_red": r.get("chi2_red"), "bic": r.get("bic")}
    except Exception as e:  # noqa: BLE001
        res = {"oid": oid, "cell": "not evaluable", "error": type(e).__name__}
    res["seconds"] = time.time() - t
    return res


# ---------------------------------------------------------------------------
# subsets, classes, gates (after all items ran; labels joined only here)
# ---------------------------------------------------------------------------

def subsets(labels, p1res):
    """{subset name: [oid]} from the label map and pass-1 results (T023 selection and outcome of each item)."""
    out = collections.defaultdict(list)
    for oid, lab in labels.items():
        r = p1res.get(oid) or {}
        s = lab["set"]
        failed = bool(r.get("failed"))
        if s == "target":
            out["target"].append(oid)
        elif s == "E":
            out["E"].append(oid)
            if lab.get("E_cs"):
                out["E_cs"].append(oid)
        elif s == "I":
            o = lab.get("t023_outcome")
            if o not in ATTRIBUTED:
                out["I_primary"].append(oid)
            if o == "not_localised":
                out["I_NL"].append(oid)
            if o == "unexplained":
                out["I_UX"].append(oid)
        else:
            o = r.get("t023_outcome")
            if failed or (r.get("selected") and o is not None and o not in ATTRIBUTED):
                out[s].append(oid)
            if s == "R" and (failed or (r.get("d3_hat") or 0) >= CHECK_D3_MIN and o is not None
                             and o not in ATTRIBUTED):
                out["R_fallback"].append(oid)
    if len(out["R"]) < at.G2_MIN:
        out["R_used"] = list(out["R_fallback"])
    else:
        out["R_used"] = list(out["R"])
    return dict(out)


def item_class(oid, labels, p1res, p2res, in_use):
    """Class of one item: T if a census or E item was not reproduced; the class rule on its all-checks table;
    a failed task (or a missing table) on the conservative side of its gate."""
    if (p1res.get(oid) or {}).get("reproduced") is False:
        return "T"
    r = p2res.get(oid) or {}
    if r.get("failed") or "table" not in r:
        return at.failed_class(labels[oid]["set"])
    return at.classify(r["table"], in_use)


def evaluate(labels, p1res, p2res, p1cells, in_use):
    sub = subsets(labels, p1res)
    members = set(o for k, v in sub.items() for o in v)
    cls = {oid: item_class(oid, labels, p1res, p2res, in_use) for oid in sorted(members)}
    sets = {name: [cls[o] for o in sub.get(key, []) if o in cls]
            for name, key in (("C_a", "C_a"), ("C_b", "C_b"), ("C_c", "C_c"), ("C_d", "C_d"), ("R", "R_used"),
                              ("I_primary", "I_primary"), ("I_NL", "I_NL"), ("E_cs", "E_cs"))}
    sets["C_d_A4"] = [p2res[o]["table"]["checks"]["A4"]["fired"] for o in sub.get("C_d", [])
                      if "table" in (p2res.get(o) or {}) and p2res[o]["table"]["checks"]["A4"]["evaluable"]]
    p1 = {k: [p1cells.get(o, "not evaluable") for o in sub.get(key, [])]
          for k, key in (("C_b", "C_b"), ("C_c", "C_c"), ("R", "R_used"))}
    p2 = {k: [(p2res.get(o) or {}).get("p2_cell", "not evaluable") for o in sub.get(key, [])]
          for k, key in (("R", "R_used"), ("E_cs", "E_cs"))}
    g = at.gates(sets, in_use, p1, p2)
    return sub, cls, g


def summary_lines(sub, cls, g, in_use, shares):
    """The printed statement: counts by class per set and subset, gate states, checks in use. Only counts and
    states; no item, site, station or date."""
    lines = ["checks in use: %s" % ", ".join(in_use)]
    for k in sorted(shares):
        v = shares[k]
        lines.append("share %s: %s" % (k, "n/a" if v is None else "%.3f" % v))
    for name in sorted(sub):
        cnt = at.class_counts(cls[o] for o in sub[name] if o in cls)
        lines.append("%s n=%d: %s" % (name, len(sub[name]), " ".join("%s=%d" % (c, n) for c, n in cnt.items() if n)))
    for k in sorted(g):
        lines.append("gate %s: %s" % (k, g[k]))
    lines.append("run informative: %s" % ("yes" if at.run_informative(g) else "no (G1d)"))
    rd = collections.Counter(at.reading(cls[o], g) for o in sub.get("target", []) if o in cls)
    lines.append("target readings: %s" % " ".join("%s=%d" % (k, v) for k, v in sorted(rd.items())))
    return lines


# ---------------------------------------------------------------------------
# registration, binding
# ---------------------------------------------------------------------------

def code_hashes():
    return {rel: lk.sha256_file(os.path.join(REPO, rel)) for rel in CODE_FILES}


def attribution_constants():
    """The thresholds of `attribution` and the text of its raw-line gate patterns."""
    out = {}
    for k in dir(at):
        if not k.isupper():
            continue
        v = getattr(at, k)
        if isinstance(v, (bool, int, float, str, tuple)):
            out[k] = v
        elif isinstance(v, re.Pattern):
            out[k] = v.pattern if isinstance(v.pattern, str) else v.pattern.decode("ascii")
        else:
            out[k] = str(v)
    out["IGS_BLOCK_PATTERN"] = at._IGS_BLOCK.pattern.decode("ascii")
    out["NEU_YEAR_PATTERN"] = at._NEU_YEAR.pattern.decode("ascii")
    out["NEU_ROW_PATTERN"] = at._NEU_ROW.pattern.decode("ascii")
    out["DECODE_MAX_BYTES"] = at.DECODE_MAX_BYTES
    return out


def settings():
    s = {"config": config(), "attribution": attribution_constants(),
         "runner": {"CHECK_D3_MIN": CHECK_D3_MIN, "SIZES_MM": SIZES_MM, "DATES": DATES, "WORKERS": WORKERS,
                    "TASK_TIMEOUT_S": TASK_TIMEOUT_S, "SOPAC_URL": SOPAC_URL, "IGS_LOG_URL": IGS_LOG_URL,
                    "SOPAC_OTHER_SHARE_MAX": SOPAC_OTHER_SHARE_MAX},
         "T023": T23.settings()}
    return json.loads(json.dumps(s, default=T23._json_default))


def check_census_hash(path=None, cfg=None):
    """The T023 census file must be the one the configuration names (hash fixed before registration)."""
    path = path or CENSUS_JSON
    cfg = cfg or config()
    if lk.sha256_file(guard_path(path)) != cfg["inputs"]["census_json_sha256"]:
        raise lk.GateError("the T023 census file differs from the hash in the configuration")


def registered_files():
    check_census_hash()
    files = T23.registered_files()
    for k, p in (("T023_census", CENSUS_JSON), ("T023_calibration_amendment1", CALIBRATION_JSON),
                 ("T025_config", RUN_CONFIG)):
        files[k] = {"path": T22.rel_path(p), "sha256": lk.sha256_file(p)}
    return files


def expected_inputs(head):
    return {"test": "T025", "written_at_commit": head, "prereg": PREREG_MD,
            "prereg_sha256": lk.sha256_file(os.path.join(REPO, PREREG_MD)), "code_sha256": code_hashes(),
            "module_sha256": T22.module_hashes(), "settings": settings(), "files": registered_files(),
            "run_root": T22.rel_path(RUN_ROOT)}


def cmd_inputs(a):
    code, head, _ = lk._git(REPO, "rev-parse", "HEAD")
    if code != 0:
        raise SystemExit("git rev-parse failed")
    if not os.path.exists(os.path.join(REPO, PREREG_MD)):
        raise SystemExit("%s missing: the inputs file binds the pre-registration" % PREREG_MD)
    out = a.out or os.path.join(REPO, PREREG_INPUTS)
    write_json(out, expected_inputs(head.strip()))
    print(out)


def _load(path):
    with open(guard_path(path), encoding="utf-8") as f:
        return json.load(f)


def registered_token(extra=()):
    for rel in (PREREG_MD, PREREG_INPUTS) + tuple(extra):
        if not os.path.exists(os.path.join(REPO, rel)):
            raise lk.GateError("%s does not exist: T025 runs only after its registration" % rel)
    reg = _load(os.path.join(REPO, PREREG_INPUTS))
    token = lk.git_gate(REPO, [PREREG_MD, PREREG_INPUTS] + list(extra) + list(CODE_FILES), require_remote=True)
    if reg.get("prereg_sha256") != lk.sha256_file(os.path.join(REPO, PREREG_MD)):
        raise lk.GateError("the pre-registration differs from the registered hash")
    if reg.get("code_sha256") != code_hashes():
        raise lk.GateError("the code files differ from the registered hashes")
    mods = reg.get("module_sha256") or {}
    now = T22.module_hashes()
    if set(now) - set(mods) or any(lk.sha256_file(T22.abs_path(r)) != h for r, h in mods.items()):
        raise lk.GateError("the loaded modules differ from the registered hashes")
    if reg.get("settings") != settings():
        raise lk.GateError("the settings differ from the registered ones")
    files = reg.get("files") or {}
    for k, v in registered_files().items():
        if files.get(k) != v:
            raise lk.GateError("registered input %s differs (%s)" % (k, v["path"]))
    return token


def binding_files(root):
    names = ("items.pkl", "labels.json", "availability.json", "pass1_journal.jsonl")
    out = {n: os.path.join(root, n) for n in names}
    for n in ("igs_logs_manifest.json", "sopac_manifest.json", "igs_logs_gated.pkl", "sopac_gated.pkl"):
        out[n] = os.path.join(RAW_ROOT, n)
    ctx_dir = os.path.join(root, "ctx")           # pass-1 contexts: the input of pass 2 and P1
    if os.path.isdir(ctx_dir):
        for n in sorted(os.listdir(ctx_dir)):
            if n.endswith(".pkl") and not n.endswith(".pass2.pkl"):
                out["ctx/" + n] = os.path.join(ctx_dir, n)
    return out


def binding_record(root):
    return {"test": "T025", "files": {k: {"path": T22.rel_path(p), "sha256": lk.sha256_file(p)}
                                      for k, p in binding_files(root).items()}}


def bound_token():
    token = registered_token(extra=(BINDING,))
    b = _load(os.path.join(REPO, BINDING))
    root = os.path.normpath(T22.abs_path(_load(os.path.join(REPO, PREREG_INPUTS))["run_root"]))
    if b != binding_record(root):
        raise lk.GateError("pass-1 files or downloads differ from the binding record")
    return token, root


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def registration_key(extra=()):
    """SHA-256 over the registration files (inputs file, plus the binding for the run phases)."""
    h = hashlib.sha256()
    for rel in (PREREG_INPUTS,) + tuple(extra):
        h.update(lk.sha256_file(os.path.join(REPO, rel)).encode("ascii"))
    return h.hexdigest()


def journal_records(path):
    """Number of distinct finished tasks in a journal (lines cut by an interruption do not count: those tasks
    would be run again)."""
    if not os.path.exists(path):
        return 0
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)["id"])
            except (ValueError, KeyError, TypeError):
                continue
    return len(ids)


def _prefix_sha(path, nbytes):
    h = hashlib.sha256()
    left = nbytes
    with open(path, "rb") as f:
        while left > 0:
            chunk = f.read(min(1 << 20, left))
            if not chunk:
                break
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def _journal_paths(root, phase):
    return os.path.join(root, phase + "_journal.jsonl"), os.path.join(root, phase + "_state.jsonl")


def _state_append(path, rec):
    rec["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def _journal_snapshot(journal):
    nb = os.path.getsize(journal) if os.path.exists(journal) else 0
    return {"records": journal_records(journal), "bytes": nb,
            "sha256": _prefix_sha(journal, nb) if nb else None}


def pass1_artefacts(root):
    ctx = os.path.join(root, "ctx")
    out = [os.path.join(root, n) for n in ("items.pkl", "labels.json", "availability.json")]
    if os.path.isdir(ctx):
        out += [os.path.join(ctx, n) for n in os.listdir(ctx) if n.endswith(".pkl")]
    return out


def pass2_artefacts(root):
    ctx = os.path.join(root, "ctx")
    return [os.path.join(ctx, n) for n in os.listdir(ctx) if n.endswith(".pass2.pkl")] if os.path.isdir(ctx) else []


def journal_guard(root, phase, key, artefacts=()):
    """Refuse a journal from another registration, and a journal that is missing, holds fewer finished tasks than
    recorded, or whose content up to a recorded state changed (a re-run would re-roll failures and time-outs).
    The state log `<phase>_state.jsonl` records the journal at every start, after every finished task and at the
    end of the phase. Phase output (`artefacts`) or a journal without a state log is refused. Records this start."""
    journal, state = _journal_paths(root, phase)
    prev = []
    if os.path.exists(state):
        with open(state, encoding="utf-8") as f:
            prev = [json.loads(x) for x in f if x.strip()]
    snap = _journal_snapshot(journal)
    if not prev and (snap["bytes"] or any(os.path.exists(x) for x in artefacts)):
        raise lk.GateError("%s journal or output without a state log: use an empty run root" % phase)
    for p in prev:
        if p["key"] != key:
            raise lk.GateError("%s journal belongs to another registration: use an empty run root" % phase)
    if prev and snap["records"] < max(p["records"] for p in prev):
        raise lk.GateError("%s journal is missing or holds fewer finished tasks than recorded: finished tasks "
                           "are not re-run" % phase)
    hashed = [p for p in prev if p.get("sha256")]
    if hashed:
        last = hashed[-1]
        if snap["bytes"] < last["bytes"] or _prefix_sha(journal, last["bytes"]) != last["sha256"]:
            raise lk.GateError("%s journal changed since its last recorded state" % phase)
    _state_append(state, dict(snap, kind="start", key=key))


def journal_log(root, phase, key, inner=None):
    """Progress callback for T23._pool_map: called after each finished task is written to the journal; records
    the number of finished tasks in the state log."""
    _, state = _journal_paths(root, phase)

    def log(k, n):
        _state_append(state, {"kind": "done", "key": key, "records": k})
        if inner:
            inner(k, n)
    return log


def journal_end(root, phase, key):
    journal, state = _journal_paths(root, phase)
    _state_append(state, dict(_journal_snapshot(journal), kind="end", key=key))


def check_workers(a):
    if a.workers != WORKERS:
        raise lk.GateError("the registered run uses %d workers" % WORKERS)


def _log(root, tag, t0):
    def log(k, n):
        if k % 20 == 0 or k == n:
            with open(os.path.join(root, "progress.log"), "a", encoding="utf-8") as f:
                f.write("%s %s %d/%d %.0f s\n" % (time.strftime("%H:%M:%S"), tag, k, n, time.time() - t0))
    return log


def cmd_availability(a):
    registered_token()
    check_workers(a)
    root = a.root or RUN_ROOT
    ctx_dir = os.path.join(root, "ctx")
    os.makedirs(ctx_dir, exist_ok=True)
    key1 = registration_key()
    journal_guard(root, "pass1", key1, pass1_artefacts(root))
    ok = gate_selftest()
    if not all(ok.values()):
        raise lk.GateError("gate self-test failed: %s" % ", ".join(k for k, v in sorted(ok.items()) if not v))
    t0 = time.time()
    n_logs = download_igs_logs(RAW_ROOT)
    tar = download_sopac(RAW_ROOT)
    c_logs = gate_igs_logs(RAW_ROOT)
    c_sop = gate_sopac(RAW_ROOT, tar)
    cfg = config()
    census = _load(CENSUS_JSON)
    design = T22.load_design()
    st = T23.load_stations()
    refs = T23.load_refs()
    cat, _, pop, windows = T23.census_selection(design, st)
    cal_tasks, _ = T23.calibration_tasks(design, pop, windows, cat)
    cal_rows = _load(CALIBRATION_JSON)["rows"]
    items, labels, skipped = build_items(cfg, census, cat, refs, st, cal_tasks, cal_rows)
    with open(os.path.join(root, "items.pkl"), "wb") as f:
        pickle.dump(items, f)
    write_json(os.path.join(root, "labels.json"), labels)
    tasks = [(s["oid"], s, (s["oid"],), ctx_dir, RAW_ROOT) for s in items]
    res = T23._pool_map(_pass1_task, tasks, True, a.workers, journal_log(root, "pass1", key1, _log(root, "pass1", t0)),
                        TASK_TIMEOUT_S, os.path.join(root, "pass1_journal.jsonl"), _failure)
    journal_end(root, "pass1", key1)
    avail = {r["oid"]: {k: r.get(k) for k in ("relevant", "available", "failed", "reproduced")} for r in res}
    write_json(os.path.join(root, "availability.json"), avail)
    print("logs %d (gated stations %d, ambiguous %d); second solution members %d (stations %d)"
          % (n_logs, c_logs.get("stations", 0), c_logs.get("ambiguous", 0), c_sop.get("members", 0),
             c_sop.get("stations", 0)))
    print("items %d, relevant %d, failed %d, skipped draws %s; %.0f s"
          % (len(items), sum(1 for r in res if r.get("relevant")), sum(1 for r in res if r.get("failed")),
             sum(skipped.values()), time.time() - t0))


def cmd_bind(a):
    registered_token()
    root = a.root or RUN_ROOT
    rec = binding_record(root)
    out = a.out or os.path.join(REPO, BINDING)
    write_json(out, rec)
    print(out)


def cmd_run(a):
    token, root = bound_token()
    check_workers(a)
    ctx_dir = os.path.join(root, "ctx")
    key = registration_key((BINDING,))
    journal_guard(root, "pass2", key, pass2_artefacts(root))
    journal_guard(root, "p1", key)
    t0 = time.time()
    with open(os.path.join(root, "items.pkl"), "rb") as f:
        items = pickle.load(f)
    p1res = {}
    with open(os.path.join(root, "pass1_journal.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)["r"]
                p1res[r["oid"]] = r
    todo = [s for s in items if (p1res.get(s["oid"]) or {}).get("relevant")]
    tasks = [(s["oid"], s, (s["oid"],), ctx_dir, RAW_ROOT) for s in todo]
    res = T23._pool_map(_pass2_task, tasks, True, a.workers, journal_log(root, "pass2", key, _log(root, "pass2", t0)),
                        TASK_TIMEOUT_S, os.path.join(root, "pass2_journal.jsonl"), _failure)
    journal_end(root, "pass2", key)
    p2res = {r["oid"]: r for r in res}
    blind = os.path.join(root, "tables_blind.json")
    write_json(blind, p2res)
    h_blind = lk.sha256_file(blind)
    labels = _load(os.path.join(root, "labels.json"))
    sub = subsets(labels, p1res)
    full_tabs = {k: [p2res[o]["table"] for o in sub.get(k, []) if "table" in (p2res.get(o) or {})]
                 for k in ("I_primary", "E_cs")}
    in_use, shares = at.checks_in_use(full_tabs)
    p1tasks = [(o, None, (o,), ctx_dir, in_use) for o in sorted(p2res) if "table" in p2res[o]]
    p1 = T23._pool_map(_p1_task, p1tasks, None, a.workers, journal_log(root, "p1", key, _log(root, "P1", t0)),
                       TASK_TIMEOUT_S, os.path.join(root, "p1_journal.jsonl"), _failure)
    journal_end(root, "p1", key)
    p1cells = {r["oid"]: r.get("cell", "not evaluable") for r in p1}
    sub, cls, g = evaluate(labels, p1res, p2res, p1cells, in_use)
    rows = {}
    for oid in sub.get("target", []):
        tab = (p2res.get(oid) or {}).get("table")
        c = cls[oid]
        lab = labels[oid]
        ref = 0.5 * X_MM
        if tab is not None:
            with open(os.path.join(ctx_dir, oid + ".pkl"), "rb") as f:
                q95 = pickle.load(f)["field"]["q95"]
            ref = max(0.5 * X_MM, q95 or 0.0)
        rows[oid] = {"census_index": lab["census_index"], "census_key": lab["census_key"], "class": c,
                     "reading": at.reading(c, g),
                     "table": tab, "p1": p1cells.get(oid, "not evaluable"),
                     "p2": (p2res.get(oid) or {}).get("p2_cell", "not evaluable"),
                     "cell": at.terminal_cell(p1cells.get(oid, "not evaluable"),
                                              (p2res.get(oid) or {}).get("p2_cell", "not evaluable"),
                                              g["P1_usable"], g["P2_usable"]),
                     "eligible": bool(tab is not None and at.eligible(c, g, p1cells.get(oid), (p2res.get(oid) or {})
                                                                      .get("p2_cell"), tab, in_use, ref))}
    write_json(os.path.join(root, "T025_results.json"),
               {"token": token.as_dict(), "tables_blind_sha256": h_blind, "checks_in_use": in_use, "shares": shares,
                "run_informative": at.run_informative(g),
                "gates": g, "classes": cls, "subsets": sub, "targets": rows, "p1": p1cells})
    for line in summary_lines(sub, cls, g, in_use, shares):
        print(line)
    print("eligible: %d; tables_blind sha256 %s; %.0f s" % (sum(1 for r in rows.values() if r["eligible"]), h_blind,
                                                          time.time() - t0))


def steps_selftest():
    """The steps reader in use (tier2.read_steps, as T023) on a synthetic file: lines dated 2019 or later skipped."""
    import tempfile
    lines = (b" ABCD  18DEC31  1  Antenna change\n ABCD  19JAN01  1  Antenna change\n"
             b" ABCD  18JUN15  2  0.5 100 us1234 7.1\n ABCD  20MAR03  2  0.5 100 us9999 7.1\n")
    fd, path = tempfile.mkstemp(suffix=".txt")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(lines)
        with lg.lock_cutoff():                  # the limit in force when T023's load_refs reads the file
            if t2.CUTOFF_MJD != CUTOFF:
                return False
            s1, s2 = t2.read_steps(path)
    finally:
        os.remove(path)
    return (list(s1.get("ABCD", [])) == [CUTOFF - 1] and len(s2.get("ABCD", [])) == 1
            and all(x < CUTOFF for v in (s1, s2) for a in v.values() for x in a))


def gate_selftest():
    """Every format gate against a synthetic file whose post-2018 content must be rejected. Returns {gate: ok}."""
    ok = {"steps": steps_selftest()}
    log = (b"3.1  Receiver Type            : OLD RX\n     Date Installed           : 2005-01-01T00:00Z\n"
           b"     Date Removed             : 2019-03-01T00:00Z\n"
           b"3.2  Receiver Type            : NEW RX\n     Date Installed           : 2019-03-01T00:00Z\n"
           b"     Date Removed             : (CCYY-MM-DDThh:mmZ)\n"
           b"10.1 Date                     : 2020-01-01/2020-02-01\n     Event                    : later\n")
    blocks, c = at.igs_log_blocks(log)
    ok["igs_logs"] = (c == {"kept": 1, "discarded": 2} and blocks[0]["end"] is None
                      and all(b["start"] < at.LOCK_MJD for b in blocks))
    neu = (b"# header with a model fitted on later data 2020.0 1.0\n"
           b"2018.9986   0.00100   0.00200   0.00300  0.00110  0.00120  0.00450\n"
           b"2019.0014   0.00100   0.00200   0.00300  0.00110  0.00120  0.00450\n")
    t, e, n, c = at.neu_lines(neu)
    ok["sopac_neu"] = (len(t) == 1 and int(t[0]) == at.LOCK_MJD - 1 and c["rejected_lock"] == 1 and c["header"] == 1
                       and abs(e[0] - 2.0) < 1e-9 and abs(n[0] - 1.0) < 1e-9)
    # the same file as a raw-series archive member, Unix-compressed (.Z; these bytes decode with gzip -dc too)
    z = bytes.fromhex(NEU_Z_SELFTEST)
    ok["sopac_neu_Z"] = (at.sopac_member_bytes("abcdr.neu.Z", z) == neu
                         and at.sopac_member_bytes("abcdr.neu", neu) == neu
                         and at.sopac_member_bytes("abcdCleanTrend.neu.Z", z) is None
                         and at.sopac_raw_member("abcdr.neu.Z") == ("ABCD", True))
    # ... and as the archive in use stores it: a ZIP archive with one deflated entry under the .Z name
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("abcdr.neu", neu)
    t2_, e2, n2, c2 = at.neu_lines(at.sopac_member_bytes("abcdr.neu.Z", buf.getvalue()))
    ok["sopac_neu_zip"] = (len(t2_) == 1 and int(t2_[0]) < at.LOCK_MJD and c2["rejected_lock"] == 1
                           and abs(e2[0] - 2.0) < 1e-9 and abs(n2[0] - 1.0) < 1e-9)
    return ok


NEU_Z_SELFTEST = (
    "1f9d902340a02913864c193920eea4a183064418106dde186403c2cc423a65c88078e306049b3018119201f950060c93"
    "2e608088915281c918385ce4c881c306889b3052c2880143254e9d267d82c8d97346cf9f3d63f044bad324531a3560b8"
    "dc9943670c1a37875a3dca346856a2308cfa04ab74ac55a75a7b42950a")


def _fmt_list(v, fmt="%.2f"):
    return "/".join("n/a" if x is None or not np.isfinite(x) else fmt % x for x in v)


def probe_sopac(tar):
    """Format probe of the second solution: counts and aggregates over all raw-series members, through the same
    member rule, decoder and line gate as the run. No station, value or date of a single row is printed."""
    gen, c = sopac_members(tar)
    frac = collections.Counter()
    years, steps, sig = [], [], []
    dup = 0
    names = collections.Counter()
    for name, text in gen:
        s = at.neu_format_stats(text)
        c.update(s["counts"])
        frac.update(s["frac_digits"])
        dup += s["dup_dates"]
        c["date_order"] += int(not s["date_order_ok"])
        if s["counts"]["kept"]:
            names[name] += 1
            years += [s["year_min"], s["year_max"]]
        if s["step_med"] is not None:
            steps.append(s["step_med"])
            sig.append(s["sig_med"])
    c["stations"] = sum(1 for v in names.values() if v == 1)
    c["ambiguous"] = sum(1 for v in names.values() if v > 1)
    dated = c["kept"] + c["rejected_lock"] + c["other"]
    lines = ["second solution: members %d (compressed %d) excluded by name %d decode errors %d; stations %d "
             "ambiguous %d" % (c["members"], c["compressed"], c["excluded_name"], c["decode_error"], c["stations"],
                               c["ambiguous"]),
             "rows: kept %d rejected_lock %d header %d other %d; kept share of dated rows %.4f, other share %.6f"
             % (c["kept"], c["rejected_lock"], c["header"], c["other"],
                c["kept"] / dated if dated else float("nan"), c["other"] / dated if dated else float("nan"))]
    if c["kept"]:
        lines.append("kept rows: year range %d-%d; fraction digits of the decimal year %s; rows sharing a date "
                     "with an earlier row %d; members with repeated or decreasing dates %d"
                     % (min(years), max(years), ", ".join("%d:%d" % kv for kv in sorted(frac.items())), dup,
                        c["date_order"]))
    st = np.asarray(steps, float).reshape(-1, 3)
    sg = np.asarray(sig, float).reshape(-1, 3)
    if len(st):
        mst, msg = np.median(st, axis=0), np.median(sg, axis=0)
        err = np.errstate(divide="ignore", invalid="ignore")      # ratios of zero changes print as n/a or inf
        err.__enter__()
        lines.append("median over members of the median |day-to-day change| of fields 2/3/4 (x1000): %s "
                     "(members %d); field 4 / mean of fields 2-3: %.2f"
                     % (_fmt_list(mst), len(st), mst[2] / np.mean(mst[:2])))
        lines.append("median over members of the median of fields 5/6/7 (x1000): %s; ratio to the change of "
                     "fields 2/3/4: %s; median over members of the per-member ratio field 4 / fields 2-3 "
                     "change %.2f" % (_fmt_list(msg), _fmt_list(msg / mst),
                                      float(np.median(st[:, 2] / st[:, :2].mean(axis=1)))))
        err.__exit__(None, None, None)
    else:
        lines.append("no member with 10 or more one-day steps")
    why = sopac_stop_reason(c)
    lines.append("availability stop rule (other share max %.4f): %s" % (SOPAC_OTHER_SHARE_MAX,
                                                                       "would stop: " + why if why else "passes"))
    return lines


AXES_START_MJD = 55197            # 2010-01-01
AXES_MAX_STATIONS = 50
AXES_MIN_PAIRS = 100


def _ranks(x):
    """Average ranks (ties share the mean rank), for a Spearman correlation."""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), float)
    r[order] = np.arange(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return r


def _spearman(a, b):
    ra, rb = _ranks(np.asarray(a, float)), _ranks(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def probe_axes(tar, loader=None):
    """Which NGL component fields 2 and 3 of the second solution follow. For the first AXES_MAX_STATIONS station
    names (alphabetical) with a single raw-series member and an NGL series, Spearman correlation of the
    day-to-day changes on common consecutive days from 2010-01-01 to 2018-12-31 (SOPAC through the line gate,
    NGL through lock.load_station_prelock), at least AXES_MIN_PAIRS pairs. Returns the medians over stations of
    corr(f2, N), corr(f2, E), corr(f3, N), corr(f3, E) and the station count; nothing per station."""
    loader = loader or lock.load_station_prelock
    gen, _ = sopac_members(tar)
    by = collections.defaultdict(list)
    for name, text in gen:
        t, f3, f2, _c = at.neu_lines(text)          # neu_lines returns (mjd, field 3, field 2, counts)
        if len(t):
            by[name].append((t, f2, f3))
    rows = []
    for name in sorted(k for k, v in by.items() if len(v) == 1):
        if len(rows) >= AXES_MAX_STATIONS:
            break
        try:
            arr, _m = loader(name, start=AXES_START_MJD)
        except (FileNotFoundError, OSError):
            continue
        t, f2, f3 = by[name][0]
        sel = t >= AXES_START_MJD
        t, f2, f3 = t[sel], f2[sel], f3[sel]
        common, i_s, i_n = np.intersect1d(t, np.asarray(arr["mjd"], np.int64), return_indices=True)
        if len(common) < 2:
            continue
        one = np.diff(common) == 1
        if one.sum() < AXES_MIN_PAIRS:
            continue
        d = {k: np.diff(np.asarray(v, float)[i])[one] for k, v, i in
             (("f2", f2, i_s), ("f3", f3, i_s), ("N", arr["north"], i_n), ("E", arr["east"], i_n))}
        rows.append([_spearman(d["f2"], d["N"]), _spearman(d["f2"], d["E"]),
                     _spearman(d["f3"], d["N"]), _spearman(d["f3"], d["E"])])
    a = np.asarray(rows, float).reshape(-1, 4)
    med = [float(np.nanmedian(a[:, k])) if len(a) else float("nan") for k in range(4)]
    return {"f2_N": med[0], "f2_E": med[1], "f3_N": med[2], "f3_E": med[3], "stations": len(a)}


def cmd_probe(a):
    ok = gate_selftest()
    print("gate tests: %s" % ", ".join("%s=%s" % (k, "pass" if v else "FAIL") for k, v in sorted(ok.items())))
    tar = os.path.join(RAW_ROOT, "sopac", SOPAC_URL.rsplit("/", 1)[1])
    if os.path.exists(tar):
        for line in probe_sopac(tar):
            print(line)
        ax = probe_axes(tar)
        print("axes: median Spearman correlation of day-to-day changes with NGL 2010-2018 (stations %d): "
              "f2~N %.2f f2~E %.2f f3~N %.2f f3~E %.2f" % (ax["stations"], ax["f2_N"], ax["f2_E"], ax["f3_N"],
                                                           ax["f3_E"]))
    else:
        print("second solution: not downloaded")
    d = os.path.join(RAW_ROOT, "igs_logs")
    if os.path.isdir(d):
        c = collections.Counter()
        for name in os.listdir(d):
            if name.endswith(".log"):
                with open(os.path.join(d, name), "rb") as f:
                    c.update(at.igs_log_blocks(f.read())[1])
                c["files"] += 1
        print("site logs: files %d blocks kept %d discarded %d" % (c["files"], c["kept"], c["discarded"]))
    else:
        print("site logs: not downloaded")


def synthetic_field(rng, n_sites=40):
    """A synthetic offset field (no data) for timing and tests."""
    lat = 35.0 + rng.uniform(-1.0, 1.0, n_sites)
    lon = 139.0 + rng.uniform(-1.0, 1.0, n_sites)
    st_vec = {"S%03d" % i: (float(rng.normal(0, 2)), float(rng.normal(0, 2))) for i in range(n_sites)}
    for i in range(3):
        st_vec["S%03d" % i] = (25.0 + i, -5.0)
    site_of = {"S%03d" % i: i for i in range(n_sites)}
    sigma = {i: (2.0, 2.0) for i in range(n_sites)}
    return at.make_field(st_vec, site_of, sigma, lat, lon)


def cmd_smoke(a):
    """Timing and error counts on development tile b18_003 (episodes and shifted copies with synthetic steps)
    and on a synthetic P1 field. Nothing from the census, the injections or the comparison sets is read."""
    root = a.root or TMP_ROOT
    if not os.path.abspath(root).lower().startswith(os.path.abspath(TMP_ROOT).lower()):
        raise lk.GateError("smoke output must lie under %s" % TMP_ROOT)
    design = T22.load_design()
    tid = a.tile or SMOKE_TILE
    if tid not in T23.development_tiles(design):
        raise lk.GateError("the T025 smoke runs only on a development tile")
    ctx_dir = os.path.join(root, "ctx")
    os.makedirs(ctx_dir, exist_ok=True)
    t0 = time.time()
    st = T23.load_stations()
    tab = T23._load(lg.TILE_FILE)["tiles"]
    windows = T23.episode_windows([tid], tab, st)
    cat = T23._load(T23.RESULTS_T021)["evaluation"]["catalogue"]
    idx = T23.select_steps_1_3(cat, {tid: "dev"}, windows)[:a.n]
    T23._init_worker(True)
    refs = T23._W["refs"]
    specs = []
    for i in idx:
        d = cat[i]
        specs.append({"kind": "census", "d": d, "key": list(T23.episode_key(d)), "oid": "smoke_%d_e" % len(specs)})
        mask = footprint_mask(d, refs)
        usable = off.usable_null_starts(lg.footprint_window(d, refs.spans), d["lo"], mask, CUTOFF)
        if usable:
            s = off.draw_days(usable, seed_rng("smoke", i), 1)[0]
            dd = shifted(d, float(s) - float(d["lo"]))
            m2 = (mask[0] + int(round(s - d["lo"])), mask[1] + int(round(s - d["lo"])))
            ov = overlay_for("C_b", dd, m2, st, seed_rng("smoke_overlay", i))
            specs.append({"kind": "shift", "d": dd, "key": ["item", "smoke_%d" % len(specs)],
                          "overlay": ov, "oid": "smoke_%d_c" % len(specs)})
    timing = {"pass1": [], "pass2": [], "p1": []}
    errors = collections.Counter()
    for sp in specs:
        t = time.time()
        r = _pass1_task((sp["oid"], sp, (sp["oid"],), ctx_dir, os.path.join(root, "nometa")))
        timing["pass1"].append(time.time() - t)
        if r.get("failed"):
            errors["pass1"] += 1
            continue
        if not r.get("relevant"):
            continue
        t = time.time()
        r2 = _pass2_task((sp["oid"], sp, (sp["oid"],), ctx_dir, os.path.join(root, "nometa")))
        timing["pass2"].append(time.time() - t)
        if r2.get("failed"):
            errors["pass2"] += 1
            continue
        t = time.time()
        r3 = _p1_task((sp["oid"], None, (sp["oid"],), ctx_dir, at.ALL_CHECKS))
        timing["p1"].append(time.time() - t)
        if r3.get("error"):
            errors["p1"] += 1
    f = synthetic_field(seed_rng("smoke_field"))
    keep = {"field": f, "available": {"P1": True}}
    t = time.time()
    x = p1_inputs(keep, {c: at.empty_removal() for c in at.A_CHECKS}, at.ALL_CHECKS, {})
    at.p1_test(*x, seed_rng("smoke_p1"))
    t_syn = time.time() - t
    write_json(os.path.join(root, "smoke.json"), {"tile": tid, "items": len(specs), "seconds": timing,
                                                  "errors": dict(errors), "seconds_p1_synthetic_40_sites": t_syn})
    print("smoke tile %s: %d items, %.0f s total" % (tid, len(specs), time.time() - t0))
    for k, v in timing.items():
        print("seconds %s: %s" % (k, ", ".join("%.1f" % x for x in v) or "-"))
    print("P1 on a synthetic 40-site field: %.1f s" % t_syn)
    print("errors: %s" % (dict(errors) or "none"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("availability", "run"):
        c = sub.add_parser(name)
        c.add_argument("--root")
        c.add_argument("--workers", type=int, default=WORKERS)
    b = sub.add_parser("bind")
    b.add_argument("--root")
    b.add_argument("--out")
    sub.add_parser("probe")
    s = sub.add_parser("smoke")
    s.add_argument("--root")
    s.add_argument("--tile")
    s.add_argument("--n", type=int, default=1)
    i = sub.add_parser("inputs")
    i.add_argument("--out")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    {"availability": cmd_availability, "bind": cmd_bind, "run": cmd_run, "probe": cmd_probe, "smoke": cmd_smoke,
     "inputs": cmd_inputs}[a.cmd](a)


if __name__ == "__main__":
    main()
