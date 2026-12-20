"""T024. inputs and smoke never access station or catalogue files.
Only run may obtain a gate token and call load_station_prelock(end=58484).
"""

import os

for variable in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv
from datetime import date
import functools
from hashlib import sha256
import io
from itertools import product
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import pickle
import platform
import runpy
import sqlite3
import sys
import tempfile
import time
import traceback
from unittest.mock import patch

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from faultline import io_ngl, lock, lineb_look as gate
from faultline import colocated as c, colocated_null as null, colocated_recovery as rec

K = c.SETTINGS
BASE = Path("D:/Faultline")
INV = BASE / "derived/coloc"
RUN = BASE / "runs/T024"
CONFIG = ROOT / "experiments/T024"
REG = "prereg/T024_colocated_differences.md"
INPUTS = "prereg/T024_inputs.json"
MANIFEST = BASE / "raw/ngl/manifest.csv"
FILES = [
    REG,
    "scripts/lineC_T024.py",
    "scripts/coloc_inventory.py",
    "scripts/lineC_T024_code2.py",
    "tests/test_lineC_T024.py",
    "experiments/T024/config.json",
    "experiments/T024/design.json",
]
DRY = [
    [109, 78, 109, 180, 83, 308301],
    [422, 257, 531, 723, 322, 1749908],
    [159, 83, 690, 870, 377, 2209248],
    [238, 133, 928, 1152, 491, 2760847],
    [1683, 713, 2611, 2804, 1105, 7619435],
]
INVENTORY = {
    "inventory.json": "2af6612e61b93e948bcb2da42a9d795ffc6e5aa9e1ddf2c5566c37067745ee8f",
    "pairs.csv": "fd4989b30fc5ebd70d831617c8984735ad12a9d5931f1641600b683f915d7700",
}
PROJECTIONS = [
    "51c1018d67cc3954f9c5f5efb7fcba3e80d7d8494445ef8acaf4965a27ca9c6c",
    "0efc322154f97fe34ccfd59dcae2938482937ac08a1c35ba9acd540dce9b5057",
    "f9625584e060db7de9587800f1b4fff43052a0bc746bfce0a3fd0a70c0013795",
]


def require(test, reason):
    if not test:
        raise gate.GateError(reason)


def as_json(x):
    if isinstance(x, dict):
        return {str(k): as_json(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [as_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return as_json(x.tolist())
    if isinstance(x, np.generic):
        return as_json(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    if hasattr(x, "__dataclass_fields__"):
        return as_json(vars(x))
    return x


def write(path, x, journal=None):
    data = (
        json.dumps(
            as_json(x),
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            indent=None if path.name == "design.json" else 2,
        ).encode()
        + b"\n"
    )
    digest = sha256(data).hexdigest()
    if journal:
        journal.seal(path.stem, digest)
        if path.exists():
            require(binding(path) == digest, "published output differs: " + path.name)
            return digest
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.replace(path)
    return digest


def read(path):
    return json.loads(path.read_bytes())


def binding(path):
    return gate.sha256_file(str(path))


def metadata():
    """Recreate both outputs in isolation. Never replace the frozen roster on mismatch."""
    require(__debug__ and K["end"] == lock.LOCK_MJD == 58484, "lock or disabled assertions")
    require(all(binding(INV / k) == v for k, v in INVENTORY.items()), "inventory mismatch")
    original = Path.open
    with tempfile.TemporaryDirectory() as tmp:

        def redirect(path, *args, **kwargs):
            if path.parent == INV and path.name in INVENTORY:
                path = Path(tmp) / path.name
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", redirect), redirect_stdout(io.StringIO()):
            data = runpy.run_path(str(ROOT / "scripts/coloc_inventory.py"))
        for k, v in INVENTORY.items():
            require(binding(Path(tmp) / k) == v, "regenerated " + k)
    eq = runpy.run_path(str(ROOT / "scripts/lineC_T024_code2.py"))
    result = data["result"]
    require(
        [result["station_projection_sha256"], result["equipment_projection_sha256"], eq["sha256"]]
        == PROJECTIONS,
        "metadata projection discrepancy",
    )
    require(
        [len(data["stations"]), len(data["names"]), len(data["logs"]), len(eq["rows"]), len(eq["dates"])]
        == [19493, 15192, 13120, 85748, 70670],
        "projection count",
    )
    pairs = data["pairs"]
    edges = [
        c.Edge(
            (p["a"], p["b"]),
            p["site_5000"],
            p["m"],
            io_ngl.date_to_mjd(p["start"]),
            io_ngl.date_to_mjd(p["stop"]) + 1,
            p["changes"],
        )
        for p in pairs
    ]
    require(len({e.ids for e in edges}) == len(edges) == DRY[-1][2], "edge identity")
    for b, row in zip(K["bands"], DRY):
        group = [e for e in edges if e.band == b]
        cumulative = [p for p in pairs if c.band(p["m"]) <= b]
        comp = data["components"](cumulative)
        require(
            [
                len(group),
                len({e.site for e in group}),
                len(cumulative),
                len(comp),
                len(set(comp.values())),
                sum(p["span_days"] for p in cumulative),
            ]
            == row,
            "dry " + b,
        )
    require(
        sum(e.m == 0 for e in edges) == 2
        and result["radii"][5000]["elapsed_1096"] == 2609
        and min(e.hi - e.lo for e in edges) >= K["days"]
        and result["radii"][300]["change"] == {"A": 44, "R": 169, "AR": 134, "-": 343},
        "span or change",
    )
    ids = sorted({s for e in edges for s in e.ids})
    sources = {}
    with MANIFEST.open(newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if "/IGS20/tenv3/IGS20/" in r["url"] and r["status"] == "ok":
                sources[Path(r["url"]).stem] = r["sha256"]
    require(not set(ids) - sources.keys(), str(sorted(set(ids) - sources.keys())))
    work, quake = defaultdict(lambda: defaultdict(set)), defaultdict(list)
    for s, t, k in data["logs"]:
        work[s][io_ngl.date_to_mjd(t)].add(
            "A" if k.lower() in data["ant"] else "R" if k.lower() in data["rec"] else "other"
        )
    for s, t in eq["dates"]:
        quake[s].append(io_ngl.date_to_mjd(date.fromisoformat(t)))
    meta = {}
    for s in ids:
        lat, lon, l, r = data["stations"][s]
        jobs = {t: "other" if "other" in v else "".join(sorted(v)) for t, v in work[s].items()}
        meta[s] = (lat, lon, io_ngl.date_to_mjd(l), io_ngl.date_to_mjd(r), jobs, tuple(quake[s]), sources[s])
    return edges, meta


def load(token, name, info):
    # Sole observational entry. No access to raw station files or catalogues.
    # load_station_prelock uses io_ngl.safe_file_name even for COM1 etc.
    require(isinstance(token, gate.GateToken) and token._ok, "no registration")
    lat, lon, l, r, work, quake, digest = info
    arrays, m = lock.load_station_prelock(name, end=58484)
    if m.get("lock_end_mjd") != 58484:
        raise lock.LockViolation(name)
    d = arrays["mjd"]
    require(
        m.get("station") == name
        and m.get("source_sha256") == digest
        and m.get("parser_version") == io_ngl.PARSER_VERSION
        and len(d)
        and (d[0], d[-1]) == (l, r),
        "source or span discrepancy " + name,
    )
    return c.Station(
        name,
        c.frame(lat, lon),
        d,
        np.column_stack([arrays[k] for k in ("east", "north", "up")]),
        np.column_stack([arrays["sig_" + k] for k in "enu"]),
        arrays["ant_height"],
        arrays["bad_sigma"],
        work,
        quake,
    )


def synthetic(name, info):
    lat, lon, l, r = info[:4]
    random = c.rng("synthetic", K["synthetic_seed"], name)
    d = np.arange(l, r + 1)
    n = len(d)
    x = random.normal(0, K["noise_mm"], (n, 3))
    idx = random.choice(n, round(n * K["outliers"]), replace=False)
    x[idx] += random.normal(0, K["outlier_mm"], (len(idx), 3))
    events = sorted(random.choice(n, round(n / (K["plant_years"] * K["year"])), replace=False))
    work = {}
    for i in events:
        x[i:, random.integers(3)] += random.uniform(*K["plant_mm"])
        work[int(d[i])] = "A"
    bad = np.zeros(n, bool)
    bad[random.choice(n, round(n * K["gaps"]), replace=False)] = True
    return c.Station(name, c.frame(lat, lon), d, x / 1000, np.full((n, 3), 0.001), np.zeros(n), bad, work, ())


def synthetic_roster(edges, meta):
    names = {s: "SYN%05d" % i for i, s in enumerate(sorted(meta))}
    return (
        [c.Edge(tuple(names[s] for s in e.ids), names[e.site], e.m, e.lo, e.hi) for e in edges],
        {names[s]: v[:4] for s, v in meta.items()},
    )


def smoke_station(token, name, info):
    """Three generated comparisons with a missing flank, a ramp and a fitted step."""
    d = np.arange(50000, 51500)
    x = c.rng("smoke", name).normal(0, 0.0003, (len(d), 3))
    bad = np.zeros(len(d), bool)
    work = {}
    if name in ("A0", "A2"):
        x[750:, 0] += 0.016
        work[50750] = "A"
    if name == "B0":
        bad[720:730] = True
    if name == "A1":
        x[:, 1] += 0.008 * np.clip((d - 50400) / 30, 0, 1)
    return c.Station(name, c.frame(*info), d, x, np.full_like(x, 0.001), np.zeros(len(d)), bad, work, ())


def smoke(directory):
    edges = [c.Edge(("A%d" % i, "B%d" % i), "A%d" % i, 17, 50000, 51500) for i in range(3)]
    meta = {s: (40, i + j * 0.0002) for i, e in enumerate(edges) for j, s in enumerate(e.ids)}
    journal = Journal(directory / "tasks.sqlite", {"synthetic": True})
    pool = Pool(journal, timeout=K["timing_limit"])

    def save(name, value):
        write(directory / (name + ".json"), value, journal)

    try:
        with patch.dict(K, trials=1, boot=2):
            execute(pool, None, edges, meta, save, loader=smoke_station)
        require(not journal.failures(), str(journal.failures()[:1]))
        u = read(directory / "calibration.json")["cutoff"]
        require(isinstance(u, (int, float)) and 0 < u < 8, "synthetic calibration")
        return u
    finally:
        pool.close()
        journal.db.close()


def worker(pipe):
    fn = None
    pipe.send("ready")
    while True:
        task = pipe.recv()
        if task is None:
            return
        new_fn, args = task
        if new_fn is not None:
            fn = new_fn
        try:
            result = fn(*args)
            pipe.send((result, None))
        except BaseException as exc:
            status = (
                "stop"
                if isinstance(exc, (lock.LockViolation, gate.GateError))
                else "integrity"
                if isinstance(exc, rec.IntegrityError)
                else "failed"
            )
            pipe.send((None, (status, traceback.format_exc())))


class Journal:
    """Atomic starts before dispatch, checked completions, no resubmission of starts."""

    def __init__(self, path, token):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS jobs (stage TEXT, k TEXT, value BLOB, digest TEXT, "
            "error TEXT, seconds REAL, PRIMARY KEY(stage,k))"
        )
        self.seal("registration", token)
        self.db.execute("UPDATE jobs SET error='interrupted' WHERE digest IS NULL AND error IS NULL")
        self.db.commit()
        bad = self.db.execute("SELECT stage,k,error FROM jobs WHERE error LIKE 'stop%'").fetchone()
        require(not bad, str(bad))

    def seal(self, key, value):
        digest = sha256(json.dumps(as_json(value), sort_keys=True).encode()).hexdigest()
        row = self.db.execute("SELECT digest FROM jobs WHERE stage='sealed' AND k=?", (key,)).fetchone()
        if row:
            require(row[0] == digest, "changed schedule or binding " + key)
        else:
            self.db.execute("INSERT INTO jobs VALUES ('sealed',?,NULL,?,NULL,0)", (key, digest))
            self.db.commit()

    def get(self, stage, k):
        row = self.db.execute(
            "SELECT value,digest,error FROM jobs WHERE stage=? AND k=?", (stage, str(k))
        ).fetchone()
        if not row:
            return False, None
        raw, digest, error = row
        if error:
            return True, None
        if raw is None or sha256(raw).hexdigest() != digest:
            self.finish(stage, k, None, "corrupt completion", 0)
            return True, None
        return True, pickle.loads(raw)

    def start(self, stage, k):
        self.db.execute("INSERT INTO jobs(stage,k) VALUES (?,?)", (stage, str(k)))
        self.db.commit()

    def finish(self, stage, k, value, error, seconds):
        raw = pickle.dumps(value, protocol=5)
        self.db.execute(
            "UPDATE jobs SET value=?,digest=?,error=?,seconds=? WHERE stage=? AND k=?",
            (raw, sha256(raw).hexdigest(), error, seconds, stage, str(k)),
        )
        self.db.commit()

    def failures(self):
        return self.db.execute("SELECT stage,k,error FROM jobs WHERE error IS NOT NULL").fetchall()


class Pool:
    def __init__(self, journal=None, workers=K["workers"], timeout=K["timeout"]):
        self.journal, self.timeout = journal, timeout
        self.slots = {}
        self.times = defaultdict(list)
        self.errors = []
        for _ in range(workers):
            self.spawn()

    def spawn(self):
        pipe, child = mp.Pipe()
        p = mp.Process(target=worker, args=(child,), daemon=True)
        p.start()
        child.close()
        self.slots[pipe] = [p, "starting", time.monotonic()]

    def close(self):
        for pipe, (p, _, _) in self.slots.items():
            if p.is_alive():
                p.terminate()
            p.join()
            pipe.close()

    def map(self, stage, fn, tasks):
        # Send the callable (including any bound remote index) only on each
        # pipe's first task in this map. Replacement workers get fresh pipes.
        initialized = set()
        stream = iter(tasks)
        journal = self.journal
        done, seen = {}, set()
        exhausted = False
        while not exhausted or any(isinstance(v[1], tuple) for v in self.slots.values()):
            for pipe, slot in list(self.slots.items()):
                p, state, start = slot
                if state == "starting" and pipe.poll() and p.is_alive():
                    require(pipe.recv() == "ready", "worker startup")
                    slot[1] = state = None
                if state is None and not exhausted:
                    while True:
                        task = next(stream, None)
                        if task is None:
                            exhausted = True
                            break
                        key, args = task
                        require(str(key) not in seen, "duplicate key")
                        seen.add(str(key))
                        if journal:
                            found, value = journal.get(stage, key)
                            if found:
                                done[key] = value
                                continue
                            journal.start(stage, key)
                        slot[1], slot[2] = (key,), time.monotonic()
                        try:
                            pipe.send((None if pipe in initialized else fn, args))
                            initialized.add(pipe)
                        except (OSError, EOFError):
                            p.terminate()
                        break
                state = slot[1]
                if not isinstance(state, tuple):
                    if not p.is_alive():
                        raise RuntimeError("worker failed to start")
                    continue
                (key,) = state
                elapsed = time.monotonic() - slot[2]
                dead = elapsed >= self.timeout or not p.is_alive()
                value = err = None
                if not dead:
                    try:
                        if not pipe.poll():
                            continue
                        value, err = pipe.recv()
                    except (EOFError, OSError):
                        dead = True
                elapsed = time.monotonic() - slot[2]
                if dead or elapsed >= self.timeout:
                    value = None
                    err = ("failed", "timeout" if elapsed >= self.timeout else "dead worker")
                    p.terminate()
                    p.join()
                    pipe.close()
                    del self.slots[pipe]
                    self.spawn()
                slot[1] = None
                done[key] = value
                self.times[stage].append(elapsed)
                reason = " ".join(err) if err else None
                if journal:
                    journal.finish(stage, key, value, reason, elapsed)
                if err:
                    self.errors.append((stage, key, reason))
                    require(err[0] != "stop", reason)
            if not exhausted and any(v[1] is None for v in self.slots.values()):
                continue
            if self.slots and (not exhausted or len(done) < len(seen)):
                try:
                    wait(list(self.slots), timeout=min(0.05, self.timeout))
                except (EOFError, OSError):
                    continue
        if journal:
            saved = {k for (k,) in journal.db.execute("SELECT k FROM jobs WHERE stage=?", (stage,))}
            require(seen == saved, "unknown or missing key in " + stage)
        require(len(done) == len(seen), "missing completion")
        return {k: done[k] for k in sorted(done)}


def subset(stations, edges):
    return {s: stations[s] for s in sorted({s for e in edges for s in e.ids})}


def pair_steps(p, stations, selected=None, threshold=None):
    dates, candidates = c.nominal(p, stations)
    if selected is None:
        return candidates
    scale, v = c.step_search(p, dates)
    if threshold is None:
        return {key: c.match(p, key[1], key[0], row["partner"], dates, scale) for key, row in selected.items()}
    return c.diagnostics(p, stations, dates, scale, v, threshold[0])


def site_task(model, stations, site, i, scans, bound):
    sims, lost = null.simulate(model, stations, site, i, scans)
    stats = null.diagnostics(sims)
    maximum = max((max(v) for (_, k), v in stats.items() if k == "max"), default=None)
    hits = [(p.edge.ids, p.edge.band, list(c.crossings(p, bound))) for p in sims] if bound is not None else sims
    return stats, maximum, hits, lost


def trial_task(remote, key, where, p, stations, u, baseline):
    return rec.trial(key, where, p, stations, u, remote, baseline)


def machine():
    return dict(
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        processor=platform.processor(),
        platform=platform.platform(),
        cpu_count=os.cpu_count(),
        blas=np.__config__.CONFIG["Build Dependencies"]["blas"]["version"],
        parser=io_ngl.PARSER_VERSION,
        product="NGL IGS20 final daily",
    )


def sample(groups, n):
    return [groups[i] for i in np.linspace(0, len(groups) - 1, min(len(groups), n), dtype=int)]


def screen_passes():
    return [(1, d) for d in [0, *K["durations"]]] + [(m, 0) for m in K["multipliers"][1:]]


def dense_context(edges, stations, n):
    """Stress the five-day lookup with generated onsets inside synthetic spans."""
    random = c.rng("remote", K["synthetic_seed"])
    pairs = [e for e in edges if e.band != "B0"]
    mids = [c.midpoint(*(stations[s].axes for s in e.ids))[2] for e in pairs]
    pair = random.integers(len(pairs), size=n)
    days = random.integers(np.array([e.lo for e in pairs])[pair], np.array([e.hi for e in pairs])[pair])
    components = random.integers(3, size=n)
    return c.remote_index(
        (pairs[i].site, mids[i], int(t), int(component))
        for i, t, component in zip(pair, days, components)
    )


def timing(edges, meta):
    """Time every class on generated positions, retaining all network masks in the digest."""
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        u = smoke(Path(tmp))
    smoke_s = time.perf_counter() - start
    edges, meta = synthetic_roster(edges, meta)
    pool = Pool(timeout=K["timing_limit"])
    try:
        bysite = defaultdict(list)
        for e in edges:
            if e.band != "B0":
                bysite[e.site].append(e)
        # Sample across span and site size, keeping dense shared-endpoint sites
        # in their own stratum for the projection.
        ordinary = sorted(
            (s for s in bysite if len(bysite[s]) <= 10), key=lambda s: sum(e.hi - e.lo for e in bysite[s])
        )
        dense = sorted(set(bysite) - set(ordinary), key=lambda s: len(bysite[s]))
        chosen = sample(ordinary, 24) + sample(dense, 4)
        sample_edges = [e for s in chosen for e in bysite[s]]
        stations = pool.map("load", synthetic, ((s, (s, m)) for s, m in meta.items()))
        require(not pool.errors, str(pool.errors[:1]))
        network = sha256()
        for name, s in sorted(stations.items()):
            network.update(
                name.encode() + s.d.tobytes() + s.bad.tobytes() + s.x.tobytes() + str(s.work).encode()
            )

        def ends(e):
            return subset(stations, [e])

        scans = pool.map("pair", c.scan, ((e.ids, (e, ends(e))) for e in sample_edges))
        require(not pool.errors, str(pool.errors[:1]))
        valid = [p for p in scans.values() if p.R is not None]
        require(valid, "no fitted pairs")
        groups = defaultdict(list)
        for p in valid:
            if len(p.exposure()):
                groups[p.edge.site].append(p)

        def site(s):
            return subset(stations, [p.edge for p in groups[s]])

        for suffix, roster in [("", ordinary), ("_dense", dense)]:
            active = sorted(set(roster) & groups.keys())
            models = pool.map("noise" + suffix, null.noise, ((s, (site(s), stations[s].axes)) for s in active))
            pool.map(
                "null" + suffix,
                site_task,
                (((s, i), (models[s], site(s), s, i, groups[s], u)) for s in active for i in (1, 2)),
            )
        valid = sample(sorted(valid, key=lambda p: len(p.d)), 48)
        require(not pool.errors, str(pool.errors[:1]))
        pool.map("shift", null.stress, ((p.edge.ids, (p, ends(p.edge))) for p in valid))
        pool.map("floor", pair_steps, ((p.edge.ids, (p, ends(p.edge), {}, (u,))) for p in valid))

        def comparisons():
            for p in valid:
                st = ends(p.edge)
                _, rows = c.nominal(p, st)
                yield p.edge.ids, (p, st, {k: v for k, v in rows.items() if c.choose([v])})

        pool.map("matching", pair_steps, comparisons())
        index_start = time.perf_counter()
        remote = dense_context(edges, stations, 1_000_000)
        index_s = time.perf_counter() - index_start
        frame, _ = rec.placements(valid)
        placed = [(k, v) for k, v in frame.items() if v]
        jobs, checks, controls = [], [], []
        for n, (k, v) in enumerate(sample(placed, 50)):
            p = scans[v["ids"]]
            st = ends(p.edge)
            groups0 = c.episodes(c.crossings(p, u))
            rows = [c.assess(p, g, st, u, remote) for g in groups0]
            arm, A = (
                [("ramp", x) for x in K["ladder"]] * 2
                + [("step", x) for x in K["control_ladder"]]
                + [("spike", x) for x in K["control_ladder"]]
                + [("equal", K["equal"]), ("dropout", 0), ("zero", 0)]
            )[n % 25]
            key = (*k, arm, K["orientations"][n % 2], A)
            jobs.append((n, (key, v, p, st, u, rec.fingerprint(p, rows))))
            changed, _, _ = rec.perturb(p, st, v, *key[3:])
            q = c.scan(p.edge, changed, p.family())
            for g in c.episodes(c.crossings(q, u)):
                checks.append((len(checks), (q, g, changed, u)))
            t = next((t for s in st.values() for t in s.work if p.edge.lo <= t < p.edge.hi), v["t"])
            controls.append((n, (p, st, t, u)))
        pool.map("trial", functools.partial(trial_task, remote), jobs)
        assessments = pool.map("episode", functools.partial(c.assess, remote=remote), checks)
        require(all(v and c.outcome(v)[0] for v in assessments.values()), "synthetic attribution failure")
        pool.map("logged", rec.logged_control, controls)

        def bootstrap_tasks():
            for i, (table, cell) in enumerate(boot_cells(), 1):
                roster = sorted({e.site for e in edges if e.band == cell[0]})
                if table == "A":
                    values = {s: [1.0] for s in roster}
                    example = {name: values for name in ["R", "raw", "Y", "adjusted", "epoch", "change"]}
                elif table == "B":
                    example = [(s, "A", np.ones(K["shams"]), np.zeros(K["shams"])) for s in roster]
                elif table == "E":
                    example = {s: np.array([1.0, 1.0, 1000.0]) for s in roster}
                else:
                    example = {s: np.ones((2, 7, len(K["ladder"]), 2)) for s in roster[: K["trials"]]}
                yield i, (table, cell, 1, example)

        pool.map("bootstrap", rec.bootstrap, bootstrap_tasks())
        require(not pool.errors, str(pool.errors[:1]))
        # Count actual raw episodes on the generated sample across all passes.
        episode_counts = {
            (m, d): sum(len(c.episodes(c.crossings(p, m * u, d))) for p in scans.values())
            for m, d in screen_passes()
        }
        non_b0_pairs = sum(map(len, bysite.values()))
        expected = dict(
            load=len(meta),
            pair=len(edges),
            floor=len(edges),
            matching=len(edges),
            noise=len(ordinary),
            noise_dense=len(dense),
            null=len(ordinary) * K["repeats"],
            null_dense=len(dense) * K["repeats"],
            trial=len(list(rec.schedule())),
            shift=len(edges),
            episode=round(sum(episode_counts.values()) * non_b0_pairs / len(scans)),
            logged=len(edges),
            bootstrap=len(boot_cells()) * K["boot"],
        )
        stats = {
            k: dict(n=len(v), elapsed_s=sum(v), max_s=max(v), projected_tasks=expected[k])
            for k, v in pool.times.items()
        }
        require(
            stats.keys() == expected.keys() and all(v["max_s"] < K["timing_limit"] for v in stats.values()),
            "incomplete timing " + str(stats),
        )
        passes = len(episode_counts)
        worker_s = sum(v["elapsed_s"] * v["projected_tasks"] / v["n"] for v in stats.values())
        hours = (worker_s / K["workers"] + passes * index_s) / 3600
        return dict(
            smoke=dict(pairs=3, repeats=K["repeats"], trials_per_cell=1, draws=2, cutoff=u, elapsed_s=smoke_s),
            remote=dict(
                crossings=sum(map(len, remote.values())), build_s=index_s, passes=passes,
                sampled_pairs=len(scans), episodes_by_pass=as_json(episode_counts),
            ),
            network_sha256=network.hexdigest(),
            stations=len(meta),
            edges=len(edges),
            workers=K["workers"],
            classes=stats,
            elapsed_s=time.perf_counter() - start,
            estimate_hours=hours,
            assumptions="Episode counts extrapolated from sampled synthetic pairs across all passes. "
            "One logged control per edge. All slots charged as paired trials. "
            "Includes dense context generation and indexing for each pass. "
            "Excludes serial reductions and journal overhead.",
            machine=machine(),
        )
    finally:
        pool.close()


def boot_cells():
    return (
        [("A", (b, c, D)) for b, c, D in product(K["bands"], "ENU", [1, *K["durations"]])]
        + [("B", (b,)) for b in K["bands"]]
        + [
            (k, (b, D))
            for k in ("D", "E")
            for b in K["bands"]
            for D in ([0] if k == "E" else []) + K["durations"]
        ]
    )


def design(edges):
    return dict(
        dry=DRY,
        inventory=INVENTORY,
        edges=[e.ids for e in edges],
        trials=list(rec.schedule()),
        bootstrap_cells=boot_cells(),
        bootstrap_indices=[1, K["boot"]],
        draws=K["boot"],
        repeats=list(range(1, K["repeats"] + 1)),
        seed=K["seed"],
    )


def bindings():
    modules = {}
    for name, m in list(sys.modules.items()):
        if name.split(".")[0] == "faultline" and getattr(m, "__file__", None):
            path = Path(m.__file__).resolve().relative_to(ROOT)
            modules[path.as_posix()] = binding(ROOT / path)
    return dict(
        prereg_sha256=binding(ROOT / REG),
        code_sha256={k: binding(ROOT / k) for k in FILES},
        module_sha256=modules,
        settings=K,
        environment=machine(),
        dry=DRY,
        projections=dict(station_rows=19493, code1_lines=13120, code2_lines=85748, code2_dates=70670),
        files={
            **{(INV / k).as_posix(): binding(INV / k) for k in INVENTORY},
            MANIFEST.as_posix(): binding(MANIFEST),
            (BASE / "derived/station_quality.csv").as_posix(): {"projection_sha256": PROJECTIONS[0]},
            (BASE / "raw/ngl/meta/steps.txt").as_posix(): {
                "code1_sha256": PROJECTIONS[1],
                "code2_sha256": PROJECTIONS[2],
            },
        },
        run_root=RUN.as_posix(),
    )


def registered_token():
    require((ROOT / INPUTS).is_file() and (ROOT / REG).is_file(), "registration missing")
    reg = read(ROOT / INPUTS)
    token = gate.git_gate(str(ROOT), [INPUTS, *FILES, *reg["bindings"]["module_sha256"]], require_remote=True)
    require(reg["bindings"] == bindings(), "binding discrepancy")
    require(
        reg["timing"]["machine"] == machine()
        and reg["timing"]["workers"] == K["workers"]
        and {
            "load",
            "pair",
            "noise",
            "null",
            "trial",
            "episode",
            "shift",
            "logged",
            "bootstrap",
            "floor",
            "matching",
        }
        <= reg["timing"]["classes"].keys()
        and all(0 < v["n"] and v["max_s"] < K["timing_limit"] for v in reg["timing"]["classes"].values()),
        "timing",
    )
    return token


def calibrate(pool, scans, stations, save):
    # A maximum from one site bounds its full-repeat maximum from below.
    # The smallest of 10 such bounds cannot exceed order statistic 190/199.
    # Keep every crossing above that lower bound and exact samples until
    # reduction, then retain seeds, parameters, summaries and crossing lists.
    journal = pool.journal
    groups = defaultdict(list)
    for p in scans.values():
        if len(p.exposure()):
            groups[p.edge.site].append(p)

    def ends(s):
        return subset(stations, [p.edge for p in groups[s]])

    sites = sorted(groups)
    models = pool.map("noise", null.noise, ((s, (ends(s), stations[s].axes)) for s in sites))
    observed = null.summaries([null.diagnostics(groups[s]) for s in sites])
    journal.seal(
        "noise",
        [(s, h) for s, h in journal.db.execute("SELECT k,digest FROM jobs WHERE stage='noise' ORDER BY k")],
    )
    repeats = list(range(1, K["repeats"] + 1))
    pilot = repeats[: K["repeats"] - K["cutoff_rank"] + 1]
    good = sorted(
        (s for s in sites if models[s] is not None),
        key=lambda s: -sum(len(p.exposure()) for p in groups[s]) if len(groups[s]) <= 10 else 0,
    )

    def args(s, i, bound):
        return models[s], ends(s), s, i, groups[s], bound

    first = pool.map("pilot", site_task, ((i, args(good[0], i, None)) for i in pilot if good))
    # A missing task already makes that repeat infinite.
    bound = min((v[1] if v[1] is not None else 0 for v in first.values() if v), default=np.inf)
    maxima, stats, losses = [], [], []
    for i in repeats:
        found, value = journal.get("repeat", i)
        if not found:
            stage = "null-" + str(i)
            special = i in first
            parts = pool.map(stage, site_task, ((s, args(s, i, bound)) for s in good[int(special) :]))
            if special:
                part = first[i]
                if part:
                    diag, m, sims, lost = part
                    part = diag, m, [(p.edge.ids, p.edge.band, list(c.crossings(p, bound))) for p in sims], lost
                parts[good[0]] = part
            valid = [parts[s] for s in sites if parts.get(s)]
            summary = null.summaries(v[0] for v in valid)
            maximum = max((v[1] for v in valid if v[1] is not None), default=None)
            reason = None
            if len(valid) != len(sites):
                reason = "missing covariance or simulation"
            elif maximum is None or not np.isfinite(maximum):
                reason = "empty family or invalid maximum"
            value = (
                maximum if not reason else None,
                summary,
                [h for v in valid for h in v[2]],
                {k: n for v in valid for k, n in v[3].items()},
                reason,
            )
            journal.start("repeat", i)
            journal.db.execute("UPDATE jobs SET value=NULL WHERE stage=? AND error IS NULL", (stage,))
            journal.finish("repeat", i, value, None, 0)
            del valid, parts
        m, summary, hits, lost, reason = value if value else (None, None, [], {}, "incomplete repeat")
        maxima.append(m)
        stats.append(summary if reason is None else None)
        losses.append((lost, reason))
    check = null.compare(observed, stats)
    save("spectral_comparison", dict(observed=observed, repeats=stats, checks=check, losses=losses))
    u = null.cutoff(maxima)
    save("calibration", dict(maxima=[np.inf if x is None else x for x in maxima], cutoff=u))
    if np.isfinite(u):
        require(u >= bound, "invalid storage bound")
        observed.update(null.counts(((p.edge.band, c.crossings(p, u)) for p in scans.values()), u))
        for i, v in enumerate(stats, 1):
            if v:
                hits = journal.get("repeat", i)[1][2]
                v.update(null.counts(((b, h) for _, b, h in hits), u))
        check = null.compare(observed, stats)
    save(
        "adequacy",
        dict(
            comparisons=check,
            omitted_steps=null.omitted_steps(scans.values(), u),
            repeats=stats,
            nominal=bool(np.isfinite(u) and not any(v["breach"] for v in check.values())),
            statement="More raw episodes than in any simulated repeat means the simulated noise law does not "
            "describe the differences. It is not evidence of ramps and no episode is an exceedance at the 5 % level.",
        ),
    )
    return u


def changes(pool, edges, scans, stations, save, meta):
    candidates = defaultdict(list)
    selected = defaultdict(dict)
    for e in edges:
        p = scans.get(e.ids)
        if p:
            _, rows = c.nominal(p, stations)
            for k, v in rows.items():
                candidates[k].append(v)
        else:
            for s, z in (e.ids, e.ids[::-1]):
                for t, k in (stations[s].work if stations.get(s) else meta[s][4]).items():
                    if e.lo <= t < e.hi:
                        candidates[s, t].append(
                            dict(
                                edge=e, partner=z, kind=k, unsupported=True, both=False, other=False, open=True
                            )
                        )
    for k, options in candidates.items():
        best = c.choose(options)
        if best:
            # Unknown support on a closer edge leaves the partner unresolved.
            uncertain = any(
                r.get("open") and (r["edge"].m, r["partner"]) < (best["edge"].m, best["partner"])
                for r in options
            )
            if not uncertain:
                selected[best["edge"].ids][k] = best
    found = pool.map(
        "matching",
        pair_steps,
        ((ids, (scans[ids], subset(stations, [scans[ids].edge]), v)) for ids, v in selected.items()),
    )
    rows, refs, data = {}, defaultdict(lambda: defaultdict(list)), defaultdict(list)
    reuse = Counter()
    for ids, v in selected.items():
        for key, row in v.items():
            item = (found[ids] or {}).get(key, dict(draws=[], maximum=None, failed=True))
            e = row["edge"]
            rows[key] = dict(row, **item)
            real = sham = None
            reuse.update((ids, d["date"]) for d in item["draws"])
            if item["draws"] and item["maximum"]:
                real, sham = [np.array([d[k]["S"] for d in item["draws"]]) for k in ("real", "sham")]
                refs[e.band][e.site].extend(sham)
            data[e.band].append((e.site, row["kind"], real, sham))
    logged = {}
    for key, v in rows.items():
        e = v["edge"]
        v["threshold"] = u = c.reference(refs[e.band], e.site)
        if u is not None and v["maximum"] and v["maximum"]["S"] > u:
            logged[key] = e.ids
        if u is not None and v["maximum"] and v["draws"]:
            v["fractions"] = [np.mean([d[k]["S"] > u for d in v["draws"]]) for k in ("real", "sham")]
    save(
        "changes",
        dict(
            all=candidates,
            no_partner=sorted(set(candidates) - rows.keys()),
            selected=rows,
            reuse=reuse,
            logged_controls=logged,
            intersections=Counter(
                tuple(any(v[k] for v in opts) for k in ["unsupported", "both", "other"]) + (key not in rows,)
                for key, opts in candidates.items()
            ),
        ),
    )
    floors = pool.map(
        "floor",
        pair_steps,
        (
            (ids, (p, subset(stations, [p.edge]), {}, (c.reference(refs[p.edge.band], p.edge.site),)))
            for ids, p in scans.items()
        ),
    )
    save("floors", floors)
    return rows, data, logged, floors


def audit_screen(pool, scans, stations, u, save):
    tables, exposure, baseline = {}, defaultdict(dict), {}
    remote0 = {}
    for multiplier, D in screen_passes():
        key = str(multiplier) + "_" + str(D)
        groups = {}
        for ids, p in scans.items():
            groups[ids] = c.episodes(c.crossings(p, u * multiplier, D))

        def remote_rows():
            for ids, p in scans.items():
                mid = p.mid[2]
                for g in groups[ids]:
                    for h in g["members"]:
                        yield p.edge.site, mid, h.t, h.c

        remote = c.remote_index(remote_rows())
        save("raw_" + key, groups)

        def tasks():
            for ids, gg in groups.items():
                p = scans[ids]
                for i, g in enumerate(gg):
                    yield (ids, i), (p, g, subset(stations, [p.edge]), u * multiplier)

        flags = pool.map("episode_" + key, functools.partial(c.assess, remote=remote), tasks())
        save("flags_" + key, flags)
        bands = defaultdict(list)
        for ids, gg in groups.items():
            p = scans[ids]
            rows = [flags[ids, i] or [] for i in range(len(gg))]
            if multiplier == 1 and not D:
                baseline[ids] = rec.fingerprint(p, rows)
            for g, r in zip(gg, rows):
                g["row"], g["decision_peak"] = c.outcome(r)
                bands[p.edge.band].append((p.edge, g, r))
            if multiplier == 1 and np.isfinite(u):
                t = p.exposure(D)
                covered = sum(t.searchsorted(g["end"]) - t.searchsorted(g["start"]) for g in gg)
                exposure[p.edge.band, D][ids] = dict(
                    site=p.edge.site,
                    onsets=len(t),
                    covered=covered,
                    raw=len(gg),
                    survive=sum(g["row"] > 5 for g in gg),
                    open=sum(g["row"] == 0 for g in gg),
                    spans=[g["end"] - g["start"] for g in gg],
                )
        if multiplier == 1 and not D:
            remote0 = remote
        tables[key] = {}
        for b in [*K["bands"], "all"]:
            values = bands[b] if b != "all" else [v for k in K["bands"] for v in bands[k]]
            stats = c.audit([r for _, _, r in values])
            joined = c.site_groups([(e, g) for e, g, _ in values])
            tables[key][b] = dict(
                **stats,
                raw=len(values),
                survive=sum(g["row"] > 5 for _, g, _ in values),
                sites=len({e.site for e, _, _ in values}),
                groups=joined,
                maximum_span=max((v["span"] for v in joined), default=None),
                index=[(e.ids, g["start"]) for e, g, _ in values],
                unresolved=sum(bool(g["label"]) for _, g, _ in values),
            )
        save("outcomes_" + key, groups)
    save("audit", tables if np.isfinite(u) else {"status": "open, count unknown"})
    save("baseline", baseline)
    return exposure, baseline, remote0


def samples(pool, table, cell, data):
    if not data:
        return []
    draws = pool.map(
        "boot_" + "_".join(map(str, (table, *cell))),
        rec.bootstrap,
        ((i, (table, cell, i, data)) for i in range(1, K["boot"] + 1)),
    )
    return [draws[i] for i in sorted(draws)]


def interval(draws, n, kind="positive"):
    if n < K["min_sites"] or not draws:
        return None
    return rec.interval(draws, kind)


def precision(sites):
    count = Counter(sites)
    return dict(sites=len(count), largest=max(count.values()) / sum(count.values()) if count else None)


def report_ab(pool, scans, floors, rows, data, logged, controls, save):
    A, B = {}, {}
    for b in K["bands"]:
        items = [(scans[k].edge, v) for k, v in floors.items() if v and scans[k].edge.band == b]
        for x in ("R", "adjusted"):
            spectra = [v["spectra"][x] for _, v in items if x in v["spectra"]]
            if spectra:
                A[b, x] = dict(
                    power=np.median([s[0] for s in spectra], 0), window=np.median([s[1] for s in spectra], 0)
                )
        for j, component in enumerate("ENU"):
            for lag in [1, *K["durations"]]:
                cell = b, component, lag
                groups = defaultdict(lambda: defaultdict(list))
                for e, v in items:
                    for name, values in v["floors"].items():
                        if lag in values:
                            groups[name][e.site].append(values[lag][j])
                draws = samples(pool, "A", cell, {k: v for k, v in groups.items() if len(v) >= K["min_sites"]})
                for k, v in groups.items():
                    all_pairs = np.concatenate(list(v.values()))
                    A[cell, k] = dict(
                        **precision(s for s, a in v.items() for _ in a),
                        pairs=len(all_pairs),
                        primary=np.median([np.median(z) for z in v.values()]),
                        equal=np.median(all_pairs),
                        quantiles=[c.quantile(all_pairs, q) for q in K["floor_q"]],
                        intervals=[
                            interval([r[k][i] if r and k in r else None for r in draws], len(v))
                            for i in range(2)
                        ],
                    )
        drawn = (
            samples(pool, "B", (b,), data[b])
            if len({s for s, _, _, v in data[b] if v is not None}) >= K["min_sites"]
            else []
        )
        for kind in ["A", "R", "AR", "other", "combined"]:
            eligible = {
                k: v
                for k, v in rows.items()
                if v["edge"].band == b and (v["kind"] == kind or kind == "combined" and v["kind"] != "other")
            }
            valid = [k for k, v in eligible.items() if "fractions" in v]
            point = precision(rows[k]["edge"].site for k in valid)
            n, m = len(valid), len(eligible)
            a = np.array([rows[k]["fractions"] for k in valid]).reshape(-1, 2)
            steps = [controls.get(k) for k in eligible if k in logged]
            yes, missing = steps.count(True), steps.count(None)
            B[b, kind] = dict(
                **point,
                eligible=m,
                complete=n,
                unavailable=m - n,
                stations=len({k[0] for k in valid}),
                eligible_stations=len({k[0] for k in eligible}),
                eligible_sites=len({rows[k]["edge"].site for k in eligible}),
                fractions=a.mean(0) if n else None,
                difference_pp=100 * (a[:, 0] - a[:, 1]).mean() if n else None,
                bounds=[a.sum(0) / m, (a.sum(0) + m - n) / m] if m else None,
                intervals=[
                    interval(
                        [r[kind][i] if r and kind in r else None for r in drawn],
                        point["sites"],
                        "difference" if i == 2 else "fraction",
                    )
                    for i in range(3)
                ],
                logged=dict(
                    n=len(steps),
                    yes=yes,
                    missing=missing,
                    bounds=[yes / len(steps), (yes + missing) / len(steps)] if steps else None,
                    evaluable=yes / (len(steps) - missing) if len(steps) > missing else None,
                ),
            )
            difference = B[b, kind]["intervals"][2]
            if difference:
                B[b, kind]["difference_pp_interval"] = [100 * x for x in difference["bounds"]]
    save("A", A)
    save("B", B)


def report_de(pool, exposure, trials, partial, finite, integrity, save):
    loads, cells, Dtable, Etable = {}, {}, {}, {}
    for b in K["bands"]:
        for D in [0, *K["durations"]]:
            rows = exposure[b, D]
            years = defaultdict(lambda: np.zeros(3))
            for v in rows.values():
                if v["onsets"]:
                    years[v["site"]] += [v["raw"], v["survive"], v["onsets"]]
            n = sum(v["onsets"] for v in rows.values())
            draws = samples(pool, "E", (b, D), dict(years)) if len(years) >= K["min_sites"] else []
            raw, survive = [sum(v[k] for v in rows.values()) for k in ("raw", "survive")]
            record = dict(
                sites=len(years),
                largest=max(v[2] for v in years.values()) / n if n else None,
                rate=survive * K["year"] / n if n else None,
                raw_rate=raw * K["year"] / n if n else None,
                share=sum(v["covered"] for v in rows.values()) / n if n else None,
                intervals=[
                    interval([r[j] if r is not None else None for r in draws], len(years)) for j in (0, 1)
                ],
                complete=bool(finite and b not in partial and not any(v["open"] for v in rows.values())),
                raw=raw if n else None,
                survive=survive if n else None,
                onsets=n,
                years=n / K["year"],
                spans=Counter(x for v in rows.values() for x in v["spans"]),
                status="open"
                if not finite or any(v["open"] for v in rows.values())
                else "not scorable"
                if not n
                else "partial"
                if b in partial
                else "measured",
            )
            Etable[b, D] = record
            if not D:
                loads[b] = record
                continue
            bysite = defaultdict(lambda: np.zeros((2, 7, len(K["ladder"]), 2), int))
            controls, ramps = defaultdict(list), defaultdict(list)
            for key, v in trials.items():
                if key[:2] != (b, D):
                    continue
                _, _, i, arm, o, A = key
                if arm == "ramp":
                    s = v["place"]["site"] if v["place"] else None
                    a = bysite[s][K["orientations"].index(o), :, K["ladder"].index(A)]
                    a[:, 0] += v["success"]
                    a[:, 1] += 1
                    ramps[o, A].append(v)
                else:
                    controls[arm, A].append(v)
            require(
                all(len(v) == K["trials"] for v in [*ramps.values(), *controls.values()]), "cell denominator"
            )
            adverse, confusion = {}, {}
            for key, values in controls.items():
                false = np.array([[x is True for x in v["false"]] for v in values]).sum(0)
                missing = sum(v["false"][-1] is None for v in values)
                adverse[key] = int(false[-1] + missing)
                confusion[key] = dict(false=false, open=missing, adverse=adverse[key], n=len(values))
            worst = {}
            for arm, A in controls:
                peak = max(v for (k, a), v in adverse.items() if k == arm)
                worst[arm] = [a for (k, a), v in adverse.items() if k == arm and v == peak]
            sites = len(set(bysite) - {None})
            draws = samples(pool, "D", (b, D), dict(bysite)) if sites >= K["min_sites"] else []
            Dtable[b, D] = dict(confusion=confusion, worst=worst)
            total = sum(bysite.values())
            require((total[:, :, :, 1] == K["trials"]).all(), "rung denominator")
            for j, o in enumerate(K["orientations"]):
                complete = not any(v.get("status") for k, values in ramps.items() if k[0] == o for v in values)
                complete &= not any(v["open"] for v in confusion.values())
                strata = {}
                for A in K["ladder"]:
                    values = ramps[o, A]
                    strata[A] = dict(
                        occupied=sum(v.get("occupied", False) for v in values),
                        irrespective=np.sum(
                            [[x is not None for x in v.get("matches", [None] * 7)] for v in values], 0
                        ),
                        sequential_losses=np.mean(
                            [np.diff(np.r_[1, np.asarray(v["success"], int)]) * -1 for v in values], 0
                        ),
                        individual_losses=np.mean([v.get("alone", [False] * 5) for v in values], 0),
                        subgroups={
                            label: dict(n=len(group), hits=sum(v["success"][-1] for v in group))
                            for label, group in trial_groups(values).items()
                        },
                    )
                curves = {}
                for stage in range(7):
                    y = rec.curve(total[j, stage, :, 0], K["trials"])
                    if not finite or not sites:
                        y["limits"] = [None, None]
                        y["status"] = "unmeasurable"
                    if stage in (4, 6):
                        y["intervals"] = [
                            interval([r[o, stage][i] if r else None for r in draws], sites, "curve")
                            for i in range(2)
                        ]
                    curves[stage] = y
                ci = curves[6]["intervals"][0]
                cells[b, D, o] = dict(
                    sites=sites,
                    complete=complete and bool(ci and not ci["failed"]),
                    adverse=adverse,
                    upper=ci["bounds"][1] if ci else None,
                    a90=curves[6]["limits"][1],
                )
                Dtable[b, D, o] = dict(
                    **precision(v["place"]["site"] for v in ramps[o, K["ladder"][0]] if v["place"]),
                    strata=strata,
                    curves=curves,
                )
    save("D", Dtable)
    save("E", dict(pairs=exposure, summary=Etable))
    reading, comparisons = rec.decide(cells, loads, finite, integrity)
    save(
        "continuation",
        dict(
            reading=reading,
            combinations=comparisons,
            integrity=integrity,
            statement={
                "Undetermined": "No statement on continuation.",
                "Not met": "The present line of transient screening is not worth continuing at this design.",
                "Met": "Practical sensitivity only for the qualifying design.",
            }[reading],
        ),
    )


def trial_groups(values):
    out = defaultdict(list)
    for v in values:
        p = v["place"]
        if p:
            out["early" if p["year"] < K["era"] else "late"].append(v)
            out["gappy" if p["gap"] else "complete"].append(v)
            out["occupied" if v.get("occupied") else "unoccupied" if "occupied" in v else "unknown"].append(v)
    return out


def execute(pool, token, edges, meta, save, loader=load):
    journal = pool.journal
    keys = list(rec.schedule())
    cells = len(K["bands"]) * len(K["durations"]) * K["trials"]
    require(
        sum(k[3] == "ramp" for k in keys) == cells * len(K["orientations"]) * len(K["ladder"])
        and sum(k[3] != "ramp" for k in keys) == cells * (3 + 2 * len(K["control_ladder"])),
        "trial schedule",
    )
    save("schedule", design(edges))
    save("roster", edges)
    stations = pool.map("load", loader, ((n, (token, n, v)) for n, v in meta.items()))
    save(
        "reconciliation",
        dict(
            expected=len(meta),
            loaded=sum(s is not None for s in stations.values()),
            failed=[s for s, v in stations.items() if v is None],
        ),
    )
    scans = pool.map(
        "pair",
        c.scan,
        ((e.ids, (e, subset(stations, [e]))) for e in edges if all(stations[s] is not None for s in e.ids)),
    )
    scans = {e.ids: scans[e.ids] for e in edges if scans.get(e.ids) is not None}
    partial = {e.band for e in edges if e.ids not in scans}
    frame, lost = rec.placements(scans.values())
    save("placements", dict(placements=frame, joint_loss=lost))
    save("fitted_models", {ids: p.model for ids, p in scans.items()})
    edge_flow = {e.ids: flow(e, scans.get(e.ids), stations) for e in edges}
    save("flow", dict(edges=edge_flow, summary=flow_summary(edge_flow)))
    rows, data, logged, floors = changes(pool, edges, scans, stations, save, meta)
    u = calibrate(pool, scans, stations, save)
    exposure, baseline, remote = audit_screen(pool, scans, stations, u, save)

    def tasks():
        if np.isfinite(u):
            for k in keys:
                v = frame[k[:3]]
                if v:
                    p = scans[v["ids"]]
                    yield k, (k, v, p, subset(stations, [p.edge]), u, baseline[p.edge.ids])

    results = pool.map("trial", functools.partial(trial_task, remote), tasks())
    trials = rec.join(keys, results, frame, np.isfinite(u))
    save("trials", trials)
    controls = pool.map(
        "logged",
        rec.logged_control,
        ((k, (scans[ids], subset(stations, [scans[ids].edge]), k[1], u)) for k, ids in logged.items()),
    )
    save("logged", controls)
    save(
        "shift",
        pool.map("shift", null.stress, ((ids, (p, subset(stations, [p.edge]))) for ids, p in scans.items())),
    )
    failures = journal.failures()
    integrity = not any(
        reason.startswith("integrity") or stage == "trial" and any(arm in k for arm in ("'zero'", "'equal'"))
        for stage, k, reason in failures
    )
    report_ab(pool, scans, floors, rows, data, logged, controls, save)
    report_de(pool, exposure, trials, partial, np.isfinite(u), integrity, save)


def flow_summary(rows):
    out = {}
    for b in K["bands"]:
        band = {k: v for k, v in rows.items() if v["band"] == b}
        stages = dict(
            roster=lambda v: True,
            loaded=lambda v: len(v["loaded"]) == 2,
            common=lambda v: v.get("common", 0) > 0,
            days=lambda v: v.get("passes"),
            fit=lambda v: v.get("fit"),
        )
        for D in K["durations"]:
            stages["support" + str(D)] = lambda v, d=D: (
                v.get("durations", {}).get(d, {}).get("support", 0) >= K["samples"]
            )
            stages["exposed" + str(D)] = lambda v, d=D: v.get("durations", {}).get(d, {}).get("exposure", 0) > 0
        for stage, condition in stages.items():
            kept = {k: v for k, v in band.items() if condition(v)}
            out[b, stage] = dict(
                edges=len(kept),
                ids=len({s for ids in kept for s in ids}),
                sites=len({v["site"] for v in kept.values()}),
                lost_days=sum(v.get("lost", 0) for v in kept.values()),
                open=sum("status" in v for v in band.values()),
            )
    return out


def flow(e, p, stations):
    row = dict(band=e.band, site=e.site, span=e.hi - e.lo, loaded=[s for s in e.ids if stations.get(s)])
    if not p:
        return dict(**row, status="open, count unknown", exposure=None)
    return dict(
        **row,
        common=len(p.d),
        lost=e.hi - e.lo - len(p.d),
        passes=len(p.d) >= K["days"],
        fit=p.R is not None,
        identical=p.identical,
        mask_sha256=sha256(p.d.tobytes()).hexdigest(),
        durations={
            D: dict(
                loss=w["loss"],
                support=len(w["t"]),
                use=w["use"],
                clamped=w["clamped"],
                exposure=len(p.exposure(D)),
            )
            for D, w in p.windows.items()
        },
    )


def interruption(journal):
    """Report all slots, including work never dispatched. No synthetic observations
    or failure rows enter the immutable schedule on subsequent resumption."""
    completed = {
        k
        for (k,) in journal.db.execute(
            "SELECT k FROM jobs WHERE stage='trial' AND digest IS NOT NULL AND error IS NULL"
        )
    }
    unaccounted = {}
    for key in rec.schedule():
        if str(key) not in completed:
            unaccounted[key] = "miss" if key[3] == "ramp" else "open"
    return dict(
        unresolved=unaccounted,
        completed=len(completed),
        unknown_exposure="All edges without a completed scan",
        unavailable=["A", "B", "C", "D", "E"],
        continuation="Undetermined",
    )


def run():
    token = registered_token()
    edges, meta = metadata()
    require(read(CONFIG / "design.json") == as_json(design(edges)), "design discrepancy")
    RUN.mkdir(parents=True, exist_ok=True)
    journal = Journal(RUN / "tasks.sqlite", token.as_dict())
    pool = Pool(journal)

    def save(name, x):
        write(RUN / (name + ".json"), x, journal)

    try:
        execute(pool, token, edges, meta, save)
        write(RUN / "status.json", dict(complete=True, failures=journal.failures()))
    except BaseException:
        write(
            RUN / "status.json",
            dict(
                complete=False,
                unfinished=interruption(journal),
                failures=journal.failures(),
                reason=traceback.format_exc(),
                statements="Incomplete. Unscanned searches open, unsatisfied ramps missed and controls open.",
            ),
        )
        raise
    finally:
        pool.close()
        journal.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inputs", "smoke", "run"])
    cmd = parser.parse_args().command
    if cmd == "run":
        return run()
    edges, meta = metadata()
    timing_result = timing(edges, meta)
    if cmd == "inputs":
        write(CONFIG / "config.json", K)
        require(read(CONFIG / "design.json") == as_json(design(edges)), "design discrepancy")
        bound = bindings()
        write(
            ROOT / INPUTS,
            dict(
                test="T024",
                bindings=bound,
                timing=timing_result,
                written_at_commit=gate._git(str(ROOT), "rev-parse", "HEAD")[1].strip(),
            ),
        )
    print(json.dumps(timing_result, indent=2))


if __name__ == "__main__":
    main()
