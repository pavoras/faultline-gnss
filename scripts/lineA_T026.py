"""Registered T026 stages. Run one stage per invocation, in STAGES order.

Usage: lineA_T026.py speed --machine X      (each machine, before `inputs`)
       lineA_T026.py <stage>
       lineA_T026.py <controls|calibration|scan> --shard k/n --weights w1,...,wn --machine X
       lineA_T026.py merge <controls|calibration|scan> --of n
Shard files are copied into the cache of the merging machine before `merge`.
A stopped controls, calibration, scan or merge continues with the same command.
"""
import os

# Both registered machines are AVX2 without AVX-512. Fix the BLAS kernels to
# one instruction set before numpy loads, so both run the same code paths.
os.environ["OPENBLAS_CORETYPE"] = "Haswell"  # BLAS_ENV below must agree
os.environ["MKL_CBWR"] = "AVX2"
# Each BLAS thread reserves memory. No result depends on their number (tested).
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, ExitStack
from dataclasses import fields as dataclass_fields
from functools import lru_cache
from multiprocessing.shared_memory import SharedMemory
import ctypes
import hashlib
import itertools
import msvcrt
import multiprocessing
import pickle
import platform
import re
import threading
import traceback
import types
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
from scipy.stats import chi2  # load the allowance dependency before binding modules

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from faultline import catalogue as cat, release
from faultline.io_ngl import mjd_to_date, date_to_mjd

C = cat.C
STAGES = release.STAGES
CHAIN = STAGES[3:]
TABLES = ("availability.json", "rows.npz")
ROW = np.dtype([("centre", "<i4"), ("index", "<i4"), ("duration", "u1"), ("rank", "u1"),
                ("valid", "u1"), ("mask", "?")])


def encode(value):
    def plain(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        raise TypeError(type(v))
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=plain, allow_nan=False).encode()


def read(name):
    with release.open_cache(name) as f:
        return f.read()


def write(name, data):
    with release.open_cache(name, "xb") as f:
        f.write(data)
    return release.digest(data)


def registration(path, obj):
    with (release.ROOT / path).open("xb") as f:
        f.write(encode(obj) + b"\n")


def verify_chain(step, root, fetch):
    """Fixed names and exact predecessor count prevent skipped or reordered links."""
    previous = root
    for name in CHAIN[:CHAIN.index(step)]:
        link = fetch(name + "_link.json")
        entry = json.loads(link)
        if entry != dict(previous=previous, step=name, sha256=release.digest(fetch(name + ".json"))):
            raise release.Refusal("invalid run record")
        previous = release.digest(link)
    return previous


def prerequisites(step, fetch):
    raw = (release.ROOT / release.BINDING).read_bytes()
    binding = json.loads(raw)
    if binding["tables"] != {name: release.digest(fetch(name)) for name in TABLES}:
        raise release.Refusal("altered availability tables")
    return binding, verify_chain(step, release.digest(raw), fetch)


def inputs(inventory):
    end = inventory["end"]
    year = mjd_to_date(end - 1).year
    july = date_to_mjd(mjd_to_date(end).replace(year=year, month=C["check_month"]))
    active = complete = 0
    for _, a, _, _ in release.load_station_released():
        last = int(a["mjd"][-1])
        active += int(last > july)
        complete += int(last >= end - 31)  # reaches the end: data in the last 31 days (amendment 1)
    if not active or complete < active * C["coverage"]:
        raise release.Refusal(f"insufficient coverage through release end: {complete} of {active} stations")
    rows, weights = machines()
    inventory.update(active=active, complete=complete, machines=rows, weights=weights)
    registration(release.INPUTS, inventory)


def context(end, loading):
    metadata, daily = {}, {}
    for n, a, m, load in release.load_station_released(with_loading=loading):
        metadata[n] = (m["lat"], m["lon"], int(a["mjd"][0]), int(a["mjd"][-1]))
        daily[n] = cat.Daily.from_arrays(a, load)
    tiles = json.loads((release.ROOT / release.TILES).read_bytes())["tiles"]
    network = cat.sites(metadata, tiles)
    geo = cat.Geometry(network)
    calendar = cat.Calendar(min(s.start for s in network), end)
    field = cat.Field(geo, calendar, daily.__getitem__)
    events = release.read_catalogue_released()
    gcmt = release.read_gcmt_released()
    settings = cat.lb.PowerSettings(gcmt_max_dt_s=C["gcmt_seconds"], gcmt_max_km=C["gcmt_km"],
                                    gcmt_max_dmag=C["gcmt_mag"])
    matches = cat.lb.match_gcmt(events, gcmt, settings)
    meta = cat.Metadata(geo, events, matches, release.read_steps_released(), *release.read_catalogue_released("lists"))
    return field, meta, tiles


def blocks(field, halves=None, half=None, closed=()):
    geo = field.geo
    for j in sorted(range(len(geo.sites)), key=lambda k: cat.cell(geo.pos[k], C["cell"])):
        unit = geo.sites[j].unit
        if unit in closed or (half and halves[unit] != half):
            continue
        for d in C["durations"]:
            for members, ix, pop in geo.neighbourhoods(j, field.cal.grid, d):
                yield unit, d, members, ix, pop


# The workers of `availability` receive arrays in anonymous RAM; only the
# registered parent opens files. The long stages below use mapped files instead.
NULL = np.dtype([("delta", "f8", 2), ("removed", "f8", 2), ("before", "u1"), ("after", "u1")])
_WORK = None


def _init_worker(handles, layout, calendar, metadata, halves):
    global _WORK
    daily, null = handles
    def load(name):
        pos, count, loading, *_ = layout[name]
        days = np.ndarray(count, "i8", buffer=daily.buf, offset=pos)
        en = np.ndarray((count, 2), "f8", buffer=daily.buf, offset=pos + days.nbytes)
        prediction = (np.ndarray(en.shape, "f8", buffer=daily.buf, offset=pos + days.nbytes + en.nbytes)
                      if loading else None)
        return cat.Daily(days, en, prediction)
    field = cat.Field(metadata.geo, calendar, load)
    if null is not None:
        def reference(name, d):
            view, ix = _null_view(name, d)
            values = np.zeros(len(calendar.grid), NULL)
            values["delta"] = values["removed"] = np.nan
            values[ix] = view
            return cat.Measure(values["delta"] - values["removed"], values["removed"],
                               values["before"], values["after"], values["delta"])
        field.measure = lru_cache(1024)(reference)
    _WORK = field, metadata, halves, handles, layout


def _null_view(name, d):
    _, _, _, (_, null), layout = _WORK
    start, stop, pos = layout[name][3:]
    count = stop - start
    offset = pos + C["durations"].index(d) * count * NULL.itemsize
    return np.ndarray(count, NULL, buffer=null.buf, offset=offset), slice(start, stop)


def _prime(name):
    field = _WORK[0]
    for d in C["durations"]:
        view, ix = _null_view(name, d)
        m = field.cal.measure(field.daily(name), d)
        for key in NULL.names:
            view[key] = getattr(m, key)[ix]


@contextmanager
def workers(field, meta, halves=None, prime=False):
    layout = {}
    total = size = 0
    pad = max(map(cat.radius, C["durations"]))
    for n in field.geo.by_name:
        a = field.daily(n)
        lo, hi = field.cal.grid.searchsorted([a.days[0] - pad, a.days[-1] + pad + 1])
        layout[n] = (total, len(a.days), a.loading is not None, int(lo), int(hi), size)
        total += len(a.days) * (24 if a.loading is None else 40)
        size += int(hi - lo) * len(C["durations"]) * NULL.itemsize

    with ExitStack() as stack:
        def allocate(length):
            block = SharedMemory(create=True, size=length)
            stack.callback(block.unlink)
            stack.callback(block.close)
            return block
        daily = allocate(total)
        for n, (pos, *_) in layout.items():
            a = field.daily(n)
            for x, dtype in ((a.days, "i8"), (a.en, "f8"), (a.loading, "f8")):
                if x is not None:
                    np.ndarray(x.shape, dtype, buffer=daily.buf, offset=pos)[:] = x
                    pos += x.size * 8
        handles = daily, allocate(size) if prime else None
        pool = stack.enter_context(ProcessPoolExecutor(C["workers"], initializer=_init_worker,
                                   initargs=(handles, layout, field.cal, meta, halves)))
        if prime:
            for _ in pool.map(_prime, layout, chunksize=8, buffersize=C["workers"]*2):
                pass
        yield pool


# Long stages: controls, calibration and scan, sharded or not. The measured
# inputs are file-backed and read-only, one copy for all workers: they need no
# commit, and the system can drop their pages. The parent keeps no series.
# Finished blocks of work are kept on disk, so the same command continues after
# a stop. All of these files belong to the release boundary (release.open_work).
SMALL = dict(daily=384, measure=384, predictions=64, attempts=64, repeat_scores=32,
             vector=384, raw=192, motion=24, residual=192)
MAPPED = ("daily.bin", "null.bin", "masks.bin")
BLOCK = dict(items=192, hits=2048, labels=256, slid=512)   # jobs per checkpoint, a few minutes each
RESERVE, PER_WORKER, TIGHT = 2.0e9, 1.0e9, 1.0e9           # bytes
RETRIES = 4                                                # per block
NO_MEMORY = (8, 14, 1450, 1455)      # Windows: memory, resources or paging file exhausted
IN_USE = (5, 32)                     # Windows: access denied, sharing violation (a scanner, a dying worker)
_WAIT = dict(total=0., since=None, credited=0.)


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (k, ctypes.c_ulonglong) for k in ("total", "free", "limit", "commit", "virtual", "unused", "extended")]


def free_memory():
    """Available physical memory or free commit, whichever is smaller."""
    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return min(status.free, status.commit)


def worker_count(limit):
    """How many workers fit now. Wait while not even one does. The number
    changes when and where a task runs, never its value."""
    told = None
    while (n := int((free_memory() - RESERVE) // PER_WORKER)) < 1:
        now = time.monotonic()
        if told is None:
            _WAIT["since"] = now
        if told is None or now - told >= 600:
            told = now
            print(f"{time.strftime('%Y-%m-%d %H:%M')} waiting for free memory, {free_memory()/1e9:.1f} GB",
                  file=sys.stderr, flush=True)
        time.sleep(30)
    if told is not None:
        _WAIT["total"] += time.monotonic() - _WAIT["since"]
        _WAIT["since"] = None
    return min(n, limit)


def out_of_memory(error):
    return (isinstance(error, (BrokenProcessPool, MemoryError))
            or isinstance(error, OSError) and getattr(error, "winerror", None) in NO_MEMORY)


def passing(error):
    """A failure of the system, not of the code: the same action can succeed later."""
    return out_of_memory(error) or isinstance(error, OSError) and getattr(error, "winerror", None) in IN_USE


def patient(action):
    """A file action of the parent, tried again after a passing failure. That
    can also make a check of the release boundary fail (it starts git), so a
    refusal is tried again too. The action must build its data anew each time."""
    for attempt in range(1, RETRIES + 2):
        try:
            return action()
        except (MemoryError, OSError, release.Refusal) as error:
            if attempt > RETRIES or not (passing(error) or isinstance(error, release.Refusal)):
                raise
            print(f"file action repeated after {type(error).__name__} ({attempt}): {error}", file=sys.stderr, flush=True)
            time.sleep(30)


def run_block(make, function, jobs, chunk=1):
    """Results in job order, and the last number of workers. A dead worker or a
    failed allocation repeats the unfinished jobs in a new pool with fewer
    workers. Every other error stops the stage."""
    done, failures, n = {}, 0, 0
    while len(done) < len(jobs):
        todo = [k for k in range(len(jobs)) if k not in done]
        n = worker_count(max(1, C["workers"] - failures))
        try:
            with make(min(n, len(todo))) as pool:
                for k, result in zip(todo, pool.map(function, [jobs[k] for k in todo],
                                                    chunksize=chunk, buffersize=2 * n)):
                    done[k] = result
                    if (free := free_memory()) < TIGHT:
                        # Every pool finishes at least one job, so this cannot go in circles.
                        print(f"pool closed, only {free/1e9:.1f} GB free", file=sys.stderr, flush=True)
                        break
        except Exception as error:
            failures += 1
            if not out_of_memory(error) or failures > RETRIES:
                raise
            print(f"block repeated after {type(error).__name__} ({failures})", file=sys.stderr, flush=True)
            time.sleep(5 * failures)
    return [done[k] for k in range(len(jobs))], n


def _init_mapped(prefix, record, layout, calendar, metadata, halves, mode="rb"):
    """A worker passes the release boundary itself: a spawned process has the
    runner as its main script and the same command line."""
    parent = multiprocessing.parent_process()
    if parent is not None:               # never outlive a killed parent
        threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()
    if record is not None:
        with release.open_work(f"{prefix}_inputs.json") as f:
            if f.read() != record:
                raise release.Refusal("mapped inputs belong to another run")
    def attach(name, mode="rb"):
        with release.open_work(f"{prefix}_{name}", mode) as f:
            return np.memmap(f, np.uint8, "r" if mode == "rb" else "r+")
    daily, null, masks = attach(MAPPED[0]), attach(MAPPED[1], mode), attach(MAPPED[2])
    masks = np.asarray(masks).view(bool).reshape(len(C["durations"]), -1, len(calendar.grid))
    metadata.site_masks = dict(zip(C["durations"], masks))
    _init_worker([types.SimpleNamespace(buf=memoryview(x)) for x in (daily, null)], layout, calendar, metadata, halves)
    for name, entries in SMALL.items():
        setattr(_WORK[0], name, lru_cache(entries)(getattr(_WORK[0], name).__wrapped__))


def _prime_part(names):
    for name in names:
        _prime(name)


def mapped_context(end, file):
    """As context(end, True), but the daily series go to `file` one by one."""
    metadata, counts, total = {}, {}, 0
    for n, a, m, load in release.load_station_released(with_loading=True):
        daily = cat.Daily.from_arrays(a, load)
        days = np.asarray(daily.days, "i8")
        metadata[n] = (m["lat"], m["lon"], int(days[0]), int(days[-1]))
        counts[n] = total, len(days), load is not None
        for x in (days, daily.en, daily.loading):
            if x is not None:
                file.write(np.ascontiguousarray(x).tobytes())
                total += x.size * 8
    tiles = json.loads((release.ROOT / release.TILES).read_bytes())["tiles"]
    network = cat.sites(metadata, tiles)
    geo = cat.Geometry(network)
    calendar = cat.Calendar(min(s.start for s in network), end)
    events = release.read_catalogue_released()
    settings = cat.lb.PowerSettings(gcmt_max_dt_s=C["gcmt_seconds"], gcmt_max_km=C["gcmt_km"],
                                    gcmt_max_dmag=C["gcmt_mag"])
    matches = cat.lb.match_gcmt(events, release.read_gcmt_released(), settings)
    meta = cat.Metadata(geo, events, matches, release.read_steps_released(), *release.read_catalogue_released("lists"))
    layout, size, pad = {}, 0, max(map(cat.radius, C["durations"]))
    for n in geo.by_name:
        lo, hi = calendar.grid.searchsorted([metadata[n][2] - pad, metadata[n][3] + pad + 1])
        layout[n] = (*counts[n], int(lo), int(hi), size)
        size += int(hi - lo) * len(C["durations"]) * NULL.itemsize
    return calendar, meta, layout, size


class Busy(release.Refusal):
    """Another process runs this stage."""


class Stage:
    """One long stage of one process: mapped inputs, workers and checkpoints."""
    def __init__(self, step, how, expected, halves):
        mode = f"shard{how['shard']}of{how['of']}" if how["mode"] == "shard" else how["mode"]
        self.prefix, self.step, self.halves = f"{step}_{mode}", step, halves
        self.head = dict(expected, format="T026-work/1", step=step, mode=mode, host=host_hash(),
                         settings=release.digest(encode({k: v for k, v in C.items() if k != "workers"})))
        self.record = None

    def __enter__(self):
        self.lock = release.open_work(f"{self.prefix}_run.lock", "ab")
        try:
            msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.lock.close()
            raise Busy("this stage is already running") from None
        return self

    def __exit__(self, *error):
        self.lock.close()

    def digests(self):
        out = {}
        for name in (*MAPPED, "context.pkl"):
            with release.open_work(f"{self.prefix}_{name}") as f:
                out[name] = hashlib.file_digest(f, "sha256").hexdigest()
        return out

    def make(self, n, mode="rb"):
        return ProcessPoolExecutor(n, initializer=_init_mapped, initargs=(
            self.prefix, self.record, self.layout, self.field.cal, self.meta, self.halves, mode))

    def attach(self, end, masks):
        """Prepare the mapped inputs, or take over those of a stopped run of
        the same command if every byte is unchanged. masks(field, meta) loads
        the bound site masks into meta."""
        name = f"{self.prefix}_inputs.json"
        try:
            with release.open_work(name) as f:
                record = f.read()
            entry = json.loads(record)
            if entry["head"] != json.loads(encode(self.head)) or entry["files"] != self.digests():
                raise ValueError
            with release.open_work(f"{self.prefix}_context.pkl") as f:
                calendar, self.meta, self.layout, _ = pickle.load(f)
            self.field = cat.Field(self.meta.geo, calendar, {}.__getitem__)
            self.record = record
            rows = masks(self.field, self.meta)
            del self.meta.site_masks
            return rows
        except (FileNotFoundError, ValueError, KeyError):
            patient(lambda: release.remove_work([name, *(f"{self.prefix}_{x}" for x in (*MAPPED, "context.pkl"))]))
        with patient(lambda: release.open_work(f"{self.prefix}_daily.bin", "xb")) as f:
            calendar, self.meta, self.layout, size = mapped_context(end, f)
        context = pickle.dumps((calendar, self.meta, self.layout, size), 5)
        patient(lambda: release.write_work(f"{self.prefix}_context.pkl", [context]))
        del context
        self.field = cat.Field(self.meta.geo, calendar, {}.__getitem__)
        rows = masks(self.field, self.meta)
        patient(lambda: release.write_work(f"{self.prefix}_masks.bin",
                                           (self.meta.site_masks[d].tobytes() for d in C["durations"])))
        with patient(lambda: release.open_work(f"{self.prefix}_null.bin", "xb")) as f:
            f.truncate(size)
        del self.meta.site_masks
        names = list(self.layout)
        run_block(lambda n: self.make(n, "r+b"), _prime_part, [names[i:i + 64] for i in range(0, len(names), 64)])
        record = encode(dict(head=self.head, files=self.digests()))
        patient(lambda: release.write_work(name, [record]))
        self.record = record
        return rows

    def load(self, name, head):
        """The lines of a finished block, or None. A damaged block is computed
        again. A sound block of another commit, binding, shard or plan is refused."""
        try:
            with patient(lambda: release.open_work(name)) as f:
                top, _, body = f.read().partition(b"\n")
            entry = json.loads(top)
            found = entry.pop("sha256")
        except (FileNotFoundError, ValueError, KeyError, AttributeError):
            return None
        if found != release.digest(body):
            return None
        if entry != json.loads(encode(head)):
            raise release.Refusal(f"checkpoint {name} belongs to another run")
        return body.split(b"\n")

    def lines(self, part, jobs, key, function, kind=None, total=None, chunk=1):
        """Yield (key, JSON line of [key, result]) in job order, block by block."""
        kind = kind or part
        count = BLOCK[kind]
        blocks = -(-(len(jobs) if total is None else total) // count)
        jobs, number = iter(jobs), 0
        while block := list(itertools.islice(jobs, count)):
            name = f"{self.prefix}_{part}x{number:05d}.json"
            keys = [key(x) for x in block]
            head = dict(self.head, part=part, block=number, keys=release.digest(shard_bytes(keys)))
            lines, workers = self.load(name, head), 0
            if lines is None:
                results, workers = run_block(self.make, function, block, chunk)
                lines = [shard_bytes([k, r]) for k, r in zip(keys, results, strict=True)]
                body = b"\n".join(lines)
                parts = [encode(dict(head, sha256=release.digest(body))), b"\n", body]
                patient(lambda: release.write_work(name, parts))
            number += 1
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.step} {part} {number}/{blocks} "
                  f"{f'workers {workers}' if workers else 'kept'} free {free_memory()/1e9:.1f} GB", flush=True)
            yield from zip(keys, lines, strict=True)

    def region(self, j):
        """Tasks of one region together, so that small caches hit."""
        return cat.cell(self.field.geo.pos[j], C["cell"]), int(j)

    def items(self, plan):
        """Lines of the control items, in plan order."""
        def place(x):
            j = x["centre"] if "centre" in x else min(map(int, x["centres"]))
            return self.region(j), x.get("t", 0), x["id"]
        found = dict(self.lines("items", sorted(plan, key=place), lambda x: x["id"], _task))
        return [found.pop(x["id"]) for x in plan]

    def hits(self, wanted, sets, rows):
        """Lines of the real-date blocks, in block order."""
        def jobs():
            return shard_jobs(self.field, self.halves, wanted, sets, HALVES_USED[self.step], rows)
        total = sum(1 for _ in jobs())
        return [line for _, line in self.lines("hits", jobs(), lambda x: x[0], _real_hits, total=total, chunk=8)]

    def labels(self, part, hits, g6):
        """The labels of every hit, as {id(hit): result of label_hit}."""
        lines = self.lines("labels" + part, [(h, g6) for h in hits], lambda x: release.digest(shard_bytes(list(x))),
                           _label, "labels", chunk=4)
        return {id(h): unpack(json.loads(line))[1] for h, (_, line) in zip(hits, lines, strict=True)}

    def slid(self, candidates, levels):
        """Hits of the slid control at the frozen thresholds, per replicate in
        the order of the candidates."""
        jobs = [(rep, n, row, levels[row[3]]) for rep, subset in enumerate(candidates)
                for n, row in enumerate(subset) if row[3] in levels]
        jobs.sort(key=lambda x: (self.region(x[2][0][0]), x[0], x[1]))
        found = {tuple(k): line for k, line in self.lines("slid", jobs, lambda x: [x[0], x[1]], _moved, chunk=8)}
        out = [[] for _ in candidates]
        for (rep, n), line in sorted(found.items()):
            out[rep].extend(unpack(json.loads(line))[1])
        return out

    def finish(self):
        """After the result is written. Nothing of the released data stays."""
        patient(lambda: release.remove_work([], self.prefix))


def _task(args):
    field, meta, halves = _WORK[:3]
    return task(field, meta, halves, args)


def task(field, meta, halves, item):
    # No clock enters a result: a slow item is never skipped or altered.
    # Only the stage bound in main() stops the whole run, with an error.
    if item["kind"] == "N":
        return slid(field, meta, halves, item["centre"])
    return cat.test_item(field, meta, item)


def _site_mask(j):
    field, meta = _WORK[:2]
    return [meta.mask(j, field.cal.grid, d) for d in C["durations"]]


def field_values(field, block):
    _, d, members, ix, _ = block
    times = np.broadcast_to(ix, (len(members), len(ix)))
    return tuple(cat.gather(series, times) for series in field.series(members, d)[:2])


def _available(block):
    return field_values(_WORK[0], block)


def _real(job):
    field, meta = _WORK[:2]
    return _block_hits(field, meta, *job)


def collect_targets(pools, field, members, d, ix, valid, rng):
    """Bounded, seeded priority reservoirs on unmasked raw exposure only."""
    use = ix[cat.evaluable(valid)]
    if not len(use):
        return
    j, cal, geo = members[0], field.cal, field.geo
    minima = C["minima"]

    def add(pool, indices, extra=None):
        if not len(indices):
            return
        save = pools[pool]
        limit = (minima["paired"] + 8*minima["artefact"] + 4*minima["positive"]
                 if pool == "all" else minima["positive"])
        priority = rng.random(len(indices))
        select = np.flatnonzero(priority < save[-1][0]) if len(save) == limit else np.arange(len(indices))
        for k in select:
            i = indices[k]
            spec = dict(centre=j, members=members, t=int(cal.grid[i]), d=d)
            present = [m for m, z in zip(members, valid[:, 1, i - ix[0]]) if np.isfinite(z)]
            spec["three"] = present[:C["campaign_sites"]]
            if extra:
                spec.update(extra(k, i, present))
            save.append((priority[k], spec))
        if len(select):
            save.sort(key=lambda x: x[0])
            del save[limit:]

    add("all", use)
    for k, site in enumerate(members):
        names = geo.sites[site].names
        if len(names) < 2:
            continue
        measured = np.stack([np.isfinite(field.measure(n, d).raw[use, 0]) for n in names])
        multi = (measured.sum(axis=0) >= 2) & np.isfinite(valid[k, 1, use - ix[0]])
        def extra(_, i, present):
            three = present[:C["campaign_sites"]]
            if site not in three:
                three[-1] = site
            name = next(n for n in names if np.isfinite(field.measure(n, d).raw[i, 0]))
            return dict(multi=site, station=name, three=three)
        add("multi", use[multi], extra)
        use = use[~multi]
    use = ix[cat.evaluable(valid)]
    # Require five common, measured seasons for the three chosen sites.
    years = [y for y in range(-C["years"], C["years"] + 1) if y]
    refs = np.stack([cal.moves[y][use] for y in years])
    available = refs >= 0
    good = np.isfinite(valid[:, 1, use - ix[0]])
    for site, chosen in zip(members, good & (np.cumsum(good, axis=0) <= C["campaign_sites"])):
        available &= ~chosen | np.isfinite(field.vector(site, d)[refs, 0])
    enough = available.sum(axis=0) >= C["seasonal_years"]
    seasons = available[:, enough]
    add("seasonal", use[enough], lambda k, i, present: dict(
        available_years=[y for y, ok in zip(years, seasons[:, k]) if ok]))

    # Bind the onset and its distinct eligible grid times as one group.
    key = tuple(sorted(members))
    groups = pools["prior"]
    if len(use) > 1:
        prior = cal.moves[-C["prior_years"]][use]
        counts = np.where(prior >= 0, np.arange(len(use)) - use.searchsorted(prior), 0)
        if counts.max() > 0:
            end = int(rng.choice(np.flatnonzero(counts == counts.max())))
            onset = int(cal.grid[use[end]])
            before = cal.grid[use[:end]]
            before = before[before >= cat.shift(onset, -C["prior_years"])]
            if len(before) and (key not in groups or len(before) > len(groups[key][1]["prior"])):
                groups[key] = (rng.random(), dict(centre=j, members=members, onset=onset, d=d,
                                                   prior=before.tolist()))


def add_loaded(pools, field):
    """The L8 pool: targets whose three injected sites have loading predictions."""
    for groups in pools.values():
        groups["loaded"] = [spec for spec in groups["all"] if cat.loading_ready(field, spec)]
    return pools


def availability(field, meta, tiles, pool=None):
    parts, centres = [], set()
    ranks = defaultdict(Counter)
    unmasked, masked, targets = Counter(), Counter(), {}
    years = field.cal.years
    rng = np.random.default_rng(C["seed_control"])
    sites = range(len(field.geo.sites))
    if pool:
        flags = list(pool.map(_site_mask, sites, chunksize=8))
    else:
        flags = [[meta.mask(j, field.cal.grid, d) for d in C["durations"]] for j in sites]
    meta.site_masks = dict(zip(C["durations"], np.asarray(flags).transpose(1, 0, 2)))
    work = blocks(field)
    if pool:
        work = zip(work, pool.map(_available, blocks(field), chunksize=8, buffersize=2*C["workers"]))
    else:
        work = ((b, field_values(field, b)) for b in work)
    for (unit, d, members, ix, pop), data in work:
        r, v = map(cat.evaluable, data)
        mask = meta.site_masks[d][np.asarray(members)[:, None], ix].any(axis=0)
        j, rank = members[0], int(pop.split("/")[1])
        centres.add(j)
        rows = np.empty(len(ix), dtype=ROW)
        rows["centre"], rows["index"], rows["duration"], rows["rank"] = j, ix, d, rank
        rows["valid"], rows["mask"] = r.astype(int) + 2 * v, mask
        parts.append(rows)
        ranks[unit][rank] += int(r.sum())
        unmasked[unit, pop] += int((r & ~mask).sum())
        region = cat.cell(field.geo.pos[j], C["region"])
        for epoch, count in zip(*np.unique(years[ix[r & mask]] // C["epoch"] * C["epoch"], return_counts=True)):
            masked[unit, region, int(epoch)] += int(count)
        pools = targets.setdefault(pop, dict(all=[], multi=[], seasonal=[], prior={}))
        valid = data[0].copy()
        valid[:, :, mask] = np.nan
        collect_targets(pools, field, members, d, ix, valid, rng)
    dominant = {s.unit: min(ranks[s.unit], key=lambda k: (-ranks[s.unit][k], k), default=-1)
                for s in field.geo.sites}
    halves = cat.split_units(dominant, tiles)
    factor = C["grid"] / C["year_days"]
    table = [[u, halves[u], p, n*factor] for (u, p), n in sorted(unmasked.items())]
    rate = cat.provisional(table)
    for groups in targets.values():
        groups["prior"] = sorted(groups["prior"].values(), key=lambda pair: pair[0])
    pools = {p: {k: [spec for _, spec in rows] for k, rows in groups.items()} for p, groups in targets.items()}
    add_loaded(pools, field)
    dropped = Counter(unmasked_items=0, unmasked_rows=0)
    plan = cat.schedule(pools, cat.recall_items(field, meta, dropped), centres)
    summary = dict(halves=halves, rate=rate, exposure=table, controls=plan, minima=C["minima"],
                   denominators=cat.denominators(pools, plan), recall_dropped=dict(dropped),
                   masked=[[u, region, epoch, halves[u], n*factor] for (u, region, epoch), n in sorted(masked.items())])
    buffer = io.BytesIO()
    np.savez_compressed(buffer, rows=np.concatenate(parts),
                        masks=np.packbits(np.stack(list(meta.site_masks.values())), axis=-1))
    write("rows.npz", buffer.getvalue())
    write("availability.json", encode(dict(summary, rows=release.digest(buffer.getvalue()))))


def bind():
    tables = {name: release.digest(read(name)) for name in TABLES}
    data = json.loads(read("availability.json"))
    if data.pop("rows") != tables["rows.npz"] or cat.provisional(data["exposure"]) != data["rate"]:
        raise release.Refusal("inconsistent availability")
    if data["minima"] != C["minima"]:
        raise release.Refusal("wrong denominators")
    registration(release.BINDING, dict(data, tables=tables, inputs=release.digest((release.ROOT / release.INPUTS).read_bytes())))


def slid(field, meta, halves, j):
    """One centre task. Return sufficient rows to join across units."""
    rows, subset, counts = defaultdict(list), defaultdict(list), Counter()
    half = halves[field.geo.sites[j].unit]
    for d in C["durations"]:
        for members, ix, pop in field.geo.neighbourhoods(j, field.cal.grid, d):
            for rep in range(C["replicates"]):
                years = cat.slides(j, rep)[:len(members)]
                data = cat.batch(field, meta, members, ix, d, years)
                masks = data[-1]
                include = np.zeros(len(ix), bool)
                for k, name in enumerate(("raw", "residual")):
                    values = data[1+k]
                    counts[pop, name] += int((cat.evaluable(values) & ~masks).sum())
                    take = cat.exceeds(values, cat.LADDER[0])
                    if not take.any():
                        continue
                    include |= take
                    for i, t in enumerate(cat.LADDER):
                        levels = (t, np.inf) if k == 0 else (np.inf, t)
                        found = cat.hits(field, members, d, pop, half, years, data, levels)
                        rows[rep, name, i].extend(h for h in found if not h.masked)
                if include.any():
                    subset[rep].append([members, ix[include].tolist(), d, pop, half, years])
    return counts, subset, rows


def control_jobs(field, meta, binding, plan, pool=None):
    return (pool.map(_task, plan, buffersize=C["workers"] * 2) if pool else
            (task(field, meta, binding["halves"], x) for x in plan))


def controls(field, meta, binding, pool=None, results_in_order=None):
    """results_in_order: the task results of a merge, in plan order."""
    plan = binding["controls"]
    jobs = control_jobs(field, meta, binding, plan, pool) if results_in_order is None else results_in_order
    return aggregate_controls(field, binding, plan, jobs)


def aggregate_controls(field, binding, plan, jobs, keep=lambda result: result):
    """keep: what to hold of a finished item result, for example its bytes."""
    populations = sorted({row[2] for row in binding["exposure"]})
    pooled = {p: {k: [[0]*len(cat.LADDER), 0.] for k in ("raw", "residual")} for p in populations}
    results, failed, rows = [], [], defaultdict(list)
    candidates = [[] for _ in range(C["replicates"])]
    complete = True
    dropped = Counter()
    for item, result in zip(plan, jobs, strict=True):
        if result is None or (isinstance(result, dict) and result["failed"]):
            failed.append(item["id"])
        if item["kind"] != "N":
            result = result if result else dict(item, outcomes=[], failed=True)
            dropped["items"] += not result.get("eligible", True)
            dropped["rows"] += result.get("dropped_rows", 0)
            results.append(keep(result))
            continue
        if result is None:
            complete = False
            continue
        exposure, subset, parts = result
        for key, hits in parts.items():
            rows[key].extend(hits)
        for rep, selected in subset.items():
            candidates[rep].extend(selected)
        for (p, k), n in exposure.items():
            pooled[p][k][1] += n * C["grid"] / C["year_days"]
    for (_, name, i), hits in rows.items():
        for ep in cat.join(hits, field.geo):
            pooled[ep.peak.pop][name][0][i] += 1
    return dict(pooled=pooled, candidates=candidates, results=results, failed=failed, complete=complete,
                summary=dict(tasks=len(plan), failures=len(failed),
                             dropped_items=dropped["items"], dropped_rows=dropped["rows"]))


def splice(whole, parts):
    """The bytes of `whole` with encoded list elements in the place of its one
    mark, piece by piece: joined they would need their size once more."""
    before, after = whole.split(json.dumps(MARK).encode())
    yield before + b"["
    for k, part in enumerate(parts):
        yield b"," + part if k else part
    yield b"]" + after


MARK = "T026 list"
SCAN_JSON = json.JSONDecoder()


def elements(text, start):
    """Decode the elements of a JSON list one by one, from behind its bracket.
    Returns the position of the closing bracket."""
    while text[start] != "]":
        value, start = SCAN_JSON.raw_decode(text, start)
        yield value
        start += text[start] == ","
    return start


def read_controls(data, binding=None):
    """The control results without what no later step reads. The item results
    are the bulk. Only the thresholds need them (then `binding` is given), and
    of them only the outcomes at threshold pairs that some step can select."""
    text = data.decode("ascii")
    del data
    mark = '"results":['
    start, end = text.index(mark) + len(mark), text.rindex('],"summary":')
    out = json.loads(text[:start] + text[end:])
    if binding is None:
        return out
    base = base_levels(binding, out)
    pairs = {(p, *pair) for s in range(len(cat.LADDER)) for p, pair in cat.raised(base, s).items()}

    def slim(item):
        kept = {k: v for k, v in item.items() if k in ("kind", "eligible", "failed", "pop", "mm", "ramp", "matched")}
        kept["outcomes"] = [dict(x, labels={"8": x["labels"]["8"]}) for x in item["outcomes"]
                            if (x["pop"], *x["thresholds"]) in pairs]
        return kept
    out["results"] = list(map(slim, elements(text, start)))
    return out


def base_levels(binding, result):
    return cat.bases(result["pooled"], binding["rate"]) if result["complete"] else {}


def thresholds(binding, result):
    base = base_levels(binding, result)
    gates = {str(s): cat.gate_step(base, s, result["results"], binding["denominators"]) for s in range(len(cat.LADDER))}
    return dict(base={p: [cat.LADDER[i] for i in v] for p, v in base.items()}, steps=gates,
                counts=result["pooled"])


def restore_rows(field, meta, blob):
    """Use the verified row table for exposure eligibility and centre masks.
    Slid sites use the separately bound site masks at their own indices."""
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        rows = archive["rows"]
        flags = np.unpackbits(archive["masks"], axis=-1, count=len(field.cal.grid)).view(bool)
    if rows.dtype != ROW or flags.shape != (len(C["durations"]), len(field.geo.sites), len(field.cal.grid)):
        raise release.Refusal("invalid availability layout")
    meta.site_masks = dict(zip(C["durations"], flags))
    return rows


def _block_hits(field, meta, block, half, levels, mask):
    unit, d, members, ix, p = block
    years = (0,) * len(members)
    data = cat.batch(field, meta, members, ix, d, years, mask)
    return list(cat.hits(field, members, d, p, half, years, data, levels))


def real_blocks(field, rows=None):
    """Every scan block in the fixed order, trimmed to the bound valid rows.
    Yields (position, block, mask); position is the block's place in the order."""
    cursor = 0
    for position, block in enumerate(blocks(field)):
        unit, d, members, ix, p = block
        mask = None
        if rows is not None:
            saved = rows[cursor:cursor + len(ix)]
            cursor += len(ix)
            if (not np.array_equal(ix, saved["index"]) or (saved["centre"] != members[0]).any()
                    or (saved["duration"] != d).any() or (saved["rank"] != int(p.split("/")[1])).any()):
                raise release.Refusal("availability key mismatch")
            valid = saved["valid"] != 0
            mask = saved["mask"][valid]
            block = unit, d, members, ix[valid], p
        yield position, block, mask
    if rows is not None and cursor != len(rows):
        raise release.Refusal("extra availability rows")


def real_hits(field, meta, halves, half, levels, rows=None, pool=None):
    def jobs():
        for _, block, mask in real_blocks(field, rows):
            unit, p = block[0], block[4]
            if halves[unit] == half and p in levels and len(block[3]):
                yield block, half, levels[p], mask

    batches = (pool.map(_real, jobs(), chunksize=8, buffersize=C["workers"]*2) if pool else
               (_block_hits(field, meta, *job) for job in jobs()))
    for batch in batches:
        yield from batch


def _multi_hits(field, meta, block, half, level_sets, mask):
    """One measurement of a block, its hits at several threshold sets. Same
    values as one _block_hits call per set; batch is deterministic."""
    unit, d, members, ix, p = block
    years = (0,) * len(members)
    data = cat.batch(field, meta, members, ix, d, years, mask)
    return {name: list(cat.hits(field, members, d, p, half, years, data, levels[p]))
            for name, levels in level_sets.items() if p in levels}


def _real_hits(job):
    return _real_multi(job)[1]


def _label(job):
    return cat.label_hit(*_WORK[:2], *job)


def _moved(job):
    field, meta = _WORK[:2]
    (members, ix, d, p, half, years), levels = job[2:]
    data = cat.batch(field, meta, members, np.asarray(ix), d, years)
    return list(cat.hits(field, members, d, p, half, years, data, levels))


def _real_multi(job):
    field, meta = _WORK[:2]
    position, rest = job[0], job[1:]
    return position, _multi_hits(field, meta, *rest)


def shard_jobs(field, halves, wanted, level_sets, halves_used, rows=None):
    for position, block, mask in real_blocks(field, rows):
        unit, p = block[0], block[4]
        if (unit in wanted and halves[unit] in halves_used and len(block[3])
                and any(p in levels for levels in level_sets.values())):
            yield position, block, halves[unit], level_sets, mask


def shard_hits(field, meta, halves, wanted, level_sets, halves_used, rows=None, pool=None):
    """Hits of the blocks whose unit is in `wanted`, keyed by block position."""
    jobs = shard_jobs(field, halves, wanted, level_sets, halves_used, rows)
    results = (pool.map(_real_multi, jobs, chunksize=8, buffersize=C["workers"]*2) if pool else
               ((job[0], _multi_hits(field, meta, *job[1:])) for job in jobs))
    return [[position, found] for position, found in results]


def labelled(field, meta, hits, gates, closed=(), known=None):
    return [cat.label_episode(ep, field, meta, gates["G6"], known) for ep in cat.join(hits, field.geo, closed)]


def calibration(binding, steps, field, meta, rows=None, pool=None, source=None, stage=None):
    """source(s), if given, returns the merged hits of step s in block order.
    stage, if given, labels the hits in its workers. A label depends on its
    hit alone; the units that close later only regroup the hits."""
    current, known = {}, {}
    def evaluate(s, gates, closed):
        if s not in current:
            current.clear()
            current[s] = (source(s) if source else
                          list(real_hits(field, meta, binding["halves"], cat.CAL, gates["thresholds"], rows, pool)))
            known.clear()
            if stage:
                known.update(stage.labels(str(s), [h for h in current[s] if h.unit not in closed], gates["G6"]))
        return labelled(field, meta, current[s], gates, closed, known)
    return cat.descent({int(k): v for k, v in steps.items()}, binding["exposure"], evaluate)


def record(ep, gates, field, clustered, slid=False, closed=()):
    h = ep.peak
    summary = cat.summarise(ep, gates, set(clustered).union(closed), slid)
    kind = h.kind if h.kind != cat.LOCAL or gates["G3"] else "class withheld"
    return dict(unit=h.unit, centre=h.centre, peak=h.t, duration=h.d, half=h.half, masked=h.masked,
                closed=h.unit in closed, clustered=h.unit in clustered, raw=h.raw,
                first=ep.first, last=ep.last, population=h.pop, strength=h.strength, d3=h.d3,
                coherence=h.coherence, kind=kind, labels=ep.labels, fired=sorted(ep.fired), summary=summary,
                witnesses=[dict(t=r.t, duration=r.d, sites=[(j, int(field.cal.grid[i])) for j, i in r.witnesses])
                           for r in ep.parts])


def cross_match(rows, prior, geo):
    """Descriptive linkage using overlapping transition spans and any pair
    of footprint sites within the registered joining distance."""
    forward, reverse = {}, {i: [] for i in range(len(prior))}
    for i, row in enumerate(rows):
        if row["last"] >= release.lock.LOCK_MJD:
            continue
        forward[i] = []
        sites = {k for part in row["witnesses"] for k, _ in part["sites"]}
        for j, other in enumerate(prior):
            if other["last"] < row["first"] or other["first"] > row["last"]:
                continue
            if any(np.any(cat.km(*geo.pos[k], np.asarray(other["lat"]), np.asarray(other["lon"]))
                          <= C["join"]) for k in sites):
                forward[i].append(j)
                reverse[j].append(i)
    return dict(T026_to_T021=forward, T021_to_T026=reverse,
                rule="Overlapping transition spans and at least one pair of footprint sites within 100 km.")


def listed(field, meta, hits, gates, closed, known=None):
    # Closed units must neither bridge nor absorb surviving components.
    kept, removed = [], defaultdict(list)
    for h in hits:
        (removed[h.unit] if h.unit in closed else kept).append(h)
    yield from labelled(field, meta, kept, gates, known=known)
    for unit in sorted(removed):
        yield from labelled(field, meta, removed[unit], gates, known=known)


def counts():
    return dict(real=Counter(), slid=Counter())


def accumulate(table, key, row):
    count = table[key]
    count["episodes"] += 1
    count["class/" + row["kind"]] += 1
    count["cause unknown"] += int(row["summary"] == "cause unknown")
    for k, v in row["labels"].items():
        if key == "real" or k != 10:
            count[f"label/{k}/{v}"] += 1
    for k in row["fired"]:
        count[f"fires/{k}"] += 1


def scan(binding, gates, frozen, controls_result, field, meta, rows=None, pool=None, prior=(), source=None,
         stage=None):
    """source(half), if given, returns the merged real hits of a half in block order.
    stage, if given, measures the slid hits and labels all hits in its workers."""
    closed = frozen["closed"]
    eps = []
    for half in (cat.CAL, cat.EVAL):
        hits = (source(half) if source else
                list(real_hits(field, meta, binding["halves"], half, frozen["thresholds"], rows, pool)))
        known = stage.labels(half, hits, gates["G6"]) if stage else None
        eps.extend(listed(field, meta, hits, gates, closed, known))
    cat.busy_dates(eps, field.geo, field.cal.grid)
    evaluation = [e for e in eps if e.peak.half == cat.EVAL and e.peak.unit not in closed]
    clustered = cat.clusters(evaluation, gates["enabled"])
    records = [record(ep, gates, field, clustered, closed=closed) for ep in eps]
    units = {u: dict(counts(), half=half, closed=u in closed, clustered=u in clustered)
             for u, half in binding["halves"].items()}
    populations = {}
    for p in sorted({r[2] for r in binding["exposure"]}):
        opened = p in frozen["thresholds"]
        reason = "open" if opened else ("G2" if p in gates.get("G2", {}) else "no base or above ladder")
        populations[p] = dict(counts(), reason=reason, thresholds=frozen["thresholds"].get(p))

    def add(row, key):
        accumulate(units[row["unit"]], key, row)
        accumulate(populations[row["population"]], key, row)

    for row in records:
        add(row, "real")
    measured = stage.slid(controls_result["candidates"], frozen["thresholds"]) if stage else None
    known = stage.labels("slid", [h for hits in measured for h in hits], gates["G6"]) if stage else None
    for rep, subset in enumerate(controls_result["candidates"]):
        moved = measured[rep] if stage else []
        for members, ix, d, p, half, years in () if stage else subset:
            if p not in frozen["thresholds"]:
                continue
            data = cat.batch(field, meta, members, np.asarray(ix), d, years)
            moved.extend(cat.hits(field, members, d, p, half, years, data, frozen["thresholds"][p]))
        for ep in listed(field, meta, moved, gates, closed, known):
            add(record(ep, gates, field, clustered, slid=True, closed=closed), "slid")
    return dict(episodes=records, clustered=clustered, closed=closed, populations=populations,
                units=units, replicates=C["replicates"], cross_match=cross_match(records, prior, field.geo),
                calibration=frozen, gates=gates, masked=binding.get("masked", []),
                denominators=binding.get("denominators", {}), rate=binding.get("rate"),
                recall_dropped=binding.get("recall_dropped", {}), slid_counts=controls_result.get("pooled", {}),
                weaknesses=[
                    "Clustering on the evaluation half can escape calibration on the other half.",
                    "Calibration counts unknown real signals as accidental. Only 9 to 16 episodes can pass, depending on exposure.",
                    "Masking preferentially removes active regions and epochs. The criteria say nothing there."],
                conventions=[
                    "A raw episode has a raw exceedance at its peak.",
                    "Separate slid thresholds allow up to twice the target rate for the union.",
                    "The criteria give no guaranteed bound on accidental episodes."],
                summary=dict(count=len(records), unknown=sum(r["summary"] == "cause unknown" for r in records),
                             unlabelled=len(cat.unlabelled(evaluation, gates["enabled"]))))


# Machine speed. A short fixed benchmark on records before 2019 (locked
# loader). Its result sets shard weights and stage bounds only, never a value.
SPEED_DIR = "experiments/T026"


def blas_core(module):
    """The kernel set the bundled OpenBLAS of numpy or scipy actually runs."""
    folder = Path(module.__file__).resolve().parent.parent / (module.__name__ + ".libs")
    for path in sorted(folder.glob("libscipy_openblas*.dll")) + sorted(folder.glob("libscipy_openblas*.so*")):
        lib = ctypes.CDLL(str(path))
        for name in ("scipy_openblas_get_corename64_", "scipy_openblas_get_corename", "openblas_get_corename"):
            f = getattr(lib, name, None)
            if f is not None:
                f.restype = ctypes.c_char_p
                return f().decode()
    return None


def host_hash():
    """The machine, identified without its name: sha256 of the hostname, 12 hex digits."""
    return hashlib.sha256(platform.node().encode()).hexdigest()[:12]


BLAS_ENV = dict(openblas_coretype="Haswell", mkl_cbwr="AVX2", openblas_threads="1")


def check_libraries(libraries):
    """Refuse unless the BLAS kernels are known and pinned as set above."""
    for key in ("numpy_blas_core", "scipy_blas_core"):
        if not libraries.get(key):
            raise release.Refusal(f"BLAS kernel unknown: {key}")
    for key, value in BLAS_ENV.items():
        if libraries.get(key) != value:
            raise release.Refusal(f"BLAS setting differs: {key}")
    return libraries


def environment():
    """Libraries and BLAS kernels that could change a computed value, and the machine."""
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return dict(libraries=check_libraries(dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                               blas=f"{blas.get('name')} {blas.get('version')}",
                               openblas_coretype=os.environ.get("OPENBLAS_CORETYPE"),
                               mkl_cbwr=os.environ.get("MKL_CBWR"),
                               openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
                               numpy_blas_core=blas_core(np), scipy_blas_core=blas_core(scipy))),
                host=host_hash(), cpu=platform.processor(), threads=os.cpu_count())


def _speed_info(name):
    a, m = release.speed_station(name)
    if len(a["mjd"]):
        return name, (float(m["lat"]), float(m["lon"]), int(a["mjd"][0]), int(a["mjd"][-1]))


_SPEED = {}


def _speed_task(args):
    network, tid, lo, centre = args
    if tid not in _SPEED:
        geo = cat.Geometry(network)
        field = cat.Field(geo, cat.Calendar(lo, release.lock.LOCK_MJD),
                          lambda n: cat.Daily.from_arrays(release.speed_station(n)[0]))
        _SPEED[tid] = field, cat.Metadata(geo)
    field, meta = _SPEED[tid]
    counts, _, _ = slid(field, meta, {tid: cat.CAL}, centre)
    return sum(counts.values())


def speed_workload():
    """The fixed work: the metadata pass over all records before 2019, then
    the slid control of the first centres of the densest development tile."""
    tiles = json.loads((release.ROOT / release.TILES).read_bytes())["tiles"]
    with ProcessPoolExecutor(C["workers"]) as pool:
        data = dict(x for x in pool.map(_speed_info, release.speed_names(), chunksize=32) if x)
        network = cat.sites(data, tiles)
        ids = sorted((k for k, t in tiles.items() if t["run"] and cat.development(t)),
                     key=lambda k: (tiles[k]["core_stations"], k))
        tid = ids[-1]
        geo, lo = cat.Geometry(network), min(s.start for s in network)
        grid = cat.Calendar(lo, release.lock.LOCK_MJD).grid
        centres = [i for i, s in enumerate(network) if s.unit == tid
                   and next(geo.neighbourhoods(i, grid, C["durations"][0]), None) is not None]
        jobs = [(network, tid, lo, i) for i in centres[:C["speed_centres"]]]
        return sum(pool.map(_speed_task, jobs))


def speed(machine):
    env = environment()
    start = time.perf_counter()
    work = speed_workload()
    seconds = time.perf_counter() - start
    reference = C["speed_reference_s"]
    record = dict(env, machine=machine, seconds=round(seconds, 1), reference_seconds=reference, work=work,
                  speed=round(reference / seconds, 3) if reference else None)
    path = release.ROOT / SPEED_DIR / f"speed_{machine}.json"
    path.write_bytes(encode(record) + b"\n")
    print(f"relative speed {record['speed']} ({seconds:.0f} s, reference {reference} s)")


def machines():
    """The recorded speeds, committed before `inputs`. Fastest first; the
    shard number of a machine is its place in this list."""
    files = sorted(p.relative_to(release.ROOT).as_posix()
                   for p in (release.ROOT / SPEED_DIR).glob("speed_*.json"))
    if not files:
        raise release.Refusal("no machine speed recorded")
    hashes = release._committed(files)
    rows = []
    for rel in files:
        row = json.loads((release.ROOT / rel).read_bytes())
        if not row.get("speed") or row["speed"] <= 0:
            raise release.Refusal("invalid machine speed")
        if Path(rel).stem != "speed_" + row["machine"]:
            raise release.Refusal("speed file name differs from its machine label")
        rows.append(dict(machine=row["machine"], host=row["host"], cpu=row["cpu"], speed=row["speed"],
                         file=rel, sha256=hashes[rel]))
    rows.sort(key=lambda r: (-r["speed"], r["machine"]))
    weights = [max(1, min(999, round(100 * r["speed"]))) for r in rows]
    return rows, weights


def bound_hours(step, how, inventory, host):
    """Estimate x share / relative speed x factor, section 10. None: no bound."""
    if step not in C["estimate_hours"]:
        return None
    rows = inventory.get("machines") or []
    speeds = {r["host"]: r["speed"] for r in rows}
    if host not in speeds:
        raise release.Refusal("this machine has no recorded speed")
    share = 1.
    if how["mode"] == "shard":
        weights = inventory["weights"]
        share = weights[how["shard"] - 1] / sum(weights)
    return C["estimate_hours"][step] * share / speeds[host] * C["bound_factor"]


def check_shard_machine(how, inventory, host):
    if how["weights"] != inventory.get("weights") or how["of"] != len(inventory["weights"]):
        raise release.Refusal("shard weights differ from the inputs file")
    assigned = inventory["machines"][how["shard"] - 1]
    if assigned["machine"] != how["machine"] or assigned["host"] != host:
        raise release.Refusal("shard runs on another machine than the inputs file assigns")


# Sharding. A shard computes part of a step's work; `merge` verifies all
# shards and writes exactly the unsharded step's output, then extends the
# chain. Nothing statistical depends on the partition.
HALVES_USED = {"calibration": (cat.CAL,), "scan": (cat.CAL, cat.EVAL)}


def shard_of(key, weights):
    """Seeded hash of the key into [0, 1), cut at the cumulative weights."""
    value = int.from_bytes(hashlib.sha256(f"T026/{C['seed_split']}/{key}".encode()).digest()[:8], "big")
    edge = value * sum(weights) >> 64
    total = 0
    for k, w in enumerate(weights, 1):
        total += w
        if edge < total:
            return k
    raise AssertionError("unreachable")


def all_keys(step, binding):
    if step == "controls":
        return "item", [x["id"] for x in binding["controls"]]
    return "unit", sorted(binding["halves"])


def shard_keys(step, binding, k, weights):
    tag, keys = all_keys(step, binding)
    return [x for x in keys if shard_of(f"{tag}/{x}", weights) == k]


def level_sets(step, inputs):
    if step == "calibration":
        return {str(s): g["thresholds"] for s, g in inputs["decision"]["steps"].items()}
    return {"frozen": inputs["frozen"]["thresholds"]}


def pack(v):
    """Lossless JSON transport of task results, including Hits, tuples,
    non-string keys and infinities. Values only; types as the merge needs them."""
    if isinstance(v, cat.Hit):
        return {"$hit": [pack(getattr(v, f.name)) for f in dataclass_fields(cat.Hit)]}
    if isinstance(v, tuple):
        return {"$tuple": [pack(x) for x in v]}
    if isinstance(v, Counter):
        return {"$counter": [[pack(k), pack(x)] for k, x in v.items()]}
    if isinstance(v, dict):
        return {"$dict": [[pack(k), pack(x)] for k, x in v.items()]}
    if isinstance(v, (set, frozenset)):
        return {"$set": [pack(x) for x in sorted(v)]}
    if isinstance(v, (list, np.ndarray)):
        return [pack(x) for x in (v.tolist() if isinstance(v, np.ndarray) else v)]
    if isinstance(v, np.generic):
        return v.item()
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    raise TypeError(type(v))


def unpack(v):
    if isinstance(v, list):
        return [unpack(x) for x in v]
    if isinstance(v, dict):
        (tag, body), = v.items()
        if tag == "$hit":
            return cat.Hit(*map(unpack, body))
        if tag == "$tuple":
            return tuple(map(unpack, body))
        if tag == "$counter":
            return Counter({unpack(k): unpack(x) for k, x in body})
        if tag == "$dict":
            return {unpack(k): unpack(x) for k, x in body}
        if tag == "$set":
            return set(map(unpack, body))
        raise release.Refusal("invalid shard record")
    return v


def shard_bytes(record):
    return json.dumps(pack(record), separators=(",", ":"), allow_nan=True).encode()


def shard_payload(step, binding, field, meta, rows, pool, inputs, k, weights):
    keys = shard_keys(step, binding, k, weights)
    if step == "controls":
        wanted = set(keys)
        mine = [x for x in binding["controls"] if x["id"] in wanted]
        return dict(keys=keys, results=[[x["id"], r] for x, r in
                                        zip(mine, control_jobs(field, meta, binding, mine, pool), strict=True)])
    if step == "scan" and inputs["frozen"]["step"] is None:
        return dict(keys=keys, blocks=[])
    return dict(keys=keys, blocks=shard_hits(field, meta, binding["halves"], set(keys), level_sets(step, inputs),
                                             HALVES_USED[step], rows, pool))


def shard_name(how):
    return f"{how['stage']}_shard{how['shard']}of{how['of']}"


def shard_file(stage, binding, inputs, rows, k, weights, expected, label):
    """The bytes of shard_record(shard_payload(...)) in pieces, from the
    finished blocks, and the link still without their hash."""
    step = stage.step
    keys = shard_keys(step, binding, k, weights)
    wanted = set(keys)
    if step == "controls":
        name, lines = "results", stage.items([x for x in binding["controls"] if x["id"] in wanted])
    else:
        name, lines = "blocks", stage.hits(wanted, level_sets(step, inputs), rows)
    head, link = shard_record(step, {"keys": keys, name: MARK}, k, weights, expected, label)
    return lambda: splice(head, lines), json.loads(link)


def read_record(body, name):
    """A shard record without its results, and an iterator over the results.
    They are unpacked one by one: together they need many times their bytes."""
    text = body.decode("ascii")
    mark = f'["{name}",['
    probe = shard_bytes({"payload": {name: []}}).decode()
    tail = probe[probe.index(mark) + len(mark):]
    if mark not in text or not text.endswith(tail):
        raise release.Refusal("invalid shard record")
    start = text.index(mark) + len(mark)

    def results():
        if len(text) - len(tail) != (yield from map_elements(text, start)):
            raise release.Refusal("invalid shard record")
    return unpack(json.loads(text[:start] + tail)), results()


def map_elements(text, start):
    source = elements(text, start)
    while True:
        try:
            value = next(source)
        except StopIteration as stop:
            return stop.value
        yield unpack(value)


def shard_record(step, payload, k, weights, expected, k_label=None):
    """The shard file and its link: hashes and the chain position it started from."""
    env = environment()
    head = dict(step=step, shard=k, of=len(weights), weights=list(weights), head=expected["head"],
                binding=expected["binding"], previous=expected["previous"], libraries=expected["libraries"],
                machine=dict(label=k_label, host=env["host"], cpu=env["cpu"], threads=env["threads"]))
    body = shard_bytes(dict(head, payload=payload))
    return body, encode(dict(head, sha256=release.digest(body)))


def no_catalogue(binding, inputs):
    history = inputs["frozen"]["history"]
    return dict(summary="no catalogue", history=history,
                reason=history[-1]["reason"] if history else "no open population in both halves",
                controls=inputs["decision"], masked=binding["masked"],
                denominators=binding["denominators"], recall_dropped=binding["recall_dropped"])


def stage_result(step, binding, field, meta, rows, pool, inputs, merged=None, stage=None, keep=None):
    """The output of a sharded step. `merged` replaces the per-unit or
    per-item computation by verified shard results in the canonical order."""
    if step == "controls":
        if keep:
            return aggregate_controls(field, binding, binding["controls"], merged, keep)
        return controls(field, meta, binding, pool, merged)
    steps = inputs["decision"]["steps"]
    if step == "calibration":
        return calibration(binding, steps, field, meta, rows, pool, merged, stage)
    frozen = inputs["frozen"]
    if frozen["step"] is None:
        return no_catalogue(binding, inputs)
    controls_result = inputs["controls"]
    result = scan(binding, steps[str(frozen["step"])], frozen, controls_result, field,
                  meta, rows, pool, inputs["prior"], merged, stage)
    result["base"] = inputs["decision"]["base"]
    result["control_summary"] = controls_result["summary"]
    for p, status in result["populations"].items():
        if status["thresholds"] is None and status["reason"] != "G2":
            status["reason"] = "above ladder" if p in result["base"] else "no base"
    return result


def sources(step, combined):
    """The hits of {position: {level set: hits}} in block order: by ladder step
    for the calibration, by half for the scan."""
    order = sorted(combined)
    if step == "calibration":
        return lambda s: [h for p in order for h in combined[p].get(str(s), [])]
    return lambda half: [h for p in order for h in combined[p].get("frozen", []) if h.half == half]


def merge_shards(step, binding, inputs, envelopes, expected, field=None, meta=None, rows=None, stage=None, keep=None):
    """Refuse unless every shard is present once, from the same commit,
    binding, chain position and library versions, run on the machine the
    inputs file assigns to it, with the weights of the inputs file and exactly the partition those weights imply. Then rebuild
    the unsharded output."""
    n = expected["of"]
    weights = expected["weights"]
    if not weights or len(weights) != n:
        raise release.Refusal("merge count differs from the inputs file")
    if len(envelopes) != n:
        raise release.Refusal("missing shard")
    payloads = []
    for k, (link, body) in enumerate(envelopes, 1):
        entry = json.loads(link)
        if entry.get("sha256") != release.digest(body):
            raise release.Refusal(f"shard {k}: hash mismatch")
        record, results = read_record(body, "results" if step == "controls" else "blocks")
        want = dict(step=step, shard=k, of=n, head=expected["head"], binding=expected["binding"],
                    previous=expected["previous"], libraries=expected["libraries"])
        for key, value in want.items():
            if entry.get(key) != value or record.get(key) != value:
                raise release.Refusal(f"shard {k}: different {key}")
        if entry["weights"] != weights or record["weights"] != weights:
            raise release.Refusal("shard weights differ from the inputs file")
        assigned = expected["machines"][k - 1]
        for machine in (entry.get("machine") or {}, record.get("machine") or {}):
            if machine.get("label") != assigned["machine"] or machine.get("host") != assigned["host"]:
                raise release.Refusal(f"shard {k}: machine differs from the inputs file")
        payloads.append((record["payload"]["keys"], results))
        del body
    tag, keys = all_keys(step, binding)
    seen = set()
    for k, (mine, _) in enumerate(payloads, 1):
        if mine != shard_keys(step, binding, k, weights) or seen & set(mine):
            raise release.Refusal(f"shard {k}: coverage differs from the partition")
        seen.update(mine)
    if seen != set(keys):
        raise release.Refusal("incomplete shard coverage")
    if step == "controls":
        def results():
            owner = {x: k for k, (mine, _) in enumerate(payloads) for x in mine}
            for x in binding["controls"]:
                i, result = next(payloads[owner[x["id"]]][1], (None, None))
                if i != x["id"]:
                    raise release.Refusal("shard results differ from their items")
                yield result
            if any(True for _, rest in payloads for _ in rest):
                raise release.Refusal("shard results differ from their items")
        return stage_result(step, binding, field, meta, rows, None, inputs, results(), stage, keep)
    if step == "scan" and inputs["frozen"]["step"] is None:
        if any(True for _, rest in payloads for _ in rest):
            raise release.Refusal("unexpected shard blocks")
        return no_catalogue(binding, inputs)
    halves, sets = binding["halves"], level_sets(step, inputs)
    units = {position: block[0] for position, block, _ in real_blocks(field, rows)
             if halves[block[0]] in HALVES_USED[step] and len(block[3])
             and any(block[4] in levels for levels in sets.values())}
    combined = {}
    for mine, results in payloads:
        owned, found = set(mine), list(results)
        positions = [p for p, _ in found]
        if sorted(positions) != sorted(p for p, u in units.items() if u in owned) or set(positions) & set(combined):
            raise release.Refusal("shard blocks differ from their units")
        combined.update((p, x) for p, x in found)
    return stage_result(step, binding, field, meta, rows, None, inputs, sources(step, combined), stage)


def position(previous, inventory):
    """What every shard and the merge must share: commit, binding, chain
    position, the weights of the inputs file and the library versions."""
    return dict(head=release._git("rev-parse", "HEAD"), previous=previous,
                binding=release.digest((release.ROOT / release.BINDING).read_bytes()),
                weights=inventory.get("weights"), libraries=environment()["libraries"],
                machines=[dict(machine=r["machine"], host=r["host"]) for r in inventory.get("machines", [])])


def stage_inputs(step):
    out = {}
    if step in ("calibration", "scan"):
        out["decision"] = json.loads(read("thresholds.json"))
    if step == "scan":
        out["frozen"] = json.loads(read("calibration.json"))
        if out["frozen"]["step"] is not None:
            out["controls"] = read_controls(read("controls.json"))
            out["prior"] = release.read_catalogue_released("T021")
    return out


def execute(step, inventory, how=None):
    how = how or dict(mode="full")
    if how["mode"] != "full" and step not in release.SHARDED:
        raise release.Refusal("step cannot be sharded")
    if step == "inputs":
        return inputs(inventory)
    if step == "availability":
        # Loading predictions decide which items can test label 8 (L8 pool).
        field, meta, tiles = context(inventory["end"], True)
        with workers(field, meta) as pool:
            return availability(field, meta, tiles, pool)
    if step == "bind":
        return bind()
    binding, previous = prerequisites(step, read)
    if step == "thresholds":
        result = thresholds(binding, read_controls(read("controls.json"), binding))
        if not complete(step, dict.fromkeys(("head", "binding"), None) | dict(previous=previous)):
            publish("thresholds_full", step, lambda: [encode(result)], dict(step=step, previous=previous))
    else:
        long_stage(step, inventory, how, binding, previous)


def publish(prefix, name, pieces, link):
    """Write a result, then its link. A stop at any point leaves a state from
    which the same command goes on: the same bytes are accepted, others refused."""
    sha = patient(lambda: release.publish_work(prefix, name + ".json", pieces()))
    patient(lambda: release.publish_work(prefix, name + "_link.json", [encode(dict(link, sha256=sha))]))


def complete(name, expected):
    """Whether a stopped or repeated command finds its result already written."""
    try:
        link = json.loads(read(name + "_link.json"))
    except FileNotFoundError:
        return False
    if link["sha256"] != release.digest(read(name + ".json")):
        raise release.Refusal("damaged result")
    if any(link.get(key, expected[key]) != expected[key] for key in ("head", "binding", "previous")):
        raise release.Refusal("the result belongs to another run")
    return True


class Envelopes:
    """The links and shard files of a merge, read one shard at a time."""
    def __init__(self, names):
        self.names = names
        try:
            self.links = [read(name + "_link.json") for name in names]
        except FileNotFoundError:
            raise release.Refusal("missing shard") from None

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        for name, link in zip(self.names, self.links):
            try:
                yield link, read(name + ".json")
            except FileNotFoundError:
                raise release.Refusal("missing shard") from None


def geometry(end):
    """The network alone, without keeping a series: a merge of controls only joins hits."""
    metadata = {n: (m["lat"], m["lon"], int(a["mjd"][0]), int(a["mjd"][-1]))
                for n, a, m, _ in release.load_station_released()}
    tiles = json.loads((release.ROOT / release.TILES).read_bytes())["tiles"]
    return types.SimpleNamespace(geo=cat.Geometry(cat.sites(metadata, tiles)))


def long_stage(step, inventory, how, binding, previous):
    """controls, calibration and scan: a shard, the merge, or all in one."""
    mode, how = how["mode"], dict(how, stage=step)
    data = stage_inputs(step)
    light = step == "scan" and data["frozen"]["step"] is None
    expected = position(previous, inventory)
    if mode == "shard":
        check_shard_machine(how, inventory, host_hash())
    name = shard_name(how) if mode == "shard" else step
    if complete(name, expected):
        with Stage(step, how, expected, None) as stage:
            stage.finish()                # what a stop right after the last write left behind
        print(f"{name} is complete", flush=True)
        return
    envelopes = None
    if mode == "merge":
        envelopes = Envelopes([shard_name(dict(how, shard=k)) for k in range(1, how["of"] + 1)])
        expected = dict(expected, of=how["of"])
    with Stage(step, how, expected, binding["halves"]) as stage:
        field = meta = rows = link = None
        if mode == "merge" and step == "controls":
            field = geometry(inventory["end"])
        elif not light:
            rows = stage.attach(inventory["end"], lambda field, meta: restore_rows(field, meta, read("rows.npz")))
            field, meta = stage.field, stage.meta
        if mode == "shard":
            k, weights = how["shard"], how["weights"]
            if light:
                payload = shard_payload(step, binding, None, None, None, None, data, k, weights)
                body, link = shard_record(step, payload, k, weights, expected, how["machine"])
                pieces, link = lambda: [body], json.loads(link)
            else:
                pieces, link = shard_file(stage, binding, data, rows, k, weights, expected, how["machine"])
        else:
            if mode == "merge":
                result = merge_shards(step, binding, data, envelopes, expected, field, meta, rows, stage, encode)
            elif light:
                result = no_catalogue(binding, data)
            elif step == "controls":
                lines = stage.items(binding["controls"])
                result = stage_result(step, binding, field, meta, rows, None, data,
                                      (unpack(json.loads(x))[1] for x in lines), stage, encode)
            else:
                lines = stage.hits(set(binding["halves"]), level_sets(step, data), rows)
                combined = dict(unpack(json.loads(x)) for x in lines)
                result = stage_result(step, binding, field, meta, rows, None, data, sources(step, combined), stage)
            pieces = (lambda: splice(encode(dict(result, results=MARK)), result["results"]) if step == "controls" else
                      [encode(result)])
            link = dict(step=step, previous=previous)
        publish(stage.prefix, name, pieces, link)
        stage.finish()


def _timeout():
    # A registered stage is a standalone process. A hard deadline also covers
    # blocked I/O and native code. An incomplete stage cannot extend the chain.
    # Time spent waiting for free memory does not count. A repeated command is
    # a new process with a new deadline; it keeps the finished blocks.
    waited = _WAIT["total"] + (time.monotonic() - _WAIT["since"] if _WAIT["since"] is not None else 0)
    if waited > _WAIT["credited"]:
        extra = max(60., waited - _WAIT["credited"])
        _WAIT["credited"] += extra
        timer = threading.Timer(extra, _timeout)
        timer.daemon = True
        timer.start()
        return
    print("Stopped at twice the registered stage bound", file=sys.stderr, flush=True)
    os._exit(124)


def main():
    how = release.invocation()
    if how["mode"] == "speed":
        return speed(how["machine"])
    inventory = release.verify()
    hours = bound_hours(how["stage"], how, inventory, host_hash())
    timer = None
    if hours is not None:
        timer = threading.Timer(2 * 3600 * hours, _timeout)
        timer.daemon = True
        timer.start()
    try:
        return execute(how["stage"], inventory, how)
    finally:
        if timer:
            timer.cancel()


# Exit codes. 124: stopped at the deadline. 1 or any other: ended from outside.
REFUSED, PASSING, BUSY, ERROR = 3, 4, 5, 6


def status():
    """Run the command and name its end for whoever started it."""
    try:
        main()
        return 0
    except Exception as error:
        traceback.print_exc()
        if isinstance(error, release.Refusal):
            return BUSY if isinstance(error, Busy) else REFUSED
        return PASSING if passing(error) else ERROR


if __name__ == "__main__":
    sys.exit(status())

