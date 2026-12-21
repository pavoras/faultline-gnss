"""Registered T026 stages. Run one stage per invocation, in STAGES order.

Usage: lineA_T026.py speed --machine X      (each machine, before `inputs`)
       lineA_T026.py <stage>
       lineA_T026.py <controls|calibration|scan> --shard k/n --weights w1,...,wn --machine X
       lineA_T026.py merge <controls|calibration|scan> --of n
Shard files are copied into the cache of the merging machine before `merge`.
"""
import os

# Both registered machines are AVX2 without AVX-512. Fix the BLAS kernels to
# one instruction set before numpy loads, so both run the same code paths.
os.environ["OPENBLAS_CORETYPE"] = "Haswell"  # BLAS_ENV below must agree
os.environ["MKL_CBWR"] = "AVX2"

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, ExitStack
from dataclasses import fields as dataclass_fields
from functools import lru_cache
from multiprocessing.shared_memory import SharedMemory
import ctypes
import hashlib
import platform
import re
import threading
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


# Workers receive arrays in anonymous RAM. Only the registered parent opens
# files. A compact, immutable null measurement table is shared across items.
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


def aggregate_controls(field, binding, plan, jobs):
    populations = sorted({row[2] for row in binding["exposure"]})
    pooled = {p: {k: [[0]*len(cat.LADDER), 0.] for k in ("raw", "residual")} for p in populations}
    results, failed, rows = [], [], defaultdict(list)
    candidates = [[] for _ in range(C["replicates"])]
    complete = True
    for item, result in zip(plan, jobs, strict=True):
        if result is None or (isinstance(result, dict) and result["failed"]):
            failed.append(item["id"])
        if item["kind"] != "N":
            results.append(result if result else dict(item, outcomes=[], failed=True))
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
                             dropped_items=sum(not x.get("eligible", True) for x in results),
                             dropped_rows=sum(x.get("dropped_rows", 0) for x in results)))


def thresholds(binding, result):
    base = cat.bases(result["pooled"], binding["rate"]) if result["complete"] else {}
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


def _real_multi(job):
    field, meta = _WORK[:2]
    position, rest = job[0], job[1:]
    return position, _multi_hits(field, meta, *rest)


def shard_hits(field, meta, halves, wanted, level_sets, halves_used, rows=None, pool=None):
    """Hits of the blocks whose unit is in `wanted`, keyed by block position."""
    def jobs():
        for position, block, mask in real_blocks(field, rows):
            unit, p = block[0], block[4]
            if (unit in wanted and halves[unit] in halves_used and len(block[3])
                    and any(p in levels for levels in level_sets.values())):
                yield position, block, halves[unit], level_sets, mask

    results = (pool.map(_real_multi, jobs(), chunksize=8, buffersize=C["workers"]*2) if pool else
               ((job[0], _multi_hits(field, meta, *job[1:])) for job in jobs()))
    return [[position, found] for position, found in results]


def labelled(field, meta, hits, gates, closed=()):
    return [cat.label_episode(ep, field, meta, gates["G6"]) for ep in cat.join(hits, field.geo, closed)]


def calibration(binding, steps, field, meta, rows=None, pool=None, source=None):
    """source(s), if given, returns the merged hits of step s in block order."""
    current = {}
    def evaluate(s, gates, closed):
        if s not in current:
            current.clear()
            current[s] = (source(s) if source else
                          list(real_hits(field, meta, binding["halves"], cat.CAL, gates["thresholds"], rows, pool)))
        return labelled(field, meta, current[s], gates, closed)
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


def listed(field, meta, hits, gates, closed):
    # Closed units must neither bridge nor absorb surviving components.
    kept, removed = [], defaultdict(list)
    for h in hits:
        (removed[h.unit] if h.unit in closed else kept).append(h)
    yield from labelled(field, meta, kept, gates)
    for unit in sorted(removed):
        yield from labelled(field, meta, removed[unit], gates)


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


def scan(binding, gates, frozen, controls_result, field, meta, rows=None, pool=None, prior=(), source=None):
    """source(half), if given, returns the merged real hits of a half in block order."""
    closed = frozen["closed"]
    eps = []
    for half in (cat.CAL, cat.EVAL):
        hits = (source(half) if source else
                real_hits(field, meta, binding["halves"], half, frozen["thresholds"], rows, pool))
        eps.extend(listed(field, meta, hits, gates, closed))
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
    for subset in controls_result["candidates"]:
        moved = []
        for members, ix, d, p, half, years in subset:
            if p not in frozen["thresholds"]:
                continue
            data = cat.batch(field, meta, members, np.asarray(ix), d, years)
            moved.extend(cat.hits(field, members, d, p, half, years, data, frozen["thresholds"][p]))
        for ep in listed(field, meta, moved, gates, closed):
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


BLAS_ENV = dict(openblas_coretype="Haswell", mkl_cbwr="AVX2")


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


def stage_result(step, binding, field, meta, rows, pool, inputs, merged=None):
    """The output of a sharded step. `merged` replaces the per-unit or
    per-item computation by verified shard results in the canonical order."""
    if step == "controls":
        return controls(field, meta, binding, pool, merged)
    steps = inputs["decision"]["steps"]
    if step == "calibration":
        return calibration(binding, steps, field, meta, rows, pool, merged)
    frozen = inputs["frozen"]
    if frozen["step"] is None:
        return no_catalogue(binding, inputs)
    controls_result = inputs["controls"]
    result = scan(binding, steps[str(frozen["step"])], frozen, controls_result, field,
                  meta, rows, pool, inputs["prior"], merged)
    result["base"] = inputs["decision"]["base"]
    result["control_summary"] = controls_result["summary"]
    for p, status in result["populations"].items():
        if status["thresholds"] is None and status["reason"] != "G2":
            status["reason"] = "above ladder" if p in result["base"] else "no base"
    return result


def merge_shards(step, binding, inputs, envelopes, expected, field=None, meta=None, rows=None):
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
        entry, record = json.loads(link), unpack(json.loads(body))
        if entry.get("sha256") != release.digest(body):
            raise release.Refusal(f"shard {k}: hash mismatch")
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
        payloads.append(record["payload"])
    tag, keys = all_keys(step, binding)
    seen = set()
    for k, payload in enumerate(payloads, 1):
        mine = list(payload["keys"])
        if mine != shard_keys(step, binding, k, weights) or seen & set(mine):
            raise release.Refusal(f"shard {k}: coverage differs from the partition")
        seen.update(mine)
    if seen != set(keys):
        raise release.Refusal("incomplete shard coverage")
    if step == "controls":
        by_id = {}
        for payload in payloads:
            ids = [i for i, _ in payload["results"]]
            if ids != [x for x in keys if x in set(payload["keys"])] or set(ids) & set(by_id):
                raise release.Refusal("shard results differ from their items")
            by_id.update((i, r) for i, r in payload["results"])
        return stage_result(step, binding, field, meta, rows, None, inputs,
                            [by_id[x["id"]] for x in binding["controls"]])
    if step == "scan" and inputs["frozen"]["step"] is None:
        if any(payload["blocks"] for payload in payloads):
            raise release.Refusal("unexpected shard blocks")
        return no_catalogue(binding, inputs)
    halves, sets = binding["halves"], level_sets(step, inputs)
    units = {position: block[0] for position, block, _ in real_blocks(field, rows)
             if halves[block[0]] in HALVES_USED[step] and len(block[3])
             and any(block[4] in levels for levels in sets.values())}
    combined = {}
    for payload in payloads:
        owned = set(payload["keys"])
        positions = [p for p, _ in payload["blocks"]]
        if sorted(positions) != sorted(p for p, u in units.items() if u in owned) or set(positions) & set(combined):
            raise release.Refusal("shard blocks differ from their units")
        combined.update((p, found) for p, found in payload["blocks"])
    order = sorted(combined)
    if step == "calibration":
        def source(s):
            return [h for p in order for h in combined[p].get(str(s), [])]
    else:
        def source(half):
            return [h for p in order if halves[units[p]] == half for h in combined[p].get("frozen", [])]
    return stage_result(step, binding, field, meta, rows, None, inputs, source)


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
            out["controls"] = json.loads(read("controls.json"))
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
        result = thresholds(binding, json.loads(read("controls.json")))
    else:
        data = stage_inputs(step)
        light = step == "scan" and data["frozen"]["step"] is None
        expected = position(previous, inventory)
        if how["mode"] == "shard":
            check_shard_machine(how, inventory, host_hash())
        field = meta = rows = None
        if not light:
            field, meta, _ = context(inventory["end"], True)
            rows = restore_rows(field, meta, read("rows.npz"))
        if how["mode"] == "merge":
            n = how["of"]
            envelopes = []
            for k in range(1, n + 1):
                name = f"{step}_shard{k}of{n}"
                try:
                    envelopes.append((read(name + "_link.json"), read(name + ".json")))
                except FileNotFoundError:
                    raise release.Refusal("missing shard") from None
            result = merge_shards(step, binding, data, envelopes, dict(expected, of=n), field, meta, rows)
        elif light:
            if how["mode"] == "shard":
                payload = shard_payload(step, binding, None, None, None, None, data, how["shard"], how["weights"])
            else:
                result = no_catalogue(binding, data)
        else:
            with workers(field, meta, binding["halves"], prime=step == "controls") as pool:
                if how["mode"] == "shard":
                    payload = shard_payload(step, binding, field, meta, rows, pool, data, how["shard"], how["weights"])
                else:
                    result = stage_result(step, binding, field, meta, rows, pool, data)
        if how["mode"] == "shard":
            body, link = shard_record(step, payload, how["shard"], how["weights"], expected, how["machine"])
            name = f"{step}_shard{how['shard']}of{how['of']}"
            write(name + ".json", body)
            write(name + "_link.json", link)
            return
    sha = write(step + ".json", encode(result))
    write(step + "_link.json", encode(dict(step=step, previous=previous, sha256=sha)))


def _timeout():
    # A registered stage is a standalone process. A hard deadline also covers
    # blocked I/O and native code. An incomplete stage cannot extend the chain.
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


if __name__ == "__main__":
    main()

