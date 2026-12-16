"""Preflight comparison against the frozen implementation of P.

The sample and its reference digests are part of the registration. This
path does not read or populate the result cache, even on a resumed run.
"""
import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np

import lineA_station_stage as frozen
import lineA_tile_network as network
import lineA_tile_rank as rank
import lineA_tile_rings as rings
import lineA_tile_station as station
import lineA_tile_statistics as stats
from faultline import lineb_look as lk, lock, network_stage as ns, seasonal, station_stage as ss, tier2


RECORD = Path(__file__).resolve().parents[1] / "experiments/T021_global/equivalence.json"


def _bytes(value):
    """Ordered, length-delimited bytes, independent of the cache codec."""
    if isinstance(value, np.ndarray):
        return b"a" + _bytes((value.dtype.str, value.shape, value.tobytes()))
    if isinstance(value, dict):
        return b"d" + _bytes(list(value.items()))
    if isinstance(value, (tuple, list)):
        return b"[" + b"".join(map(_bytes, value)) + b"]"
    if isinstance(value, np.generic):
        return _bytes(value.item())
    if isinstance(value, float):
        return b"f" + struct.pack(">d", value)
    if isinstance(value, bytes):
        return b"b" + len(value).to_bytes(8, "big") + value
    return b"j" + _bytes(json.dumps(value).encode())


def _same(stage, reference, candidate):
    left, right = _bytes(reference), _bytes(candidate)
    if left != right:
        raise lk.GateError("P equivalence failed at " + stage)
    return hashlib.sha256(left).hexdigest()


def _quake(g, lo, hi, lat, lon, q):
    """Unfiltered footprint calculation of 58294ac on the recorded catalogue excerpt."""
    d = ns.great_circle_km(lat[:, None], lon[:, None], q["lat"][None], q["lon"][None]).min(axis=0)
    r = g.quake_radius_km(q["mag"])
    t = q["mjd"]
    if np.any((lo <= t) & (t <= hi) & (d <= r)):
        return "co"
    if np.any((t < lo) & (t >= lo - g.post_days(q["mag"])) & (d <= g.POST_RADIUS_FACTOR * r)):
        return "post"
    return None


def _rings(sample, xyz):
    # A short daily slice keeps the packed (>79 centres) median path active.
    start, end = sample["ring_days"]
    lock.check_range(start, end)
    values = np.full((len(xyz), end - start), np.nan, np.float32)
    for i, name in enumerate(sample["stations"] + sample["ring_stations"]):
        a, _ = lock.load_station_prelock(name, start=start, end=end)
        values[i, a["mjd"] - start] = a["east"]
    zone = np.ones(len(values), bool)
    radii = sample["ring_km"]
    members = ns.ring_lists(xyz, *radii)
    mask = rings.membership(xyz, zone, *radii)
    old = ns.ring_median(values, members, sample["min_sites"])
    new = rings.median(values, np.flatnonzero(zone), mask, sample["min_sites"], 2)
    if len(xyz) < 80 or not np.isfinite(old).any():
        raise lk.GateError("empty ring sample")
    return _same("rings", old, new)


def _stations(sample):
    end = sample["end_mjd"]
    lock.check_range(None, end)
    source = station.manifest(lock.DEFAULT_DAILY_DIR)
    frozen._init_worker(lock.DEFAULT_DAILY_DIR, end, ss.LAGS, ss.GRID_ORIGIN_MJD)
    results, hashes = [], {}
    for i, name in enumerate(sample["stations"]):
        _, _, old, sha, _, error = frozen._work((i, name, ("d2",)))
        if error or sha != source[name]:
            raise lk.GateError("frozen station failed: %s %s" % (name, error))
        new, _, _ = station.station((name, sha, end, lock.DEFAULT_DAILY_DIR, ""), use_cache=False)
        hashes[name] = _same("station " + name, old["d2"], new)
        results.append(new["per_lag"][sample["lag"]]["z"])
    return np.stack(results), hashes


def _ranking(g, token, sample, lat, lon, grid, tables, groups, scaled):
    lag, k = sample["lag"], sample["K"]
    names = sample["stations"]
    valid = {"H": np.isfinite(scaled[:2]).all(axis=0), "U": np.isfinite(scaled[2])}
    load = SimpleNamespace(sites=lambda: (lat, lon, [[n] for n in names], np.ones(len(names), bool)),
                           grid=lambda lag: grid, members=lambda name: groups[name].members,
                           tables=lambda lag, pas: tables,
                           valid=lambda lag, pas, group, centres: valid[group][centres])
    tid, passes = "preflight", ("A",)
    old = tier2.analyse_region(token, tid, [lag], passes, load, None, {}, {}, k, g.OPTIONS_P)
    rows = [dict(r["by_k"][str(k)], lag=lag, stream=r["stream"], **{"pass": r["pass"]})
            for r in old["rows"]]
    fast = [r for group in ns.GROUPS
            for r in rank.top_rows(load, lag, group, passes, k, g.OPTIONS_P, ({}, {}))]
    fast.sort(key=lambda r: r["stream"])
    args = tid, sample["core"], None, k, passes, [lag]
    expected = g.tile_result(load, rows, *args, frozen_edges=True)
    actual = g.tile_result(load, fast, *args)
    if not expected["episodes"] or not any(e["edge_sites"]["0"] for e in expected["episodes"]):
        raise lk.GateError("empty ranking or edge sample")
    left, right = [json.dumps(r, default=g.runner._json_default).encode() for r in (expected, actual)]
    if left != right:
        raise lk.GateError("P equivalence failed at ranking or edges")
    return hashlib.sha256(left).hexdigest()


def compare(g, token, sample):
    names = sample["stations"] + sample["ring_stations"]
    coords = frozen.read_index(lock.DEFAULT_DAILY_DIR)
    lat, lon = np.array([coords[name][:2] for name in names], float).T
    lon = (lon + 180) % 360 - 180
    result = {"rings": _rings(sample, ns.unit_vectors(lat, lon))}
    for tid, box in sample["boxes"].items():
        d = tier2.km_to_box(lat, lon, box)
        fast = g._box_distances(lat, lon, box, (g.QUIET_KM, *g.t20.RING_KM, tier2.BUFFER_KM))
        result[tid] = _same("box " + tid, d, fast)
    z, result["station"] = _stations(sample)
    lat, lon = lat[:len(z)], lon[:len(z)]
    q = {k: np.array(v) for k, v in sample["quakes"].items()}
    if not len(q["mjd"]) or not np.all(q["mjd"] < lock.LOCK_MJD):
        raise lk.GateError("invalid quake sample")
    spans = sample["quake_spans"]
    result["quake"] = _same("quake", [_quake(g, a, b, lat, lon, q) for a, b in spans],
                            [g.quake_label(a, b, lat, lon, q) for a, b in spans])
    grid = ss.grid_times(sample["lag"], end_mjd=sample["end_mjd"])
    scaled = np.empty((3, len(z), len(grid)), np.float32)
    result["seasonal"] = []
    for c, rows in enumerate(z.T.swapaxes(1, 2)):
        for i, row in enumerate(rows):
            old = seasonal.apply(row[None], grid)
            scaled[c, i], acc = stats.scaled(row, grid)
            new = scaled[c, i:i + 1], seasonal.finish_summary(acc)
            result["seasonal"].append(_same("seasonal", old, new))
    field = ns.ArrayField(*scaled)
    groups = ns.build_neighbourhoods(ns.unit_vectors(lat, lon))
    for limit in sample["detection_limits"]:
        summary = {}
        old = ns.detect_field(field, groups, max_detections=limit, season_grid=grid, season_info=summary)
        new = network.detect(field, groups, ns.DEFAULT_THRESHOLDS, grid, limit)
        result["detection_%d" % limit] = _same("detection", (*old, summary), new)
        if limit == 2_000_000:
            result["tile_result"] = _ranking(g, token, sample, lat, lon, grid, new[0], groups, scaled)
    return result


def check(g, token):
    record = json.loads(RECORD.read_bytes())
    if compare(g, token, record["sample"]) != record["sha256"]:
        raise lk.GateError("P equivalence differs from the recorded sample")
