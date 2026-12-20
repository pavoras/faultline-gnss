"""Fixed T024 trials, site bootstrap and decision rules."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from hashlib import sha256
import pickle
import numpy as np
from .colocated import K, scan, common, crossings, episodes, assess, rng, quantile, io_ngl, outcome


class IntegrityError(RuntimeError):
    pass


def schedule():
    for b, D, i in product(K["bands"], K["durations"], range(1, K["trials"] + 1)):
        for orient, A in product(K["orientations"], K["ladder"]):
            yield b, D, i, "ramp", orient, A
        orient = K["orientations"][(i - 1) % 2]
        for kind, A in [("zero", 0), ("equal", K["equal"]), ("dropout", 0)]:
            yield b, D, i, kind, orient, A
        for kind, A in product(["step", "spike"], K["control_ladder"]):
            yield b, D, i, kind, orient, A


def placements(scans):
    frame = defaultdict(lambda: defaultdict(list))
    lost = {}
    for p in scans:
        for D, w in p.windows.items():
            lost[p.edge.ids, D] = len(p.exposure(D)) if not w["use"].all() else 0
            if w["use"].all():
                frame[p.edge.band, D][p.edge.site].append(p)
    out = {}
    for b, D, i in product(K["bands"], K["durations"], range(1, K["trials"] + 1)):
        sites = frame[b, D]
        key = b, D, i
        if not sites:
            out[key] = None
            continue
        r = rng("place", *key)
        site = sorted(sites)[r.integers(len(sites))]
        options = sorted(sites[site], key=lambda p: p.edge.ids)
        j = r.integers(sum(len(p.windows[D]["t"]) for p in options))
        for p in options:
            days = p.windows[D]["t"]
            if j < len(days):
                t = int(days[j])
                break
            j -= len(days)
        d = p.d[(p.d >= t - D) & (p.d < t + 2 * D)]
        gap = int(np.diff(np.r_[t - D - 1, d, t + 2 * D]).max() - 1)
        out[key] = dict(
            site=site,
            ids=p.edge.ids,
            t=t,
            D=D,
            end=int(r.integers(2)),
            angle=r.uniform(0, 2 * np.pi),
            sign=int(2 * r.integers(2) - 1),
            year=io_ngl.mjd_to_date(t).year,
            gap=gap,
            coverage=len(d) / (3 * D),
        )
    return out, lost


def perturb(p, stations, where, kind, orient, A):
    t, D, end = (where[k] for k in ("t", "D", "end"))
    a = where["angle"]
    direction = np.array([np.cos(a), np.sin(a), 0] if orient == "H" else [0, 0, where["sign"]])

    def signal(d):
        if kind == "step":
            f = d >= t
        elif kind == "spike":
            f = d == p.d[p.d.searchsorted(t)]
        else:
            f = ((d - t) / D).clip(0, 1)
        return A * f[:, None] * direction

    changed = {}
    for j, name in enumerate(p.edge.ids):
        s = stations[name]
        x, bad = s.x.copy(), s.bad.copy()
        if kind == "dropout" and j == end:
            bad |= (s.d >= t) & (s.d < t + K["dropout"])
        elif kind == "equal" or (j == end and A):
            x += signal(s.d) @ (p.mid @ s.axes.T) * (1 if j == 0 or kind == "equal" else -1) / 1000
        changed[name] = replace(s, x=x, bad=bad)
    d, raw, _, _ = common(*changed.values(), p.edge)
    keep = ~((p.d >= t) & (p.d < t + K["dropout"])) if kind == "dropout" else np.ones(len(p.d), bool)
    expected = 0 if kind in ("equal", "dropout") else signal(d)
    if kind == "dropout":
        for j, name in enumerate(p.edge.ids):
            before, after = stations[name], changed[name]
            drop = (before.d >= t) & (before.d < t + K["dropout"]) & (j == end)
            if not np.array_equal(after.bad, before.bad | drop) or not np.array_equal(
                after.x[~drop], before.x[~drop], equal_nan=True
            ):
                raise IntegrityError("dropout")
    if not np.array_equal(d, p.d[keep]):
        raise IntegrityError("mask")
    error = abs(raw - p.raw[keep] - expected).max(initial=0.0)
    if not error <= K["tolerance"] or (kind == "dropout" and error != 0):
        raise IntegrityError("signal")
    return changed, direction, error


def fingerprint(p, rows):
    # Compare values and array bytes, independently of object sharing after transport.
    def encode(v):
        if isinstance(v, np.ndarray):
            return v.dtype.str, v.shape, v.tobytes()
        if isinstance(v, dict):
            return tuple((str(k), encode(x)) for k, x in sorted(v.items(), key=lambda z: str(z[0])))
        if isinstance(v, (list, tuple)):
            return tuple(map(encode, v))
        if hasattr(v, "__dataclass_fields__"):
            return encode(vars(v))
        return v

    def digest(v):
        if isinstance(v, tuple):
            return sha256(b"".join(map(digest, v))).digest()
        return sha256(pickle.dumps(v, protocol=5)).digest()

    return digest(encode((p, rows))).hex()


def replay(p, stations, u, remote):
    q = scan(p.edge, stations, p.family())
    groups = episodes(crossings(q, u))
    rows = [assess(q, g, stations, u, remote) for g in groups]
    if any(outcome(r)[0] == 0 for r in rows):
        raise ArithmeticError("incomplete representative")
    return q, groups, rows, fingerprint(q, rows)


def members(groups, rows, t, D):
    stages = [{} for _ in range(7)]
    checks = {}
    for g, flags in zip(groups, rows, strict=True):
        reps = {r["hit"]: r for r in flags}
        for h in g["members"]:
            if (
                K["time_factor"] * abs(h.t - t) > D
                or K["duration_factor"] * h.D < D
                or h.D > K["duration_factor"] * D
            ):
                continue
            stages[0][h.key()] = h
            if h in reps:
                stages[1][h.key()] = h
                checks[h.key()] = reps[h]["reject"][:5]
                for i, reject in enumerate(checks[h.key()], 2):
                    if reject:
                        break
                    stages[i][h.key()] = h
    return stages, checks


def credit(before, after, checks, direction, control):
    if control:
        return dict(false=[bool(after[i].keys() - before[i].keys()) for i in [0, 4, 6]])
    c = int(abs(direction).argmax())
    occupied = any(h.c == c for h in before[0].values())
    matches = [
        sorted([h for h in stage.values() if h.c == c and h.C * direction[c] > 0], key=lambda h: h.order())
        for stage in after
    ]
    return dict(
        occupied=occupied,
        matches=[v[0] if v else None for v in matches],
        success=[bool(v and not occupied) for v in matches],
        alone=[bool(matches[1] and all(checks[h.key()][i] for h in matches[1])) for i in range(5)],
    )


def trial(key, where, p, stations, u, remote, baseline):
    kind, orient, A = key[3:]
    old, g0, r0, ref = replay(p, stations, u, remote)
    if ref != baseline:
        raise IntegrityError("baseline replay")
    changed, direction, error = perturb(old, stations, where, kind, orient, A)
    new, g1, r1, value = replay(old, changed, u, remote)
    if kind == "zero" and ref != value:
        raise IntegrityError("zero replay")
    t, D = where["t"], where["D"]
    before, _ = members(g0, r0, t, D)
    after, checks = members(g1, r1, t, D)
    result = credit(before, after, checks, direction, kind != "ramp")
    if not new.family()[D].all() or t not in new.windows[D]["t"]:
        if kind == "ramp":
            result["success"] = [False] * 7
        result["lost_support"] = True
    return dict(
        **result,
        baseline=ref,
        replay=value,
        error_mm=error,
        occupied_components=sorted({h.c for h in before[0].values()}),
        component_onsets_lost={
            (k, int(j)): len(old.windows[k]["t"])
            for k, v in old.family().items()
            for j in np.flatnonzero(v & ~new.family()[k])
        },
        stops=[Counter(outcome(r)[0] for r in arm) for arm in [r0, r1]],
        lost={k: len(old.exposure(k)) - len(new.exposure(k)) for k in new.windows},
        exclusions=new.family(),
    )


def logged_control(p, stations, t, u):
    q = scan(p.edge, stations, p.family(), logged=True)
    q.R = q.Y
    supported = any(
        w["use"].any() and np.any(K["time_factor"] * abs(w["t"] - t) <= D) for D, w in q.windows.items()
    )
    if not supported or not np.isfinite(u):
        return None
    yes = False
    for g in episodes(crossings(q, u)):
        for row in assess(q, g, stations, u):
            if "error" in row:
                raise ArithmeticError(row["error"])
            h = row["hit"]
            if K["time_factor"] * abs(h.t - t) <= h.D and not any(row["reject"][:3]):
                yes = True
    return yes


def join(keys, results, where, finite=True):
    if len(set(keys)) != len(keys) or set(results) - set(keys):
        raise ValueError("trial key discrepancy")
    out = {}
    for key in keys:
        place = where[key[:3]]
        row = results.get(key) if place and finite else None
        if row is None:
            reason = "unplaceable" if not place else "unavailable cutoff" if not finite else "failed"
            row = (
                dict(status=reason, success=[False] * 7)
                if key[3] == "ramp"
                else dict(status=reason, false=[None] * 3)
            )
        out[key] = dict(row, place=place)
    return out


def pava(y, w):
    blocks = []
    for value, weight in zip(y, w, strict=True):
        blocks.append((value, weight, 1))
        while len(blocks) > 1 and blocks[-1][0] < blocks[-2][0]:
            b, v, n = blocks.pop()
            a, u, m = blocks.pop()
            blocks.append(((a * u + b * v) / (u + v), u + v, m + n))
    return np.array([a for a, _, m in blocks for _ in range(m)])


def crossing(fitted, p):
    i = np.searchsorted(fitted, p)
    if i == 0:
        return "≤1"
    if i == len(fitted):
        return ">64"
    return float(K["ladder"][i - 1] * 2 ** ((p - fitted[i - 1]) / (fitted[i] - fitted[i - 1])))


def curve(counts, total):
    raw = np.asarray(counts) / total
    fit = pava(raw, [total] * len(raw))
    return dict(
        raw=raw,
        fitted=fit,
        drop=max(0, -np.diff(raw).min()),
        counts=counts,
        misses=total - np.asarray(counts),
        total=total,
        limits=[crossing(fit, p) for p in K["targets"]],
    )


def interval(draws, kind="positive"):
    failed = sum(x is None for x in draws)
    if kind == "curve":

        def order(x):
            if x is None:
                return np.inf
            return {"≤1": 0, ">64": K["ladder"][-1] + 1}.get(x, x)

        v = sorted(draws, key=order)
        ends = [v[int(np.ceil(p * len(v))) - 1] for p in K["interval"]]
    else:
        low = -1 if kind == "difference" else 0
        high = np.inf if kind == "positive" else 1
        ends = [
            quantile([x if x is not None else bound for x in draws], p)
            for bound, p in zip([low, high], K["interval"])
        ]
    return dict(
        bounds=["unbounded" if x is None or x == np.inf else x for x in ends],
        failed=failed,
        left=draws.count("≤1"),
        right=draws.count(">64"),
    )


def weights(sites, table, cell, i):
    v = sorted(set(sites))
    if not v:
        return {}
    return Counter(v[j] for j in rng("boot", table, *cell, i).integers(len(v), size=len(v)))


def b_summary(data, weight):
    values = defaultdict(list)
    for site, kind, real, sham in data:
        if sham is not None:
            values[site].extend(sham)
    # Every occurrence of a site carries its complete matched reference.
    # Exclude all copies of the held site, counting distinct source IDs.
    sources = sorted(s for s in weight if values[s])
    if len(sources) <= K["reference_sites"]:
        return {}
    samples = np.concatenate([np.tile(values[s], weight[s]) for s in sources])
    owners = np.repeat(np.arange(len(sources)), [len(values[s]) * weight[s] for s in sources])
    thresholds = {}
    for i, s in enumerate(sources):
        others = samples[owners != i]
        if len(others) >= K["reference_n"]:
            thresholds[s] = quantile(others, K["reference_q"])
    summaries = defaultdict(list)
    for site, kind, real, sham in data:
        u = thresholds.get(site)
        if u is not None and real is not None:
            v = np.array([(real > u).mean(), (sham > u).mean()])
            for name in [kind] + (["combined"] if kind != "other" else []):
                summaries[name].extend([v] * weight[site])
    out = {}
    for k, rows in summaries.items():
        v = np.mean(rows, 0)
        out[k] = np.r_[v, v[0] - v[1]]
    return out


def bootstrap(table, cell, i, data):
    if table == "B":
        return b_summary(data, weights([s for s, _, _, v in data if v is not None], table, cell, i))
    if table == "A":
        out = {}
        for name, groups in data.items():
            w = weights(groups, table, cell, i)
            draw = [groups[s] for s, k in w.items() for _ in range(k)]
            out[name] = [np.median([np.median(v) for v in draw]), np.median(np.concatenate(draw))]
        return out
    w = weights([s for s in data if s is not None], table, cell, i)
    if None in data:
        w[None] = 1
    total = sum(data[s] * k for s, k in w.items())
    if table == "E":
        return total[:-1] * K["year"] / total[-1] if total[-1] else None
    return {
        (o, j): curve(total[a, j, :, 0], total[a, j, 0, 1])["limits"]
        for a, o in enumerate(K["orientations"])
        for j in (4, 6)
    }


def decide(cells, loads, finite, integrity):
    combinations = {}
    for b, o in product(K["primary_bands"], K["orientations"]):
        load = loads[b]
        flag = (
            load["rate"] <= K["rate_limit"] and load["share"] <= K["share_limit"]
            if load["rate"] is not None
            else None
        )
        complete = finite and integrity and load["complete"] and flag is not None
        tests = {}
        for D in K["primary_days"]:
            v = cells[b, D, o]
            upper, point = v["upper"], v["a90"]
            recovery = (
                upper == "≤1" or isinstance(upper, (int, float)) and upper <= K["recovery_limit"]
            ) and point not in (">64", None)
            confusion = all(
                k <= (0 if arm in ("equal", "zero") else K["confusion_limit"])
                for (arm, A), k in v["adverse"].items()
            )
            tests[D] = dict(recovery=recovery, confusion=confusion)
            complete &= v["sites"] >= K["sampled"] and v["complete"] and upper is not None and point is not None
        passed = flag and all(all(v.values()) for v in tests.values())
        combinations[b, o] = dict(tests=tests, flag=flag, met=bool(passed) if complete else None)
    states = [v["met"] for v in combinations.values()]
    return ("Met" if True in states else "Undetermined" if None in states else "Not met"), combinations
