"""Result tables of T026 (prereg/T026_catalogue.md, sections 5 and 8).

Post-processing only. It reads the result files of the completed run, the bound
availability tables and the station index (names, coordinates, first and last
day). No station series is opened and the release module is not imported.

Usage: py scripts/lineA_T026_tables.py
Output: experiments/T026/results/
"""
from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from faultline import catalogue as cat
from faultline.io_ngl import date_to_mjd, mjd_to_date

C = cat.C
RUN = Path("D:/Faultline/derived/T026")
INDEX = Path("D:/Faultline/derived/daily_v1/index.csv")
OUT = ROOT / "experiments/T026/results"
HASHES = {
    "scan.json": "170a9f4e96c51ebfd4075a513c7df389ce608a1dd236ce7b9d4f546ba75a597c",
    "controls.json": "9021451e4d09fa70611b9eadc30cc56031d74c5463ca39d75fe6289984e96752",
    "thresholds.json": "7217ec1e69f5d5ea3f40c1c008624f2c15ac30822fe248396d881d47b481aef6",
    "calibration.json": "334596ffab000c7149eb9e046d34318765b6dfd2cac59ac79c0251f4e1f37653",
}
# Control results before amendment 3, as recorded in the registration.
FIRST_RUN = {
    "controls.json": "d36eb0ad090edbe7bca4e9f83512c5d7a813cd4df6cad1a62449b356a10242b5",
    "thresholds.json": "f68c2bed5befff649a4515318b5eae418f31f9b902fac1b1b433b11a4da93a0e",
}
HALVES = ("evaluation", "calibration")
BACKGROUND = (4, 5, 6, 7, 8, 9, 11)  # labels of the background table
NONE_OF = (4, 5, 6, 7, 8, 9)
MATCH = 0.1  # matched comparison: relative difference in strength
FEW = 3  # matched comparison: episodes with few exceedances


def require(ok, message):
    if not ok:
        raise SystemExit("refused: " + message)


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def iso(mjd):
    return mjd_to_date(int(mjd)).isoformat()


def interval(k, n):
    """Share and exact two-sided 95 % (Clopper-Pearson) interval."""
    s = cat.share(int(k), int(n))
    low, high = s["exact95"] or (None, None)
    return s["share"], low, high


def label_shares(fired_sets):
    """fired_sets: one set of firing labels per item."""
    n = len(fired_sets)
    out = {f"label_{k}": (sum(k in f for f in fired_sets), n) for k in BACKGROUND}
    out["none_of_4_to_9"] = (sum(not f.intersection(NONE_OF) for f in fired_sets), n)
    out["none_of_4_5_6_8_9"] = (sum(not f.intersection(set(NONE_OF) - {7}) for f in fired_sets), n)
    return out


def number(x):
    if x is None:
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (float, np.floating)):
        return format(float(x), ".8g")
    return x


def write_csv(name, header, rows):
    text = io.StringIO()
    out = csv.writer(text, lineterminator="\n")
    out.writerow(header)
    out.writerows([[number(x) for x in row] for row in rows])
    save(name, text.getvalue())


def save(name, text):
    data = text.encode("utf-8")
    require(len(data) < 1_000_000, f"{name} is {len(data)} bytes")
    (OUT / name).write_bytes(data)


def elements(path, mark='"results":['):
    """The elements of one list in a large JSON file, decoded one at a time."""
    decoder = json.JSONDecoder()
    with open(path, encoding="ascii") as f:
        buffer = ""
        while (at := buffer.find(mark)) < 0:
            chunk = f.read(1 << 23)
            require(chunk, "list not found")
            buffer = buffer[-len(mark):] + chunk
        pos = at + len(mark)
        while True:
            try:
                if buffer[pos] == "]":
                    return
                value, end = decoder.raw_decode(buffer, pos)
            except (IndexError, json.JSONDecodeError):
                chunk = f.read(1 << 23)
                require(chunk, "truncated list")
                buffer, pos = buffer[pos:] + chunk, 0
                continue
            yield value
            pos = end
            if pos < len(buffer) and buffer[pos] == ",":
                pos += 1
            elif pos >= len(buffer):
                buffer, pos = f.read(1 << 23), 0
                pos = int(buffer.startswith(","))


def network(end):
    """The runner's `network`: cat.sites(metadata, tiles), from the station index."""
    metadata = {}
    with INDEX.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["n_days"]) and row["first_date"]:
                first = date_to_mjd(date.fromisoformat(row["first_date"]))
                if first < end:
                    metadata[row["station"]] = (float(row["lat"]), float(row["lon"]), first,
                                                min(date_to_mjd(date.fromisoformat(row["last_date"])), end - 1))
    tiles = json.loads((ROOT / "experiments/T021_global/tiles.json").read_bytes())["tiles"]
    return cat.sites(metadata, tiles)


def exposures(network_sites, binding, end):
    """Masked and unmasked exposure by cell, epoch and half from the bound row
    table. Its totals must equal the bound tables, which also checks the
    reconstruction of the network."""
    lo = min(s.start for s in network_sites)
    grid = range(lo + (C["grid_origin"] - lo) % C["grid"], end, C["grid"])
    year_of = np.array([mjd_to_date(d).year for d in grid], np.int16)
    with np.load(RUN / "rows.npz", allow_pickle=False) as z:
        rows = z["rows"]
    valid = (rows["valid"] & 1) == 1
    centre, index, duration, rank, masked = (rows[k][valid] for k in ("centre", "index", "duration", "rank", "mask"))
    del rows, valid
    require(centre.max() < len(network_sites) and index.max() < len(year_of), "site or grid numbering")
    first_epoch = int(year_of[0]) // C["epoch"]
    epoch = (year_of // C["epoch"] - first_epoch).astype(np.int8)[index]
    del index
    units = sorted({s.unit for s in network_sites})
    cells = [cat.cell(np.asarray(s.pos), C["region"]) for s in network_sites]
    unit_of_site = np.array([units.index(s.unit) for s in network_sites], np.int16)
    cell_list = sorted(set(cells))
    cell_of_site = np.array([cell_list.index(c) for c in cells], np.int16)
    factor = C["grid"] / C["year_days"]

    # Count rows per (unit, x, y) with one histogram of a composite key.
    def group(unit, x, y, sizes):
        key = unit.astype(np.int32)
        key *= sizes[0]
        key += x
        key *= sizes[1]
        key += y
        counts = np.bincount(key)
        return [((k // (sizes[0] * sizes[1]), k // sizes[1] % sizes[0], k % sizes[1]), int(counts[k]))
                for k in np.flatnonzero(counts).tolist()]

    unit_of = unit_of_site[centre]
    cell_of = cell_of_site[centre]
    del centre
    n_epochs = int(epoch.max()) + 1
    open_ = ~masked
    halves = binding["halves"]

    found = {(units[u], f"{d}/{r}"): n for (u, d, r), n in group(
        unit_of[open_], duration[open_], rank[open_], (64, 8))}
    del duration, rank
    bound = {(u, p): y for u, _, p, y in binding["exposure"] if y}
    require(set(found) == set(bound) and all(abs(found[k] * factor - bound[k]) < 1e-8 for k in bound),
            "unmasked exposure differs from the bound table")
    sizes = (len(cell_list), n_epochs)
    by = [group(unit_of[flag], cell_of[flag], epoch[flag], sizes) for flag in (masked, open_)]
    found = {(units[u], cell_list[c], (e + first_epoch) * C["epoch"]): n for (u, c, e), n in by[0]}
    bound = {(u, tuple(c), e): y for u, c, e, _, y in binding["masked"]}
    require(set(found) == set(bound) and all(abs(found[k] * factor - bound[k]) < 1e-8 for k in bound),
            "masked exposure differs from the bound table")

    table = defaultdict(lambda: [0.0, 0.0])
    for column, groups in enumerate(by):
        for (u, c, e), n in groups:
            table[cell_list[c], (e + first_epoch) * C["epoch"], halves[units[u]]][column] += n * factor
    return dict(table)


def episode_rows(scan, sites):
    out = []
    for i, e in enumerate(scan["episodes"]):
        site = sites[e["centre"]]
        require(site.unit == e["unit"], "episode unit differs from the network")
        witnesses = sorted({j for part in e["witnesses"] for j, _ in part["sites"]})
        out.append([i, e["unit"], e["centre"], ";".join(site.names), round(float(site.pos[0]), 4),
                    round(float(site.pos[1]), 4), iso(e["first"]), iso(e["last"]), iso(e["peak"]),
                    e["population"], e["half"], e["masked"], e["kind"], round(e["d3"], 2),
                    round(e["strength"], 3), round(e["coherence"], 3), len(witnesses),
                    ";".join(sites[j].names[0] for j in witnesses), e["raw"], e["closed"], e["clustered"],
                    *[e["labels"][str(k)] for k in range(1, 12)], e["summary"]])
    out.sort(key=lambda r: (HALVES.index(r[10]), r[11], scan["episodes"][r[0]]["peak"], r[0]))
    header = ["id", "unit", "centre_site_id", "station_names", "lat", "lon", "first", "last", "peak",
              "population", "half", "masked", "class", "d3_mm", "peak_A", "coherence", "n_witness_sites",
              "witness_sites_first_station", "raw", "closed_unit", "clustered_unit",
              *[f"label_{k}" for k in range(1, 12)], "summary"]
    return header, out


def tally(episodes):
    """The counters of the runner for a set of stored episodes."""
    out = Counter()
    for e in episodes:
        out["episodes"] += 1
        out["class/" + e["kind"]] += 1
        out["cause unknown"] += e["summary"] == "cause unknown"
        for k, v in e["labels"].items():
            out[f"label/{k}/{v}"] += 1
        for k in e["fired"]:
            out[f"fires/{k}"] += 1
    return +out


def check_totals(scan):
    eps = scan["episodes"]
    for key, field in (("populations", "population"), ("units", "unit")):
        for name, row in scan[key].items():
            require(+Counter(row["real"]) == tally(e for e in eps if e[field] == name),
                    f"{key} {name}: real counts differ from the episodes")
    for key in ("real", "slid"):
        a = sum((Counter(r[key]) for r in scan["populations"].values()), Counter())
        b = sum((Counter(r[key]) for r in scan["units"].values()), Counter())
        require(a == b, f"{key}: population and unit totals differ")
    unmasked = Counter(e["half"] for e in eps if not e["masked"])
    unlabelled = [i for i, e in enumerate(eps) if e["half"] == cat.EVAL and e["raw"] and not e["masked"]
                  and not e["closed"] and not set(e["fired"]).intersection(scan["gates"]["enabled"])]
    slid = sum(r["slid"].get("episodes", 0) for r in scan["populations"].values())
    require(len(eps) == 620 == scan["summary"]["count"], "episode count")
    require(unmasked == {"calibration": 42, "evaluation": 65}, "unmasked count")
    require(scan["summary"]["unknown"] == 0 == sum(e["summary"] == "cause unknown" for e in eps), "cause unknown")
    require(scan["summary"]["unlabelled"] == 1 == len(unlabelled), "unlabelled count")
    require(slid == 849, "slid count")
    return unlabelled


def count_rows(scan, binding):
    keys = sorted({k for r in scan["populations"].values() for who in ("real", "slid") for k in r[who]}
                  | {"episodes", "cause unknown"})
    exposure = Counter()
    for unit, half, pop, years in binding["exposure"]:
        if unit not in scan["closed"]:
            exposure[pop, half] += years
    used = {}
    out = []
    for pop, row in sorted(scan["populations"].items()):
        thresholds = row["thresholds"]
        values = [thresholds[0] if thresholds else None, thresholds[1] if thresholds else None,
                  exposure[pop, "calibration"], exposure[pop, "evaluation"]]
        for t, name in zip(thresholds or (None, None), ("raw", "residual")):
            c, x = scan["slid_counts"][pop][name]
            values += [c[C["ladder"].index(t)] if t is not None else None, x]
        used[pop] = dict(zip(("threshold_raw", "threshold_residual", "E_cal", "E_eval", "slid_c_raw",
                              "slid_X_raw", "slid_c_residual", "slid_X_residual"), values), status=row["reason"])
        for key in keys:
            real, slid = row["real"].get(key, 0), row["slid"].get(key, 0)
            if key.startswith("label/10/"):
                slid = None  # not applied to slid episodes
            out.append([pop, row["reason"], *values, key, real, slid,
                        None if slid is None else slid / scan["replicates"]])
    for key in keys:
        real = sum(r["real"].get(key, 0) for r in scan["populations"].values())
        slid = sum(r["slid"].get(key, 0) for r in scan["populations"].values())
        if key.startswith("label/10/"):
            slid = None
        out.append(["all", "", *[None] * 8, key, real, slid, None if slid is None else slid / scan["replicates"]])
    header = ["population", "status", "threshold_raw", "threshold_residual", "E_cal_centre_years",
              "E_eval_centre_years", "slid_c_raw", "slid_X_raw", "slid_c_residual", "slid_X_residual",
              "quantity", "real", "slid_pooled", "slid_per_replicate_mean"]
    return header, out, used


def unit_rows(scan):
    classes = sorted({k for r in scan["units"].values() for who in ("real", "slid") for k in r[who]
                      if k.startswith("class/")})
    out = []
    for unit, row in sorted(scan["units"].items()):
        out.append([unit, row["half"], row["closed"], row["clustered"], row["real"].get("episodes", 0),
                    *[row["real"].get(k, 0) for k in classes], row["slid"].get("episodes", 0),
                    row["slid"].get("episodes", 0) / scan["replicates"]])
    header = ["unit", "half", "closed", "clustered", "real_episodes",
              *["real_" + k[6:].replace(" ", "_") for k in classes], "slid_episodes_pooled",
              "slid_per_replicate_mean"]
    rows = scan["units"].values()
    totals = dict(units=len(rows), closed=len(scan["closed"]), clustered=len(scan["clustered"]))
    for half in HALVES:
        group = [r for r in rows if r["half"] == half]
        totals[half] = dict(units=len(group),
                            without_real_episode=sum(not r["real"].get("episodes") for r in group),
                            without_slid_episode=sum(not r["slid"].get("episodes") for r in group),
                            without_any_episode=sum(not r["real"].get("episodes") and
                                                    not r["slid"].get("episodes") for r in group))
    return header, out, totals


def gate_rows(step):
    """One row per counted rule at the step used; the verdicts are checked
    against those stored in thresholds.json."""
    out, passed = [], defaultdict(lambda: True)
    for key, (k, n) in sorted(step["counts"].items()):
        parts = key.split("/")
        gate = parts[0]
        limit, side, need, small, role = None, None, 0, False, "reported"
        if gate == "G2":
            mm = int(parts[-1])
            if mm in (C["cm"], C["large_mm"]):
                limit, side, need = C["sensitivity"], ">=", C["minima"]["paired"]
                role = "marks sensitivity" if mm == C["cm"] else "closes population"
        elif gate == "G3":
            if parts[1] == "wide":
                limit, side, need, small = C["wide_min"], ">=", C["minima"]["kept"], True
            else:
                limit, side = C["local_limit"], "<="
            role = "gate"
        elif gate == "G4":
            limit, side, role = C["single_limit"], "<=", "gate"
        elif gate == "G6":
            limit = C["recall"] if parts[1] == "recall" else C["accounted"]
            side, role = ">=", "gate"
            need = C["minima"]["large" if parts[1] == "recall" else "kept"]
        elif parts[-1] == "false":
            limit, side, need, role = C["false_limit"], "<=", C["minima"]["kept"], "gate"
        elif parts[-1] == "sparse":
            limit, side, role = C["transient_limit"], "<=", "gate"
        elif parts[-1] != "untestable":
            limit = C["transient_positive"] if parts[1] == "11" else C["positive"]
            side, need, role = ">=", C["minima"]["kept"], "gate"
        share, low, high = interval(k, n)
        stored = step["shares"][key]
        require(stored["count"] == k and stored["total"] == n and
                (not n or np.allclose(stored["exact95"], [low, high])), "stored share differs: " + key)
        verdict = None
        if limit is not None:
            ok = small if n < need or not n else (k / n >= limit if side == ">=" else k / n <= limit)
            verdict = "pass" if ok else "fail"
            name = f"G5/{parts[1]}" if gate == "G5" else gate
            if gate != "G2":
                passed[name] &= ok
        out.append([key, gate, role, k, n, share, low, high, side, limit, need or None, verdict])
    for name in ("G3", "G4", "G6"):
        require(passed[name] == step[name], "gate verdict differs: " + name)
    for k in C["gated"]:
        require(passed[f"G5/{k}"] == (k in step["enabled"]), f"gate verdict differs: G5/{k}")
    for pop, status in step["G2"].items():
        for mm, key in ((C["cm"], "sensitive"), (C["large_mm"], "open")):
            k, n = step["counts"][f"G2/{pop}/{mm}"]
            require(status[key] == (n >= C["minima"]["paired"] and k / n >= C["sensitivity"]), "G2 " + pop)
    header = ["rule", "gate", "role", "count", "total", "share", "low95", "high95", "direction", "limit",
              "minimum_total", "verdict"]
    return header, out, dict(passed)


def descent_rows(history, populations):
    out = []
    for row in history:
        check = row["checks"][-1]
        out.append([row["step"], check["n"], check["U"], check["E_cal"], check["E_eval"],
                    check["E_eval"] * check["U"] / check["E_cal"], ";".join(check["closed"]),
                    ";".join(sorted(set(populations) - set(row["populations"]))),
                    ";".join(row["populations"]), row["passed"], row["reason"]])
    header = ["step", "n", "U_n", "E_cal_centre_years", "E_eval_centre_years", "U_times_E_eval_over_E_cal",
              "closed_units", "open_populations", "closed_populations", "passed", "reason"]
    return header, out


def injections():
    """The eligible I items of controls.json with what this table needs."""
    for item in elements(RUN / "controls.json"):
        if item["kind"] == "I" and item.get("eligible", True):
            yield item


def kept_injections(items, thresholds):
    """Per kept item of an open population: the outcome the gate uses (strongest
    at the step's thresholds) and the union of firing labels over all outcomes
    at those thresholds."""
    total, kept = Counter(), []
    for item in items:
        pop = item["pop"]
        if pop not in thresholds:
            continue
        key = (pop, item["mm"], item.get("ramp", 0))
        total[key] += 1
        usable = [x for x in item["outcomes"] if x["pop"] in thresholds
                  and tuple(x["thresholds"]) == tuple(thresholds[x["pop"]])]
        if item.get("failed") or not usable:
            continue
        chosen = min(usable, key=lambda x: (-x["strength"], x["centre"], x["t"]))
        kept.append((key, set(chosen["fired"]), set().union(*(x["fired"] for x in usable)),
                     chosen["strength"]))
    return total, kept


def sensitivity_rows(total, kept, step):
    count = Counter(key for key, *_ in kept)
    for key, n in total.items():
        pop, mm, ramp = key
        stored = step["injections"][f"{pop}/{mm}/{ramp}"]
        require((stored["count"], stored["total"]) == (count[key], n), "injection share differs")
    out = []
    pops = sorted({k[0] for k in total}) + ["all"]
    for pop in pops:
        for mm in sorted({k[1] for k in total}):
            for ramp in [*sorted({k[2] for k in total}), "all"]:
                keys = [k for k in total if pop in (k[0], "all") and k[1] == mm and ramp in (k[2], "all")]
                k, n = sum(count[x] for x in keys), sum(total[x] for x in keys)
                if ramp == "all" and pop != "all":
                    require(step["counts"][f"G2/{pop}/{mm}"] == [k, n], "G2 count differs")
                window, stratum = pop.split("/") if pop != "all" else ("all", "all")
                out.append([pop, window, stratum, mm, ramp, k, n, *interval(k, n)])
    header = ["population", "search_duration_days", "density_stratum", "d3_mm", "injection_ramp_days",
              "kept", "total", "share", "low95", "high95"]
    return header, out


def background_rows(kept, scan, step):
    out = []

    def add(source, outcome, d3, shares):
        for name, (k, n) in shares.items():
            out.append(["post hoc", source, outcome, d3, name, k, n, *interval(k, n)])

    amplitudes = sorted({key[1] for key, *_ in kept})
    for column, outcome in ((1, "gate outcome"), (2, "union of outcomes")):
        for d3 in [*amplitudes, f">={C['cm']}", "all"]:
            group = [row[column] for row in kept if d3 == "all" or row[0][1] == d3
                     or (d3 == f">={C['cm']}" and row[0][1] >= C["cm"])]
            add("kept injections", outcome, d3, label_shares(group))
    for k in C["false_check"]:
        fired = [f for key, f, *_ in kept if key[1] >= C["cm"]]
        require(step["counts"][f"G5/{k}/false"] == [sum(k in f for f in fired), len(fired)],
                f"false-fire count differs for label {k}")
    for half in HALVES:
        group = [set(e["fired"]) for e in scan["episodes"] if not e["masked"] and e["half"] == half]
        add(f"real unmasked episodes, {half} half", "episode", "", label_shares(group))
    # Slid episodes exist as counts only, masked and unmasked together.
    for half in (*HALVES, "both"):
        total = sum((Counter(r["slid"]) for r in scan["units"].values() if half in (r["half"], "both")), Counter())
        add(f"slid episodes (masked and unmasked), {'both halves' if half == 'both' else half + ' half'}", "episode", "",
            {f"label_{k}": (total[f"fires/{k}"], total["episodes"]) for k in BACKGROUND})
    header = ["analysis", "source", "outcome", "d3_mm", "quantity", "count", "total", "share", "low95", "high95"]
    return header, out


def matched_rows(kept, scan):
    """Real unmasked episodes beside kept injections of the same population whose
    strength at the gate's outcome is within MATCH of the episode's. Every
    episode has the same weight, whatever the number of its matches."""
    real = [e for e in scan["episodes"] if not e["masked"]]
    out = []
    for name, limit in (("all", None), (f"at most {FEW} exceedances", FEW)):
        group = [e for e in real if limit is None or len(e["witnesses"]) <= limit]
        matches = {id(e): [row for row in kept if row[0][0] == e["population"]
                           and abs(row[3] / e["strength"] - 1) <= MATCH] for e in group}
        used = [e for e in group if matches[id(e)]]
        episodes = label_shares([set(e["fired"]) for e in used])
        injected = [[label_shares([row[i] for row in matches[id(e)]]) for e in used] for i in (1, 2)]
        for quantity, (k, n) in episodes.items():
            shares = [sum(x[quantity][0] / x[quantity][1] for x in column) / n for column in injected]
            out.append(["post hoc", name, len(group), n, quantity, k, k / n, *shares])
    return ["analysis", "real_unmasked_episodes", "episodes", "episodes_with_matches", "quantity", "count",
            "share_real", "share_injected_gate_outcome", "share_injected_union_of_outcomes"], out


def cross_rows(scan):
    forward = {int(k): v for k, v in scan["cross_match"]["T026_to_T021"].items()}
    reverse = {int(k): v for k, v in scan["cross_match"]["T021_to_T026"].items()}
    pairs = {(i, j) for i, v in forward.items() for j in v}
    require(pairs == {(i, j) for j, v in reverse.items() for i in v}, "cross-match is not symmetric")
    out = []
    for direction, table in (("T026_to_T021", forward), ("T021_to_T026", reverse)):
        for i, partners in sorted(table.items()):
            out += [[direction, i, j, len(partners)] for j in sorted(partners)] or [[direction, i, None, 0]]
    counts = dict(rule=scan["cross_match"]["rule"], pairs=len(pairs),
                  T026_compared=len(forward), T026_matched=sum(map(bool, forward.values())),
                  T021_compared=len(reverse), T021_matched=sum(map(bool, reverse.values())))
    return ["direction", "id", "matched_id", "n_matches"], out, counts


def main():
    for name, expected in HASHES.items():
        require(file_hash(RUN / name) == expected, "hash mismatch: " + name)
    binding = json.loads((ROOT / "prereg/T026_binding.json").read_bytes())
    # The binding holds the hash of the file with the line ends it was committed with.
    registered = (ROOT / "prereg/T026_inputs.json").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(registered).hexdigest() == binding["inputs"], "hash mismatch: T026_inputs.json")
    for name, expected in binding["tables"].items():
        require(file_hash(RUN / name) == expected, "hash mismatch: " + name)
    end = json.loads((ROOT / "prereg/T026_inputs.json").read_bytes())["end"]
    scan = json.loads((RUN / "scan.json").read_bytes())
    thresholds = json.loads((RUN / "thresholds.json").read_bytes())
    calibration = json.loads((RUN / "calibration.json").read_bytes())
    require(scan["calibration"] == calibration and scan["masked"] == binding["masked"], "scan.json differs")
    used = str(calibration["step"])
    step = thresholds["steps"][used]
    require(step == scan["gates"] and step["thresholds"] == calibration["thresholds"], "gates differ")
    OUT.mkdir(parents=True, exist_ok=True)

    unlabelled = check_totals(scan)
    sites = network(end)
    exposure = exposures(sites, binding, end)

    header, episodes = episode_rows(scan, sites)
    write_csv("episodes.csv", header, episodes)
    header, rows, populations = count_rows(scan, binding)
    write_csv("counts.csv", header, rows)
    check = calibration["history"][-1]["checks"][-1]
    require(calibration["history"][-1]["step"] == calibration["step"], "last step tested is not the step used")
    for key in ("E_cal", "E_eval"):
        total = sum(p[key] for name, p in populations.items() if name in step["thresholds"])
        require(abs(total - check[key]) < 1e-6, "exposure differs from calibration.json")
    header, rows, units = unit_rows(scan)
    write_csv("units.csv", header, rows)
    header, rows, verdicts = gate_rows(step)
    write_csv("gates.csv", header, rows)
    gates_table = {r[0]: dict(count=r[3], total=r[4], share=r[5], exact95=[r[6], r[7]], direction=r[8],
                              limit=r[9], verdict=r[11]) for r in rows}
    header, descent = descent_rows(calibration["history"], scan["populations"])
    write_csv("descent.csv", header, descent)
    descent_table = [dict(zip(header, r)) for r in descent]

    total, kept = kept_injections(injections(), step["thresholds"])
    header, sensitivity = sensitivity_rows(total, kept, step)
    write_csv("sensitivity.csv", header, sensitivity)
    header, background = background_rows(kept, scan, step)
    write_csv("label_background.csv", header, background)
    write_csv("label_background_matched.csv", *matched_rows(kept, scan))

    write_csv("masked_exposure.csv",
              ["cell_south_lat", "cell_west_lon", "epoch_first_year", "half", "masked_centre_years",
               "unmasked_centre_years"],
              [[cell[0], cell[1], epoch, half, *values]
               for (cell, epoch, half), values in sorted(exposure.items())])
    header, rows, cross = cross_rows(scan)
    write_csv("cross_match.csv", header, rows)

    eps = scan["episodes"]
    real = tally(eps)
    slid = sum((Counter(r["slid"]) for r in scan["populations"].values()), Counter())
    masked_total = {half: dict(zip(("masked", "unmasked"), (sum(v[i] for k, v in exposure.items() if k[2] == half)
                                                          for i in (0, 1)))) for half in HALVES}
    summary = dict(
        inputs_sha256=dict(HASHES), station_index_sha256=file_hash(INDEX),
        first_control_run_sha256=FIRST_RUN,
        release_end=iso(end), sites=len(sites), target_rate_per_centre_year=binding["rate"],
        step_used=calibration["step"], descent=descent_table, populations=populations,
        closed_units=scan["closed"], clustered_units=scan["clustered"],
        episodes=dict(total=len(eps), unmasked={h: sum(e["half"] == h and not e["masked"] for e in eps)
                                                for h in HALVES},
                      by_half={h: sum(e["half"] == h for e in eps) for h in HALVES},
                      cause_unknown=scan["summary"]["unknown"],
                      unlabelled_registered=len(unlabelled), unlabelled_ids=unlabelled, real=dict(real)),
        slid=dict(replicates=scan["replicates"], episodes_pooled=slid["episodes"],
                  episodes_per_replicate_mean=slid["episodes"] / scan["replicates"], counts=dict(slid)),
        units=units,
        gates=dict(enabled_labels=step["enabled"], failed=step["failed"], G2=step["G2"],
                   G3=step["G3"], G4=step["G4"], G6=step["G6"], G5={k: v for k, v in verdicts.items() if "/" in k},
                   rules=gates_table),
        calibration_episodes_subtracted_by_label_11_alone=0 if 11 not in step["enabled"] else None,
        control_items=step["controls"], control_run=scan["control_summary"],
        sensitivity_all_populations={f"{r[3]}": dict(kept=r[5], total=r[6], share=r[7], exact95=[r[8], r[9]])
                                     for r in sensitivity if r[0] == "all" and r[4] == "all"},
        exposure_centre_years=masked_total, recall_dropped=scan["recall_dropped"], cross_match=cross,
        weaknesses=scan["weaknesses"], conventions=scan["conventions"])
    require(summary["calibration_episodes_subtracted_by_label_11_alone"] == 0,
            "label 11 is enabled: its count is needed")
    save("summary.json", json.dumps(summary, indent=1, sort_keys=True, default=float) + "\n")
    require(not any(m.endswith(".release") for m in sys.modules), "release module imported")
    for path in sorted(OUT.iterdir()):
        print(path.name, path.stat().st_size, file_hash(path)[:12])


if __name__ == "__main__":
    main()
