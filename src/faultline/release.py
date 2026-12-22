"""The T026 release boundary.

Only the versioned runner can enter. The inputs step bootstraps trust from
the pushed Git blobs. Subsequent steps also pin the SHA-256 inventory.
All paths are fixed here, including the cache. No caller-supplied root.
"""
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from . import io_ngl, lock, lineb_power as lb
from .catalogue import C

ROOT = Path(__file__).resolve().parents[2]
RUNNER = "scripts/lineA_T026.py"
CONFIG = "experiments/T026/config.json"
PREREG = "prereg/T026_catalogue.md"
INPUTS = "prereg/T026_inputs.json"
BINDING = "prereg/T026_binding.json"
TILES = "experiments/T021_global/tiles.json"
FILES = (RUNNER, CONFIG, PREREG, TILES, "src/faultline/release.py",
         "src/faultline/catalogue.py", "tests/test_catalogue_T026.py", "tests/test_release.py")
STAGES = ("inputs", "availability", "bind", "controls", "thresholds", "calibration", "scan")
SHARDED = ("controls", "calibration", "scan")
CACHE = Path("D:/Faultline/derived/T026")
DAILY = Path(lock.DEFAULT_DAILY_DIR)
RAW = Path("D:/Faultline/raw")
NGL = RAW / "ngl"
COMCAT = RAW / "catalogs/comcat/comcat_M5_19940101_20261212_retr20261212T011518Z.csv"
GCMT = RAW / "catalogs/gcmt/jan76_dec20.ndk"
STEPS = NGL / "meta/steps.txt"
MANIFESTS = (NGL / "manifest.csv", COMCAT.with_suffix(".json"), GCMT.with_suffix(".manifest.json"))
LISTS = {name: RAW / "catalogues" / test / (name + ".csv")
         for test, names in (("T018", ("cascadia", "hawaii", "swjapan")),
                             ("T020", ("guerrero_oaxaca", "boso")), ("T021", ("hikurangi",)))
         for name in names}
GVP = RAW / "gvp"
VOLCANOES = GVP / "Smithsonian_VOTW_Holocene_Volcanoes.csv"
ERUPTIONS = GVP / "Smithsonian_VOTW_Holocene_Eruptions.csv"
T021 = Path("D:/Faultline/runs/T021_global/T021_results.json")
COMPONENTS = ("ntal", "ntol", "hydl")
Refusal = lock.LockViolation


def require(ok, message):
    if not ok:
        raise Refusal(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _hash(path):
    _main()
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _git(*args):
    p = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *args], capture_output=True)
    require(p.returncode == 0, "could not verify registration or ancestry")
    return p.stdout.strip().decode("utf-8")


def invocation():
    """The only accepted command lines of the registered runner:
    `<stage>`; `<stage> --shard k/n --weights w1,...,wn --machine X` for a
    sharded stage; `merge <stage> --of n`; `speed --machine X`. X is a
    one-letter machine label. Sharding changes where work runs, never what it is."""
    main = getattr(sys.modules["__main__"], "__file__", None)
    argv = sys.argv
    require(main and Path(main).resolve() == ROOT / RUNNER and len(argv) >= 2
            and Path(argv[0]).resolve() == ROOT / RUNNER, "only the registered T026 main script may read")
    args = argv[1:]
    if len(args) == 3 and args[:2] == ["speed", "--machine"] and re.fullmatch(r"[A-Z]", args[2]):
        return dict(stage="speed", mode="speed", machine=args[2])
    if len(args) == 1 and args[0] in STAGES:
        return dict(stage=args[0], mode="full")
    if len(args) == 4 and args[0] == "merge" and args[1] in SHARDED and args[2] == "--of" \
            and re.fullmatch(r"[2-9]", args[3]):
        return dict(stage=args[1], mode="merge", of=int(args[3]))
    if len(args) == 7 and args[0] in SHARDED and args[1] == "--shard" and args[3] == "--weights" \
            and args[5] == "--machine" and re.fullmatch(r"[A-Z]", args[6]):
        part = re.fullmatch(r"([1-9])/([2-9])", args[2])
        weights = re.fullmatch(r"[1-9][0-9]{0,2}(,[1-9][0-9]{0,2}){1,8}", args[4])
        if part and weights:
            k, n = map(int, part.groups())
            w = [int(x) for x in args[4].split(",")]
            if k <= n and len(w) == n:
                return dict(stage=args[0], mode="shard", shard=k, of=n, weights=w, machine=args[6])
    raise Refusal("only the registered T026 main script may read")


def _main():
    return invocation()["stage"]


def _clean():
    head = _git("rev-parse", "HEAD")
    require(not _git("status", "--porcelain", "--untracked-files=all"), "dirty tree")
    require(_git("branch", "-r", "--contains", head), "HEAD is not pushed")
    _git("merge-base", "--is-ancestor", "2c55a61", head)
    return head


def _committed(paths):
    for rel in paths:
        require((ROOT / rel).is_file() and (ROOT / rel).resolve() == ROOT / rel,
                "registration file missing or redirected")
        # --filters reproduces the checked-out bytes, including CRLF on Windows.
        p = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), "cat-file",
                            "--filters", "HEAD:" + rel], capture_output=True)
        require(p.returncode == 0 and digest(p.stdout) == _hash(ROOT / rel),
                "file differs from registered Git blob")
    return {rel: _hash(ROOT / rel) for rel in paths}


def _registration():
    follow = list((ROOT / "prereg").glob("lineB_split_followup_????-??-??.md"))
    require(len(follow) == 1, "one dated release decision required")
    dt.date.fromisoformat(follow[0].stem[-10:])
    paths = (*FILES, follow[0].relative_to(ROOT).as_posix())
    # Pin bootstrap reads to the revision that registered the protocol. A
    # later clean, pushed code change alone cannot authorise another release.
    revision = _git("log", "-1", "--format=%H", "--", PREREG)
    require(re.fullmatch("[0-9a-f]{40,64}", revision), "registration revision missing")
    _git("diff", "--quiet", "--no-ext-diff", revision, "HEAD", "--", *paths, "src/faultline")
    hashes = _committed(paths)
    decision = follow[0].read_text(encoding="utf-8")
    require("D038" in decision and "2c55a61" in decision and "T026" in decision
            and "draft" not in decision.lower(), "release decision missing or draft")
    require("draft" not in (ROOT / PREREG).read_text(encoding="utf-8").splitlines()[0].lower(),
            "draft registration")
    require(json.loads((ROOT / CONFIG).read_text()) == C, "configuration differs")
    return hashes


def release_end(position_dates, step_dates, catalogue_date, gcmt_date):
    require(position_dates and step_dates and catalogue_date and gcmt_date, "missing retrieval date")
    first = min(dt.date.fromisoformat(d[:10])
                for d in [*position_dates, *step_dates, catalogue_date, gcmt_date])
    return io_ngl.date_to_mjd(dt.date(first.year - int(first.month < C["release_month"]), 1, 1))


def _manifest_end():
    positions, steps = [], []
    with MANIFESTS[0].open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] != "ok":
                continue
            url = row["url"]
            if "/gps_timeseries/IGS20/tenv3/IGS20/" in url and url.endswith(".tenv3"):
                positions.append(row["fetched_utc"])
            if url.endswith("/steps.txt"):
                steps.append(row["fetched_utc"])
    return release_end(positions, steps, *(json.loads(p.read_bytes())["retrieved_utc"] for p in MANIFESTS[1:]))


def _module_hashes():
    # Keep workstation/user directory names out of the committed registration.
    modules = {}
    for name, module in tuple(sys.modules.items()):
        source = getattr(module, "__file__", None)
        if source and Path(source).is_file():
            path = Path(source).resolve()
            key = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else name
            modules[key] = _hash(path)
    return modules


def _paths():
    return [*MANIFESTS, COMCAT, GCMT, STEPS, *LISTS.values(), GVP / "manifest.json",
            VOLCANOES, ERUPTIONS, T021,
            *sorted(DAILY.glob("*.npz")),
            *(p for k in COMPONENTS for p in sorted((NGL / "loadpred" / (k + "_cm")).glob("*")) if p.is_file())]


def verify():
    """Re-establish authority at each stage, before accessing even run records."""
    step = _main()
    head = _clean()
    files = _registration()
    extra = []
    if step != "inputs":
        extra.append(INPUTS)
    if STAGES.index(step) >= STAGES.index("controls"):
        extra.append(BINDING)
    _committed(extra)
    if step == "inputs":
        require(not (ROOT / INPUTS).exists(), "inputs already bound")
    end = _manifest_end()
    paths = _paths()
    modules = _module_hashes()
    if step == "inputs":
        inventory = dict(head=head, files=files, end=end, modules=modules,
                         inputs={str(p): _hash(p) for p in paths})
    else:
        inventory = json.loads((ROOT / INPUTS).read_bytes())
        require(inventory["files"] == files and inventory["end"] == end, "registration changed")
        _git("merge-base", "--is-ancestor", inventory["head"], head)
        require(set(inventory["inputs"]) == set(map(str, paths)), "input set changed")
        require(all(_hash(p) == h for p, h in inventory["inputs"].items()), "inputs changed")
        require(modules == inventory["modules"], "loaded modules changed")
        if BINDING in extra:
            require(json.loads((ROOT / BINDING).read_bytes())["inputs"] == _hash(ROOT / INPUTS),
                    "binding has wrong inputs")
    return inventory


def _guard():
    # Keep the guard independent of caller-provided flags, paths and tokens.
    step = _main()
    head = _clean()
    files = _registration()
    if step == "inputs":
        require(not (ROOT / INPUTS).exists(), "inputs already bound")
        return _manifest_end()
    extra = [INPUTS] if step in ("availability", "bind") else [INPUTS, BINDING]
    _committed(extra)
    inventory = json.loads((ROOT / INPUTS).read_bytes())
    require(files == inventory["files"] and inventory["end"] == _manifest_end(), "bad release hashes")
    _git("merge-base", "--is-ancestor", inventory["head"], head)
    require(all(inventory["inputs"].get(str(p)) == _hash(p) for p in MANIFESTS), "changed manifests")
    if BINDING in extra:
        require(json.loads((ROOT / BINDING).read_bytes())["inputs"] == _hash(ROOT / INPUTS), "bad binding")
    return inventory["end"]


def speed_names():
    return sorted(path.stem for path in DAILY.glob("*.npz"))


def speed_station(name):
    """The speed benchmark reads records before 2019 through the locked
    loader only (lock.load_station_prelock), never a released value."""
    require(re.fullmatch(r"[a-zA-Z0-9_]+", name), "bad station key")
    return lock.load_station_prelock(name, daily_dir=DAILY)


def load_station_released(station=None, *, with_loading=False):
    """Read one station or start one guarded pass through all daily files."""
    end = _guard()

    def _station(name, end):
        require(re.fullmatch(r"[a-zA-Z0-9_]+", name), "bad station key")
        a, meta = io_ngl.load_station_file(DAILY / io_ngl.safe_file_name(name + ".npz"))
        mask = a["mjd"] < end
        return ({key: v[mask] for key, v in a.items()},
                {k: meta[k] for k in ("station", "lat", "lon")})


    def _loading(name, days, end):
        require(re.fullmatch(r"[a-zA-Z0-9_]+", name) and np.all(days < end), "invalid loading request")
        total = np.zeros((len(days), 2))
        for k in COMPONENTS:
            path = NGL / "loadpred" / (k + "_cm") / io_ngl.safe_file_name(name.lower())
            if not path.is_file():
                return None
            values = np.full_like(total, np.nan)
            with path.open(encoding="utf-8", errors="replace") as f:
                last = None
                for line in f:
                    p = line.split()
                    if len(p) < 6 or len(p[1]) != 7 or not p[1][:2].isdigit():
                        continue
                    try:
                        t = io_ngl.yymmmdd_to_mjd(p[1])
                    except (KeyError, ValueError):
                        continue
                    if t >= end:
                        break
                    require(last is None or t > last, "unordered loading file")
                    last = t
                    i = days.searchsorted(t)
                    if i < len(days) and days[i] == t:
                        values[i] = np.asarray(p[3:5], float) * 1000
            total += values
        return total


    if station is not None:
        return _station(station, end)

    def stream():
        for path in sorted(DAILY.glob("*.npz")):
            name = path.stem
            a, meta = _station(name, end)
            if len(a["mjd"]):
                load = _loading(name, a["mjd"], end) if with_loading else None
                # Windows device-name escaping applies only to disk paths.
                yield meta["station"], a, meta, load

    return stream()


def read_catalogue_released(kind="comcat"):
    end = _guard()
    if kind == "T021":
        require(_main() == "scan", "cross-match only after freezing")
        episodes = json.loads(T021.read_bytes())["evaluation"]["catalogue"]
        require(all(e["first"] <= e["last"] < lock.LOCK_MJD for e in episodes),
                "invalid T021 interval")
        return [e for e in episodes if e["last"] < end]
    if kind == "lists":
        known, eruptions, positions = [], [], {}
        for region, path in LISTS.items():
            with path.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    start = io_ngl.date_to_mjd(dt.date.fromisoformat(r["start"]))
                    if start >= end or r["source"].startswith("WEAK"):
                        continue
                    if region == "hikurangi" and r["start"] > "2010-12-31":
                        continue
                    stop = min(end - 1, io_ngl.date_to_mjd(dt.date.fromisoformat(r["end"])))
                    known.append((region, start, stop, float(r["lat"]), float(r["lon"]), float(r["patch_km"] or 0)))
        with VOLCANOES.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                positions[r["Volcano_Number"].strip()] = float(r["Latitude"]), float(r["Longitude"])
        with ERUPTIONS.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                key = r["Volcano_Number"].strip()
                y = int(float(r["StartDateYear"] or 0))
                if key in positions and 0 < y < io_ngl.mjd_to_date(end).year:
                    m, d = (int(float(r["StartDate" + k] or 0)) for k in ("Month", "Day"))
                    t = io_ngl.date_to_mjd(dt.date(y, m or 1, d or 1))
                    if t < end:
                        eruptions.append((t, *positions[key]))
        return known, eruptions
    require(kind == "comcat", "unknown catalogue")
    out = [e for e in lb.events_from_rows(lock.read_catalogue_prelock(COMCAT))
           if e.mjd < end and e.mag >= C["quake"]] if end > lock.LOCK_MJD else []
    with COMCAT.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if end > lock.LOCK_MJD and r["time"][:10] < lock.LOCK_ISO_DAY:
                continue
            t = lock._iso_to_mjd(r["time"])
            if t >= end:
                break
            if (r["type"] == "earthquake" and r["mag"].strip()
                    and r["latitude"].strip() and r["longitude"].strip() and float(r["mag"]) >= C["quake"]):
                out.append(lb.Event(r["id"], t, float(r["latitude"]), float(lb.normalise_lon(float(r["longitude"]))),
                                    float(r["depth"].strip() or 10), float(r["mag"]), r.get("magType", "")))
    require(all(a.mjd <= b.mjd for a, b in zip(out, out[1:])), "unordered catalogue")
    return out


def read_gcmt_released():
    end = _guard()
    out = []
    with GCMT.open(encoding="ascii", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            day = io_ngl.date_to_mjd(dt.date.fromisoformat(line[5:15].replace("/", "-")))
            if day >= end:
                break
            h, m, s = map(float, line[16:26].split(":"))
            t = day + (h * 3600 + m * 60 + s) / 86400
            name, centroid, exponent, planes = (next(f) for _ in range(4))
            if t >= end:
                continue
            parts, c = planes.split(), centroid.split()
            moment = float(parts[-7]) * 10. ** int(exponent[:2]) * 1e-7
            out.append(dict(id=name[:16].strip(), mjd=t, lat=float(line[27:33]), lon=float(line[34:41]),
                            clat=float(c[3]), clon=float(c[5]), cdepth_km=float(c[7]), m0=moment,
                            mw=(math.log10(moment) - 9.1) / 1.5, plane1=tuple(map(float, parts[-6:-3])),
                            plane2=tuple(map(float, parts[-3:]))))
    return out


def read_steps_released():
    end = _guard()
    by = {n: list(v[v < end]) for n, v in lb.read_equipment_steps_prelock(STEPS).items()}
    if end <= lock.LOCK_MJD:
        return {n: np.asarray(days, int) for n, days in by.items() if days}
    with STEPS.open("rb") as f:
        for line in f:
            p = line.split(None, 3)
            if len(p) >= 3 and p[2] == b"1":
                day = io_ngl.yymmmdd_to_mjd(p[1].decode("ascii"))
                if lock.LOCK_MJD <= day < end:
                    by.setdefault(p[0].decode("ascii"), []).append(day)
    return {n: np.array(sorted(days), int) for n, days in by.items()}


def open_cache(name, mode="rb"):
    _guard()
    require(re.fullmatch(r"[a-zA-Z0-9_]+\.[a-z0-9]+", name) and io_ngl.safe_file_name(name) == name and mode in ("rb", "xb"),
            "invalid cache path or mode")
    path = CACHE / name
    require(path.resolve() == path and (not path.exists() or path.stat().st_nlink == 1),
            "redirected cache")
    if mode == "xb":
        CACHE.mkdir(parents=True, exist_ok=True)
    return path.open(mode)


# Files of a running stage: its mapped inputs and its finished blocks. They
# hold released data and lie in the cache, behind the same guard. A stage can
# reach only files that carry its own name. The runner binds their content.
WORK = "work"
WORK_NAME = re.compile(r"(controls|thresholds|calibration|scan)_(full|merge|shard[1-9]of[2-9])_[a-z][a-z0-9]{0,31}\.(bin|pkl|json|lock)")


def _work_paths(names):
    _guard()
    step = _main()
    paths = []
    for name in names:
        match = WORK_NAME.fullmatch(name)
        require(match and match[1] == step, "invalid work file")
        path = CACHE / WORK / name
        require(path.resolve() == path and (not path.exists() or path.stat().st_nlink == 1), "redirected work file")
        paths.append(path)
    return paths


def open_work(name, mode="rb"):
    """Open one file of the running stage. Workers call this themselves: a
    spawned process has the runner as its main script and its command line."""
    path, = _work_paths([name])
    require(mode in ("rb", "r+b", "xb") or (mode == "ab" and name.endswith(".lock")), "invalid work mode")
    if mode in ("xb", "ab"):
        path.parent.mkdir(parents=True, exist_ok=True)
    return path.open(mode)


def _store(path, parts):
    """Complete on the disk, or not there under this name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path = path.with_name(path.name + ".tmp")
    require(path.resolve() == path and (not path.exists() or path.stat().st_nlink == 1), "redirected work file")
    sha = hashlib.sha256()
    with path.open("wb") as f:
        for part in parts:
            f.write(part)
            sha.update(part)
        f.flush()
        os.fsync(f.fileno())
    return path, sha.hexdigest()


def write_work(name, parts):
    """Write a whole file of the running stage and give it its name last."""
    path, = _work_paths([name])
    temporary, sha = _store(path, parts)
    os.replace(temporary, path)
    return sha


def remove_work(names, prefix=None):
    """Remove files of the running stage, or all of them but its lock."""
    paths = _work_paths(names)
    if prefix is not None:
        _work_paths([prefix + "_run.lock"])
        paths += [p for p in (CACHE / WORK).glob(prefix + "_*") if p.suffix != ".lock"]
    for path in paths:
        path.unlink(missing_ok=True)


def publish_work(prefix, name, parts):
    """Write a result into the cache in one move. An existing result is never
    replaced; the same bytes, left by a stopped run, are accepted."""
    path, = _work_paths([prefix + "_result.json"])
    require(re.fullmatch(_main() + r"(_shard[1-9]of[2-9])?(_link)?\.json", name), "invalid cache path or mode")
    target = CACHE / name
    require(target.resolve() == target and (not target.exists() or target.stat().st_nlink == 1), "redirected cache")
    temporary, sha = _store(path, parts)
    if target.exists():
        require(_hash(target) == sha, "a different result exists")
        temporary.unlink()
    else:
        os.rename(temporary, target)
    return sha
