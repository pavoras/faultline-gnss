"""Compare T021 timing trials. Default success requires identical file bytes.

    py scripts/lineA_compare.py REF NEW --report differences.json

The report retains both raw SHA256 digests. A second check identifies
differences confined to clocks, local paths and worker completion order.
Use --scientific to accept only those differences and diagnostic logs.
An overlay named daily contains input links and is never traversed.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np


IGNORED = {
    "station_stage.json": ["written_utc", "daily_dir (trial prefix)", "fingerprint (revalidated)",
                           "other_code_sha256.executed_script", "counts.last_run.wall_seconds",
                           "counts.last_run.worker_seconds", "counts.last_run.cache"],
    "network_stage.json": ["run (trial prefix)", "seconds_total", "station_stage_json_sha256 (revalidated)",
                           "lags.*.fields.seconds", "lags.*.passes.*.seconds", "cache"],
    "fields.json": ["key.source_mtime", "seconds"],
    "reference_*.npz": ["key.fields.source_mtime", "summary.seconds"],
    "done.csv": ["seconds", "worker completion order"],
    "outliers_work.csv": ["worker completion order"],
    "stage B baseline and run JSON": ["seconds"],
    "stage A timed tile JSON": ["seconds_rank"],
    "*.log": ["diagnostic log text"],
    "*.ok": ["external timing markers"],
}


def files(root):
    result = {}
    for parent, directories, names in os.walk(root):
        directories[:] = [d for d in directories if d != "daily"]
        for name in names:
            p = Path(parent, name)
            if p.suffix != ".ok":  # external timing driver's completion markers
                result[p.relative_to(root).as_posix()] = p
    return result


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def without_clocks(obj, name, root, path=None):
    if name == "station_stage.json":
        settings = {k: v for k, v in obj.items() if k not in
                    ("kernel", "time_convention", "state", "written_utc", "counts", "fingerprint")}
        expected = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        if obj.pop("fingerprint") != expected:
            raise ValueError("invalid station fingerprint")
        obj.pop("written_utc")
        for key in ("worker_seconds", "wall_seconds"):
            obj["counts"]["last_run"].pop(key)
        obj["counts"]["last_run"].pop("cache", None)
        obj["other_code_sha256"].pop("executed_script", None)
        obj["daily_dir"] = obj["daily_dir"].replace(str(root), "<trial>")
    elif name == "network_stage.json":
        obj.pop("seconds_total")
        obj.pop("cache", None)
        station = Path(obj["run"]) / "station_stage.json"
        # A stage B working copy is restored immediately after each ranking.
        snapshot = path.parent.parent / "station" / "station_stage.json"
        source = snapshot if snapshot.is_file() else station
        if not station.resolve().is_relative_to(root) or obj.pop("station_stage_json_sha256") != sha(source):
            raise ValueError("station stage hash mismatch")
        obj["run"] = str(station.parent.relative_to(root))
        for lag in obj["lags"].values():
            lag["fields"].pop("seconds")
            for entry in lag["passes"].values():
                entry.pop("seconds")
    elif name == "fields.json":
        obj["key"].pop("source_mtime")
        obj.pop("seconds")
    elif name == "key":
        obj["fields"].pop("source_mtime")
    elif name == "summary" or "tile_result" in obj and "seconds" in obj:
        obj.pop("seconds")
    elif "seconds_rank" in obj and "episodes" in obj and "streams" in obj:
        obj.pop("seconds_rank")
    else:
        return None
    # Keep insertion order, including all stream, episode and draw ordering.
    return json.dumps(obj).encode()


def reference_members(path):
    """Hash the uncompressed NPY member bytes including dtype, shape and NaN bits."""
    result = []
    with zipfile.ZipFile(path) as archive, np.load(path, allow_pickle=False) as data:
        for name in archive.namelist():
            if name in ("key.npy", "summary.npy"):
                field = name[:-4]
                payload = without_clocks(json.loads(str(data[field])), field, None)
            else:
                payload = archive.read(name)
            result.append((name, hashlib.sha256(payload).hexdigest()))
    return result


def worker_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    if path.name == "done.csv":
        column = header.index("seconds")
        status = header.index("status")
        for row in rows:
            # Redo markers have no timing. Retain the marker and its place
            # between the baseline and the replacement record for this row.
            if row[status] != "redo":
                float(row[column])
                row[column] = ""
    index = header.index("row")
    return header, sorted(rows, key=lambda row: int(row[index]))


def classify(a, b, roots):
    if a.suffix == ".log":
        return "log"
    if a.name in ("done.csv", "outliers_work.csv"):
        if worker_rows(a) == worker_rows(b):
            return "workers"
    elif a.suffix == ".npz" and a.name.startswith("reference_"):
        if reference_members(a) == reference_members(b):
            return "metadata"
    elif a.suffix == ".json":
        left, right = [without_clocks(json.loads(p.read_bytes()), p.name, root, p)
                       for p, root in zip((a, b), roots)]
        if left is not None and left == right:
            return "metadata"
    return "different"


def compare(ref, new):
    roots = ref.resolve(), new.resolve()
    left, right = map(files, roots)
    if not left or not right:
        raise ValueError("empty trial directory")
    report = {}
    for name in sorted(left.keys() | right.keys()):
        x = sha(left[name]) if name in left else None
        y = sha(right[name]) if name in right else None
        status = "identical"
        if x != y:
            status = "missing" if None in (x, y) else classify(left[name], right[name], roots)
        report[name] = dict(status=status, reference=x, candidate=y)
    return report


def evidence(report):
    """Keep raw hashes for both sides, including rejected pairs."""
    return {"ignored": IGNORED, "counts": collections.Counter(v["status"] for v in report.values()),
            "other_differences": [k for k, v in report.items() if v["status"] in ("missing", "different")],
            "files": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--scientific", action="store_true")
    args = parser.parse_args(argv)
    report = compare(args.reference, args.candidate)
    counts = collections.Counter(entry["status"] for entry in report.values())
    print(json.dumps(counts))
    if args.report:
        args.report.write_text(json.dumps(evidence(report), indent=1) + "\n", encoding="utf-8")
    allowed = {"identical"}
    if args.scientific:
        allowed.update(("metadata", "workers", "log"))
    for name, result in report.items():
        if result["status"] not in allowed:
            print(result["status"], name)
    return int(bool(set(counts) - allowed))


if __name__ == "__main__":
    raise SystemExit(main())
