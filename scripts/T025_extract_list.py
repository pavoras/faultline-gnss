"""T025: count-only extraction of the T023 census episodes without attribution (outcomes 4 to 6).

Reads D:/Faultline/runs/T023/full/census.json (written by scripts/lineA_T023.py cmd_run), verifies its SHA-256
against the full hash bound for T025 (prefix and suffix as in docs/T023_results.md) and stops on a mismatch.
It selects by code the selected episodes (X=20) whose outcome is not_localised, not_significant or below_threshold_after_removals. It also selects the comparison
set of attributed episodes (outcomes 1 to 3) and its co-seismic subset (decided by the strong or weak co-seismic
check), the real-signal set of T025. It prints ONLY counts and hashes; no episode identity, key, tile,
date, site or record is printed or written. On any error it prints the exception type only.

List hash: SHA-256 of compact UTF-8 JSON of the sorted list of [index, owner tile, first MJD, last MJD] of the
episodes in the set (sort by index). The run re-derives the list the same way and refuses to proceed on a mismatch.
"""
import hashlib
import json
import sys

CENSUS = "D:/Faultline/runs/T023/full/census.json"
CENSUS_SHA256 = "4f746654cf05809fbee6ea1f2b3dcea278049db52b1f4ace53dde1dd69e29a01"
COSEISMIC = ("coseismic", "coseismic_weak")
X_KEY = "X=20"
TARGET = ("not_localised", "not_significant", "below_threshold_after_removals")
ATTRIBUTED = ("explained_strong", "explained_strong_combination", "explained_weak")


def list_hash(records):
    rows = sorted([int(r["index"])] + [str(r["key"][0]), int(r["key"][1]), int(r["key"][2])] for r in records)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def main():
    raw = open(CENSUS, "rb").read()
    file_sha = hashlib.sha256(raw).hexdigest()
    print("census_sha256", file_sha)
    if file_sha != CENSUS_SHA256:
        print("census_sha256_mismatch_stop")
        sys.exit(2)
    census = json.loads(raw.decode("utf-8"))["census"]
    sel = [r for r in census if (r.get(X_KEY) or {}).get("selected")]
    failed = sum(1 for r in census if r.get(X_KEY) is None)
    target = [r for r in sel if r[X_KEY]["outcome"] in TARGET]
    attributed = [r for r in sel if r[X_KEY]["outcome"] in ATTRIBUTED]
    print("records", len(census), "selected", len(sel), "no_result", failed)
    for o in TARGET:
        print("count", o, sum(1 for r in target if r[X_KEY]["outcome"] == o))
    print("target_n", len(target), "target_list_sha256", list_hash(target))
    print("attributed_n", len(attributed), "strong_n",
          sum(1 for r in attributed if r[X_KEY]["outcome"] != "explained_weak"),
          "attributed_list_sha256", list_hash(attributed))
    cs = [r for r in attributed if r[X_KEY].get("decided_by") in COSEISMIC]
    print("coseismic_n", len(cs), "coseismic_list_sha256", list_hash(cs))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001 - type only, never the message (it could carry an identity)
        print("error", type(e).__name__)
        sys.exit(1)
