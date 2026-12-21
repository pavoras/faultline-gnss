"""T025 diagnostic on the C_d controls (a synthetic step at every footprint station): how many sites with an
estimate actually carried the overlay.

Reads only run outputs under D:/Faultline/runs/T025 (labels.json, pass1_journal.jsonl, items.pkl,
tables_blind.json and the pass-1 context files of C_d items). The label map is read first; only items labelled
C_d are looked at (items.pkl is a single pickle, so it is loaded whole, but no entry of another set is
accessed). No series is read. Prints counts only: no item identifier, station, site, date or value.

Usage: py scripts/T025_cd_diagnostic.py [--root D:/Faultline/runs/T025] [--out <file>]
"""
import argparse
import json
import os
import pickle
import statistics

RUN_ROOT = os.path.join("D:" + os.sep, "Faultline", "runs", "T025")
ATTRIBUTED = ("explained_strong", "explained_strong_combination", "explained_weak")   # as lineA_T025
MIN_SITES = 3          # A4's explain rule reads the third-largest residual


def site_overlay_counts(st_vec, site_of, overlay):
    """(sites with an estimate, sites whose estimated stations all carry the overlay, sites where only some
    do, sites where none does). A site's vector is the median over its stations with an estimate
    (offsets.site_vectors), so a partly overlaid site holds part of the step."""
    by = {}
    for n, v in st_vec.items():
        if v is None or n not in site_of:
            continue
        by.setdefault(site_of[n], []).append(n in overlay)
    full = sum(1 for f in by.values() if all(f))
    none = sum(1 for f in by.values() if not any(f))
    return len(by), full, len(by) - full - none, none


def in_cd_subset(p1):
    """The G1d subset rule of lineA_T025.subsets for a C item: failed, or selected with a T023 outcome that is
    not an attributed one."""
    o = p1.get("t023_outcome")
    return bool(p1.get("failed")) or bool(p1.get("selected") and o is not None and o not in ATTRIBUTED)


def summarise(rows):
    """Aggregate lines for a list of per-item count dicts."""
    if not rows:
        return ["  no items"]
    med = lambda k: statistics.median(r[k] for r in rows)  # noqa: E731
    lines = ["  items %d" % len(rows),
             "  median sites with an estimate %s (range %d-%d)" % (med("sites"), min(r["sites"] for r in rows),
                                                                   max(r["sites"] for r in rows)),
             "  median sites fully overlaid %s" % med("full"),
             "  median sites without overlay %s (range %d-%d); partly overlaid %s (range %d-%d)" % (
                 med("none"), min(r["none"] for r in rows), max(r["none"] for r in rows),
                 med("partial"), min(r["partial"] for r in rows), max(r["partial"] for r in rows)),
             "  items with >= %d estimated sites without overlay: %d" % (
                 MIN_SITES, sum(r["none"] >= MIN_SITES for r in rows)),
             "  items with >= %d estimated sites not fully overlaid: %d" % (
                 MIN_SITES, sum(r["none"] + r["partial"] >= MIN_SITES for r in rows))]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=RUN_ROOT)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    with open(os.path.join(a.root, "labels.json"), encoding="utf-8") as f:
        cd = sorted(o for o, lab in json.load(f).items() if lab.get("set") == "C_d")
    cds = set(cd)
    p1 = {}
    with open(os.path.join(a.root, "pass1_journal.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)["r"]
                if r["oid"] in cds:
                    p1[r["oid"]] = r
    with open(os.path.join(a.root, "items.pkl"), "rb") as f:
        overlay = {s["oid"]: s.get("overlay") or {} for s in pickle.load(f) if s.get("oid") in cds}
    with open(os.path.join(a.root, "tables_blind.json"), encoding="utf-8") as f:
        tabs = {o: (r.get("table") or {}) for o, r in json.load(f).items() if o in cds}
    rows = []
    for o in cd:
        path = os.path.join(a.root, "ctx", o + ".pkl")
        if not os.path.exists(path):
            continue                    # not relevant in pass 1 (no checks ran)
        with open(path, "rb") as f:
            fld = pickle.load(f)["field"]
        n, full, part, none = site_overlay_counts(fld["st_vec"], fld["site_of"], overlay.get(o, {}))
        a4 = (tabs.get(o, {}).get("checks") or {}).get("A4") or {}
        rows.append({"sites": n, "full": full, "partial": part, "none": none, "subset": in_cd_subset(p1.get(o, {})),
                     "a4_eval": bool(a4.get("evaluable")), "a4_fired": bool(a4.get("fired"))})
    sub = [r for r in rows if r["subset"]]
    ev = [r for r in sub if r["a4_eval"]]
    out = ["T025 C_d diagnostic (counts only)",
           "C_d items: %d labelled, %d with checks run, %d in the G1d subset, %d with A4 evaluable" % (
               len(cd), len(rows), len(sub), len(ev)),
           "", "Per item (G1d subset, A4 evaluable; sorted): sites with an estimate / fully overlaid / partly / none"
           " / A4 fired"]
    for r in sorted(ev, key=lambda r: (r["a4_fired"], r["sites"], r["none"])):
        out.append("  %4d / %4d / %3d / %3d / %s" % (r["sites"], r["full"], r["partial"], r["none"],
                                                   "yes" if r["a4_fired"] else "no"))
    for title, grp in (("All C_d items with checks run", rows), ("G1d subset", sub), ("A4 evaluable", ev),
                       ("A4 evaluable, fired", [r for r in ev if r["a4_fired"]]),
                       ("A4 evaluable, not fired", [r for r in ev if not r["a4_fired"]])):
        out += ["", title] + summarise(grp)
    text = "\n".join(out) + "\n"
    print(text, end="")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
