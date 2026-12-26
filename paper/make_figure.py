"""Figure 1 of faultline.tex: map of the catalogue (a) and recovery of added offsets (b).

Reads committed tables (experiments/T026/results/*.csv). The grey dots of the map are the station
positions of the Nevada Geodetic Laboratory, which are not redistributed: give the path of a CSV
file with the columns lat and lon as the first argument.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TABLES = next(p for p in HERE.parents if (p / "experiments").is_dir()) / "experiments/T026/results"
SIZES = [3, 5, 7, 10, 14, 20, 40]


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


wrap = lambda x: (float(x) + 180) % 360 - 180
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 9.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.45), width_ratios=[2.35, 1], constrained_layout=True)

# --- a: map ---------------------------------------------------------------------
stations = read(sys.argv[1])
a.scatter([wrap(r["lon"]) for r in stations], [float(r["lat"]) for r in stations], s=0.5, c="0.78", lw=0,
          rasterized=True)
rows = read(TABLES / "episodes.csv")
masked = [r for r in rows if r["masked"] == "yes"]
free = [r for r in rows if r["masked"] == "no"]
assert (len(masked), len(free)) == (513, 107)
a.scatter([wrap(r["lon"]) for r in masked], [float(r["lat"]) for r in masked], s=9, marker="x", c="0.35", lw=0.6)
a.scatter([wrap(r["lon"]) for r in free], [float(r["lat"]) for r in free],
          s=[2.2 * float(r["d3_mm"]) for r in free], facecolor="white", edgecolor="black", lw=0.9)
a.set(xlim=(-180, 180), ylim=(-58, 80), xticks=[], yticks=[])
a.scatter([], [], s=12, marker="o", facecolor="white", edgecolor="black", lw=0.9, label="unmasked (107)")
a.scatter([], [], s=12, marker="x", c="0.35", lw=0.7, label="masked (513)")
a.scatter([], [], s=5, c="0.7", lw=0, label="stations")
a.legend(loc="lower left", frameon=False, fontsize=8.5, handletextpad=0.2, borderpad=0, labelspacing=0.25)
a.set_title("a", loc="left", fontweight="bold", fontsize=10)

# --- b: recovery ----------------------------------------------------------------
kept = {s: [0, 0] for s in SIZES}
for r in read(TABLES / "gates.csv"):
    if r["gate"] == "G2":
        k = kept[int(r["rule"].split("/")[-1])]
        k[0] += int(r["count"]); k[1] += int(r["total"])
for s, (k, n) in kept.items():
    print(f"{s:>3} mm: {k} of {n} = {k / n:.3f}")
b.plot(SIZES, [100 * k / n for k, n in kept.values()], "-o", color="black", ms=3.5, lw=1.2)
b.set_xscale("log")
b.set(xlim=(2.7, 46), ylim=(0, 105), yticks=[0, 25, 50, 75, 100], ylabel="Recovered (%)",
      xlabel="Size of added offset (mm)")
b.set_xticks(SIZES, [str(s) for s in SIZES])
b.minorticks_off()
b.spines[["top", "right"]].set_visible(False)
b.set_title("b", loc="left", fontweight="bold", fontsize=10)
fig.savefig(HERE / "scan.pdf", dpi=600)
