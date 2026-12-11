"""Pick ~5 long-record, recently updated stations per region from NGL DataHoldings.txt (spread >= 30 km apart)."""
import math, sys
root = r"D:\Faultline\raw\ngl\meta\DataHoldings.txt"
REG = {  # name: (lat0, lat1, lon0, lon1)
 "Cascadia": (40, 50, -125, -121.5), "Japan": (31, 42, 130, 142), "NZ_North": (-41.5, -34.5, 172, 179),
 "Guerrero_Oaxaca": (15.5, 18.5, -102, -96), "Chile": (-40, -18, -75, -69), "Alaska": (55, 65, -165, -140),
 "Iceland": (63, 66.5, -24, -13), "Hawaii": (18.8, 20.3, -156.2, -154.7),
 "CentralValley_CA": (36, 39, -122.2, -119.5), "Greenland": (59, 84, -75, -26),
 "Europe_stable": (47, 55, 5, 20), "Australia_stable": (-35, -20, 120, 145)}
rows = []
for l in open(root, encoding="utf-8", errors="replace").read().splitlines()[1:]:
    p = l.split()
    lon = float(p[2]); lon = lon-360 if lon > 180 else lon
    rows.append((p[0], float(p[1]), lon, p[7], p[8], int(p[10])))
def dist(a, b):
    return 111.2*math.hypot(a[1]-b[1], (a[2]-b[2])*math.cos(math.radians(a[1])))
out = []
for name, (a0, a1, o0, o1) in REG.items():
    c = [r for r in rows if a0 <= r[1] <= a1 and o0 <= r[2] <= o1 and r[4] >= "2026-06-01"]
    c.sort(key=lambda r: -r[5])
    ch = []
    for r in c:
        if all(dist(r, q) > 30 for q in ch): ch.append(r)
        if len(ch) == 5: break
    for r in ch: out.append((name,)+r)
    print(name, len(c), [(r[0], r[5]) for r in ch], file=sys.stderr)
with open("docs/sample_stations.txt", "w") as f:
    f.write("# station region lat lon first last numsol  (selected by scripts/pick_sample.py)\n")
    for o in out: f.write("%s %s %.4f %.4f %s %s %d\n" % (o[1], o[0], o[2], o[3], o[4], o[5], o[6]))
