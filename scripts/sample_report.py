"""Sample statistics and contact sheet for the first NGL sample.
Reads D:/Faultline/raw/ngl (tenv3 + steps.txt), writes docs/sample_stats.csv and docs/img/sample_contact.png."""
import csv, os, sys
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\Faultline\raw\ngl"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")
MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}

def mjd_from_yymmmdd(s):
    y = int(s[:2]); y += 1900 if y >= 80 else 2000
    return (datetime(y, MON[s[2:5]], int(s[5:])) - datetime(1858, 11, 17)).days

def load_tenv3(sta):
    rows = []
    with open(os.path.join(ROOT, "IGS20", "tenv3", sta + ".tenv3")) as f:
        next(f)
        for l in f:
            t = l.split()
            rows.append((int(t[3]), float(t[2]), float(t[8]) + float(t[7]), float(t[10]) + float(t[9]), float(t[12]) + float(t[11])))
    a = np.array(rows)
    return a[:, 0].astype(int), a[:, 1], a[:, 2:5]  # mjd, decyr, enu (m, absolute fractional+integer parts)

def load_steps():
    st = {}
    with open(os.path.join(ROOT, "meta", "steps.txt")) as f:
        for l in f:
            t = l.split()
            if len(t) >= 3:
                st.setdefault(t[0], []).append((mjd_from_yymmmdd(t[1]), int(t[2])))
    return st

def design(t, seasonal):
    cols = [np.ones_like(t), t - t.mean()]
    if seasonal:
        for k in (1, 2):
            w = 2 * np.pi * k * t
            cols += [np.sin(w), np.cos(w)]
    return np.column_stack(cols)

def resid(t, y, seasonal):
    A = design(t, seasonal)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ c

def mad_sigma(r):
    return 1.4826 * np.median(np.abs(r - np.median(r)))

def main():
    stations = []
    for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "sample_stations.txt")):
        if l.startswith("#") or not l.strip(): continue
        p = l.split(); stations.append((p[0], p[1]))
    steps = load_steps()
    rows = []; series = {}
    for sta, reg in stations:
        mjd, t, enu = load_tenv3(sta)
        span = mjd[-1] - mjd[0] + 1
        sc = [mad_sigma(resid(t, enu[:, i], True)) * 1000 for i in range(3)]
        # day-to-day scatter on consecutive days only: insensitive to steps, annual terms
        cons = np.diff(mjd) == 1
        d1 = [mad_sigma(np.diff(enu[:, i])[cons]) / np.sqrt(2) * 1000 for i in range(3)]
        s = steps.get(sta, [])
        eq = sum(1 for m, c in s if c == 2); eqp = sum(1 for m, c in s if c == 1)
        d0 = datetime(1858, 11, 17)
        f = lambda m: (d0.fromordinal(d0.toordinal() + int(m))).strftime("%Y-%m-%d")
        rows.append([sta, reg, f(mjd[0]), f(mjd[-1]), len(mjd), "%.4f" % (1 - len(mjd) / span),
                     *["%.2f" % v for v in sc], *["%.2f" % v for v in d1], eqp, eq])
        series[sta] = (reg, mjd, t, enu, s)
    with open(os.path.join(OUT, "sample_stats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "region", "first_date", "last_date", "n_days", "missing_share",
                    "mad_e_mm", "mad_n_mm", "mad_u_mm", "d1mad_e_mm", "d1mad_n_mm", "d1mad_u_mm",
                    "n_steps_equipment", "n_steps_earthquake"])
        w.writerows(rows)
    # contact sheet: longest station per region, 12 regions
    best = {}
    for sta, (reg, mjd, *_r) in series.items():
        if reg not in best or len(mjd) > len(series[best[reg]][1]): best[reg] = sta
    regs = [r for r in dict.fromkeys(r for _, r in stations)]
    fig, axs = plt.subplots(len(regs), 3, figsize=(18, 1.15 * len(regs)), sharex=False)
    for i, reg in enumerate(regs):
        sta = best[reg]; _, mjd, t, enu, s = series[sta]
        for j, comp in enumerate("ENU"):
            ax = axs[i, j]; y = (enu[:, j] - np.polyval(np.polyfit(t, enu[:, j], 1), t)) * 1000
            ax.plot(t, y, ".", ms=0.6, color="k")
            for m, c in s:
                ty = 1980 + (m - 44239) / 365.25 + 0.0
                ty = 2000 + (m - 51544.5) / 365.25
                if t[0] <= ty <= t[-1]:
                    ax.axvline(ty, color="tab:red" if c == 2 else "tab:blue", lw=0.4, alpha=0.5)
            lim = np.percentile(np.abs(y), 99.5) * 1.2
            ax.set_ylim(-lim, lim); ax.tick_params(labelsize=6, length=2)
            ax.set_xlim(1993, 2027)
            if i == 0: ax.set_title(comp + " (mm, line removed)", fontsize=8)
            if j == 0: ax.set_ylabel("%s\n%s" % (reg, sta), fontsize=6)
    fig.suptitle("NGL IGS20 daily tenv3, one station per region; red = listed earthquake step (code 2), blue = equipment change (code 1)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(os.path.join(OUT, "img", "sample_contact.png"), dpi=100)
    print("stations:", len(rows), "contact stations:", best)

main()
