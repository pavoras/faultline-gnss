"""Line A tier 2 on the tuning regions (ledger T018, pre-registration
`prereg/T018_tier2_tuning.md`; decisions D019 point 2 and D022).

Tier 2 ranks the untransformed statistic: per stream (lag x pass x
neighbourhood kind x statistic) the top K events, with no false-alarm
number. This module holds the fixed rules of the tuning diagnostic:

- K per region from metadata only: K = max(10, round(SY / 100)), SY = the
  station-years of data before 2018-01-01 of the stations inside the box
  whose span (first to last day, clipped at 2018-01-01) is at least 3 years
  of 365 days; a station's data years are its days with data before 2019
  times the share of its span before 2018 (station quality table). Recall
  is also given at round(K / 2) and 2K.
- Top-k selection: u_k is a value of the fine ladder floor * 1.01^j (the
  stream's floor of the network stage) at which the within-lag linking of
  the network stage (`network_stage.link_detections`, detections with
  value > u) gives at least k events, found in two stages: the highest
  coarse value (j = 0, 16, 32, ...) with at least k events, scanned from
  the top down, then the highest of the 15 fine values above it with at
  least k events, if any. The count need not fall monotonically with u, so
  u_k is not always the highest ladder value with k events; values above
  the next coarse value are not searched. The events at u_k are ranked
  by peak value (ties: earlier peak, lower site index) and the first k kept.
  If the floor itself gives fewer than k events, all of them are kept and
  the stream is flagged.
- Event span: [first - 1.5 lag, last + 1.5 lag] (MJD of the first and last
  detection); footprint: the centre sites of its detections.
- Matching: a catalogue entry is matched by an event if a footprint site
  lies within 100 km plus the entry's patch radius of the entry's centroid
  and the event span overlaps [start - 5 d, end + 5 d]. A weak entry (its
  `source` starts with "WEAK": location unreliable) is matched in time only,
  by any event (footprints lie in the region box), is eligible with any 3
  valid centre sites, and enters only a separate descriptive recall; the
  primary recall, its baseline, the tremor recall and the pooled recall
  count non-weak entries only, and an event matched only by weak entries
  is not "matched" but carries the descriptive label `weak_match`.
- Eligibility of an entry at a lag (per pass and component group): its
  window [start - 1.5 lag, end + 1.5 lag] lies inside the grid, which ends
  before 2018-01-01, and at least 3 centre sites within the matching
  distance have a valid value of the stream's field (H: east and north, U:
  up) at the grid time nearest to the entry's midpoint.
- Recall: share of eligible entries matched by at least one of the k events.
  Chance baseline: the same with the catalogue dates moved by whole calendar
  years, -5..-1 and +1..+5 (ten shifts, the season kept).
- Labels of an event (several can apply): `equipment` (NGL code-1 step at a
  station of a footprint site inside the span), `earthquake` (NGL code-2
  step at such a station dated from 365 days before the span's start to its
  end: causal direction only), `common_mode` (pass A only: no pass-B
  detection of the same stream above the pass-B u_k within 100 km of a
  footprint site and inside the span; not applicable without pass B),
  `edge_gap` (the span holds the first or last valid grid time of a
  footprint site, or a run of invalid grid times longer than the lag),
  `season` (descriptive only: at least 3 other top-k events of the stream
  peak in other years within 30 days of the same day of the year).
  `unexplained` = not matched and none of equipment, earthquake,
  common_mode, edge_gap.

Revision options (decision D024 points 2, 3 and 7, review conditions; all off by default, so
the T018 diagnostic is unchanged; `OPTION_DEFAULTS`):
- `merge_km` (point 3, fragment linking before ranking): after the
  within-lag linking at u, two events are joined into one episode if their
  spans overlap and a footprint site of one lies within `merge_km` of a
  footprint site of the other; joining is transitive (connected
  components). An episode's peak is the highest of its fragments, its
  detections, footprint and dates are the union, and `n_fragments` counts
  the events joined. Counting, the threshold search and the ranking then
  use episodes.
- `merge_cap` (None, or {"span_lags": a, "span_days": b, "extent_km": d}):
  with `merge_km`, a join is refused if the joined episode would have a
  detection span (last minus first detection day) above a * lag + b days, or
  two footprint sites farther apart than d km (great circle). Candidate
  pairs are then taken in a fixed order (the earlier-starting event of a pair
  first, then the later one, both by span start, ties by event label) and
  joined one by one with union-find, so the episodes depend on this order
  rather than being connected components. An event whose own span or extent
  is already above the cap is never joined. Without `merge_cap` the joining
  is transitive as above.
- `min_footprint` (point 2): only episodes (or events, without merging)
  whose footprint holds at least this many distinct centre sites are
  counted, ranked and kept; applied after merging.
- `baseline_by_shift` (point 7): the recall blocks also list, per calendar
  shift, the recall, matched and eligible counts of the shifted catalogue,
  and the descriptive pooled recall lists its shifts too.
- `threshold_scan` ("coarse" or "fine"): "coarse" is the two-stage search
  above (T018). "fine" scans every value of the fine ladder from the top
  down and takes the highest at which the count reaches k. With merging
  and a minimum footprint the count is not monotone in u (a lower u can
  join fragments or lift a fragment to the minimum footprint), so the two
  rules can differ; "fine" is the rule "u_k = the highest fine-ladder value
  with at least k episodes". Its cost is one linking per ladder value
  above u_k, at the high values where few detections are linked.

With any option away from its default, every listed event (episode) also
carries its size, `n_sites` (distinct centre sites of its footprint) and
`span_days` (last minus first detection day), and `n_fragments`. With all
options at their defaults the output is that of T018.

Nothing here selects or scores a time window by earthquakes; code-2 steps
only label events that were selected without them. Every date used is
before 2018-01-01; steps and catalogue rows dated on or after it are skipped
unread beyond their date.
"""
import csv
import datetime as dt
import math

import numpy as np

from . import network_stage as ns
from .io_ngl import date_to_mjd, mjd_to_date, yymmmdd_to_mjd
from .lineb_look import check_token

CUTOFF_MJD = date_to_mjd(dt.date(2018, 1, 1))          # 58119: no date on or after this is used
REGIONS = {
    "cascadia": (40.0, 50.5, -128.0, -120.0),
    "swjapan": (31.0, 36.0, 130.0, 139.0),
    "hawaii": (18.5, 20.5, -156.5, -154.5),
    "ceurope": (46.0, 54.0, 4.0, 16.0),
}
LAGS = (3, 7, 14, 30, 60, 120, 240, 480)
PRIMARY_LAGS = (3, 7, 14, 30, 60, 120)                   # recall is a result only here
BUFFER_KM = 2800.0                                       # largest ring (2500 km) + 300 km
MIN_YEARS = 3.0
SY_PER_K = 100.0
K_MIN = 10
LADDER_STEP = 0.01
COARSE_EVERY = 16
MATCH_KM = 100.0
SPAN_FACTOR = 1.5
CATALOGUE_TOL_DAYS = 5
ELIGIBLE_MIN_SITES = 3
SHIFT_YEARS = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)
EARTHQUAKE_BEFORE_DAYS = 365
SEASON_DAYS = 30
SEASON_MIN_OTHERS = 3
TOP_PRINT = 10
LABELS = ("equipment", "earthquake", "common_mode", "edge_gap", "season", "weak_match")
WEAK_PREFIX = "WEAK"                                     # `source` starting with it: weak entry
ARTEFACT_LABELS = ("equipment", "earthquake", "common_mode", "edge_gap")
TREMOR_VALUES = ("yes", "no", "unknown")


OPTION_DEFAULTS = {"merge_km": None, "min_footprint": 1, "baseline_by_shift": False, "threshold_scan": "coarse",
                   "merge_cap": None}
MERGE_CAP_KEYS = ("span_lags", "span_days", "extent_km")
THRESHOLD_SCANS = ("coarse", "fine")


def check_options(options):
    """The revision options with defaults filled in (see the module docstring)."""
    opts = dict(OPTION_DEFAULTS)
    for key, value in (options or {}).items():
        if key not in OPTION_DEFAULTS:
            raise ValueError("unknown tier-2 option %r" % (key,))
        opts[key] = value
    if opts["merge_km"] is not None:
        opts["merge_km"] = float(opts["merge_km"])
        if not opts["merge_km"] >= 0:
            raise ValueError("merge_km must be >= 0")
    if opts["merge_cap"] is not None:
        cap = dict(opts["merge_cap"])
        if sorted(cap) != sorted(MERGE_CAP_KEYS):
            raise ValueError("merge_cap needs exactly the keys %s" % ", ".join(MERGE_CAP_KEYS))
        cap = {k_: float(cap[k_]) for k_ in MERGE_CAP_KEYS}
        if not all(v >= 0 for v in cap.values()):
            raise ValueError("merge_cap values must be >= 0")
        if opts["merge_km"] is None:
            raise ValueError("merge_cap needs merge_km")
        opts["merge_cap"] = cap
    opts["min_footprint"] = int(opts["min_footprint"])
    if opts["min_footprint"] < 1:
        raise ValueError("min_footprint must be >= 1")
    opts["baseline_by_shift"] = bool(opts["baseline_by_shift"])
    if opts["threshold_scan"] not in THRESHOLD_SCANS:
        raise ValueError("threshold_scan must be one of %s" % ", ".join(THRESHOLD_SCANS))
    return opts


def settings(options=None):
    """Every fixed number of the diagnostic (stored in the inputs file). The
    revision options are added only when one differs from its default."""
    out = _settings()
    opts = check_options(options)
    if opts != OPTION_DEFAULTS:
        out["options"] = opts
    return out


def _settings():
    return {"cutoff": mjd_to_date(CUTOFF_MJD).isoformat(), "regions": {k: list(v) for k, v in REGIONS.items()},
            "lags": list(LAGS), "primary_lags": list(PRIMARY_LAGS), "buffer_km": BUFFER_KM,
            "min_years": MIN_YEARS, "sy_per_k": SY_PER_K, "k_min": K_MIN, "ladder_step": LADDER_STEP,
            "coarse_every": COARSE_EVERY, "match_km": MATCH_KM, "span_factor": SPAN_FACTOR,
            "catalogue_tol_days": CATALOGUE_TOL_DAYS, "eligible_min_sites": ELIGIBLE_MIN_SITES,
            "shift_years": list(SHIFT_YEARS), "earthquake_before_days": EARTHQUAKE_BEFORE_DAYS,
            "season_days": SEASON_DAYS, "season_min_others": SEASON_MIN_OTHERS, "top_print": TOP_PRINT}


# ---------------------------------------------------------------------------
# K and station lists (metadata only)
# ---------------------------------------------------------------------------

def read_station_spans(quality_csv):
    """Stations with data before the cutoff, from the station quality table:
    (names, lat, lon, first MJD, end MJD, data years). end = min(last day +
    1, cutoff); data years = the table's days with data before 2019, times
    the share of the station's span that lies before the cutoff, / 365.25.
    Only dates and day counts of the table are used."""
    names, lat, lon, first, end, years = [], [], [], [], [], []
    with open(quality_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("pre_first"):
                continue
            a = date_to_mjd(dt.date.fromisoformat(r["pre_first"]))
            if a >= CUTOFF_MJD:
                continue
            b = date_to_mjd(dt.date.fromisoformat(r["pre_last"])) + 1
            names.append(r["station"])
            lat.append(float(r["lat"]))
            lon.append(float(r["lon"]))
            first.append(a)
            end.append(min(b, CUTOFF_MJD))
            years.append(int(r["pre_days"]) * min(1.0, (end[-1] - a) / max(1, b - a)) / 365.25)
    lon = (np.asarray(lon, dtype=np.float64) + 180.0) % 360.0 - 180.0
    return (np.array(names), np.asarray(lat, dtype=np.float64), lon, np.asarray(first, dtype=np.int64),
            np.asarray(end, dtype=np.int64), np.asarray(years, dtype=np.float64))


def k_rule(station_years):
    return int(max(K_MIN, int(math.floor(station_years / SY_PER_K + 0.5))))


def k_values(k):
    """The three ranking depths: round(K / 2), K, 2K (half rounded up)."""
    return (max(1, int(math.floor(k / 2.0 + 0.5))), int(k), 2 * int(k))


def region_k(lat, lon, first, end, years, box):
    """(stations counted, station-years, K) for a box: stations inside whose
    span before the cutoff is at least MIN_YEARS long (365 days a year), SY
    the sum of their data years."""
    inside = ns.in_box(lat, lon, box) & ((end - first) >= MIN_YEARS * 365)
    sy = float(years[inside].sum())
    return int(inside.sum()), sy, k_rule(sy)


def km_to_box(lat, lon, box, step_deg=0.05):
    """Great-circle distance (km) of points to a lat/lon box: 0 inside, else
    the distance to the nearest of its edges, sampled every `step_deg`."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    la0, la1, lo0, lo1 = box
    width = (lo1 - lo0) % 360.0 if lo0 > lo1 else lo1 - lo0
    los = lo0 + np.linspace(0.0, width, max(2, int(width / step_deg) + 1))
    las = np.linspace(la0, la1, max(2, int((la1 - la0) / step_deg) + 1))
    pts = np.r_[np.c_[np.full(len(los), la0), los], np.c_[np.full(len(los), la1), los],
                np.c_[las, np.full(len(las), lo0)], np.c_[las, np.full(len(las), lo0 + width)]]
    pts[:, 1] = (pts[:, 1] + 180.0) % 360.0 - 180.0
    out = np.full(len(lat), np.inf)
    for a, b in pts:
        out = np.minimum(out, ns.great_circle_km(lat, lon, a, b))
    out[ns.in_box(lat, lon, box)] = 0.0
    return out


def region_stations(names, lat, lon, box):
    """Station names within BUFFER_KM of the box (inside included), sorted."""
    return sorted(names[km_to_box(lat, lon, box) <= BUFFER_KM].tolist())


# ---------------------------------------------------------------------------
# steps and catalogues (dates before the cutoff only)
# ---------------------------------------------------------------------------

def read_steps(path):
    """NGL steps file: ({station: MJD array} of code 1, the same of code 2),
    entries dated before the cutoff only; for a later entry nothing after
    the date is parsed."""
    out = {1: {}, 2: {}}
    with open(path, "rb") as f:
        for line in f:
            p = line.split(None, 3)
            if len(p) < 3:
                continue
            try:
                code = int(p[2])
                if code not in out:
                    continue
                mjd = yymmmdd_to_mjd(p[1].decode("ascii"))
            except (ValueError, KeyError, UnicodeDecodeError):
                continue
            if mjd >= CUTOFF_MJD:
                continue
            out[code].setdefault(p[0].decode("ascii", "replace"), []).append(mjd)
    return tuple({k: np.array(sorted(v), dtype=np.int64) for k, v in out[c].items()} for c in (1, 2))


CATALOGUE_COLUMNS = ("id", "start", "end", "lat", "lon", "patch_km", "kind", "tremor", "source")


def read_catalogue(path):
    """Known-event list of a region (CSV with CATALOGUE_COLUMNS; dates
    YYYY-MM-DD, end >= start, patch_km >= 0, tremor yes/no/unknown). Rows
    starting on or after the cutoff are skipped without reading further
    columns. Returns a list of dicts with integer `start_mjd`, `end_mjd`."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != CATALOGUE_COLUMNS:
            raise ValueError("%s: columns must be %s" % (path, ",".join(CATALOGUE_COLUMNS)))
        seen = set()
        for r in reader:
            start = date_to_mjd(dt.date.fromisoformat(r["start"]))
            if start >= CUTOFF_MJD:
                continue
            end = date_to_mjd(dt.date.fromisoformat(r["end"]))
            if end < start:
                raise ValueError("%s: entry %s ends before it starts" % (path, r["id"]))
            if r["id"] in seen:
                raise ValueError("%s: duplicate id %s" % (path, r["id"]))
            seen.add(r["id"])
            if r["tremor"] not in TREMOR_VALUES:
                raise ValueError("%s: entry %s: tremor must be one of %s" % (path, r["id"], TREMOR_VALUES))
            patch = float(r["patch_km"] or 0.0)
            if patch < 0:
                raise ValueError("%s: entry %s: negative patch_km" % (path, r["id"]))
            rows.append({"id": r["id"], "start_mjd": start, "end_mjd": end, "lat": float(r["lat"]),
                         "lon": (float(r["lon"]) + 180.0) % 360.0 - 180.0, "patch_km": patch,
                         "kind": r["kind"], "tremor": r["tremor"], "source": r["source"],
                         "weak": r["source"].startswith(WEAK_PREFIX)})
    return rows


def _shift_year(mjd, years):
    d = mjd_to_date(mjd)
    try:
        return date_to_mjd(d.replace(year=d.year + years))
    except ValueError:                                    # 29 February
        return date_to_mjd(d.replace(year=d.year + years, day=28))


def shift_catalogue(entries, years):
    """The entries with both dates moved by whole calendar years."""
    out = []
    for e in entries:
        s = dict(e)
        s["start_mjd"] = _shift_year(e["start_mjd"], years)
        s["end_mjd"] = _shift_year(e["end_mjd"], years)
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# top-k events of one stream
# ---------------------------------------------------------------------------

def fine_ladder(floor, vmax, step=LADDER_STEP):
    """floor * (1 + step)^j for j = 0, 1, ... up to the first value >= vmax."""
    floor = float(floor)
    if not (vmax > floor):
        return np.array([floor])
    n = int(math.ceil(math.log(vmax / floor) / math.log1p(step))) + 1
    return floor * (1.0 + step) ** np.arange(n)


def _unit_vectors(lat, lon):
    la, lo = np.radians(np.asarray(lat, dtype=np.float64)), np.radians(np.asarray(lon, dtype=np.float64))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def merge_fragments(site, mjd, labels, n, lag, xyz, merge_km, cap=None):
    """Episode label per detection: the events (`labels`, 0..n-1) whose spans
    [first - 1.5 lag, last + 1.5 lag] overlap and whose footprints come
    within `merge_km` (great circle) are joined, transitively; with `cap`
    (the `merge_cap` option) one by one in a fixed order, refusing joins
    above the cap (module docstring).

    site, mjd : per detection (centre site, MJD); xyz : unit vectors of all sites
    Returns (number of episodes, episode label per detection, fragments per episode).
    """
    if n == 0:
        return 0, np.asarray(labels), np.zeros(0, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    first = np.full(n, np.iinfo(np.int64).max)
    last = np.full(n, np.iinfo(np.int64).min)
    np.minimum.at(first, labels, mjd)
    np.maximum.at(last, labels, mjd)
    lo, hi = first - SPAN_FACTOR * lag, last + SPAN_FACTOR * lag
    pairs = np.unique(np.stack([labels, site]), axis=1)            # (event, footprint site), sorted by event
    cut = np.searchsorted(pairs[0], np.arange(n + 1))
    foot = [pairs[1, cut[i]:cut[i + 1]] for i in range(n)]
    cos_lim = math.cos(min(merge_km / ns.EARTH_RADIUS_KM, math.pi))
    order = np.argsort(lo, kind="stable")
    lo_sorted = lo[order]
    a, b = [], []
    for pos, i in enumerate(order):
        stop = np.searchsorted(lo_sorted, hi[i], side="right")  # later-starting events overlapping i
        for j in order[pos + 1:stop]:
            if (xyz[foot[i]] @ xyz[foot[j]].T).max() >= cos_lim - 1e-12:
                a.append(i)
                b.append(j)
    if cap is None:
        m, comp = ns._components(n, np.array(a, dtype=np.int64), np.array(b, dtype=np.int64))
        return m, comp[labels], np.bincount(comp, minlength=m)
    comp = _capped_union(n, a, b, first, last, foot, xyz, lag, cap)
    keys, comp = np.unique(comp, return_inverse=True)
    return len(keys), comp[labels], np.bincount(comp, minlength=len(keys))


def _capped_union(n, a, b, first, last, foot, xyz, lag, cap):
    """Root per event after joining the candidate pairs (a[i], b[i]) in their
    order, refusing joins above `cap` (span in detection days, extent in km)."""
    max_span = cap["span_lags"] * lag + cap["span_days"]
    cos_ext = math.cos(min(cap["extent_km"] / ns.EARTH_RADIUS_KM, math.pi)) - 1e-12
    parent = np.arange(n)
    lo, hi = first.copy(), last.copy()
    sites = {}
    ok = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def within(i):
        if i not in ok:
            f = foot[i]
            sites[i] = f
            ok[i] = bool(hi[i] - lo[i] <= max_span and (xyz[f] @ xyz[f].T).min() >= cos_ext)
        return ok[i]

    for i, j in sorted(zip(a, b), key=lambda p: (first[p[0]], p[0], first[p[1]], p[1])):
        ri, rj = root(i), root(j)
        if ri == rj or not within(ri) or not within(rj):
            continue
        if max(hi[ri], hi[rj]) - min(lo[ri], lo[rj]) > max_span:
            continue
        if (xyz[sites[ri]] @ xyz[sites[rj]].T).min() < cos_ext:
            continue
        parent[rj] = ri
        lo[ri], hi[ri] = min(lo[ri], lo[rj]), max(hi[ri], hi[rj])
        sites[ri] = np.union1d(sites[ri], sites[rj])
    return np.array([root(i) for i in range(n)], dtype=np.int64)


class StreamEvents:
    """Linking of one stream's detections at chosen thresholds (cached).

    site_lat, site_lon : site coordinates, needed with `merge_km`
    options : revision options (module docstring; default: none, T018 rules)
    """

    def __init__(self, table, members, grid, lag, site_lat=None, site_lon=None, options=None):
        self.table = table
        self.members = members
        self.grid = np.asarray(grid, dtype=np.int64)
        self.lag = int(lag)
        self.mjd = self.grid[np.asarray(table["t"], dtype=np.int64)]
        self.value = np.asarray(table["value"], dtype=np.float64)
        self.site = np.asarray(table["site"], dtype=np.int64)
        self.floor = float(table["floor"])
        self.options = check_options(options)
        self._xyz = None
        if self.options["merge_km"] is not None:
            if site_lat is None or site_lon is None:
                raise ValueError("merge_km needs the site coordinates")
            self._xyz = _unit_vectors(site_lat, site_lon)
        self._count = {}

    def link(self, u):
        """(selected detections, number of kept events, label per selected
        detection: 0..n-1 for kept events, -1 for dropped ones, fragments per
        kept event). Without options: the within-lag events of the network stage."""
        sel = np.flatnonzero(self.value > u)
        s, m = self.site[sel], self.mjd[sel]
        n, labels = ns.link_detections(s, m, self.members, self.lag)
        labels = np.asarray(labels, dtype=np.int64)
        frags = np.ones(n, dtype=np.int64)
        if self._xyz is not None:
            n, labels, frags = merge_fragments(s, m, labels, n, self.lag, self._xyz, self.options["merge_km"],
                                               self.options["merge_cap"])
        if self.options["min_footprint"] > 1 and n:
            sizes = np.bincount(np.unique(np.stack([labels, s]), axis=1)[0], minlength=n)
            keep = sizes >= self.options["min_footprint"]
            new = np.full(n, -1, dtype=np.int64)
            new[keep] = np.arange(int(keep.sum()))
            labels, frags, n = new[labels], frags[keep], int(keep.sum())
        self._count[float(u)] = n
        return sel, n, labels, frags

    def count(self, u):
        u = float(u)
        if u not in self._count:
            self.link(u)
        return self._count[u]

    def threshold_for(self, k):
        """(u_k, flagged): the search of the module docstring (`threshold_scan`)."""
        if len(self.value) == 0:
            return self.floor, True
        ladder = fine_ladder(self.floor, float(self.value.max()))
        if self.options["threshold_scan"] == "fine":
            for j in range(len(ladder) - 1, -1, -1):
                if self.count(ladder[j]) >= k:
                    return float(ladder[j]), False
            return self.floor, True
        j0 = None
        for j in range(((len(ladder) - 1) // COARSE_EVERY) * COARSE_EVERY, -1, -COARSE_EVERY):
            if self.count(ladder[j]) >= k:                     # highest coarse value with k events
                j0 = j
                break
        if j0 is None:
            return self.floor, True
        hi = min(j0 + COARSE_EVERY, len(ladder))
        fine = [j for j in range(j0 + 1, hi) if self.count(ladder[j]) >= k]
        return float(ladder[max(fine) if fine else j0]), False

    def events(self, u):
        """All events at threshold u, ranked (peak value down, then peak MJD, then peak site)."""
        sel, n, labels, frags = self.link(u)
        out = []
        if n == 0:
            return out
        keep = labels >= 0
        sel, labels = sel[keep], labels[keep]
        v, m, s = self.value[sel], self.mjd[sel], self.site[sel]
        order = np.lexsort((s, m, -v, labels))
        lab = labels[order]
        start = np.flatnonzero(np.r_[True, np.diff(lab) != 0])
        bounds = np.r_[start, len(order)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            idx = order[a:b]
            p = idx[0]
            out.append({"peak_value": float(v[p]), "peak_mjd": int(m[p]), "peak_site": int(s[p]),
                        "first_mjd": int(m[idx].min()), "last_mjd": int(m[idx].max()),
                        "n_detections": int(len(idx)), "footprint": np.unique(s[idx])})
            if self.options != OPTION_DEFAULTS:
                out[-1]["n_fragments"] = int(frags[lab[a]])
        out.sort(key=lambda e: (-e["peak_value"], e["peak_mjd"], e["peak_site"]))
        for e in out:
            e["span"] = (e["first_mjd"] - SPAN_FACTOR * self.lag, e["last_mjd"] + SPAN_FACTOR * self.lag)
        return out

    def top(self, k):
        """(u_k, k found, flagged, the top-k events with their rank)."""
        u, flagged = self.threshold_for(k)
        ev = self.events(u)
        if len(ev) < k:
            flagged = True
        ev = ev[:k]
        for r, e in enumerate(ev, 1):
            e["rank"] = r
            e["u"] = u
        return u, len(ev), flagged, ev


# ---------------------------------------------------------------------------
# matching, eligibility, labels
# ---------------------------------------------------------------------------

def _overlap(a0, a1, b0, b1):
    return a0 <= b1 and b0 <= a1


def entry_distance_km(entry, site_lat, site_lon):
    return ns.great_circle_km(site_lat, site_lon, entry["lat"], entry["lon"])


def near_matrix(entries, site_lat, site_lon):
    """bool (n_sites, n_entries): site within MATCH_KM plus the patch radius.
    A weak entry (unreliable location) is near every site: it is matched in
    time only, by any event (whose footprint lies in the region box)."""
    if not entries:
        return np.zeros((len(site_lat), 0), dtype=bool)
    clat = np.array([c["lat"] for c in entries])
    clon = np.array([c["lon"] for c in entries])
    patch = np.array([c["patch_km"] for c in entries])
    weak = np.array([bool(c.get("weak", False)) for c in entries])
    d = ns.great_circle_km(np.asarray(site_lat)[:, None], np.asarray(site_lon)[:, None], clat[None, :], clon[None, :])
    return (d <= MATCH_KM + patch[None, :]) | weak[None, :]


def match_matrix(events, entries, site_lat, site_lon, near=None):
    """bool (n_events, n_entries): event matches entry (module docstring).
    `near` = near_matrix(entries, ...) may be passed (it does not depend on
    the dates)."""
    out = np.zeros((len(events), len(entries)), dtype=bool)
    if not events or not entries:
        return out
    if near is None:
        near = near_matrix(entries, site_lat, site_lon)
    inc = np.zeros((len(events), near.shape[0]), dtype=np.float32)
    for i, e in enumerate(events):
        inc[i, e["footprint"]] = 1.0
    space = (inc @ near.astype(np.float32)) > 0
    s0 = np.array([e["span"][0] for e in events])[:, None]
    s1 = np.array([e["span"][1] for e in events])[:, None]
    c0 = np.array([c["start_mjd"] - CATALOGUE_TOL_DAYS for c in entries])[None, :]
    c1 = np.array([c["end_mjd"] + CATALOGUE_TOL_DAYS for c in entries])[None, :]
    return space & (s0 <= c1) & (c0 <= s1)


def eligible(entries, lag, grid, valid, centres, site_lat, site_lon):
    """bool per entry: eligible at this lag for a field whose validity at the
    centre sites is `valid` (n_centres, n_times); `centres` = site index of
    each row."""
    grid = np.asarray(grid, dtype=np.int64)
    out = np.zeros(len(entries), dtype=bool)
    if len(grid) == 0:
        return out
    g0, g1 = int(grid[0]), int(grid[-1])
    if g1 >= CUTOFF_MJD:
        raise ValueError("grid reaches the cutoff")
    lat, lon = site_lat[centres], site_lon[centres]
    for j, c in enumerate(entries):
        w0 = c["start_mjd"] - SPAN_FACTOR * lag
        w1 = c["end_mjd"] + SPAN_FACTOR * lag
        if w0 < g0 or w1 > g1:
            continue
        mid = 0.5 * (c["start_mjd"] + c["end_mjd"])
        t = int(np.clip(np.searchsorted(grid, mid), 0, len(grid) - 1))
        if t > 0 and abs(grid[t - 1] - mid) <= abs(grid[t] - mid):
            t -= 1
        if c.get("weak", False):                              # any centre site of the box
            near = np.ones(len(centres), dtype=bool)
        else:
            near = ns.great_circle_km(lat, lon, c["lat"], c["lon"]) <= MATCH_KM + c["patch_km"]
        out[j] = int((near & valid[:, t]).sum()) >= ELIGIBLE_MIN_SITES
    return out


def recall(match, elig):
    """Matched share of the eligible entries (None if none is eligible)."""
    n = int(elig.sum())
    if n == 0:
        return None, 0, 0
    hit = int((match.any(axis=0) & elig).sum()) if match.size else 0
    return hit / n, hit, n


def _steps_in(stations, steps, lo, hi):
    for st in stations:
        a = steps.get(st)
        if a is not None and len(a):
            i = np.searchsorted(a, lo)
            if i < len(a) and a[i] <= hi:
                return True
    return False


def gap_or_edge(valid_row, grid, span, lag):
    """True if the span holds the first or last valid grid time of the site,
    or a run of invalid grid times longer than the lag."""
    ok = np.flatnonzero(valid_row)
    if len(ok) == 0:
        return True
    first, last = int(grid[ok[0]]), int(grid[ok[-1]])
    lo, hi = span
    if lo <= first <= hi or lo <= last <= hi:
        return True
    inside = (grid >= lo) & (grid <= hi)
    if not inside.any():
        return False
    bad = ~valid_row[inside]
    if not bad.any():
        return False
    step = int(grid[1] - grid[0]) if len(grid) > 1 else 1
    edges = np.diff(np.r_[0, bad.astype(np.int8), 0])          # runs of invalid grid times
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return bool(((stops - starts) * step > lag).any())


def season_flags(events):
    """Descriptive: for each event, whether at least SEASON_MIN_OTHERS other
    events peak in other years within SEASON_DAYS of its day of the year."""
    dates = [mjd_to_date(e["peak_mjd"]) for e in events]
    doy = np.array([d.timetuple().tm_yday for d in dates])
    year = np.array([d.year for d in dates])
    out = []
    for i in range(len(events)):
        diff = np.abs(doy - doy[i])
        diff = np.minimum(diff, 365 - diff)
        out.append(int(((diff <= SEASON_DAYS) & (year != year[i])).sum()) >= SEASON_MIN_OTHERS)
    return out


def label_events(events, lag, grid, valid_rows, row_of_site, site_stations, steps1, steps2,
                 common_mode_detections=None, site_lat=None, site_lon=None):
    """Labels per event (module docstring). `valid_rows` (n_centres, n_times)
    with `row_of_site` mapping a site to its row; `common_mode_detections`:
    (site, mjd) of the pass-B detections of the same stream above the
    pass-B u_k, or None (no pass B; label not applicable)."""
    seasons = season_flags(events)
    grid = np.asarray(grid, dtype=np.int64)
    for e, season in zip(events, seasons):
        lo, hi = e["span"]
        stations = [st for s in e["footprint"] for st in site_stations[int(s)]]
        lab = {"equipment": _steps_in(stations, steps1, lo, hi),
               "earthquake": _steps_in(stations, steps2, lo - EARTHQUAKE_BEFORE_DAYS, hi),
               "edge_gap": any(gap_or_edge(valid_rows[row_of_site[int(s)]], grid, e["span"], lag)
                               for s in e["footprint"]),
               "season": bool(season)}
        if common_mode_detections is None:
            lab["common_mode"] = None
        else:
            bs, bm = common_mode_detections
            inside = (bm >= lo) & (bm <= hi)
            found = False
            if inside.any():
                cand = np.unique(bs[inside])
                for s in e["footprint"]:
                    d = ns.great_circle_km(site_lat[cand], site_lon[cand], site_lat[int(s)], site_lon[int(s)])
                    if (d <= MATCH_KM).any():
                        found = True
                        break
            lab["common_mode"] = not found
        e["labels"] = lab
    return events


def classify(e, matched):
    """matched / artefact (equipment, common mode, edge or gap) / earthquake / unexplained."""
    if matched:
        return "matched"
    lab = e["labels"]
    if lab["equipment"] or lab.get("common_mode") or lab["edge_gap"]:
        return "artefact"
    if lab["earthquake"]:
        return "earthquake"
    return "unexplained"


# ---------------------------------------------------------------------------
# one region
# ---------------------------------------------------------------------------

def _group(stat):
    return stat[-1]


def analyse_region(token, region, lags, passes, load, catalogue, steps1, steps2, k, options=None):
    """Tier-2 diagnostic of one region. Needs the gate token (real fields).

    load : object with `sites()` -> (lat, lon, stations per site, centre mask),
        `members(kind)`, `grid(lag)`, `tables(lag, pass)` (network-stage
        streams), `valid(lag, pass, group, centres)` -> bool (n_centres, T)
    catalogue : list of entries, or None (no known-event list)
    options : revision options (module docstring); None = the T018 rules
    Returns a dict with per-stream rows and the top events per lag.
    """
    check_token(token)
    opts = check_options(options)
    by_shift = opts["baseline_by_shift"]
    site_lat, site_lon, site_stations, centre_mask = load.sites()
    centres = np.flatnonzero(centre_mask)
    row_of_site = {int(s): i for i, s in enumerate(centres)}
    ks = k_values(k)
    rows, top_lists, pooled_recall = [], {}, {}
    shifted = {y: shift_catalogue(catalogue, y) for y in SHIFT_YEARS} if catalogue else {}
    near = near_matrix(catalogue, site_lat, site_lon) if catalogue else None
    weak = np.array([bool(c.get("weak", False)) for c in catalogue]) if catalogue else None
    region_stations_ = {st for sts in site_stations for st in sts}
    steps_shifted = {y: tuple(shift_steps(st, y, region_stations_) for st in (steps1, steps2)) for y in SHIFT_YEARS}
    tremor = np.array([c["tremor"] == "yes" for c in catalogue]) if catalogue else None
    for lag in lags:
        grid = load.grid(lag)
        if len(grid) and int(grid[-1]) >= CUTOFF_MJD:
            raise ValueError("lag %d: grid reaches 2018-01-01" % lag)
        streams = {}
        for pas in passes:
            tables = load.tables(lag, pas)
            for name, t in tables.items():
                streams[(pas, name)] = StreamEvents(t, load.members(t["neighbourhood"]), grid, lag,
                                                      site_lat, site_lon, options)
        valid = {(pas, g): load.valid(lag, pas, g, centres) for pas in passes for g in ("H", "U")}
        elig_cache = {}
        if catalogue:
            for key, vrows in valid.items():
                elig_cache[key] = (eligible(catalogue, lag, grid, vrows, centres, site_lat, site_lon),
                                   {y: eligible(c, lag, grid, vrows, centres, site_lat, site_lon)
                                    for y, c in shifted.items()})
        pooled = []
        pool_hit = pool_elig = None                            # descriptive pooled recall at K
        pool_shift = {}
        for (pas, name), se in sorted(streams.items()):
            g = _group(se.table["stat"])
            vrows = valid[(pas, g)]
            elig, elig_shift = elig_cache.get((pas, g), (None, {}))
            row = {"region": region, "lag": lag, "pass": pas, "stream": name,
                   "primary": lag in PRIMARY_LAGS, "floor": se.floor, "n_detections": int(len(se.value)),
                   "by_k": {}}
            for kk in ks:
                u, found, flagged, ev = se.top(kk)
                cm = None
                if pas == "A" and "B" in passes and ("B", name) in streams:
                    sb = streams[("B", name)]
                    ub, _ = sb.threshold_for(kk)
                    sel = sb.value > ub
                    cm = (sb.site[sel], sb.mjd[sel])
                label_events(ev, lag, grid, vrows, row_of_site, site_stations, steps1, steps2,
                             cm, site_lat, site_lon)
                entry = {"k": kk, "u": u, "found": found, "flagged": flagged}
                if catalogue:
                    m = match_matrix(ev, catalogue, site_lat, site_lon, near)
                    ms = {y: match_matrix(ev, shifted[y], site_lat, site_lon, near) for y in SHIFT_YEARS}
                    entry.update(_recall_block(m, ms, elig, elig_shift, ~weak, by_shift))
                    rt, _, nt = recall(m, elig & ~weak & tremor)
                    entry.update(recall_tremor=rt, eligible_tremor=nt)
                    if weak.any():                                 # description only
                        entry["weak"] = _recall_block(m, ms, elig, elig_shift, weak, by_shift)
                    if kk == k:
                        hit_v = (m.any(axis=0) if m.size else np.zeros(len(catalogue), bool)) & elig & ~weak
                        pool_hit = hit_v if pool_hit is None else (pool_hit | hit_v)
                        pool_elig = (elig & ~weak) if pool_elig is None else (pool_elig | (elig & ~weak))
                        for y in SHIFT_YEARS:
                            es = elig_shift[y] & ~weak
                            hv = (ms[y].any(axis=0) if ms[y].size else np.zeros(len(catalogue), bool)) & es
                            ph, pe = pool_shift.get(y, (np.zeros(len(catalogue), bool),) * 2)
                            pool_shift[y] = (ph | hv, pe | es)
                    ev_matched = m[:, ~weak].any(axis=1) if m.size else np.zeros(len(ev), dtype=bool)
                    ev_weak = m[:, weak].any(axis=1) if m.size else np.zeros(len(ev), dtype=bool)
                    for i, e in enumerate(ev):
                        e["matched_ids"] = [catalogue[j]["id"] + ("(weak)" if weak[j] else "")
                                            for j in np.flatnonzero(m[i])]
                        e["labels"]["weak_match"] = bool(ev_weak[i] and not ev_matched[i])
                else:
                    ev_matched = np.zeros(len(ev), dtype=bool)
                    for e in ev:
                        e["matched_ids"] = []
                        e["labels"]["weak_match"] = False
                classes = [classify(e, bool(mm)) for e, mm in zip(ev, ev_matched)]
                for e, c in zip(ev, classes):
                    e["class"] = c
                entry["classes"] = {c: classes.count(c) for c in ("matched", "artefact", "earthquake",
                                                                  "unexplained")}
                entry["labels"] = {lab: sum(1 for e in ev if e["labels"].get(lab)) for lab in LABELS}
                if kk == k:                                     # chance rates of matched and labels 1, 2
                    entry["shift_rates"] = shift_rates(ev, site_stations, steps_shifted,
                                                       [ms[y][:, ~weak] for y in SHIFT_YEARS] if catalogue else None)
                entry["common_mode_applicable"] = cm is not None
                row["by_k"][str(kk)] = entry
                if kk == k:
                    entry["events"] = [{"rank": e["rank"], "peak_value": e["peak_value"],
                                        "peak_date": mjd_to_date(e["peak_mjd"]).isoformat(),
                                        "first_date": mjd_to_date(e["first_mjd"]).isoformat(),
                                        "last_date": mjd_to_date(e["last_mjd"]).isoformat(),
                                        "n_detections": e["n_detections"],
                                        **({"n_sites": int(len(e["footprint"])),
                                            "span_days": e["last_mjd"] - e["first_mjd"],
                                            "n_fragments": e["n_fragments"]} if "n_fragments" in e else {}),
                                        "footprint": [int(s) for s in e["footprint"]], "class": e["class"],
                                        "labels": e["labels"], "matched_ids": e["matched_ids"]} for e in ev]
                    for e in ev:
                        pooled.append(dict(e, stream=name, pas=pas))
            rows.append(row)
        top_lists[lag] = pool_top(pooled, site_lat, site_lon)
        if catalogue and pool_elig is not None:
            n = int(pool_elig.sum())
            base = [int(h.sum()) / int(e.sum()) for h, e in pool_shift.values() if e.sum()]
            pooled_recall[lag] = {"recall": (int(pool_hit.sum()) / n) if n else None, "matched": int(pool_hit.sum()),
                                  "eligible": n, "baseline_mean": float(np.mean(base)) if base else None,
                                  "baseline_shifts": len(base)}
            if by_shift:
                pooled_recall[lag]["baseline_by_shift"] = [
                    {"years": y, "recall": (int(h.sum()) / int(e.sum())) if e.sum() else None,
                     "matched": int(h.sum()), "eligible": int(e.sum())} for y, (h, e) in sorted(pool_shift.items())]
    out = {"region": region, "k": k, "k_values": list(ks), "rows": rows, "top": top_lists,
            "pooled_recall_descriptive": pooled_recall,
            "catalogue_entries": len(catalogue) if catalogue else 0,
            "weak_entries": int(weak.sum()) if catalogue else 0,
            "centre_sites": int(len(centres))}
    if opts != OPTION_DEFAULTS:
        out["options"] = opts
    return out


def shift_steps(steps, years, stations):
    """The steps of `stations` with their dates moved by whole calendar years."""
    return {st: np.array(sorted(_shift_year(int(m), years) for m in steps[st]), dtype=np.int64)
            for st in stations if st in steps}


def shift_rates(events, site_stations, steps_shifted, shifted_matches=None):
    """Mean over the calendar shifts of the share of events that match the
    shifted list (non-weak entries; None without a list) and that carry
    label 1 (equipment) or 2 (earthquake) with the step dates shifted."""
    if not events:
        return {"matched": None, "equipment": None, "earthquake": None}
    eq, qu = [], []
    for s1, s2 in steps_shifted.values():
        a = b = 0
        for e in events:
            lo, hi = e["span"]
            stations = [st for s in e["footprint"] for st in site_stations[int(s)]]
            a += _steps_in(stations, s1, lo, hi)
            b += _steps_in(stations, s2, lo - EARTHQUAKE_BEFORE_DAYS, hi)
        eq.append(a / len(events))
        qu.append(b / len(events))
    m = None
    if shifted_matches is not None:
        m = float(np.mean([x.any(axis=1).mean() if x.size else 0.0 for x in shifted_matches]))
    return {"matched": m, "equipment": float(np.mean(eq)), "earthquake": float(np.mean(qu))}


def _recall_block(m, ms, elig, elig_shift, subset, by_shift=False):
    """Recall of the entries in `subset` with its calendar-shift baseline;
    with `by_shift` also the recall, matched and eligible counts per shift."""
    r, hit, n = recall(m, elig & subset)
    base, per = [], []
    for y in SHIFT_YEARS:
        rb, hb, nb = recall(ms[y], elig_shift[y] & subset)
        per.append({"years": y, "recall": rb, "matched": hb, "eligible": nb})
        if rb is not None:
            base.append(rb)
    mean = float(np.mean(base)) if base else None
    out = {"recall": r, "matched": hit, "eligible": n, "baseline_mean": mean,
           "baseline_min": float(np.min(base)) if base else None,
           "baseline_max": float(np.max(base)) if base else None, "baseline_shifts": len(base),
           "excess": (r - mean) if (r is not None and base) else None}
    if by_shift:
        out["baseline_by_shift"] = per
    return out


def pool_top(events, site_lat, site_lon, n=TOP_PRINT):
    """Up to n distinct events over the streams of one lag, by rank within
    the stream, then by peak over u; an event that overlaps in time an
    earlier listed one and lies within MATCH_KM of it is merged into it."""
    order = sorted(events, key=lambda e: (e["rank"], -e["peak_value"] / e["u"], e["peak_mjd"]))
    groups = []
    for e in order:
        joined = False
        for g in groups:
            h = g["first"]
            if not _overlap(e["span"][0], e["span"][1], h["span"][0], h["span"][1]):
                continue
            d = ns.great_circle_km(site_lat[e["footprint"]][:, None], site_lon[e["footprint"]][:, None],
                                   site_lat[h["footprint"]][None, :], site_lon[h["footprint"]][None, :])
            if (d <= MATCH_KM).any():
                g["streams"].append("%s/%s#%d" % (e["pas"], e["stream"], e["rank"]))
                joined = True
                break
        if not joined:
            if len(groups) >= n:
                continue
            groups.append({"first": e, "streams": ["%s/%s#%d" % (e["pas"], e["stream"], e["rank"])]})
    out = []
    for g in groups:
        e = g["first"]
        fp = e["footprint"]
        out.append({"peak_date": mjd_to_date(e["peak_mjd"]).isoformat(),
                    "first_date": mjd_to_date(e["first_mjd"]).isoformat(),
                    "last_date": mjd_to_date(e["last_mjd"]).isoformat(),
                    "lat": round(float(np.mean(site_lat[fp])), 2), "lon": round(float(np.mean(site_lon[fp])), 2),
                    "footprint_sites": int(len(fp)), "peak_over_u": round(e["peak_value"] / e["u"], 3),
                    "class": e["class"], "labels": sorted(k for k, v in e["labels"].items() if v),
                    "matched_ids": e["matched_ids"], "streams": g["streams"]})
    return out


# ---------------------------------------------------------------------------
# printed summary
# ---------------------------------------------------------------------------

def _f(x, nd=2):
    return "-" if x is None else ("%.*f" % (nd, x))


def format_region(res):
    """Capped text summary of one region (the printed result)."""
    ks = res["k_values"]
    lines = ["== %s: K = %d (also %d, %d); %d centre sites; %d catalogue entries" % (
        res["region"], res["k"], ks[0], ks[2], res["centre_sites"], res["catalogue_entries"])]
    lines.append("lag pass stream            | k'/K flag | recall K/2 K 2K | base(K) mean [min,max] excess |"
                 " tremor(K) | matched artefact quake unexpl | equip quake cm edge season weak_match"
                 " | shift share matched equip quake"
                 + (" | weak(K) recall/n base (description)" if res.get("weak_entries") else ""))
    for row in res["rows"]:
        e = row["by_k"][str(res["k"])]
        rec = " ".join(_f(row["by_k"][str(kk)].get("recall")) for kk in ks)
        base = "%s [%s,%s] %s" % (_f(e.get("baseline_mean")), _f(e.get("baseline_min")),
                                  _f(e.get("baseline_max")), _f(e.get("excess")))
        trem = "%s/%d" % (_f(e.get("recall_tremor")), e.get("eligible_tremor", 0) or 0)
        c, lab = e["classes"], e["labels"]
        cm = lab["common_mode"] if e["common_mode_applicable"] else "-"
        sr = e.get("shift_rates", {})
        lines.append("%3d %s%s %-17s | %3d/%-3d %s | %s (n=%s) | %s | %s | %d %d %d %d | %d %d %s %d %d %d | %s %s %s" % (
            row["lag"], row["pass"], "" if row["primary"] else "*", row["stream"], e["found"], res["k"],
            "F" if e["flagged"] else " ", rec, e.get("eligible", "-"), base, trem, c["matched"], c["artefact"],
            c["earthquake"], c["unexplained"], lab["equipment"], lab["earthquake"], cm, lab["edge_gap"],
            lab["season"], lab["weak_match"], _f(sr.get("matched")), _f(sr.get("equipment")),
            _f(sr.get("earthquake")))
            + (" | %s/%d %s" % (_f(e["weak"]["recall"]), e["weak"]["eligible"], _f(e["weak"]["baseline_mean"]))
               if "weak" in e else ""))
    lines.append("(* = descriptive lag; F = fewer than k events above the floor; recall, baseline, tremor and"
                 " pooled numbers count non-weak entries only)")
    for lag, p in res.get("pooled_recall_descriptive", {}).items():
        lines.append("pooled over streams, lag %d, at K (description only): recall %s (%d/%d), shift baseline %s (%d)"
                     % (int(lag), _f(p["recall"]), p["matched"], p["eligible"], _f(p["baseline_mean"]),
                        p["baseline_shifts"]))
    for lag, top in res["top"].items():
        lines.append("-- %s lag %d: top %d events pooled over streams" % (res["region"], int(lag), len(top)))
        for t in top:
            lines.append("  %s (%s..%s) %.2f,%.2f sites %d peak/u %.2f %s %s %s [%s]" % (
                t["peak_date"], t["first_date"], t["last_date"], t["lat"], t["lon"], t["footprint_sites"],
                t["peak_over_u"], t["class"], ",".join(t["labels"]) or "-", ",".join(t["matched_ids"]) or "-",
                " ".join(t["streams"][:4]) + (" +%d" % (len(t["streams"]) - 4) if len(t["streams"]) > 4 else "")))
    return "\n".join(lines)
