"""Line B, power of the multi-earthquake stack (PLAN section 7, "Power first").

Synthetic pre-event slip of known size is added to real daily station series
at control times (random times with no earthquake nearby, matched to an
earthquake's station set and season), passed through the stack, and compared
with the same stack without injection. The result is the smallest pre-event
motion the daily data could show, as a function of window length, time shape
and number of events.

Nothing in this module evaluates station series at real earthquake times:
the earthquake list provides the station-event geometry and excludes times
near earthquakes from the controls. Station data are read only through
`faultline.lock.load_station_prelock`, the catalogue only through
`faultline.lock.read_catalogue_prelock`, and control windows end on or
before 2018-01-01 (`CONTROL_END_MAX`).

Units inside: positions and displacements in millimetres, times in MJD
(integer day labels of the daily solutions; a window "ending at" day t uses
days < t, so the solution of day t itself is never used).

The statistic (design in the private draft B1, summarised here):
* window measure of a station and component: median over the last `b` days
  before t of (position minus the prediction of offset, rate, annual and
  semi-annual terms fitted on a reference span of C days that ends W days
  before t), with one pass of 5-sigma outlier rejection in the reference
  span;
* common mode: the component-wise median of the window measures of up to
  `n_ring_max` stations at 250 to 1000 km from the epicentre, subtracted;
* per event: phi_hat = sum_i g_i . clip(r_i / s_i) / s_i / sum_i |g_i / s_i|^2,
  the weighted least-squares amplitude of the template g (displacement per
  unit moment fraction of a pre-slip patch at the hypocentre) with per-station
  noise s_i measured from the event's own control windows;
* stack: weighted mean of phi_hat over events, weights 1 / var(phi_hat over
  the event's controls), capped so that no event carries more than `s_max`.
"""
import hashlib
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .inject import ExpAccel, Ramp
from .io_ngl import date_to_mjd, yymmmdd_to_mjd
from .lock import LOCK_MJD, load_station_prelock
from .sources import RIGIDITY_PA, RectangularFault, moment_from_mw

CONTROL_END_MAX = 58119  # MJD of 2018-01-01: last allowed end day of a control window
EARTH_RADIUS_KM = 6371.0
SIGMA_NOMINAL_MM = np.array([1.0, 1.0, 3.0])  # used only to rank stations and to judge coverage


@dataclass
class PowerSettings:
    """All settings of the power study; stored with every run."""
    # events
    min_mag: float = 6.0
    max_depth_km: float = 60.0
    catalogue_min_mag: float = 5.0   # catalogue used for screening (the stored M >= 5 query)
    # stations
    r_signal_km: float = 200.0
    n_signal_max: int = 50
    n_signal_min: int = 3
    colocate_km: float = 2.0
    ring_in_km: float = 250.0
    ring_out_km: float = 1000.0
    n_ring_max: int = 40
    n_ring_min: int = 5
    # window measure
    windows: tuple = (7, 30, 90, 180)
    block_divisor: float = 8.0        # block length b = max(1, ceil(W / block_divisor))
    ref_span_factor: float = 3.0      # reference span C = max(ref_span_factor * W, ref_span_min)
    ref_span_min: int = 365
    clean_k: float = 5.0
    # source
    stress_drop_pa: float = 1.0e5     # patch size L = (M_p / stress_drop)^(1/3)
    phi_ref: float = 1.0e-2           # moment fraction of the template patch
    min_top_depth_m: float = 1000.0
    mechanism: str = "proxy"          # "proxy": seeded random class per event (no catalogue of mechanisms yet)
    # controls
    n_controls: int = 20
    min_controls: int = 10
    max_candidates_factor: int = 10
    doy_halfwidth: int = 30
    control_end_max: int = CONTROL_END_MAX
    min_weight_frac: float = 0.5
    pre_event_guard_days: int = 365   # control spans avoid the year before any nearby M >= 6
    guard_min_mag: float = 6.0
    guard_extra_km: float = 100.0     # guard earthquakes: epicentre within r_signal + this of the event
    r0_cap_km: float = 2000.0
    block_disp_mm: float = 1.0        # station blocked where an earthquake's far-field offset may exceed this
    # noise
    sigma_floor_mm: tuple = (0.3, 0.3, 1.0)
    min_sigma_values: int = 8
    clip_z: float = 6.0
    # injection
    shapes: tuple = ("ramp", "exp")
    exp_tau_fraction: float = 0.25    # tau = exp_tau_fraction * W
    phi_levels: tuple = tuple(float(10.0 ** (-4 + 0.25 * k)) for k in range(21))
    # stack
    s_max: float = 0.1
    n_draws: int = 4000
    alphas: tuple = (0.01, 0.05)
    power_targets: tuple = (0.5, 0.8)
    seed: int = 20261213

    def block_len(self, w):
        return max(1, int(math.ceil(w / self.block_divisor)))

    def ref_span(self, w):
        return int(max(self.ref_span_factor * w, self.ref_span_min))

    def to_json(self):
        d = asdict(self)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


# ---------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------

def great_circle_km(lat0, lon0, lat, lon):
    """Great-circle distance (km) on a sphere of radius 6371 km."""
    p0, l0 = np.radians(lat0), np.radians(lon0)
    p, l = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    h = np.sin((p - p0) / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin((l - l0) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def normalise_lon(lon):
    """Longitude in [-180, 180)."""
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def r0_km(mag, cap_km=None):
    """NGL's distance rule for earthquake steps, 10^(0.5 M - 0.79) km, optionally capped."""
    r = 10.0 ** (0.5 * np.asarray(mag, float) - 0.79)
    return np.minimum(r, cap_km) if cap_km is not None else r


def blocking_radius_km(mag, settings):
    """Distance within which a listed earthquake removes a station from
    windows that contain it or its post-seismic period: the smaller of NGL's
    r0 and the distance at which the far-field static offset of a point
    source, about M0 / (4 pi mu r^2), falls to `block_disp_mm`."""
    m0 = moment_from_mw(np.asarray(mag, float))
    r_disp = np.sqrt(m0 / (4 * np.pi * RIGIDITY_PA * settings.block_disp_mm * 1e-3)) / 1e3
    return np.minimum(r0_km(mag, settings.r0_cap_km), r_disp)


def postseismic_days(mag):
    """Days after an earthquake treated as post-seismic for screening (stated choice)."""
    m = np.asarray(mag, float)
    return np.select([m < 6.0, m < 7.0, m < 8.0], [30, 180, 730], default=1825).astype(int)


# ---------------------------------------------------------------------------
# Inputs: catalogue rows, station table, equipment steps
# ---------------------------------------------------------------------------

@dataclass
class Event:
    id: str
    mjd: float          # origin time, fractional MJD (UTC)
    lat: float
    lon: float
    depth_km: float
    mag: float
    mag_type: str = ""

    @property
    def day(self):
        """Day label of the event's own daily solution; data used are < day."""
        return int(math.floor(self.mjd))

    @property
    def moment(self):
        return moment_from_mw(self.mag)


def events_from_rows(rows, event_types=("earthquake",)):
    """Catalogue rows (from read_catalogue_prelock) to Event objects; rows
    without a magnitude or position, or of other types, are skipped."""
    out = []
    for r in rows:
        if event_types and r.get("type", "") not in event_types:
            continue
        try:
            ev = Event(id=r["id"], mjd=float(r["mjd"]), lat=float(r["latitude"]),
                       lon=float(normalise_lon(float(r["longitude"]))),
                       depth_km=float(r["depth"]) if r.get("depth", "") != "" else 10.0,
                       mag=float(r["mag"]), mag_type=r.get("magType", ""))
        except (KeyError, ValueError):
            continue
        if ev.mjd >= LOCK_MJD:
            raise ValueError("event at or after the lock passed in")
        out.append(ev)
    return out


@dataclass
class StationTable:
    """Station positions and pre-lock coverage (from the station quality table)."""
    names: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    first: np.ndarray   # first day with data before the lock (MJD)
    last: np.ndarray    # last day with data before the lock (MJD)
    ndays: np.ndarray

    def __len__(self):
        return len(self.names)


def read_station_table(path):
    """Read `station_quality.csv` (columns station, lat, lon, pre_first,
    pre_last, pre_days); stations without data before the lock are left out.
    Only the pre-lock columns are used."""
    import csv
    import datetime as dt
    names, lat, lon, first, last, nd = [], [], [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("pre_first"):
                continue
            names.append(r["station"])
            lat.append(float(r["lat"]))
            lon.append(float(r["lon"]))
            first.append(date_to_mjd(dt.date.fromisoformat(r["pre_first"])))
            last.append(date_to_mjd(dt.date.fromisoformat(r["pre_last"])))
            nd.append(int(r["pre_days"]))
    last = np.array(last, int)
    if len(last) and last.max() >= LOCK_MJD:
        raise ValueError("station table lists pre-lock data at or after the lock")
    return StationTable(np.array(names), np.array(lat), normalise_lon(np.array(lon)),
                        np.array(first, int), last, np.array(nd, int))


def read_equipment_steps_prelock(path):
    """Equipment-change entries (code 1) dated before the lock from NGL's
    steps file, {station: sorted array of MJD}. Code-2 entries (earthquake
    candidates) and every entry dated on or after the lock are skipped
    without reading their remaining columns."""
    out = {}
    with open(path, "rb") as f:
        for line in f:
            p = line.split(None, 3)
            if len(p) < 3:
                continue
            try:
                code = int(p[2])
                if code != 1:
                    continue
                mjd = yymmmdd_to_mjd(p[1].decode("ascii"))
            except (ValueError, KeyError, UnicodeDecodeError):
                continue
            if mjd >= LOCK_MJD:
                continue
            out.setdefault(p[0].decode("ascii", "replace"), []).append(mjd)
    return {k: np.array(sorted(v), int) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Source: mechanism and pre-slip patch
# ---------------------------------------------------------------------------

MECHANISM_CLASSES = (("thrust", 25.0, 90.0, 0.5), ("strike-slip", 85.0, 0.0, 0.3),
                     ("normal", 50.0, -90.0, 0.2))


def proxy_mechanism(event_id, seed):
    """Seeded stand-in mechanism (strike, dip, rake, class) for an event, used
    while no catalogue of mechanisms is attached: class drawn with
    probabilities 0.5 thrust (dip 25), 0.3 strike-slip (dip 85), 0.2 normal
    (dip 50); strike uniform. For a small patch the two nodal planes give the
    same far-field motion, so only the class and strike matter."""
    h = hashlib.sha256(("%s|%d" % (event_id, seed)).encode()).digest()
    u1 = int.from_bytes(h[:8], "big") / 2.0 ** 64
    u2 = int.from_bytes(h[8:16], "big") / 2.0 ** 64
    acc = 0.0
    for name, dip, rake, p in MECHANISM_CLASSES:
        acc += p
        if u1 < acc:
            break
    return 360.0 * u2, dip, rake, name


def preslip_patch(ev, mech, m_p, settings):
    """Square uniform-slip patch of moment m_p (N m) centred at the
    hypocentre: side L = (m_p / stress_drop)^(1/3), capped at the side of the
    mainshock's rupture area 10^(M - 4) km^2; centroid moved down if the
    patch would reach above `min_top_depth_m`."""
    strike, dip, rake = mech[:3]
    l_max = math.sqrt(10.0 ** (ev.mag - 4.0) * 1.0e6)
    side = min((m_p / settings.stress_drop_pa) ** (1.0 / 3.0), l_max)
    side = max(side, 100.0)
    depth = max(ev.depth_km * 1e3, 0.5 * side * math.sin(math.radians(dip)) + settings.min_top_depth_m)
    slip = m_p / (RIGIDITY_PA * side * side)
    return RectangularFault(lat=ev.lat, lon=ev.lon, depth=depth, strike=strike, dip=dip,
                            rake=rake, length=side, width=side, slip=slip)


def patch_displacement_mm(ev, mech, phi, lat, lon, settings):
    """Displacement (n, 3) in mm at stations from pre-slip of moment fraction
    phi (moment phi * M0 of the event). The patch geometry is that of the
    reference fraction phi_ref; only the slip scales with phi, so the
    displacement is linear in phi and the template is exact for every level
    (a stated simplification: a patch whose size grows with its moment
    differs only in the near field of the patch)."""
    src = preslip_patch(ev, mech, settings.phi_ref * ev.moment, settings)
    u = src.displacement_at(np.asarray(lat, float), np.asarray(lon, float), max_distance_m=None)
    return 1e3 * u * (phi / settings.phi_ref)


def template_mm(ev, mech, lat, lon, settings):
    """Template g (n, 3): displacement in mm per unit moment fraction, from the
    patch at phi_ref (so phi_hat is in units of the moment fraction)."""
    return patch_displacement_mm(ev, mech, settings.phi_ref, lat, lon, settings) / settings.phi_ref


def time_function(shape, w, settings):
    if shape == "ramp":
        return Ramp(duration=float(w))
    if shape == "exp":
        return ExpAccel(duration=float(w), tau=settings.exp_tau_fraction * w)
    raise ValueError("unknown shape %r" % shape)


# ---------------------------------------------------------------------------
# Window measure of one station
# ---------------------------------------------------------------------------

def _design(mjd):
    t = mjd / 365.25
    w1, w2 = 2 * np.pi * t, 4 * np.pi * t
    return np.column_stack([np.ones_like(t), t, np.cos(w1), np.sin(w1), np.cos(w2), np.sin(w2)])


def window_measure(mjd, pos, t_end, w, ref_span, block, clean_k=5.0, steps=None):
    """Window measure of one station for every column of `pos`.

    mjd: (n,) integer day labels, ascending, of usable days (bad days removed).
    pos: (n, m) positions in mm (m columns: components x variants).
    Reference span [t_end - w - ref_span, t_end - w): offset, rate, annual and
    semi-annual terms fitted by least squares, one pass of rejection of
    residuals beyond clean_k robust sd, refit. Block [t_end - block, t_end):
    the measure is the median over block days of position minus prediction.

    Returns (m,) array, or None if the coverage rules fail (each half of the
    reference span needs at least a quarter of its days, the block at least
    half of its days, at least one day) or an equipment step (array `steps`)
    lies in [t_end - w - ref_span, t_end).
    """
    lo = t_end - w - ref_span
    mid = t_end - w - ref_span // 2
    hi = t_end - w
    b0 = t_end - block
    if steps is not None and len(steps):
        if np.any((steps >= lo) & (steps < t_end)):
            return None
    i_lo, i_mid, i_hi, i_b0, i_end = np.searchsorted(mjd, [lo, mid, hi, b0, t_end])
    quarter = 0.25 * ref_span
    if (i_mid - i_lo) < quarter or (i_hi - i_mid) < quarter:
        return None
    nb = i_end - i_b0
    if nb < max(1, math.ceil(0.5 * block)):
        return None
    x = _design(mjd[i_lo:i_hi].astype(float))
    y = pos[i_lo:i_hi]
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ beta
    s = 1.4826 * np.median(np.abs(res - np.median(res, axis=0)), axis=0)
    keep = np.abs(res) <= clean_k * np.maximum(s, 1e-9)
    if not keep.all():
        # refit per distinct mask (columns whose masks agree share one fit)
        packed = np.packbits(keep, axis=0)
        groups = {}
        for j in range(keep.shape[1]):
            groups.setdefault(packed[:, j].tobytes(), []).append(j)
        for cols in groups.values():
            k = keep[:, cols[0]]
            if k.all():
                continue
            if k.sum() < x.shape[1] + 2:
                return None
            bj, *_ = np.linalg.lstsq(x[k], y[k][:, cols], rcond=None)
            beta[:, cols] = bj
    xb = _design(mjd[i_b0:i_end].astype(float))
    return np.median(pos[i_b0:i_end] - xb @ beta, axis=0)


# ---------------------------------------------------------------------------
# Station loading (through the lock only)
# ---------------------------------------------------------------------------

class StationCache:
    """Loads station series through `load_station_prelock`, keeps the
    usable days (bad-sigma days removed) in mm, at most `max_items` stations."""

    def __init__(self, daily_dir=None, max_items=1500, loader=None):
        self.daily_dir = daily_dir
        self.max_items = max_items
        self.loader = loader or load_station_prelock
        self._d = {}

    def get(self, name):
        if name in self._d:
            v = self._d.pop(name)
            self._d[name] = v
            return v
        try:
            if self.daily_dir is None:
                arr, _ = self.loader(name)
            else:
                arr, _ = self.loader(name, daily_dir=self.daily_dir)
        except FileNotFoundError:
            v = None
        else:
            ok = ~arr["bad_sigma"]
            mjd = arr["mjd"][ok].astype(np.int64)
            if len(mjd) and mjd.max() >= LOCK_MJD:
                raise RuntimeError("locked epochs returned by the loader")
            pos = 1e3 * np.column_stack([arr["east"][ok], arr["north"][ok], arr["up"][ok]])
            v = (mjd, pos)
        self._d[name] = v
        if len(self._d) > self.max_items:
            self._d.pop(next(iter(self._d)))
        return v


# ---------------------------------------------------------------------------
# Station sets and control times
# ---------------------------------------------------------------------------

def covered(table, idx, t_end, span):
    """Boolean: stations idx have pre-lock coverage of [t_end - span, t_end)."""
    return (table.first[idx] <= t_end - span) & (table.last[idx] >= t_end - 1)


def signal_set(ev, mech, table, w, settings):
    """Stations of the event for window w: within r_signal of the epicentre,
    covering the event's span by their first/last dates (station table only,
    no data values), co-located stations (< colocate_km) reduced to the one
    with most days, ranked by nominal template weight, at most n_signal_max.
    Returns (indices, template g (n,3) mm per unit fraction)."""
    span = w + settings.ref_span(w)
    d = great_circle_km(ev.lat, ev.lon, table.lat, table.lon)
    idx = np.flatnonzero(d <= settings.r_signal_km)
    idx = idx[covered(table, idx, ev.day, span)]
    if len(idx) == 0:
        return idx, np.zeros((0, 3))
    # co-location: keep the station with most days in each cluster
    order = idx[np.argsort(-table.ndays[idx], kind="stable")]
    kept = []
    for i in order:
        if kept and np.min(great_circle_km(table.lat[i], table.lon[i], table.lat[kept],
                                           table.lon[kept])) < settings.colocate_km:
            continue
        kept.append(i)
    idx = np.array(kept, int)
    g = template_mm(ev, mech, table.lat[idx], table.lon[idx], settings)
    wgt = np.sum((g / SIGMA_NOMINAL_MM) ** 2, axis=1)
    order = np.argsort(-wgt, kind="stable")[:settings.n_signal_max]
    return idx[order], g[order]


def ring_candidates(ev, table, settings):
    d = great_circle_km(ev.lat, ev.lon, table.lat, table.lon)
    return np.flatnonzero((d >= settings.ring_in_km) & (d <= settings.ring_out_km))


@dataclass
class Screen:
    """Catalogue earthquakes (M >= catalogue_min_mag) around one event.

    Two uses: (1) event level, earthquakes of M >= guard_min_mag within
    r_signal + guard_extra_km of the epicentre ("guard" earthquakes, those
    whose own pre-event motion the signal stations could see) define times
    no control window may touch; (2) station level, any listed earthquake
    within `blocking_radius_km` of a station removes that station from
    windows whose span contains the earthquake or starts within its
    post-seismic period."""
    t: np.ndarray
    mag: np.ndarray
    lat: np.ndarray = None
    lon: np.ndarray = None
    guard: np.ndarray = None   # bool, guard earthquakes

    def __post_init__(self):
        n = len(self.t)
        if self.lat is None:
            self.lat = np.zeros(n)
            self.lon = np.zeros(n)
        if self.guard is None:
            self.guard = np.ones(n, bool)

    @classmethod
    def near(cls, ev, catalogue, settings):
        """catalogue: Events of the stored catalogue before the lock."""
        lat = np.array([e.lat for e in catalogue])
        lon = np.array([e.lon for e in catalogue])
        mag = np.array([e.mag for e in catalogue])
        t = np.array([e.mjd for e in catalogue])
        d = great_circle_km(ev.lat, ev.lon, lat, lon)
        r0 = r0_km(mag, settings.r0_cap_km)
        sel = (mag >= settings.catalogue_min_mag) & (d <= r0 + settings.ring_out_km)
        guard = (mag >= settings.guard_min_mag) & (d <= settings.r_signal_km + settings.guard_extra_km)
        return cls(t=t[sel], mag=mag[sel], lat=lat[sel], lon=lon[sel], guard=guard[sel])

    def station_blocks(self, st_lat, st_lon, settings):
        """Per station, the (start, end) MJD intervals [tj, tj + P(Mj)) of
        listed earthquakes within blocking_radius_km(Mj) of it, as two
        arrays (empty if none)."""
        out = []
        p = postseismic_days(self.mag)
        r0 = blocking_radius_km(self.mag, settings)
        for la, lo in zip(np.atleast_1d(st_lat), np.atleast_1d(st_lon)):
            near = great_circle_km(la, lo, self.lat, self.lon) <= r0
            out.append((self.t[near], self.t[near] + p[near]))
        return out


def span_hits(t_end, span, blocks):
    """True if [t_end - span, t_end) overlaps any interval of `blocks`
    ((starts, ends) arrays)."""
    a, b = blocks
    return bool(np.any((a < t_end) & (b > t_end - span)))


def window_is_clean(t_end, w, screen, settings):
    """Event-level screen for control windows (vectorised over t_end): the
    window [t_end - w, t_end) must not overlap [tj - guard_days, tj + 1) of
    any guard earthquake (M >= guard_min_mag within r_signal +
    guard_extra_km of the epicentre; the event itself is one). So no control
    window ends within `pre_event_guard_days` before such an earthquake or
    contains its day: no real pre-earthquake window enters the controls.
    Co- and post-seismic motion of every listed earthquake is handled per
    station (`Screen.station_blocks`)."""
    t_end = np.atleast_1d(np.asarray(t_end, float))
    ok = np.ones(t_end.shape, bool)
    for tj in screen.t[screen.guard]:
        ok &= ~((t_end > tj - settings.pre_event_guard_days) & (t_end - w < tj + 1.0))
    return ok


def event_is_clean(ev, w, screen, settings):
    """Clean event for window w: no other listed earthquake within
    r0(Mj) + r_signal of the epicentre whose time or post-seismic period
    falls in the event's window [day - W, origin) (a foreshock, a preceding
    nearby event or its afterslip would confound the window). Earthquakes
    within 60 s of the origin are taken as the event itself."""
    d = great_circle_km(ev.lat, ev.lon, screen.lat, screen.lon)
    near = d <= r0_km(screen.mag, settings.r0_cap_km) + settings.r_signal_km
    p = postseismic_days(screen.mag)
    for tj, pj in zip(screen.t[near], p[near]):
        if abs(tj - ev.mjd) < 60.0 / 86400.0:
            continue
        if ev.day - w - pj <= tj < ev.mjd:
            return False
    return True


def control_candidates(ev, w, screen, settings, rng):
    """Candidate control end days for event ev and window w, in random order:
    same season (day of year within +- doy_halfwidth, other years), end day
    <= control_end_max, window clean by `window_is_clean`. The event's own
    year before and post-seismic period are excluded by the same rule
    (the event is in the screen)."""
    span = w + settings.ref_span(w)
    days = []
    for y in range(-40, 41):
        if y == 0:
            continue
        c = int(round(ev.day + 365.25 * y))
        days.append(np.arange(c - settings.doy_halfwidth, c + settings.doy_halfwidth + 1))
    days = np.concatenate(days)
    days = days[(days <= settings.control_end_max) & (days - span >= 48000)]
    days = days[window_is_clean(days, w, screen, settings)]
    return rng.permutation(days)


# ---------------------------------------------------------------------------
# One event: controls, injection, measures, per-event estimates
# ---------------------------------------------------------------------------

def column_labels(settings):
    """Column 0 is the plain data; then one column per (shape, phi level)."""
    labs = [("none", 0.0)]
    for s in settings.shapes:
        for p in settings.phi_levels:
            labs.append((s, float(p)))
    return labs


def event_estimate(r, g, sigma, clip_z):
    """Weighted least-squares amplitude of template g in residuals r.

    r: (n_st, 3, ncol) station measures after common-mode removal (NaN where
    missing); g: (n_st, 3); sigma: (n_st, 3). Normalised residuals are
    clipped at +-clip_z. Returns (ncol,) (NaN if no station is valid)."""
    gs = g / sigma
    z = r / sigma[:, :, None]
    if clip_z is not None:
        z = np.clip(z, -clip_z, clip_z)
    valid = np.isfinite(z)
    num = np.nansum(np.where(valid, gs[:, :, None] * z, 0.0), axis=(0, 1))
    den = np.sum(np.where(valid, gs[:, :, None] ** 2, 0.0), axis=(0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def robust_sd(x, axis=0):
    med = np.nanmedian(x, axis=axis, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(x - med), axis=axis)


def run_event_window(ev, mech, w, table, steps, screen, cache, settings, rng, diag=None):
    """Controls, injection and per-event estimates for one event and window.

    Returns a dict with control end days, phi_hat (n_ctrl, ncol), station
    names, sigma, template, counts; or None if the event has too few
    signal stations or controls. Raises if a control window could touch the
    event's own pre-event year or end after control_end_max. If `diag` is a
    dict, the reasons candidates were rejected are counted in it."""
    diag = {} if diag is None else diag

    def note(key):
        diag[key] = diag.get(key, 0) + 1

    span = w + settings.ref_span(w)
    block = settings.block_len(w)
    sig_idx, g = signal_set(ev, mech, table, w, settings)
    if len(sig_idx) < settings.n_signal_min:
        note("too_few_signal_stations")
        return None
    ring_all = ring_candidates(ev, table, settings)
    labels = column_labels(settings)
    ncol = len(labels)
    # injected displacement per level at signal and ring stations (mm)
    lat_all = np.concatenate([table.lat[sig_idx], table.lat[ring_all]])
    lon_all = np.concatenate([table.lon[sig_idx], table.lon[ring_all]])
    amp = {p: patch_displacement_mm(ev, mech, p, lat_all, lon_all, settings)
           for p in settings.phi_levels}
    tfs = {s: time_function(s, w, settings) for s in settings.shapes}
    nom_w = np.sum((g / SIGMA_NOMINAL_MM) ** 2, axis=1)
    nom_total = nom_w.sum()
    blocks = {}

    def blocked(i, t_c):
        if i not in blocks:
            blocks[i] = screen.station_blocks(table.lat[i], table.lon[i], settings)[0]
        return span_hits(t_c, span, blocks[i])

    def measures(st_idx, pos_rows, t_c):
        """Window measures (len(st_idx), 3, ncol) for stations at rows pos_rows of amp."""
        out = np.full((len(st_idx), 3, ncol), np.nan)
        for k, (i, row) in enumerate(zip(st_idx, pos_rows)):
            if blocked(i, t_c):
                note("station_blocked_by_earthquake")
                continue
            v = cache.get(table.names[i])
            if v is None:
                continue
            mjd, pos = v
            a, e = np.searchsorted(mjd, [t_c - span, t_c])
            if e - a < 10:
                continue
            m, p = mjd[a:e], pos[a:e]
            cols = [p]
            f_cache = {s: tfs[s].daily(m, t_c - w) for s in settings.shapes}
            for s, lev in labels[1:]:
                cols.append(p + f_cache[s][:, None] * amp[lev][row][None, :])
            y = np.concatenate(cols, axis=1)  # (n, 3*ncol), column = variant*3 + comp
            st_steps = steps.get(table.names[i]) if steps is not None else None
            d = window_measure(m, y, t_c, w, span - w, block, settings.clean_k, st_steps)
            if d is None:
                note("station_measure_failed")
                continue
            out[k] = d.reshape(ncol, 3).T
        return out

    cands = control_candidates(ev, w, screen, settings, rng)
    max_try = settings.max_candidates_factor * settings.n_controls
    ctrl, d_sig_all, cm_all, n_ring_used = [], [], [], []
    tried = 0
    for t_c in cands:
        if len(ctrl) >= settings.n_controls or tried >= max_try:
            break
        t_c = int(t_c)
        if t_c > settings.control_end_max:
            raise RuntimeError("control window ends after the allowed date")
        if ev.day - settings.pre_event_guard_days < t_c and t_c - w < ev.mjd + 1.0:
            raise RuntimeError("control window overlaps the event's own pre-event period")
        note("candidates")
        cov = covered(table, sig_idx, t_c, span)
        if nom_w[cov].sum() < settings.min_weight_frac * nom_total:
            note("signal_coverage_dates")
            continue
        ring_ok = np.flatnonzero(covered(table, ring_all, t_c, span))
        if len(ring_ok) < settings.n_ring_min:
            note("ring_coverage_dates")
            continue
        tried += 1
        pick = rng.choice(ring_ok, size=min(settings.n_ring_max, len(ring_ok)), replace=False)
        d_ring = measures(ring_all[pick], len(sig_idx) + pick, t_c)
        n_ring = int(np.sum(np.isfinite(d_ring[:, 0, 0])))
        if n_ring < settings.n_ring_min:
            note("ring_measures")
            continue
        d_sig = measures(sig_idx, np.arange(len(sig_idx)), t_c)
        ok = np.isfinite(d_sig[:, 0, 0])
        if nom_w[ok].sum() < settings.min_weight_frac * nom_total:
            note("signal_measures")
            continue
        note("accepted")
        ctrl.append(t_c)
        d_sig_all.append(d_sig)
        cm_all.append(np.nanmedian(d_ring, axis=0))
        n_ring_used.append(n_ring)
    if len(ctrl) < settings.min_controls:
        note("too_few_controls")
        return None
    d_sig_all = np.array(d_sig_all)          # (n_ctrl, n_st, 3, ncol)
    cm_all = np.array(cm_all)                # (n_ctrl, 3, ncol)
    r = d_sig_all - cm_all[:, None, :, :]
    # per-station noise from the plain column over the controls
    r0 = r[:, :, :, 0]
    n_val = np.sum(np.isfinite(r0), axis=0)                     # (n_st, 3)
    sigma = np.maximum(robust_sd(r0, axis=0), np.asarray(settings.sigma_floor_mm)[None, :])
    usable = n_val >= settings.min_sigma_values
    sigma = np.where(usable, sigma, np.inf)                    # unusable -> zero weight
    phi_hat = np.array([event_estimate(r[c], g, sigma, settings.clip_z) for c in range(len(ctrl))])
    gs2 = np.where(usable, (g / np.where(usable, sigma, 1.0)) ** 2, 0.0)
    return {
        "control_days": np.array(ctrl, int),
        "phi_hat": phi_hat,
        "stations": table.names[sig_idx],
        "template_mm": g,
        "sigma_mm": np.where(usable, sigma, np.nan),
        "n_ring": np.array(n_ring_used, int),
        "n_signal_valid": np.sum(np.isfinite(d_sig_all[:, :, 0, 0]), axis=1),
        "info_total": float(gs2.sum()),
        "max_template_mm": float(np.max(np.linalg.norm(g, axis=1))),
    }


# ---------------------------------------------------------------------------
# Stack, power, detection limit
# ---------------------------------------------------------------------------

def cap_weights(w, s_max):
    """Normalised weights with no share above s_max (excess redistributed
    proportionally over the others). If len(w) * s_max < 1 the cap cannot
    hold and equal shares are returned."""
    w = np.asarray(w, float)
    n = len(w)
    if n == 0:
        return w
    if n * s_max < 1.0:
        return np.full(n, 1.0 / n)
    p = w / w.sum()
    capped = np.zeros(n, bool)
    for _ in range(n):
        over = (p > s_max + 1e-12) & ~capped
        if not over.any():
            break
        capped |= over
        free = ~capped
        rest = 1.0 - s_max * capped.sum()
        p = np.where(capped, s_max, w * rest / w[free].sum())
    return p


def stack_draws(phi_hats, shares, n_draws, rng):
    """Stacks with one random control per event.

    phi_hats: list over events of arrays (n_ctrl_k, ncol); shares: (n_ev,).
    Returns (n_draws, ncol): sum_k share_k * phi_hat_k[random control]."""
    ncol = phi_hats[0].shape[1]
    out = np.zeros((n_draws, ncol))
    for ph, s in zip(phi_hats, shares):
        j = rng.integers(0, ph.shape[0], size=n_draws)
        out += s * ph[j]
    return out


def event_weights(phi_hats):
    """1 / robust variance of each event's null estimates (column 0)."""
    v = np.array([robust_sd(ph[:, 0]) ** 2 for ph in phi_hats])
    return 1.0 / np.maximum(v, 1e-300)


def power_curves(phi_hats, labels, settings, rng, s_max=None):
    """Null threshold and power per injected column.

    Returns dict: thresholds {alpha: q}, power {alpha: (ncol,)},
    null_sd, shares."""
    s_max = settings.s_max if s_max is None else s_max
    shares = cap_weights(event_weights(phi_hats), s_max)
    draws = stack_draws(phi_hats, shares, settings.n_draws, rng)
    out = {"shares": shares, "null_sd": float(np.std(draws[:, 0])),
           "null_mean": float(np.mean(draws[:, 0])), "thresholds": {}, "power": {}}
    for a in settings.alphas:
        q = float(np.quantile(draws[:, 0], 1.0 - a))
        out["thresholds"][a] = q
        out["power"][a] = np.mean(draws > q, axis=0)
    resp = np.mean(draws[:, 1:] - draws[:, :1], axis=0)
    levels = np.array([lab[1] for lab in labels[1:]])
    out["response"] = resp / levels   # mean stack response per unit phi, per injected column
    return out


def detection_limit(levels, power, target):
    """Smallest phi at which power reaches `target`, interpolated linearly in
    log10(phi) between the ladder levels; NaN if never reached, the first
    level if already reached there (a bound: '<= first level')."""
    levels = np.asarray(levels, float)
    power = np.asarray(power, float)
    order = np.argsort(levels)
    levels, power = levels[order], power[order]
    above = np.flatnonzero(power >= target)
    if len(above) == 0:
        return float("nan")
    j = above[0]
    if j == 0:
        return float(levels[0])
    x0, x1 = np.log10(levels[j - 1]), np.log10(levels[j])
    p0, p1 = power[j - 1], power[j]
    if p1 == p0:
        return float(levels[j])
    return float(10.0 ** (x0 + (target - p0) / (p1 - p0) * (x1 - x0)))
