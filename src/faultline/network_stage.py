"""Network stage of the Line A detector (docs/lineA_design.md, section 2).

The per-station stage delivers, for every lag, the remainder R (mm) and the
scaled value z of every station on a time grid common to all stations. This
module combines stations:

    2.1  stations closer than 2 km form one site (median of its stations);
    2.2  ring common mode: median of R over the sites in a ring around a site;
         pass A uses the station-stage z, pass B uses R minus the ring median,
         scaled again with the rule of design 1.6;
    2.3  local and regional neighbourhoods of fixed maximum size;
    2.4  the coherence statistics C1 (coherent mean) and C2 (energy), each
         with the leave-one-out rule;
    2.5  detections linked to events, and the number of events as a function
         of the threshold.

Readings chosen where the design leaves room (all are parameters or are easy
to change in one place)
---------------------------------------------------------------------------
* Distances are great-circle distances on a sphere of radius 6371 km. They
  are computed from unit vectors, so the date line and the poles need no
  special case.
* Sites are the connected components of the graph "closer than 2 km"
  (single linkage, strictly closer). A chain of stations, each closer than
  2 km to the next, is one site however long the chain is; there is no cap
  on the extent of a site. A site's position is the normalised mean of its
  stations' unit vectors.
* A site's value is the median of the valid values of its stations (mean of
  the two middle ones for an even number). In pass A, stations flagged
  `descriptive` for a lag and component are left out of the site's z. The
  median of several stations has a smaller spread than one station, so the z
  of a multi-station site has a robust spread below 1 in pass A; it is not
  rescaled.
* R (mm) does not depend on the scale, so every valid R enters the site's R
  and the ring median, also from stations flagged descriptive. Pass B applies
  the descriptive rule itself to the site's ring-corrected series (fewer than
  10 lags of valid values: z is NaN, the site does not count).
* The ring-corrected series of pass B is centred on its median over the
  record before it is scaled, as R is in the per-station stage; the stored
  series in mm is not centred.
* The ring median is stored where the site itself has a valid value.
* Neighbourhoods are fixed in time: the site and its nearest sites by
  position, whether or not they have data at a given time. In a network that
  grows, the fixed nearest sites of a site can all be without data in early
  years while other sites within the radius have data; the neighbourhood is
  then not evaluated there (fewer than three valid sites). This loses
  coverage; it cannot create a detection.
* A site is valid for the horizontal statistics when z_E and z_N are both
  valid, for the vertical ones when z_U is valid.
* C2 "standardised by n" is read as centred and scaled with the mean and the
  variance that independent unit Gaussian values would give:
      P_H = (sum(z_E^2 + z_N^2) - 2 n) / sqrt(4 n),
      P_U = (sum(z_U^2) - n) / sqrt(2 n).
  With one site left out, n - 1 replaces n in the sum and in both constants.
* Detection value: the smaller of the whole-neighbourhood statistic and the
  smallest of the n values with one valid site left out, for C1 and C2
  alike. The leave-one-out minimum alone is not enough: for C1 it can be
  larger than the whole-neighbourhood value when sites have opposite signs
  (z = 8, 8, -8, -8 gives 0 for the whole neighbourhood and 21.3 with one
  site left out; the detection value is 0). The whole-neighbourhood value is
  stored next to the detection value.
* A "statistic" for thresholds and linking is the pair (neighbourhood kind,
  statistic), for example `local_C1H`. Detections are linked only within one
  such stream and one pass.
* "Neighbourhoods share a site" uses the fixed member lists.
* A detection exceeds a threshold when its value is strictly larger.

Memory: all functions that touch a whole field work on chunks of grid times.
"""
import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0
LAG_LADDER = (3, 7, 14, 30, 60, 120, 240, 480, 960)
COMPONENTS = ("E", "N", "U")
GROUPS = {"H": ("E", "N"), "U": ("U",)}      # component groups of the ring settings

SITE_RADIUS_KM = 2.0
RING_DEFAULT = {"inner_km": 400.0, "outer_km": 1500.0, "min_sites": 8, "enabled": True}
NEIGHBOURHOODS = {"local": (75.0, 8), "regional": (300.0, 12)}   # radius km, size incl. the site
MIN_VALID_SITES = 3
STATISTICS = ("C1H", "C1U", "C2H", "C2U")
Z_CLIP = 8.0

# Threshold ladders (lowest value = floor below which detections are not stored).
DEFAULT_THRESHOLDS = {
    "C1H": np.round(np.geomspace(12.0, 768.0, 25), 2),
    "C1U": np.round(np.geomspace(9.0, 576.0, 25), 2),
    "C2H": np.round(np.geomspace(4.0, 256.0, 25), 2),
    "C2U": np.round(np.geomspace(4.0, 256.0, 25), 2),
}


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def unit_vectors(lat, lon):
    """Unit vectors (n, 3) of points given by latitude and longitude in degrees."""
    lat = np.radians(np.asarray(lat, dtype=np.float64))
    lon = np.radians(np.asarray(lon, dtype=np.float64))
    cl = np.cos(lat)
    return np.column_stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)])


def chord_of_km(distance_km):
    """Chord length on the unit sphere of a great-circle distance in km."""
    return 2.0 * np.sin(np.asarray(distance_km, dtype=np.float64) / (2.0 * EARTH_RADIUS_KM))


def km_of_chord(chord):
    """Great-circle distance in km of a chord length on the unit sphere."""
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(np.asarray(chord, dtype=np.float64) / 2.0, 0.0, 1.0))


def great_circle_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between points in degrees (haversine formula)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def nanmedian_axis(a, axis=-1):
    """Median along `axis` ignoring NaN, without warnings; NaN where nothing is valid.

    For an even number of valid values the mean of the two middle ones.
    Returns (median, count of valid values).
    """
    a = np.sort(np.asarray(a), axis=axis)                 # NaN are sorted to the end
    w = a.shape[axis]
    count = w - np.isnan(a).sum(axis=axis)
    if w == 0:
        return np.full(count.shape, np.nan, dtype=a.dtype), count
    lo = np.expand_dims(np.clip((count - 1) // 2, 0, w - 1), axis)
    hi = np.expand_dims(np.clip(count // 2, 0, w - 1), axis)
    med = 0.5 * (np.take_along_axis(a, lo, axis=axis) + np.take_along_axis(a, hi, axis=axis))
    return np.squeeze(med, axis=axis), count


# ---------------------------------------------------------------------------
# 2.1 sites
# ---------------------------------------------------------------------------

class Sites:
    """Stations grouped into sites (design 2.1).

    Attributes
    ----------
    site_of_station : int32 (n_stations,), site index of every station; sites
        are numbered in the order of their first station
    n_sites : int
    n_stations : int32 (n_sites,), number of stations of every site
    xyz : float64 (n_sites, 3) unit vectors; lat, lon : degrees
    """

    def __init__(self, lat, lon, radius_km=SITE_RADIUS_KM):
        xyz = unit_vectors(lat, lon)
        n = len(xyz)
        if n > 1:
            r = float(chord_of_km(radius_km))
            pairs = cKDTree(xyz).query_pairs(r, output_type="ndarray")
            if len(pairs):
                d = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
                pairs = pairs[d < r]                       # "closer than": strict
        else:
            pairs = np.zeros((0, 2), dtype=np.int64)
        graph = sparse.coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                                  shape=(n, n))
        n_sites, lab = csgraph.connected_components(graph, directed=False)
        _, first = np.unique(lab, return_index=True)
        rank = np.empty(n_sites, dtype=np.int64)
        rank[np.argsort(first)] = np.arange(n_sites)
        self.site_of_station = rank[lab].astype(np.int32)
        self.n_sites = int(n_sites)
        self.n_stations = np.bincount(self.site_of_station, minlength=n_sites).astype(np.int32)
        centre = np.zeros((n_sites, 3))
        np.add.at(centre, self.site_of_station, xyz)
        centre /= np.linalg.norm(centre, axis=1, keepdims=True)
        self.xyz = centre
        self.lat = np.degrees(np.arcsin(np.clip(centre[:, 2], -1.0, 1.0)))
        self.lon = np.degrees(np.arctan2(centre[:, 1], centre[:, 0]))
        order = np.argsort(self.site_of_station, kind="stable")
        starts = np.cumsum(self.n_stations) - self.n_stations
        single = np.flatnonzero(self.n_stations == 1)
        self._single_sites = single
        self._single_stations = order[starts[single]]
        self._groups = []
        for size in np.unique(self.n_stations[self.n_stations > 1]):
            s = np.flatnonzero(self.n_stations == size)
            self._groups.append((s, order[starts[s][:, None] + np.arange(size)[None, :]]))

    def stations_of(self, site):
        """Station rows of one site."""
        return np.flatnonzero(self.site_of_station == site)

    def reduce(self, values):
        """Site values (n_sites, T) from station values (n_stations, T): median of the valid ones."""
        values = np.asarray(values)
        out = np.full((self.n_sites,) + values.shape[1:], np.nan, dtype=np.float32)
        out[self._single_sites] = values[self._single_stations]
        for s, idx in self._groups:
            med, _ = nanmedian_axis(values[idx], axis=1)
            out[s] = med
        return out


# ---------------------------------------------------------------------------
# 2.3 neighbourhoods
# ---------------------------------------------------------------------------

def neighbourhood_members(xyz, radius_km, size):
    """Member lists of the neighbourhoods (design 2.3).

    Returns int32 (n_sites, size): column 0 is the site itself, then its up to
    size - 1 nearest sites within `radius_km` in order of distance; -1 where
    there is no further site.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    members = np.full((n, size), -1, dtype=np.int32)
    members[:, 0] = np.arange(n)
    if n < 2 or size < 2:
        return members
    k = min(size + 1, n)
    d, idx = cKDTree(xyz).query(xyz, k=k, distance_upper_bound=float(chord_of_km(radius_km)))
    idx = np.where(np.isfinite(d), idx, -1)
    idx[idx == np.arange(n)[:, None]] = -1                 # the site itself
    order = np.argsort(idx < 0, axis=1, kind="stable")     # keeps the order of distance
    others = np.take_along_axis(idx, order, axis=1)[:, :size - 1]
    members[:, 1:1 + others.shape[1]] = others
    return members


class Neighbourhood:
    """One kind of neighbourhood (local or regional) with its fixed member lists."""

    def __init__(self, name, members):
        self.name = name
        self.members = np.asarray(members, dtype=np.int32)
        n, k = self.members.shape
        valid = self.members >= 0
        self.size = valid.sum(axis=1)
        use = valid & (self.size >= MIN_VALID_SITES)[:, None]
        rows = np.broadcast_to(np.arange(n)[:, None], (n, k))[use]
        self.matrix = sparse.csr_matrix(
            (np.ones(rows.size, dtype=np.float32), (rows, self.members[use])), shape=(n, n))


def build_neighbourhoods(xyz, kinds=None):
    """Dict name -> Neighbourhood for the kinds of design 2.3."""
    kinds = NEIGHBOURHOODS if kinds is None else kinds
    return {name: Neighbourhood(name, neighbourhood_members(xyz, radius, size))
            for name, (radius, size) in kinds.items()}


# ---------------------------------------------------------------------------
# 2.2 ring common mode
# ---------------------------------------------------------------------------

def ring_settings(config, lag, group):
    """Ring settings for one lag and component group ("H" or "U").

    `config` is None or a dict {"default": {...}, "lags": {"<lag>": {"H": {...},
    "U": {...}}}} whose inner dicts may set `inner_km`, `outer_km`,
    `min_sites` and `enabled`. Missing entries fall back to RING_DEFAULT.
    """
    if group not in GROUPS:
        raise ValueError("unknown component group %r" % (group,))
    out = dict(RING_DEFAULT)
    if config:
        unknown = set(config) - {"default", "lags"}
        if unknown:
            raise ValueError("unknown ring configuration keys: %s" % sorted(unknown))
        layers = [config.get("default", {}), config.get("lags", {}).get(str(int(lag)), {}).get(group, {})]
        for layer in layers:
            bad = set(layer) - set(RING_DEFAULT)
            if bad:
                raise ValueError("unknown ring settings: %s" % sorted(bad))
            out.update(layer)
    out["inner_km"] = float(out["inner_km"])
    out["outer_km"] = float(out["outer_km"])
    out["min_sites"] = int(out["min_sites"])
    out["enabled"] = bool(out["enabled"])
    if not 0.0 <= out["inner_km"] < out["outer_km"] or out["min_sites"] < 1:
        raise ValueError("invalid ring settings %r" % (out,))
    return out


def ring_lists(xyz, inner_km=RING_DEFAULT["inner_km"], outer_km=RING_DEFAULT["outer_km"], block=256):
    """Sites in the ring inner_km <= distance <= outer_km around every site.

    Returns (indptr int64 (n + 1,), indices int32): the ring of site i is
    indices[indptr[i]:indptr[i + 1]], in increasing order. The site itself is
    never a member.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    r_in, r_out = float(chord_of_km(inner_km)), float(chord_of_km(outer_km))
    tree = cKDTree(xyz)
    counts = np.zeros(n, dtype=np.int64)
    parts = []
    for b in range(0, n, block):
        lists = tree.query_ball_point(xyz[b:b + block], r_out)
        lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
        idx = np.fromiter(itertools.chain.from_iterable(lists), dtype=np.int64, count=int(lens.sum()))
        src = np.repeat(np.arange(b, b + len(lists)), lens)
        d = np.linalg.norm(xyz[src] - xyz[idx], axis=1)
        keep = (d >= r_in) & (idx != src)
        src, idx = src[keep], idx[keep]
        order = np.lexsort((idx, src))
        counts[b:b + len(lists)] = np.bincount(src - b, minlength=len(lists))
        parts.append(idx[order].astype(np.int32))
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    indices = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)
    return indptr, indices


def in_box(lat, lon, box):
    """Bool mask of the points inside a latitude-longitude box.

    box : (lat_min, lat_max, lon_min, lon_max) in degrees, edges included;
        longitudes are taken in [-180, 180), and a box with lon_min > lon_max
        crosses the date line.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = (np.asarray(lon, dtype=np.float64) + 180.0) % 360.0 - 180.0
    lat0, lat1, lon0, lon1 = (float(x) for x in box)
    lon0, lon1 = ((lon0 + 180.0) % 360.0 - 180.0, (lon1 + 180.0) % 360.0 - 180.0)
    if not lat0 <= lat1:
        raise ValueError("box: lat_min must not exceed lat_max")
    ok_lon = (lon >= lon0) & (lon <= lon1) if lon0 <= lon1 else (lon >= lon0) | (lon <= lon1)
    return (lat >= lat0) & (lat <= lat1) & ok_lon


def centre_members(members, centres):
    """Member lists with every row that is not a centre emptied (-1).

    A neighbourhood with an emptied row has no valid site and is never
    evaluated, so the detections of a field are then exactly those of the
    centres (each detection depends only on its own row of members).
    """
    m = np.array(members, dtype=np.int32, copy=True)
    m[~np.asarray(centres, dtype=bool)] = -1
    return m


def zone_of_centres(members, centres):
    """Bool mask of the sites that are members of a centre's neighbourhood
    (any kind); the centres themselves are members of their own.

    members : dict name -> member array (n_sites, size), -1 = none
    """
    centres = np.asarray(centres, dtype=bool)
    zone = centres.copy()
    for m in members.values():
        used = np.asarray(m)[centres]
        zone[used[used >= 0]] = True
    return zone


def ring_median(values, rings, min_sites=RING_DEFAULT["min_sites"], threads=1, width=64, rows=None):
    """Median of `values` over the ring of every site, column by column.

    values : float (n_sites, T), NaN where invalid. Columns are independent.
        For each site only the columns from its first to its last valid
        value are worked on, so one component per call is fastest.
    rings : (indptr, indices) from `ring_lists`
    threads : number of threads (the result does not depend on it)
    width : number of columns worked on together
    rows : None (every site) or a bool mask (n_sites,) of the sites whose
        ring median is wanted; the other rows are NaN. The ring members are
        all sites whatever `rows` says, so a wanted row is the same as
        without `rows`.
    Returns float32 (n_sites, T): the exact median of the valid ring values;
    NaN where fewer than `min_sites` ring sites are valid in that column or
    where the site's own value is invalid.

    Cost: one sort of the ring's values per site and column, about 10 ns per
    ring member, site and column on one core; this is the slowest step of
    the stage when rings hold a thousand sites or more.
    """
    values = np.asarray(values, dtype=np.float32)
    n, n_col = values.shape
    if rows is not None:
        rows = np.asarray(rows, dtype=bool)
        if rows.shape != (n,):
            raise ValueError("rows must be a bool mask with one entry per site")
    out = np.full((n, n_col), np.nan, dtype=np.float32)
    for c0 in range(0, n_col, max(int(width), 1)):
        c1 = min(c0 + max(int(width), 1), n_col)
        _ring_median_block(values[:, c0:c1], rings, int(min_sites), int(threads), out[:, c0:c1], rows)
    return out


def _ring_median_block(values, rings, min_sites, threads, out, rows=None):
    n, n_col = values.shape
    finite = np.isfinite(values)
    sub = np.flatnonzero(finite.any(axis=1))
    if sub.size < min_sites or n_col == 0:
        return
    todo = sub if rows is None else sub[rows[sub]]           # the ring members stay all of `sub`
    pos = np.full(n, -1, dtype=np.int64)
    pos[sub] = np.arange(sub.size)
    xt = np.ascontiguousarray(values[sub].T)               # (T, sites with data in this block)
    first = np.argmax(finite, axis=1)                      # columns that hold the site's own values
    stop = n_col - np.argmax(finite[:, ::-1], axis=1)
    indptr, indices = rings

    def work(block):
        for i in block:
            idx = pos[indices[indptr[i]:indptr[i + 1]]]
            idx = idx[idx >= 0]
            m = idx.size
            if m < min_sites:
                continue
            a, b = first[i], stop[i]
            v = xt[a:b, idx]
            v.sort(axis=1)                                 # NaN last
            if np.isnan(v[:, -1]).any():
                nv = m - np.isnan(v).sum(axis=1)
            else:
                nv = np.full(b - a, m, dtype=np.int64)
            cols = np.arange(b - a)
            med = 0.5 * (v[cols, np.maximum((nv - 1) // 2, 0)] + v[cols, nv // 2])
            med[nv < min_sites] = np.nan
            out[i, a:b] = med

    if threads > 1 and todo.size >= 8 * threads:
        with ThreadPoolExecutor(threads) as pool:          # sorting releases the interpreter lock
            list(pool.map(work, np.array_split(todo, 8 * threads)))
    else:
        work(todo)
    out[~finite] = np.nan


def scale_sites(grid, residual, lag):
    """Scale ring-corrected site series with the rule of design 1.6.

    Uses `faultline.station_stage.yearly_scale`, the function the per-station
    stage uses, so that both passes are scaled by the same rule. A component
    with fewer than 10 lags of valid values is flagged descriptive and gets
    z = NaN (it does not count towards detections). Every component is
    centred on its median over the record before it is scaled.

    grid : int (n_times,) grid times (MJD)
    residual : sequence of three float arrays (n_rows, n_times), E, N, U in mm
    Returns (z float32 (3, n_rows, n_times), descriptive bool (n_rows, 3)).
    """
    from . import station_stage as stage

    grid = np.asarray(grid, dtype=np.int64)
    n_rows, n_times = residual[0].shape
    z = np.full((3, n_rows, n_times), np.nan, dtype=np.float32)
    descriptive = np.ones((n_rows, 3), dtype=bool)
    if n_times == 0:
        return z, descriptive
    gy = stage.mjd_to_year(grid)
    for i in range(n_rows):
        r = np.column_stack([np.asarray(residual[c][i], dtype=np.float64) for c in range(3)])
        if not np.isfinite(r).any():
            continue
        r, _ = stage.centre(r)
        years, s_year, _, desc, _ = stage.yearly_scale(grid, r, lag)
        descriptive[i] = desc
        with np.errstate(invalid="ignore", divide="ignore"):
            zi = np.clip(r / s_year[gy - years[0]], -stage.Z_CLIP, stage.Z_CLIP)
        zi[:, desc] = np.nan                               # the descriptive rule of pass B
        z[:, i, :] = zi.T
    return z, descriptive


def pair_correlation_by_distance(fields, xyz, bins_km, max_pairs_per_bin=2000,
                                 min_common=100, seed=0, batch=256):
    """Correlation of R between pairs of sites as a function of their distance.

    fields : one array (n_sites, n_times) or a sequence of such arrays (for
        example R_E and R_N), NaN where invalid; may be memory maps. With
        several arrays a pair's value is the mean of its correlations in the
        arrays that have enough common times.
    xyz : unit vectors of the sites (n_sites, 3)
    bins_km : increasing bin edges in km; bin b holds edges[b] <= d < edges[b+1]
    max_pairs_per_bin : when a bin holds more pairs, this many are drawn at
        random without replacement, every pair with the same probability
    min_common : a pair is used only with at least this many times at which
        both sites are valid (and a non-zero variance at both)
    seed : seed of the random draw (the result is reproducible)

    The correlation is the ordinary (Pearson) correlation over the common
    valid times.

    Returns a dict of arrays over the bins: `edges_km`, `n_pairs_total`
    (all pairs in the bin), `n_pairs_sampled`, `n_pairs` (sampled pairs with
    enough common times; the statistics refer to these), `median`, `q25`,
    `q75` (NaN for empty bins).
    """
    if isinstance(fields, np.ndarray):
        fields = [fields]
    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    edges = np.asarray(bins_km, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or not (np.diff(edges) > 0).all():
        raise ValueError("bins_km must be increasing bin edges")
    n_bins = len(edges) - 1
    c_edges = chord_of_km(edges)
    rng = np.random.default_rng(seed)
    block = 256

    def binned(b0):
        """Pairs (i < j) with i in the block starting at b0: i, j, bin index."""
        blk = xyz[b0:b0 + block]
        chord = np.sqrt(np.maximum(2.0 - 2.0 * (blk @ xyz.T), 0.0))
        which = np.searchsorted(c_edges, chord, side="right") - 1
        which[which >= n_bins] = -1
        ii, jj = np.nonzero(which >= 0)
        up = jj > ii + b0
        return ii[up] + b0, jj[up], which[ii[up], jj[up]]

    total = np.zeros(n_bins, dtype=np.int64)
    for b0 in range(0, n, block):
        total += np.bincount(binned(b0)[2], minlength=n_bins)
    # draw: a uniform random number per pair, keep the max_pairs smallest per bin
    best = [(np.zeros(0), np.zeros(0, np.int64), np.zeros(0, np.int64)) for _ in range(n_bins)]
    for b0 in range(0, n, block):
        i, j, b = binned(b0)
        u = rng.random(len(i))
        for q in np.unique(b):
            sel = b == q
            if total[q] > max_pairs_per_bin:
                sel &= u < min(1.0, 4.0 * max_pairs_per_bin / total[q] + 1e-3)
            uu = np.concatenate([best[q][0], u[sel]])
            ii = np.concatenate([best[q][1], i[sel]])
            jj = np.concatenate([best[q][2], j[sel]])
            if len(uu) > max_pairs_per_bin:
                keep = np.argpartition(uu, max_pairs_per_bin - 1)[:max_pairs_per_bin]
                uu, ii, jj = uu[keep], ii[keep], jj[keep]
            best[q] = (uu, ii, jj)

    out = {"edges_km": edges, "n_pairs_total": total,
           "n_pairs_sampled": np.array([len(x[0]) for x in best], dtype=np.int64),
           "n_pairs": np.zeros(n_bins, dtype=np.int64)}
    for name in ("median", "q25", "q75"):
        out[name] = np.full(n_bins, np.nan)
    for q in range(n_bins):
        order = np.lexsort((best[q][2], best[q][1]))
        pi, pj = best[q][1][order], best[q][2][order]
        acc = np.zeros(len(pi))
        cnt = np.zeros(len(pi), dtype=np.int64)
        for f in fields:
            for s in range(0, len(pi), batch):
                a = np.asarray(f[pi[s:s + batch]], dtype=np.float64)
                b = np.asarray(f[pj[s:s + batch]], dtype=np.float64)
                ok = np.isfinite(a) & np.isfinite(b)
                m = ok.sum(axis=1)
                a = np.where(ok, a, 0.0)
                b = np.where(ok, b, 0.0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ma, mb = a.sum(axis=1) / m, b.sum(axis=1) / m
                    a = np.where(ok, a - ma[:, None], 0.0)
                    b = np.where(ok, b - mb[:, None], 0.0)
                    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
                    r = (a * b).sum(axis=1) / den
                good = (m >= min_common) & (den > 0) & np.isfinite(r)
                acc[s:s + batch] += np.where(good, r, 0.0)
                cnt[s:s + batch] += good
        r = acc[cnt > 0] / cnt[cnt > 0]
        out["n_pairs"][q] = len(r)
        if len(r):
            out["q25"][q], out["median"][q], out["q75"][q] = np.percentile(r, [25, 50, 75])
    return out


# ---------------------------------------------------------------------------
# 2.4 coherence statistics
# ---------------------------------------------------------------------------

def _c1(valid, comps):
    """C1 for rows of neighbourhoods. valid (m, K) bool; comps: list of (m, K)
    float64 arrays, zero where invalid. Returns (leave-one-out minimum, whole
    value, n). All n leave-one-out values are computed."""
    n = valid.sum(axis=1).astype(np.float64)
    sums = [v.sum(axis=1) for v in comps]
    with np.errstate(invalid="ignore", divide="ignore"):
        full = sum(s * s for s in sums) / n
        q = sum((s[:, None] - v) ** 2 for s, v in zip(sums, comps)) / (n - 1.0)[:, None]
    q[~valid] = np.inf
    loo = q.min(axis=1) if q.shape[1] else np.full(len(n), np.inf)
    bad = n < MIN_VALID_SITES
    loo[bad] = np.nan
    full[bad] = np.nan
    return loo, full, n


def _c2(valid, energy, dof):
    """C2 for rows of neighbourhoods. energy (m, K) float64, zero where invalid;
    dof = 2 (horizontal) or 1 (vertical). Returns (leave-one-out minimum,
    whole value, n). Leaving out the site with the largest energy gives the
    smallest of the n leave-one-out values (same n - 1 for all of them)."""
    n = valid.sum(axis=1).astype(np.float64)
    tot = energy.sum(axis=1)
    largest = np.where(valid, energy, -np.inf).max(axis=1) if energy.shape[1] else np.zeros(len(n))
    with np.errstate(invalid="ignore", divide="ignore"):
        full = (tot - dof * n) / np.sqrt(2.0 * dof * n)
        loo = (tot - largest - dof * (n - 1.0)) / np.sqrt(2.0 * dof * (n - 1.0))
    bad = n < MIN_VALID_SITES
    loo[bad] = np.nan
    full[bad] = np.nan
    return loo, full, n


def coherence_dense(E, N, U, members):
    """C1 and C2 for every neighbourhood and time (design 2.4), computed in full.

    E, N, U : float (n_sites, T) z values, NaN where invalid
    members : int (n_sites, K) member lists, -1 where empty
    Returns a dict of float64 (n_sites, T) arrays: `C1H`, `C1U`, `C2H`, `C2U`
    (the values used for detection: the smaller of the whole-neighbourhood
    value and the leave-one-out minimum), the same names with `_full` (whole
    neighbourhood) and `_loo` (leave-one-out minimum), `nH`, `nU` (valid
    sites), and `SE`, `SN`, `SU` (the coherent means S_c). NaN where fewer
    than 3 sites are valid. Meant for small fields and for checking
    `detect_chunk`.
    """
    E, N, U = (np.asarray(a, dtype=np.float64) for a in (E, N, U))
    n_sites, n_t = E.shape
    members = np.asarray(members)
    k = members.shape[1]
    mv = members >= 0
    memc = np.where(mv, members, 0)

    def gather(a):
        return a[memc].transpose(0, 2, 1).reshape(n_sites * n_t, k)

    mvt = np.repeat(mv, n_t, axis=0)
    out = {}
    ge, gn, gu = gather(E), gather(N), gather(U)
    vh = mvt & np.isfinite(ge) & np.isfinite(gn)
    vu = mvt & np.isfinite(gu)
    ge, gn, gu = np.where(vh, ge, 0.0), np.where(vh, gn, 0.0), np.where(vu, gu, 0.0)
    out["C1H_loo"], out["C1H_full"], out["nH"] = _c1(vh, [ge, gn])
    out["C2H_loo"], out["C2H_full"], _ = _c2(vh, ge * ge + gn * gn, 2)
    out["C1U_loo"], out["C1U_full"], out["nU"] = _c1(vu, [gu])
    out["C2U_loo"], out["C2U_full"], _ = _c2(vu, gu * gu, 1)
    for stat in STATISTICS:
        out[stat] = np.minimum(out[stat + "_loo"], out[stat + "_full"])
    with np.errstate(invalid="ignore", divide="ignore"):
        out["SE"] = np.where(out["nH"] >= MIN_VALID_SITES, ge.sum(axis=1) / np.sqrt(out["nH"]), np.nan)
        out["SN"] = np.where(out["nH"] >= MIN_VALID_SITES, gn.sum(axis=1) / np.sqrt(out["nH"]), np.nan)
        out["SU"] = np.where(out["nU"] >= MIN_VALID_SITES, gu.sum(axis=1) / np.sqrt(out["nU"]), np.nan)
    return {name: a.reshape(n_sites, n_t) for name, a in out.items()}


def prepare_chunk(E, N, U):
    """Validity masks and zero-filled values of one chunk of grid times."""
    E, N, U = (np.asarray(a, dtype=np.float32) for a in (E, N, U))
    vh = np.isfinite(E) & np.isfinite(N)
    vu = np.isfinite(U)
    e0 = np.where(vh, E, np.float32(0))
    n0 = np.where(vh, N, np.float32(0))
    u0 = np.where(vu, U, np.float32(0))
    return {"vH": vh, "vU": vu, "e0": e0, "n0": n0, "u0": u0,
            "fH": vh.astype(np.float32), "fU": vu.astype(np.float32),
            "enH": e0 * e0 + n0 * n0, "enU": u0 * u0}


def _gather(nb, rows, cols, valid_field, value_fields):
    mem = nb.members[rows]
    mv = mem >= 0
    memc = np.where(mv, mem, 0)
    cc = cols[:, None]
    valid = mv & valid_field[memc, cc]
    return valid, [np.where(valid, f[memc, cc], 0.0).astype(np.float64) for f in value_fields]


def detect_chunk(nb, prep, floors, batch=200000):
    """Detections of one neighbourhood kind in one chunk of grid times.

    nb : Neighbourhood; prep : output of `prepare_chunk`
    floors : dict statistic -> floor; only detection values above the
        floor are returned (None or missing: statistic skipped)
    Returns dict statistic -> (site int32, column int32, value float32,
    full float32, n uint8), sorted by column, then site; `value` is the
    detection value (the smaller of the whole-neighbourhood value `full` and
    the leave-one-out minimum).

    Method: sums over each neighbourhood (n, the sums of z, the energy) are
    formed for all neighbourhoods with one sparse matrix product each. The
    whole-neighbourhood value and the mean of the n leave-one-out values are
    functions of these sums, and the mean is never smaller than the minimum,
    so cells where either of them is below the floor cannot be detections.
    For the remaining cells all n leave-one-out values are computed exactly.
    The result is identical to thresholding `coherence_dense`.
    """
    A = nb.matrix
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for grp, dof in (("H", 2), ("U", 1)):
            want = [s for s in ("C1" + grp, "C2" + grp) if floors.get(s) is not None]
            if not want:
                continue
            n = A @ prep["f" + grp]
            ok = n >= MIN_VALID_SITES
            en = A @ prep["en" + grp]
            for stat in want:
                floor = float(floors[stat])
                slack = 1e-3 * (1.0 + abs(floor))
                if stat.startswith("C1"):
                    if grp == "H":
                        s2 = (A @ prep["e0"]) ** 2 + (A @ prep["n0"]) ** 2
                    else:
                        s2 = (A @ prep["u0"]) ** 2
                    # mean of the n leave-one-out values, exactly; a larger bound would only
                    # cost time, a smaller one would lose detections
                    bound = np.minimum((s2 * (n - 2.0) + en) / (n * (n - 1.0)), s2 / n)
                else:
                    bound = np.minimum((en * (n - 1.0) / n - dof * (n - 1.0)) / np.sqrt(2.0 * dof * (n - 1.0)),
                                       (en - dof * n) / np.sqrt(2.0 * dof * n))
                rows, cols = np.nonzero(ok & (bound > floor - slack))
                res = [[], [], [], [], []]
                for b in range(0, len(rows), batch):
                    r, c = rows[b:b + batch], cols[b:b + batch]
                    if grp == "H":
                        valid, (ge, gn) = _gather(nb, r, c, prep["vH"], [prep["e0"], prep["n0"]])
                        if stat == "C1H":
                            loo, full, nn = _c1(valid, [ge, gn])
                        else:
                            loo, full, nn = _c2(valid, ge * ge + gn * gn, 2)
                    else:
                        valid, (gu,) = _gather(nb, r, c, prep["vU"], [prep["u0"]])
                        if stat == "C1U":
                            loo, full, nn = _c1(valid, [gu])
                        else:
                            loo, full, nn = _c2(valid, gu * gu, 1)
                    value = np.minimum(loo, full)
                    keep = value > floor                      # NaN compares False
                    for lst, a in zip(res, (r[keep], c[keep], value[keep], full[keep], nn[keep])):
                        lst.append(a)
                cat = [np.concatenate(x) if x else np.zeros(0) for x in res]
                order = np.lexsort((cat[0], cat[1]))
                out[stat] = (cat[0][order].astype(np.int32), cat[1][order].astype(np.int32),
                             cat[2][order].astype(np.float32), cat[3][order].astype(np.float32),
                             cat[4][order].astype(np.uint8))
    return out


class ArrayField:
    """Three component arrays (n_sites, n_times), in memory or memory-mapped."""

    def __init__(self, E, N, U):
        if not (E.shape == N.shape == U.shape) or E.ndim != 2:
            raise ValueError("component arrays must share one two-dimensional shape")
        self.arrays = (E, N, U)
        self.n_sites, self.n_times = E.shape

    def get(self, t0, t1):
        """Components E, N, U for grid times t0 <= index < t1, as float32 copies."""
        return tuple(np.array(a[:, t0:t1], dtype=np.float32) for a in self.arrays)


def default_chunk(n_sites):
    """Number of grid times per chunk (about 32 MB per float32 array)."""
    return int(max(16, min(1024, 8_000_000 // max(int(n_sites), 1))))


DENSE_MAX_BYTES = 6e9            # memory limit of the dense statistics of `detect_field(season_grid=...)`


def dense_statistics(field, neighbourhoods, statistics=STATISTICS, chunk=None):
    """Every value of the statistics, for the neighbourhoods that can be evaluated.

    Returns (rows, dense, valid): rows : dict name -> site index of each row
    (neighbourhoods with at least 3 members); dense : dict (name, stat) ->
    (value float32 (n_rows, n_times), full float32, n uint8), NaN (n = 0)
    where fewer than 3 members are valid; valid as in `detect_field`.
    The values are those of `detect_chunk` with no floor.
    """
    chunk = default_chunk(field.n_sites) if chunk is None else int(chunk)
    rows = {name: np.flatnonzero(nb.size >= MIN_VALID_SITES) for name, nb in neighbourhoods.items()}
    need = sum(len(r) for r in rows.values()) * field.n_times * 9 * len(statistics)
    if need > DENSE_MAX_BYTES:
        raise MemoryError("dense statistics need %.1f GB (limit %.1f GB); use a regional run"
                          % (need / 1e9, DENSE_MAX_BYTES / 1e9))
    dense = {}
    row_of = {}
    for name, r in rows.items():
        row_of[name] = np.full(field.n_sites, -1, dtype=np.int64)
        row_of[name][r] = np.arange(len(r))
        for stat in statistics:
            dense[(name, stat)] = (np.full((len(r), field.n_times), np.nan, dtype=np.float32),
                                   np.full((len(r), field.n_times), np.nan, dtype=np.float32),
                                   np.zeros((len(r), field.n_times), dtype=np.uint8))
    valid = {"H": np.zeros(field.n_times, dtype=np.int64), "U": np.zeros(field.n_times, dtype=np.int64)}
    for t0 in range(0, field.n_times, chunk):
        t1 = min(t0 + chunk, field.n_times)
        prep = prepare_chunk(*field.get(t0, t1))
        valid["H"][t0:t1] = prep["vH"].sum(axis=0)
        valid["U"][t0:t1] = prep["vU"].sum(axis=0)
        for name, nb in neighbourhoods.items():
            found = detect_chunk(nb, prep, {stat: -np.inf for stat in statistics})
            for stat, (site, col, value, full, n) in found.items():
                v, f, nn = dense[(name, stat)]
                i = row_of[name][site]
                v[i, col + t0] = value
                f[i, col + t0] = full
                nn[i, col + t0] = n
    return rows, dense, valid


def detect_field(field, neighbourhoods, thresholds=None, chunk=None, max_detections=2_000_000, season_grid=None,
                 season_info=None):
    """Detections of a whole field, chunked over time.

    field : object with `n_sites`, `n_times` and `get(t0, t1)` (ArrayField or
        a reference field of `faultline.reference`)
    neighbourhoods : dict name -> Neighbourhood
    thresholds : dict statistic -> increasing ladder; its lowest value is the
        floor. When a stream collects more than `max_detections` detections,
        its floor is raised to the next value of the ladder and the
        detections below it are dropped; the floor finally used is returned,
        and event counts are defined only for thresholds at or above it.

    season_grid : grid times (MJD) of the field, or None. Given, every
        statistic is first computed densely (`dense_statistics`), each
        stream's values are divided by its seasonal factor G(t) pooled over
        all neighbourhoods given (`faultline.seasonal.pooled_factor`, second
        layer; `value` and `full` both divided; meant for region runs, where
        the neighbourhoods are those of the region's centre sites), and the
        detections are the scaled values above the floor; the floor is the
        lowest ladder value that keeps at most `max_detections`, as without it.
    season_info : dict or None; with `season_grid`, filled with the factor
        summary of each stream (knots set, knots with too few values, clip
        hits, quantiles of G).

    Returns (tables, valid): tables is a dict stream -> dict with `site`,
    `t` (grid index), `value`, `full`, `n`, `floor`, `stat`, `neighbourhood`;
    valid is a dict with the number of valid sites per grid time, `H` and `U`.
    """
    thresholds = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    if season_grid is not None:
        return _detect_field_seasonal(field, neighbourhoods, thresholds, chunk, max_detections, season_grid,
                                      season_info)
    chunk = default_chunk(field.n_sites) if chunk is None else int(chunk)
    keys = ("site", "t", "value", "full", "n")
    parts, level, count = {}, {}, {}
    for name in neighbourhoods:
        for stat in thresholds:
            parts[(name, stat)] = []
            level[(name, stat)] = 0
            count[(name, stat)] = 0
    valid = {"H": np.zeros(field.n_times, dtype=np.int64), "U": np.zeros(field.n_times, dtype=np.int64)}
    for t0 in range(0, field.n_times, chunk):
        t1 = min(t0 + chunk, field.n_times)
        prep = prepare_chunk(*field.get(t0, t1))
        valid["H"][t0:t1] = prep["vH"].sum(axis=0)
        valid["U"][t0:t1] = prep["vU"].sum(axis=0)
        for name, nb in neighbourhoods.items():
            floors = {stat: thresholds[stat][level[(name, stat)]] for stat in thresholds}
            found = detect_chunk(nb, prep, floors)
            for stat, (site, col, value, full, n) in found.items():
                key = (name, stat)
                parts[key].append((site, col + np.int32(t0), value, full, n))
                count[key] += len(site)
                ladder = thresholds[stat]
                while count[key] > max_detections and level[key] < len(ladder) - 1:
                    level[key] += 1
                    floor = ladder[level[key]]
                    parts[key] = [tuple(a[p[2] > floor] for a in p) for p in parts[key]]
                    count[key] = sum(len(p[0]) for p in parts[key])
    tables = {}
    empty = (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32),
             np.zeros(0, np.float32), np.zeros(0, np.uint8))
    for (name, stat), plist in parts.items():
        cat = [np.concatenate([p[i] for p in plist]) if plist else empty[i] for i in range(5)]
        table = dict(zip(keys, cat))
        table.update(floor=float(thresholds[stat][level[(name, stat)]]), stat=stat, neighbourhood=name)
        tables["%s_%s" % (name, stat)] = table
    return tables, valid


def _detect_field_seasonal(field, neighbourhoods, thresholds, chunk, max_detections, grid, season_info):
    from . import seasonal
    grid = np.asarray(grid, dtype=np.int64)
    if len(grid) != field.n_times:
        raise ValueError("season_grid does not fit the field")
    rows, dense, valid = dense_statistics(field, neighbourhoods, tuple(thresholds), chunk)
    tables = {}
    for (name, stat), (v, f, n) in dense.items():
        G, summary = seasonal.pooled_factor(v, grid)
        if season_info is not None:
            season_info["%s_%s" % (name, stat)] = summary
        g = G.astype(np.float32)[None, :]
        v = v / g
        f = f / g
        ladder = thresholds[stat]
        level = 0
        while level < len(ladder) - 1 and int((v > ladder[level]).sum()) > max_detections:
            level += 1
        floor = float(ladder[level])
        r, c = np.nonzero(v > floor)
        order = np.lexsort((rows[name][r], c))
        r, c = r[order], c[order]
        tables["%s_%s" % (name, stat)] = {
            "site": rows[name][r].astype(np.int32), "t": c.astype(np.int32), "value": v[r, c],
            "full": f[r, c], "n": n[r, c], "floor": floor, "stat": stat, "neighbourhood": name}
    return tables, valid


# ---------------------------------------------------------------------------
# 2.5 events
# ---------------------------------------------------------------------------

def _touches(site, mjd, members):
    """All (member site, time, detection) triples of a set of detections."""
    mem = members[site]
    k = mem.shape[1]
    det = np.repeat(np.arange(len(site), dtype=np.int64), k)
    ms = mem.ravel().astype(np.int64)
    tt = np.repeat(np.asarray(mjd, dtype=np.int64), k)
    keep = ms >= 0
    return ms[keep], tt[keep], det[keep]


def _edges_within(site, mjd, members, window):
    """Edges that connect exactly the detection pairs whose neighbourhoods share
    a site and whose times differ by at most `window`.

    For each member site the detections touching it are sorted by time and
    consecutive ones not further apart than the window are joined. Two
    detections that share the site and lie within the window have only such
    detections between them, so they end up connected; and every edge joins a
    pair that satisfies the rule.
    """
    ms, tt, det = _touches(site, mjd, members)
    order = np.lexsort((tt, ms))
    ms, tt, det = ms[order], tt[order], det[order]
    link = (ms[1:] == ms[:-1]) & (tt[1:] - tt[:-1] <= window)
    return det[:-1][link], det[1:][link]


def _edges_between(site_a, mjd_a, site_b, mjd_b, members, window):
    """Edges between two detection sets (two lags), for pairs sharing a site
    within `window` days.

    Each touch of set A is joined to the nearest touch of set B at the same
    member site before and after it, if within the window. Together with the
    edges inside set B for the same window this connects every qualifying
    pair: a farther B touch on the same side lies within the window of the
    nearer one.
    """
    ma, ta, da = _touches(site_a, mjd_a, members)
    mb, tb, db = _touches(site_b, mjd_b, members)
    if len(ma) == 0 or len(mb) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    t_min = min(ta.min(), tb.min())
    span = max(ta.max(), tb.max()) - t_min + 1
    ka = ma * span + (ta - t_min)
    kb = mb * span + (tb - t_min)
    order = np.argsort(kb, kind="stable")
    kb, mb, tb, db = kb[order], mb[order], tb[order], db[order]
    ea, eb = [], []
    below = np.searchsorted(kb, ka, side="right") - 1
    ok = below >= 0
    pb = np.where(ok, below, 0)
    ok &= (mb[pb] == ma) & (ta - tb[pb] <= window)
    ea.append(da[ok])
    eb.append(db[pb[ok]])
    above = np.searchsorted(kb, ka, side="left")
    ok = above < len(kb)
    pa = np.where(ok, above, 0)
    ok &= (mb[pa] == ma) & (tb[pa] - ta <= window)
    ea.append(da[ok])
    eb.append(db[pa[ok]])
    return np.concatenate(ea), np.concatenate(eb)


def _components(n, a, b):
    if n == 0:
        return 0, np.zeros(0, dtype=np.int32)
    graph = sparse.coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(n, n))
    return csgraph.connected_components(graph, directed=False)


def link_detections(site, mjd, members, window_days):
    """Events of one lag (design 2.5): detections are linked if their
    neighbourhoods share a site and their times differ by at most
    `window_days` (the lag). Returns (number of events, label per detection).
    """
    site = np.asarray(site, dtype=np.int64)
    a, b = _edges_within(site, mjd, members, window_days) if len(site) else ((), ())
    return _components(len(site), a, b)


def link_across_lags(detections, members, ladder=LAG_LADDER):
    """Events over several lags (design 2.5): as `link_detections` within each
    lag, and detections of lags adjacent on the ladder are linked if their
    neighbourhoods share a site and their times differ by at most the larger
    of the two lags.

    detections : dict lag -> (site, mjd) of one stream and pass
    Returns (number of events, dict lag -> label per detection).
    """
    lags = sorted(detections)
    for lag in lags:
        if lag not in ladder:
            raise ValueError("lag %r is not on the ladder" % (lag,))
    offset, n = {}, 0
    for lag in lags:
        offset[lag] = n
        n += len(detections[lag][0])
    ea, eb = [], []
    for lag in lags:
        site, mjd = detections[lag]
        if len(site):
            a, b = _edges_within(np.asarray(site, dtype=np.int64), mjd, members, lag)
            ea.append(a + offset[lag])
            eb.append(b + offset[lag])
    for low, high in zip(lags[:-1], lags[1:]):
        if ladder.index(high) - ladder.index(low) != 1:
            continue
        a, b = _edges_between(np.asarray(detections[low][0], dtype=np.int64), detections[low][1],
                              np.asarray(detections[high][0], dtype=np.int64), detections[high][1],
                              members, high)
        ea.append(a + offset[low])
        eb.append(b + offset[high])
    a = np.concatenate(ea) if ea else np.zeros(0, np.int64)
    b = np.concatenate(eb) if eb else np.zeros(0, np.int64)
    n_events, labels = _components(n, a, b)
    return n_events, {lag: labels[offset[lag]:offset[lag] + len(detections[lag][0])] for lag in lags}


def event_count_curve(table, members, grid, lag, thresholds):
    """Number of events of one lag as a function of the threshold.

    table : one stream of `detect_field`; grid : grid times (MJD)
    Returns int64 (n_thresholds,); -1 where the threshold lies below the
    table's floor (the detections there are incomplete).
    """
    grid = np.asarray(grid, dtype=np.int64)
    counts = np.full(len(thresholds), -1, dtype=np.int64)
    for i, thr in enumerate(thresholds):
        if thr < table["floor"]:
            continue
        sel = table["value"] > thr
        counts[i], _ = link_detections(table["site"][sel], grid[table["t"][sel]], members, lag)
    return counts


def summarise_events(n_events, labels, site, mjd, lag, value, members):
    """Per-event summary (design 2.5).

    labels, site, mjd, lag, value : arrays over the detections of the events
        (for events over several lags: concatenated, with the lag of each)
    Returns a list of dicts ordered by decreasing peak value: `peak_value`,
    `peak_mjd`, `peak_lag`, `peak_site` (centre of the peak neighbourhood),
    `first_mjd`, `last_mjd`, `n_detections`, `sites` (all member sites of the
    event's neighbourhoods, increasing).
    """
    labels = np.asarray(labels, dtype=np.int64)
    site = np.asarray(site, dtype=np.int64)
    mjd = np.asarray(mjd, dtype=np.int64)
    lag = np.broadcast_to(np.asarray(lag, dtype=np.int64), labels.shape)
    value = np.asarray(value, dtype=np.float64)
    if n_events == 0:
        return []
    order = np.lexsort((-value, labels))
    start = np.flatnonzero(np.r_[True, np.diff(labels[order]) != 0])
    peak = order[start]
    first = np.minimum.reduceat(mjd[order], start)
    last = np.maximum.reduceat(mjd[order], start)
    n_det = np.diff(np.r_[start, len(order)])
    ms, _, det = _touches(site, mjd, members)
    n_sites = int(members.shape[0])
    pair = np.unique(labels[det] * n_sites + ms)
    ev_of_pair, site_of_pair = pair // n_sites, pair % n_sites
    cut = np.searchsorted(ev_of_pair, np.arange(n_events + 1))
    events = []
    for e in range(n_events):
        p = peak[e]
        events.append({"peak_value": float(value[p]), "peak_mjd": int(mjd[p]), "peak_lag": int(lag[p]),
                       "peak_site": int(site[p]), "first_mjd": int(first[e]), "last_mjd": int(last[e]),
                       "n_detections": int(n_det[e]),
                       "sites": site_of_pair[cut[e]:cut[e + 1]].astype(np.int32)})
    events.sort(key=lambda ev: -ev["peak_value"])
    return events
