"""Reference levels of the Line A detector (docs/lineA_design.md, section 3).

Both references turn a site-level z field (sites x grid times, three
components) into a copy in which real coherent events cannot survive, so that
the network stage run on the copies gives the number of events to expect
without them.

N1, independent noise (`site_phase_arrays`)
-------------------------------------------
For one lag, missing values are set to zero, every site's series is Fourier
transformed (real-input transform) and the coefficients are multiplied by
random phase factors that are drawn separately for every site; the three
components of a site get the same factors. The zero-frequency term and, for
an even number of times, the Nyquist term are left as they are. After the
inverse transform the pattern of missing values is restored and each site is
divided by its robust standard deviation.

Each site keeps the amplitude spectrum of its zero-filled series and the
relation between its three components. Every relation between sites is
removed, the part common to all sites included, so N1 is the level expected
if the sites' noise were independent. One thing is the same in every copy:
the zero-frequency term, which is the site's mean over its valid values times
its valid fraction. It is small, because z is centred on its median.

Optional variant (`ShiftedField`, kind "n1_shift" of the script): each site's
series is shifted circularly inside the site's own span (first to last grid
time with a valid value) by a whole number of years, k x 365.25 days rounded
to the grid, the same for all three components. With L grid times in the span
and a shift of s steps, the value at position j of the span moves to position
(j + s) mod L; 1 <= s <= L - 1. The wrap point lies between the positions
s - 1 (old end of the record) and s (old start); the ceil(lag / grid step)
positions on each side of it are set to NaN.
* k is drawn uniformly from 1 .. kmax, kmax being the largest k whose shift
  stays below the span. A site whose span is too short for a one-year shift
  cannot be shifted and is left out of the copy (all NaN); the number of such
  sites is reported and shows in the count of valid sites per grid time.
* Only a few dozen whole-year shifts exist, so the shifts of all sites cannot
  differ. Two sites with the same k stay aligned with each other, and an
  event they share survives the shift. The shifts are redrawn until, as far
  as possible, no site has the same k as a member of its neighbourhood
  (`draw_year_shifts`); the number of neighbour pairs that still share k is
  reported. Where records are short there are fewer possible shifts than
  neighbours and some pairs remain: an event recorded by eight sites with
  spans of seven years keeps at least two of its sites aligned in every
  copy. This is why the shifts are not the default.
* The shifts keep the seasonal phase of every site and the values themselves;
  the random phases keep neither.

N2, correlated noise (`fit_gap_model`, `n2_copy`)
-------------------------------------------------
The transform of N2 is the one of N1 with a single set of phase factors for
all sites and all three components, which keeps the cross-spectrum of every
pair of series that enter it. What enters it decides the result. With zeros in
the gaps, the correlation rho of two sites that are valid during the
fractions f_i and f_j of the grid and together during f_ij comes out as
rho * f_ij / sqrt(f_i * f_j): sites with the same pattern of missing values
keep rho, a site that covers the last fifth of the grid keeps 45 % of its
correlation with a site that covers all of it. In a network whose records
start and end at different times the copies are then less coherent than the
data's own correlated noise, and the reference is too low (numbers below).

The gaps are therefore completed before the transform, by conditioning a
surrogate on the measured values:
1. Start with zeros in the gaps.
2. Make a common-phase surrogate Y of the current completed field; each site
   of Y is scaled to the root mean square of the site's measured values.
3. A missing value of site i at time t becomes
       Y_i(t) + beta_i * mean over valid neighbours j of (x_j(t) - Y_j(t)),
   Y_i(t) alone where no neighbour is valid. The neighbours are the other
   members of the site's regional neighbourhood; beta_i is the regression
   coefficient of x_i on the mean of its valid neighbours, fitted on the
   measured values (`fit_gap_model`). Measured values are never changed.
4. Repeat 2 and 3 (`COMPLETION_ROUNDS` rounds in all, new phases each round).
5. The copy is a common-phase surrogate of the completed field with the
   pattern of missing values restored and each site divided by its robust
   standard deviation.
The part of a missing value that the neighbours' measurements predict comes
from the data; the rest, the relation between sites that are missing at the
same time included, comes from the surrogate, which takes it from the times
at which those sites were measured. Every copy gets its own completion.

Measured on synthetic fields (stationary, no events; variance shares 0.10
common to all sites, 0.20 with a range of some hundred km, 0.15 with a range
of some ten km, 0.55 own; coloured in time; a quarter of the records 3 to 5
years long, the others starting and ending at different times, 1 to 8 % of
scattered gaps, one long gap in 30 % of the records; 40 % of the values
valid). Number of values of the network statistics (C1H, C1U, C2H, C2U
pooled) above the 99th and the 99.9th percentile of the real field, in the
copies relative to the real field:

    lag   sites    zeros in the gaps          completed, 4 rounds
                   local       regional       local       regional
      7   3,000    0.48  0.30  0.43  0.25     1.05  1.10  0.97  0.97
     60   7,900    0.47  0.30  0.43  0.26     1.00  1.05  0.93  0.93
    240   7,950    0.57  0.42  0.53  0.38     1.03  1.09  0.95  0.97

(standard errors 0.01 to 0.06; a second set of fields at lag 7 gave 1.00,
1.01, 0.93, 0.88). With the true synthetic values in the gaps the same
transform gives 0.97 to 1.04, so the remaining differences belong to the
completion (measured more sharply in the next section). Two rounds give 0.85 to 0.96 at lag 60; six rounds give the same
as four. Other ways of treating the gaps, same fields: regression on the
neighbours without a random part 1.5 to 2.6, with an independent random part
0.5 to 0.7; transforming blocks of 32 lags with only the sites that are
complete in a block, and counting in the real field under the same reduced
mask, 0.94 to 0.97 at lag 60 with 59 % of the values kept, and not possible
at lag 240, where one block is the whole record.

Bias of the completion, and how the N2 level is used
----------------------------------------------------
The table compares the copies with the real field, and that ratio scatters
by tens of per cent from field to field. A sharper test pairs every N2 copy
with the copy made by the same transform, with the same phases, from the
field with its true values in the gaps (possible on synthetic fields only).
Measured in this way on networks of 500 sites (8 fields each, 3 at lag 7; all
four statistics pooled, in brackets the lowest single statistic; N2 relative
to the copy with the true values, at the 99th and the 99.9th percentile):

    coverage                           lag   local         regional
    all sites complete                 any   1.00  1.00    1.00  1.00
    network growing over 25 years        7   1.18  1.35    1.02  1.06
                                        60   0.98  0.94    0.87  0.80 (C1H 0.78)
                                       240   0.96  1.12    0.87  0.89 (C1U 0.72)
    many records of 3 to 5 years         7   0.94  0.93    0.84  0.76 (C1H 0.71)
                                        60   0.95  0.96    0.86  0.82 (C1H 0.79)
                                       240   0.99  1.02    0.98  0.98
    one region missing for a year        7   0.93  0.90    0.90  0.88
                                        60   0.96  0.94    0.94  0.92
                                       240   1.00  1.01    0.96  1.02

(standard errors 0.01 to 0.05, 0.12 to 0.16 for the local 99.9th percentile
at lag 240). Own noise with a Student distribution with 3 degrees of freedom
gave the same at lag 60 (regional 0.88 and 0.89, 0.84 and 0.82). In short:
* For the regional neighbourhoods on networks with unequal coverage the N2
  copies have too few detections: 13 to 24 % too few for the coherent mean
  (C1) at the 99.9th percentile. An excess of the data over N2 is overstated
  by as much; a false-positive rate read from N2 at a nominal 0.1 % is about
  1.2 to 1.3 times the nominal one. The completion restores only the part of
  a gap that one mean over the neighbours explains, so the filled stretches
  are less coherent than the truth, and the final transform spreads that
  loss over the whole series.
* The local neighbourhoods are within 5 to 10 % of the copies with the true
  values, except at lag 7 on the growing network, where N2 is up to 35 % too
  high (the safe side).
* Records that are short against the lag are the worst case. The lag-240
  rows hold only sites with at least 10 lags of valid values (the
  descriptive rule of both passes of the network stage). Without that rule
  the networks with short records gave 0.52 and 0.51 (local) and 0.48 and
  0.41 (regional; C1H 0.25) at lag 240, and the growing network 0.74 and
  0.68 (regional).

The completion is left as it is. The N2 level is therefore not used on its
own: it is used only together with the correction measured on the coverage
of the run itself. `scripts/lineA_reference_check.py` takes the pattern of
missing values of the actual fields, puts synthetic noise without events on
it, and measures per lag, neighbourhood kind, statistic and threshold level
the ratio of the event counts of N2 copies to those of the synthetic fields
they were made from, and to those of the copies with the true values. Where
the ratio is at or above 0.7 the N2 counts are divided by it; where it is
below, there is no valid N2 reference for that lag and neighbourhood kind.
The correction rests on synthetic noise (spatial correlation and time
colour are settings of the check), so it should be measured for more than
one setting.

Known limits of N2:
* Transients in the data raise the reference (conservative). With 20
  coherent events added to the fields above, the count in the copies rose by
  15 to 26 % of the events' own count at the 99 % level, 6 to 8 % at the
  99.9 % level and 2 to 3 % at the 99.99 % level (zeros in the gaps: 14 to
  18 %, 3 to 4 %, below 1 %); smaller sets of fields gave up to 44 %, 13 %
  and 4 %.
* Noise that changes with time is not reproduced.
* The agreement in the table is a balance and depends on the pattern of
  missing values. One coefficient per site is too large at times with only
  one or two valid neighbours and adds too much there; with a coefficient
  that depends on the number of valid neighbours the copies come out 10 to
  20 % too low, because the mean of the neighbours is a coarse predictor. On
  a small field (240 sites, 300 lags, half of the values valid) the copies
  were 4 to 14 % above those made with the true values in the gaps at the
  99 % level. This is why the level is measured on the coverage of the run
  (section above).
* Sites that are missing together for most of the record: the correlation
  among them settles slowly. With 15 of 30 mutually correlated sites (0.52)
  missing in the first four fifths, the copies had 0.62 after 4 rounds and
  0.50 after 16 (`tests/test_reference.py`).
* The design asks for unit robust spread after the transform. The z of a
  site with several stations (a median) has a spread below 1 in pass A, so
  `rescale="unit"` makes such sites noisier than they are; `rescale="original"`
  keeps each site's own robust spread.
* Cost: each round is one transform pair of the field plus sparse products,
  and one more array of the size sites x times is needed as work space.

Copies that keep each site's values (rescale="rank")
----------------------------------------------------
A phase-randomised series is close to Gaussian whatever series it was made
from. The copies above, scaled to unit (or the site's own) robust spread,
therefore lose the tails of z, and where the sites' own noise is
heavy-tailed they have too few network extremes (table below, "unit").

With rescale="rank" the last step of a copy, N1 and N2 alike, is another
one: in every site and component the valid values of the transformed series
are replaced, by rank, with the valid values of the measured series
(`values_by_rank`): the largest transformed value becomes the largest
measured value, the second largest the second largest, and so on. For N2 the
gaps are completed exactly as before (the completion has its own scaling and
never changes measured values); the completed field is transformed with
common phases, and the ranks are taken at the measured positions only.

Kept exactly: for every site and component the set of valid values, each as
often as in the data (so also the spread, the tails and the number of values
at the clip limit of z), and the pattern of missing values.

Kept approximately: the spectrum of every site and the correlations between
sites and between components, because the rank step is a monotone map of
each series, applied after the transform that keeps them. Measured on
complete fields of 40 sites and 4,096 times with a correlation of 0.5
between sites, for Gaussian values and for own noise with a Student
distribution with 3 degrees of freedom (kurtosis about 5): shares of the
power in five broad bands off by at most 0.005 and 0.016; correlation of a
pair of sites on average 0.001 and 0.005 to 0.007 too low, for a single pair
off by at most 0.005 and 0.024 (`tests/test_reference.py`).

Not kept: how the sites share their extremes. A copy is a monotone map, site
by site, of a near-Gaussian field with the right correlations, and this has
two consequences of opposite sign.
* If the large values of the data are the sites' own (heavy-tailed own
  noise, offsets at single sites), they fall at unrelated times in the data.
  In a copy the map stretches the part shared between sites together with
  the rest, so the largest values of neighbouring sites fall on the same
  times, the peaks of the shared part. The copies then have more network
  extremes than the data: the safe side, a loss of sensitivity.
* The values of a site are fixed, so a coherent excursion of a copy cannot
  be higher than the sites' largest values, and it reaches them only where
  they fall on the same time. The highest network values of a record
  therefore vary less from copy to copy than from one field to another (the
  largest mean over 60 Gaussian sites in 304 times: standard deviation 0.22
  over copies, 0.28 over fields and over unit-spread copies), and a threshold
  that only an exceptional record exceeds is exceeded less often in the
  copies: the unsafe side. It shows at long lags, where the grid has few
  independent times (table: Gaussian noise, lag 120, 99.9th percentile), and
  fades with the length of the record.
The time shape of the lobes of an offset is not kept either.

Ties. z is clipped, so at long lags many values of a site are equal. Equal
measured values are interchangeable and need no rule. Equal transformed
values (degenerate rows only, e.g. a constant series) get the measured
values in the order of time.

No iteration. The spectrum step and the rank step can be repeated (Schreiber
and Schmitz 1996), which brings the spectrum of each site closer to that of
the data. Measured on complete fields of 300 sites (2,400 times, Student own
noise): the error of the logarithmic band power per site falls from 0.086
(root mean square) to 0.032 after two and 0.004 after eight repetitions, the
correlation between sites moves slightly further from the data (0.009 too
low without repetition, 0.014 after eight; 0.47 in the field), and the ratio
of network extremes in copies and field changes by 1 to 2 %. With offsets
and 304 times the repetitions lower that ratio (0.98 to 0.89 for the local
coherent mean at the 99th percentile). Repeating with one phase correction
shared by all sites, which would keep the cross-spectrum in the spectrum
step, left the spectrum error where it was. The rank step is therefore
applied once, as the last step. Cost against the unit-spread form: the last
step and an N1 copy 1.1 to 1.2 times, a whole N2 copy with its gap
completion 1.04 times (2,048 sites x 9,131 times); the sort of a block of
512 rows of that length needs about 60 MB more.

Measured on a synthetic network (400 sites on a jittered 40 km lattice; 40 %
of the values valid, records starting and ending at different times; noise
without events: variance shares 0.45 with a range of 1,100 km, 0.10 with
100 km, 0.45 own; lag 7 with 9,131 daily grid times and 10 fields, lag 120
with 304 grid times and 40 fields; 2 copies per field). Events of the four
network statistics, pooled, above the 99th and the 99.9th percentile of the
first field, in the N2 copies relative to the fields; local and regional
neighbourhoods:

    own noise             lag   99th percentile            99.9th percentile
                                unit         rank          unit         rank
    Gaussian                7   1.19  1.20   1.19  1.21    1.13  1.13   1.10  1.10
    Student, 3 d.f.         7   0.95  0.93   1.37  1.38    0.65  0.63   2.21  2.25
    Student and offsets     7   0.87  0.85   1.37  1.37    0.52  0.49   2.27  2.29
    Gaussian              120   1.29  1.31   1.14  1.13    1.23  1.18   0.64  0.61
    Student, 3 d.f.       120   1.03  1.02   1.42  1.40    0.64  0.60   1.76  1.67
    Student and offsets   120   0.30  0.26   1.82  1.73    0.05  0.03   2.92  2.71

(standard errors 0.01 to 0.03, at lag 120 and the 99.9th percentile 0.03 to
0.08; offsets: 0.035 per site, component and year, two lobes of height 3 to
13, see scripts/lineA_reference_check.py). Single statistics at lag 120
under Gaussian noise and the 99.9th percentile: 0.49 to 0.73 with "rank",
1.11 to 1.38 with "unit". The copies made from the complete fields give the
same picture (0.61 to 0.65 there), so these differences belong to the rank
step and not to the gaps. In short: "rank" removes the lack of events under
heavy-tailed noise and overshoots there by a factor of 1.4 to 2.9, and it
is too low, below the limit of 0.7, for Gaussian noise at the long lag and
the high percentile, where "unit" is not. Neither form is right for both
kinds of noise; which one a run uses has to be decided by the reference
check on the coverage of the run, for all noise models.
"""
import numpy as np
from scipy import fft as _fft
from scipy import sparse

DAYS_PER_YEAR = 365.25
N1_KIND, N2_KIND, N1_SHIFT_KIND = 1, 2, 3   # second element of the seed sequences
COMPLETION_ROUNDS = 4            # rounds of `complete_arrays` in an N2 copy
RESCALE_MODES = ("unit", "original", "rank")   # forms of a copy (`fourier_surrogate`); None = left as transformed


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def robust_sd_rows(a):
    """1.4826 x median absolute deviation about the median along the last axis,
    ignoring NaN. NaN for rows without valid values."""
    a = np.asarray(a, dtype=np.float64)
    med = _nanmedian_last(a)
    return 1.4826 * _nanmedian_last(np.abs(a - med[..., None]))


def _nanmedian_last(a):
    s = np.sort(a, axis=-1)                                   # NaN last
    w = s.shape[-1]
    if w == 0:
        return np.full(s.shape[:-1], np.nan)
    count = w - np.isnan(s).sum(axis=-1)
    lo = np.clip((count - 1) // 2, 0, w - 1)[..., None]
    hi = np.clip(count // 2, 0, w - 1)[..., None]
    return 0.5 * (np.take_along_axis(s, lo, axis=-1) + np.take_along_axis(s, hi, axis=-1))[..., 0]


def field_spans(field, chunk=1024):
    """First and last grid index with a valid value in any component, per site.

    Returns (first, last) int64 (n_sites,); both -1 for a site without values.
    """
    first = np.full(field.n_sites, -1, dtype=np.int64)
    last = np.full(field.n_sites, -1, dtype=np.int64)
    for t0 in range(0, field.n_times, chunk):
        t1 = min(t0 + chunk, field.n_times)
        e, n, u = field.get(t0, t1)
        ok = np.isfinite(e) | np.isfinite(n) | np.isfinite(u)
        has = ok.any(axis=1)
        f = t0 + np.argmax(ok, axis=1)
        l = t1 - 1 - np.argmax(ok[:, ::-1], axis=1)
        new = has & (first < 0)
        first[new] = f[new]
        last[has] = l[has]
    return first, last


# ---------------------------------------------------------------------------
# optional variant of N1: circular whole-year shifts
# ---------------------------------------------------------------------------

def year_steps(k, step_days):
    """Shift in grid steps of k years: k x 365.25 days rounded to the grid."""
    return np.rint(np.asarray(k, dtype=np.float64) * DAYS_PER_YEAR / float(step_days)).astype(np.int64)


def max_year_shift(first, last, step_days):
    """Largest k (years) whose shift is at most L - 1 grid steps, per site; 0 if none."""
    length = np.where(np.asarray(first) >= 0, np.asarray(last) - np.asarray(first) + 1, 0).astype(np.int64)
    k = np.floor((length - 0.5) * float(step_days) / DAYS_PER_YEAR).astype(np.int64) + 1
    k = np.maximum(k, 0)
    for _ in range(3):                                        # undo the effect of rounding
        too_long = (k > 0) & (year_steps(k, step_days) > length - 1)
        k[too_long] -= 1
    assert not ((k > 0) & (year_steps(k, step_days) > length - 1)).any()
    assert not ((k > 0) & (year_steps(k, step_days) < 1)).any()
    return k


def draw_year_shifts(kmax, seed, neighbours=None, rounds=40):
    """Random whole-year shifts k (1 .. kmax; 0 where kmax is 0).

    kmax : int (n_sites,) from `max_year_shift`
    seed : anything `numpy.random.default_rng` accepts
    neighbours : int (n_sites, K) member lists (-1 where empty) or None. If
        given, sites that share k with a member of their neighbourhood are
        redrawn for at most `rounds` rounds: of each such pair the site with
        the larger kmax (the higher index if equal), uniformly among the
        values 1 .. kmax that none of its neighbours has, or among all of
        them if there is no such value. Sites without such a pair keep
        their first draw.
    Returns (k int64 (n_sites,), info dict with the number of neighbour pairs
    and how many of them share k before and after the redraws).
    """
    kmax = np.asarray(kmax, dtype=np.int64)
    n = len(kmax)
    rng = np.random.default_rng(seed)
    u = rng.random((rounds + 1, n))

    def pick(r, idx):
        return np.where(kmax[idx] > 0, 1 + np.floor(u[r, idx] * kmax[idx]).astype(np.int64), 0)

    k = pick(0, np.arange(n))
    info = {"neighbour_pairs": 0, "pairs_same_shift_first_draw": 0, "pairs_same_shift": 0,
            "sites_not_shifted": int((kmax == 0).sum())}
    if neighbours is None or n == 0:
        return k, info
    neighbours = np.asarray(neighbours)
    i = np.repeat(np.arange(n), neighbours.shape[1] - 1)
    j = neighbours[:, 1:].ravel().astype(np.int64)
    keep = (j >= 0) & (j != i)
    i, j = i[keep], j[keep]
    keep = (kmax[i] > 0) & (kmax[j] > 0)
    i, j = i[keep], j[keep]
    pair = np.unique(np.minimum(i, j) * n + np.maximum(i, j))
    i, j = pair // n, pair % n
    info["neighbour_pairs"] = int(len(pair))
    info["pairs_same_shift_first_draw"] = int((k[i] == k[j]).sum())
    values = np.arange(int(kmax.max()) + 1)[None, :]
    for r in range(1, rounds + 1):
        same = k[i] == k[j]
        if not same.any():
            break
        a, b = i[same], j[same]                                # a < b
        redo = np.unique(np.where(kmax[a] > kmax[b], a, b))
        redo = redo[kmax[redo] > 1]
        if len(redo) == 0:
            break
        pos = np.full(n, -1, dtype=np.int64)
        pos[redo] = np.arange(len(redo))
        used = np.zeros((len(redo), values.shape[1]), dtype=bool)
        for p, q in ((i, j), (j, i)):
            m = pos[p] >= 0
            used[pos[p[m]], k[q[m]]] = True
        allowed = (values >= 1) & (values <= kmax[redo][:, None])
        free = allowed & ~used
        free[~free.any(axis=1)] = allowed[~free.any(axis=1)]
        n_free = free.sum(axis=1)
        choice = np.minimum(np.floor(u[r, redo] * n_free).astype(np.int64), n_free - 1)
        k[redo] = np.argmax(np.cumsum(free, axis=1) > choice[:, None], axis=1)
    info["pairs_same_shift"] = int((k[i] == k[j]).sum())
    return k, info


class ShiftedField:
    """N1 copy of a field: every site shifted circularly inside its own span.

    base : field with `arrays` (E, N, U), each (n_sites, n_times)
    first, last : span of every site (grid indices; -1 for none)
    steps : shift of every site in grid steps; 0 = the site is left out
    wrap_steps : number of positions set to NaN on each side of the wrap point
    """

    def __init__(self, base, first, last, steps, wrap_steps):
        self.base = base
        self.n_sites, self.n_times = base.n_sites, base.n_times
        self.first = np.asarray(first, dtype=np.int64)
        self.length = np.where(self.first >= 0, np.asarray(last, dtype=np.int64) - self.first + 1, 0)
        self.steps = np.asarray(steps, dtype=np.int64)
        self.wrap_steps = int(wrap_steps)
        self.shifted = (self.steps > 0) & (self.length > 1)
        if (self.steps[self.shifted] >= self.length[self.shifted]).any():
            raise ValueError("a shift must be smaller than the site's span")

    def get(self, t0, t1):
        """Components E, N, U of the shifted copy for grid indices t0 <= p < t1."""
        rows = np.flatnonzero(self.shifted & (self.first < t1) & (self.first + self.length > t0))
        out = [np.full((self.n_sites, t1 - t0), np.nan, dtype=np.float32) for _ in range(3)]
        if len(rows) == 0:
            return tuple(out)
        first = self.first[rows][:, None]
        length = self.length[rows][:, None]
        s = self.steps[rows][:, None]
        rel = np.arange(t0, t1, dtype=np.int64)[None, :] - first        # position in the span
        inside = (rel >= 0) & (rel < length)
        src = first + np.mod(rel - s, length)                            # old position
        np.clip(src, 0, self.n_times - 1, out=src)
        keep = inside & ~((rel >= s - self.wrap_steps) & (rel < s + self.wrap_steps))
        rr = np.broadcast_to(rows[:, None], src.shape)
        for c in range(3):
            vals = np.asarray(self.base.arrays[c][rr, src], dtype=np.float32)
            vals[~keep] = np.nan
            out[c][rows] = vals
        return tuple(out)


def compare_valid_counts(real, shifted):
    """Summary of the number of valid sites per grid time, real against a copy.

    real, shifted : int arrays (n_times,)
    Returns a dict: mean of both, mean and largest absolute difference, and
    the mean difference relative to the real mean.
    """
    real = np.asarray(real, dtype=np.float64)
    shifted = np.asarray(shifted, dtype=np.float64)
    diff = shifted - real
    mean_real = float(real.mean()) if len(real) else float("nan")
    return {"mean_real": mean_real,
            "mean_copy": float(shifted.mean()) if len(real) else float("nan"),
            "mean_abs_diff": float(np.abs(diff).mean()) if len(real) else float("nan"),
            "max_abs_diff": float(np.abs(diff).max()) if len(real) else float("nan"),
            "mean_diff_relative": float(diff.mean() / mean_real) if len(real) and mean_real > 0 else float("nan")}


# ---------------------------------------------------------------------------
# Fourier surrogates: random phases common to all sites (N2) or per site (N1)
# ---------------------------------------------------------------------------

def check_seed(seed):
    """Refuse seed integers that numpy's SeedSequence would not keep apart.

    A seed here is an integer or a sequence of integers, e.g. [seed, kind,
    copy, lag]. SeedSequence splits an integer of 2^32 or more into several
    32-bit words, so [2^32 + 1, 2] gives the same stream as [1, 1, 2]; and it
    pads with zeros, so [1, 2, 0] equals [1, 2]. This function raises
    ValueError for negative integers and integers of 2^32 or more. A trailing
    zero cannot be refused here (0 is a valid copy number in the middle of a
    list); the lists used with this module end in a lag or a round number,
    which are never zero.
    """
    for x in np.atleast_1d(seed).tolist():
        if int(x) != x or not 0 <= int(x) < 2 ** 32:
            raise ValueError("seed integers must be whole numbers in [0, 2^32), got %r" % (x,))
    return seed


def draw_phases(n_times, seed):
    """Random phase factors exp(i phi) for the real-input transform of n_times values.

    Returns complex128 (n_times // 2 + 1,). The zero-frequency factor and, for
    even n_times, the Nyquist factor are 1, so both terms stay real.
    """
    rng = np.random.default_rng(seed)
    n_freq = int(n_times) // 2 + 1
    factors = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, n_freq))
    factors[0] = 1.0
    if n_times % 2 == 0:
        factors[-1] = 1.0
    return factors


def fourier_surrogate(z, factors, rescale="unit", like=None):
    """Surrogate of a block of series with the given phase factors.

    z : float (n_rows, n_times); NaN (missing) values are set to zero before
        the transform
    factors : complex (n_times // 2 + 1,) from `draw_phases`, used for every
        row (the same factors for all rows of all components keep every
        cross-spectrum of the transformed series), or (n_rows, n_times // 2 + 1)
        with separate factors per row
    rescale : "unit" (each row divided by its robust standard deviation, as
        in the design), "original" (each row brought to the robust standard
        deviation of the reference row), "rank" (the valid values of each
        row are replaced, by rank, with the valid values of the reference
        row: `values_by_rank`) or None. Rows whose robust standard deviation
        is zero or undefined are not rescaled by "unit" and "original".
    like : float (n_rows, n_times) or None. The reference rows: their pattern
        of missing values is given to the result, their robust standard
        deviation is the target of "original" and their valid values are the
        values of "rank"; None = z itself. Used when z is a completed field
        (`complete_arrays`) and `like` the field with its gaps.
    Returns float32 (n_rows, n_times) with the NaN pattern of `like`.
    """
    z = np.asarray(z, dtype=np.float64)
    n_times = z.shape[1]
    factors = np.asarray(factors)
    if factors.shape[-1] != n_times // 2 + 1 or (factors.ndim == 2 and factors.shape[0] != z.shape[0]):
        raise ValueError("phase factors do not fit the block")
    if factors.ndim == 1:
        factors = factors[None, :]
    reference = z if like is None else np.asarray(like, dtype=np.float64)
    missing = np.isnan(reference)
    y = _fft.irfft(_fft.rfft(np.where(np.isnan(z), 0.0, z), axis=1) * factors, n=n_times, axis=1)
    y[missing] = np.nan
    if rescale == "rank":
        return values_by_rank(y, z if like is None else like)
    if rescale is not None:
        sd = robust_sd_rows(y)
        if rescale == "unit":
            target = np.ones(len(sd))
        elif rescale == "original":
            target = robust_sd_rows(reference)
        else:
            raise ValueError("rescale must be 'unit', 'original', 'rank' or None")
        ok = np.isfinite(sd) & (sd > 0) & np.isfinite(target)
        y[ok] *= (target[ok] / sd[ok])[:, None]
    return y.astype(np.float32)


def values_by_rank(y, reference):
    """Give every row of y the valid values of the same row of `reference`, by rank.

    y, reference : float (n_rows, n_times) with NaN at the same places
    Returns float32 (n_rows, n_times): in every row the smallest valid value
    of y is replaced by the smallest valid value of the reference row, the
    second smallest by the second smallest, and so on; NaN stays NaN. The
    valid values of a row of the result are therefore exactly those of the
    reference row (each as often as there), in the time order of y.

    Ties. Equal values of the reference (many at the clip limit of z) are
    interchangeable, so they need no rule. Equal values of y get the
    reference values in the order of time, the earlier grid time the smaller
    value (a stable sort); in a transformed series this only happens in
    degenerate rows, e.g. a constant one. The reference values are taken as
    float32, the type of the z fields, so for float32 fields nothing is
    rounded.
    """
    order = np.argsort(y, axis=1, kind="stable")                    # NaN last, ties in time order
    values = np.sort(np.asarray(reference, dtype=np.float32), axis=1)   # NaN last
    out = np.empty(order.shape, dtype=np.float32)
    np.put_along_axis(out, order, values, axis=1)
    return out


def surrogate_arrays(arrays, factors, out, rescale="unit", rows=512, like=None):
    """Write the surrogate of three component arrays into `out`, block by block.

    arrays, out : sequences of three arrays (n_sites, n_times); `out` may be
    memory maps and may be `arrays` itself. The same phase factors are used
    for every site and component. like : three arrays as in `fourier_surrogate`.
    """
    n_sites = arrays[0].shape[0]
    for c in range(3):
        for r0 in range(0, n_sites, rows):
            out[c][r0:r0 + rows] = fourier_surrogate(arrays[c][r0:r0 + rows], factors, rescale,
                                                     None if like is None else like[c][r0:r0 + rows])


def site_phase_arrays(arrays, seed, out, rescale="unit", rows=512, like=None):
    """N1 copy: every site gets its own random phases (one draw per site,
    used for its three components); written into `out` block by block.

    The transform, the handling of missing values and the rescaling are those
    of `fourier_surrogate`. The phases of a site depend only on the seed and
    the site's index, not on `rows`. like : three arrays as in
    `fourier_surrogate`, or None (the copy of a field with its true values in
    the gaps, used by the reference check on synthetic fields).
    """
    rng = np.random.default_rng(seed)
    n_sites, n_times = arrays[0].shape
    n_freq = n_times // 2 + 1
    for r0 in range(0, n_sites, rows):
        r1 = min(r0 + rows, n_sites)
        factors = np.exp(2j * np.pi * rng.random((r1 - r0, n_freq)))
        factors[:, 0] = 1.0
        if n_times % 2 == 0:
            factors[:, -1] = 1.0
        for c in range(3):
            out[c][r0:r1] = fourier_surrogate(arrays[c][r0:r1], factors, rescale,
                                              None if like is None else like[c][r0:r1])


# ---------------------------------------------------------------------------
# N2: completion of the gaps before the common-phase transform
# ---------------------------------------------------------------------------

def neighbour_matrix(members):
    """Sparse (n_sites, n_sites) matrix with a one for every member of a site's
    neighbourhood except the site itself. members : int (n_sites, K), -1 = empty."""
    members = np.asarray(members)
    n = members.shape[0]
    rows = np.repeat(np.arange(n), members.shape[1])
    cols = members.ravel().astype(np.int64)
    keep = (cols >= 0) & (cols != rows)
    m = sparse.csr_matrix((np.ones(int(keep.sum()), dtype=np.float32), (rows[keep], cols[keep])), shape=(n, n))
    m.data[:] = 1.0                                           # a member listed twice counts once
    return m


class GapModel:
    """What `complete_arrays` needs to know about a field: the neighbour
    matrix, and per component and site the regression coefficient on the mean
    of the valid neighbours and the root mean square of the valid values."""

    def __init__(self, matrix, beta, rms):
        self.matrix = matrix
        self.beta = np.asarray(beta, dtype=np.float32)
        self.rms = np.asarray(rms, dtype=np.float64)


def fit_gap_model(arrays, members, cols=512, min_values=30):
    """Regression of every site on the mean of its valid neighbours.

    arrays : three arrays (n_sites, n_times), NaN where missing
    members : int (n_sites, K) neighbourhood member lists (-1 = empty)
    For site i and one component, with m_i(t) the mean over the neighbours
    that are valid at t: beta_i = sum x_i m_i / sum m_i^2 over the times at
    which the site and at least one neighbour are valid; 0 if there are fewer
    than `min_values` such times. Only measured values enter.
    """
    matrix = neighbour_matrix(members)
    n_sites, n_times = arrays[0].shape
    beta = np.zeros((3, n_sites), dtype=np.float64)
    rms = np.zeros((3, n_sites), dtype=np.float64)
    for c in range(3):
        sxm = np.zeros(n_sites)
        smm = np.zeros(n_sites)
        sxx = np.zeros(n_sites)
        n_both = np.zeros(n_sites)
        n_valid = np.zeros(n_sites)
        for t0 in range(0, n_times, cols):
            z = np.asarray(arrays[c][:, t0:t0 + cols], dtype=np.float32)
            v = np.isfinite(z)
            z0 = np.where(v, z, np.float32(0))
            count = matrix @ v.astype(np.float32)
            m = (matrix @ z0) / np.maximum(count, 1)
            m[~v] = 0
            sxm += (z0 * m).sum(axis=1, dtype=np.float64)
            smm += (m * m).sum(axis=1, dtype=np.float64)
            sxx += (z0 * z0).sum(axis=1, dtype=np.float64)
            n_both += (v & (count > 0.5)).sum(axis=1)
            n_valid += v.sum(axis=1)
        ok = (n_both >= min_values) & (smm > 0)
        beta[c] = np.where(ok, sxm / np.where(ok, smm, 1.0), 0.0)
        rms[c] = np.sqrt(sxx / np.maximum(n_valid, 1))
    return GapModel(matrix, beta, rms)


def complete_arrays(arrays, model, seed, out, rounds=COMPLETION_ROUNDS, rows=512, cols=512, scratch=None):
    """Fill the gaps of a field so that the filled values are correlated with
    the measured ones and with each other as the measured values are.

    arrays : three arrays (n_sites, n_times), NaN where missing
    model : `GapModel` of these arrays
    seed : sequence of integers; round r uses the phases of seed + [r + 1]
    out : three float32 arrays (n_sites, n_times), may be memory maps; they
        receive the completed field (measured values unchanged, no NaN)
    scratch : float32 array (n_sites, n_times) to work in, or None (allocated)

    Round 0 starts from the field with zeros in the gaps. In every round a
    common-phase surrogate Y of the current completed field is made (each row
    at the root mean square of the site's measured values). Y has no gaps and
    is not tied to the measurements; it is tied to them by the regression of
    the model: a missing value of site i at time t becomes

        Y_i(t) + beta_i * mean over the neighbours j valid at t of (x_j(t) - Y_j(t))

    and Y_i(t) alone where no neighbour is valid. The predictable part of a
    missing value thus comes from the measurements of its neighbours, the
    rest from Y, which carries the correlation between sites that are missing
    at the same time. Measured values are never changed.
    """
    n_sites, n_times = arrays[0].shape
    seed = list(np.atleast_1d(seed))
    y = scratch if scratch is not None else np.empty((n_sites, n_times), dtype=np.float32)
    for c in range(3):
        for r0 in range(0, n_sites, rows):
            z = np.asarray(arrays[c][r0:r0 + rows], dtype=np.float32)
            out[c][r0:r0 + rows] = np.where(np.isfinite(z), z, np.float32(0))
    for r in range(rounds):
        factors = draw_phases(n_times, seed + [r + 1])[None, :]
        for c in range(3):
            for r0 in range(0, n_sites, rows):
                yb = _fft.irfft(_fft.rfft(np.asarray(out[c][r0:r0 + rows], dtype=np.float64), axis=1) * factors,
                                n=n_times, axis=1)
                sd = np.sqrt((yb * yb).mean(axis=1))
                yb *= np.where(sd > 0, model.rms[c][r0:r0 + rows] / np.where(sd > 0, sd, 1.0), 0.0)[:, None]
                y[r0:r0 + rows] = yb
            beta = model.beta[c][:, None]
            for t0 in range(0, n_times, cols):
                z = np.asarray(arrays[c][:, t0:t0 + cols], dtype=np.float32)
                v = np.isfinite(z)
                yb = np.asarray(y[:, t0:t0 + cols])
                count = model.matrix @ v.astype(np.float32)
                d = (model.matrix @ np.where(v, z - yb, np.float32(0))) / np.maximum(count, 1)
                out[c][:, t0:t0 + cols] = np.where(v, z, yb + beta * d)
    return out


def n2_copy(arrays, model, seed, out, rounds=COMPLETION_ROUNDS, rescale="unit", rows=512, cols=512, scratch=None):
    """One N2 copy of a field, written into `out` (three float32 arrays).

    The gaps are completed (`complete_arrays`, phases of seed + [1], seed + [2],
    ...), the completed field is transformed with the common phases of
    `seed`, the gaps are restored and every site is rescaled (`rescale` as in
    `fourier_surrogate`; with "rank" every site and component gets back its
    own measured values, by rank). rounds = 0 gives the plain surrogate of
    the zero-filled field. model may be None then.
    """
    seed = list(np.atleast_1d(seed))
    factors = draw_phases(arrays[0].shape[1], seed)
    if rounds <= 0:
        surrogate_arrays(arrays, factors, out, rescale, rows)
        return out
    complete_arrays(arrays, model, seed, out, rounds, rows, cols, scratch)
    surrogate_arrays(out, factors, out, rescale, rows, like=arrays)
    return out
