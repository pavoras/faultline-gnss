#!/usr/bin/env python
"""Check of the N2 reference level on the coverage of a station-stage output.

The N2 copies of the network stage (faultline.reference) complete the gaps
of the field before the common-phase transform. The completion is not exact,
and its error depends on the coverage: on a network with many short or late
records the copies have too few detections of the coherent mean. This script
measures that error on the coverage of an actual run, so that the N2 level
can be corrected or set aside per lag, neighbourhood kind and statistic.

What is read from the run: `stations.csv` (the coordinates, for the sites and
neighbourhoods) and, per lag, `grid.npy`, `descriptive.npy` and the pattern
of missing values of `z_<c>.npy`. No value of the data is used. With
`--network DIR --pass A|B` the pattern is taken from the site-level fields
`z<pass>_<c>.npy` of a network-stage output instead (needed for pass B,
whose coverage also depends on the rings).

Method, per lag
  1. Site mask: a site is valid at a grid time in a component where one of
     its stations has a z value and is not flagged descriptive.
  2. Synthetic noise without events, stationary in time, complete (no gaps),
     three independent components. Every site's series is the sum of
       * its own noise (Gaussian, or Student t as a scale mixture),
       * one or more spatially correlated parts: white noise at nodes spread
         evenly over the sphere, weighted with a Gaussian kernel of width
         `--corr-length-km` (correlation between two sites at distance d
         about exp(-d^2 / (4 L^2))),
       * a common-mode part: three series weighted with the site's unit
         vector (correlation between two sites = cosine of their angular
         distance),
     with the variance shares given on the command line. In time each part
     is a moving average over one lag (share 0.7) plus a first-order
     autoregressive part with an e-folding time of two lags (share 0.3).
     Each site is brought to unit robust spread and clipped at the z limit
     of the station stage. Missing values are then set with the site mask:
     this is the synthetic "real" field.
     Offsets at single sites (`--offset-rate-per-year R`, default 0 = none):
     independently for every site and component, offsets occur as a Poisson
     process in time at the rate R per year. Each one adds two adjacent
     lobes of opposite sign, each one lag wide, the first before the offset
     time and the second after it (what a step in the positions gives in the
     statistic of the station stage), of a height drawn uniformly from
     `--offset-height` with a random sign. They are added after the scaling
     to unit robust spread and before the clip. Offsets shared between
     sites are not part of the noise. A lobe is as wide as the noise is
     coloured: round(lag / grid step) grid times, which is the lag itself
     except at lags that are not a multiple of the grid step (15 instead of
     14 days and 28 instead of 30 days on the grids of the station stage);
     the width is stored as `noise_width_grid_times`. The offsets of the
     three components of a site are independent of each other. A real
     equipment change moves all components of a station at once; this is
     not modelled, and its effect on the ratio is not measured (with the
     leave-one-out rule one site alone cannot make a detection, so it could
     act only through coincidences of two sites).
     Heavy tails shared by a region (`--regional-tail-df D`, default 0 =
     none; a limit model, see below): the sites are divided into four
     regions (the quadrants made by the median latitude and longitude). For
     every region and grid time one scale factor sqrt(D / chi-square(D)) is
     drawn, white in time and shared by the three components; every site's
     series, at unit robust spread, is multiplied with the factor of its
     region and brought to unit robust spread again (before offsets and the
     clip). With Gaussian noise the sites of a region then have Student
     tails with D degrees of freedom whose large values fall on the same
     grid times.
     Multiplicative noise at some sites (model B; `--b-fraction-h F_H`,
     `--b-fraction-u F_U`, or `--b-fraction-file` with the result file of
     scripts/lineA_additivity_diagnostic.py; default none): a fraction of
     the sites, drawn per realisation and separately for the horizontal and
     the vertical components (one uniform number per site, so the sites of
     the smaller fraction are among those of the larger), have Gaussian own
     noise, and their whole value, shared parts included, is multiplied at
     every grid time by its own scale factor sqrt(B / chi-square(B)), B =
     `--b-df` (8), drawn per site, component and grid time, before the
     scaling to unit robust spread. The other sites are those of the noise
     model chosen with `--noise`. In such noise a site's large values come
     with a large shared part only by chance, which the additive
     construction (heavy-tailed own noise added to a Gaussian shared part)
     does not give. With the file, the fraction per lag and class is 0 for
     `additive`, 1 for `multiplicative` and the upper bound of the mixture
     (`mix_fraction_upper`) for `mixed`; a lag or class without a fraction
     is refused. Fractions of 1 for both classes ("pure B") make a limit
     model (below); fractions of 0 give the noise without B, number for
     number.
  3. Thresholds: the `--percentiles` of each statistic, per neighbourhood
     kind, of the values of the first `--threshold-fields` realisations'
     real fields pooled (default 1, the first field only). With more than
     one field the thresholds vary less with the noise of a single field.
  4. Counts above each threshold (events, linked as in the network stage,
     and single detections) for the real field, for `--copies` N2 copies of
     it, and for as many oracle copies: the common-phase transform of the
     complete field, with the same phases as the N2 copy, gaps set
     afterwards. The oracle is what N2 would be if the completion were exact.
  5. Table: per lag, neighbourhood kind, statistic and percentile the ratio
     of the mean event count of the N2 copies to that of the real fields,
     the same against the oracle copies, each with a jackknife standard
     error over the realisations. A ratio of 1 means the N2 level is right;
     below 1 the copies have too few events and an excess of the real data
     over N2 is overstated by that factor. Rows `all` pool the four
     statistics.

Verdict per row
  ok            ratio N2/real at or above `--min-ratio` (0.7): the N2 event
                counts are to be divided by the ratio (`correction` = 1/ratio)
  no_reference  ratio below `--min-ratio`: no valid N2 reference there
  undetermined  fewer than `--min-count` real events in all realisations
                together, or fewer than two realisations
The same rule is applied to the single detections (columns
`real_detections`, `n2_over_real_detections` and its standard error,
`verdict_detections`, `correction_detections`). Linked events and detections
can disagree: copies with the right number of events can have too few
detections per event. The reference is right only where both ratios are.
A statistic that cannot be evaluated anywhere at a lag (no neighbourhood
with three valid sites, e.g. a small network at a long lag) has no row; it
is listed under `streams_without_values` in the JSON file.

Form of the copies: `--rescale` is passed to faultline.reference ("unit",
"original", "rank" = every site and component keeps its valid values
exactly, put back by rank after the phase step, or one of the three split
forms). In "split" and "split_censor" every value beyond +-3 is moved whole,
by a circular move within the site's valid times drawn for every site on its
own, and replaces the copy's value where it lands; the rest (the bulk) goes
through the phases as in "unit". The two differ in the bulk at the original
times of the moved values: "split" keeps the value clipped to +-3 there,
"split_censor" treats it as missing and fills it by the gap completion. In
"split_residual" what moves is the part of a value that the site's regional
neighbours do not explain, where that part is beyond 3 of its robust
standard deviations; it is added to what the neighbours explain in the copy
at the time it lands on (faultline.reference). "split_censor" and
"split_residual" are for N2 only (refused with `--reference n1`). The limit
and the kind of move are recorded as `split_limit` and `split_move` ("whole"
or "residual"). The oracle copies of "split_censor" and "split_residual" are
those of "split" (the complete field, clipped, through the same phases, with
the moved values of the field with gaps): an exact completion of a value
that the form removes on purpose is not defined, so n2_over_oracle of these
two forms contains the effect of the form as well as the error of the
completion.

One output directory holds one check: a run into a directory whose
`reference_check.json` was made with other settings (any of them: form of
the copies, noise, seed, numbers of realisations and copies, percentiles,
lags, injected events, ...) is refused, and nothing is written, unless
`--force` is given (the files are then replaced).

Gain of the copies from coherent events (`--inject-events N`, default 0 =
none). The noise has no events, so the table above cannot show how much of a
real coherent event comes back in the copies and raises the reference. With
this option every realisation is used a second time: N events are added to
the field, each at a site and a start time drawn uniformly, as the value
`--inject-height` (units of z) added to all three components of all sites
within `--inject-radius-km` of that site, the same at every one of
`--inject-duration-lags` x lag consecutive grid times (a box in space and
time; events that overlap add; the field is clipped again at the z limit).
The field with the events and copies of it (same seeds as the copies of the
field without) are counted with the same thresholds. `event_gain.csv` gives
per lag, neighbourhood kind, statistic and percentile the events of the
field and of the copies, each without and with the injected events, and the
gain of the copies as a fraction of the gain of the field, with a jackknife
standard error over the realisations. A fraction of 0 means the copies do
not notice the events; at 1 the reference rises by as much as the data, and
the events cannot be seen against it. The counts are of linked events, so
the measure compares forms of copies on the same fields and seeds; it is not
the probability of detecting an injected event. Where the gain of the field
is zero or negative (possible at the lower percentile: an injected box can
join noise events nearby into one linked event, so the count of linked
events need not rise) the fraction is not defined and is left empty (None
in the JSON file); its standard error is left empty also when the gain of
the field summed over all realisations but one is not positive for some
realisation. The first table is not changed by the option. No oracle copies
are made of the field with events.

Recall of the injected events (`--recall`, with `--inject-events`). The
gain above counts linked events and does not say whether an event would
still be found. The recall does: for every statistic and percentile, K is
the mean number of detections per field without events above the threshold
of that percentile. The level of the copies is the value that the pooled
detections of all copies exceed K times per copy (the smallest level at
which the copies give at most the field's false-alarm count; no level where
the copies do not have that many detections above the lowest percentile,
which is the floor of the stored detections). It is taken twice: from the
copies of the field without events and from the copies of the field with
events. An injected event is recalled at a level if the field with events
has a detection above it at one of the event's sites during the event; only
events with at least 3 valid sites (east component, first grid time of the
event) count.
`event_recall.csv` gives per lag, neighbourhood kind, statistic and
percentile (all but the lowest) K, the recall at the field's own threshold,
the two levels, the detections of the field without events above each level
as a fraction of K (`false_alarm_factor_*`: 1 for a reference at the right
level, above 1 where the level is too low), the two recalls and their
difference `recall_drop`, with jackknife standard errors over the
realisations, and `factor_ratio`, the false-alarm factor with events over
that without. `criterion` (events in the data must not raise the reference
enough to hide themselves):
  fail            the false-alarm factor with events is below 0.8 of the
                  factor without, or drop - 2 x its standard error > 0.02
  met             otherwise, if the drop is at most 0.02
  not_determined  otherwise: a drop above 0.02 that is not significant
  undetermined    a level does not exist, or no event counts
The rule is stored as the setting `recall_criterion`. Rows `all` are means over the statistics of a neighbourhood kind (the
false alarms summed). `--recall-events-series N1,N2,...` repeats the
injection, the copies and the rows for further numbers of events per field
(column `events_per_field`); the gain table belongs to `--inject-events`.
Without `--recall` nothing of this is computed, and with it the other
tables are unchanged.

Iterated reference (`--iterate`; N2 copies of the forms "unit" and
"split_residual"). A reference made from the data absorbs the data's own
events, in proportion to their number. With this option every set of copies
is made twice. The first pass is the usual one. Its level is the value that
the pooled detections of its copies exceed at the fraction 1 -
`--iterate-percentile`/100 (99.99) of the statistic's valid cells per copy
(the lowest of `--percentiles`, the floor of the stored detections, where
they are fewer). Every detection of the field above that level marks its
centre site and the members of its neighbourhood, at the grid times within
`--iterate-margin-lags` (0.5) lags of it, in all three components; these
values are set missing, the gap model is fitted again on the masked field,
and the copies of the second pass are made from it with the gaps of the
field (the masked values are filled by the completion). The N2 counts,
recall and gain use the second pass (the oracle copies are unchanged); the
first pass's level is never used for a detection. The share of the valid
values masked is stored per realisation (`iterate.masked_fraction`), and how
many first-pass levels fell to the floor
(`iterate.first_pass_levels_at_the_floor`). Without a detection above the
first-pass level nothing is masked and the copies are those of a single
pass.

Limit models. A check with `--regional-tail-df`, or with model B at all
sites of both classes, is marked `limit_model` in its settings. Heavy tails
that neighbouring sites share at the same times are outside the null of
every form of copy (the common phases make the shared part Gaussian, and the
split forms place large values independently per site), so the copies have
far too few extremes under this noise by construction. Pure model B is
outside the null of the copies as stated in the design (the part of a value
the neighbours do not explain is additive and independent of their values).
Both state a limit in numbers; they are not noise models under which the
level has to hold, and the collecting script leaves them out of the least
favourable model. A mixture of B with a fraction below 1 is a judged model.

Null and range. The level of the copies is a property of the stated null:
the bulk is correlated between sites as measured, and the part of a value
that the regional neighbours do not explain is independent from site to site
and of the neighbours' values at the same time (additive noise). The noise
models above test it: M1 (Gaussian), M2 (Student own noise), M5 (M2 with
offsets) and M7 (M2 with a fraction of sites following model B) are judged;
M6 and pure B are limit models. Which models the level was verified on, at
which lags, percentiles and densities of events, and where it fails, is
stated in docs/lineA_design.md, section 3.

Predictors of the gap model (`--gap-members regional|radius`, default
regional; decision D020): the gaps of an N2 copy are completed from the mean
of the valid members of the regional neighbourhood (12 members within
300 km), or, with `radius`, of all sites within 300 km, at most 60 members
(`reference.gap_members`). The setting is stored only when it is not the
default.

Normal scores (`--score site|pooled`, default none; faultline.scores,
decision D019). The statistics are computed on rank-based normal scores of
the field instead of its values: per site and component, clipped at 3
("site"), or with one map for all sites of a component, clipped at 4
("pooled"); ties get mid-ranks, gaps stay gaps, a site and component with
fewer than 30 valid values is not scored. Every field that enters a
statistic (the field, the copies, the oracle copies, the fields with
injected events, and the fields from which the thresholds are taken) is
scored on its own just before. The copies are made from the scored field
(the gap model is fitted on it) and are scored again; the oracle copies are
made from the complete field without scores, as without the option, and
scored after the gaps are set. Injected events are added to the values, not
to the scores. The recall counts the valid sites of an event in the scored
field. Not with `--iterate`. With `--score none` nothing changes, number for
number.

`--reference n1` checks the N1 copies instead (independent phases per site,
`reference.site_phase_arrays`; no gap completion). N1 removes every relation
between sites, so its ratio to the field says something about the copies
only when the noise has no part shared between sites: use it with
`--corr-share 0 --common-share 0`. The columns and count tables keep their
names: `n2` then stands for the N1 copies, and the oracle is the N1 copy of
the complete field (same phases, gaps set afterwards).

Output directory (default <run>/reference_check)
  reference_check.csv    the table
  reference_check.json   settings, seeds, thresholds, coverage and all counts
                         (events and detections, per realisation and copy)
  event_gain.csv         with `--inject-events`: the gain from injected events
  event_recall.csv       with `--recall`: the recall of the injected events
The files are rewritten after every lag.

Random numbers: the field of realisation r at a lag is drawn from the seed
list [seed, 4, r, lag]; copy k of it uses [seed, 5, r, k, lag] (and
[seed, 5, r, k, lag, round] in the gap completion); the offsets of
realisation r come from [seed, 6, r, lag], a stream of their own, so the
fields without offsets do not depend on the offset settings. In the split
forms the moves of copy k come from [seed, 8, r, k, lag]; the injected events
of realisation r come from [seed, 9, r, lag] (each number of events of a
series draws from the start of that stream); the regional scale factors of
realisation r come from [seed, 10, r, lag]; the sites of model B and then
their scale factors from [seed, 11, r, lag]. The copies of the field with
events use the seeds of the copies of the field without. The result depends
only on the settings, not on chunk sizes.

Memory: arrays of sites x grid times above 64 MB are temporary files under
<out>/tmp; one such array is held in memory while a component of the
synthetic field is made.

Example
  py scripts/lineA_reference_check.py --run D:\\Faultline\\tmp\\lineA_smoke\\d2 --realisations 8 --copies 4
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap
from scipy import signal, sparse
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from faultline import network_stage as ns  # noqa: E402
from faultline import reference as ref  # noqa: E402
from faultline import scores as sc  # noqa: E402
from faultline.lock import LOCK_MJD  # noqa: E402
import lineA_network_stage as net  # noqa: E402

CHECK_VERSION = "lineA-reference-check-0.6"
COMPONENTS = ns.COMPONENTS
IN_MEMORY_BYTES = 64e6
FIELD_STREAM = 4                  # seed lists [seed, 4, realisation, lag]
COPY_STREAM = 5                   # seed lists [seed, 5, realisation, copy, lag]
OFFSET_STREAM = 6                 # seed lists [seed, 6, realisation, lag]
MOVE_STREAM = 8                   # seed lists [seed, 8, realisation, copy, lag] (7 is used by the network stage)
INJECT_STREAM = 9                 # seed lists [seed, 9, realisation, lag]
REGION_STREAM = 10                # seed lists [seed, 10, realisation, lag]: scale factors shared by a region
B_STREAM = 11                     # seed lists [seed, 11, realisation, lag]: sites of model B and their scales
RECALL_MIN_SITES = 3              # an injected event counts for the recall with at least this many valid sites
RECALL_DROP = 0.02                # recall criterion: a drop beyond this by more than two standard errors fails
RECALL_FACTOR = 0.8               # recall criterion: false-alarm factor with events >= this x the factor without
RECALL_CRITERION = ("fail where drop - 2 se > 0.02 or false_alarm_factor_with_events < 0.8 x "
                    "false_alarm_factor_plain; not_determined where drop > 0.02 otherwise; met otherwise")
MA_SHARE = 0.7                    # share of the moving-average part of the noise in time
NODE_SPACING = 1.15               # spacing of the noise nodes in units of the correlation length
KERNEL_REACH = 3.0                # the kernel is cut at this many correlation lengths
LEVEL_CELLS = 4_000_000           # cells (sites x grid times) used for the thresholds


# ---------------------------------------------------------------------------
# arrays in memory or in temporary files
# ---------------------------------------------------------------------------

class Workspace:
    """Arrays of sites x grid times: in memory when small, else files under `tmp`."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.paths = []

    def array(self, name, shape, dtype=np.float32):
        if shape[0] * shape[1] * np.dtype(dtype).itemsize <= IN_MEMORY_BYTES:
            return np.empty(shape, dtype=dtype)
        os.makedirs(self.tmp, exist_ok=True)
        path = os.path.join(self.tmp, "check_%d_%s.npy" % (os.getpid(), name))
        self.paths.append(path)
        return open_memmap(path, mode="w+", dtype=dtype, shape=shape)

    def close(self):
        for p in self.paths:
            try:
                os.remove(p)
            except OSError:
                pass
        self.paths = []


# ---------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------

def site_mask(run, lag, sites, work, cols=1024):
    """Valid sites per grid time and component, from the station-stage output.

    A site is valid where one of its stations has a finite z and is not
    flagged descriptive for the component. Only the pattern of missing
    values is read. Returns three bool arrays (n_sites, n_times).
    """
    d = os.path.join(run, "lag%d" % lag)
    desc = np.load(os.path.join(d, "descriptive.npy"))
    n_st = len(sites.site_of_station)
    to_site = sparse.csr_matrix((np.ones(n_st, dtype=np.float32), (sites.site_of_station, np.arange(n_st))),
                                shape=(sites.n_sites, n_st))
    masks = []
    for c, comp in enumerate(COMPONENTS):
        z = np.load(os.path.join(d, "z_%s.npy" % comp), mmap_mode="r")
        if z.shape[0] != n_st or desc.shape != (n_st, 3):
            raise ValueError("lag %d: array shapes do not fit stations.csv" % lag)
        m = work.array("mask_%s" % comp, (sites.n_sites, z.shape[1]), dtype=bool)
        for t0 in range(0, z.shape[1], cols):
            v = np.isfinite(z[:, t0:t0 + cols]) & ~desc[:, c][:, None]
            m[:, t0:t0 + cols] = (to_site @ v.astype(np.float32)) > 0.5
        masks.append(m)
    return masks


def network_mask(network, lag, pas, n_sites, work, cols=1024):
    """Valid sites per grid time and component from the site-level fields of a network-stage output."""
    masks = []
    for comp in COMPONENTS:
        z = np.load(os.path.join(network, "lag%d" % lag, "z%s_%s.npy" % (pas, comp)), mmap_mode="r")
        if z.shape[0] != n_sites:
            raise ValueError("lag %d: the network output has %d sites, the run %d" % (lag, z.shape[0], n_sites))
        m = work.array("mask_%s" % comp, z.shape, dtype=bool)
        for t0 in range(0, z.shape[1], cols):
            m[:, t0:t0 + cols] = np.isfinite(z[:, t0:t0 + cols])
        masks.append(m)
    return masks


def coverage_summary(masks):
    n_sites, n_times = masks[0].shape
    out = {}
    for comp, m in zip(COMPONENTS, masks):
        per_site = np.zeros(n_sites, dtype=np.int64)
        for r0 in range(0, n_sites, 2048):
            per_site[r0:r0 + 2048] = np.asarray(m[r0:r0 + 2048]).sum(axis=1)
        have = per_site > 0
        frac = per_site[have] / max(n_times, 1)
        out[comp] = {"sites_with_data": int(have.sum()),
                     "valid_fraction_of_cells": float(per_site.sum() / max(n_sites * n_times, 1)),
                     "valid_fraction_per_site_median": float(np.median(frac)) if have.any() else None,
                     "sites_below_half_coverage": int((frac < 0.5).sum())}
    return out


# ---------------------------------------------------------------------------
# synthetic noise
# ---------------------------------------------------------------------------

def sphere_nodes(spacing_km):
    """Unit vectors of points spread evenly over the sphere (Fibonacci lattice),
    about `spacing_km` apart."""
    n = max(4, int(round(4.0 * np.pi * ns.EARTH_RADIUS_KM ** 2 / float(spacing_km) ** 2)))
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    lon = np.pi * (1.0 + 5.0 ** 0.5) * i
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    return np.column_stack([r * np.cos(lon), r * np.sin(lon), z])


def kernel_weights(xyz, length_km):
    """Sparse weights (n_sites, n_nodes) of a Gaussian kernel of width
    `length_km` on evenly spread nodes; every row has unit sum of squares, so
    white unit noise at the nodes gives unit variance at every site. Nodes
    that no site uses are left out."""
    nodes = sphere_nodes(NODE_SPACING * length_km)
    reach = float(ns.chord_of_km(KERNEL_REACH * length_km))
    d = cKDTree(xyz).sparse_distance_matrix(cKDTree(nodes), reach, output_type="coo_matrix")
    w = np.exp(-0.5 * (ns.km_of_chord(d.data) / float(length_km)) ** 2)
    used, col = np.unique(d.col, return_inverse=True)
    W = sparse.csr_matrix((w, (d.row, col)), shape=(len(xyz), len(used)))
    norm = np.sqrt(np.asarray(W.multiply(W).sum(axis=1)).ravel())
    if (norm == 0).any():
        raise ValueError("a site has no noise node within reach (correlation length too small)")
    return (sparse.diags(1.0 / norm) @ W).tocsc().astype(np.float32)


def coloured(n_rows, n_times, width, rng):
    """Unit-variance noise, coloured in time: a moving average over `width`
    grid times (share MA_SHARE) plus a first-order autoregressive series with
    an e-folding time of 2 * width grid times. Returns float64 (n_rows, n_times)."""
    width = max(1, int(width))
    rho = float(np.exp(-1.0 / (2.0 * width)))
    burn = int(20 * width) + 50
    a = rng.standard_normal((n_rows, n_times + width))
    cs = np.cumsum(a, axis=1)
    ma = (cs[:, width:] - cs[:, :-width]) / np.sqrt(width)
    b = rng.standard_normal((n_rows, n_times + burn))
    ar = signal.lfilter([1.0], [1.0, -rho], b, axis=1)[:, burn:] * np.sqrt(1.0 - rho ** 2)
    return np.sqrt(MA_SHARE) * ma + np.sqrt(1.0 - MA_SHARE) * ar


def add_offsets(x, width, rate, heights, rng):
    """Add offsets at single series to complete series, in place.

    x : float (n_series, n_times), one component of the field
    width : the lag in grid times; every lobe is `width` grid times wide
        (the script passes round(lag / grid step), so on a grid whose step
        does not divide the lag a lobe is not exactly one lag wide)
    rate : expected number of offsets per series and grid time
    heights : (lowest, highest) height of a lobe; drawn uniformly between them
    rng : numpy Generator used for nothing else

    An offset at the grid index t0 adds h to the grid times t0 - width ..
    t0 - 1 (the lobe before the offset time) and -h to t0 .. t0 + width - 1
    (the lobe after it); h is the height with a random sign. The offsets of
    a series are a Poisson process: their number is Poisson distributed with
    the mean rate x number of possible indices, and t0 is uniform over the
    indices at which a lobe touches the grid, -width + 1 .. n_times + width
    - 1, so that the first and the last grid times get as many lobes as the
    others. Lobes that overlap add. The series are independent of each
    other. All numbers are drawn at once, in the order: counts, indices,
    heights, signs. Returns the number of offsets.
    """
    n_series, n_times = x.shape
    width = max(1, int(width))
    low, high = -width + 1, n_times + width - 1
    counts = rng.poisson(float(rate) * (high - low + 1), n_series)
    series = np.repeat(np.arange(n_series), counts)
    t0 = rng.integers(low, high + 1, len(series))
    h = rng.uniform(float(heights[0]), float(heights[1]), len(series))
    h = np.where(rng.integers(0, 2, len(series)) == 1, h, -h)
    if len(series) == 0:
        return 0
    k = np.arange(width)
    rows = np.repeat(series, width)
    for cols, value in ((t0[:, None] - width + k, h), (t0[:, None] + k, -h)):
        cols = cols.ravel()
        inside = (cols >= 0) & (cols < n_times)
        np.add.at(x, (rows[inside], cols[inside]), np.repeat(value, width)[inside].astype(x.dtype))
    return int(len(series))


N_REGIONS = 4


def site_regions(xyz):
    """Region of every site for the noise with heavy tails shared by a region:
    the four quadrants made by the median latitude and the median longitude
    of the sites (0..3 = 2 x [latitude above the median] + [longitude above
    the median])."""
    xyz = np.asarray(xyz, dtype=np.float64)
    lat = np.degrees(np.arcsin(np.clip(xyz[:, 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    return ((lat > np.median(lat)).astype(np.int64) * 2 + (lon > np.median(lon)).astype(np.int64))


class NoiseModel:
    """The synthetic noise of one network: weights of the spatial parts and the settings."""

    def __init__(self, xyz, lengths_km, shares, common_share, noise="gaussian", student_df=3.0,
                 regional_tail_df=0.0, b_df=8.0):
        lengths_km = [float(x) for x in lengths_km]
        shares = [float(x) for x in shares]
        if len(lengths_km) != len(shares):
            raise ValueError("as many correlation lengths as shares are needed")
        own = 1.0 - sum(shares) - float(common_share)
        if min(shares + [float(common_share)]) < 0 or own <= 0:
            raise ValueError("the variance shares must be positive and leave a part for the site's own noise")
        if noise not in ("gaussian", "student"):
            raise ValueError("noise must be 'gaussian' or 'student'")
        if noise == "student" and student_df <= 2:
            raise ValueError("the Student distribution needs more than 2 degrees of freedom")
        self.xyz = np.asarray(xyz, dtype=np.float64)
        self.n_sites = len(self.xyz)
        self.weights = [kernel_weights(self.xyz, L) for L in lengths_km]
        self.shares, self.common_share, self.own_share = shares, float(common_share), own
        self.noise, self.student_df = noise, float(student_df)
        self.regional_tail_df = float(regional_tail_df)
        if self.regional_tail_df < 0:
            raise ValueError("the degrees of freedom of the regional scale factor must not be negative")
        self.region = site_regions(self.xyz)
        self.b_df = float(b_df)
        if self.b_df <= 2:
            raise ValueError("the scale factor of model B needs more than 2 degrees of freedom")

    def b_sites(self, fractions, rng):
        """Sites that follow model B in one realisation: dict class ("H", "U")
        -> bool (n_sites,). One uniform number u is drawn per site and shared
        by the classes; a site is B in a class where u < the fraction of that
        class, so with f_U <= f_H every B site of U is a B site of H."""
        u = rng.random(self.n_sites)
        return {cls: u < float(fractions[cls]) for cls in ("H", "U")}

    def regional_scale(self, n_times, rng):
        """Scale factors shared by the sites of a region: float32 (N_REGIONS,
        n_times), sqrt(df / chi-square(df)) drawn independently for every
        region and grid time (white in time); None when the model has none.
        One draw serves the three components of a realisation."""
        if self.regional_tail_df <= 0:
            return None
        df = self.regional_tail_df
        return np.sqrt(df / rng.chisquare(df, size=(N_REGIONS, int(n_times)))).astype(np.float32)

    def component(self, n_times, width, rng, rows=1000, cols=1024, offsets=None, regional=None, b_rows=None,
                  b_rng=None):
        """One component of the complete field: float32 (n_sites, n_times),
        unit robust spread per site, clipped at the z limit. The random
        numbers are drawn in blocks of `rows` series; `cols` only limits the
        size of intermediate arrays.

        offsets : None, or (rate per grid time, (lowest, highest) height,
        Generator): offsets at single sites (`add_offsets`, lobes `width`
        grid times wide), added after the scaling and before the clip. They
        use their own Generator, so `rng` is left as without them.
        regional : None, or the factors of `regional_scale`: every site's
        series, at unit robust spread, is multiplied with the factor of its
        region and brought to unit robust spread again (before the offsets
        and the clip).
        b_rows : None, or bool (n_sites,): the sites that follow model B in
        this component. Their own noise stays Gaussian (with Student noise
        the factors are still drawn from `rng` for every site and not
        applied to these, so the other sites get the numbers they get
        without model B), and their whole series, shared parts included, is
        multiplied by sqrt(b_df / chi-square(b_df)), drawn from `b_rng` for
        every such site and grid time, before the scaling to unit robust
        spread."""
        x = np.zeros((self.n_sites, n_times), dtype=np.float32)
        b = None if b_rows is None or not np.any(b_rows) else np.asarray(b_rows, dtype=bool)
        for r0 in range(0, self.n_sites, rows):                 # own noise
            r1 = min(r0 + rows, self.n_sites)
            g = coloured(r1 - r0, n_times, width, rng)
            if self.noise == "student":
                df = self.student_df
                scale = np.sqrt(df / rng.chisquare(df, size=g.shape)) * np.sqrt((df - 2.0) / df)
                if b is not None:
                    scale[b[r0:r1]] = 1.0
                g *= scale
            x[r0:r1] = np.sqrt(self.own_share) * g
        for W, share in zip(self.weights, self.shares):         # spatially correlated parts
            for c0 in range(0, W.shape[1], rows):
                g = (np.sqrt(share) * coloured(min(rows, W.shape[1] - c0), n_times, width, rng)).astype(np.float32)
                block = W[:, c0:c0 + rows].tocsr()
                for t0 in range(0, n_times, cols):
                    x[:, t0:t0 + cols] += block @ g[:, t0:t0 + cols]
        if self.common_share > 0:                               # common mode
            g = np.sqrt(self.common_share) * coloured(3, n_times, width, rng)
            for t0 in range(0, n_times, cols):
                x[:, t0:t0 + cols] += (self.xyz @ g[:, t0:t0 + cols]).astype(np.float32)
        if b is not None:                                       # model B: the whole series scaled
            for r0 in range(0, self.n_sites, rows):
                sel = np.nonzero(b[r0:r0 + rows])[0] + r0
                if len(sel):
                    x[sel] *= np.sqrt(self.b_df / b_rng.chisquare(self.b_df, size=(len(sel), n_times))
                                      ).astype(np.float32)
        for r0 in range(0, self.n_sites, rows):
            sd = ref.robust_sd_rows(x[r0:r0 + rows])
            x[r0:r0 + rows] /= np.where(sd > 0, sd, 1.0)[:, None].astype(np.float32)
        if regional is not None:
            for r0 in range(0, self.n_sites, rows):
                block = x[r0:r0 + rows] * regional[self.region[r0:r0 + rows]]
                sd = ref.robust_sd_rows(block)
                x[r0:r0 + rows] = block / np.where(sd > 0, sd, 1.0)[:, None].astype(np.float32)
        if offsets is not None:
            add_offsets(x, width, *offsets)
        np.clip(x, -ns.Z_CLIP, ns.Z_CLIP, out=x)
        return x


# ---------------------------------------------------------------------------
# thresholds and counts
# ---------------------------------------------------------------------------

def percentile_levels(field, neighbourhoods, percentiles, max_cells=LEVEL_CELLS, cols=64):
    """Thresholds at the given percentiles of every statistic, per neighbourhood
    kind, from evenly spaced grid times of the field (all of them when the
    field has at most `max_cells` cells). Returns kind -> statistic -> array;
    a statistic that has no value anywhere (no neighbourhood with enough
    valid sites) is left out."""
    return levels_of_values([percentile_values(field, neighbourhoods, max_cells, cols)], percentiles)


def percentile_values(field, neighbourhoods, max_cells=LEVEL_CELLS, cols=64):
    """The values of every statistic at evenly spaced grid times of a field
    (`percentile_levels`): kind -> statistic -> float32 array."""
    n_sites, n_times = field[0].shape
    n_cols = int(min(n_times, max(200, max_cells // max(n_sites, 1))))
    pick = np.unique(np.linspace(0, n_times - 1, n_cols).astype(np.int64))
    out = {}
    for kind, nb in neighbourhoods.items():
        values = {s: [] for s in ns.STATISTICS}
        for c0 in range(0, len(pick), cols):
            cc = pick[c0:c0 + cols]
            d = ns.coherence_dense(*[np.asarray(f[:, cc], dtype=np.float32) for f in field], nb.members)
            for s in ns.STATISTICS:
                v = d[s].ravel()
                values[s].append(v[np.isfinite(v)].astype(np.float32))
        out[kind] = {s: np.concatenate(v) for s, v in values.items()}
    return out


def levels_of_values(values, percentiles):
    """Thresholds from the values of one or more fields pooled (a list of
    the results of `percentile_values`): kind -> statistic -> strictly
    increasing array; statistics without a value are left out."""
    levels = {}
    for kind in values[0]:
        levels[kind] = {}
        for s in ns.STATISTICS:
            v = np.concatenate([d[kind][s] for d in values])
            if len(v) == 0:
                continue
            lev = np.percentile(v.astype(np.float64), percentiles)
            levels[kind][s] = np.maximum.accumulate(lev + 1e-9 * np.arange(len(lev)))   # strictly increasing
    return levels


def count_field(field, neighbourhoods, levels, grid, lag, chunk=None, tables_out=None):
    """Events and detections above every threshold, per stream.

    Returns stream -> int array (2, n_levels): row 0 events (detections
    linked as in the network stage), row 1 detections. tables_out : None, or
    a dict that receives stream -> table of the detections above the lowest
    threshold (`network_stage.detect_field`).
    """
    out = {}
    for kind, nb in neighbourhoods.items():
        if not levels[kind]:
            continue
        tables, _ = ns.detect_field(ns.ArrayField(*field), {kind: nb}, levels[kind], chunk, 10 ** 12)
        for stream, t in tables.items():
            thr = levels[kind][t["stat"]]
            if tables_out is not None:
                tables_out[stream] = t
            events = ns.event_count_curve(t, nb.members, grid, lag, thr)
            detections = [int((t["value"] > x).sum()) for x in thr]
            out[stream] = np.array([events, detections], dtype=np.int64)
    return out


def jackknife_ratio(num, den):
    """Ratio sum(num) / sum(den) over realisations with its jackknife standard error.

    num, den : (n_realisations,). Returns (ratio, standard error); the ratio
    is NaN where sum(den) is not positive (zero, or negative, which a gain
    from injected events can be), the error also with fewer than two
    realisations or where the sum of den over all realisations but one is
    not positive for some realisation. NaN is written as an empty cell and as
    null (None) in the JSON file.
    """
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    n = len(num)
    ratio = num.sum() / den.sum() if den.sum() > 0 else float("nan")
    if n < 2:
        return ratio, float("nan")
    rest_num, rest_den = num.sum() - num, den.sum() - den
    if (rest_den <= 0).any():
        return ratio, float("nan")
    part = rest_num / rest_den
    return ratio, float(np.sqrt((n - 1.0) / n * ((part - part.mean()) ** 2).sum()))


def table_rows(lag, counts, percentiles, min_ratio, min_count):
    """Rows of the table of one lag.

    counts : kind of field ("real", "n2", "oracle") -> stream -> array
        (n_realisations, 2, n_levels); for the copies the mean over the copies
        of a realisation.
    """
    rows = []
    streams = sorted(counts["real"])
    for kind in ns.NEIGHBOURHOODS:
        groups = [(s[len(kind) + 1:], [s]) for s in streams if s.startswith(kind + "_")]
        groups.append(("all", [s for s in streams if s.startswith(kind + "_")]))
        for stat, members in groups:
            if not members:
                continue
            for q, pct in enumerate(percentiles):
                real, n2, oracle = (sum(counts[k][s][:, :, q] for s in members) for k in ("real", "n2", "oracle"))
                ratio, se = jackknife_ratio(n2[:, 0], real[:, 0])
                ratio_o, se_o = jackknife_ratio(n2[:, 0], oracle[:, 0])
                oracle_real, _ = jackknife_ratio(oracle[:, 0], real[:, 0])
                ratio_d, se_d = jackknife_ratio(n2[:, 1], real[:, 1])
                ratio_od, _ = jackknife_ratio(n2[:, 1], oracle[:, 1])
                n_real, n_real_d = float(real[:, 0].sum()), float(real[:, 1].sum())
                verdict, correction = verdict_of(ratio, n_real, len(real), min_ratio, min_count)
                verdict_d, correction_d = verdict_of(ratio_d, n_real_d, len(real), min_ratio, min_count)
                rows.append({"lag": int(lag), "neighbourhood": kind, "statistic": stat, "percentile": float(pct),
                             "real_events": n_real, "n2_over_real": ratio, "n2_over_real_se": se,
                             "n2_over_oracle": ratio_o, "n2_over_oracle_se": se_o,
                             "oracle_over_real": oracle_real, "n2_over_real_detections": ratio_d,
                             "n2_over_oracle_detections": ratio_od, "verdict": verdict, "correction": correction,
                             "real_detections": n_real_d, "n2_over_real_detections_se": se_d,
                             "verdict_detections": verdict_d, "correction_detections": correction_d})
    return rows


def verdict_of(ratio, n_real, n_realisations, min_ratio, min_count):
    """Verdict and correction of one ratio copies/field (see the docstring of the module)."""
    if n_realisations < 2 or n_real < min_count or not np.isfinite(ratio) or ratio <= 0:
        return "undetermined", float("nan")
    if ratio < min_ratio:
        return "no_reference", float("nan")
    return "ok", 1.0 / ratio


COLUMNS = ("lag", "neighbourhood", "statistic", "percentile", "real_events", "n2_over_real", "n2_over_real_se",
           "n2_over_oracle", "n2_over_oracle_se", "oracle_over_real", "n2_over_real_detections",
           "n2_over_oracle_detections", "verdict", "correction", "real_detections", "n2_over_real_detections_se",
           "verdict_detections", "correction_detections")


def json_ready(o):
    """Copy of nested lists and dicts with None for floats that are not finite."""
    if isinstance(o, dict):
        return {k: json_ready(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_ready(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def write_table(path, rows, columns=COLUMNS):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:                                          # four digits, the percentile in full (99.999)
            w.writerow(["" if isinstance(r[k], float) and not np.isfinite(r[k])
                        else (("%.10g" if k == "percentile" else "%.4g") % r[k] if isinstance(r[k], float) else r[k])
                        for k in columns])
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# injected coherent events
# ---------------------------------------------------------------------------

def draw_events(n_events, n_sites, n_times, duration, rng):
    """Centre sites and first grid times of `n_events` events, both uniform:
    the site over all sites, the first time over the times at which the
    whole duration fits into the grid. Returns two int arrays; all sites are
    drawn before all times."""
    site = rng.integers(0, n_sites, int(n_events))
    start = rng.integers(0, max(1, n_times - int(duration) + 1), int(n_events))
    return site, start


def event_sites(xyz, site, radius_km):
    """The sites of every event: sorted indices of the sites within
    `radius_km` of the centre site (the centre included), one array per event."""
    xyz = np.asarray(xyz, dtype=np.float64)
    tree = cKDTree(xyz)
    reach = float(ns.chord_of_km(radius_km))
    return [np.sort(np.asarray(tree.query_ball_point(xyz[i], reach), dtype=np.int64))
            for i in np.asarray(site).tolist()]


def inject_events(field, xyz, site, start, duration, radius_km, height):
    """Add coherent events to a field, in place.

    field : three float32 arrays (n_sites, n_times), NaN where missing
    xyz : unit vectors of the sites; site, start : from `draw_events`
    Every event adds `height` to the three components of all sites within
    `radius_km` of its centre site (the centre included) at the grid times
    start .. start + duration - 1. Missing values stay missing, events that
    overlap add, and the field is clipped at the z limit again. Returns the
    number of valid values that were changed, per component.
    """
    changed = [0, 0, 0]
    n_times = field[0].shape[1]
    for rows, t0 in zip(event_sites(xyz, site, radius_km), np.asarray(start).tolist()):
        t1 = min(t0 + int(duration), n_times)
        for c in range(3):
            block = np.asarray(field[c][rows, t0:t1], dtype=np.float32) + np.float32(height)
            field[c][rows, t0:t1] = np.clip(block, -ns.Z_CLIP, ns.Z_CLIP)
            changed[c] += int(np.isfinite(block).sum())
    return changed


GAIN_COLUMNS = ("lag", "neighbourhood", "statistic", "percentile", "field_events", "field_events_injected",
                "copy_events", "copy_events_injected", "gain_field", "gain_copies", "gain_copies_over_gain_field",
                "gain_ratio_se")


def gain_rows(lag, plain, injected, percentiles):
    """Rows of the table of the gain from injected events, one lag.

    plain, injected : kind of field ("real", "n2") -> stream -> array
        (n_realisations, 2, n_levels), for the copies the mean over the
        copies of a realisation; the fields without and with the events.
    The event counts are sums over the realisations. The gain is the count
    with the events minus the count without; the ratio of the two gains has
    a jackknife standard error over the realisations. The ratio is NaN where
    the gain of the field is not positive (`jackknife_ratio`), its error also
    where a sum over all realisations but one is not positive.
    """
    rows = []
    streams = sorted(plain["real"])
    for kind in ns.NEIGHBOURHOODS:
        groups = [(s[len(kind) + 1:], [s]) for s in streams if s.startswith(kind + "_")]
        groups.append(("all", [s for s in streams if s.startswith(kind + "_")]))
        for stat, members in groups:
            if not members:
                continue
            for q, pct in enumerate(percentiles):
                f0, c0 = (sum(plain[k][s][:, 0, q] for s in members) for k in ("real", "n2"))
                f1, c1 = (sum(injected[k][s][:, 0, q] for s in members) for k in ("real", "n2"))
                ratio, se = jackknife_ratio(c1 - c0, f1 - f0)
                rows.append({"lag": int(lag), "neighbourhood": kind, "statistic": stat, "percentile": float(pct),
                             "field_events": float(f0.sum()), "field_events_injected": float(f1.sum()),
                             "copy_events": float(c0.sum()), "copy_events_injected": float(c1.sum()),
                             "gain_field": float((f1 - f0).sum()), "gain_copies": float((c1 - c0).sum()),
                             "gain_copies_over_gain_field": ratio, "gain_ratio_se": se})
    return rows


# ---------------------------------------------------------------------------
# recall of injected events at the level of the copies
# ---------------------------------------------------------------------------

RECALL_COLUMNS = ("lag", "neighbourhood", "statistic", "percentile", "events_per_field", "events_used",
                  "false_alarms_per_field", "recall_field_level", "level_plain", "level_with_events",
                  "false_alarm_factor_plain", "false_alarm_factor_with_events", "recall_plain", "recall_plain_se",
                  "recall_with_events", "recall_with_events_se", "recall_drop", "recall_drop_se", "factor_ratio",
                  "criterion")


def event_maxima(tables, sites_of_events, start, duration):
    """Largest detection value of every stream inside the box of every event.

    tables : stream -> table of `detect_field` (of the field with the events)
    Returns stream -> float array (n_events,): the largest value among the
    detections whose centre site is one of the event's sites and whose grid
    time is start .. start + duration - 1; -inf where there is none.
    """
    out = {}
    for stream, t in tables.items():
        best = np.full(len(sites_of_events), -np.inf)
        for i, (rows, t0) in enumerate(zip(sites_of_events, np.asarray(start).tolist())):
            inside = (t["t"] >= t0) & (t["t"] < t0 + int(duration))
            if inside.any():
                inside &= np.isin(t["site"], rows)
                if inside.any():
                    best[i] = float(t["value"][inside].max())
        out[stream] = best
    return out


def level_of_copies(values, owner, count_per_field, n_fields, leave_out=None):
    """The level at which copies give `count_per_field` detections per field.

    values : detection values of all copies of all realisations, sorted
        downwards; owner : the realisation of each; n_fields : number of
        copies pooled (realisations x copies), after leaving one realisation
        out if `leave_out` is given
    Returns the value at the (0-based) index floor(count_per_field x
    n_fields) of the sorted values: the smallest level at which the mean
    number of detections per copy is at most `count_per_field`. NaN when the
    copies do not have that many detections above the floor.
    """
    if leave_out is not None:
        values = values[owner != leave_out]
    k = int(np.floor(count_per_field * n_fields))
    return float(values[k]) if k < len(values) else float("nan")


def recall_of_stream(level, plain, copies_plain, copies_events, maxima, used, n_copies):
    """Recall of the injected events in one stream at one percentile.

    level : the threshold of the percentile (from the first field without events)
    plain : list over realisations of the detection values of the field
        without events
    copies_plain, copies_events : (values sorted downwards, realisation of
        each) of the copies of the field without and with the events
    maxima : list over realisations of the largest detection value inside
        each event's box (field with events); used : the same shape, True for
        the events that count
    Returns a dict: K (detections of the field without events above `level`,
    mean per realisation), the recall at `level`, the two levels of the
    copies, the number of detections of the field without events above each
    as a fraction of K, the two recalls and their difference, each with a
    jackknife standard error over the realisations.
    """
    n = len(plain)

    def measure(leave_out=None):
        keep = [r for r in range(n) if r != leave_out]
        K = float(np.mean([(plain[r] > level).sum() for r in keep]))
        hit = np.concatenate([maxima[r][used[r]] for r in keep])
        res = {"K": K, "events_used": len(hit),
               "recall_field_level": float((hit > level).mean()) if len(hit) else float("nan")}
        for tag, (values, owner) in (("plain", copies_plain), ("with_events", copies_events)):
            T = level_of_copies(values, owner, K, len(keep) * n_copies, leave_out)
            res["level_" + tag] = T
            ok = np.isfinite(T) and len(hit) > 0
            res["recall_" + tag] = float((hit > T).mean()) if ok else float("nan")
            res["factor_" + tag] = (float(np.mean([(plain[r] > T).sum() for r in keep])) / K
                                    if np.isfinite(T) and K > 0 else float("nan"))
        res["drop"] = res["recall_plain"] - res["recall_with_events"]
        return res

    out = measure()
    out["parts"] = [measure(r) for r in range(n)] if n > 1 else []
    out.update(_jackknife_se(out["parts"]))
    return out


def _jackknife_se(parts):
    """Jackknife standard errors of the recalls and of their difference from
    the estimates with one realisation left out (NaN with fewer than two, or
    where one of them is not defined)."""
    n, out = len(parts), {}
    for key in ("recall_plain", "recall_with_events", "drop"):
        v = np.array([p[key] for p in parts], dtype=np.float64)
        out[key + "_se"] = (float(np.sqrt((n - 1.0) / n * ((v - v.mean()) ** 2).sum()))
                            if n > 1 and np.isfinite(v).all() else float("nan"))
    return out


def pooled(values):
    """values : list over realisations of lists over copies of value arrays.
    Returns (all values sorted downwards, the realisation of each)."""
    owner = np.concatenate([np.full(len(v), r, dtype=np.int64) for r, lst in enumerate(values) for v in lst]
                           or [np.zeros(0, dtype=np.int64)])
    allv = np.concatenate([v for lst in values for v in lst] or [np.zeros(0, dtype=np.float32)])
    order = np.argsort(-allv, kind="stable")
    return allv[order], owner[order]


def recall_rows(lag, levels, percentiles, kept, n_events, n_copies):
    """Rows of the recall table of one lag and one number of events per field.

    levels : kind -> statistic -> thresholds; kept : dict with, per stream,
        "plain" [realisation] values, "copies_plain" and "copies_events"
        [realisation][copy] values, "maxima" [realisation] (n_events,), and
        "valid" [realisation] (n_events,) number of valid sites of each event
    The lowest percentile is the floor of the detections and has no row. The
    row `all` of a neighbourhood kind is the mean over its statistics of the
    recalls and factors (the false alarms per field are summed, the levels
    left empty); its standard errors come from the same jackknife, applied to
    the mean.
    """
    rows = []
    used = [v >= RECALL_MIN_SITES for v in kept["valid"]]
    for kind in ns.NEIGHBOURHOODS:
        streams = [s for s in sorted(kept["plain"]) if s.startswith(kind + "_")]
        if not streams:
            continue
        pools = {s: (pooled(kept["copies_plain"][s]), pooled(kept["copies_events"][s])) for s in streams}
        for q, pct in enumerate(percentiles):
            if q == 0:
                continue
            got = []
            for s in streams:
                res = recall_of_stream(float(levels[kind][s[len(kind) + 1:]][q]), kept["plain"][s], pools[s][0],
                                       pools[s][1], kept["maxima"][s], used, n_copies)
                got.append(res)
                rows.append(_recall_row(lag, kind, s[len(kind) + 1:], pct, n_events, res))
            keys = ("recall_field_level", "recall_plain", "recall_with_events", "drop", "factor_plain",
                    "factor_with_events")
            mean = {"K": float(np.sum([g["K"] for g in got])), "events_used": got[0]["events_used"],
                    "level_plain": float("nan"), "level_with_events": float("nan")}
            mean.update({key: float(np.mean([g[key] for g in got])) for key in keys})
            mean.update(_jackknife_se([{key: float(np.mean([g["parts"][r][key] for g in got])) for key in keys}
                                       for r in range(len(got[0]["parts"]))]))
            rows.append(_recall_row(lag, kind, "all", pct, n_events, mean))
    return rows


def recall_criterion(drop, se, factor_plain, factor_with_events, events_used=1):
    """Criterion (b) for one row (RECALL_CRITERION):
    fail            drop - 2 se > RECALL_DROP (a drop beyond the allowance that
                    two standard errors do not cover), or a false-alarm factor
                    with events below RECALL_FACTOR x the factor without (the
                    events raise the level of the copies too much)
    not_determined  drop > RECALL_DROP but within two standard errors of it (or
                    without a standard error)
    met             otherwise
    undetermined    no drop (no level of the copies), or no event counted
    """
    if not np.isfinite(drop) or events_used < 1:
        return "undetermined"
    if np.isfinite(factor_plain) and np.isfinite(factor_with_events) and             factor_with_events < RECALL_FACTOR * factor_plain:
        return "fail"
    if drop <= RECALL_DROP:
        return "met"
    if np.isfinite(se) and drop - 2.0 * se > RECALL_DROP:
        return "fail"
    return "not_determined"


def _recall_row(lag, kind, stat, pct, n_events, res):
    drop, se = res["drop"], res["drop_se"]
    criterion = recall_criterion(drop, se, res["factor_plain"], res["factor_with_events"], res["events_used"])
    fp, fe = res["factor_plain"], res["factor_with_events"]
    return {"lag": int(lag), "neighbourhood": kind, "statistic": stat, "percentile": float(pct),
            "events_per_field": int(n_events), "events_used": int(res["events_used"]),
            "false_alarms_per_field": res["K"], "recall_field_level": res["recall_field_level"],
            "level_plain": res["level_plain"], "level_with_events": res["level_with_events"],
            "false_alarm_factor_plain": res["factor_plain"],
            "false_alarm_factor_with_events": res["factor_with_events"],
            "recall_plain": res["recall_plain"], "recall_plain_se": res["recall_plain_se"],
            "recall_with_events": res["recall_with_events"], "recall_with_events_se": res["recall_with_events_se"],
            "recall_drop": drop, "recall_drop_se": se,
            "factor_ratio": fe / fp if np.isfinite(fp) and np.isfinite(fe) and fp > 0 else float("nan"),
            "criterion": criterion}


# ---------------------------------------------------------------------------
# iterated reference
# ---------------------------------------------------------------------------

def statistic_cells(field, neighbourhoods, cols=64):
    """Number of defined (finite) values of every statistic in a field:
    stream -> int. It depends only on the pattern of missing values."""
    n_times = field[0].shape[1]
    out = {}
    for kind, nb in neighbourhoods.items():
        cells = {s: 0 for s in ns.STATISTICS}
        for t0 in range(0, n_times, cols):
            d = ns.coherence_dense(*[np.asarray(f[:, t0:t0 + cols], dtype=np.float32) for f in field], nb.members)
            for s in ns.STATISTICS:
                cells[s] += int(np.isfinite(d[s]).sum())
        out.update({"%s_%s" % (kind, s): n for s, n in cells.items() if n > 0})
    return out


def first_pass_levels(copy_values, cells, percentile, n_copies, floors):
    """Levels of the first pass of the iterated reference: stream -> level.

    copy_values : stream -> list over the first-pass copies of a field of the
        values of their detections (all above the floor of the stream)
    cells : stream -> number of defined values of the statistic per field
        (`statistic_cells`); floors : stream -> the floor of the detections
    The level of a stream is the `percentile` of the statistic in the
    first-pass copies: the value at the (0-based) index floor((1 - p / 100)
    x cells x n_copies) of their pooled detections sorted downwards; the
    floor where they have fewer detections than that.
    """
    out = {}
    for stream, floor in floors.items():
        lst = copy_values.get(stream, [])
        v = np.sort(np.concatenate(lst) if lst else np.zeros(0, dtype=np.float32))[::-1]
        k = int(np.floor((100.0 - percentile) * cells.get(stream, 0) * n_copies / 100.0 + 1e-9))
        out[stream] = float(v[k]) if k < len(v) else float(floor)
    return out


def detection_mask(tables, first_levels, neighbourhoods, margin, shape):
    """Where the iterated reference masks a field: bool (n_sites, n_times).

    tables : stream -> detections of the field (`network_stage.detect_field`)
    For every detection above the first-pass level of its stream: the sites
    of the neighbourhood that made it (its members and its centre site), at
    the grid times t - margin .. t + margin (cut at the ends of the grid).
    """
    hit = np.zeros(shape, dtype=bool)
    n_times = shape[1]
    for stream, t in tables.items():
        sel = np.asarray(t["value"]) > first_levels[stream]
        if not sel.any():
            continue
        centre = np.asarray(t["site"], dtype=np.int64)[sel]
        members = np.asarray(neighbourhoods[t["neighbourhood"]].members)[centre].astype(np.int64)
        sites = np.column_stack([centre, members])
        times = np.asarray(t["t"], dtype=np.int64)[sel]
        keep = sites >= 0
        rr = sites[keep]
        tt = np.broadcast_to(times[:, None], sites.shape)[keep]
        for dt in range(-int(margin), int(margin) + 1):
            hit[rr, np.clip(tt + dt, 0, n_times - 1)] = True
    return hit


def mask_field(field, hit, out, rows=2048):
    """out = field with NaN where `hit` is True, in all three components.
    Returns the number of valid values set missing, summed over the components."""
    n = 0
    for c in range(3):
        for r0 in range(0, hit.shape[0], rows):
            f = np.asarray(field[c][r0:r0 + rows])
            h = hit[r0:r0 + rows]
            n += int((h & ~np.isnan(f)).sum())
            out[c][r0:r0 + rows] = np.where(h, np.float32(np.nan), f)
    return n


# ---------------------------------------------------------------------------
# model B from the additivity diagnostic
# ---------------------------------------------------------------------------

def b_fractions_from_file(path, lags):
    """Fractions of model-B sites per lag and component class from the
    result file of the additivity diagnostic (`lineA_additivity_diagnostic.py
    judge`): lag -> {"H": f, "U": f}. A class judged "additive" gives 0,
    "multiplicative" 1, "mixed" its `mix_fraction_upper`; a lag that is not
    in the file, or a mixed class without a fraction, is refused (ValueError)."""
    with open(path, encoding="utf-8") as f:
        result = json.load(f)
    out = {}
    for lag in lags:
        entry = result.get(str(int(lag)))
        if not entry or "class" not in entry:
            raise ValueError("lag %d is not judged in %s" % (lag, path))
        out[int(lag)] = {}
        for cls in ("H", "U"):
            judged = entry["class"].get(cls) or {}
            kind = judged.get("class")
            if kind == "additive":
                out[int(lag)][cls] = 0.0
            elif kind == "multiplicative":
                out[int(lag)][cls] = 1.0
            elif kind == "mixed" and judged.get("mix_fraction_upper") is not None:
                out[int(lag)][cls] = float(min(1.0, max(0.0, judged["mix_fraction_upper"])))
            else:
                raise ValueError("lag %d, class %s: no fraction of model B in %s (class %r)" % (lag, cls, path, kind))
    return out


# ---------------------------------------------------------------------------
# one lag
# ---------------------------------------------------------------------------

def check_lag(run, lag, sites, neighbourhoods, model, settings, work, masks=None):
    """The check of one lag; returns its entry of reference_check.json (with the rows)."""
    t_start = time.perf_counter()
    grid = np.load(os.path.join(run, "lag%d" % lag, "grid.npy")).astype(np.int64)
    if len(grid) and grid.max() >= LOCK_MJD:
        raise RuntimeError("lag %d: grid reaches the data lock (2019-01-01); refusing to run" % lag)
    if masks is None:
        if settings["network"]:
            masks = network_mask(settings["network"], lag, settings["pass"], sites.n_sites, work)
        else:
            masks = site_mask(run, lag, sites, work)
    n_times = len(grid)
    if masks[0].shape != (sites.n_sites, n_times):
        raise ValueError("lag %d: the mask does not fit sites and grid" % lag)
    step = int(grid[1] - grid[0]) if n_times > 1 else 1
    width = max(1, int(round(lag / step)))
    shape = (sites.n_sites, n_times)
    full = [work.array("full_%s" % c, shape) for c in COMPONENTS]
    real = [work.array("real_%s" % c, shape) for c in COMPONENTS]
    copy = [work.array("copy_%s" % c, shape) for c in COMPONENTS]
    iterate = bool(settings.get("iterate", False))
    masked = [work.array("masked_%s" % c, shape) for c in COMPONENTS] if iterate else None
    score = settings.get("score", "none")
    scoring = score != "none"
    if scoring and iterate:
        raise ValueError("normal scores are not combined with the iterated reference")
    scored_view = [work.array("scored_%s" % c, shape) for c in COMPONENTS] if scoring else None
    scored_real = [work.array("scored_real_%s" % c, shape) for c in COMPONENTS] if scoring else None

    gap_nb = ref.gap_members(sites.xyz, neighbourhoods["regional"].members,
                             settings.get("gap_members", "regional"))   # predictors of the gap model

    def view(field):
        """What the statistics see: the field, or its normal scores (written into `scored_view`)."""
        return sc.normal_scores(field, score, out=scored_view) if scoring else field
    n1 = settings.get("reference", "n2") == "n1"
    completion = settings["rounds"] > 0 and not n1
    residual_form = settings["rescale"] == "split_residual"
    scratch = work.array("scratch", shape) if completion or residual_form else None
    percentiles = settings["percentiles"]
    seed = settings["seed"]
    offset_rate = float(settings.get("offset_rate_per_year", 0.0)) * step / ref.DAYS_PER_YEAR   # per grid time
    rescale = settings["rescale"]
    split = rescale in ref.SPLIT_FORMS
    oracle_form = "split" if rescale in ref.N2_ONLY_FORMS else rescale   # see the docstring of the module
    n_inject = int(settings.get("inject_events", 0))
    recall = bool(settings.get("recall", False)) and n_inject > 0
    densities = [n_inject] + [int(x) for x in settings.get("recall_events_series", [])] if recall else []
    kept = {d: {k: {} for k in ("plain", "copies_plain", "copies_events", "maxima")} for d in densities}
    for d in densities:
        kept[d]["valid"] = []
    duration = min(n_times, max(1, int(round(float(settings.get("inject_duration_lags", 1.0)) * width))))
    levels = None
    b_fraction = (settings.get("b_fraction") or {}).get(str(int(lag)), {"H": 0.0, "U": 0.0})
    b_used = b_fraction["H"] > 0 or b_fraction["U"] > 0
    margin = int(round(float(settings.get("iterate_margin_lags") or 0.0) * width))
    cells, floors = None, None
    at_floor = [0, 0]                                           # first-pass levels at the floor, of all levels
    masked_fraction = {"plain": [], "with_events": {str(d): [] for d in ([n_inject] + densities[1:])}}
    acc = {k: {} for k in ("real", "n2", "oracle")}
    acc_injected = {k: {} for k in ("real", "n2")}
    injected_values = []

    def count(field, tables=None):
        return count_field(view(field), neighbourhoods, levels, grid, lag, settings["chunk"], tables)

    def values_of(tables):
        return {stream: np.sort(t["value"]) for stream, t in tables.items()}

    def detections_of(field):
        tables = {}
        for kind, nb in neighbourhoods.items():
            if levels[kind]:
                tables.update(ns.detect_field(ns.ArrayField(*field), {kind: nb}, levels[kind], settings["chunk"],
                                              10 ** 12)[0])
        return tables

    def first_pass(r, field_tables):
        """The first pass of the iterated reference: copies of `real` as in the single pass, their
        levels at the percentile of the option, and `masked` = `real` with the detections of the
        field above them masked. Returns the fraction of the valid values masked."""
        gap_model = ref.fit_gap_model(real, gap_nb, scratch=scratch,
                                      **ref.gap_model_settings(rescale))
        values = {}
        for k in range(settings["copies"]):
            ref.n2_copy(real, gap_model, [seed, COPY_STREAM, r, k, lag], copy, settings["rounds"], rescale,
                        scratch=scratch, move_seed=[seed, MOVE_STREAM, r, k, lag])
            for stream, t in detections_of(copy).items():
                values.setdefault(stream, []).append(np.asarray(t["value"]))
        first = first_pass_levels(values, cells, settings["iterate_percentile"], settings["copies"], floors)
        at_floor[0] += sum(1 for stream in floors if first[stream] <= floors[stream])
        at_floor[1] += len(floors)
        hit = detection_mask(field_tables, first, neighbourhoods, margin, shape)
        n_masked = mask_field(real, hit, masked)
        n_valid = sum(int(m.sum()) for m in masks)
        return n_masked / max(n_valid, 1)

    def count_copies(r, oracle, values=None, field_tables=None):
        """Counts of the copies of `real` (realisation r) and, if asked for, of the oracle copies.
        values : None, or a list that receives the detection values of every copy (stream -> array).
        field_tables : the detections of `real`, needed for the iterated reference."""
        got = {"n2": [], "oracle": []}
        gap_model = None
        source, pattern = real, None
        if scoring:                                             # copies are made from the scored field
            source = sc.normal_scores(real, score, out=scored_real)
        if iterate:
            got["masked_fraction"] = first_pass(r, field_tables)
            source, pattern = masked, real
        if completion or residual_form:
            gap_model = ref.fit_gap_model(source, gap_nb, scratch=scratch,
                                          **ref.gap_model_settings(rescale))
        for k in range(settings["copies"]):
            copy_seed = [seed, COPY_STREAM, r, k, lag]
            move_seed = [seed, MOVE_STREAM, r, k, lag]
            if n1:
                ref.site_phase_arrays(source, copy_seed, copy, rescale, move_seed=move_seed)
            else:
                ref.n2_copy(source, gap_model, copy_seed, copy, settings["rounds"], rescale, scratch=scratch,
                            move_seed=move_seed, **({"like": pattern} if pattern is not None else {}))
            tables = {} if values is not None else None
            got["n2"].append(count(copy, tables))
            if values is not None:
                values.append(values_of(tables))
            if not oracle:
                continue
            if n1:
                ref.site_phase_arrays(full, copy_seed, copy, oracle_form, like=real, move_seed=move_seed)
            else:
                ref.surrogate_arrays(full, ref.draw_phases(n_times, copy_seed), copy, oracle_form, like=real,
                                     moves=ref.draw_moves(sites.n_sites, move_seed) if split else None)
            got["oracle"].append(count(copy))
        return got

    def keep(target, got):
        got = {k: v for k, v in got.items() if k != "masked_fraction"}
        for kind_of_field, lst in got.items():
            for stream in lst[0]:
                target[kind_of_field].setdefault(stream, []).append(np.stack([g[stream] for g in lst]))

    def set_gaps():
        for c in range(3):
            for r0 in range(0, sites.n_sites, 2048):
                real[c][r0:r0 + 2048] = np.where(masks[c][r0:r0 + 2048], full[c][r0:r0 + 2048], np.float32(np.nan))

    def add(target, per_stream):
        for stream, v in per_stream.items():
            target.setdefault(stream, []).append(v)

    def make_field(r):
        """The complete field `full` of realisation r and `real` = with the gaps."""
        rng = np.random.default_rng([seed, FIELD_STREAM, r, lag])
        offsets = None
        if offset_rate > 0:
            offsets = (offset_rate, settings["offset_height"], np.random.default_rng([seed, OFFSET_STREAM, r, lag]))
        regional = model.regional_scale(n_times, np.random.default_rng([seed, REGION_STREAM, r, lag]))
        b_rows, b_rng = {"H": None, "U": None}, None
        if b_used:
            b_rng = np.random.default_rng([seed, B_STREAM, r, lag])
            b_rows = model.b_sites(b_fraction, b_rng)
        for c in range(3):
            full[c][:] = model.component(n_times, width, rng, offsets=offsets, regional=regional,
                                         b_rows=b_rows["U" if c == 2 else "H"], b_rng=b_rng)
        set_gaps()

    def threshold_levels():
        """Thresholds from the first `threshold_fields` realisations pooled (made again afterwards)."""
        n = min(int(settings.get("threshold_fields", 1)), settings["realisations"])
        if n <= 1:
            return percentile_levels(view(real), neighbourhoods, percentiles)
        values = []
        for r in range(n):
            make_field(r)
            values.append(percentile_values(view(real), neighbourhoods))
        make_field(0)
        return levels_of_values(values, percentiles)

    for r in range(settings["realisations"]):
        make_field(r)
        if levels is None:
            levels = threshold_levels()
        if iterate and cells is None:
            cells = statistic_cells(real, neighbourhoods)
            floors = {"%s_%s" % (kind, st): float(v[0]) for kind, d in levels.items() for st, v in d.items()}
        tables = {} if recall or iterate else None
        values = [] if recall else None
        got = {"real": [count(real, tables)]}
        got.update(count_copies(r, oracle=True, values=values, field_tables=tables))
        if iterate:
            masked_fraction["plain"].append(got["masked_fraction"])
        keep(acc, got)
        if recall:
            plain = values_of(tables)
            copies_plain = {stream: [v[stream] for v in values] for stream in plain}
        for i, n_events in enumerate([n_inject] if n_inject > 0 and not recall else densities):
            if i > 0:
                set_gaps()                                      # the field without events again
            where = draw_events(n_events, sites.n_sites, n_times, duration,
                                np.random.default_rng([seed, INJECT_STREAM, r, lag]))
            changed = inject_events(real, sites.xyz, *where, duration, settings["inject_radius_km"],
                                    settings["inject_height"])
            tables = {} if recall or iterate else None
            values = [] if recall else None
            got = {"real": [count(real, tables)]}
            done = count_copies(r, oracle=False, values=values, field_tables=tables)
            got["n2"] = done["n2"]
            if iterate:
                masked_fraction["with_events"][str(n_events)].append(done["masked_fraction"])
            if i == 0:                                          # the gain table: the first number of events
                injected_values.append(changed)
                keep(acc_injected, got)
            if recall:
                rows_of = event_sites(sites.xyz, where[0], settings["inject_radius_km"])
                k = kept[n_events]
                add(k["plain"], plain)
                add(k["copies_plain"], copies_plain)
                add(k["copies_events"], {stream: [v[stream] for v in values] for stream in plain})
                add(k["maxima"], event_maxima(tables, rows_of, where[1], duration))
                seen = scored_real if scoring else real         # scored_real: the field with these events
                k["valid"].append(np.array([int(np.isfinite(np.asarray(seen[0][rows, t0])).sum())
                                            for rows, t0 in zip(rows_of, where[1].tolist())], dtype=np.int64))

    def stacked(a):
        """(realisations, copies, 2, levels) per stream, and the mean over the copies."""
        counts = {k: {s: np.stack(v) for s, v in d.items()} for k, d in a.items()}
        return counts, {k: {s: v.mean(axis=1) for s, v in d.items()} for k, d in counts.items()}

    counts, means = stacked(acc)
    rows = table_rows(lag, means, percentiles, settings["min_ratio"], settings["min_count"])
    missing = ["%s_%s" % (kind, stat) for kind in neighbourhoods for stat in ns.STATISTICS
               if stat not in levels[kind]]
    entry = {"lag": int(lag), "n_times": n_times, "grid_step_days": step, "noise_width_grid_times": width,
             "offsets_per_site_and_grid_time": offset_rate,
             "coverage": coverage_summary(masks), "streams_without_values": missing,
             "thresholds": {kind: {s: v.tolist() for s, v in d.items()} for kind, d in levels.items()},
             "counts_layout": "stream -> [realisation][copy][0 = events, 1 = detections][percentile]",
             "counts": {k: {s: v.tolist() for s, v in a.items()} for k, a in counts.items()},
             "rows": rows}
    if n_inject > 0:
        counts_injected, means_injected = stacked(acc_injected)
        entry["injected"] = {"events_per_realisation": n_inject, "duration_grid_times": duration,
                             "valid_values_changed_per_realisation_and_component": injected_values,
                             "counts": {k: {s: v.tolist() for s, v in a.items()}
                                        for k, a in counts_injected.items()}}
        entry["gain_rows"] = gain_rows(lag, means, means_injected, percentiles)
    if recall:
        entry["recall_rows"] = [row for d in densities
                                for row in recall_rows(lag, levels, percentiles, kept[d], d, settings["copies"])]
        entry["recall_events_used"] = {str(d): int(sum(int((v >= RECALL_MIN_SITES).sum()) for v in kept[d]["valid"]))
                                       for d in densities}
    if b_used:
        entry["b_fraction"] = b_fraction
    if iterate:
        entry["iterate"] = {"margin_grid_times": margin, "statistic_cells": cells,
                            "first_pass_levels_at_the_floor": at_floor,
                            "masked_fraction_layout": "fraction of the valid values (three components) masked, "
                                                      "per realisation; with_events per number of events",
                            "masked_fraction": masked_fraction}
    entry["seconds"] = round(time.perf_counter() - t_start, 1)
    return entry


def settings_changed(before, now):
    """Names of the settings in which a stored check differs from the present
    one. Everything is compared, the lags included; a setting that one of
    the two does not have counts as different."""
    now = json.loads(json.dumps(json_ready(now)))
    return sorted(k for k in set(before) | set(now)
                  if k != "own_share" and before.get(k, "<absent>") != now.get(k, "<absent>"))


def parse_floats(text):
    return [float(x) for x in str(text).split(",") if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="station-stage output directory")
    ap.add_argument("--out", default=None, help="output directory (default <run>/reference_check)")
    ap.add_argument("--lags", default=None, help="comma-separated lags (default: all found)")
    ap.add_argument("--network", default=None, help="network-stage output: take the mask from its site fields")
    ap.add_argument("--pass", dest="pas", default="A", choices=["A", "B"], help="pass of --network")
    ap.add_argument("--realisations", type=int, default=4, help="synthetic fields per lag")
    ap.add_argument("--copies", type=int, default=4, help="N2 and oracle copies per field")
    ap.add_argument("--noise", default="gaussian", choices=["gaussian", "student"], help="the site's own noise")
    ap.add_argument("--student-df", type=float, default=3.0, help="degrees of freedom of --noise student")
    ap.add_argument("--corr-length-km", default="130,30", help="kernel widths of the spatially correlated parts")
    ap.add_argument("--corr-share", default="0.20,0.15", help="their shares of the variance")
    ap.add_argument("--common-share", type=float, default=0.10, help="share of the common-mode part")
    ap.add_argument("--regional-tail-df", type=float, default=0.0,
                    help="heavy tails shared by a region (limit model): degrees of freedom of a scale factor per "
                         "grid time shared by all sites of a quadrant of the network; 0 = none")
    ap.add_argument("--b-fraction-h", type=float, default=0.0,
                    help="mixture noise (M7): fraction of the sites whose horizontal components follow model B "
                         "(the whole series scaled per grid time); 0 = none")
    ap.add_argument("--b-fraction-u", type=float, default=0.0, help="the same for the vertical component")
    ap.add_argument("--b-fraction-file", default=None,
                    help="take the fractions per lag and class from the result file of the additivity diagnostic "
                         "(additive 0, multiplicative 1, mixed its upper fraction); not with --b-fraction-h/u")
    ap.add_argument("--b-df", type=float, default=8.0, help="degrees of freedom of the scale factor of model B")
    ap.add_argument("--threshold-fields", type=int, default=1,
                    help="the thresholds are the percentiles of the first N realisations' fields pooled")
    ap.add_argument("--iterate", action="store_true",
                    help="iterated reference: the copies are made from the field with the detections above the "
                         "level of first-pass copies masked (N2, forms unit and split_residual)")
    ap.add_argument("--iterate-percentile", type=float, default=99.99,
                    help="with --iterate: percentile of the statistic in the first-pass copies above which "
                         "detections of the field are masked")
    ap.add_argument("--iterate-margin-lags", type=float, default=0.5,
                    help="with --iterate: margin in time around a masked detection, in lags")
    ap.add_argument("--percentiles", default="99,99.9,99.99,99.999",
                    help="threshold levels, percentiles of the real field; the lowest is the floor of the "
                         "detections")
    ap.add_argument("--rounds", type=int, default=ref.COMPLETION_ROUNDS, help="rounds of the gap completion")
    ap.add_argument("--rescale", default="unit", choices=list(ref.RESCALE_MODES),
                    help="form of the copies: unit or original robust spread, rank (every site and "
                         "component keeps its valid values exactly), or a split form (values beyond +-%g moved "
                         "whole in time per site; the bulk through the phases, at their original times "
                         "clipped (split) or filled by the gap completion (split_censor, N2 only); "
                         "split_residual, N2 only: the part of a value that the neighbours do not explain is "
                         "moved where it is beyond %g of its robust standard deviations)"
                         % (ref.SPLIT_LIMIT, ref.SPLIT_LIMIT))
    ap.add_argument("--reference", default="n2", choices=["n1", "n2"],
                    help="copies to check: n2 (common phases, gaps completed) or n1 (independent phases per "
                         "site; meaningful only with noise that has no part shared between sites, i.e. "
                         "--corr-share 0 --common-share 0)")
    ap.add_argument("--offset-rate-per-year", type=float, default=0.0,
                    help="offsets at single sites per site, component and year (Poisson process); 0 = none")
    ap.add_argument("--offset-height", default="3,13",
                    help="lowest and highest height of the two lobes of an offset, in units of z before the clip")
    ap.add_argument("--inject-events", type=int, default=0,
                    help="coherent events added to every field for the gain table (event_gain.csv); 0 = none")
    ap.add_argument("--inject-height", type=float, default=5.0, help="height of an injected event in units of z")
    ap.add_argument("--inject-radius-km", type=float, default=100.0,
                    help="an injected event is added at all sites within this distance of its centre site")
    ap.add_argument("--inject-duration-lags", type=float, default=1.0, help="duration of an injected event in lags")
    ap.add_argument("--recall", action="store_true",
                    help="with --inject-events: recall of the injected events at the level of the copies made "
                         "from the field without and with the events (event_recall.csv)")
    ap.add_argument("--recall-events-series", default="",
                    help="with --recall: further numbers of events per field, comma-separated; each gets its "
                         "own injection, copies and rows of the recall table")
    ap.add_argument("--gap-members", default="regional", choices=list(ref.GAP_MEMBER_MODES),
                    help="predictor sites of the gap model of the copies: the regional neighbourhoods, or all "
                         "sites within %g km, at most %d members (decision D020)" % (ref.GAP_RADIUS_KM, ref.GAP_MAX_MEMBERS))
    ap.add_argument("--score", default="none", choices=list(sc.SCORE_VARIANTS),
                    help="statistics on rank-based normal scores: per site and component, clipped at %g (site), "
                         "or one map per component for all sites, clipped at %g (pooled); none = on the values"
                         % (sc.SCORE_CLIP["site"], sc.SCORE_CLIP["pooled"]))
    ap.add_argument("--force", action="store_true",
                    help="replace results made with other settings in the output directory")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-ratio", type=float, default=0.7, help="below it there is no valid N2 reference")
    ap.add_argument("--min-count", type=float, default=30.0, help="real events needed for a verdict")
    ap.add_argument("--chunk", type=int, default=None, help="grid times per chunk of the detection")
    args = ap.parse_args(argv)

    t_all = time.perf_counter()
    run = os.path.abspath(args.run)
    out = os.path.abspath(args.out) if args.out else os.path.join(run, "reference_check")
    lags = net.find_lags(run)
    if args.lags:
        want = [int(x) for x in args.lags.split(",")]
        missing = sorted(set(want) - set(lags))
        if missing:
            ap.error("lags not found in the run: %s" % missing)
        lags = sorted(want)
    if not lags:
        ap.error("no lag directories found in %s" % run)
    try:
        ref.check_seed(args.seed)
    except ValueError as e:
        ap.error("--seed: %s" % e)
    percentiles = parse_floats(args.percentiles)
    if not percentiles or sorted(percentiles) != percentiles or not all(0 < p < 100 for p in percentiles):
        ap.error("--percentiles must be increasing values between 0 and 100")
    if args.realisations < 1 or args.copies < 1:
        ap.error("--realisations and --copies must be at least 1")
    try:
        offset_height = parse_floats(args.offset_height)
    except ValueError:
        offset_height = []
    if len(offset_height) != 2 or not 0 <= offset_height[0] <= offset_height[1]:
        ap.error("--offset-height must be two values, lowest,highest, not negative")
    if not 0 <= args.offset_rate_per_year < float("inf"):
        ap.error("--offset-rate-per-year must not be negative")
    if args.inject_events < 0 or args.inject_radius_km < 0 or args.inject_duration_lags <= 0:
        ap.error("--inject-events and --inject-radius-km must not be negative, --inject-duration-lags positive")
    if args.reference == "n1" and args.rescale in ref.N2_ONLY_FORMS:
        ap.error("--rescale %s is for N2 copies only (it needs the gap completion or the neighbours); N1 copies "
                 "use --rescale split" % args.rescale)
    try:
        recall_series = [int(x) for x in args.recall_events_series.split(",") if x.strip()]
    except ValueError:
        recall_series = [-1]
    if min(recall_series + [1]) < 1 or len(set(recall_series + [args.inject_events])) != len(recall_series) + 1:
        ap.error("--recall-events-series must be different positive whole numbers, other than --inject-events")
    if (args.recall or recall_series) and args.inject_events < 1:
        ap.error("--recall needs --inject-events")
    if recall_series and not args.recall:
        ap.error("--recall-events-series needs --recall")
    if args.recall and len(percentiles) < 2:
        ap.error("--recall needs at least two percentiles: the lowest is the floor of the detections")
    if args.regional_tail_df < 0:
        ap.error("--regional-tail-df must not be negative")
    if not (0 <= args.b_fraction_h <= 1 and 0 <= args.b_fraction_u <= 1):
        ap.error("--b-fraction-h and --b-fraction-u must lie between 0 and 1")
    if args.b_fraction_file and (args.b_fraction_h > 0 or args.b_fraction_u > 0):
        ap.error("--b-fraction-file and --b-fraction-h/u exclude each other")
    if args.b_df <= 2:
        ap.error("--b-df must be larger than 2")
    if args.b_fraction_file:
        try:
            b_fraction = b_fractions_from_file(args.b_fraction_file, lags)
        except (OSError, ValueError) as e:
            ap.error("--b-fraction-file: %s" % e)
    else:
        b_fraction = {int(lag): {"H": args.b_fraction_h, "U": args.b_fraction_u} for lag in lags}
    b_used = any(f["H"] > 0 or f["U"] > 0 for f in b_fraction.values())
    pure_b = all(f["H"] >= 1 and f["U"] >= 1 for f in b_fraction.values())
    if args.threshold_fields < 1:
        ap.error("--threshold-fields must be at least 1")
    if args.iterate:
        if args.reference != "n2" or args.rounds < 1 or args.rescale not in ("unit", "split_residual"):
            ap.error("--iterate needs N2 copies with the gap completion, in the form unit or split_residual")
        if not percentiles[0] < args.iterate_percentile < 100 or args.iterate_margin_lags < 0:
            ap.error("--iterate-percentile must lie above the lowest of --percentiles (the floor of the "
                     "detections) and below 100, --iterate-margin-lags not be negative")
    if args.score != "none" and args.iterate:
        ap.error("--score is not combined with --iterate")
    split = args.rescale in ref.SPLIT_FORMS
    settings = {"version": CHECK_VERSION, "run": run, "lags": [int(x) for x in lags],
                "network": os.path.abspath(args.network) if args.network else None,
                "pass": args.pas if args.network else "A", "seed": args.seed,
                "realisations": args.realisations, "copies": args.copies, "noise": args.noise,
                "student_df": args.student_df,
                "regional_tail_df": args.regional_tail_df, "regional_tail_regions": "quadrants" if
                args.regional_tail_df > 0 else None, "limit_model": args.regional_tail_df > 0 or pure_b,
                "b_fraction": {str(lag): f for lag, f in sorted(b_fraction.items())} if b_used else None,
                "b_fraction_file": os.path.abspath(args.b_fraction_file) if args.b_fraction_file else None,
                "b_df": args.b_df if b_used else None,
                "threshold_fields": args.threshold_fields,
                "iterate": bool(args.iterate),
                "iterate_percentile": args.iterate_percentile if args.iterate else None,
                "iterate_margin_lags": args.iterate_margin_lags if args.iterate else None,
                "corr_length_km": parse_floats(args.corr_length_km),
                "corr_share": parse_floats(args.corr_share), "common_share": args.common_share,
                "time_colour": {"moving_average_share": MA_SHARE, "moving_average_lags": 1,
                                "autoregressive_efolding_lags": 2},
                "offset_rate_per_year": args.offset_rate_per_year, "offset_height": offset_height,
                "offset_lobes": "two adjacent lobes of opposite sign, each one lag wide, added before the clip",
                "percentiles": percentiles, "reference": args.reference, "rounds": args.rounds,
                "rescale": args.rescale, "split_limit": ref.SPLIT_LIMIT if split else None,
                "split_move": ref.SPLIT_MOVES[args.rescale] if split else None,
                "inject_events": args.inject_events, "recall": bool(args.recall),
                "recall_events_series": recall_series, "recall_min_sites": RECALL_MIN_SITES,
                "recall_drop_allowed": RECALL_DROP, "recall_factor_bound": RECALL_FACTOR,
                "recall_criterion": RECALL_CRITERION, "inject_height": args.inject_height,
                "inject_radius_km": args.inject_radius_km, "inject_duration_lags": args.inject_duration_lags,
                "inject_shape": "the height added to the three components of all sites within the radius of a "
                                "centre site, at consecutive grid times; centre site and first time uniform",
                "min_ratio": args.min_ratio, "min_count": args.min_count, "chunk": args.chunk,
                "seed_lists": {"field": "[seed, %d, realisation, lag]" % FIELD_STREAM,
                               "copy": "[seed, %d, realisation, copy, lag]" % COPY_STREAM,
                               "completion_round": "[seed, %d, realisation, copy, lag, round]" % COPY_STREAM,
                               "offsets": "[seed, %d, realisation, lag]" % OFFSET_STREAM,
                               "moves": "[seed, %d, realisation, copy, lag]" % MOVE_STREAM,
                               "injected_events": "[seed, %d, realisation, lag]" % INJECT_STREAM,
                               "regional_scale": "[seed, %d, realisation, lag]" % REGION_STREAM,
                               "b_sites_and_scales": "[seed, %d, realisation, lag]" % B_STREAM}}
    if args.gap_members != "regional":                          # absent by default: earlier checks stay valid
        settings.update({"gap_members": args.gap_members, "gap_radius_km": ref.GAP_RADIUS_KM,
                         "gap_max_members": ref.GAP_MAX_MEMBERS})
    if args.score != "none":                                    # absent without scores: earlier checks stay valid
        settings.update({"score": args.score, "score_clip": sc.SCORE_CLIP[args.score],
                         "score_min_values": sc.SCORE_MIN_VALUES, "score_rules": sc.SCORE_RULES})
    stored =os.path.join(out, "reference_check.json")
    if os.path.isfile(stored) and not args.force:
        differing = settings_changed(net.read_json(stored).get("settings", {}), settings)
        if differing:
            ap.error("the output directory holds a check made with other settings (%s); use another --out, or "
                     "--force to replace it" % ", ".join(differing))
    os.makedirs(out, exist_ok=True)
    _, lat, lon = net.read_stations(run)
    sites = ns.Sites(lat, lon)
    neighbourhoods = ns.build_neighbourhoods(sites.xyz)
    try:
        model = NoiseModel(sites.xyz, settings["corr_length_km"], settings["corr_share"], args.common_share,
                           args.noise, args.student_df, args.regional_tail_df, args.b_df)
    except ValueError as e:
        ap.error(str(e))
    settings["own_share"] = model.own_share
    summary = {"settings": settings, "n_stations": len(lat), "n_sites": sites.n_sites, "lags": {}}
    if settings["limit_model"]:
        print("limit model (%s): reported, not part of the least favourable model"
              % ("heavy tails shared by a region" if args.regional_tail_df > 0 else "model B at every site"),
              flush=True)
    rows, gains, recalls = [], [], []
    gain_path = os.path.join(out, "event_gain.csv")
    recall_path = os.path.join(out, "event_recall.csv")
    for path in (gain_path, recall_path):                       # of an earlier run with injected events
        if os.path.isfile(path):
            os.remove(path)
    work = Workspace(os.path.join(out, "tmp"))
    try:
        for lag in lags:
            entry = check_lag(run, lag, sites, neighbourhoods, model, settings, work)
            work.close()
            rows.extend(entry.pop("rows"))
            gains.extend(entry.pop("gain_rows", []))
            recalls.extend(entry.pop("recall_rows", []))
            summary["lags"][str(lag)] = entry
            summary["rows"] = rows
            if args.inject_events > 0:
                summary["gain_rows"] = gains
                write_table(gain_path, gains, GAIN_COLUMNS)
            if args.recall:
                summary["recall_rows"] = recalls
                write_table(recall_path, recalls, RECALL_COLUMNS)
            summary["seconds"] = round(time.perf_counter() - t_all, 1)
            net.write_json(os.path.join(out, "reference_check.json"), json_ready(summary))
            write_table(os.path.join(out, "reference_check.csv"), rows)
            print("lag %d: %.1f s" % (lag, entry["seconds"]), flush=True)
    finally:
        work.close()
    print("done: %s" % os.path.join(out, "reference_check.csv"), flush=True)
    return json_ready(summary)


if __name__ == "__main__":
    main()
