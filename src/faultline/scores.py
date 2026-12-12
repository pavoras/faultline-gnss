"""Rank-based normal scores of the site fields, and the shared-volatility diagnostic.

The calibrated tier of Line A (decision D019) computes the existing network
statistics (C1, C2 with the leave-one-out rule) not on the scaled values z of
a site but on normal scores of them. The copies of the reference (first form,
"unit") have near-Gaussian values at unit robust spread at every site, while
the measured z have heavy tails that differ from site to site; replacing z by
normal scores of its ranks makes the values of every site (per-site variant)
or of every component (pooled variant) follow the same distribution in the
field and in the copies, so that only the dependence between sites can
differ.

Two variants (`normal_scores`):

  site     per site and component: the valid values of the site are ranked
           among themselves, rank r of n becomes ndtri((r - 0.5) / n), and
           the scores are clipped at +-3 (SCORE_CLIP["site"]).
  pooled   per component, one map for all sites: every valid value of the
           component (of the sites that are scored, see below) is ranked
           among all of them, rank r of N becomes ndtri((r - 0.5) / N), and
           the scores are clipped at +-4 (SCORE_CLIP["pooled"]). Sites keep
           their own differences in tail weight.

Rules common to both:

  ties     tied values get the mean of the ranks they occupy (mid-ranks), so
           equal values get equal scores. Ties are common at the clip limit
           of z (+-8) at long lags.
  gaps     a value that is not finite (NaN) stays NaN and does not count in
           any rank or in n or N.
  minimum  a site and component with fewer than SCORE_MIN_VALUES (30) valid
           values is not scored: all its values become NaN, and in the
           pooled variant its values are not part of the pooled ranks. With
           30 values the largest score is ndtri(1 - 0.5 / 30) = 2.13. The
           station stage asks for 10 lags of valid values at a station
           (design 1.6), which is at least 30 grid values at every lag, so
           the minimum binds rarely on real fields. A site that is not scored
           is missing for the statistics, as a gap is.

The scores are a transform of the values of one field. A copy of the
reference is made from the scored field and is scored again before its
statistics are computed (reference check, network stage), so that field and
copies enter the statistics with the same margins.

`shared_volatility` is the diagnostic E of D019, point 3(d): the mean over
pairs of neighbouring sites of corr(u_i^2, u_j^2) - corr(u_i, u_j)^2 on the
normal scores u. For a Gaussian copula (any correlation) it is zero; a scale
shared by neighbouring sites at the same times (shared volatility) makes it
positive. Its decision rule is fixed in the ledger before it is applied to
data.
"""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

SCORE_VARIANTS = ("none", "site", "pooled")
SCORE_CLIP = {"site": 3.0, "pooled": 4.0}
SCORE_MIN_VALUES = 30
SCORE_RULES = ("ties: mid-ranks; gaps: NaN stays NaN and is not ranked; a site and component with fewer than "
               "%d valid values is not scored (all NaN; not part of the pooled ranks); score = ndtri((r - 0.5) / "
               "n), n the valid values of the site (site) or of all scored sites of the component (pooled); "
               "clipped at +-%g (site) or +-%g (pooled)"
               % (SCORE_MIN_VALUES, SCORE_CLIP["site"], SCORE_CLIP["pooled"]))


def check_variant(variant):
    if variant not in SCORE_VARIANTS:
        raise ValueError("unknown score variant %r (one of %s)" % (variant, ", ".join(SCORE_VARIANTS)))
    return variant


def _site_block(a, min_values, clip):
    """Per-site scores of a block of rows (float64 in, float32 out)."""
    valid = np.isfinite(a)
    n = valid.sum(axis=1)
    r = rankdata(np.where(valid, a, np.inf), axis=1, method="average")     # gaps rank last, after every value
    with np.errstate(invalid="ignore", divide="ignore"):
        s = ndtri((r - 0.5) / np.maximum(n, 1)[:, None])
    keep = valid & (n >= min_values)[:, None]
    return np.where(keep, np.clip(s, -clip, clip), np.nan).astype(np.float32)


def normal_scores_array(a, variant, out=None, rows=2048, min_values=SCORE_MIN_VALUES):
    """Normal scores of one component (n_sites, n_times); see the module docstring.

    a : float array, NaN where missing; may be a memory map
    out : None (a new float32 array is returned) or a float32 array of the
        same shape, which may be `a` itself (memory maps allowed)
    Returns `out`. variant "none" copies the values.
    """
    check_variant(variant)
    n_sites = a.shape[0]
    if out is None:
        out = np.empty(a.shape, dtype=np.float32)
    if variant == "none":
        for r0 in range(0, n_sites, rows):
            out[r0:r0 + rows] = a[r0:r0 + rows]
        return out
    clip = SCORE_CLIP[variant]
    if variant == "site":
        for r0 in range(0, n_sites, rows):
            out[r0:r0 + rows] = _site_block(np.asarray(a[r0:r0 + rows], dtype=np.float64), min_values, clip)
        return out
    # pooled: first the sorted values of all scored sites, then the mid-rank of every value among them
    counts = np.concatenate([np.isfinite(np.asarray(a[r0:r0 + rows])).sum(axis=1) for r0 in range(0, n_sites, rows)]
                            or [np.zeros(0, dtype=np.int64)])
    scored = counts >= min_values
    pool = np.empty(int(counts[scored].sum()), dtype=np.float32)
    k = 0
    for r0 in range(0, n_sites, rows):
        block = np.asarray(a[r0:r0 + rows], dtype=np.float32)
        v = block[scored[r0:r0 + rows]]
        v = v[np.isfinite(v)]
        pool[k:k + len(v)] = v
        k += len(v)
    pool.sort()
    n_all = len(pool)
    for r0 in range(0, n_sites, rows):
        block = np.asarray(a[r0:r0 + rows], dtype=np.float32)
        keep = np.isfinite(block) & scored[r0:r0 + rows, None]
        res = np.full(block.shape, np.nan, dtype=np.float32)
        if keep.any():
            x = block[keep]
            lo = np.searchsorted(pool, x, side="left")                   # values below x
            hi = np.searchsorted(pool, x, side="right")                  # values up to and including x
            r = 0.5 * (lo + 1 + hi)                                       # mid-rank, 1-based
            res[keep] = np.clip(ndtri((r - 0.5) / n_all), -clip, clip)
        out[r0:r0 + rows] = res
    return out


def normal_scores(arrays, variant, out=None, rows=2048, min_values=SCORE_MIN_VALUES):
    """Normal scores of a field: every component (E, N, U) on its own.

    arrays : three arrays (n_sites, n_times); out : None or three float32
    arrays of the same shape (may be `arrays` itself). Returns the list of
    the three scored arrays.
    """
    out = [None] * len(arrays) if out is None else out
    return [normal_scores_array(a, variant, o, rows, min_values) for a, o in zip(arrays, out)]


# ---------------------------------------------------------------------------
# shared-volatility diagnostic E (D019, point 3(d))
# ---------------------------------------------------------------------------

def neighbour_pairs(members):
    """Pairs (site, neighbour) from member lists (n_sites, K), -1 = empty;
    the site itself is left out. A pair of mutual neighbours occurs in both
    orders, so it is weighted as the member lists weight it."""
    members = np.asarray(members, dtype=np.int64)
    i = np.repeat(np.arange(members.shape[0]), members.shape[1])
    j = members.ravel()
    keep = (j >= 0) & (j != i)
    return np.column_stack([i[keep], j[keep]])


def _pearson(x, y, both, n):
    """Pearson correlation of the rows of x and y over the columns where `both` is True."""
    x = np.where(both, x, 0.0)
    y = np.where(both, y, 0.0)
    mx, my = x.sum(axis=1) / n, y.sum(axis=1) / n
    dx = np.where(both, x - mx[:, None], 0.0)
    dy = np.where(both, y - my[:, None], 0.0)
    sxy = (dx * dy).sum(axis=1)
    sxx, syy = (dx * dx).sum(axis=1), (dy * dy).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sxy / np.sqrt(sxx * syy)


def shared_volatility(u, pairs, min_common=SCORE_MIN_VALUES, batch=4096):
    """The diagnostic E on normal scores u (n_sites, n_times), NaN where missing.

    For every pair (i, j) the two correlations are taken over the times at
    which both sites have a value: r = corr(u_i, u_j) and rq = corr(u_i^2,
    u_j^2) (Pearson). e_ij = rq - r^2. Pairs with fewer than `min_common`
    common values, or with a constant series, are left out. Returns a dict:
    E (mean of e over the pairs used), n_pairs (used), mean_corr (mean r),
    and e (per pair, NaN where left out). For jointly Gaussian scores e is
    zero up to sampling error (corr(X^2, Y^2) = corr(X, Y)^2); shared
    volatility makes it positive.
    """
    u = np.asarray(u, dtype=np.float64)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    e = np.full(len(pairs), np.nan)
    r_all = np.full(len(pairs), np.nan)
    for p0 in range(0, len(pairs), batch):
        p = pairs[p0:p0 + batch]
        a, b = u[p[:, 0]], u[p[:, 1]]
        both = np.isfinite(a) & np.isfinite(b)
        n = both.sum(axis=1)
        ok = n >= max(int(min_common), 3)
        if not ok.any():
            continue
        a, b, both, n = a[ok], b[ok], both[ok], n[ok]
        r = _pearson(a, b, both, n)
        rq = _pearson(a * a, b * b, both, n)
        idx = np.nonzero(ok)[0] + p0
        e[idx] = rq - r * r
        r_all[idx] = r
    used = np.isfinite(e)
    return {"E": float(e[used].mean()) if used.any() else float("nan"), "n_pairs": int(used.sum()),
            "mean_corr": float(r_all[used].mean()) if used.any() else float("nan"), "e": e}
