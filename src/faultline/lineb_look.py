"""Line B: the single pre-registered look at the real pre-event windows of the
exploration-set earthquakes (pre-registration `prereg/B1_bound.md`).

The look reuses the power study T016 unchanged: its event sets, station sets,
templates, per-station noise, station factors, test controls and the
per-control estimates with and without injected slip (the `.npz` files of
the T016 run). What this module adds:

* the end day of a real window (`real_end_day`: the event's own UTC day is
  never used, and the day before is dropped as well when the origin lies in
  the first hours of its UTC day);
* the station measures of one window with no injection
  (`plain_measures`), the same computation as T016 column 0;
* the real-window estimate with its acceptance quantities
  (`real_window_estimate`), callable only with a `GateToken` that
  `git_gate` hands out once the pre-registration is committed and the
  working tree is clean;
* the per-event score of the real window: the mean of its normal scores
  against the K leave-one-out reference sets of K - 1 controls
  (`drop_average_score`), so that it lives on the same lattice as the
  T016 leave-one-control-out scores of injected controls; its exact null
  lattice (`drop_average_levels`) and the null of the stack
  (`stack_null`);
* the upper bound on a common moment fraction phi from the T016 injection
  columns (`exclusion_curve`, `upper_bound`, `bound_summary`), its
  power-constrained form and a bootstrap interval over controls
  (`bootstrap_bound`);
* diagnostics fixed in advance: share of template information in the
  uniform translation of the station set (`translation_share`), azimuth gap
  of the ring (`azimuth_gap_deg`), conflicts between events whose real
  windows share stations and time (`pair_conflicts`).

Locks: station values only through `faultline.lock.load_station_prelock`
(via `lineb_power.StationCache`); every window used ends before 2019-01-01;
every event has its origin before 2019-01-01 (checked).
"""
import datetime
import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass

import numpy as np

from . import lineb_power as lp
from .lock import LOCK_MJD

# Events whose signal stations sit on actively deforming volcanoes during the
# event's span (fixed in the pre-registration, from published monitoring
# records): the 2006 Kiholo Bay and the 2018 Kilauea earthquakes, Hawaii.
VOLCANIC_IDS = ("hv5532127", "hv70116556")


@dataclass
class LookSettings:
    """Settings of the look; stored with the output."""
    windows: tuple = (7, 30, 90)
    primary_set: str = "clean"
    alpha_family: float = 0.05        # signal: one-sided, Bonferroni over the windows
    alpha_bound: float = 0.05         # upper bound: one-sided 95 % per window
    early_utc_hours: float = 6.0      # origin before this UTC hour: the day before is dropped too
    volcanic_ids: tuple = VOLCANIC_IDS
    info_quantile: float = 0.5        # real window keeps >= this quantile of the control fractions
    info_tolerance: float = 0.05      # ... minus this
    n_null: int = 1_000_000
    n_draws: int = 20000
    n_boot: int = 300
    n_draws_boot: int = 4000
    boot_quantiles: tuple = (0.05, 0.95)
    pcl_power: float = 0.5            # power-constrained limit at the median expected bound
    seed: int = 20261214

    @property
    def alpha_window(self):
        return self.alpha_family / len(self.windows)

    def to_json(self):
        d = asdict(self)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


# ---------------------------------------------------------------------------
# Pre-registration gate
# ---------------------------------------------------------------------------

class GateError(RuntimeError):
    """The pre-registration is not committed or the working tree is not clean."""


class GateToken:
    """Proof that `git_gate` passed; required to evaluate a real window."""
    __slots__ = ("head", "prereg_commits", "prereg_sha256", "_ok")

    def __init__(self, head, prereg_commits, prereg_sha256):
        self.head = head
        self.prereg_commits = prereg_commits
        self.prereg_sha256 = prereg_sha256
        self._ok = True

    def as_dict(self):
        return {"head": self.head, "prereg_commits": self.prereg_commits,
                "prereg_sha256": self.prereg_sha256}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _git(repo, *args):
    r = subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def git_gate(repo, prereg_files, code_commit=None, code_paths=("src", "scripts"), require_remote=False):
    """Refuse unless every file in `prereg_files` (paths relative to `repo`)
    is tracked and committed, its last commit is an ancestor of HEAD, and
    `git status --porcelain` is empty (no modified, staged or untracked
    file). With `code_commit`, also refuse unless `code_paths` at HEAD are
    identical to that commit (the registered code version). With
    `require_remote`, refuse unless HEAD is contained in a remote-tracking
    branch (pushed). Returns a GateToken with HEAD, the last commit of each
    file and its sha256.

    The gate guards against accidents, not intent: a token can be built by
    hand. The run record (`RunLog`) and the ledger make every run visible."""
    code, top, err = _git(repo, "rev-parse", "--show-toplevel")
    if code != 0:
        raise GateError("not a git repository: %s" % err)
    code, head, _ = _git(repo, "rev-parse", "HEAD")
    if code != 0:
        raise GateError("no HEAD commit")
    commits, shas = {}, {}
    for rel in prereg_files:
        code, _, _ = _git(repo, "ls-files", "--error-unmatch", rel)
        if code != 0:
            raise GateError("%s is not tracked by git" % rel)
        code, c, _ = _git(repo, "log", "-1", "--format=%H", "--", rel)
        if code != 0 or not c:
            raise GateError("%s has no commit" % rel)
        code, _, _ = _git(repo, "merge-base", "--is-ancestor", c, head)
        if code != 0:
            raise GateError("the commit of %s is not an ancestor of HEAD" % rel)
        commits[rel] = c
        shas[rel] = sha256_file(os.path.join(repo, rel))
    code, st, err = _git(repo, "status", "--porcelain", "--untracked-files=all")
    if code != 0:
        raise GateError("git status failed: %s" % err)
    if st:
        raise GateError("working tree not clean:\n%s" % st)
    if code_commit is not None:
        code, _, _ = _git(repo, "merge-base", "--is-ancestor", code_commit, head)
        if code != 0:
            raise GateError("registered code commit %s is not an ancestor of HEAD" % code_commit)
        code, out, err = _git(repo, "diff", "--name-only", code_commit, head, "--", *code_paths)
        if code != 0:
            raise GateError("git diff failed: %s" % err)
        if out:
            raise GateError("code differs from the registered commit %s:\n%s" % (code_commit, out))
    if require_remote:
        code, out, _ = _git(repo, "branch", "-r", "--contains", head)
        if code != 0 or not out:
            raise GateError("HEAD %s is not on a remote-tracking branch (not pushed)" % head)
    return GateToken(head, commits, shas)


def code_state(repo, code_paths=("src", "scripts")):
    """HEAD, and whether `code_paths` are clean (no change against HEAD, no
    untracked file). Used when the inputs file is written."""
    code, head, _ = _git(repo, "rev-parse", "HEAD")
    _, st, _ = _git(repo, "status", "--porcelain", "--untracked-files=all", "--", *code_paths)
    return head, not st


# ---------------------------------------------------------------------------
# Digests of the inputs as the look sees them, and the run record
# ---------------------------------------------------------------------------

def digest_arrays(*arrays):
    """sha256 over dtype, shape and bytes of each array (order matters)."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def digest_json(obj):
    """sha256 of a canonical JSON dump (sorted keys)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class CheckedCache:
    """Wraps a station cache: the first time a station is loaded, the digest
    of its pre-lock (mjd, position) arrays must equal the registered one; a
    station without a registered digest is refused. `seen` holds the
    digests of the stations used."""

    def __init__(self, cache, registered):
        self.cache = cache
        self.registered = registered
        self.seen = {}

    def get(self, name):
        v = self.cache.get(name)
        if name not in self.seen:
            d = "missing" if v is None else digest_arrays(v[0], v[1])
            if self.registered.get(name) != d:
                raise GateError("station %s differs from its registered digest" % name)
            self.seen[name] = d
        return v


class RunLog:
    """Append-only run record (JSON lines). Every invocation of the look
    writes an 'invoked' line first and a closing line ('refused', 'error' or
    'result'). A run is refused if the log already holds a 'result'."""

    def __init__(self, path):
        self.path = path

    def entries(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def has_result(self):
        return any(e.get("event") == "result" for e in self.entries())

    def append(self, event, **info):
        rec = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "event": event}
        rec.update(info)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())


def claim_output(out_dir, run_log):
    """Single-run guarantee: refuse if the run log already records a result
    or if the output folder exists; then create it."""
    if run_log.has_result():
        raise GateError("the run log %s already records a result" % run_log.path)
    if os.path.exists(out_dir):
        raise GateError("output folder %s exists" % out_dir)
    os.makedirs(out_dir)
    run_log.claimed = out_dir


def release_output(run_log):
    """After an error: remove the output folder claimed by this run if it is
    still empty, so that a fixed run can use the same path. A folder with any
    file in it is kept. Returns True if removed."""
    out_dir = getattr(run_log, "claimed", None)
    if out_dir and os.path.isdir(out_dir) and not os.listdir(out_dir):
        os.rmdir(out_dir)
        run_log.claimed = None
        return True
    return False


def write_new(path, text):
    """Write a file that must not exist yet (no silent overwrite)."""
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def check_token(token):
    if not isinstance(token, GateToken) or not getattr(token, "_ok", False):
        raise GateError("a real window is evaluated only after the pre-registration gate passed")


# ---------------------------------------------------------------------------
# Windows and station measures
# ---------------------------------------------------------------------------

def real_end_day(ev, early_utc_hours):
    """End day t of the event's real window (data of days < t are used). The
    event's own UTC day is never used (t <= floor(origin)); if the origin
    lies less than `early_utc_hours` after 00:00 UTC, the day before is
    dropped too (t = floor(origin) - 1), so that a daily solution whose data
    arc reaches past midnight cannot contain the earthquake."""
    frac = ev.mjd - ev.day
    return ev.day - 1 if frac < early_utc_hours / 24.0 else ev.day


def plain_measures(idx, t_end, w, table, steps, screen, cache, settings, guard, own_mjd=None):
    """Window measures (len(idx), 3) of stations idx for the window ending at
    t_end, no injection: the computation of T016 column 0. A station is NaN
    where a listed earthquake blocks its span (`Screen.station_blocks`),
    where `guard` is set and the window is a real pre-earthquake window at
    the station (`Screen.station_guards`), where its file is missing, where
    fewer than 10 days lie in the span, or where `window_measure` fails
    (coverage, equipment step). `own_mjd`: origin of the event whose real
    window this is; its own guard interval is ignored (every other M >= 6
    still guards the station, as at the controls). Returns (measures, counts
    of reasons)."""
    if t_end >= LOCK_MJD:
        raise RuntimeError("window reaches the lock")
    span = w + settings.ref_span(w)
    block = settings.block_len(w)
    out = np.full((len(idx), 3), np.nan)
    why = {}

    def note(k):
        why[k] = why.get(k, 0) + 1

    for k, i in enumerate(idx):
        b = screen.station_blocks(table.lat[i], table.lon[i], settings)[0]
        if lp.span_hits(t_end, span, b):
            note("blocked")
            continue
        if guard:
            gd = screen.station_guards(table.lat[i], table.lon[i], settings)[0]
            if own_mjd is not None:
                keep = np.abs((gd[1] - 1.0) - own_mjd) >= 60.0 / 86400.0
                gd = (gd[0][keep], gd[1][keep])
            if lp.span_hits(t_end, w, gd):
                note("guard")
                continue
        v = cache.get(table.names[i])
        if v is None:
            note("no_file")
            continue
        mjd, pos = v
        a, e = np.searchsorted(mjd, [t_end - span, t_end])
        if e - a < 10:
            note("few_days")
            continue
        st = steps.get(table.names[i]) if steps is not None else None
        d = lp.window_measure(mjd[a:e], pos[a:e], t_end, w, span - w, block, settings.clean_k, st)
        if d is None:
            note("measure_failed")
            continue
        out[k] = d
    return out, why


def station_information(g, sigma):
    """Per-station template information sum_c (g / sigma)^2; stations or
    components with unusable sigma (NaN or inf) contribute nothing."""
    s = np.asarray(sigma, float)
    ok = np.isfinite(s) & (s > 0)
    gs2 = np.where(ok, (np.asarray(g, float) / np.where(ok, s, 1.0)) ** 2, 0.0)
    return gs2.sum(axis=1)


def information_fraction(valid, info, a):
    """Share of the event's capped information sum a_i info_i carried by the
    valid stations."""
    tot = float(np.sum(a * info))
    return float(np.sum((a * info)[np.asarray(valid, bool)]) / tot) if tot > 0 else 0.0


def nominal_fraction(valid, g):
    """Share of nominal template weight (T016's coverage rule) on valid stations."""
    nom = np.sum((np.asarray(g, float) / lp.SIGMA_NOMINAL_MM) ** 2, axis=1)
    return float(nom[np.asarray(valid, bool)].sum() / nom.sum()) if nom.sum() > 0 else 0.0


def check_control_window(ev, t_c, w, settings):
    """The rules T016 enforced for every control window."""
    if t_c > settings.control_end_max:
        raise RuntimeError("control window ends after the allowed date")
    if ev.day - settings.pre_event_guard_days < t_c and t_c - w < ev.mjd + 1.0:
        raise RuntimeError("control window overlaps the event's own pre-event period")


def control_validity(ev, w, control_days, sig_idx, table, steps, screen, cache, settings):
    """Per control window, which signal stations have a valid measure (the
    same rules as in T016, guard included). Returns a (K, n_st) bool array."""
    out = []
    for t_c in control_days:
        t_c = int(t_c)
        check_control_window(ev, t_c, w, settings)
        d, _ = plain_measures(sig_idx, t_c, w, table, steps, screen, cache, settings, guard=True)
        out.append(np.isfinite(d[:, 0]))
    return np.array(out, bool)


def ring_for_real(ev, t_end, w, table, screen, settings):
    """Ring stations of the real window: 250 to 1000 km from the epicentre,
    covering the span by their dates, not blocked by a listed earthquake."""
    span = w + settings.ref_span(w)
    ring = lp.ring_candidates(ev, table, settings)
    ring = ring[lp.covered(table, ring, t_end, span)]
    if len(ring) == 0:
        return ring
    blocks = screen.station_blocks(table.lat[ring], table.lon[ring], settings)
    keep = np.array([not lp.span_hits(t_end, span, b) for b in blocks], bool)
    return ring[keep]


def azimuth_gap_deg(lat0, lon0, lat, lon):
    """Largest gap (degrees) between the azimuths of points seen from (lat0, lon0)."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    if len(lat) == 0:
        return 360.0
    p0, l0 = math.radians(lat0), math.radians(lon0)
    p, l = np.radians(lat), np.radians(lon)
    y = np.sin(l - l0) * np.cos(p)
    x = math.cos(p0) * np.sin(p) - math.sin(p0) * np.cos(p) * np.cos(l - l0)
    az = np.sort(np.degrees(np.arctan2(y, x)) % 360.0)
    gaps = np.diff(np.concatenate([az, [az[0] + 360.0]]))
    return float(gaps.max())


def real_window_estimate(token, ev, w, t_end, sig_idx, g, sigma, a, table, steps, screen, cache,
                         settings, rng):
    """Estimate phi_hat of the event's real window [t_end - W, t_end) with the
    T016 station set, template, noise and station factors, and the
    acceptance quantities. Requires the gate token. The ring is a random
    pick of up to n_ring_max ring stations (`ring_for_real`), as for the
    controls. Returns a dict; phi_hat is NaN when fewer than n_ring_min ring
    stations are valid."""
    check_token(token)
    if ev.mjd >= LOCK_MJD or t_end > ev.day:
        raise RuntimeError("real window after the origin or event after the lock")
    d_sig, why_sig = plain_measures(sig_idx, t_end, w, table, steps, screen, cache, settings, guard=True,
                                    own_mjd=ev.mjd)
    valid = np.isfinite(d_sig[:, 0])
    ring = ring_for_real(ev, t_end, w, table, screen, settings)
    n_cand = int(len(ring))
    if n_cand:
        pick = rng.choice(ring, size=min(settings.n_ring_max, n_cand), replace=False)
    else:
        pick = ring
    d_ring, why_ring = plain_measures(pick, t_end, w, table, steps, screen, cache, settings, guard=True,
                                      own_mjd=ev.mjd)
    rv = np.isfinite(d_ring[:, 0])
    n_ring = int(rv.sum())
    sig = np.where(np.isfinite(sigma), sigma, np.inf)
    info = station_information(g, sigma)
    out = {"t_end": int(t_end), "valid": valid, "n_valid": int(valid.sum()),
           "nominal_frac": nominal_fraction(valid, g), "info_frac": information_fraction(valid, info, a),
           "n_ring_candidates": n_cand, "n_ring": n_ring,
           "ring_gap_deg": azimuth_gap_deg(ev.lat, ev.lon, table.lat[pick[rv]], table.lon[pick[rv]])
           if n_ring else 360.0,
           "why_signal": why_sig, "why_ring": why_ring, "phi_hat": float("nan")}
    if n_ring >= settings.n_ring_min and valid.any():
        r = d_sig - np.nanmedian(d_ring[rv], axis=0)[None]
        out["phi_hat"] = float(lp.event_estimate(r[:, :, None], g, sig, settings.clip_z, a)[0])
    return out


def accept_real_window(res, f_controls, settings, look):
    """Acceptance rule for a real window, from coverage counts only: valid
    stations carry >= min_weight_frac of the nominal template weight (as for
    the controls), >= n_ring_min valid ring stations, and the valid
    stations keep at least the `info_quantile` quantile of the controls'
    information fractions minus `info_tolerance` (a real window no worse
    covered than the poorer controls). Returns (accepted, reason)."""
    if res["nominal_frac"] < settings.min_weight_frac:
        return False, "nominal_weight"
    if res["n_ring"] < settings.n_ring_min:
        return False, "ring"
    if res["info_frac"] < float(np.quantile(f_controls, look.info_quantile)) - look.info_tolerance:
        return False, "information"
    if not np.isfinite(res["phi_hat"]):
        return False, "estimate"
    return True, ""


# ---------------------------------------------------------------------------
# Per-event score, null, stack
# ---------------------------------------------------------------------------

def drop_average_score(x, controls):
    """Score of the real window's estimate x against its K controls: the mean
    over the K leave-one-out reference sets (K - 1 controls each) of the
    normal score Phi^-1((n_less + n_tie / 2 + 1/2) / K). Each term lies on
    the lattice of T016's leave-one-control-out scores."""
    from scipy.stats import norm
    c = np.asarray(controls, float)
    k = len(c)
    less = c < x
    tie = c == x
    n_less, n_tie = int(less.sum()), int(tie.sum())
    # dropping control d changes the counts by its own relation to x
    nl = n_less - less.astype(int)
    nt = n_tie - tie.astype(int)
    u = (nl + 0.5 * nt + 0.5) / k
    return float(np.mean(norm.ppf(u)))


def drop_average_levels(k):
    """Values of `drop_average_score` when x exceeds exactly n of the K
    controls (n = 0..K, no ties); under exchangeability of the real window
    with its controls n is uniform on 0..K."""
    from scipy.stats import norm
    n = np.arange(k + 1)
    lo = np.where(n > 0, norm.ppf(np.clip((n - 0.5) / k, 1e-12, 1.0)), 0.0)
    hi = np.where(n < k, norm.ppf(np.clip((n + 0.5) / k, 0.0, 1.0 - 1e-12)), 0.0)
    return (n * lo + (k - n) * hi) / k


def stouffer_weights(shares):
    w = np.sqrt(np.asarray(shares, float))
    return w / np.sqrt(np.sum(w * w))


def stack_null(ks, shares, n, rng, chunk=200000):
    """n draws of the stacked statistic sum_k w_k zbar_k under the null (each
    event's zbar uniform on `drop_average_levels(K_k)`)."""
    w = stouffer_weights(shares)
    levels = [drop_average_levels(k) for k in ks]
    out = np.empty(n)
    for s0 in range(0, n, chunk):
        m = min(chunk, n - s0)
        acc = np.zeros(m)
        for lev, wk in zip(levels, w):
            acc += wk * lev[rng.integers(0, len(lev), size=m)]
        out[s0:s0 + m] = acc
    return out


def p_values(z_obs, null, tol=1e-9):
    """One-sided p-values (upper, lower) with the +1 correction; ties count
    against the observation."""
    n = len(null)
    up = (1 + int(np.sum(null >= z_obs - tol))) / (n + 1)
    lo = (1 + int(np.sum(null <= z_obs + tol))) / (n + 1)
    return up, lo


# ---------------------------------------------------------------------------
# Upper bound from the injection columns
# ---------------------------------------------------------------------------

def columns_for(labels, variant, shape):
    """Column indices of one (variant, shape) family, by ascending level, and the levels."""
    cols = [j for j, lab in enumerate(labels) if lab[2] == variant and lab[0] == shape]
    cols.sort(key=lambda j: labels[j][1])
    return np.array(cols, int), np.array([labels[j][1] for j in cols])


def exclusion_curve(zmats, shares, cols, z_obs, n_draws, rng):
    """P_phi(Z <= z_obs) per injected column: Z is the T016 stack of
    leave-one-control-out scores with one random control per event carrying
    the injected slip (the columns `cols` of `zmats`)."""
    w = stouffer_weights(shares)
    draws = lp.stack_draws([z[:, cols] for z in zmats], w, n_draws, rng)
    return np.mean(draws <= z_obs + 1e-9, axis=0)


def upper_bound(levels, f, alpha):
    """Smallest phi excluded at alpha: the first ladder level at which
    P_phi(Z <= z_obs) falls below alpha, interpolated linearly in log10(phi)
    with the level before. NaN if no level is excluded (bound above the
    ladder); the first level if it is already excluded (bound <= first
    level)."""
    levels, f = np.asarray(levels, float), np.asarray(f, float)
    below = np.flatnonzero(f < alpha)
    if len(below) == 0:
        return float("nan")
    j = below[0]
    if j == 0:
        return float(levels[0])
    x0, x1 = math.log10(levels[j - 1]), math.log10(levels[j])
    f0, f1 = f[j - 1], f[j]
    return float(10.0 ** (x0 + (f0 - alpha) / (f0 - f1) * (x1 - x0)))


def bound_summary(zmats, shares, labels, z_obs, z_null_median, alpha, n_draws, rng,
                  variant="base", shape="ramp"):
    """Observed bound, expected bound (at the null median of the statistic)
    and the power-constrained bound max(observed, expected)."""
    cols, levels = columns_for(labels, variant, shape)
    f_obs = exclusion_curve(zmats, shares, cols, z_obs, n_draws, rng)
    f_exp = exclusion_curve(zmats, shares, cols, z_null_median, n_draws, rng)
    b_obs = upper_bound(levels, f_obs, alpha)
    b_exp = upper_bound(levels, f_exp, alpha)
    pcl = float(np.nanmax([b_obs, b_exp])) if np.isfinite(b_obs) and np.isfinite(b_exp) else float("nan")
    return {"observed": b_obs, "expected": b_exp, "reported": pcl,
            "f_obs": f_obs.tolist(), "levels": levels.tolist()}


def loo_rank_z_groups(phi_hat, groups):
    """`lineb_power.loo_rank_z` for a resampled control set: entry (r, j) is
    ranked against the plain values of the rows that are not copies of the
    same original control (groups: original index per row), u = (n_less +
    n_tie / 2 + 1/2) / (n_ref + 1). Equals `loo_rank_z` when all groups
    differ."""
    from scipy.stats import norm
    ph = np.asarray(phi_hat, float)
    g = np.asarray(groups)
    plain = ph[:, 0]
    x = ph[:, :, None]
    o = plain[None, None, :]
    other = (g[:, None] != g[None, :])[:, None, :]
    n_ref = np.sum(other, axis=2)
    n_less = np.sum((o < x) & other, axis=2)
    n_tie = np.sum((o == x) & other, axis=2)
    return norm.ppf((n_less + 0.5 * n_tie + 0.5) / (n_ref + 1))


def bootstrap_bound(phi_hats, real_phi, shares, labels, z_null_median, alpha, n_boot, n_draws, rng,
                    variant="base", shape="ramp"):
    """Bootstrap of the bound over controls: each event's K controls are
    resampled with replacement, the leave-one-out scores of the injected
    columns (copies of the same control never rank against each other,
    `loo_rank_z_groups`) and the real window's score are recomputed, and the
    bound is recomputed. Returns arrays of the observed and the reported
    (power-constrained) bound."""
    cols, levels = columns_for(labels, variant, shape)
    w = stouffer_weights(shares)
    obs, rep = [], []
    for _ in range(n_boot):
        zm, zs = [], []
        for ph, x in zip(phi_hats, real_phi):
            idx = rng.integers(0, ph.shape[0], size=ph.shape[0])
            pb = ph[idx]
            zm.append(loo_rank_z_groups(pb[:, np.r_[0, cols]], idx)[:, 1:])
            zs.append(drop_average_score(x, pb[:, 0]))
        z_obs = float(np.sum(w * np.array(zs)))
        draws = lp.stack_draws(zm, w, n_draws, rng)
        b_o = upper_bound(levels, np.mean(draws <= z_obs + 1e-9, axis=0), alpha)
        b_e = upper_bound(levels, np.mean(draws <= z_null_median + 1e-9, axis=0), alpha)
        obs.append(b_o)
        rep.append(max(b_o, b_e) if np.isfinite(b_o) and np.isfinite(b_e) else float("nan"))
    return np.array(obs), np.array(rep)


# ---------------------------------------------------------------------------
# Diagnostics fixed in advance
# ---------------------------------------------------------------------------

def translation_share(g, sigma, a):
    """Share of the event's template information that lies in a uniform
    translation of its station set (the mode that regional common motion
    also produces), in the metric of the estimator: G_ic = sqrt(a_i) g_ic /
    s_ic projected on the three vectors T_c with entries sqrt(a_i) / s_ic in
    component c."""
    s = np.asarray(sigma, float)
    ok = np.isfinite(s) & (s > 0)
    inv = np.where(ok, 1.0 / np.where(ok, s, 1.0), 0.0)
    ra = np.sqrt(np.asarray(a, float))[:, None]
    G = ra * np.asarray(g, float) * inv
    T = ra * inv
    tot = float(np.sum(G * G))
    if tot <= 0:
        return float("nan")
    proj = 0.0
    for c in range(3):
        tt = float(np.sum(T[:, c] ** 2))
        if tt > 0:
            proj += float(np.sum(G[:, c] * T[:, c])) ** 2 / tt
    return proj / tot


def pair_conflicts(items):
    """Pairs of events whose real-window spans overlap in time and whose
    station sets (signal and ring) share a station. items: list of dicts
    with id, span (lo, hi), stations (set), share, mjd. Returns the list of
    pairs and the ids to drop (in each pair the event with the smaller share,
    the later one if equal), resolved greedily in decreasing share."""
    pairs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if a["span"][0] < b["span"][1] and b["span"][0] < a["span"][1] and a["stations"] & b["stations"]:
                pairs.append((a["id"], b["id"]))
    order = sorted(items, key=lambda it: (-it["share"], it["mjd"]))
    rank = {it["id"]: r for r, it in enumerate(order)}
    drop = set()
    for it in order:
        if it["id"] in drop:
            continue
        for p, q in pairs:
            if it["id"] in (p, q):
                other = q if p == it["id"] else p
                if rank[other] > rank[it["id"]]:
                    drop.add(other)
    return pairs, sorted(drop)
