"""Synthetic deformation sources for injection tests (Line A design, section 5.2).

Each source returns the static surface displacement (east, north, up; metres;
up positive) at given points. Three source types:

* `RectangularFault`: rectangular dislocation in a homogeneous, isotropic
  elastic half-space, Okada (1985), surface displacements, with strike-slip,
  dip-slip and tensile (opening) components.
  Okada, Y. (1985), Surface deformation due to shear and tensile faults in a
  half-space, Bull. Seismol. Soc. Am. 75(4), 1135-1154.
* `MogiSource`: point pressure source (spherical cavity, small radius) in an
  elastic half-space, Mogi (1958), from cavity volume change and depth.
* `DiscLoad`: uniform vertical pressure on a disc on the surface of an elastic
  half-space (integrated Boussinesq point-load solution), from load height in
  metres of water and radius.

Conventions
-----------
* Strike: degrees clockwise from north; the fault dips to the right of the
  strike direction (Aki & Richards). Dip in (0, 90] degrees.
* Rake: Aki & Richards; slip direction of the hanging wall relative to the
  footwall, measured in the fault plane anticlockwise from the strike
  direction. rake 0 = left-lateral, 180 = right-lateral, 90 = reverse
  (thrust), -90 = normal.
* Opening (tensile) is positive for opening of the crack.
* Depths are positive downwards, in metres.

Geographic handling
-------------------
Displacements are computed in a local east-north plane around the source
(azimuthal equidistant projection on a sphere of radius 6371 km). The
horizontal displacement is rotated from the projection's grid axes into the
local geographic east/north at the station (meridian convergence of the
projection), using the radial/transverse decomposition, which is exact for the
direction of the source. A flat half-space ignores Earth curvature and
sphericity of the elastic body; this is adequate for distances up to a few
hundred km from the source, which is where the signals of these sources are
non-negligible. The validity distance is 500 km by default
(`MAX_DISTANCE_M`); `displacement_at` warns (once per call) when a point lies
farther away, and does not change the values.
"""
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import ellipe, ellipk

EARTH_RADIUS_M = 6371000.0
RIGIDITY_PA = 30.0e9          # shear modulus used by default for all sources
POISSON = 0.25                # Poisson ratio used by default for all sources
WATER_DENSITY = 1000.0        # kg m^-3
GRAVITY = 9.81                # m s^-2
MAX_DISTANCE_M = 500e3        # validity distance of the flat half-space

_TINY = 1e-12


# ---------------------------------------------------------------------------
# Geographic helpers
# ---------------------------------------------------------------------------

def local_east_north(lat0, lon0, lat, lon):
    """Azimuthal equidistant coordinates (east, north; metres) of (lat, lon)
    around the origin (lat0, lon0), on a sphere of radius 6371 km.

    Also returns the rotation angle gamma (radians) such that a horizontal
    vector given on the projection's grid axes at the point is turned into
    local geographic east/north by rotating its azimuth by +gamma (clockwise).
    """
    p0, l0 = np.radians(lat0), np.radians(lon0)
    p, l = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    dl = l - l0
    # haversine distance (stable at small separations)
    h = np.sin((p - p0) / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(dl / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
    az = np.arctan2(np.sin(dl) * np.cos(p),
                    np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(dl))
    # azimuth at the point of the direction pointing away from the origin
    baz = np.arctan2(np.sin(-dl) * np.cos(p0),
                     np.cos(p) * np.sin(p0) - np.sin(p) * np.cos(p0) * np.cos(dl))
    away = baz + np.pi
    gamma = np.where(c > 0, away - az, 0.0)
    gamma = (gamma + np.pi) % (2 * np.pi) - np.pi
    r = EARTH_RADIUS_M * c
    return r * np.sin(az), r * np.cos(az), gamma


def _rotate_horizontal(ue, un, gamma):
    """Rotate a horizontal vector clockwise (azimuth increases) by gamma."""
    cg, sg = np.cos(gamma), np.sin(gamma)
    # azimuth convention: e = |u| sin(a), n = |u| cos(a); a -> a + gamma
    return ue * cg + un * sg, -ue * sg + un * cg


class _Source:
    """Shared geographic interface: subclasses implement `enu_local(e, n)`."""

    lat: float
    lon: float

    def displacement_at(self, lat, lon, max_distance_m=MAX_DISTANCE_M):
        """Surface displacement (n, 3) = (east, north, up) in metres at the
        points (lat, lon) (degrees; scalars or arrays). A scalar point gives
        shape (3,). If any point is farther than `max_distance_m` from the
        source (validity distance, default 500 km), one warning is issued;
        the values are returned unchanged."""
        scalar = np.ndim(lat) == 0 and np.ndim(lon) == 0
        lat = np.atleast_1d(np.asarray(lat, float))
        lon = np.atleast_1d(np.asarray(lon, float))
        e, n, gamma = local_east_north(self.lat, self.lon, lat, lon)
        if max_distance_m is not None:
            dmax = np.max(np.hypot(e, n)) if e.size else 0.0
            if dmax > max_distance_m:
                warnings.warn(f"point(s) up to {dmax / 1e3:.0f} km from the source, beyond the "
                              f"validity distance of {max_distance_m / 1e3:.0f} km",
                              stacklevel=2)
        ue, un, uz = self.enu_local(e, n)
        ue, un = _rotate_horizontal(ue, un, gamma)
        out = np.stack([ue, un, uz], axis=-1)
        return out[0] if scalar else out


# ---------------------------------------------------------------------------
# Okada (1985), finite rectangular source, surface displacement
# ---------------------------------------------------------------------------

def _safe_sum(r, a, other_sq):
    """R + a computed without cancellation: for a < 0, R + a = other_sq/(R - a)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        alt = other_sq / (r - a)
    return np.where(a >= 0, r + a, alt)


def _okada_terms(xi, eta, q, sd, cd, mr, vertical):
    """Okada (1985) eq. (25)-(30) integrand terms at one corner (xi, eta).

    Returns (ux_ss, uy_ss, uz_ss, ux_ds, uy_ds, uz_ds, ux_tf, uy_tf, uz_tf)
    without the leading factors -U1/2pi, -U2/2pi, +U3/2pi.
    mr = mu / (lambda + mu) = 1 - 2 nu.
    """
    r = np.sqrt(xi ** 2 + eta ** 2 + q ** 2)
    yt = eta * cd + q * sd          # y tilde
    dt = eta * sd - q * cd          # d tilde
    x = np.sqrt(xi ** 2 + q ** 2)   # X
    r_eta = _safe_sum(r, eta, xi ** 2 + q ** 2)
    r_xi = _safe_sum(r, xi, eta ** 2 + q ** 2)
    r_dt = _safe_sum(r, dt, xi ** 2 + yt ** 2)

    with np.errstate(divide="ignore", invalid="ignore"):
        # Singular cases (Okada 1985, after eq. 30):
        # q = 0: atan(xi eta / (q R)) = 0;  R + eta = 0: 1/(R+eta) = 0 and
        # log(R + eta) = -log(R - eta); xi = 0: I5 = 0.
        inv_r_eta = np.where(r_eta > 0, 1.0 / r_eta, 0.0)
        log_r_eta = np.where(r_eta > 0, np.log(r_eta), -np.log(r - eta))
        inv_r_xi = np.where(r_xi > 0, 1.0 / r_xi, 0.0)
        theta = np.where(q != 0, np.arctan(xi * eta / (q * r)), 0.0)

        if vertical:
            inv_r_dt = np.where(r_dt > 0, 1.0 / r_dt, 0.0)
            i1 = -mr / 2.0 * xi * q * inv_r_dt ** 2
            i3 = mr / 2.0 * (eta * inv_r_dt + yt * q * inv_r_dt ** 2 - log_r_eta)
            i4 = -mr * q * inv_r_dt
            i5 = -mr * xi * sd * inv_r_dt
        else:
            log_r_dt = np.log(r_dt)
            i4 = mr / cd * (log_r_dt - sd * log_r_eta)
            denom = xi * (r + x) * cd
            i5 = np.where(xi != 0,
                          mr * 2.0 / cd * np.arctan((eta * (x + q * cd) + x * (r + x) * sd) / denom),
                          0.0)
            i3 = mr * (yt / (cd * r_dt) - log_r_eta) + sd / cd * i4
            i1 = mr * (-xi / (cd * r_dt)) - sd / cd * i5
        i2 = mr * (-log_r_eta) - i3

        rr_eta = inv_r_eta / r       # 1 / (R (R + eta))
        rr_xi = inv_r_xi / r         # 1 / (R (R + xi))

        ux_ss = xi * q * rr_eta + theta + i1 * sd
        uy_ss = yt * q * rr_eta + q * cd * inv_r_eta + i2 * sd
        uz_ss = dt * q * rr_eta + q * sd * inv_r_eta + i4 * sd

        ux_ds = q / r - i3 * sd * cd
        uy_ds = yt * q * rr_xi + cd * theta - i1 * sd * cd
        uz_ds = dt * q * rr_xi + sd * theta - i5 * sd * cd

        ux_tf = q ** 2 * rr_eta - i3 * sd ** 2
        uy_tf = -dt * q * rr_xi - sd * (xi * q * rr_eta - theta) - i1 * sd ** 2
        uz_tf = yt * q * rr_xi + cd * (xi * q * rr_eta - theta) - i5 * sd ** 2
    return ux_ss, uy_ss, uz_ss, ux_ds, uy_ds, uz_ds, ux_tf, uy_tf, uz_tf


def okada85_surface(x, y, depth, dip_deg, length, width, u1, u2, u3, nu=POISSON):
    """Okada (1985) surface displacement in Okada's own fault coordinates.

    x along strike, y horizontal perpendicular (to the left of strike, so the
    fault dips towards -y), z up. The fault occupies 0 <= xi <= length along
    strike and 0 <= eta <= width up-dip from its lower edge, which lies at
    depth `depth` (> 0) below the line y = 0. u1, u2, u3: strike-slip,
    dip-slip and tensile dislocation of the hanging wall relative to the
    footwall (same length unit as the result).

    Returns ux, uy, uz (arrays).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    dip = np.radians(dip_deg)
    cd, sd = np.cos(dip), np.sin(dip)
    # Okada's general formulas divide by cos(dip) and lose precision near
    # 90 degrees (relative error ~1e-14 / cos^2); within 1e-4 of vertical
    # (dip > 89.994 deg) the vertical-fault formulas are used instead, which
    # changes the result by ~1e-5 relative at most.
    vertical = abs(cd) < 1e-4
    if vertical:
        cd, sd = 0.0, 1.0
    mr = 1.0 - 2.0 * nu
    p = y * cd + depth * sd
    q = y * sd - depth * cd
    total = [np.zeros(np.broadcast(x, y).shape) for _ in range(9)]
    for xi, eta, sign in ((x, p, 1.0), (x, p - width, -1.0),
                          (x - length, p, -1.0), (x - length, p - width, 1.0)):
        terms = _okada_terms(xi, eta, q, sd, cd, mr, vertical)
        for k in range(9):
            total[k] = total[k] + sign * terms[k]
    f = 1.0 / (2.0 * np.pi)
    ux = -u1 * f * total[0] - u2 * f * total[3] + u3 * f * total[6]
    uy = -u1 * f * total[1] - u2 * f * total[4] + u3 * f * total[7]
    uz = -u1 * f * total[2] - u2 * f * total[5] + u3 * f * total[8]
    return ux, uy, uz


def moment_from_mw(mw):
    """Seismic moment (N m) from moment magnitude: M0 = 10**(1.5 Mw + 9.1)."""
    return 10.0 ** (1.5 * mw + 9.1)


def mw_from_moment(m0):
    """Moment magnitude from seismic moment (N m)."""
    return (np.log10(m0) - 9.1) / 1.5


@dataclass
class RectangularFault(_Source):
    """Uniform-slip rectangular fault in an elastic half-space (Okada 1985).

    lat, lon: geographic position of the fault centroid (degrees).
    depth: centroid depth (m, positive down).
    strike, dip, rake: degrees (see module conventions).
    length (along strike), width (along dip): metres.
    slip: shear slip (m); opening: tensile opening (m).
    nu: Poisson ratio; mu: shear modulus (Pa), used only for the moment.
    """
    lat: float
    lon: float
    depth: float
    strike: float
    dip: float
    rake: float
    length: float
    width: float
    slip: float
    opening: float = 0.0
    nu: float = POISSON
    mu: float = RIGIDITY_PA

    def __post_init__(self):
        if not 0.0 < self.dip <= 90.0:
            raise ValueError("dip must be in (0, 90] degrees")
        top = self.depth - 0.5 * self.width * np.sin(np.radians(self.dip))
        if top < 0:
            raise ValueError(f"fault reaches above the surface (top depth {top:.1f} m)")
        if self.length <= 0 or self.width <= 0:
            raise ValueError("length and width must be positive")

    @property
    def moment(self):
        """Seismic moment mu * area * |slip| (N m) of the shear slip only;
        opening is not included."""
        return self.mu * self.length * self.width * abs(self.slip)

    @property
    def mw(self):
        """Moment magnitude of the shear slip; NaN when the shear slip is zero
        (for example a pure opening source)."""
        m0 = self.moment
        return mw_from_moment(m0) if m0 > 0 else float("nan")

    @classmethod
    def from_magnitude(cls, lat, lon, depth, strike, dip, rake, mw,
                       aspect=2.0, mu=RIGIDITY_PA, nu=POISSON, area=None):
        """Fault of moment magnitude `mw` with uniform slip.

        Scaling (stated, simple): rupture area A = 10**(mw - 4.0) km^2 unless
        `area` (m^2) is given, length/width = `aspect`, slip = M0 / (mu A) with
        M0 = 10**(1.5 mw + 9.1) N m and mu = 30 GPa by default. The area
        relation is the common Mw ~ log10(A / km^2) + 4 approximation for
        ordinary earthquakes (stress drop of a few MPa); slow-slip events have
        larger areas for the same moment, so pass `area` for those.
        """
        a = 10.0 ** (mw - 4.0) * 1.0e6 if area is None else float(area)
        length = np.sqrt(a * aspect)
        width = np.sqrt(a / aspect)
        slip = moment_from_mw(mw) / (mu * a)
        return cls(lat=lat, lon=lon, depth=depth, strike=strike, dip=dip, rake=rake,
                   length=length, width=width, slip=slip, nu=nu, mu=mu)

    def enu_local(self, e, n):
        """Displacement (east, north, up; m) at local plane coordinates (e, n)
        in metres relative to the surface point above the centroid."""
        e = np.asarray(e, float)
        n = np.asarray(n, float)
        st = np.radians(self.strike)
        dp = np.radians(self.dip)
        rk = np.radians(self.rake)
        u1 = self.slip * np.cos(rk)
        u2 = self.slip * np.sin(rk)
        # strike unit vector (east, north) and Okada's +y (left of strike)
        se, sn = np.sin(st), np.cos(st)
        ye, yn = -sn, se
        # Okada's origin: lower edge, at the start of the fault along strike.
        # The centroid is L/2 along strike and W/2 up-dip from it; up-dip
        # moves towards +y by cos(dip) per unit width.
        xc = e * se + n * sn
        yc = e * ye + n * yn
        x = xc + 0.5 * self.length
        y = yc + 0.5 * self.width * np.cos(dp)
        d = self.depth + 0.5 * self.width * np.sin(dp)
        ux, uy, uz = okada85_surface(x, y, d, self.dip, self.length, self.width,
                                     u1, u2, self.opening, self.nu)
        return ux * se + uy * ye, ux * sn + uy * yn, uz


# ---------------------------------------------------------------------------
# Mogi (1958) point pressure source
# ---------------------------------------------------------------------------

@dataclass
class MogiSource(_Source):
    """Point pressure source in an elastic half-space (Mogi 1958).

    lat, lon: position (degrees); depth: m (positive down);
    dvol: volume change of the cavity (m^3, positive = inflation).
    Surface displacement:
        u_r = (1 - nu) dV / pi * r / R^3,  u_z = (1 - nu) dV / pi * d / R^3,
    R^2 = r^2 + d^2. Equivalent pressure form: dV = pi a^3 dP / mu.
    """
    lat: float
    lon: float
    depth: float
    dvol: float
    nu: float = POISSON

    def __post_init__(self):
        if self.depth <= 0:
            raise ValueError("depth must be positive")

    def enu_local(self, e, n):
        e = np.asarray(e, float)
        n = np.asarray(n, float)
        rr3 = (e ** 2 + n ** 2 + self.depth ** 2) ** 1.5
        c = (1.0 - self.nu) * self.dvol / np.pi
        return c * e / rr3, c * n / rr3, c * self.depth / rr3


# ---------------------------------------------------------------------------
# Uniform disc load on the surface (integrated Boussinesq solution)
# ---------------------------------------------------------------------------

@dataclass
class DiscLoad(_Source):
    """Uniform pressure on a surface disc of an elastic half-space.

    lat, lon: disc centre (degrees); radius: m; height: load in metres of
    water (positive = added load, gives subsidence and horizontal motion
    towards the centre). Pressure q = rho_w g h with rho_w = 1000 kg m^-3,
    g = 9.81 m s^-2. Elastic constants: shear modulus mu (default 30 GPa),
    Poisson ratio nu (default 0.25).

    Boussinesq point load F (downwards) gives at distance r
        u_z = -(1 - nu) F / (2 pi mu r),  u_r = -(1 - 2 nu) F / (4 pi mu r).
    Integrated over the disc (r = distance from centre, a = radius,
    K, E complete elliptic integrals of modulus k):
        r <= a: u_z = -2 (1 - nu) q a / (pi mu) E(r/a)
        r >  a: u_z = -2 (1 - nu) q r / (pi mu) [E(a/r) - (1 - a^2/r^2) K(a/r)]
        r <= a: u_r = -(1 - 2 nu) q r / (4 mu)
        r >  a: u_r = -(1 - 2 nu) q a^2 / (4 mu r)
    A homogeneous half-space overestimates the response of the real layered
    Earth to large loads; adequate for injection tests, not for modelling.
    """
    lat: float
    lon: float
    radius: float
    height: float
    mu: float = RIGIDITY_PA
    nu: float = POISSON

    def __post_init__(self):
        if self.radius <= 0:
            raise ValueError("radius must be positive")

    @property
    def pressure(self):
        return WATER_DENSITY * GRAVITY * self.height

    def enu_local(self, e, n):
        e = np.asarray(e, float)
        n = np.asarray(n, float)
        r = np.hypot(e, n)
        a = self.radius
        q = self.pressure
        mu, nu = self.mu, self.nu
        inside = r <= a
        uz = np.empty_like(r)
        ur = np.empty_like(r)
        k_in = np.where(inside, r / a, 0.0)
        uz_in = -2.0 * (1.0 - nu) * q * a / (np.pi * mu) * ellipe(k_in ** 2)
        k_out = np.where(inside, 0.5, a / np.maximum(r, _TINY))
        uz_out = (-2.0 * (1.0 - nu) * q * r / (np.pi * mu)
                  * (ellipe(k_out ** 2) - (1.0 - k_out ** 2) * ellipk(k_out ** 2)))
        uz[...] = np.where(inside, uz_in, uz_out)
        ur[...] = np.where(inside, -(1.0 - 2.0 * nu) * q * r / (4.0 * mu),
                           -(1.0 - 2.0 * nu) * q * a ** 2 / (4.0 * mu * np.maximum(r, _TINY)))
        with np.errstate(invalid="ignore", divide="ignore"):
            ce = np.where(r > 0, e / r, 0.0)
            cn = np.where(r > 0, n / r, 0.0)
        return ur * ce, ur * cn, uz
