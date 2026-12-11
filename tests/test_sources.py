"""Tests for the synthetic deformation sources (faultline.sources).

Kinds of check:
* published check values: Okada (1985) Table 2, finite rectangular source;
* independent numerical checks: the finite Okada solution against a numerical
  surface integral of Okada's point-source formulas (written out separately
  here); a Mogi source against three orthogonal small tensile Okada cracks;
  the disc load against a direct integration of Boussinesq point loads;
  the projection's horizontal rotation against a finite-difference gradient
  of great-circle distance;
* closed formulas written independently here (Mogi in pressure form, disc
  centre value, point-load far field);
* internal properties: symmetry, sign conventions, continuity, decay.
"""
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline.sources import (DiscLoad, MogiSource, RectangularFault,  # noqa: E402
                               local_east_north, moment_from_mw, okada85_surface)


# ---------------------------------------------------------------------------
# Okada (1985) point source, eq. (19)-(24), written out independently
# ---------------------------------------------------------------------------

def okada_point(x, y, d, dip_deg, u1, u2, u3, nu=0.25):
    """Surface displacement of a point dislocation with potency u*dA = 1 per
    unit of u, source at (0, 0, -d), Okada (1985) point-source formulas."""
    dl = np.radians(dip_deg)
    sd, cd = np.sin(dl), np.cos(dl)
    m = 1.0 - 2.0 * nu
    p = y * cd + d * sd
    q = y * sd - d * cd
    r = np.sqrt(x * x + y * y + d * d)
    i1 = m * y * (1 / (r * (r + d) ** 2) - x * x * (3 * r + d) / (r ** 3 * (r + d) ** 3))
    i2 = m * x * (1 / (r * (r + d) ** 2) - y * y * (3 * r + d) / (r ** 3 * (r + d) ** 3))
    i3 = m * x / r ** 3 - i2
    i4 = m * (-x * y * (2 * r + d) / (r ** 3 * (r + d) ** 2))
    i5 = m * (1 / (r * (r + d)) - x * x * (2 * r + d) / (r ** 3 * (r + d) ** 2))
    c = 1 / (2 * np.pi)
    ux = (-u1 * c * (3 * x * x * q / r ** 5 + i1 * sd)
          - u2 * c * (3 * x * p * q / r ** 5 - i3 * sd * cd)
          + u3 * c * (3 * x * q * q / r ** 5 - i3 * sd * sd))
    uy = (-u1 * c * (3 * x * y * q / r ** 5 + i2 * sd)
          - u2 * c * (3 * y * p * q / r ** 5 - i1 * sd * cd)
          + u3 * c * (3 * y * q * q / r ** 5 - i1 * sd * sd))
    uz = (-u1 * c * (3 * x * d * q / r ** 5 + i4 * sd)
          - u2 * c * (3 * d * p * q / r ** 5 - i5 * sd * cd)
          + u3 * c * (3 * d * q * q / r ** 5 - i5 * sd * sd))
    return np.array([ux, uy, uz])


def integrate_point_sources(x, y, d, dip_deg, length, width, u, n=48):
    """Gauss-Legendre surface integral of point sources over the fault
    (Okada coordinates: lower edge at depth d, 0<=xi<=L, 0<=eta<=W)."""
    g, w = np.polynomial.legendre.leggauss(n)
    xi = 0.5 * length * (g + 1)
    eta = 0.5 * width * (g + 1)
    wx = 0.5 * length * w
    we = 0.5 * width * w
    dl = np.radians(dip_deg)
    XI, ETA = np.meshgrid(xi, eta, indexing="ij")
    W = np.outer(wx, we)
    vals = okada_point(x - XI, y - ETA * np.cos(dl), d - ETA * np.sin(dl), dip_deg, *u)
    return np.array([np.sum(v * W) for v in vals])


class TestOkadaPublished(unittest.TestCase):
    def test_table2_finite_source(self):
        # Okada (1985), Table 2, finite rectangular source: x=2, y=3, d=4,
        # dip=70, L=3, W=2, lambda=mu; values for unit dislocation.
        expected = {
            (1, 0, 0): (-8.689e-3, -4.298e-3, -2.747e-3),
            (0, 1, 0): (-4.682e-3, -3.527e-2, -3.564e-2),
            (0, 0, 1): (-2.660e-4, 1.056e-2, 3.214e-3),
        }
        for u, ref in expected.items():
            got = okada85_surface(2.0, 3.0, 4.0, 70.0, 3.0, 2.0, *u)
            for g, r in zip(got, ref):
                # four significant digits as printed
                self.assertLess(abs(g - r), 0.5001 * 10 ** (np.floor(np.log10(abs(r))) - 3),
                                msg=f"u={u}: {g} vs {r}")

    def test_table2_vertical_cases(self):
        # Okada (1985), Table 2, cases 3 and 4 (dip 90, L=3, W=2, lambda=mu,
        # point x=y=0 above the start of the lower edge). Numbers taken from
        # the encoded table in IPGP deformation-lib, okada/okada85_checklist.m,
        # https://raw.githubusercontent.com/IPGP/deformation-lib/master/okada/okada85_checklist.m
        # Case 4 uses U1 = -1 for strike slip (rake 180 there, as in that file).
        cases = [
            (4.0, (1, 0, 0), (0.0, 5.253e-3, 0.0)),
            (4.0, (0, 1, 0), (0.0, 0.0, 0.0)),
            (4.0, (0, 0, 1), (1.223e-2, 0.0, -1.606e-2)),
            (6.0, (-1, 0, 0), (0.0, -1.303e-3, 0.0)),
            (6.0, (0, 1, 0), (0.0, 0.0, 0.0)),
            (6.0, (0, 0, 1), (3.507e-3, 0.0, -7.740e-3)),
        ]
        for d, u, ref in cases:
            got = okada85_surface(0.0, 0.0, d, 90.0, 3.0, 2.0, *u)
            for g, r in zip(got, ref):
                tol = 1e-10 if r == 0 else 0.5001 * 10 ** (np.floor(np.log10(abs(r))) - 3)
                self.assertLess(abs(g - r), tol, msg=f"d={d} u={u}: {g} vs {r}")


class TestOkadaIndependent(unittest.TestCase):
    def test_finite_equals_integrated_point_sources(self):
        pts = [(2.0, 3.0), (-3.0, 1.0), (5.0, -4.0), (1.5, 8.0), (-6.0, -6.0)]
        for dip in (30.0, 70.0, 90.0):
            for u in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                for x, y in pts:
                    a = np.array(okada85_surface(x, y, 4.0, dip, 3.0, 2.0, *u))
                    b = integrate_point_sources(x, y, 4.0, dip, 3.0, 2.0, u)
                    scale = max(np.abs(b).max(), 1e-6)
                    self.assertLess(np.abs(a - b).max() / scale, 1e-6,
                                    msg=f"dip={dip} u={u} at {(x, y)}: {a} vs {b}")

    def test_near_vertical_continuity(self):
        for u in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            a = np.array(okada85_surface(2.0, 3.0, 4.0, 90.0, 3.0, 2.0, *u))
            for dip in (89.9, 89.99, 89.999, 89.9999):
                b = np.array(okada85_surface(2.0, 3.0, 4.0, dip, 3.0, 2.0, *u))
                tol = 5e-2 * (90 - dip) + 2e-5  # smooth physical change plus rounding
                self.assertLess(np.abs(a - b).max() / np.abs(a).max(), tol, msg=f"{dip} {u}")


def fault(**kw):
    base = dict(lat=0.0, lon=0.0, depth=10e3, strike=0.0, dip=45.0, rake=90.0,
                length=20e3, width=10e3, slip=1.0)
    base.update(kw)
    return RectangularFault(**base)


class TestOkadaNearVertical(unittest.TestCase):
    def test_near_vertical_against_point_integral(self):
        # The general formulas must be used (and accurate) at 89.9 and 89.99
        # degrees; switching to the vertical formulas too early would fail.
        for dip in (89.9, 89.99):
            for u in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                for x, y in ((2.0, 3.0), (-3.0, 1.0), (5.0, -4.0)):
                    a = np.array(okada85_surface(x, y, 4.0, dip, 3.0, 2.0, *u))
                    b = integrate_point_sources(x, y, 4.0, dip, 3.0, 2.0, u)
                    self.assertLess(np.abs(a - b).max() / np.abs(b).max(), 1e-5,
                                    msg=f"dip={dip} u={u} at {(x, y)}")

    def test_dip_validation(self):
        for dip in (0.0, 91.0, -10.0):
            with self.assertRaises(ValueError):
                fault(dip=dip)

    def test_mw_without_shear_slip(self):
        f = fault(slip=0.0, opening=1.0)
        self.assertTrue(np.isnan(f.mw))

    def test_distance_warning(self):
        m = MogiSource(lat=0.0, lon=0.0, depth=5e3, dvol=1e6)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            u = m.displacement_at([0.0, 0.0, 10.0], [1.0, 6.0, 0.0])
        self.assertEqual(len(w), 1)
        self.assertTrue(np.all(np.isfinite(u)))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m.displacement_at([0.0, 1.0], [1.0, 0.0])
        self.assertEqual(len(w), 0)


class TestOkadaConventions(unittest.TestCase):
    def test_thrust_uplifts_hanging_wall(self):
        f = fault(strike=0.0, dip=30.0, rake=90.0)  # dips to the east
        ue, un, uz = f.enu_local(np.array([5e3, -15e3]), np.array([0.0, 0.0]))
        self.assertGreater(uz[0], 0.0)       # above the hanging wall
        self.assertLess(ue[0], 0.0)          # hanging wall moves up-dip = west
        self.assertLess(abs(uz[1]), uz[0])

    def test_normal_fault_subsides(self):
        f = fault(strike=0.0, dip=60.0, rake=-90.0)
        _, _, uz = f.enu_local(np.array([4e3]), np.array([0.0]))
        self.assertLess(uz[0], 0.0)

    def test_left_lateral_sense(self):
        f = fault(strike=0.0, dip=90.0, rake=0.0)   # north-striking, left-lateral
        ue, un, uz = f.enu_local(np.array([3e3, -3e3]), np.array([0.0, 0.0]))
        self.assertGreater(un[0], 0.0)       # east side moves north
        self.assertLess(un[1], 0.0)
        g = fault(strike=90.0, dip=90.0, rake=180.0)  # east-striking, right-lateral
        ue, un, uz = g.enu_local(np.array([0.0, 0.0]), np.array([3e3, -3e3]))
        self.assertGreater(ue[0], 0.0)       # north side moves east
        self.assertLess(ue[1], 0.0)

    def test_opening(self):
        sill = fault(dip=1e-6, rake=0.0, slip=0.0, opening=1.0)
        self.assertGreater(sill.enu_local(np.array([0.0]), np.array([0.0]))[2][0], 0.0)
        dyke = fault(dip=90.0, rake=0.0, slip=0.0, opening=1.0, depth=8e3)
        ue, _, _ = dyke.enu_local(np.array([2e3, -2e3]), np.array([0.0, 0.0]))
        self.assertGreater(ue[0], 0.0)
        self.assertLess(ue[1], 0.0)

    def test_strike_rotation(self):
        # the same fault rotated by 90 deg gives the rotated field
        a = fault(strike=0.0, dip=50.0, rake=30.0)
        b = fault(strike=90.0, dip=50.0, rake=30.0)
        e = np.array([3e3, -7e3, 12e3])
        n = np.array([5e3, 2e3, -9e3])
        ua = np.array(a.enu_local(e, n))
        # rotating coordinates clockwise by 90: (e, n) -> (n, -e)
        ub = np.array(b.enu_local(n, -e))
        np.testing.assert_allclose(ub[0], ua[1], atol=1e-12)
        np.testing.assert_allclose(ub[1], -ua[0], atol=1e-12)
        np.testing.assert_allclose(ub[2], ua[2], atol=1e-12)


class TestOkadaSymmetry(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.e = rng.uniform(-40e3, 40e3, 50)
        self.n = rng.uniform(-40e3, 40e3, 50)

    def test_vertical_strike_slip(self):
        f = fault(dip=90.0, rake=0.0)
        ue, un, uz = f.enu_local(self.e, self.n)
        ue2, un2, uz2 = f.enu_local(-self.e, self.n)   # mirror across fault plane
        np.testing.assert_allclose(ue2, ue, atol=1e-12)
        np.testing.assert_allclose(un2, -un, atol=1e-12)
        np.testing.assert_allclose(uz2, -uz, atol=1e-12)
        ue3, un3, uz3 = f.enu_local(-self.e, -self.n)  # 180 deg rotation
        np.testing.assert_allclose(ue3, -ue, atol=1e-12)
        np.testing.assert_allclose(un3, -un, atol=1e-12)
        np.testing.assert_allclose(uz3, uz, atol=1e-12)

    def test_net_vertical_volume_strike_slip(self):
        f = fault(dip=90.0, rake=0.0)
        x = np.linspace(-200e3, 200e3, 401)
        E, N = np.meshgrid(x, x)
        _, _, uz = f.enu_local(E, N)
        self.assertLess(abs(uz.sum()) / np.abs(uz).sum(), 1e-10)

    def test_dip_slip_mirror_along_strike(self):
        for dip in (40.0, 90.0):
            f = fault(dip=dip, rake=90.0)
            ue, un, uz = f.enu_local(self.e, self.n)
            ue2, un2, uz2 = f.enu_local(self.e, -self.n)
            np.testing.assert_allclose(ue2, ue, atol=1e-12)
            np.testing.assert_allclose(un2, -un, atol=1e-12)
            np.testing.assert_allclose(uz2, uz, atol=1e-12)

    def test_vertical_tensile_mirror(self):
        f = fault(dip=90.0, rake=0.0, slip=0.0, opening=1.0)
        ue, un, uz = f.enu_local(self.e, self.n)
        ue2, un2, uz2 = f.enu_local(-self.e, self.n)
        np.testing.assert_allclose(ue2, -ue, atol=1e-12)
        np.testing.assert_allclose(un2, un, atol=1e-12)
        np.testing.assert_allclose(uz2, uz, atol=1e-12)


class TestOkadaSingularities(unittest.TestCase):
    def test_continuity_on_singular_lines(self):
        # Points exactly on the lines xi = 0 (ends of the fault along strike),
        # on q = 0 (up-dip extension of the fault plane reaches the surface)
        # and above the fault edges, versus points 1 mm away.
        for dip in (35.0, 90.0):
            f = fault(dip=dip, rake=37.0, opening=0.3)
            d_low = f.depth + 0.5 * f.width * np.sin(np.radians(dip))
            y_q0 = d_low / np.tan(np.radians(dip)) if dip < 90 else 0.0
            # local coordinates: strike north, Okada y = -east, origin at
            # lower edge = (east = cos(dip) W/2, north = -L/2)
            e0 = 0.5 * f.width * np.cos(np.radians(dip))
            pts = [(e0 - y_q0, 3e3), (e0 - y_q0, -f.length / 2), (2e3, -f.length / 2),
                   (2e3, f.length / 2), (0.0, 0.0), (e0, 0.0),
                   (e0 - f.width * np.cos(np.radians(dip)), 0.0)]
            for e, n in pts:
                u0 = np.array(f.enu_local(np.array([e]), np.array([n])))[:, 0]
                self.assertTrue(np.all(np.isfinite(u0)), msg=f"{dip} {(e, n)}")
                for de, dn in ((1e-3, 0), (-1e-3, 0), (0, 1e-3), (0, -1e-3)):
                    u1 = np.array(f.enu_local(np.array([e + de]), np.array([n + dn])))[:, 0]
                    self.assertLess(np.abs(u1 - u0).max(), 1e-6, msg=f"{dip} {(e, n)} {u0} {u1}")

    def test_point_like_far_field_decay(self):
        # A small fault behaves as a point source: surface displacement decays
        # as 1/r^2 at distances >> depth (strain would decay as 1/r^3); the
        # corrections are of order depth/r, so distances are 400-800 times the depth.
        f = fault(depth=5e3, dip=60.0, rake=45.0, length=500.0, width=500.0)
        r = np.array([2000e3, 4000e3])
        az = np.radians(30.0)
        u = np.array(f.enu_local(r * np.sin(az), r * np.cos(az)))
        ratio = np.linalg.norm(u[:, 0]) / np.linalg.norm(u[:, 1])
        self.assertAlmostEqual(ratio, 4.0, delta=0.03)


class TestFromMagnitude(unittest.TestCase):
    def test_moment_round_trip(self):
        f = RectangularFault.from_magnitude(10.0, 20.0, 20e3, 30.0, 40.0, 90.0, 6.5, aspect=2.0)
        self.assertAlmostEqual(f.mw, 6.5, places=10)
        self.assertAlmostEqual(f.length / f.width, 2.0)
        self.assertAlmostEqual(f.length * f.width, 10 ** 2.5 * 1e6, delta=1.0)
        self.assertAlmostEqual(moment_from_mw(6.0), 10 ** 18.1)

    def test_rejects_fault_above_surface(self):
        with self.assertRaises(ValueError):
            RectangularFault.from_magnitude(0, 0, 2e3, 0, 30, 90, 7.5)


class TestMogi(unittest.TestCase):
    def test_closed_formula_pressure_form(self):
        mu, a, dp, d = 30e9, 500.0, 10e6, 4e3
        dv = np.pi * a ** 3 * dp / mu
        m = MogiSource(lat=0.0, lon=0.0, depth=d, dvol=dv)
        r = np.array([0.0, 3e3])
        ue, un, uz = m.enu_local(r, np.zeros(2))
        # Mogi (1958) in pressure form for nu = 0.25: uz = 3 a^3 dP d / (4 mu R^3)
        R3 = (r ** 2 + d ** 2) ** 1.5
        np.testing.assert_allclose(uz, 3 * a ** 3 * dp * d / (4 * mu * R3), rtol=1e-12)
        np.testing.assert_allclose(ue, 3 * a ** 3 * dp * r / (4 * mu * R3), rtol=1e-12, atol=1e-18)
        self.assertEqual(int(np.argmax(m.enu_local(np.linspace(-1e4, 1e4, 201), np.zeros(201))[2])), 100)

    def test_equals_three_orthogonal_cracks(self):
        # An isotropic source equals three orthogonal tensile dislocations of
        # equal potency P; its cavity volume change is
        # dV = (3 lambda + 2 mu) / (lambda + 2 mu) * P  (= 5/3 P for nu = 0.25).
        d, s, op = 5e3, 50.0, 1.0
        P = op * s * s
        nu = 0.25
        lam_over_mu = 2 * nu / (1 - 2 * nu)
        dv = (3 * lam_over_mu + 2) / (lam_over_mu + 2) * P
        mogi = MogiSource(lat=0.0, lon=0.0, depth=d, dvol=dv)
        cracks = [RectangularFault(lat=0.0, lon=0.0, depth=d, strike=st, dip=dp, rake=0.0,
                                   length=s, width=s, slip=0.0, opening=op)
                  for st, dp in ((0.0, 90.0), (90.0, 90.0), (0.0, 1e-9))]
        e = np.array([0.0, 2e3, 5e3, -7e3, 12e3])
        n = np.array([0.0, 1e3, -5e3, 3e3, 0.0])
        um = np.array(mogi.enu_local(e, n))
        uc = sum(np.array(c.enu_local(e, n)) for c in cracks)
        scale = np.abs(um).max()
        self.assertLess(np.abs(uc - um).max() / scale, 1e-3)


def disc_by_rays(a, q, mu, nu, xs, ys, n=20000):
    """Integrate Boussinesq point loads over the disc of radius a centred at
    the origin, in polar coordinates centred on the observation point: each
    ray contributes (chord length inside the disc) for both u_z and u_h."""
    th = (np.arange(n) + 0.5) * 2 * np.pi / n
    c, s = np.cos(th), np.sin(th)
    b = xs * c + ys * s
    disc = b * b - (xs * xs + ys * ys - a * a)
    sq = np.sqrt(np.maximum(disc, 0.0))
    r1 = np.maximum(-b - sq, 0.0)
    r2 = np.maximum(-b + sq, 0.0)
    chord = np.where(disc > 0, r2 - r1, 0.0)
    dth = 2 * np.pi / n
    uz = -(1 - nu) * q / (2 * np.pi * mu) * np.sum(chord) * dth
    # horizontal: points towards each load element (direction th from the station)
    k = (1 - 2 * nu) * q / (4 * np.pi * mu)
    ue = k * np.sum(chord * c) * dth
    un = k * np.sum(chord * s) * dth
    return ue, un, uz


class TestDiscLoad(unittest.TestCase):
    def setUp(self):
        self.load = DiscLoad(lat=0.0, lon=0.0, radius=50e3, height=0.5)
        self.q = 1000.0 * 9.81 * 0.5

    def test_centre_value(self):
        _, _, uz = self.load.enu_local(np.array([0.0]), np.array([0.0]))
        # centre of a uniformly loaded circle: w = 2 (1 - nu^2) q a / E
        E = 2 * 30e9 * 1.25
        self.assertAlmostEqual(uz[0], -2 * (1 - 0.25 ** 2) * self.q * 50e3 / E, delta=1e-12)

    def test_against_direct_integration(self):
        for x, y in ((10e3, 5e3), (30e3, -35e3), (49e3, 0.0), (60e3, 20e3), (-150e3, 80e3)):
            got = np.array(self.load.enu_local(np.array([x]), np.array([y])))[:, 0]
            ref = np.array(disc_by_rays(50e3, self.q, 30e9, 0.25, x, y))
            self.assertLess(np.abs(got - ref).max() / np.abs(ref).max(), 1e-5,
                            msg=f"{(x, y)}: {got} vs {ref}")

    def test_far_field_point_load_and_continuity(self):
        r = 2000e3
        ue, _, uz = self.load.enu_local(np.array([r]), np.array([0.0]))
        F = self.q * np.pi * 50e3 ** 2
        self.assertAlmostEqual(uz[0] / (-(1 - 0.25) * F / (2 * np.pi * 30e9 * r)), 1.0, places=3)
        self.assertAlmostEqual(ue[0] / (-(1 - 0.5) * F / (4 * np.pi * 30e9 * r)), 1.0, places=10)
        a = 50e3
        u_in = np.array(self.load.enu_local(np.array([a * (1 - 1e-9)]), np.array([0.0])))
        u_out = np.array(self.load.enu_local(np.array([a * (1 + 1e-9)]), np.array([0.0])))
        np.testing.assert_allclose(u_in, u_out, rtol=1e-6)

    def test_signs(self):
        ue, un, uz = self.load.enu_local(np.array([20e3, 0.0]), np.array([0.0, -80e3]))
        self.assertTrue(np.all(uz < 0))
        self.assertLess(ue[0], 0.0)      # east of centre moves west
        self.assertGreater(un[1], 0.0)   # south of centre moves north


class TestGeography(unittest.TestCase):
    def test_small_offsets(self):
        e, n, g = local_east_north(45.0, 10.0, 45.0 + 0.01, 10.0 + 0.01)
        self.assertAlmostEqual(n, 6371e3 * np.radians(0.01), delta=1.0)
        self.assertAlmostEqual(e, 6371e3 * np.radians(0.01) * np.cos(np.radians(45.005)), delta=1.0)

    def test_distance_preserved(self):
        e, n, _ = local_east_north(60.0, 0.0, 61.0, 4.0)
        p0, p1, dl = np.radians(60.0), np.radians(61.0), np.radians(4.0)
        c = np.arccos(np.sin(p0) * np.sin(p1) + np.cos(p0) * np.cos(p1) * np.cos(dl))
        self.assertAlmostEqual(np.hypot(e, n), 6371e3 * c, delta=1e-3)

    def test_radial_direction_at_station(self):
        # A Mogi source's horizontal displacement must point along the gradient
        # of great-circle distance from the source, evaluated at the station by
        # finite differences in local east/north (independent of the rotation).
        m = MogiSource(lat=62.0, lon=-150.0, depth=5e3, dvol=1e7)
        for lat, lon in ((62.0, -144.0), (60.5, -153.0), (63.5, -150.0)):
            u = m.displacement_at(lat, lon)

            def dist(la, lo):
                e, n, _ = local_east_north(62.0, -150.0, la, lo)
                return np.hypot(e, n)
            h = 1e-5
            ge = (dist(lat, lon + h) - dist(lat, lon - h)) / (2 * 6371e3 * np.radians(h) * np.cos(np.radians(lat)))
            gn = (dist(lat + h, lon) - dist(lat - h, lon)) / (2 * 6371e3 * np.radians(h))
            ang = np.arctan2(u[0], u[1]) - np.arctan2(ge, gn)
            self.assertLess(abs((ang + np.pi) % (2 * np.pi) - np.pi), 1e-5, msg=f"{lat},{lon}")

    def test_displacement_at_shapes(self):
        m = MogiSource(lat=0.0, lon=0.0, depth=5e3, dvol=1e6)
        self.assertEqual(m.displacement_at(0.1, 0.1).shape, (3,))
        self.assertEqual(m.displacement_at([0.1, 0.2], [0.0, 0.0]).shape, (2, 3))
        u = m.displacement_at(0.0, 0.0)
        np.testing.assert_allclose(u[:2], 0.0, atol=1e-15)
        self.assertAlmostEqual(u[2], 0.75 * 1e6 / (np.pi * 25e6))


if __name__ == "__main__":
    unittest.main()
