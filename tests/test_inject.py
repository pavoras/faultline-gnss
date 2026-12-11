"""Tests for injection time functions and displacement series (faultline.inject)."""
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline.inject import LogDecay, Ramp, RampAndReturn, Step, displacement_series  # noqa: E402
from faultline.sources import DiscLoad, MogiSource, RectangularFault  # noqa: E402


class TestTimeFunctions(unittest.TestCase):
    def test_step(self):
        np.testing.assert_array_equal(Step()(np.array([-2.0, -0.5, 0.0, 3.0])), [0, 0, 1, 1])

    def test_ramp(self):
        np.testing.assert_allclose(Ramp(10.0)(np.array([-1.0, 0.0, 5.0, 10.0, 20.0])),
                                   [0, 0, 0.5, 1, 1])

    def test_ramp_and_return(self):
        f = RampAndReturn(10.0, hold=5.0, return_duration=20.0)
        np.testing.assert_allclose(f(np.array([-1.0, 5.0, 10.0, 15.0, 25.0, 35.0, 50.0])),
                                   [0, 0.5, 1, 1, 0.5, 0, 0])
        g = RampAndReturn(4.0)
        np.testing.assert_allclose(g(np.array([2.0, 4.0, 6.0, 8.0])), [0.5, 1, 0.5, 0])

    def test_log_decay(self):
        f = LogDecay(tau=10.0, t_norm=100.0, step_fraction=0.3)
        v = f(np.array([-1.0, 0.0, 100.0, 1000.0]))
        self.assertEqual(v[0], 0.0)
        self.assertAlmostEqual(v[1], 0.3)
        self.assertAlmostEqual(v[2], 1.0)
        self.assertGreater(v[3], 1.0)
        t = np.linspace(0, 500, 501)
        self.assertTrue(np.all(np.diff(f(t)) > 0))
        self.assertTrue(np.all(np.diff(f(t), 2) < 1e-15))   # decaying rate
        self.assertAlmostEqual(f(np.array([1000.0]))[0],
                               0.3 + 0.7 * np.log(101.0) / np.log(11.0))   # 10 t_norm: > 1
        self.assertAlmostEqual(LogDecay(5.0, 50.0)(np.array([20.0]))[0],
                               np.log(5.0) / np.log(11.0))


class TestDisplacementSeries(unittest.TestCase):
    def test_shape_and_scaling(self):
        src = MogiSource(lat=35.0, lon=-118.0, depth=4e3, dvol=2e6)
        mjd = np.arange(55000, 55100)
        out = displacement_series(src, Ramp(20.0), 55030, 35.05, -118.02, mjd)
        self.assertEqual(out.shape, (100, 3))
        u = src.displacement_at(35.05, -118.02)
        np.testing.assert_allclose(out[:30], 0.0)
        np.testing.assert_allclose(out[40], 0.525 * u)  # midpoint: (10.5 / 20)
        np.testing.assert_allclose(out[60:], np.tile(u, (40, 1)))

    def test_all_sources(self):
        mjd = np.arange(50000, 50010, dtype=np.int32)
        srcs = [RectangularFault.from_magnitude(40.0, 20.0, 15e3, 10.0, 50.0, 90.0, 6.0),
                MogiSource(40.0, 20.0, 5e3, 1e6),
                DiscLoad(40.0, 20.0, 30e3, 0.2)]
        for s in srcs:
            out = displacement_series(s, Step(), 50005, 40.1, 20.1, mjd)
            self.assertEqual(out.shape, (10, 3))
            self.assertTrue(np.all(out[:5] == 0))
            self.assertTrue(np.all(np.isfinite(out)))
            self.assertGreater(np.abs(out[5:]).max(), 0)


class TestDayConvention(unittest.TestCase):
    """A daily solution d is the mean over [d, d + 1) in MJD."""

    def setUp(self):
        self.src = MogiSource(lat=35.0, lon=-118.0, depth=4e3, dvol=2e6)
        self.u = self.src.displacement_at(35.02, -118.0)
        self.mjd = np.arange(55000, 55010)

    def series(self, tf, t0, mjd=None):
        return displacement_series(self.src, tf, t0, 35.02, -118.0,
                                   self.mjd if mjd is None else mjd)

    def test_step_integer_onset(self):
        f = self.series(Step(), 55005)[:, 2] / self.u[2]
        np.testing.assert_allclose(f, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    def test_step_fractional_onset(self):
        f = self.series(Step(), 55005.25)[:, 2] / self.u[2]
        np.testing.assert_allclose(f, [0, 0, 0, 0, 0, 0.75, 1, 1, 1, 1])
        f = self.series(Step(), 55004.9)[:, 2] / self.u[2]
        np.testing.assert_allclose(f, [0, 0, 0, 0, 0.1, 1, 1, 1, 1, 1])

    def test_ramp_midpoint(self):
        f = self.series(Ramp(4.0), 55005)[:, 2] / self.u[2]
        np.testing.assert_allclose(f, [0, 0, 0, 0, 0, 0.125, 0.375, 0.625, 0.875, 1])
        f = self.series(Ramp(4.0), 55005.5)[:, 2] / self.u[2]
        np.testing.assert_allclose(f, [0, 0, 0, 0, 0, 0, 0.25, 0.5, 0.75, 1])

    def test_scalar_mjd_and_nan(self):
        out = self.series(Step(), 55005, mjd=55006)
        self.assertEqual(out.shape, (1, 3))
        with self.assertRaises(ValueError):
            self.series(Step(), 55005, mjd=np.array([55000.0, np.nan]))
        with self.assertRaises(ValueError):
            self.series(Step(), float("nan"))

    def test_distance_warning(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            displacement_series(self.src, Step(), 55005, 35.0, -110.0, self.mjd)
        self.assertEqual(len(w), 1)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            displacement_series(self.src, Step(), 55005, 35.5, -118.0, self.mjd)
        self.assertEqual(len(w), 0)


if __name__ == "__main__":
    unittest.main()
