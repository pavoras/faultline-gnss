import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from faultline import field_inject as fi  # noqa: E402
from faultline import station_stage as ss  # noqa: E402


class TestFieldInject(unittest.TestCase):
    def setUp(self):
        self.grid = ss.grid_times(7, end_mjd=58119)

    def test_ramp_displacement(self):
        d = fi.ramp_displacement([100.0, 110.0], 4, (1.0, -2.0, 0.0), 95, 120)
        self.assertEqual(d.shape, (26, 3))
        np.testing.assert_allclose(d[:5], 0.0)                               # before the first onset
        np.testing.assert_allclose(d[104 - 95], (1.0, -2.0, 0.0))          # first ramp complete
        np.testing.assert_allclose(d[-1], (2.0, -4.0, 0.0))                 # both ramps: offsets add up
        np.testing.assert_allclose(d[101 - 95, 0], 0.375)                   # midpoint of day 101: 1.5 / 4

    def test_increment_of_a_step_is_the_d2_response_over_the_scale(self):
        onset = 55000
        disp = fi.ramp_displacement([onset], 1, (2.0, 0.0, -1.0), onset - 5, onset + 5)
        s = np.full((len(self.grid), 3), 0.5)
        dz = fi.z_increment(disp, onset - 5, self.grid, 7, s)
        # d2 of a step: +a when the step lies between the centre and the after window, -a between before
        # and centre, 0 when all windows are on one side
        self.assertAlmostEqual(dz[:, 0].max(), 4.0)
        self.assertAlmostEqual(dz[:, 0].min(), -4.0)
        self.assertAlmostEqual(dz[:, 2].max(), 2.0)
        far = np.abs(self.grid - onset) > 2 * 7
        np.testing.assert_array_equal(dz[far], 0.0)
        # every grid time whose windows hold the step is touched, none other
        self.assertTrue(np.all(np.abs(self.grid[dz[:, 0] != 0] - onset) <= 1.5 * 7 + 1))

    def test_scale_per_year_and_site(self):
        scale = np.full((3, 4, 3), np.nan, dtype=np.float32)
        years = np.array([2008, 2009, 2010, 2011], dtype=np.int16)
        scale[0, 1] = 1.0
        scale[1, 1] = 3.0
        scale[1, 3] = 4.0
        sy = fi.site_year_scale(scale, [0, 1])
        np.testing.assert_allclose(sy[1], 2.0)                              # median of the two stations
        np.testing.assert_allclose(sy[3], 4.0)
        self.assertTrue(np.isnan(sy[0]).all())
        grid = np.array([ss.year_start_mjd(y) + 10 for y in (2007, 2009, 2010, 2011)])
        on = fi.scale_on_grid(sy, years, grid)
        # 2007 and 2009: year 2009; 2010: nearest finite (2009 and 2011 tie -> the later); 2011: 4
        np.testing.assert_allclose(on[:, 0], [2.0, 2.0, 4.0, 4.0])

    def test_add_clips_and_keeps_gaps(self):
        z = [np.array([0.0, np.nan, 7.5], dtype=np.float32)] * 3
        dz = np.ones((3, 3))
        out = fi.add(z, dz)
        np.testing.assert_array_equal(out[0][[0, 2]], [1.0, 8.0])
        self.assertTrue(np.isnan(out[0][1]))


if __name__ == "__main__":
    unittest.main()
