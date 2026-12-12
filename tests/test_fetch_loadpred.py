import importlib.util
import os
import unittest

_p = os.path.join(os.path.dirname(__file__), "..", "scripts", "fetch_ngl.py")
_spec = importlib.util.spec_from_file_location("fetch_ngl", _p)
fetch_ngl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_ngl)


class LoadpredJobs(unittest.TestCase):
    def test_urls_and_dirs(self):
        jobs = fetch_ngl.loadpred_jobs(["AB01", "CD02"], ["ntal", "hydl"], ["cm", "cf"])
        self.assertEqual(len(jobs), 8)
        self.assertIn(("/gps_timeseries/loadpredictions/ntal.cm/ab01", "loadpred/ntal_cm"), jobs)
        self.assertIn(("/gps_timeseries/loadpredictions/hydl.cf/cd02", "loadpred/hydl_cf"), jobs)

    def test_cmcf_has_no_version(self):
        jobs = fetch_ngl.loadpred_jobs(["AB01"], ["cmcf"], ["cm", "cf"])
        self.assertEqual(jobs, [("/gps_timeseries/loadpredictions/cmcf/ab01", "loadpred/cmcf")])

    def test_unknown_component_or_version(self):
        with self.assertRaises(ValueError):
            fetch_ngl.loadpred_jobs(["AB01"], ["foo"], ["cm"])
        with self.assertRaises(ValueError):
            fetch_ngl.loadpred_jobs(["AB01"], ["ntal"], ["xx"])

    def test_reserved_windows_name_kept_distinct_locally(self):
        self.assertEqual(fetch_ngl.safe_file_name("con"), "_con")

    def test_product_registered(self):
        self.assertEqual(set(fetch_ngl.LOADPRED_COMPONENTS),
                         {"ntal", "ntol", "hydl", "slel", "mascon", "lake", "cdec"})


if __name__ == "__main__":
    unittest.main()
