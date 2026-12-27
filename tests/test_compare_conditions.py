import os
import shutil
import tempfile
import unittest

import numpy as np

from src import compare_conditions as cc
from tests.test_score_external import _write_run


class TestCompareConditions(unittest.TestCase):
    def test_better_condition_shows_a_positive_change_and_narrower_gap(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        rng = np.random.default_rng(0)
        a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        for s in (41, 42):
            _write_run(b, "resnet50", s, wrong_external=0.6, rng=rng)
            _write_run(a, "resnet50", s, wrong_external=0.3, rng=rng)
        for folder, cond in ((a, "C1"), (b, "C0")):
            for run in os.listdir(folder):
                path = os.path.join(folder, run, "run_record.json")
                text = open(path).read().replace('"condition": "C0"', f'"condition": "{cond}"')
                open(path, "w").write(text)
        res = cc.analyse(cc.load_runs(a, "C1"), cc.load_runs(b, "C0"), n_resamples=50,
                         required_seeds=(41, 42))
        m = res["datasets"]["plantdoc"]["models"]["resnet50"]
        self.assertGreater(m["external_change"], 0.15)
        self.assertLess(m["gap_change"], -0.15)
        self.assertGreater(m["external_change_ci"][0], 0)
        self.assertIn("p_holm", m)
        # A clear difference: no resample crosses zero, so p is reported as below resolution.
        self.assertTrue(m["p_below_resolution"])
        self.assertEqual(res["p_resolution"], 1 / 50)
        # The default requires seeds 41 to 43 exactly once per model and condition.
        with self.assertRaisesRegex(ValueError, "seeds"):
            cc.analyse(cc.load_runs(a, "C1"), cc.load_runs(b, "C0"), n_resamples=5)

    def test_seed_check(self):
        runs = [{"record": {"config": {"model": "m", "seed": s}}} for s in (41, 42, 43)]
        cc.check_seeds(runs, ["m"], "x")
        with self.assertRaises(ValueError):
            cc.check_seeds(runs + runs[:1], ["m"], "x")          # a seed twice
        with self.assertRaises(ValueError):
            cc.check_seeds(runs[:2], ["m"], "x")                 # a seed missing


if __name__ == "__main__":
    unittest.main()
