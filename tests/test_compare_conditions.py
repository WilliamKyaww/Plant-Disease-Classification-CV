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
        res = cc.analyse(cc.load_runs(a, "C1"), cc.load_runs(b, "C0"), n_resamples=50)
        m = res["datasets"]["plantdoc"]["models"]["resnet50"]
        self.assertGreater(m["external_change"], 0.15)
        self.assertLess(m["gap_change"], -0.15)
        self.assertGreater(m["external_change_ci"][0], 0)
        self.assertIn("p_holm", m)


if __name__ == "__main__":
    unittest.main()
