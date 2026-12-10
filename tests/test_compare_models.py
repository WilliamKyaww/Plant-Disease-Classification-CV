import shutil
import tempfile
import unittest

import numpy as np

from src import compare_models as cm
from src import metrics_v2
from tests.test_score_external import _write_run


class TestCompareModels(unittest.TestCase):
    def test_holm(self):
        adj = cm.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)   # monotone: never below the previous one

    def test_fast_macro_f1_matches_metrics(self):
        rng = np.random.default_rng(1)
        y, p = rng.integers(0, 15, 400), rng.integers(0, 15, 400)
        k = np.array([0, 3, 5, 9])
        self.assertAlmostEqual(cm._macro_f1_fast(y, p, k), metrics_v2.macro_f1(y, p, k))

    def test_worse_family_has_larger_gap(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        rng = np.random.default_rng(0)
        for m, wrong in (("resnet50", 0.6), ("convnext_tiny", 0.6), ("vit_small", 0.2), ("swin_tiny", 0.2)):
            for s in (41, 42):
                _write_run(tmp, m, s, wrong_external=wrong, rng=rng)
        res = cm.analyse(cm.load_runs(tmp, "C0"), n_resamples=60)
        c = res["datasets"]["plantdoc"]["comparisons"]["transformers_vs_cnns"]
        self.assertLess(c["gap_a_minus_gap_b"], -0.2)     # transformers lose less here
        self.assertLess(c["ci"][1], 0)
        self.assertIn("p_holm", c)


if __name__ == "__main__":
    unittest.main()
