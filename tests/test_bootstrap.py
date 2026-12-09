import functools
import unittest

import numpy as np

from src import bootstrap as bs
from src import metrics_v2 as mt

ACC = functools.partial(mt.accuracy, classes=range(15))


class TestBootstrap(unittest.TestCase):
    def test_identical_systems_have_zero_difference(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 3, 200)
        p = np.where(rng.random(200) < 0.7, y, (y + 1) % 3)
        res = bs.bootstrap(y, [p, p], [str(i) for i in range(200)], ACC, preds_b=[p, p], n_resamples=200)
        self.assertEqual(res["a_minus_b"]["estimate"], 0.0)
        self.assertEqual(res["a_minus_b"]["interval"], [0.0, 0.0])

    def test_perfect_predictions_give_a_degenerate_interval(self):
        y = np.repeat(np.arange(3), 20)
        res = bs.bootstrap(y, [y], [str(i) for i in range(60)], ACC, n_resamples=100)
        self.assertEqual(res["a"]["interval"], [1.0, 1.0])

    def test_interval_width_matches_the_binomial_answer(self):
        # Accuracy 0.8 on 2,000 independent images: the 95% interval half-width is
        # about 1.96 * sqrt(0.8 * 0.2 / 2000) = 0.0175.
        n = 2000
        y = np.zeros(n, dtype=int)
        p = np.zeros(n, dtype=int)
        p[: int(0.2 * n)] = 1
        res = bs.bootstrap(y, [p], [str(i) for i in range(n)], ACC, n_resamples=2000, seed=1)
        low, high = res["a"]["interval"]
        self.assertAlmostEqual(res["a"]["estimate"], 0.8)
        self.assertAlmostEqual((high - low) / 2, 1.96 * np.sqrt(0.8 * 0.2 / n), delta=0.003)

    def test_groups_widen_the_interval(self):
        # 100 leaves photographed 10 times each, all right or all wrong per leaf:
        # resampling leaves must give a wider interval than resampling images.
        y = np.zeros(1000, dtype=int)
        leaf_correct = np.arange(100) < 80
        p = np.where(np.repeat(leaf_correct, 10), 0, 1)
        leaves = [f"leaf{i // 10}" for i in range(1000)]
        images = [str(i) for i in range(1000)]
        by_leaf = bs.bootstrap(y, [p], leaves, ACC, n_resamples=1000)
        by_image = bs.bootstrap(y, [p], images, ACC, n_resamples=1000)
        width = lambda r: r["a"]["interval"][1] - r["a"]["interval"][0]
        self.assertGreater(width(by_leaf), 2.5 * width(by_image))
        self.assertEqual(by_leaf["n_groups"], 100)

    def test_resamples_keep_groups_whole_and_class_sizes_fixed(self):
        labels = [0, 0, 0, 1, 1, 2]
        groups = ["a", "a", "b", "c", "d", "e"]
        sampler = bs.StratifiedGroupSampler(labels, groups)
        rng = np.random.default_rng(5)
        for _ in range(50):
            idx = sampler.draw(rng)
            drawn = [groups[i] for i in idx]
            self.assertEqual(drawn.count("a") % 2, 0)        # leaf "a" always appears whole
            self.assertEqual(sum(labels[i] == 1 for i in idx), 2)
            self.assertEqual(sum(labels[i] == 2 for i in idx), 1)

    def test_group_spanning_classes_rejected(self):
        with self.assertRaises(ValueError):
            bs.StratifiedGroupSampler([0, 1], ["leaf", "leaf"])

    def test_estimate_is_the_mean_over_seeds(self):
        y = np.zeros(10, dtype=int)
        seeds = [np.zeros(10, dtype=int), np.r_[np.zeros(5, dtype=int), np.ones(5, dtype=int)]]
        res = bs.bootstrap(y, seeds, [str(i) for i in range(10)], ACC, n_resamples=10)
        self.assertAlmostEqual(res["a"]["estimate"], 0.75)
        self.assertEqual(res["seeds_a"], 2)

    def test_same_seed_same_interval(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 4, 300)
        p = np.where(rng.random(300) < 0.6, y, 0)
        g = [str(i) for i in range(300)]
        f1 = functools.partial(mt.macro_f1, classes=range(4))
        a = bs.bootstrap(y, [p], g, f1, n_resamples=300, seed=9)
        b = bs.bootstrap(y, [p], g, f1, n_resamples=300, seed=9)
        self.assertEqual(a["a"]["interval"], b["a"]["interval"])

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            bs.bootstrap([0, 1], [[0, 1, 1]], ["a", "b"], ACC, n_resamples=5)
        with self.assertRaises(ValueError):
            bs.bootstrap([0, 1], [[0, 1]], ["a", "b"], ACC, n_resamples=5, level=1.5)


if __name__ == "__main__":
    unittest.main()
