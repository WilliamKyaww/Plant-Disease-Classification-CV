import unittest

import numpy as np

from src import coarse_tasks as ct


class TestCoarseTasks(unittest.TestCase):
    def test_healthy_classes(self):
        self.assertEqual(ct.HEALTHY, [0, 2, 5])

    def test_binary_scores(self):
        # true: healthy 0, healthy 5, diseased 1, diseased 7; predicted: 5, 6, 0, 8
        res = ct.binary_scores(np.array([0, 5, 1, 7]), np.array([5, 6, 0, 8]))
        self.assertAlmostEqual(res["specificity"], 0.5)     # one of two healthy called healthy
        self.assertAlmostEqual(res["sensitivity"], 0.5)     # one of two diseased called diseased
        self.assertAlmostEqual(res["accuracy"], 0.5)
        self.assertAlmostEqual(res["balanced_accuracy"], 0.5)

    def test_wrong_disease_right_status_counts_as_correct(self):
        res = ct.binary_scores(np.array([6, 7]), np.array([8, 9]))
        self.assertEqual(res["accuracy"], 1.0)
        self.assertIsNone(res["specificity"])

    def test_crop_accuracy(self):
        # 1 pepper -> 0 pepper (right); 3 potato -> 7 tomato (wrong)
        self.assertAlmostEqual(ct.crop_accuracy(np.array([1, 3]), np.array([0, 7])), 0.5)


if __name__ == "__main__":
    unittest.main()
