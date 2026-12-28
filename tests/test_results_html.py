"""The all-results page: it builds from the saved artefacts and its derived numbers are right."""
import unittest
from unittest import mock

import numpy as np

from src import results_html as rh


class TestResultsPage(unittest.TestCase):
    def test_page_builds_with_every_section_and_seed_rows(self):
        page, data = rh.build()
        for sid in ("overview", "conditions", "comparisons", "coarse", "perclass", "definitions"):
            self.assertIn(f"<section id='{sid}'>", page)
        self.assertIn("class='seed'", page)
        self.assertTrue(set(rh.LADDER) & set(data.conditions))
        self.assertNotIn("efficientnet", page.lower().replace("efficientnet-b0 (dropped", ""))
        # Per-seed coarse values are recomputed and must reproduce the saved means.
        self.assertTrue(data.checks)
        self.assertTrue(all(ok for _, ok in data.checks))

    def test_page_builds_without_local_run_records(self):
        with mock.patch.dict(rh.RUN_ROOTS, {c: "no/such/folder" for c in rh.RUN_ROOTS}):
            page, data = rh.build()
        self.assertEqual(data.records, {})
        self.assertIn("<section id='overview'>", page)

    def test_coarse_measures_from_a_confusion_matrix(self):
        # Rows true class, columns predicted. Class 5 is Tomato healthy, 8 Tomato late blight,
        # 1 Pepper bacterial spot. Healthy 5: 3 right, 1 called late blight.
        # Late blight 8: 2 right, 1 called healthy, 1 called pepper bacterial spot.
        cm = np.zeros((15, 15), int)
        cm[5, 5], cm[5, 8] = 3, 1
        cm[8, 8], cm[8, 5], cm[8, 1] = 2, 1, 1
        x = rh._coarse_from_confusion(cm)
        self.assertAlmostEqual(x["specificity"], 3 / 4)
        self.assertAlmostEqual(x["sensitivity"], 3 / 4)
        self.assertAlmostEqual(x["accuracy"], 6 / 8)
        self.assertAlmostEqual(x["crop_accuracy"], 7 / 8)
        self.assertAlmostEqual(x["fifteen_way_accuracy"], 5 / 8)
        self.assertEqual((x["n_healthy"], x["n_diseased"]), (4, 4))

    def test_formatting(self):
        self.assertEqual(rh.pval(0.0, 10_000), "&lt; 0.0001")
        self.assertEqual(rh.pval(0.123), "0.123")
        self.assertIn("real gain", rh.verdict(0.01, [0.01, 0.05]))
        self.assertIn("no clear change", rh.verdict(0.6, [-0.01, 0.05]))


if __name__ == "__main__":
    unittest.main()
