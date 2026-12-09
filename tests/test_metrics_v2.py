import json
import unittest

import numpy as np

from src import metrics_v2 as mt


def _logits(preds, n_classes=15, runner_up=None):
    """One-hot style logits: 2.0 at the prediction, optionally 1.0 at a runner-up."""
    out = np.zeros((len(preds), n_classes))
    out[np.arange(len(preds)), preds] = 2.0
    if runner_up is not None:
        out[np.arange(len(preds)), runner_up] = 1.0
    return out


class TestMetricsV2(unittest.TestCase):
    def test_hand_computed_example(self):
        # K = {0, 1}. Images: true 0,0,1,1,5 (class 5 is not scored).
        # Predictions: 0, 1, 1, 7 (outside K), 5.
        y = [0, 0, 1, 1, 5]
        res = mt.evaluate(y, _logits([0, 1, 1, 7, 5]), supported=[0, 1])
        self.assertEqual(res["n_scored"], 4)
        self.assertEqual(res["n_not_scored"], 1)
        self.assertAlmostEqual(res["accuracy"], 2 / 4)
        # class 0: P=1/1, R=1/2, F1=2/3; class 1: P=1/2, R=1/2, F1=1/2
        self.assertAlmostEqual(res["macro_f1"], (2 / 3 + 1 / 2) / 2)
        self.assertEqual(res["predictions_outside_supported"], 1)
        per = {c["class_label"]: c for c in res["per_class"]}
        self.assertAlmostEqual(per[0]["precision"], 1.0)
        self.assertAlmostEqual(per[1]["precision"], 0.5)
        self.assertEqual(per[1]["support"], 2)
        self.assertEqual(res["confusion_matrix"][1][7], 1)
        json.dumps(res)

    def test_restricted_space_takes_best_supported_output(self):
        # The image predicted as 7 has class 1 as runner-up: restricted space fixes it.
        y = [0, 0, 1, 1]
        logits = _logits([0, 1, 1, 7], runner_up=[1, 0, 0, 1])
        full = mt.evaluate(y, logits, [0, 1], space="full")
        restricted = mt.evaluate(y, logits, [0, 1], space="restricted")
        self.assertAlmostEqual(full["accuracy"], 0.5)
        self.assertAlmostEqual(restricted["accuracy"], 0.75)
        self.assertEqual(restricted["predictions_outside_supported"], 0)

    def test_perfect_and_matched_gap(self):
        y = [2, 3, 4, 2]
        source = mt.evaluate(y, _logits(y), [2, 3, 4])
        target = mt.evaluate(y, _logits([2, 2, 2, 2]), [2, 3, 4])
        self.assertEqual(source["macro_f1"], 1.0)
        g = mt.gap(source, target)
        self.assertAlmostEqual(g["accuracy"], 1 - 0.5)
        self.assertAlmostEqual(g["macro_f1"], 1 - (2 / 3) / 3)

    def test_gap_refuses_different_class_sets_or_spaces(self):
        y = [0, 1, 2]
        a = mt.evaluate(y, _logits(y), [0, 1, 2])
        b = mt.evaluate(y, _logits(y), [0, 1])
        c = mt.evaluate(y, _logits(y), [0, 1, 2], space="restricted")
        with self.assertRaises(ValueError):
            mt.gap(a, b)
        with self.assertRaises(ValueError):
            mt.gap(a, c)

    def test_zero_denominators_score_zero_and_are_flagged(self):
        # Class 1 is supported but never predicted; class 2 has no true images.
        res = mt.evaluate([0, 1], _logits([0, 0]), [0, 1, 2])
        per = {c["class_label"]: c for c in res["per_class"]}
        self.assertEqual(per[1]["precision"], 0.0)
        self.assertEqual(per[2]["recall"], 0.0)
        self.assertEqual(per[2]["f1"], 0.0)
        self.assertEqual(len(res["flags"]), 2)
        self.assertFalse(np.isnan(res["macro_f1"]))

    def test_class_index_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            mt.evaluate([0, 1], np.zeros((2, 14)), [0, 1])     # wrong number of outputs
        with self.assertRaises(ValueError):
            mt.evaluate([0, 15], np.zeros((2, 15)), [0, 1])    # label out of range
        with self.assertRaises(ValueError):
            mt.evaluate([0, 1], np.zeros((3, 15)), [0, 1])     # row count differs
        with self.assertRaises(ValueError):
            mt.evaluate([0, 1], np.zeros((2, 15)), [0, 16])    # supported out of range
        with self.assertRaises(ValueError):
            mt.evaluate([0, 1], np.zeros((2, 15)), [])         # empty class set
        with self.assertRaises(ValueError):
            mt.evaluate([5, 6], np.zeros((2, 15)), [0, 1])     # nothing to score
        with self.assertRaises(ValueError):
            mt.predict(np.zeros((2, 15)), [0, 1], space="top5")

    def test_unsupported_classes(self):
        labels = [0] * 5 + [1] * 4 + [2] * 9
        self.assertEqual(mt.supported_classes(labels, mapped=[0, 1, 2, 3], min_support=5), [0, 2])
        self.assertEqual(mt.supported_classes(labels, mapped=[0, 1, 2], min_support=1), [0, 1, 2])
        with self.assertRaises(ValueError):
            mt.supported_classes(labels, mapped=[0], min_support=0)

    def test_fast_helpers_agree_with_evaluate(self):
        rng = np.random.default_rng(3)
        y = rng.integers(0, 15, 500)
        logits = rng.normal(size=(500, 15))
        k = [0, 2, 4, 6, 8, 10]
        res = mt.evaluate(y, logits, k)
        pred = mt.predict(logits, k)
        self.assertAlmostEqual(mt.macro_f1(y, pred, k), res["macro_f1"])
        self.assertAlmostEqual(mt.accuracy(y, pred, k), res["accuracy"])


if __name__ == "__main__":
    unittest.main()
