import json
import os
import shutil
import tempfile
import unittest

from src import lr_check_report as lr


def _record(model, rate, losses, status="complete", epochs=None):
    return {
        "kind": "lrcheck", "run_id": f"lrcheck-C0-{model}-s41-lr{rate}", "status": status,
        "config": {"model": model, "lr": rate, "epochs": epochs or len(losses)},
        "history": [{"val_loss": v, "val_acc": 0.9, "train_loss": 0.1} for v in losses],
        "evaluation": {"pv_val": {"macro_f1": 0.9}}, "train_seconds": 60,
        "environment": {"gpu": "T4"}, "code": {"commit": "abc"},
    }


class TestLrCheckReport(unittest.TestCase):
    def test_lowest_final_loss_wins_and_failed_runs_are_ineligible(self):
        rows = lr.summarise([
            _record("a", 3e-5, [0.5, 0.30]),
            _record("a", 1e-4, [0.4, 0.10]),
            _record("a", 3e-4, [0.05], status="failed", epochs=2),
        ])
        choice = lr.choose(rows)["a"]
        self.assertEqual(choice["lr"], 1e-4)
        self.assertEqual(choice["failed"], [3e-4])
        self.assertFalse(choice["at_edge_of_range"])

    def test_final_epoch_counts_not_the_best_epoch(self):
        rows = lr.summarise([_record("b", 3e-5, [0.01, 0.20]), _record("b", 1e-4, [0.30, 0.15])])
        self.assertEqual(lr.choose(rows)["b"]["lr"], 1e-4)

    def test_edge_of_range_is_flagged(self):
        rows = lr.summarise([_record("c", v, [x]) for v, x in ((3e-5, 0.3), (1e-4, 0.2), (3e-4, 0.1))])
        self.assertTrue(lr.choose(rows)["c"]["at_edge_of_range"])

    def test_command_line_writes_summary_and_choice(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        for i, rec in enumerate([_record("d", 3e-5, [0.2]), _record("d", 1e-4, [0.1])]):
            os.makedirs(os.path.join(tmp, "runs", str(i)))
            with open(os.path.join(tmp, "runs", str(i), "run_record.json"), "w") as handle:
                json.dump(rec, handle)
        self.assertEqual(lr.main([os.path.join(tmp, "runs"), "--out", os.path.join(tmp, "out")]), 0)
        with open(os.path.join(tmp, "out", "choice.json")) as handle:
            self.assertEqual(json.load(handle)["choice"]["d"]["lr"], 1e-4)
        self.assertTrue(os.path.isfile(os.path.join(tmp, "out", "summary.csv")))


if __name__ == "__main__":
    unittest.main()
