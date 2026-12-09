"""
The protocol-v1 scripts must refuse to overwrite frozen historical evidence.
"""

import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src import integrity_report, prepare_splits
from src.utils import PROJECT_ROOT


class TestPrepareSplitsGuard(unittest.TestCase):
    def test_refuses_when_v1_split_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = os.path.join(tmp, "plantvillage_train.csv")
            with open(existing, "w", encoding="utf-8") as handle:
                handle.write("frozen\n")
            with patch.object(prepare_splits, "CSV_DIR", tmp), \
                    patch.object(prepare_splits, "build_label_csv", side_effect=AssertionError("must not run")):
                with self.assertRaises(SystemExit) as raised:
                    prepare_splits.main()
            self.assertEqual(raised.exception.code, 2)
            with open(existing, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "frozen\n")

    def test_real_v1_split_is_protected(self):
        result = subprocess.run(
            [os.sys.executable, "-B", "-m", "src.prepare_splits"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("Refusing to run", result.stdout)


class TestIntegrityReportGuard(unittest.TestCase):
    def test_refuses_to_overwrite_historical_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = os.path.join(tmp, "integrity_reports")
            os.makedirs(reports)
            latest = os.path.join(reports, "latest_integrity_report.json")
            with open(latest, "w", encoding="utf-8") as handle:
                handle.write("{}")
            with patch.object(integrity_report, "RESULTS_DIR", tmp), \
                    patch.object(integrity_report, "run_all_checks", side_effect=AssertionError("must not run")):
                with self.assertRaises(FileExistsError):
                    integrity_report.run_and_save_report()
            with open(latest, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "{}")

    def test_explicit_output_folder_is_allowed(self):
        fake_report = {
            "missing_folders": [], "corrupt_images": [], "cross_class_duplicates_exact": {},
            "cross_class_duplicates_near": None, "class_counts": {}, "total_images": 0, "passed": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(integrity_report, "run_all_checks", return_value=fake_report):
                written = integrity_report.run_and_save_report(out_dir=tmp, run_near_duplicates=False)
            self.assertTrue(os.path.exists(written["latest_json"]))
            self.assertTrue(written["latest_json"].startswith(tmp))


@unittest.skipUnless(os.name == "nt", "batch files run only on Windows")
class TestPhase1BatchGuard(unittest.TestCase):
    def test_batch_runner_is_disabled_by_default(self):
        env = dict(os.environ)
        env.pop("PHASE1_ALLOW_OVERWRITE", None)
        result = subprocess.run(
            ["cmd", "/c", os.path.join(PROJECT_ROOT, "run_phase1.bat")],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60, env=env,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("disabled", result.stdout)


if __name__ == "__main__":
    unittest.main()
