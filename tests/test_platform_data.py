import hashlib
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from src import platform_data as pd_


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestPlatformData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.files = {"a/one.jpg": b"one", "b c/two.jpg": b"two"}
        self.hashes = {k: _sha(v) for k, v in self.files.items()}
        self.info = {"manifest": "m.csv", "manifest_sha256": "0" * 64,
                     "source": {"kind": "github", "repository": "https://github.com/o/r",
                                "commit": "f" * 40, "prefix": "data"}}

    def _write(self, root, files):
        for rel, data in files.items():
            path = os.path.join(root, *rel.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(data)

    def test_expected_hashes_from_the_real_manifests(self):
        pv, _ = pd_.expected_hashes("plantvillage")
        self.assertEqual(len(pv), 20638)
        self.assertFalse(any(k.startswith("Datasets/") for k in pv))
        self.assertEqual(len(pd_.expected_hashes("field_pv")[0]), 227)
        self.assertEqual(len(pd_.expected_hashes("plantdoc")[0]), 1023)

    def test_verify_reports_missing_and_changed(self):
        root = os.path.join(self.tmp, "root")
        self._write(root, {"a/one.jpg": b"one", })
        self._write(root, {"b c/two.jpg": b"TWO"})
        with mock.patch.object(pd_, "expected_hashes", return_value=(self.hashes, self.info)):
            report = pd_.verify("field_pv", root)
            self.assertFalse(report["passed"])
            self.assertEqual(report["changed"], ["b c/two.jpg"])
            self._write(root, {"b c/two.jpg": b"two"})
            self.assertTrue(pd_.verify("field_pv", root)["passed"])
            os.remove(os.path.join(root, "a", "one.jpg"))
            self.assertEqual(pd_.verify("field_pv", root)["missing"], ["a/one.jpg"])

    def test_stage_downloads_from_the_pinned_commit_and_checks_hashes(self):
        urls = []

        def fake_get(url, **_):
            urls.append(url)
            rel = url.split(f"{'f' * 40}/data/", 1)[1].replace("%20", " ")
            return self.files[rel]

        out = os.path.join(self.tmp, "stage")
        with mock.patch.object(pd_, "expected_hashes", return_value=(self.hashes, self.info)), \
             mock.patch.object(pd_, "http_get", side_effect=fake_get):
            folder = pd_.stage("field_pv", out, log=lambda *_: None)
            self.assertTrue(pd_.verify("field_pv", folder)["passed"])
            with open(os.path.join(folder, "dataset-metadata.json"), encoding="utf-8") as handle:
                meta = json.load(handle)
            self.assertEqual(meta["id"], "williamkyaww/pdd-field-pv-eval-v1")
            self.assertTrue(all(u.startswith("https://raw.githubusercontent.com/o/r/" + "f" * 40) for u in urls))
            self.assertTrue(any("b%20c/two.jpg" in u for u in urls))
            # A second stage reuses verified files and downloads nothing.
            urls.clear()
            pd_.stage("field_pv", out, log=lambda *_: None)
            self.assertEqual(urls, [])

    def test_stage_refuses_a_file_with_the_wrong_hash(self):
        out = os.path.join(self.tmp, "stage")
        with mock.patch.object(pd_, "expected_hashes", return_value=(self.hashes, self.info)), \
             mock.patch.object(pd_, "http_get", return_value=b"tampered"):
            with self.assertRaisesRegex(RuntimeError, "do not match"):
                pd_.stage("field_pv", out, log=lambda *_: None)


if __name__ == "__main__":
    unittest.main()
