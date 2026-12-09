"""
Checks on the frozen external manifests themselves.

They read the committed files directly and recompute what they check, without
calling ``src.external_manifest``, so that a bug in the builder cannot hide here.
"""

import csv
import glob
import hashlib
import json
import os
import unittest
from collections import Counter

from src.utils import NUM_CLASSES, PROJECT_ROOT

EXTERNAL = os.path.join(PROJECT_ROOT, "manifests", "external")
PV_INDEX = os.path.join(PROJECT_ROOT, "manifests", "plantvillage", "image_index.csv")
CLASS_MAP = os.path.join(EXTERNAL, "class_map.csv")
EXPECTED = {"field_pv": 227, "plantdoc": 1100}  # images in the evaluated classes of the pinned releases


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _sha256_lf(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read().replace(b"\r\n", b"\n")).hexdigest()


def _hamming(a, b):
    return bin(a ^ b).count("1")


MANIFESTS = sorted(glob.glob(os.path.join(EXTERNAL, "*", "*", "manifest.json")))


@unittest.skipUnless(MANIFESTS, "no external manifest has been built")
class TestFrozenExternalManifests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifests = []
        for path in MANIFESTS:
            with open(path, encoding="utf-8") as handle:
                manifest = json.load(handle)
            rows = _read_csv(os.path.join(os.path.dirname(path), "images.csv"))
            cls.manifests.append((path, manifest, rows))
        cls.pv = _read_csv(PV_INDEX)
        cls.class_map = _read_csv(CLASS_MAP)

    def test_images_csv_matches_its_manifest(self):
        for path, manifest, rows in self.manifests:
            images = os.path.join(os.path.dirname(path), "images.csv")
            self.assertEqual(manifest["images_csv"]["sha256"], _sha256_lf(images), path)
            self.assertEqual(manifest["images_csv"]["rows"], len(rows), path)
            with open(images, "rb") as handle:
                self.assertNotIn(b"\r\n", handle.read(), f"{images} must use LF line endings")

    def test_sources_are_pinned(self):
        for path, manifest, _ in self.manifests:
            source = manifest["source"]
            if source["kind"] == "github":
                self.assertRegex(source["commit"], r"^[0-9a-f]{40}$", path)

    def test_expected_image_counts(self):
        for path, manifest, rows in self.manifests:
            if manifest["dataset"] in EXPECTED:
                self.assertEqual(len(rows), EXPECTED[manifest["dataset"]], path)

    def test_labels_follow_the_class_map(self):
        for path, manifest, rows in self.manifests:
            mapping = {r["external_class"]: r for r in self.class_map
                       if r["dataset"] == manifest["dataset"] and r["match"] != "none"}
            for row in rows:
                self.assertIn(row["external_class"], mapping, path)
                self.assertEqual(row["class_label"], mapping[row["external_class"]]["class_label"], path)
                self.assertEqual(row["image_path"].split("/")[-2], row["external_class"], path)
                self.assertTrue(0 <= int(row["class_label"]) < NUM_CLASSES)

    def test_status_and_reasons_agree(self):
        for path, _, rows in self.manifests:
            for row in rows:
                self.assertIn(row["status"], ("included", "excluded"), path)
                self.assertEqual(row["status"] == "excluded", bool(row["exclusion_reason"]), row["image_path"])
                if row["status"] == "included":
                    self.assertTrue(row["sha256"] and row["dhash64"], row["image_path"])

    def test_included_images_are_unique(self):
        for path, _, rows in self.manifests:
            included = [r for r in rows if r["status"] == "included"]
            counts = Counter(r["sha256"] for r in included)
            self.assertEqual([s for s, n in counts.items() if n > 1], [], path)
            hashes = sorted((int(r["dhash64"], 16), r["image_path"]) for r in included)
            for i, (a, pa) in enumerate(hashes):
                for b, pb in hashes[i + 1:]:
                    self.assertGreater(_hamming(a, b), 2, f"{path}: {pa} and {pb} are near-identical")

    def test_no_included_image_appears_in_plantvillage(self):
        pv_sha = {r["sha256"] for r in self.pv}
        pv_hashes = [int(r["dhash64"], 16) for r in self.pv]
        for path, _, rows in self.manifests:
            for row in rows:
                if row["status"] != "included":
                    continue
                self.assertNotIn(row["sha256"], pv_sha, row["image_path"])
                value = int(row["dhash64"], 16)
                self.assertFalse(any(_hamming(value, h) <= 2 for h in pv_hashes), row["image_path"])

    def test_reported_counts_add_up(self):
        for path, manifest, rows in self.manifests:
            counts = manifest["counts"]
            included = sum(1 for r in rows if r["status"] == "included")
            self.assertEqual(counts["included"], included, path)
            self.assertEqual(counts["excluded"]["total"], len(rows) - included, path)
            per_class = Counter(int(r["class_label"]) for r in rows if r["status"] == "included")
            for entry in manifest["classes"]:
                self.assertEqual(entry["included"], per_class[entry["class_label"]], path)


if __name__ == "__main__":
    unittest.main()
