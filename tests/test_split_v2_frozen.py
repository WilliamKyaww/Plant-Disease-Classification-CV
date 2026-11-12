"""
Checks on the frozen split artefacts themselves.

These tests read the committed CSV/JSON files and the vendored upstream leaf map
directly. They deliberately avoid the grouping code in ``src.leaf_groups`` so that a
bug there cannot hide a leak here.
"""

import csv
import json
import os
import re
import unittest
from collections import Counter, defaultdict

from src.split_guard import validate_frozen_splits
from src.utils import PROJECT_ROOT

V1_MANIFEST = os.path.join("results", "split_manifests", "latest_split_manifest.json")
V2_DIR = os.path.join(PROJECT_ROOT, "manifests", "plantvillage", "splits", "v2")
V2_MANIFEST = os.path.join(V2_DIR, "manifest.json")
LEAF_MAP = os.path.join(PROJECT_ROOT, "manifests", "plantvillage", "upstream", "leaf-map.json")
IMAGE_INDEX = os.path.join(PROJECT_ROOT, "manifests", "plantvillage", "image_index.csv")
LABELS_CSV = os.path.join(PROJECT_ROOT, "CSV", "plantvillage_multiclass_labels.csv")

UPSTREAM_CLASS = {
    "Pepper__bell___Bacterial_spot": "Pepper,_bell___Bacterial_spot",
    "Pepper__bell___healthy": "Pepper,_bell___healthy",
    "Potato___Early_blight": "Potato___Early_blight",
    "Potato___Late_blight": "Potato___Late_blight",
    "Potato___healthy": "Potato___healthy",
    "Tomato_Bacterial_spot": "Tomato___Bacterial_spot",
    "Tomato_Early_blight": "Tomato___Early_blight",
    "Tomato_Late_blight": "Tomato___Late_blight",
    "Tomato_Leaf_Mold": "Tomato___Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato__Target_Spot": "Tomato___Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato__Tomato_mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "Tomato_healthy": "Tomato___healthy",
}


def _read(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _capture(image_path):
    stem = image_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return stem.split("___", 1)[1].strip().lower() if "___" in stem else stem.strip().lower()


@unittest.skipUnless(os.path.exists(V2_MANIFEST), "split v2 has not been built")
class TestFrozenSplitV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {name: _read(os.path.join(V2_DIR, f"{name}.csv")) for name in ("train", "val", "test")}
        cls.excluded = _read(os.path.join(V2_DIR, "excluded.csv"))
        cls.partition = {}
        for name, rows in cls.rows.items():
            for row in rows:
                cls.partition.setdefault(row["image_path"], set()).add(name)
        with open(LEAF_MAP, encoding="utf-8") as handle:
            cls.leaf_map = json.load(handle)

    def test_v1_split_is_untouched(self):
        manifest = validate_frozen_splits(V1_MANIFEST, project_root=PROJECT_ROOT)
        self.assertEqual({k: v["rows"] for k, v in manifest["splits"].items()},
                         {"train": 14446, "val": 3096, "test": 3096})

    def test_v2_files_match_their_manifest(self):
        manifest = validate_frozen_splits(os.path.relpath(V2_MANIFEST, PROJECT_ROOT), project_root=PROJECT_ROOT)
        for name, rows in self.rows.items():
            self.assertEqual(manifest["splits"][name]["rows"], len(rows))
            counts = Counter(row["class_label"] for row in rows)
            self.assertEqual(manifest["splits"][name]["class_counts"], {k: counts[k] for k in sorted(counts, key=int)})

    def test_every_v1_image_is_assigned_once_or_excluded(self):
        universe = {row["image_path"] for row in _read(LABELS_CSV)}
        self.assertEqual(len(universe), 20638)
        self.assertTrue(all(len(v) == 1 for v in self.partition.values()))
        excluded = {row["image_path"] for row in self.excluded}
        self.assertFalse(excluded & set(self.partition))
        self.assertEqual(excluded | set(self.partition), universe)
        self.assertTrue(all(row["exclusion_reason"] for row in self.excluded))

    def test_labels_are_unchanged_from_v1(self):
        v1 = {row["image_path"]: row["class_label"] for row in _read(LABELS_CSV)}
        for rows in self.rows.values():
            for row in rows:
                self.assertEqual(row["class_label"], v1[row["image_path"]])

    def test_every_class_is_present_in_every_partition(self):
        for name, rows in self.rows.items():
            self.assertEqual(len({row["class_label"] for row in rows}), 15, name)

    def test_no_group_spans_partitions(self):
        seen = defaultdict(set)
        for name, rows in self.rows.items():
            for row in rows:
                seen[row["group_id"]].add(name)
        self.assertEqual([g for g, v in seen.items() if len(v) > 1], [])

    def test_no_upstream_leaf_spans_partitions(self):
        """Recompute leaf ids straight from the upstream map (direct keys and the Target Spot alias)."""
        leaves = defaultdict(set)
        mapped = 0
        for name, rows in self.rows.items():
            for row in rows:
                folder = row["image_path"].split("/")[1]
                up_class = UPSTREAM_CLASS[folder]
                capture = _capture(row["image_path"])
                keys = [capture]
                if folder == "Tomato__Target_Spot":
                    keys.append(capture.replace("com.g_tgs_fl", "com.g_fl"))
                for key in keys:
                    hit = [v for v in self.leaf_map.get(key, ()) if v.split(":::")[0] == up_class]
                    if hit:
                        leaves[hit[0]].add(name)
                        mapped += 1
                        break
        self.assertGreater(mapped, 16000)
        self.assertEqual([leaf for leaf, v in leaves.items() if len(v) > 1], [])

    def test_no_named_leaf_spans_partitions(self):
        pattern = re.compile(r"^(?P<series>.+? leaf) (?P<num>\d+)")
        leaves = defaultdict(set)
        for name, rows in self.rows.items():
            for row in rows:
                capture = _capture(row["image_path"])
                match = pattern.match(capture)
                if match and match.group("series") != "uf.grc_bs_lab leaf":
                    leaves[(match.group("series"), int(match.group("num")))].add(name)
        self.assertGreater(len(leaves), 900)
        self.assertEqual([leaf for leaf, v in leaves.items() if len(v) > 1], [])

    def test_no_identical_image_is_kept_twice(self):
        index = {row["image_path"]: row for row in _read(IMAGE_INDEX)}
        kept = Counter(index[path]["sha256"] for path in self.partition)
        self.assertEqual([sha for sha, n in kept.items() if n > 1], [])

    def test_unmapped_series_are_separated_by_the_guard_gap(self):
        """In series without leaf ids, images of different partitions are more than 20 captures apart."""
        index = {row["image_path"]: row for row in _read(IMAGE_INDEX)}
        pattern = re.compile(r"^(?P<series>.+?)[ _](?P<num>\d+)$")
        series = defaultdict(list)
        for path, row in index.items():
            if row["image_source"] != "capture_sequence":
                continue
            match = pattern.match(_capture(path))
            self.assertIsNotNone(match, path)
            name = next(iter(self.partition[path])) if path in self.partition else "excluded"
            series[(path.split("/")[1], match.group("series"))].append((int(match.group("num")), name))
        self.assertEqual(len(series), 4)
        for key, members in series.items():
            members.sort()
            last = {}
            for rank, (_, name) in enumerate(members):
                if name == "excluded":
                    continue
                for other, other_rank in last.items():
                    if other != name:
                        self.assertGreater(rank - other_rank, 20, key)
                last[name] = rank

    def test_partition_shares_are_close_to_70_15_15(self):
        total = sum(len(rows) for rows in self.rows.values())
        self.assertAlmostEqual(len(self.rows["train"]) / total, 0.70, delta=0.01)
        self.assertAlmostEqual(len(self.rows["val"]) / total, 0.15, delta=0.01)
        self.assertAlmostEqual(len(self.rows["test"]) / total, 0.15, delta=0.01)


if __name__ == "__main__":
    unittest.main()
