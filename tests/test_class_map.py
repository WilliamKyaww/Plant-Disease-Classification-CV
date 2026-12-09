import os
import re
import unittest

from src import class_map as cm
from src.utils import FOLDER_METADATA, NUM_CLASSES, PROJECT_ROOT

DATASETS_MD = os.path.join(PROJECT_ROOT, "docs", "research", "datasets.md")


def _rows_with(**changes):
    rows = [dict(r) for r in cm.load_class_map()]
    rows[0].update(changes)
    return rows


class TestClassMap(unittest.TestCase):
    def setUp(self):
        self.rows = cm.load_class_map()

    def test_map_is_consistent(self):
        self.assertEqual(cm.validate(self.rows), [])

    def test_labels_agree_with_the_training_classes(self):
        names = {meta["class_label"]: meta["clean_name"] for meta in FOLDER_METADATA.values()}
        self.assertEqual(len(names), NUM_CLASSES)
        for row in self.rows:
            self.assertEqual(row["clean_name"], names[row["class_label"]])

    def test_field_pv_covers_all_fifteen_classes(self):
        mapping = cm.mapping_for("field_pv", self.rows)
        self.assertEqual(sorted(r["class_label"] for r in mapping.values()), list(range(NUM_CLASSES)))
        self.assertEqual(sum(r["listed_images"] for r in mapping.values()), 227)

    def test_plantdoc_coverage(self):
        mapping = cm.mapping_for("plantdoc", self.rows)
        labels = sorted(r["class_label"] for r in mapping.values())
        self.assertEqual(labels, [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14])
        none = sorted(r["class_label"] for r in self.rows if r["dataset"] == "plantdoc" and r["match"] == "none")
        self.assertEqual(none, [2, 12])

    def test_validation_catches_mistakes(self):
        self.assertTrue(cm.validate(_rows_with(clean_name="Wrong")))
        self.assertTrue(cm.validate(_rows_with(match="probably")))
        self.assertTrue(cm.validate(_rows_with(class_label=15)))
        self.assertTrue(cm.validate(_rows_with(match="conditional", note="")))
        rows = [dict(r) for r in self.rows if not (r["dataset"] == "field_pv" and r["class_label"] == 3)]
        self.assertTrue(any("missing" in p for p in cm.validate(rows)))

    def test_unknown_dataset_is_rejected(self):
        with self.assertRaises(KeyError):
            cm.mapping_for("plantwild", self.rows)

    def test_map_agrees_with_the_dataset_register(self):
        """The class-mapping table in docs/research/datasets.md must name the same folders and counts."""
        with open(DATASETS_MD, encoding="utf-8") as handle:
            lines = [l for l in handle if re.match(r"^\|\s*\d+\s*\|", l)]
        self.assertEqual(len(lines), NUM_CLASSES)
        cell_re = re.compile(r"`([^`]+)` \((\d+)\)")
        for line in lines:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            label = int(cells[0])
            for dataset, cell in (("plantdoc", cells[2]), ("field_pv", cells[3])):
                row = next(r for r in self.rows if r["dataset"] == dataset and r["class_label"] == label)
                found = cell_re.search(cell)
                if row["match"] == "none":
                    self.assertTrue(cell.startswith("none"), f"{dataset} class {label}: register says '{cell}'")
                else:
                    self.assertIsNotNone(found, f"{dataset} class {label}: register cell '{cell}'")
                    self.assertEqual((found.group(1), int(found.group(2))),
                                     (row["external_class"], row["listed_images"]), f"{dataset} class {label}")


if __name__ == "__main__":
    unittest.main()
