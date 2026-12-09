import os
import shutil
import tempfile
import unittest
from collections import Counter
from unittest import mock

from PIL import Image

from src import data_v2 as dv
from src.utils import PROJECT_ROOT


class TestManifestLoading(unittest.TestCase):
    def test_split_v2_partitions_match_the_frozen_manifest(self):
        expected = {"train": 14250, "val": 3101, "test": 3111}
        for part, rows in expected.items():
            records, info = dv.load_split_v2(part)
            self.assertEqual(len(records), rows)
            self.assertEqual(info.rows, rows)
            self.assertEqual(len(info.sha256), 64)
            self.assertTrue(all(0 <= r.label < 15 for r in records))
            self.assertTrue(all(r.path.startswith("Datasets/") for r in records))

    def test_partitions_share_no_image_and_no_leaf_group(self):
        loaded = {p: dv.load_split_v2(p)[0] for p in dv.PARTITIONS}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse({r.path for r in loaded[a]} & {r.path for r in loaded[b]})
            self.assertFalse({r.group for r in loaded[a]} & {r.group for r in loaded[b]})

    def test_external_sets_keep_included_rows_only(self):
        field_pv, info = dv.load_external("field_pv")
        self.assertEqual(len(field_pv), 227)
        self.assertEqual(Counter(r.label for r in field_pv).keys(), set(range(15)))
        plantdoc, info = dv.load_external("plantdoc")
        self.assertEqual(len(plantdoc), 1023)
        self.assertEqual(info.rows, 1023)
        self.assertEqual(sum(1 for r in plantdoc if r.also_in), 23)

    def test_shared_photographs_and_dec014_exclusions(self):
        shared = dv.shared_photographs()
        for dataset in ("plantdoc", "field_pv"):
            self.assertEqual(len(shared[dataset]), 23)
            self.assertEqual(sum(shared[dataset].values()), 17)
            self.assertEqual(len(dv.excluded_from_scoring(dataset)), 6)
            self.assertEqual(len(dv.excluded_from_scoring(dataset, drop_all_shared=True)), 23)
        self.assertIn("36Tomato___Target_Spot/images (1).jpeg", dv.excluded_from_scoring("field_pv"))
        self.assertIn("train/Potato leaf early blight/5688742112_147f33b89d_Phytophthora-Infestans.jpg",
                      dv.excluded_from_scoring("plantdoc"))
        with self.assertRaises(ValueError):
            dv.excluded_from_scoring("plantvillage")

    def test_unknown_names_rejected(self):
        with self.assertRaises(ValueError):
            dv.load_split_v2("holdout")
        with self.assertRaises(ValueError):
            dv.load_external("plantwild")

    def test_changed_manifest_is_refused(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        rel = os.path.join("manifests", "plantvillage", "splits", "v2", "val.csv")
        copy = os.path.join(tmp, rel)
        os.makedirs(os.path.dirname(copy))
        shutil.copyfile(os.path.join(PROJECT_ROOT, rel), copy)
        with open(copy, "ab") as handle:
            handle.write(b"\n")
        with mock.patch.object(dv, "PROJECT_ROOT", tmp):
            with self.assertRaisesRegex(ValueError, "does not match its manifest"):
                dv.load_split_v2("val")


class TestPathsAndDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def _image(self, rel: str, mode: str = "RGB", size=(30, 20)) -> None:
        path = os.path.join(self.tmp, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.new(mode, size).save(path)

    def test_plantvillage_prefix_replaced_by_root(self):
        record = dv.Record("plantvillage", "Datasets/Potato___healthy/a.JPG", 2, "g")
        self.assertEqual(dv.resolve_path(record, self.tmp),
                         os.path.join(self.tmp, "Potato___healthy", "a.JPG"))

    def test_external_path_joined_under_root(self):
        record = dv.Record("plantdoc", "test/Tomato leaf/x.jpg", 5, "test/Tomato leaf/x.jpg")
        self.assertEqual(dv.resolve_path(record, self.tmp),
                         os.path.join(self.tmp, "test", "Tomato leaf", "x.jpg"))

    def test_missing_root_has_a_clear_message(self):
        record = dv.Record("field_pv", "a/b.jpg", 0, "a/b.jpg")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PDD_FIELD_PV_ROOT", None)
            with self.assertRaisesRegex(FileNotFoundError, "PDD_FIELD_PV_ROOT"):
                dv.ManifestDataset([record])[0]

    def test_root_comes_from_the_environment(self):
        with mock.patch.dict(os.environ, {"PDD_PLANTDOC_ROOT": self.tmp}):
            self.assertEqual(dv.data_root("plantdoc"), self.tmp)

    def test_items_are_rgb_with_label_and_index(self):
        self._image("c/rgba.png", mode="RGBA")
        self._image("c/grey.png", mode="L")
        records = [dv.Record("field_pv", "c/rgba.png", 3, "c/rgba.png"),
                   dv.Record("field_pv", "c/grey.png", 7, "c/grey.png")]
        ds = dv.ManifestDataset(records, root=self.tmp)
        for i, record in enumerate(records):
            image, label, index = ds[i]
            self.assertEqual(image.mode, "RGB")
            self.assertEqual((label, index), (record.label, i))
        self.assertEqual(ds.missing_files(), [])

    def test_missing_files_listed(self):
        records = [dv.Record("field_pv", "c/none.jpg", 0, "c/none.jpg")]
        self.assertEqual(dv.ManifestDataset(records, root=self.tmp).missing_files(), ["c/none.jpg"])

    def test_mixed_datasets_rejected(self):
        with self.assertRaises(ValueError):
            dv.ManifestDataset([dv.Record("plantdoc", "a", 0, "a"), dv.Record("field_pv", "b", 0, "b")],
                               root=self.tmp)


@unittest.skipUnless(os.path.isdir(os.path.join(PROJECT_ROOT, "Datasets")), "local PlantVillage images absent")
class TestLocalPlantVillageImages(unittest.TestCase):
    def test_every_v2_image_exists_locally(self):
        root = os.path.join(PROJECT_ROOT, "Datasets")
        for part in dv.PARTITIONS:
            records, _ = dv.load_split_v2(part)
            self.assertEqual(dv.ManifestDataset(records, root=root).missing_files(), [], part)


if __name__ == "__main__":
    unittest.main()
