import importlib.util
import os
import shutil
import tempfile
import unittest

from src.utils import PROJECT_ROOT


def _load_entry():
    path = os.path.join(PROJECT_ROOT, "kaggle_kernels", "train_v2", "run_v2.py")
    spec = importlib.util.spec_from_file_location("run_v2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestKaggleEntry(unittest.TestCase):
    """The attached datasets share folder names; the finders must pick the right one."""

    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base)
        # Leaf masks: same class folders as PlantVillage, PNG files, masks.csv at the top.
        m = os.path.join(self.base, "pdd-leaf-masks-v1", "Pepper__bell___healthy")
        os.makedirs(m)
        open(os.path.join(m, "a.png"), "w").close()
        open(os.path.join(self.base, "pdd-leaf-masks-v1", "masks.csv"), "w").close()
        # PlantVillage photos.
        p = os.path.join(self.base, "pdd-plantvillage-15class", "Pepper__bell___healthy")
        os.makedirs(p)
        open(os.path.join(p, "a.JPG"), "w").close()
        # Backgrounds and an earlier run's output that also holds a manifest.csv.
        os.makedirs(os.path.join(self.base, "pdd-backgrounds-v1", "images"))
        open(os.path.join(self.base, "pdd-backgrounds-v1", "manifest.csv"), "w").close()
        os.makedirs(os.path.join(self.base, "pdd-train-v2", "other"))
        open(os.path.join(self.base, "pdd-train-v2", "other", "manifest.csv"), "w").close()
        self.entry = _load_entry()

    def test_plantvillage_is_the_folder_with_photos(self):
        self.assertEqual(self.entry.find_plantvillage(self.base),
                         os.path.join(self.base, "pdd-plantvillage-15class"))

    def test_masks_and_backgrounds_found_by_name(self):
        self.assertEqual(self.entry.find_dataset_file("masks.csv", "leaf-masks", self.base),
                         os.path.join(self.base, "pdd-leaf-masks-v1"))
        self.assertEqual(self.entry.find_dataset_file("manifest.csv", "backgrounds", self.base),
                         os.path.join(self.base, "pdd-backgrounds-v1"))

    def test_missing_dataset_gives_none(self):
        self.assertIsNone(self.entry.find_dataset_file("masks.csv", "no-such", self.base))


if __name__ == "__main__":
    unittest.main()
