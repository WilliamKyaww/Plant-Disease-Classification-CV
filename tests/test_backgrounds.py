import os
import shutil
import tempfile
import unittest

from PIL import Image

from src import backgrounds as bg


class TestBackgrounds(unittest.TestCase):
    def test_green_share(self):
        self.assertGreater(bg.green_share(Image.new("RGB", (64, 64), (40, 140, 40))), 0.9)
        self.assertLess(bg.green_share(Image.new("RGB", (64, 64), (120, 80, 40))), 0.1)

    def test_splits_are_one_third_stress_per_category_and_stable(self):
        rows = [{"category": c, "sha256": f"{c}{i:03d}"} for c in ("soil", "grass") for i in range(9)]
        bg.assign_splits(rows)
        for c in ("soil", "grass"):
            self.assertEqual(sum(r["split"] == "stress" for r in rows if r["category"] == c), 3)
        again = [dict(r, split="") for r in reversed(rows)]
        bg.assign_splits(again)
        self.assertEqual({r["sha256"]: r["split"] for r in rows}, {r["sha256"]: r["split"] for r in again})

    def test_exclude_and_paths(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        os.makedirs(os.path.join(tmp, "images"))
        rows = []
        for i, split in enumerate(("train", "train", "stress")):
            name = f"f{i}abcdef.jpg"
            Image.new("RGB", (8, 8)).save(os.path.join(tmp, "images", name))
            rows.append({c: "" for c in bg.COLUMNS} | {"file": name, "split": split, "status": "ok"})
        bg.write(tmp, rows)
        self.assertEqual(len(bg.paths(tmp, "train")), 2)
        bg.main(["exclude", "--root", tmp, "--files", "f0abc", "--reason", "shows a person"])
        self.assertEqual(len(bg.paths(tmp, "train")), 1)
        self.assertEqual(len(bg.paths(tmp, "stress")), 1)

    def test_excluded_words(self):
        self.assertTrue(bg.EXCLUDE_WORDS.search("File:Tomato plants in soil.jpg"))
        self.assertFalse(bg.EXCLUDE_WORDS.search("File:Garden soil close-up.jpg"))


if __name__ == "__main__":
    unittest.main()
