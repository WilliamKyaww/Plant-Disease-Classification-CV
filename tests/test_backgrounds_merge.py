import os
import shutil
import tempfile
import unittest

from PIL import Image

from src import backgrounds as bg


def _collection(root, names, category="soil"):
    os.makedirs(os.path.join(root, "images"))
    rows = []
    for i, n in enumerate(names):
        Image.new("RGB", (8, 8), (i, 0, 0)).save(os.path.join(root, "images", n))
        rows.append({c: "" for c in bg.COLUMNS} | {"file": n, "category": category, "sha256": n, "status": "ok"})
    bg.write(root, rows)


class TestMerge(unittest.TestCase):
    def test_merge_adds_new_images_skips_duplicates_and_resplits(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        _collection(a, ["1.jpg", "2.jpg", "3.jpg"])
        _collection(b, ["3.jpg", "4.jpg", "5.jpg", "6.jpg"], category="moss")
        bg.main(["merge", "--root", a, "--extra", b])
        rows = bg.read(a)
        self.assertEqual(len(rows), 6)
        self.assertTrue(os.path.isfile(os.path.join(a, "images", "6.jpg")))
        self.assertEqual(sum(r["split"] == "stress" for r in rows if r["category"] == "moss"), 1)


if __name__ == "__main__":
    unittest.main()
