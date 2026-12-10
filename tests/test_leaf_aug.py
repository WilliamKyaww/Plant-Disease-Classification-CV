import os
import random
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image

from src import leaf_aug as la
from src import leaf_masks as lm


def _leaf_and_mask():
    arr = np.full((256, 256, 3), 200, np.uint8)
    yy, xx = np.mgrid[0:256, 0:256]
    inside = ((xx - 128) / 80) ** 2 + ((yy - 128) / 55) ** 2 < 1
    arr[inside] = (50, 140, 40)
    arr[120:128, 120:128] = (40, 25, 10)                 # a dark lesion inside the leaf
    return Image.fromarray(arr), Image.fromarray((inside * 255).astype(np.uint8))


class TestMasks(unittest.TestCase):
    def test_mask_keeps_dark_lesions_and_drops_specks(self):
        seg = np.zeros((256, 256, 3), np.uint8)
        yy, xx = np.mgrid[0:256, 0:256]
        leaf = ((xx - 128) / 80) ** 2 + ((yy - 128) / 55) ** 2 < 1
        seg[leaf] = (60, 150, 50)
        seg[120:130, 120:130] = 0                          # lesion as dark as the background
        seg[5:7, 5:7] = 200                               # JPEG speck in the background
        mask, filled = lm.mask_from_segmented(seg)
        self.assertTrue(mask[125, 125])
        self.assertFalse(mask[6, 6])
        self.assertGreater(filled, 0)
        self.assertAlmostEqual(mask.mean(), leaf.mean(), delta=0.01)

    def test_paths(self):
        p = "Datasets/Tomato_healthy/abc___RS_HL 0105.JPG"
        self.assertEqual(lm.segmented_rel(p), "raw/segmented/Tomato___healthy/abc___RS_HL 0105_final_masked.jpg")
        self.assertEqual(lm.mask_rel(p), "Tomato_healthy/abc___RS_HL 0105.png")

    def test_alignment_detects_a_shift(self):
        rng = np.random.default_rng(0)
        colour = rng.integers(0, 255, (128, 128, 3)).astype(np.uint8)
        mask = np.zeros((128, 128), bool)
        mask[20:100, 20:100] = True
        seg = colour.copy()
        seg[~mask] = 0
        self.assertEqual(lm.best_shift(seg, colour, mask), (0, 0))
        self.assertGreater(lm.alignment_correlation(seg, colour, mask), 0.99)
        shifted = np.roll(colour, 3, axis=1)
        self.assertNotEqual(lm.best_shift(seg, shifted, mask), (0, 0))


class TestLeafAug(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        Image.new("RGB", (300, 300), (120, 80, 40)).save(os.path.join(self.tmp, "soil.jpg"))
        self.image, self.mask = _leaf_and_mask()

    def test_background_replacement_keeps_the_leaf_and_changes_the_background(self):
        br = la.BackgroundReplace(la.list_backgrounds(self.tmp), p=1.0)
        out, mask = br(self.image, self.mask, random.Random(0))
        arr = np.asarray(out)
        self.assertTrue(np.allclose(arr[128, 100], (50, 140, 40), atol=3))     # leaf
        self.assertTrue(np.allclose(arr[5, 5], (120, 80, 40), atol=3))        # new background
        self.assertTrue(np.allclose(arr[124, 124], (40, 25, 10), atol=3))     # lesion kept

    def test_probability_zero_changes_nothing(self):
        br = la.BackgroundReplace(la.list_backgrounds(self.tmp), p=0.0)
        out, _ = br(self.image, self.mask, random.Random(0))
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(self.image)))

    def test_leaf_resize_keeps_size_and_enough_leaf(self):
        lr = la.LeafResize(p=1.0)
        for seed in range(30):
            out, mask = lr(self.image, self.mask, random.Random(seed))
            self.assertEqual(out.size, self.image.size)
            self.assertGreater((np.asarray(mask) > 127).mean(), 0.01, seed)

    def test_leaf_resize_varies_the_leaf_size(self):
        lr = la.LeafResize(p=1.0)
        shares = [(np.asarray(lr(self.image, self.mask, random.Random(s))[1]) > 127).mean() for s in range(40)]
        self.assertGreater(max(shares) / min(shares), 3)

    def test_wrapper_calls_steps_then_image_pipeline(self):
        import torchvision.transforms as T
        t = la.LeafAwareTransform([la.LeafResize(p=1.0)], T.ToTensor())
        self.assertTrue(t.needs_mask)
        self.assertEqual(tuple(t(self.image, self.mask).shape), (3, 256, 256))


if __name__ == "__main__":
    unittest.main()
