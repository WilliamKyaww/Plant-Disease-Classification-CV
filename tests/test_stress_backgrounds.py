import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from src import stress_backgrounds as sb


class ColourTests(unittest.TestCase):
    def test_lab_reference_values(self):
        white, black, green = sb.srgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [0, 255, 0]]))
        np.testing.assert_allclose(white, [100, 0, 0], atol=0.05)
        np.testing.assert_allclose(black, [0, 0, 0], atol=0.05)
        np.testing.assert_allclose(green, [87.73, -86.18, 83.18], atol=0.05)

    def test_distance_is_zero_for_one_colour_and_large_for_contrast(self):
        mask = Image.new("L", (8, 8), 0)
        mask.paste(255, (0, 0, 4, 8))
        same = Image.new("RGB", (8, 8), (40, 120, 40))
        self.assertAlmostEqual(sb.colour_distance(same, mask), 0.0, places=6)
        two = same.copy()
        two.paste((128, 128, 128), (4, 0, 8, 8))
        self.assertGreater(sb.colour_distance(two, mask), 40)

    def test_distance_needs_both_regions(self):
        with self.assertRaises(ValueError):
            sb.colour_distance(Image.new("RGB", (4, 4)), Image.new("L", (4, 4), 255))

    def test_groups_cover_every_distance_once(self):
        self.assertEqual(sb.group_of(0.0), "similar")
        self.assertEqual(sb.group_of(19.99), "similar")
        self.assertEqual(sb.group_of(20.0), "medium")
        self.assertEqual(sb.group_of(40.0), "distinct")
        self.assertEqual(sb.group_of(500.0), "distinct")


class AssignmentTests(unittest.TestCase):
    def test_balanced_without_repeats(self):
        plan = sb.assign(584, 55, per_image=10)
        self.assertTrue(all(len(set(row)) == 10 for row in plan))
        counts = np.bincount([b for row in plan for b in row], minlength=55)
        self.assertLessEqual(counts.max() - counts.min(), 1)

    def test_deterministic(self):
        self.assertEqual(sb.assign(20, 7, 3), sb.assign(20, 7, 3))

    def test_too_many_per_image(self):
        with self.assertRaises(ValueError):
            sb.assign(3, 2, per_image=3)


class CompositeTests(unittest.TestCase):
    def test_same_key_same_pixels_and_leaf_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            bg = os.path.join(tmp, "bg.png")
            rng = np.random.default_rng(0)
            Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(bg)
            leaf = Image.new("RGB", (32, 32), (30, 160, 30))
            mask = Image.new("L", (32, 32), 0)
            mask.paste(255, (8, 8, 24, 24))
            a = np.asarray(sb.composite(leaf, mask, bg, "k"))
            b = np.asarray(sb.composite(leaf, mask, bg, "k"))
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a[12:20, 12:20], np.full((8, 8, 3), (30, 160, 30)))
            self.assertFalse((a[:4, :4] == (30, 160, 30)).all())


class SummaryTests(unittest.TestCase):
    def test_seed_means_per_condition_model_group(self):
        rows = [{"condition": "C2", "model": "m", "group": "similar", "accuracy": a, "macro_f1": a, "images": 5}
                for a in (0.5, 0.7)]
        s = sb.summarise(rows)["C2"]["m"]["similar"]
        self.assertAlmostEqual(s["accuracy"], 0.6)
        self.assertEqual(s["seeds"], 2)


if __name__ == "__main__":
    unittest.main()
