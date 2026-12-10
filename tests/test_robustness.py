import unittest

import numpy as np
from PIL import Image

from src import corruptions as cr
from src import robustness as rb


def _leaf():
    """A green ellipse on a light grey background, like a PlantVillage photo."""
    arr = np.full((256, 256, 3), 200, np.uint8)
    yy, xx = np.mgrid[0:256, 0:256]
    inside = ((xx - 128) / 90) ** 2 + ((yy - 128) / 60) ** 2 < 1
    arr[inside] = (60, 140, 50)
    arr[100:110, 100:110] = (90, 60, 30)   # a lesion
    return Image.fromarray(arr)


class TestCorruptions(unittest.TestCase):
    def test_every_setting_keeps_size_and_mode(self):
        leaf = _leaf()
        for name in cr.NAMES:
            for s in cr.SEVERITIES:
                out = cr.corrupt(leaf, name, s, key="a")
                self.assertEqual(out.size, leaf.size, (name, s))
                self.assertEqual(out.mode, "RGB")

    def test_deterministic_per_image_and_different_across_images(self):
        leaf = _leaf()
        for name in ("sensor_noise", "shadow", "motion_blur", "colour_cast", "cut_off"):
            a = np.asarray(cr.corrupt(leaf, name, 3, key="img1"))
            b = np.asarray(cr.corrupt(leaf, name, 3, key="img1"))
            self.assertTrue(np.array_equal(a, b), name)
        n1 = np.asarray(cr.corrupt(leaf, "sensor_noise", 3, key="img1"))
        n2 = np.asarray(cr.corrupt(leaf, "sensor_noise", 3, key="img2"))
        self.assertFalse(np.array_equal(n1, n2))

    def test_severity_increases_the_damage(self):
        leaf = np.asarray(_leaf()).astype(float)
        for name in cr.NAMES:
            diffs = [np.abs(np.asarray(cr.corrupt(_leaf(), name, s, key="k")).astype(float) - leaf).mean()
                     for s in cr.SEVERITIES]
            self.assertGreater(diffs[-1], diffs[0], name)

    def test_darker_is_darker_and_zoom_keeps_background_colour(self):
        leaf = _leaf()
        self.assertLess(np.asarray(cr.corrupt(leaf, "darker", 5)).mean(), np.asarray(leaf).mean())
        corner = np.asarray(cr.corrupt(leaf, "zoom_out", 5))[0, 0]
        self.assertTrue(np.allclose(corner, (200, 200, 200), atol=1))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            cr.corrupt(_leaf(), "fog", 1)
        with self.assertRaises(ValueError):
            cr.corrupt(_leaf(), "darker", 6)

    def test_sixty_one_settings(self):
        self.assertEqual(len(rb.settings()), 1 + 12 * 5)


class TestSummary(unittest.TestCase):
    def test_summary_numbers(self):
        rows = []
        for seed, clean in ((41, 1.0), (42, 0.8)):
            rows.append({"model": "m", "seed": seed, "corruption": "clean", "severity": 0,
                         "macro_f1": clean, "accuracy": clean})
            for name in cr.NAMES:
                for s in cr.SEVERITIES:
                    rows.append({"model": "m", "seed": seed, "corruption": name, "severity": s,
                                 "macro_f1": 0.45, "accuracy": 0.5})
        s = rb.summarise(rows)["m"]
        self.assertAlmostEqual(s["clean_macro_f1"], 0.9)
        self.assertAlmostEqual(s["mean_corrupted_macro_f1"], 0.45)
        self.assertAlmostEqual(s["relative_drop"], 0.5)
        self.assertEqual(set(s["per_group"]), {"lighting", "camera", "framing"})


if __name__ == "__main__":
    unittest.main()
