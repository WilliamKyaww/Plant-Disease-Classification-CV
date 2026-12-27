import contextlib
import os
import random
import shutil
import tempfile
import unittest

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from src import transforms_v2 as tv
from src.utils import IMAGENET_MEAN, IMAGENET_STD


@contextlib.contextmanager
def _backgrounds(with_manifest: bool):
    """A background folder with 2 'train' and 1 'stress' photos, as PDD_BACKGROUND_ROOT."""
    from src import backgrounds
    root = tempfile.mkdtemp()
    os.makedirs(os.path.join(root, "images"))
    rows = []
    for i, (split, colour) in enumerate((("train", (30, 120, 30)), ("train", (120, 90, 40)),
                                         ("stress", (200, 0, 200)))):
        name = f"bg{i}.png"
        Image.new("RGB", (300, 300), colour).save(os.path.join(root, "images", name))
        rows.append({c: "" for c in backgrounds.COLUMNS} | {"file": name, "split": split, "status": "ok"})
    if with_manifest:
        backgrounds.write(root, rows)
    old = os.environ.get("PDD_BACKGROUND_ROOT")
    os.environ["PDD_BACKGROUND_ROOT"] = root
    try:
        yield root
    finally:
        if old is None:
            os.environ.pop("PDD_BACKGROUND_ROOT", None)
        else:
            os.environ["PDD_BACKGROUND_ROOT"] = old
        shutil.rmtree(root)


def _stripes(width: int, height: int) -> Image.Image:
    """An image whose red channel encodes the column, so cropping is visible."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = (np.arange(width) * 255 // (width - 1))[None, :]
    arr[:, :, 1] = 128
    return Image.fromarray(arr)


class TestTransformsV2(unittest.TestCase):
    def test_eval_output_is_identical_on_repeat(self):
        image = _stripes(400, 300)
        transform = tv.eval_transform()
        torch.manual_seed(0)
        first = transform(image)
        torch.manual_seed(1)
        second = transform(image)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(tuple(first.shape), (3, 224, 224))

    def test_eval_contains_no_augmentation(self):
        names = [type(step).__name__ for step in tv.eval_transform().transforms]
        self.assertEqual(names, ["Resize", "CenterCrop", "ToTensor", "Normalize"])
        self.assertFalse(any(n.startswith("Random") or "Jitter" in n for n in names))

    def test_eval_keeps_aspect_ratio(self):
        # 448x224: the shorter side is already 224, so the result is the central
        # 224 columns, unstretched. A square stretch would show all 448 columns.
        image = _stripes(448, 224)
        out = tv.eval_transform()(image)
        red = out[0] * IMAGENET_STD[0] + IMAGENET_MEAN[0]
        expected = np.asarray(image)[:, 112:336, 0] / 255.0
        self.assertTrue(np.allclose(red.numpy(), expected, atol=1e-6))

    def test_eval_uses_bicubic_resize(self):
        resize = tv.eval_transform().transforms[0]
        self.assertEqual(resize.interpolation, T.InterpolationMode.BICUBIC)
        self.assertEqual(resize.size, 224)

    def test_c0_adds_only_flips(self):
        names = [type(step).__name__ for step in tv.train_transform_c0().transforms]
        self.assertEqual(names, ["Resize", "CenterCrop", "RandomHorizontalFlip",
                                 "RandomVerticalFlip", "ToTensor", "Normalize"])

    def test_c1_adds_the_paper_augmentation(self):
        steps = tv.train_transform("C1").transforms
        names = [type(s).__name__ for s in steps]
        self.assertEqual(names, ["Resize", "CenterCrop", "RandomHorizontalFlip", "RandomVerticalFlip",
                                 "RandomRotation", "RandomGrayscale", "ColorJitter", "ToTensor", "Normalize"])
        jitter = steps[6]
        self.assertEqual(jitter.brightness, (0.6, 1.4))
        self.assertEqual(jitter.hue, (-0.2, 0.2))
        self.assertEqual(steps[4].degrees, [-45.0, 45.0])
        self.assertEqual(steps[5].p, 0.1)
        out = tv.train_transform("C1")(_stripes(300, 260))
        self.assertEqual(tuple(out.shape), (3, 224, 224))
        with self.assertRaises(ValueError):
            tv.train_transform("C4")

    def test_c3_uses_exactly_the_c2_augmentation(self):
        with _backgrounds(with_manifest=True):
            c2, c3 = tv.train_transform("C2"), tv.train_transform("C3")
            self.assertEqual(tv.describe(c2), tv.describe(c3))
            self.assertIn("BackgroundReplace(p=0.3, backgrounds=2)", tv.describe(c3)[0])   # train split only
            image, mask = _stripes(256, 256), Image.new("L", (256, 256), 0)
            mask.paste(255, (60, 60, 200, 200))
            for seed in range(6):
                outs = []
                for transform in (c2, c3):
                    random.seed(seed)
                    torch.manual_seed(seed)
                    outs.append(transform(image, mask))
                self.assertTrue(torch.equal(*outs), seed)

    def test_background_conditions_refuse_a_folder_without_its_manifest(self):
        # Without manifest.csv the old fallback used every file, stress photos included.
        with _backgrounds(with_manifest=False):
            for condition in ("C2", "A-BR", "C3"):
                with self.assertRaises(FileNotFoundError, msg=condition):
                    tv.train_transform(condition)
            tv.train_transform("A-LR")          # leaf resizing only: reads no backgrounds

    def test_c0_without_flip_equals_eval(self):
        image = _stripes(256, 256)
        train = tv.train_transform_c0()
        for step in train.transforms:
            if isinstance(step, (T.RandomHorizontalFlip, T.RandomVerticalFlip)):
                step.p = 0.0
        self.assertTrue(torch.equal(train(image), tv.eval_transform()(image)))


if __name__ == "__main__":
    unittest.main()
