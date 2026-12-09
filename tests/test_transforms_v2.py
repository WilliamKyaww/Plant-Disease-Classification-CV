import unittest

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from src import transforms_v2 as tv
from src.utils import IMAGENET_MEAN, IMAGENET_STD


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

    def test_c0_without_flip_equals_eval(self):
        image = _stripes(256, 256)
        train = tv.train_transform_c0()
        for step in train.transforms:
            if isinstance(step, (T.RandomHorizontalFlip, T.RandomVerticalFlip)):
                step.p = 0.0
        self.assertTrue(torch.equal(train(image), tv.eval_transform()(image)))


if __name__ == "__main__":
    unittest.main()
