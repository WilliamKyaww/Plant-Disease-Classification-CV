"""
Image transforms for protocol v2 (task 2.05).

- ``eval_transform``: the one deterministic test transform for every model and
  dataset (protocol section 9): resize the shorter side to 224 with bicubic
  interpolation, centre-crop 224x224, ImageNet normalisation. Non-square
  external images keep their aspect ratio, unlike the v1 transform, which
  stretched them to a square.
- ``train_transform_c0``: the C0 recipe (protocol section 7: resize and flips
  only). The same resize and crop as evaluation, then horizontal and vertical
  flips. PlantVillage images are 256x256, so the crop removes the same border
  at training and at test time.

Transforms for C1 to C3 are added in phase 05. The v1 transforms
(``src/transforms.py``) are left unchanged.
"""
from __future__ import annotations

import torchvision.transforms as T
from torchvision.transforms import InterpolationMode

try:
    from src.utils import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE
except ImportError:  # pragma: no cover - package-relative fallback
    from .utils import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE


def _resize_and_crop(size: int) -> list:
    return [
        T.Resize(size, interpolation=InterpolationMode.BICUBIC, antialias=True),
        T.CenterCrop(size),
    ]


def _to_normalised_tensor() -> list:
    return [T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]


def eval_transform(size: int = IMAGE_SIZE) -> T.Compose:
    """Deterministic evaluation transform; contains no random operation."""
    return T.Compose(_resize_and_crop(size) + _to_normalised_tensor())


def train_transform_c0(size: int = IMAGE_SIZE) -> T.Compose:
    """C0 training transform: resize, centre crop, random horizontal and vertical flips."""
    return T.Compose(
        _resize_and_crop(size)
        + [T.RandomHorizontalFlip(p=0.5), T.RandomVerticalFlip(p=0.5)]
        + _to_normalised_tensor()
    )


def describe(transform: T.Compose) -> list[str]:
    """Text form of a transform for the run record."""
    return [repr(step) for step in transform.transforms]
