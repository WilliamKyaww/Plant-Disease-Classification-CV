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

C1, C2, the ablation conditions and C3 (which reuses C2's augmentation) were
added in phase 05. The v1 transforms (``src/transforms.py``) are left
unchanged.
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


def train_transform_c1(size: int = IMAGE_SIZE) -> T.Compose:
    """C1: C0 plus the "basic data augmentation" of Gui et al. (2021).

    Values from the authors' released code (FPDR commit 58e393c,
    ``dataload/base_aug.py::preprocess_baseline``): rotation up to 45 degrees,
    random greyscale (torchvision default p = 0.1), colour jitter with
    brightness, contrast and saturation 0.4 and hue 0.2. As in that code,
    rotation leaves black corners.
    """
    return T.Compose(
        _resize_and_crop(size)
        + [T.RandomHorizontalFlip(p=0.5), T.RandomVerticalFlip(p=0.5),
           T.RandomRotation(45, interpolation=InterpolationMode.BILINEAR),
           T.RandomGrayscale(p=0.1),
           T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2)]
        + _to_normalised_tensor()
    )


def _leaf_aware(size: int, background: bool, resize: bool):
    """C1 preceded by background replacement and/or leaf resizing (needs PDD_BACKGROUND_ROOT)."""
    import os
    from src.leaf_aug import BackgroundReplace, LeafAwareTransform, LeafResize
    steps = []
    if background:
        root = os.environ.get("PDD_BACKGROUND_ROOT")
        if not root:
            raise FileNotFoundError("Background replacement needs PDD_BACKGROUND_ROOT")
        if not os.path.isfile(os.path.join(root, "manifest.csv")):
            # No fallback to "every image in the folder": that would let the 55
            # held-out stress photos into training (C3 review, finding 8).
            raise FileNotFoundError(f"No background manifest (manifest.csv) in {root}; training needs the "
                                    "frozen set so that only its 'train' split is used")
        # Frozen set (src.backgrounds): training uses the "train" split only;
        # the "stress" split is held out for the similar-colour test (5.21).
        from src.backgrounds import paths as background_paths
        files = background_paths(root, "train")
        steps.append(BackgroundReplace(files, p=0.3))
    if resize:
        steps.append(LeafResize(p=0.75))
    return LeafAwareTransform(steps, train_transform_c1(size))


TRAIN_TRANSFORMS = {
    "C0": train_transform_c0,
    "C1": train_transform_c1,
    "C2": lambda size: _leaf_aware(size, background=True, resize=True),
    "A-BR": lambda size: _leaf_aware(size, background=True, resize=False),   # ablation: C1 + BR only
    "A-LR": lambda size: _leaf_aware(size, background=False, resize=True),   # ablation: C1 + LR only
    # C3 = C2 plus two training losses (src/c3.py); the augmentation is C2's, unchanged.
    "C3": lambda size: _leaf_aware(size, background=True, resize=True),
}


def train_transform(condition: str, size: int = IMAGE_SIZE):
    if condition not in TRAIN_TRANSFORMS:
        raise ValueError(f"No training transform for condition '{condition}'")
    return TRAIN_TRANSFORMS[condition](size)


def describe(transform: T.Compose) -> list[str]:
    """Text form of a transform for the run record."""
    return [repr(step) for step in transform.transforms]
