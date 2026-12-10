"""
Leaf-aware augmentations for C2 and the component ablation (tasks 5.06, 5.07;
protocol section 8; design in docs/research/c2-design.md).

Both take a PlantVillage colour image and its leaf mask (src.leaf_masks), so
they need the mask at training time; evaluation never uses them.

- ``BackgroundReplace``: with probability ``p`` (0.3, as Gui et al.), the
  colour image's leaf is composited onto a random crop of a random background
  photograph. The mask edge is softened by 1 pixel to avoid a cut-out halo.
- ``LeafResize``: with probability ``p`` (0.75, as the released
  ``RandomCropping``), the image is scaled by a factor in [0.5, 2.0] (paper),
  placed at a random position on a 448×448 canvas filled with the image's own
  border colour, and a square box of 0.3 to 1.0 of the canvas side that holds
  at least half of the leaf is cut out. The paper uses a black canvas; the
  border colour avoids teaching "black edge = PlantVillage" and keeps this
  augmentation free of new backgrounds, so the ablation separates the two.

Randomness comes from Python's ``random`` module, which the runner reseeds
every epoch and every data-loader worker, so runs stay reproducible.
"""
from __future__ import annotations

import os
import random

import numpy as np
from PIL import Image, ImageFilter

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def list_backgrounds(root: str) -> list[str]:
    files = []
    for dirpath, _, names in os.walk(root):
        files += [os.path.join(dirpath, n) for n in names if n.lower().endswith(IMAGE_EXTENSIONS)]
    if not files:
        raise FileNotFoundError(f"No background images under {root}")
    return sorted(files)


def border_colour(image: Image.Image) -> tuple[int, int, int]:
    arr = np.asarray(image.convert("RGB"))
    edge = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    return tuple(int(v) for v in np.median(edge, axis=0))


def random_background(path: str, size: tuple[int, int], rng: random.Random) -> Image.Image:
    """A random square crop of a background photograph, resized to ``size``."""
    with Image.open(path) as im:
        bg = im.convert("RGB")
    w, h = bg.size
    side = int(min(w, h) * rng.uniform(0.5, 1.0))
    x, y = rng.randint(0, w - side), rng.randint(0, h - side)
    bg = bg.crop((x, y, x + side, y + side)).resize(size, Image.BICUBIC)
    if rng.random() < 0.5:
        bg = bg.transpose(Image.FLIP_LEFT_RIGHT)
    return bg


class BackgroundReplace:
    def __init__(self, background_paths: list[str], p: float = 0.3):
        if not background_paths:
            raise ValueError("BackgroundReplace needs at least one background image")
        self.paths = list(background_paths)
        self.p = p

    def __call__(self, image: Image.Image, mask: Image.Image, rng: random.Random | None = None):
        rng = rng or random
        if rng.random() >= self.p:
            return image, mask
        bg = random_background(rng.choice(self.paths), image.size, rng)
        alpha = mask.convert("L").filter(ImageFilter.GaussianBlur(1))
        return Image.composite(image.convert("RGB"), bg, alpha), mask

    def __repr__(self):
        return f"BackgroundReplace(p={self.p}, backgrounds={len(self.paths)})"


class LeafResize:
    def __init__(self, p: float = 0.75, scale=(0.5, 2.0), canvas: int = 448, box=(0.3, 1.0),
                 min_leaf_kept: float = 0.5, attempts: int = 10):
        self.p, self.scale, self.canvas, self.box = p, scale, canvas, box
        self.min_leaf_kept, self.attempts = min_leaf_kept, attempts

    def __call__(self, image: Image.Image, mask: Image.Image, rng: random.Random | None = None):
        rng = rng or random
        if rng.random() >= self.p:
            return image, mask
        image, mask = image.convert("RGB"), mask.convert("L")
        s = rng.uniform(*self.scale)
        size = max(8, int(round(image.width * s)))
        img = image.resize((size, size), Image.BICUBIC)
        msk = mask.resize((size, size), Image.NEAREST)
        n = self.canvas
        canvas = Image.new("RGB", (n, n), border_colour(image))
        canvas_mask = Image.new("L", (n, n), 0)
        # Position: anywhere such that at least part of the image is on the canvas.
        x = rng.randint(min(0, n - size), max(0, n - size))
        y = rng.randint(min(0, n - size), max(0, n - size))
        canvas.paste(img, (x, y))
        canvas_mask.paste(msk, (x, y))
        cm = np.asarray(canvas_mask) > 127
        total = cm.sum()
        if total == 0:
            return image, mask
        for _ in range(self.attempts):
            side = int(n * rng.uniform(*self.box))
            bx, by = rng.randint(0, n - side), rng.randint(0, n - side)
            if cm[by:by + side, bx:bx + side].sum() >= self.min_leaf_kept * total:
                break
        else:  # fall back to the smallest square around the whole leaf
            ys, xs = np.nonzero(cm)
            side = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
            bx = int(min(max(0, xs.min()), n - side))
            by = int(min(max(0, ys.min()), n - side))
        crop = (bx, by, bx + side, by + side)
        return canvas.crop(crop).resize(image.size, Image.BICUBIC), \
            canvas_mask.crop(crop).resize(image.size, Image.NEAREST)

    def __repr__(self):
        return f"LeafResize(p={self.p}, scale={self.scale}, canvas={self.canvas}, box={self.box})"


class LeafAwareTransform:
    """Leaf-aware steps on (image, mask), then an ordinary torchvision pipeline on the image."""

    needs_mask = True

    def __init__(self, steps: list, image_transform):
        self.steps = list(steps)
        self.image_transform = image_transform
        self.transforms = self.steps + list(getattr(image_transform, "transforms", [image_transform]))

    def __call__(self, image: Image.Image, mask: Image.Image | None):
        # Images without a usable mask (0.9% of split v2, listed in masks.csv)
        # skip the leaf-aware steps and get the C1 pipeline only.
        if mask is not None:
            for step in self.steps:
                image, mask = step(image, mask)
        return self.image_transform(image)

    def __repr__(self):
        return f"LeafAwareTransform({self.steps}, {self.image_transform})"
