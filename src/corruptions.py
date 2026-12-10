"""
Simulated real-world image corruptions (DEC-015 tier A; task 6.15).

Twelve corruptions, each at severities 1 (mild) to 5 (severe), fixed before any
model was evaluated on them. They are applied to the original image before the
evaluation transform. Severity values follow ImageNet-C (Hendrycks and
Dietterich, 2019) where it defines the same corruption; the others were chosen
to span "barely visible" to "hard for a person".

Every corruption is deterministic for a given (image path, corruption,
severity), so all models see exactly the same corrupted images.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

SEVERITIES = (1, 2, 3, 4, 5)

PARAMS = {
    # lighting
    "darker": (0.8, 0.65, 0.5, 0.35, 0.2),            # brightness factor
    "brighter": (1.2, 1.4, 1.6, 1.8, 2.0),             # brightness factor
    "low_contrast": (0.75, 0.6, 0.45, 0.3, 0.15),      # contrast factor
    "colour_cast": (0.08, 0.16, 0.24, 0.32, 0.40),     # strength of a warm or cool tint
    "shadow": (0.85, 0.7, 0.55, 0.4, 0.25),            # brightness inside the shadow
    # camera quality
    "defocus_blur": (1, 2, 3, 4, 6),                   # Gaussian radius in pixels
    "motion_blur": (5, 9, 13, 17, 23),                 # streak length in pixels
    "sensor_noise": (0.08, 0.12, 0.18, 0.26, 0.38),    # Gaussian sigma (ImageNet-C)
    "jpeg": (25, 18, 15, 10, 7),                       # JPEG quality (ImageNet-C)
    "low_resolution": (2, 3, 4, 6, 8),                 # downscale factor, then back up
    # framing
    "zoom_out": (0.85, 0.7, 0.55, 0.45, 0.35),         # leaf size relative to the frame
    "cut_off": (0.1, 0.2, 0.3, 0.4, 0.5),              # share of the frame shifted out
}
GROUPS = {
    "lighting": ("darker", "brighter", "low_contrast", "colour_cast", "shadow"),
    "camera": ("defocus_blur", "motion_blur", "sensor_noise", "jpeg", "low_resolution"),
    "framing": ("zoom_out", "cut_off"),
}
NAMES = tuple(PARAMS)


def _rng(key: str, name: str, severity: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{key}|{name}|{severity}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _border_colour(arr: np.ndarray) -> tuple[int, int, int]:
    edge = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    return tuple(int(v) for v in np.median(edge, axis=0))


def _to_image(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def corrupt(image: Image.Image, name: str, severity: int, key: str = "") -> Image.Image:
    """Return a corrupted RGB copy of ``image``; ``key`` (the manifest path) fixes the randomness."""
    if name not in PARAMS:
        raise ValueError(f"Unknown corruption '{name}'. Use one of {NAMES}")
    if severity not in SEVERITIES:
        raise ValueError(f"Severity must be one of {SEVERITIES}")
    p = PARAMS[name][severity - 1]
    rng = _rng(key, name, severity)
    img = image.convert("RGB")
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]

    if name == "darker" or name == "brighter":
        return ImageEnhance.Brightness(img).enhance(p)
    if name == "low_contrast":
        return ImageEnhance.Contrast(img).enhance(p)
    if name == "colour_cast":
        warm = rng.random() < 0.5
        gains = np.array([1 + p, 1.0, 1 - p]) if warm else np.array([1 - p, 1.0, 1 + p])
        return _to_image(arr * gains)
    if name == "shadow":
        # A straight-edged shadow over one side of the image, at a random angle.
        angle = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w]
        side = (xx - w / 2) * np.cos(angle) + (yy - h / 2) * np.sin(angle) > rng.uniform(-0.2, 0.2) * w
        out = arr.copy()
        out[side] *= p
        return _to_image(out)
    if name == "defocus_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=p))
    if name == "motion_blur":
        angle = rng.uniform(0, np.pi)
        dx, dy = np.cos(angle), np.sin(angle)
        pad = p
        padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        acc = np.zeros_like(arr)
        for k in range(p):
            t = k - (p - 1) / 2
            oy, ox = int(round(pad + t * dy)), int(round(pad + t * dx))
            acc += padded[oy:oy + h, ox:ox + w]
        return _to_image(acc / p)
    if name == "sensor_noise":
        return _to_image(arr + rng.normal(0, p * 255, arr.shape))
    if name == "jpeg":
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=p)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")
    if name == "low_resolution":
        small = img.resize((max(1, w // p), max(1, h // p)), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    if name == "zoom_out":
        canvas = Image.new("RGB", (w, h), _border_colour(arr.astype(np.uint8)))
        small = img.resize((max(1, int(w * p)), max(1, int(h * p))), Image.BICUBIC)
        canvas.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
        return canvas
    if name == "cut_off":
        angle = rng.uniform(0, 2 * np.pi)
        ox, oy = int(round(np.cos(angle) * p * w)), int(round(np.sin(angle) * p * h))
        canvas = Image.new("RGB", (w, h), _border_colour(arr.astype(np.uint8)))
        canvas.paste(img, (ox, oy))
        return canvas
    raise AssertionError(name)  # pragma: no cover
