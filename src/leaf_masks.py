"""
Leaf masks for background replacement and leaf resizing (tasks 5.02, 5.03).

Source: the PlantVillage authors' segmented images (``raw/segmented`` in
spMohanty/PlantVillage-Dataset, pinned commit), in which the background has been
set to black. For every split v2 image:

1. download ``<class>/<stem>_final_masked.jpg`` from the pinned commit;
2. foreground = pixels whose brightest channel exceeds ``THRESHOLD``
   (JPEG leaves near-black noise in the background);
3. remove specks (binary opening), keep the largest connected component, and
   fill interior holes, so dark lesions inside the leaf stay in the mask
   (protocol section 8: the paper's HSV threshold drops them);
4. check alignment with our colour image: inside the mask, the grey-level
   pattern of the segmented and colour images must correlate (``MIN_ALIGN_CORR``),
   and best with no shift: a 3-pixel shift either way must not match better.
   (Raw colours differ, because the authors colour-enhanced the segmented images.)

Masks are written as 1-bit PNG files (255 = leaf) mirroring the image layout,
with ``masks.csv`` listing per image the mask SHA-256, leaf area share, holes
filled, alignment difference and status. Masks are data: they go to Kaggle
as a private dataset, not into Git; ``masks.csv`` is the manifest.

    python -m src.leaf_masks build --out MASK_ROOT
    python -m src.leaf_masks verify --root MASK_ROOT
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from src import data_v2
    from src.external_manifest import http_get
    from src.leaf_groups import UPSTREAM_CLASS_BY_FOLDER
    from src.utils import PROJECT_ROOT
except ImportError:  # pragma: no cover
    from . import data_v2
    from .external_manifest import http_get
    from .leaf_groups import UPSTREAM_CLASS_BY_FOLDER
    from .utils import PROJECT_ROOT

REPO = "spMohanty/PlantVillage-Dataset"
COMMIT = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"   # as recorded for the leaf map
THRESHOLD = 25          # brightest channel above this = foreground in the segmented image
OPENING = 2             # radius of the speck-removing opening, pixels
MIN_LEAF_SHARE = 0.03   # smaller masks are flagged
MIN_ALIGN_CORR = 0.5    # grey-level correlation, segmented against colour, inside the leaf
COLUMNS = ["image_path", "mask_path", "segmented_url_path", "mask_sha256", "leaf_share",
           "holes_filled_share", "align_corr", "status"]


def segmented_rel(image_path: str) -> str:
    """Upstream path of the segmented image for a manifest path (``Datasets/<folder>/<file>``)."""
    _, folder, name = image_path.replace("\\", "/").split("/", 2)
    stem = os.path.splitext(name)[0]
    return f"raw/segmented/{UPSTREAM_CLASS_BY_FOLDER[folder]}/{stem}_final_masked.jpg"


def mask_rel(image_path: str) -> str:
    _, folder, name = image_path.replace("\\", "/").split("/", 2)
    return f"{folder}/{os.path.splitext(name)[0]}.png"


def mask_from_segmented(seg: np.ndarray) -> tuple[np.ndarray, float]:
    """Boolean leaf mask from a segmented RGB array, and the share of pixels added by hole filling."""
    fg = seg.max(axis=2) > THRESHOLD
    if OPENING:
        structure = ndimage.generate_binary_structure(2, 1)
        fg = ndimage.binary_opening(fg, structure=structure, iterations=OPENING)
    labels, n = ndimage.label(fg)
    if n == 0:
        return fg, 0.0
    sizes = ndimage.sum(fg, labels, range(1, n + 1))
    fg = labels == (int(np.argmax(sizes)) + 1)
    filled = ndimage.binary_fill_holes(fg)
    return filled, float((filled & ~fg).mean())


def alignment_correlation(seg: np.ndarray, colour: np.ndarray, mask: np.ndarray) -> float:
    """Pearson correlation of grey levels inside the leaf, segmented against colour image.

    The segmented images are colour-enhanced by their authors, so raw pixel
    differences are large even when the leaf lines up exactly; the pattern of
    light and dark (veins, lesions) still matches, which correlation measures.
    """
    inside = mask & (seg.max(axis=2) > THRESHOLD)
    if inside.sum() < 100:
        return 0.0
    a = seg[inside].astype(float).mean(axis=1)
    b = colour[inside].astype(float).mean(axis=1)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def best_shift(seg: np.ndarray, colour: np.ndarray, mask: np.ndarray, step: int = 3) -> tuple[int, int]:
    """The shift of the colour image, among 0 and ±``step`` pixels, that correlates best with the segmented one."""
    scores = {}
    for dy in (-step, 0, step):
        for dx in (-step, 0, step):
            shifted = np.roll(np.roll(colour, dy, axis=0), dx, axis=1)
            scores[(dy, dx)] = alignment_correlation(seg, shifted, mask)
    return max(scores, key=scores.get)


def build_one(image_path: str, colour_root: str, out_root: str, fetch=http_get) -> dict:
    seg_rel = segmented_rel(image_path)
    url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{urllib.parse.quote(seg_rel, safe='/')}"
    row = {"image_path": image_path, "mask_path": mask_rel(image_path), "segmented_url_path": seg_rel,
           "mask_sha256": "", "leaf_share": "", "holes_filled_share": "", "align_corr": "", "status": ""}
    try:
        seg = np.asarray(Image.open(io.BytesIO(fetch(url))).convert("RGB"))
    except Exception as error:  # missing upstream file or network failure
        row["status"] = f"no_segmented:{type(error).__name__}"
        return row
    colour_path = data_v2.resolve_path(data_v2.Record("plantvillage", image_path, 0, ""), colour_root)
    with Image.open(colour_path) as im:
        colour = np.asarray(im.convert("RGB"))
    if seg.shape != colour.shape:
        row["status"] = f"size_mismatch:{seg.shape[1]}x{seg.shape[0]}"
        return row
    mask, filled_share = mask_from_segmented(seg)
    row["leaf_share"] = round(float(mask.mean()), 4)
    row["holes_filled_share"] = round(filled_share, 4)
    row["align_corr"] = round(alignment_correlation(seg, colour, mask), 3)
    if row["leaf_share"] < MIN_LEAF_SHARE:
        row["status"] = "too_small"
    elif row["align_corr"] < MIN_ALIGN_CORR or best_shift(seg, colour, mask) != (0, 0):
        row["status"] = "misaligned"
    else:
        row["status"] = "ok"
    out_path = os.path.join(out_root, *row["mask_path"].split("/"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray((mask * 255).astype(np.uint8)).convert("1").save(out_path, optimize=True)
    row["mask_sha256"] = data_v2.sha256_file(out_path)
    return row


def split_v2_paths() -> list[str]:
    paths = []
    for part in data_v2.PARTITIONS:
        paths += [r.path for r in data_v2.load_split_v2(part)[0]]
    return sorted(paths)


def load_mask(root: str, image_path: str, size: tuple[int, int] | None = None) -> Image.Image:
    """The leaf mask of a manifest image as an 'L' image (255 = leaf)."""
    with Image.open(os.path.join(root, *mask_rel(image_path).split("/"))) as m:
        mask = m.convert("L")
    if size and mask.size != size:
        mask = mask.resize(size, Image.NEAREST)
    return mask


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--limit", type=int, default=0, help="first N images only (for checks)")
    b.add_argument("--workers", type=int, default=8)
    v = sub.add_parser("verify")
    v.add_argument("--root", required=True)
    args = p.parse_args(argv)

    if args.command == "verify":
        with open(os.path.join(args.root, "masks.csv"), newline="", encoding="utf-8") as h:
            rows = [r for r in csv.DictReader(h) if r["status"] == "ok"]   # only passing masks are shipped
        bad = [r["mask_path"] for r in rows
               if data_v2.sha256_file(os.path.join(args.root, *r["mask_path"].split("/"))) != r["mask_sha256"]]
        print(f"{len(rows) - len(bad)}/{len(rows)} masks match masks.csv")
        return 1 if bad else 0

    colour_root = data_v2.data_root("plantvillage")
    paths = split_v2_paths()
    if args.limit:
        paths = paths[: args.limit]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda path: build_one(path, colour_root, args.out), paths))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "masks.csv"), "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        key = r["status"].split(":")[0]
        counts[key] = counts.get(key, 0) + 1
    print(f"{len(rows)} images: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
