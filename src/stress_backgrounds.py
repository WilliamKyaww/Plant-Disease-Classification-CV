"""
Similar-colour background stress test (task 5.21; DEC-015 tier A).

Question: how much does a model's accuracy depend on how close the background
colour is to the leaf colour, and does training with background replacement
(C2) change that?

- Images: the same fixed sample of the PlantVillage v2 test partition as
  ``src.robustness`` (``--per-class`` per class, seed 0). Images without a
  leaf mask that passed the checks (``src.leaf_masks``) are left out; the
  number is recorded.
- Backgrounds: the 55 held-out "stress" photographs of the frozen background
  set (``manifests/backgrounds/v1``). None of them was used in training.
- Composites: each image is pasted onto ``--per-image`` backgrounds (default
  10), assigned in a fixed, balanced order (seed 0) so every background is used
  about equally often. Placement follows ``src.leaf_aug.BackgroundReplace``
  (random square crop of 50% to 100%, random flip, 1-pixel soft edge), seeded
  by image and background, so every model sees identical pixels.
- Colour distance: CIE76 colour difference (Delta E, in CIELAB) between the
  mean colour of the leaf pixels and the mean colour of the background pixels
  of the composite. Groups use the fixed cut-offs in ``GROUPS``, set from the
  distribution of distances alone, before any model was scored.
- Output per run, per group: accuracy and macro-F1, and the same on the
  original (plain-background) images as a reference; seed means per model and
  condition; a per-composite table; per-image logits.

    python -m src.stress_backgrounds distances --out OUT_DIR
    python -m src.stress_backgrounds score RUNS_ROOT [RUNS_ROOT ...] --conditions C0,C1,C2 --out OUT_DIR

Needs PDD_MASK_ROOT and PDD_BACKGROUND_ROOT (as for C2 training).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

try:
    from src import backgrounds, data_v2, leaf_aug, leaf_masks
    from src.train_v2 import subset_per_class
except ImportError:  # pragma: no cover
    from . import backgrounds, data_v2, leaf_aug, leaf_masks
    from .train_v2 import subset_per_class

# Delta E cut-offs (CIE76). A difference of about 2.3 is just noticeable;
# leaf against green foliage is typically 10 to 30, against soil, stone or
# concrete 30 and above. Fixed from the distance distribution (``distances``)
# before any model was scored.
GROUPS = (("similar", 0.0, 20.0), ("medium", 20.0, 40.0), ("distinct", 40.0, float("inf")))
PER_IMAGE = 10
PER_CLASS = 40


# ---------------------------------------------------------------- colour
def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """CIELAB (D65) of sRGB colours given as uint8 or 0-255 floats, shape (..., 3)."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def colour_distance(image: Image.Image, mask: Image.Image) -> float:
    """Delta E between the mean Lab colour of the leaf pixels and of the other pixels."""
    lab = srgb_to_lab(np.asarray(image.convert("RGB")))
    leaf = np.asarray(mask.convert("L")) > 127
    if leaf.all() or not leaf.any():
        raise ValueError("mask must contain both leaf and background pixels")
    return float(np.linalg.norm(lab[leaf].mean(0) - lab[~leaf].mean(0)))


def group_of(distance: float) -> str:
    for name, low, high in GROUPS:
        if low <= distance < high:
            return name
    raise ValueError(distance)


# ---------------------------------------------------------------- composites
def assign(n_images: int, n_backgrounds: int, per_image: int = PER_IMAGE, seed: int = 0) -> list[list[int]]:
    """Background indices per image: a shuffled cycle, so use is balanced and no image repeats one."""
    if per_image > n_backgrounds:
        raise ValueError("per_image cannot exceed the number of backgrounds")
    order = list(range(n_backgrounds))
    random.Random(seed).shuffle(order)
    out, k = [], 0
    for _ in range(n_images):
        out.append([order[(k + j) % n_backgrounds] for j in range(per_image)])
        k += per_image
    return out


def composite(image: Image.Image, mask: Image.Image, background_path: str, key: str) -> Image.Image:
    """The leaf of ``image`` on a crop of the background, as in BackgroundReplace, seeded by ``key``."""
    rng = random.Random(key)
    bg = leaf_aug.random_background(background_path, image.size, rng)
    alpha = mask.convert("L").filter(ImageFilter.GaussianBlur(1))
    return Image.composite(image.convert("RGB"), bg, alpha)


def build(per_class: int = PER_CLASS, per_image: int = PER_IMAGE):
    """Sample, masks and the composite plan: (sample, masks, plan rows, number left out)."""
    mask_root = os.environ.get("PDD_MASK_ROOT")
    bg_root = os.environ.get("PDD_BACKGROUND_ROOT")
    if not mask_root or not bg_root:
        raise SystemExit("Set PDD_MASK_ROOT and PDD_BACKGROUND_ROOT")
    bg_paths = backgrounds.paths(bg_root, "stress")
    if not bg_paths:
        raise SystemExit("No stress backgrounds in the manifest")
    bg_rows = {os.path.basename(p): r for p, r in
               ((os.path.join(bg_root, "images", r["file"]), r) for r in backgrounds.read(bg_root))}
    records, info = data_v2.load_split_v2("test")
    sample_all = subset_per_class(records, per_class, seed=0)
    sample = [r for r in sample_all
              if os.path.isfile(os.path.join(mask_root, *leaf_masks.mask_rel(r.path).split("/")))]
    root = data_v2.data_root("plantvillage")
    images, masks = [], []
    for r in sample:
        with Image.open(data_v2.resolve_path(r, root)) as im:
            images.append(im.convert("RGB"))
        masks.append(leaf_masks.load_mask(mask_root, r.path, images[-1].size))
    plan = []
    for i, idx in enumerate(assign(len(sample), len(bg_paths), per_image)):
        for b in idx:
            name = os.path.basename(bg_paths[b])
            plan.append({"image": i, "path": sample[i].path, "label": sample[i].label, "background": name,
                         "background_path": bg_paths[b], "green_share": float(bg_rows[name]["green_share"])})
    return sample, images, masks, plan, len(sample_all) - len(sample), info


def make(images, masks, row) -> tuple[Image.Image, float]:
    im = composite(images[row["image"]], masks[row["image"]], row["background_path"],
                   key=f"{row['path']}|{row['background']}")
    return im, colour_distance(im, masks[row["image"]])


# ---------------------------------------------------------------- scoring
def summarise(per_run: list[dict]) -> dict:
    """Seed means per condition, model and group."""
    by = {}
    for r in per_run:
        by.setdefault((r["condition"], r["model"]), {}).setdefault(r["group"], []).append(r)
    out = {}
    for (cond, model), groups in sorted(by.items()):
        out.setdefault(cond, {})[model] = {
            g: {"accuracy": statistics.mean(x["accuracy"] for x in rows),
                "macro_f1": statistics.mean(x["macro_f1"] for x in rows),
                "accuracy_sd": statistics.stdev([x["accuracy"] for x in rows]) if len(rows) > 1 else 0.0,
                "seeds": len(rows), "images": rows[0]["images"]}
            for g, rows in sorted(groups.items())}
    return out


def _distances(args) -> int:
    sample, images, masks, plan, left_out, _ = build(args.per_class, args.per_image)
    os.makedirs(args.out, exist_ok=True)
    dist = []
    for row in plan:
        _, d = make(images, masks, row)
        dist.append(d)
    orig = [colour_distance(im, m) for im, m in zip(images, masks)]
    q = np.percentile(dist, [5, 25, 50, 75, 95])
    counts = {g: sum(group_of(d) == g for d in dist) for g, _, _ in GROUPS}
    result = {"images": len(sample), "left_out_no_mask": left_out, "composites": len(plan),
              "percentiles_5_25_50_75_95": [round(float(v), 2) for v in q],
              "original_background_median": round(float(np.median(orig)), 2), "group_counts": counts}
    with open(os.path.join(args.out, "stress_distances.json"), "w", encoding="utf-8", newline="\n") as h:
        json.dump(result, h, indent=1)
        h.write("\n")
    print(json.dumps(result, indent=1))
    return 0


def _score(args) -> int:
    import torch
    try:
        from src import metrics_v2, robustness, transforms_v2
        from src.utils import NUM_CLASSES
    except ImportError:  # pragma: no cover
        from . import metrics_v2, robustness, transforms_v2
        from .utils import NUM_CLASSES

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = []
    for cond in args.conditions.split(","):
        found = []
        for root in args.runs_roots:
            try:
                found = robustness.find_runs(root, cond)
                break
            except FileNotFoundError:
                continue
        if not found:
            raise SystemExit(f"No complete {cond} runs under {args.runs_roots}")
        runs += [(cond, run) for run in found]
    sample, images, masks, plan, left_out, info = build(args.per_class, args.per_image)
    eval_tf = transforms_v2.eval_transform()
    models = [(cond, run, robustness.load_model(run, device)) for cond, run in runs]
    print(f"{len(models)} models, {len(sample)} images ({left_out} without a mask left out), "
          f"{len(plan)} composites, device {device}", flush=True)

    labels_orig = np.array([r.label for r in sample])
    orig_batch = torch.stack([eval_tf(im) for im in images])
    preds = {}
    logits_store = {}
    for cond, run, model in models:
        rid = run["record"]["run_id"]
        lo = robustness.logits_for(model, orig_batch, device)
        preds[(rid, "original")] = lo.argmax(1)
        logits_store[f"{rid}|original"] = lo.astype(np.float16)
    tick = time.time()
    chunk = 500
    comp_logits = {run["record"]["run_id"]: [] for _, run, _ in models}
    for s in range(0, len(plan), chunk):
        rows = plan[s:s + chunk]
        tensors = []
        for row in rows:
            im, d = make(images, masks, row)
            row["distance"] = d
            row["group"] = group_of(d)
            tensors.append(eval_tf(im))
        batch = torch.stack(tensors)
        for _, run, model in models:
            comp_logits[run["record"]["run_id"]].append(robustness.logits_for(model, batch, device))
        print(f"{s + len(rows)}/{len(plan)} composites ({time.time() - tick:.0f}s)", flush=True)

    labels = np.array([r["label"] for r in plan])
    groups = np.array([r["group"] for r in plan])
    per_run = []
    for cond, run, _ in models:
        rid, cfg = run["record"]["run_id"], run["record"]["config"]
        lo = np.concatenate(comp_logits[rid])
        logits_store[f"{rid}|composite"] = lo.astype(np.float16)
        pred = lo.argmax(1)
        cells = [("original", labels_orig, preds[(rid, "original")]), ("all", labels, pred)]
        cells += [(g, labels[groups == g], pred[groups == g]) for g, _, _ in GROUPS if (groups == g).any()]
        for g, y, p in cells:
            per_run.append({"run_id": rid, "condition": cond, "model": cfg["model"], "seed": cfg["seed"],
                            "group": g, "images": int(len(y)), "accuracy": float((p == y).mean()),
                            "macro_f1": metrics_v2.macro_f1(y, p, range(NUM_CLASSES))})

    os.makedirs(args.out, exist_ok=True)
    class_mix = {g: np.bincount(labels[groups == g], minlength=NUM_CLASSES).tolist() for g, _, _ in GROUPS}
    result = {"sample": {"partition": "test", "per_class": args.per_class, "seed": 0, "images": len(sample),
                         "left_out_no_mask": left_out, "manifest_sha256": info.sha256},
              "per_image": args.per_image, "composites": len(plan),
              "groups": [list(g) for g in GROUPS], "class_counts_per_group": class_mix,
              "runs": [run["record"]["run_id"] for _, run, _ in models],
              "summary": summarise(per_run), "per_run": per_run}
    with open(os.path.join(args.out, "stress_backgrounds.json"), "w", encoding="utf-8", newline="\n") as h:
        json.dump(result, h, indent=1)
        h.write("\n")
    with open(os.path.join(args.out, "stress_composites.csv"), "w", encoding="utf-8", newline="\n") as h:
        w = csv.writer(h)
        w.writerow(["path", "label", "background", "green_share", "distance", "group"])
        for r in plan:
            w.writerow([r["path"], r["label"], r["background"], r["green_share"], f"{r['distance']:.2f}", r["group"]])
    np.savez_compressed(os.path.join(args.out, "stress_backgrounds_logits.npz"), **logits_store)
    for cond, models_ in result["summary"].items():
        for m, g in models_.items():
            print(f"{cond} {m:14} " + "  ".join(f"{k} {v['accuracy']:.3f}" for k, v in g.items()))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("distances", help="colour distances of the composites, no models")
    d.add_argument("--out", required=True)
    s = sub.add_parser("score", help="score every run of the given conditions")
    s.add_argument("runs_roots", nargs="+")
    s.add_argument("--conditions", default="C0,C1,C2")
    s.add_argument("--out", required=True)
    for q in (d, s):
        q.add_argument("--per-class", type=int, default=PER_CLASS)
        q.add_argument("--per-image", type=int, default=PER_IMAGE)
    args = p.parse_args(argv)
    return _distances(args) if args.command == "distances" else _score(args)


if __name__ == "__main__":
    sys.exit(main())
