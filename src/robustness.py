"""
Robustness to simulated real-world conditions (DEC-015 tier A; tasks 6.15,
6.17) and inference speed.

- Images: a fixed sample of the PlantVillage v2 test partition, ``--per-class``
  images per class drawn with seed 0 (default 40, so 600 images). Chosen by
  rule, before any model was scored.
- Settings: the clean images plus every corruption in ``src.corruptions`` at
  severities 1 to 5 (61 settings). Each corrupted image is made once and every
  model is scored on the same pixels.
- Models: every complete experiment run of one condition under ``runs_root``;
  each checkpoint is checked against the SHA-256 in its run record.
- Output: per run and setting, macro-F1 and accuracy over the 15 classes;
  per model, means over seeds; the mean over all corruptions (one robustness
  number per model) and per group; per-image logits.
- Speed: milliseconds per image at batch size 1 and images per second at batch
  size 64, on the evaluation GPU, after a warm-up.

    python -m src.robustness RUNS_DIR/runs --condition C0 --out OUT_DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
from PIL import Image

try:
    from src import corruptions, data_v2, metrics_v2, models_v2, transforms_v2
    from src.train_v2 import subset_per_class
    from src.utils import NUM_CLASSES
except ImportError:  # pragma: no cover
    from . import corruptions, data_v2, metrics_v2, models_v2, transforms_v2
    from .train_v2 import subset_per_class
    from .utils import NUM_CLASSES

CORE = models_v2.CORE_MODELS


def find_runs(runs_root: str, condition: str, models=CORE) -> list[dict]:
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_root, "*", "run_record.json"))):
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
        cfg = record["config"]
        if record.get("kind") != "experiment" or cfg["condition"] != condition or cfg["model"] not in models:
            continue
        if record.get("status") != "complete":
            raise ValueError(f"{record['run_id']} is not complete")
        ckpt = os.path.join(os.path.dirname(path), record["checkpoint"]["path"])
        if data_v2.sha256_file(ckpt) != record["checkpoint"]["sha256"]:
            raise ValueError(f"{record['run_id']}: checkpoint does not match its run record")
        runs.append({"record": record, "checkpoint": ckpt})
    if not runs:
        raise FileNotFoundError(f"No complete {condition} runs under {runs_root}")
    return runs


def settings() -> list[tuple[str, int]]:
    return [("clean", 0)] + [(n, s) for n in corruptions.NAMES for s in corruptions.SEVERITIES]


def load_model(run: dict, device) -> torch.nn.Module:
    model = models_v2.build_model(run["record"]["config"]["model"], NUM_CLASSES, pretrained=False)
    state = torch.load(run["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.no_grad()
def logits_for(model, batch: torch.Tensor, device, chunk: int = 100) -> np.ndarray:
    out = []
    for i in range(0, len(batch), chunk):
        x = batch[i:i + chunk].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(x).float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def speed(model, device, image: torch.Tensor, repeats: int = 50) -> dict:
    def timed(x, n):
        for _ in range(5):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tick = time.perf_counter()
        for _ in range(n):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - tick
    one = image.unsqueeze(0).to(device)
    many = image.unsqueeze(0).repeat(64, 1, 1, 1).to(device)
    return {"ms_per_image_batch1": 1000 * timed(one, repeats) / repeats,
            "images_per_second_batch64": 64 * 10 / timed(many, 10)}


def summarise(per_run: list[dict]) -> dict:
    """Seed means per model and setting, the clean score and robustness numbers."""
    by = {}
    for row in per_run:
        by.setdefault(row["model"], {}).setdefault((row["corruption"], row["severity"]), []).append(row)
    out = {}
    for model, cells in sorted(by.items()):
        table = {f"{c}:{s}": {"macro_f1": statistics.mean(r["macro_f1"] for r in rows),
                              "accuracy": statistics.mean(r["accuracy"] for r in rows),
                              "macro_f1_sd": statistics.stdev([r["macro_f1"] for r in rows]) if len(rows) > 1 else 0.0}
                 for (c, s), rows in cells.items()}
        clean = table["clean:0"]["macro_f1"]
        corrupted = {k: v["macro_f1"] for k, v in table.items() if k != "clean:0"}
        per_corruption = {n: statistics.mean(corrupted[f"{n}:{s}"] for s in corruptions.SEVERITIES)
                          for n in corruptions.NAMES}
        out[model] = {
            "settings": table,
            "clean_macro_f1": clean,
            "mean_corrupted_macro_f1": statistics.mean(corrupted.values()),
            "relative_drop": 1 - statistics.mean(corrupted.values()) / clean,
            "per_corruption": per_corruption,
            "per_group": {g: statistics.mean(per_corruption[n] for n in names)
                          for g, names in corruptions.GROUPS.items()},
        }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs_root")
    p.add_argument("--condition", default="C0")
    p.add_argument("--per-class", type=int, default=40)
    p.add_argument("--out", required=True)
    p.add_argument("--no-speed", action="store_true")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = find_runs(args.runs_root, args.condition)
    records, info = data_v2.load_split_v2("test")
    sample = subset_per_class(records, args.per_class, seed=0)
    root = data_v2.data_root("plantvillage")
    images = []
    for r in sample:
        with Image.open(data_v2.resolve_path(r, root)) as im:
            images.append(im.convert("RGB"))
    labels = np.array([r.label for r in sample])
    eval_tf = transforms_v2.eval_transform()
    models = [(run, load_model(run, device)) for run in runs]
    print(f"{len(models)} models, {len(sample)} images, {len(settings())} settings, device {device}", flush=True)

    per_run, logits_store = [], {}
    tick = time.time()
    for name, severity in settings():
        if name == "clean":
            batch = torch.stack([eval_tf(im) for im in images])
        else:
            batch = torch.stack([eval_tf(corruptions.corrupt(im, name, severity, key=r.path))
                                 for im, r in zip(images, sample)])
        for run, model in models:
            logits = logits_for(model, batch, device)
            pred = logits.argmax(1)
            cfg = run["record"]["config"]
            per_run.append({"run_id": run["record"]["run_id"], "model": cfg["model"], "seed": cfg["seed"],
                            "corruption": name, "severity": severity,
                            "macro_f1": metrics_v2.macro_f1(labels, pred, range(NUM_CLASSES)),
                            "accuracy": float((pred == labels).mean())})
            logits_store[f"{run['record']['run_id']}|{name}|{severity}"] = logits.astype(np.float16)
        print(f"{name}:{severity} done ({time.time() - tick:.0f}s)", flush=True)

    speeds = {}
    if not args.no_speed:
        for run, model in models:
            m = run["record"]["config"]["model"]
            if m not in speeds:
                speeds[m] = {**speed(model, device, batch[0]),
                             "parameters": sum(t.numel() for t in model.parameters()),
                             "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}

    os.makedirs(args.out, exist_ok=True)
    summary = summarise(per_run)
    result = {"condition": args.condition, "sample": {"partition": "test", "per_class": args.per_class,
                                                       "seed": 0, "images": len(sample),
                                                       "manifest_sha256": info.sha256},
              "corruptions": {n: list(v) for n, v in corruptions.PARAMS.items()},
              "runs": [r["record"]["run_id"] for r, _ in models],
              "summary": summary, "speed": speeds, "per_run": per_run}
    with open(os.path.join(args.out, f"robustness_{args.condition}.json"), "w", encoding="utf-8", newline="\n") as h:
        json.dump(result, h, indent=1)
        h.write("\n")
    np.savez_compressed(os.path.join(args.out, f"robustness_{args.condition}_logits.npz"),
                        paths=np.array([r.path for r in sample]), labels=labels, **logits_store)
    for model, s in summary.items():
        sp = speeds.get(model, {})
        print(f"{model:16} clean {s['clean_macro_f1']:.3f}  corrupted {s['mean_corrupted_macro_f1']:.3f}  "
              f"drop {s['relative_drop']:.1%}  " + "  ".join(f"{g} {v:.3f}" for g, v in s["per_group"].items())
              + (f"  | {sp['ms_per_image_batch1']:.1f} ms/img" if sp else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
