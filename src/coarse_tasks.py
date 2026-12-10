"""
Coarser readings of the same predictions (supervisor's suggestion, 10 December).

The 15-way model output is collapsed, with no retraining:

- **healthy or diseased:** the predicted class is one of the three healthy
  classes (pepper, potato, tomato healthy) or one of the twelve disease
  classes;
- **crop:** pepper, potato or tomato.

Reported per model as the mean over seeds, on the PlantVillage test partition
and on both external sets (DEC-014 exclusions, supported classes only, so the
images are exactly those of the main analysis). For healthy or diseased:
accuracy, sensitivity (diseased images called diseased), specificity (healthy
images called healthy) and balanced accuracy.

These are post-hoc readings of a 15-way classifier. A model trained directly
for two classes could do differently.

    python -m src.coarse_tasks RUNS_DIR/runs --condition C0 --out results/v2/c0
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import numpy as np

try:
    from src import data_v2, metrics_v2
    from src.score_external import EXTERNAL, _align, _check_against_manifest, load_runs, supported_for
    from src.utils import CROP_CLASSES, FOLDER_METADATA
except ImportError:  # pragma: no cover
    from . import data_v2, metrics_v2
    from .score_external import EXTERNAL, _align, _check_against_manifest, load_runs, supported_for
    from .utils import CROP_CLASSES, FOLDER_METADATA

HEALTHY = sorted(m["class_label"] for m in FOLDER_METADATA.values() if m["disease"] == "healthy")
CROP_OF = np.zeros(15, dtype=int)
for meta in FOLDER_METADATA.values():
    CROP_OF[meta["class_label"]] = CROP_CLASSES[meta["crop"]]


def binary_scores(y: np.ndarray, pred: np.ndarray) -> dict:
    true_d = ~np.isin(y, HEALTHY)
    pred_d = ~np.isin(pred, HEALTHY)
    out = {"accuracy": float((true_d == pred_d).mean()), "n_healthy": int((~true_d).sum()),
           "n_diseased": int(true_d.sum())}
    out["sensitivity"] = float(pred_d[true_d].mean()) if true_d.any() else None
    out["specificity"] = float((~pred_d)[~true_d].mean()) if (~true_d).any() else None
    if out["sensitivity"] is not None and out["specificity"] is not None:
        out["balanced_accuracy"] = (out["sensitivity"] + out["specificity"]) / 2
    return out


def crop_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float((CROP_OF[y] == CROP_OF[pred]).mean())


def analyse(runs: list[dict], min_support: int = 5) -> dict:
    reference = _check_against_manifest(runs)
    sets = {}
    for dataset in EXTERNAL:
        dropped = data_v2.excluded_from_scoring(dataset)
        kept = [r for r in reference[dataset][0] if r.path not in dropped]
        classes = supported_for(dataset, [r.label for r in kept], min_support)
        sets[dataset] = [r.path for r in kept if r.label in classes]
    sets["pv_test"] = [r.path for r in reference["pv_test"][0]]
    result = {}
    for name, order in sets.items():
        result[name] = {}
        for model in sorted({r["record"]["config"]["model"] for r in runs}):
            rows = []
            for run in (r for r in runs if r["record"]["config"]["model"] == model):
                y, logits = _align(run["outputs"][name], order)
                pred = metrics_v2.predict(logits, range(15))
                rows.append({**binary_scores(y, pred), "crop_accuracy": crop_accuracy(y, pred),
                             "fifteen_way_accuracy": float((y == pred).mean())})
            summary = {}
            for key in ("accuracy", "sensitivity", "specificity", "balanced_accuracy", "crop_accuracy",
                        "fifteen_way_accuracy"):
                vals = [r[key] for r in rows if r.get(key) is not None]
                if vals:
                    summary[key] = {"mean": statistics.mean(vals),
                                    "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0}
            summary["n_healthy"], summary["n_diseased"] = rows[0]["n_healthy"], rows[0]["n_diseased"]
            result[name][model] = summary
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder")
    p.add_argument("--condition", default="C0")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    result = analyse(load_runs(args.folder, args.condition))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "coarse_tasks.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"condition": args.condition, "healthy_classes": HEALTHY, **result}, handle, indent=1)
        handle.write("\n")
    for name, models in result.items():
        for m, s in models.items():
            g = lambda k: f"{s[k]['mean']:.3f}" if k in s else "  n/a"
            print(f"{name:9} {m:16} healthy/diseased acc {g('accuracy')} sens {g('sensitivity')} "
                  f"spec {g('specificity')} bal {g('balanced_accuracy')} | crop {g('crop_accuracy')} | "
                  f"15-way {g('fifteen_way_accuracy')}  (healthy {s['n_healthy']}, diseased {s['n_diseased']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
