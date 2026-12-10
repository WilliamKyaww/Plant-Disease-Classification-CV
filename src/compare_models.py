"""
Paired bootstrap statistics for one condition (task 3.09; protocol section 9).

For each external set S, with the DEC-014 exclusions, the minimum class support
and the full prediction space:

- every model's seed-averaged macro-F1 on S, on the matched PlantVillage test
  classes, and the gap, each with a 95% percentile interval;
- the pre-declared comparisons, all on the gap (a smaller gap is better):
  transformer pair (ViT-Small, Swin-Tiny) against CNN pair (ResNet50,
  ConvNeXt-Tiny), and each size-matched pair (ViT-Small against ResNet50,
  Swin-Tiny against ConvNeXt-Tiny);
- two-sided bootstrap p-values with Holm correction across all comparisons.

Every model is scored on the same resample (paired). PlantVillage test
resamples leaf groups and external sets resample images, both stratified by
class.

    python -m src.compare_models RUNS_DIR/runs --condition C0 --out results/v2/c0
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

try:
    from src import data_v2, metrics_v2
    from src.bootstrap import StratifiedGroupSampler
    from src.score_external import EXTERNAL, _align, _check_against_manifest, load_runs, supported_for
except ImportError:  # pragma: no cover
    from . import data_v2, metrics_v2
    from .bootstrap import StratifiedGroupSampler
    from .score_external import EXTERNAL, _align, _check_against_manifest, load_runs, supported_for

COMPARISONS = {
    "transformers_vs_cnns": (("vit_small", "swin_tiny"), ("resnet50", "convnext_tiny")),
    "vit_small_vs_resnet50": (("vit_small",), ("resnet50",)),
    "swin_tiny_vs_convnext_tiny": (("swin_tiny",), ("convnext_tiny",)),
}


def _macro_f1_fast(y: np.ndarray, p: np.ndarray, classes: np.ndarray, n: int = 15) -> float:
    """Same as metrics_v2.macro_f1: images whose true class is unsupported are not scored."""
    keep = np.isin(y, classes)
    y, p = y[keep], p[keep]
    cm = np.bincount(y * n + p, minlength=n * n).reshape(n, n)
    tp = cm[classes, classes].astype(float)
    support = cm[classes, :].sum(1)
    predicted = cm[:, classes].sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(predicted > 0, tp / predicted, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return float(f1.mean())


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (monotone, capped at 1)."""
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[key]))
        out[key] = running
    return out


def _interval(v: np.ndarray) -> list[float]:
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [float(lo), float(hi)]


def analyse(runs: list[dict], min_support: int = 5, n_resamples: int = 10_000, seed: int = 0) -> dict:
    reference = _check_against_manifest(runs)
    pv_records = reference["pv_test"][0]
    pv_order = [r.path for r in pv_records]
    y_pv_all = np.array([r.label for r in pv_records])
    g_pv_all = np.array([r.group for r in pv_records])
    models = sorted({r["record"]["config"]["model"] for r in runs})
    rng = np.random.default_rng(seed)
    out = {"n_resamples": n_resamples, "min_support": min_support, "datasets": {}}
    raw_p = {}
    for dataset in EXTERNAL:
        records = reference[dataset][0]
        dropped = data_v2.excluded_from_scoring(dataset)
        kept = [r for r in records if r.path not in dropped]
        order = [r.path for r in kept]
        classes = np.array(supported_for(dataset, [r.label for r in kept], min_support))
        # Only images of supported classes are scored, so resample only those.
        kept = [r for r in kept if r.label in set(classes.tolist())]
        order = [r.path for r in kept]
        y_t = np.array([r.label for r in kept])
        keep_s = np.isin(y_pv_all, classes)
        y_s, g_s = y_pv_all[keep_s], g_pv_all[keep_s]
        preds_t, preds_s = {}, {}
        for m in models:
            mr = [r for r in runs if r["record"]["config"]["model"] == m]
            preds_t[m] = np.stack([metrics_v2.predict(_align(r["outputs"][dataset], order)[1], classes)
                                   for r in mr])
            preds_s[m] = np.stack([metrics_v2.predict(_align(r["outputs"]["pv_test"], pv_order)[1], classes)
                                   for r in mr])[:, keep_s]
        samp_t = StratifiedGroupSampler(y_t, np.array(order))
        samp_s = StratifiedGroupSampler(y_s, g_s)

        def scores(it, is_):
            tgt = {m: np.mean([_macro_f1_fast(y_t[it], p[it], classes) for p in preds_t[m]]) for m in models}
            src = {m: np.mean([_macro_f1_fast(y_s[is_], p[is_], classes) for p in preds_s[m]]) for m in models}
            return tgt, src

        point_t, point_s = scores(np.arange(len(y_t)), np.arange(len(y_s)))
        boot = {m: np.empty((n_resamples, 2)) for m in models}
        for r in range(n_resamples):
            tgt, src = scores(samp_t.draw(rng), samp_s.draw(rng))
            for m in models:
                boot[m][r] = (tgt[m], src[m])

        per_model = {}
        for m in models:
            gap_b = boot[m][:, 1] - boot[m][:, 0]
            per_model[m] = {"external_macro_f1": point_t[m], "external_ci": _interval(boot[m][:, 0]),
                            "pv_macro_f1": point_s[m], "pv_ci": _interval(boot[m][:, 1]),
                            "gap": point_s[m] - point_t[m], "gap_ci": _interval(gap_b)}
        comps = {}
        for name, (a, b) in COMPARISONS.items():
            gap = lambda ms, src=None: np.mean([boot[m][:, 1] - boot[m][:, 0] for m in ms], axis=0)
            diff_b = gap(a) - gap(b)
            point = np.mean([per_model[m]["gap"] for m in a]) - np.mean([per_model[m]["gap"] for m in b])
            p = float(min(1.0, 2 * min(np.mean(diff_b <= 0), np.mean(diff_b >= 0))))
            comps[name] = {"a": list(a), "b": list(b), "gap_a_minus_gap_b": float(point),
                           "ci": _interval(diff_b), "p_raw": p}
            raw_p[f"{dataset}:{name}"] = p
        out["datasets"][dataset] = {"classes": classes.tolist(), "n_external": int(len(y_t)),
                                    "n_pv": int(len(y_s)), "models": per_model, "comparisons": comps}
    adjusted = holm(raw_p)
    for key, p in adjusted.items():
        dataset, name = key.split(":")
        out["datasets"][dataset]["comparisons"][name]["p_holm"] = p
    out["note"] = ("Negative gap_a_minus_gap_b means group a loses less than group b. "
                   "p from the bootstrap distribution of the difference; Holm across "
                   f"{len(raw_p)} comparisons.")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder")
    p.add_argument("--condition", default="C0")
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    result = analyse(load_runs(args.folder, args.condition), n_resamples=args.resamples)
    result["condition"] = args.condition
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "statistics.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=1)
        handle.write("\n")
    for dataset, d in result["datasets"].items():
        for m, v in d["models"].items():
            print(f"{dataset:9} {m:16} gap {v['gap']:.3f} [{v['gap_ci'][0]:.3f}, {v['gap_ci'][1]:.3f}]")
        for name, c in d["comparisons"].items():
            print(f"{dataset:9} {name:28} diff {c['gap_a_minus_gap_b']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]"
                  f" p={c['p_raw']:.4f} holm={c['p_holm']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
