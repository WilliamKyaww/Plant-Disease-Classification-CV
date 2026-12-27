"""
One rung of the condition ladder against the rung below (protocol section 9;
tasks 5.16 and 6.07).

For each model and each external set (DEC-014 exclusions, minimum support 5,
full prediction space): the change in external macro-F1 and in the gap from
condition B (lower rung) to condition A (higher rung), seed-averaged, with a
paired bootstrap interval. Both conditions are scored on the same resample
(external images; PlantVillage test leaf groups, both stratified by class), and
two-sided p-values are Holm-corrected across all models and sets.

    python -m src.compare_conditions results/v2/c1/runs results/v2/c0/runs \
        --a C1 --b C0 --out results/v2/c1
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
    from src.compare_models import _interval, _macro_f1_fast, holm
    from src.score_external import EXTERNAL, _align, _check_against_manifest, load_runs, supported_for
except ImportError:  # pragma: no cover
    from . import data_v2, metrics_v2
    from .bootstrap import StratifiedGroupSampler
    from .compare_models import _interval, _macro_f1_fast, holm
    from .score_external import EXTERNAL, _align, _check_against_manifest, load_runs, supported_for


SEEDS = (41, 42, 43)


def check_seeds(runs: list[dict], models: list[str], label: str, required=SEEDS) -> None:
    """Each compared model must have exactly the required seeds, once each (C3 review, finding 12)."""
    for model in models:
        seeds = sorted(r["record"]["config"]["seed"] for r in runs if r["record"]["config"]["model"] == model)
        if seeds != sorted(required):
            raise ValueError(f"{label}, {model}: seeds {seeds}; need exactly {list(required)} once each")


def analyse(runs_a: list[dict], runs_b: list[dict], n_resamples: int = 10_000, min_support: int = 5,
            seed: int = 0, required_seeds=SEEDS) -> dict:
    reference = _check_against_manifest(runs_a + runs_b)
    pv = reference["pv_test"][0]
    pv_order = [r.path for r in pv]
    y_pv, g_pv = np.array([r.label for r in pv]), np.array([r.group for r in pv])
    models = sorted({r["record"]["config"]["model"] for r in runs_a} & {r["record"]["config"]["model"] for r in runs_b})
    check_seeds(runs_a, models, "condition A", required_seeds)
    check_seeds(runs_b, models, "condition B", required_seeds)
    rng = np.random.default_rng(seed)
    out, raw_p = {}, {}
    for dataset in EXTERNAL:
        dropped = data_v2.excluded_from_scoring(dataset)
        kept = [r for r in reference[dataset][0] if r.path not in dropped]
        classes = np.array(supported_for(dataset, [r.label for r in kept], min_support))
        kept = [r for r in kept if r.label in set(classes.tolist())]
        order = [r.path for r in kept]
        y_t = np.array([r.label for r in kept])
        keep_s = np.isin(y_pv, classes)
        y_s, g_s = y_pv[keep_s], g_pv[keep_s]

        def preds(runs, model):
            mr = [r for r in runs if r["record"]["config"]["model"] == model]
            t = np.stack([metrics_v2.predict(_align(r["outputs"][dataset], order)[1], classes) for r in mr])
            s = np.stack([metrics_v2.predict(_align(r["outputs"]["pv_test"], pv_order)[1], classes)
                          for r in mr])[:, keep_s]
            return t, s

        P = {(c, m): preds(runs, m) for c, runs in (("a", runs_a), ("b", runs_b)) for m in models}
        samp_t, samp_s = StratifiedGroupSampler(y_t, np.array(order)), StratifiedGroupSampler(y_s, g_s)

        def score(it, is_):
            res = {}
            for key, (t, s) in P.items():
                ext = np.mean([_macro_f1_fast(y_t[it], p[it], classes) for p in t])
                src = np.mean([_macro_f1_fast(y_s[is_], p[is_], classes) for p in s])
                res[key] = (ext, src - ext)
            return res

        point = score(np.arange(len(y_t)), np.arange(len(y_s)))
        boot = {k: np.empty((n_resamples, 2)) for k in P}
        for r in range(n_resamples):
            res = score(samp_t.draw(rng), samp_s.draw(rng))
            for k, v in res.items():
                boot[k][r] = v
        out[dataset] = {"classes": classes.tolist(), "n_external": int(len(y_t)), "models": {}}
        for m in models:
            d_ext = boot[("a", m)][:, 0] - boot[("b", m)][:, 0]
            d_gap = boot[("a", m)][:, 1] - boot[("b", m)][:, 1]
            p = float(min(1.0, 2 * min(np.mean(d_ext <= 0), np.mean(d_ext >= 0))))
            out[dataset]["models"][m] = {
                "external_b": point[("b", m)][0], "external_a": point[("a", m)][0],
                "external_change": point[("a", m)][0] - point[("b", m)][0], "external_change_ci": _interval(d_ext),
                "gap_b": point[("b", m)][1], "gap_a": point[("a", m)][1],
                "gap_change": point[("a", m)][1] - point[("b", m)][1], "gap_change_ci": _interval(d_gap),
                "p_raw": p}
            raw_p[f"{dataset}:{m}"] = p
    for key, p in holm(raw_p).items():
        dataset, m = key.split(":")
        out[dataset]["models"][m]["p_holm"] = p
        # No resample on the far side of zero: the true p is below what n resamples can show.
        out[dataset]["models"][m]["p_below_resolution"] = bool(out[dataset]["models"][m]["p_raw"] == 0.0)
    return {"n_resamples": n_resamples, "p_resolution": 1.0 / n_resamples if n_resamples else None,
            "seeds": list(required_seeds), "datasets": out,
            "note": "Positive external_change: the higher rung scores better on the external set. "
                    "Negative gap_change: the gap narrowed (a narrower gap can also come from a lower "
                    "PlantVillage score; both scores are given). p is for external_change, Holm across all. "
                    "p_below_resolution: no resample crossed zero; report as p < p_resolution, not 0."}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs_a")
    p.add_argument("runs_b")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    result = analyse(load_runs(args.runs_a, args.a), load_runs(args.runs_b, args.b), args.resamples)
    result.update({"a": args.a, "b": args.b})
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"compare_{args.a}_vs_{args.b}.json")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=1)
        handle.write("\n")
    for dataset, d in result["datasets"].items():
        for m, v in d["models"].items():
            ci = v["external_change_ci"]
            p_text = (f"p<{result['p_resolution']:g}" if v["p_below_resolution"]
                      else f"p={v['p_raw']:.4f} holm={v['p_holm']:.4f}")
            print(f"{dataset:9} {m:14} {args.b} {v['external_b']:.3f} -> {args.a} {v['external_a']:.3f}  "
                  f"change {v['external_change']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  gap {v['gap_change']:+.3f}  "
                  f"{p_text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
