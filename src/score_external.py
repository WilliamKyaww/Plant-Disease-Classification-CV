"""
Score completed runs on the external test sets from their saved logits
(tasks 3.08 to 3.10; protocol sections 4 and 9).

For each external set S (PlantDoc, Field-PV):

- images left out under DEC-014 are dropped (``--variant dec014``, the primary
  analysis), or every photograph shared by the two sets is dropped
  (``--variant no_shared``, the sensitivity check);
- the supported classes K(S) are the mapped classes with at least
  ``--min-support`` scored images (5, accepted 2026-12-09);
- the external score, the matched PlantVillage test score on the same K(S) and
  the gap (source minus target) are computed per run, in the full (primary) and
  restricted prediction spaces;
- per model: mean and sample standard deviation over seeds, and for the primary
  analysis a percentile bootstrap interval of the seed-averaged scores and of
  the gap. PlantVillage resamples leaf groups and external sets resample
  images, both stratified by class, and independently of each other.

    python -m src.score_external RUNS_DIR/runs --condition C0 --out results/v2/c0
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

import numpy as np

try:
    from src import class_map, data_v2, metrics_v2
    from src.bootstrap import StratifiedGroupSampler
    from src.utils import CLASS_NAMES
except ImportError:  # pragma: no cover - package-relative fallback
    from . import class_map, data_v2, metrics_v2
    from .bootstrap import StratifiedGroupSampler
    from .utils import CLASS_NAMES

EXTERNAL = ("plantdoc", "field_pv")
VARIANTS = ("dec014", "no_shared")


def load_runs(folder: str, condition: str) -> list[dict]:
    """Completed experiment runs of one condition, with their outputs loaded."""
    runs = []
    for path in sorted(glob.glob(os.path.join(folder, "*", "run_record.json"))):
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
        if record.get("kind") != "experiment" or record["config"]["condition"] != condition:
            continue
        if record.get("status") != "complete":
            raise ValueError(f"{record['run_id']} is not complete ({record.get('status')})")
        outputs = {}
        for name in ("pv_test", *EXTERNAL):
            npz = os.path.join(os.path.dirname(path), "outputs", f"{name}.npz")
            _check_output_file(record, name, npz)
            with np.load(npz) as z:
                outputs[name] = {"logits": z["logits"].astype(np.float64), "labels": z["labels"].astype(int),
                                 "paths": [str(p) for p in z["paths"]], "manifest_sha256": str(z["manifest_sha256"])}
        runs.append({"record": record, "outputs": outputs})
    if not runs:
        raise FileNotFoundError(f"No complete {condition} runs under {folder}")
    return runs


def _check_output_file(record: dict, name: str, npz: str) -> None:
    """The archive must be the one the run record lists (hash) and carry the run's own identifier.

    The manifest check alone would accept another seed's predictions copied
    into the wrong folder (C3 review, finding 3).
    """
    entry = (record.get("evaluation") or {}).get(name) or {}
    if not entry.get("outputs_sha256") or data_v2.sha256_file(npz) != entry["outputs_sha256"]:
        raise ValueError(f"{record['run_id']}/{name}: outputs file does not match the hash in its run record")
    with np.load(npz) as z:
        run_id = str(z["run_id"]) if "run_id" in z.files else None
    if run_id != record["run_id"]:
        raise ValueError(f"{record['run_id']}/{name}: outputs belong to run {run_id}")


def _check_against_manifest(runs: list[dict]) -> dict:
    """Each run's outputs must cover exactly the frozen manifest, in its labels."""
    reference = {}
    test_records, test_info = data_v2.load_split_v2("test")
    reference["pv_test"] = (test_records, test_info)
    for name in EXTERNAL:
        reference[name] = data_v2.load_external(name)
    for run in runs:
        for name, (records, info) in reference.items():
            out = run["outputs"][name]
            if out["manifest_sha256"] != info.sha256:
                raise ValueError(f"{run['record']['run_id']}/{name}: outputs come from another manifest")
            expected = {r.path: r.label for r in records}
            got = dict(zip(out["paths"], out["labels"].tolist()))
            if got != expected:
                raise ValueError(f"{run['record']['run_id']}/{name}: outputs do not match the manifest")
    return reference


def _align(out: dict, order: list[str]) -> tuple[np.ndarray, np.ndarray]:
    index = {p: i for i, p in enumerate(out["paths"])}
    idx = np.array([index[p] for p in order])
    return out["labels"][idx], out["logits"][idx]


def supported_for(dataset: str, labels: list[int], min_support: int) -> list[int]:
    mapped = sorted({row["class_label"] for row in class_map.mapping_for(dataset).values()})
    return metrics_v2.supported_classes(labels, mapped, min_support)


def _seed_mean_f1(y: np.ndarray, preds: np.ndarray, classes: list[int]) -> float:
    return float(np.mean([metrics_v2.macro_f1(y, p, classes) for p in preds]))


def _bootstrap_arrays(y, preds, groups, classes, n, rng) -> np.ndarray:
    sampler = StratifiedGroupSampler(y, groups)
    stats = np.empty(n)
    for r in range(n):
        idx = sampler.draw(rng)
        stats[r] = _seed_mean_f1(y[idx], preds[:, idx], classes)
    return stats


def _interval(values: np.ndarray, level: float = 0.95) -> list[float]:
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return [float(low), float(high)]


def _mean_sd(values: list[float]) -> tuple[float, float]:
    return float(statistics.mean(values)), float(statistics.stdev(values)) if len(values) > 1 else 0.0


def score(runs: list[dict], min_support: int, n_resamples: int, seed: int = 0) -> dict:
    reference = _check_against_manifest(runs)
    pv_records = reference["pv_test"][0]
    pv_order = [r.path for r in pv_records]
    pv_groups = np.array([r.group for r in pv_records])
    rng = np.random.default_rng(seed)

    per_run, summary = [], []
    by_model = defaultdict(list)
    for run in runs:
        by_model[run["record"]["config"]["model"]].append(run)

    for variant in VARIANTS:
        for dataset in EXTERNAL:
            records = reference[dataset][0]
            dropped = data_v2.excluded_from_scoring(dataset, drop_all_shared=(variant == "no_shared"))
            kept = [r for r in records if r.path not in dropped]
            order = [r.path for r in kept]
            classes = supported_for(dataset, [r.label for r in kept], min_support)
            for space in metrics_v2.SPACES:
                for model, model_runs in sorted(by_model.items()):
                    rows = []
                    for run in model_runs:
                        y_t, logit_t = _align(run["outputs"][dataset], order)
                        y_s, logit_s = _align(run["outputs"]["pv_test"], pv_order)
                        target = metrics_v2.evaluate(y_t, logit_t, classes, space)
                        source = metrics_v2.evaluate(y_s, logit_s, classes, space)
                        row = {
                            "variant": variant, "dataset": dataset, "space": space, "model": model,
                            "seed": run["record"]["config"]["seed"], "run_id": run["record"]["run_id"],
                            "classes": classes, "n_target": target["n_scored"], "n_source": source["n_scored"],
                            "target_macro_f1": target["macro_f1"], "target_accuracy": target["accuracy"],
                            "source_macro_f1": source["macro_f1"], "source_accuracy": source["accuracy"],
                            "gap_macro_f1": source["macro_f1"] - target["macro_f1"],
                            "gap_accuracy": source["accuracy"] - target["accuracy"],
                            "target_outside_supported": target["predictions_outside_supported"],
                            "target_per_class": target["per_class"],
                            "target_confusion": target["confusion_matrix"],
                        }
                        rows.append(row)
                    per_run.extend(rows)
                    entry = {"variant": variant, "dataset": dataset, "space": space, "model": model,
                             "seeds": [r["seed"] for r in rows], "classes": classes,
                             "n_target": rows[0]["n_target"], "n_source": rows[0]["n_source"]}
                    for key in ("target_macro_f1", "target_accuracy", "source_macro_f1",
                                "source_accuracy", "gap_macro_f1", "gap_accuracy"):
                        entry[key + "_mean"], entry[key + "_sd"] = _mean_sd([r[key] for r in rows])
                    if variant == "dec014" and space == "full" and n_resamples:
                        preds_t = np.stack([metrics_v2.predict(_align(r["outputs"][dataset], order)[1], classes, space)
                                            for r in model_runs])
                        preds_s = np.stack([metrics_v2.predict(_align(r["outputs"]["pv_test"], pv_order)[1], classes, space)
                                            for r in model_runs])
                        y_t = np.array([r.label for r in kept])
                        y_s = np.array([r.label for r in pv_records])
                        keep_s = np.isin(y_s, classes)
                        stats_t = _bootstrap_arrays(y_t, preds_t, np.array(order), classes, n_resamples, rng)
                        stats_s = _bootstrap_arrays(y_s[keep_s], preds_s[:, keep_s], pv_groups[keep_s],
                                                    classes, n_resamples, rng)
                        entry["target_macro_f1_ci"] = _interval(stats_t)
                        entry["source_macro_f1_ci"] = _interval(stats_s)
                        entry["gap_macro_f1_ci"] = _interval(stats_s - stats_t)
                        entry["n_resamples"] = n_resamples
                    summary.append(entry)
    return {"per_run": per_run, "summary": summary}


def per_class_table(result: dict) -> list[dict]:
    """Mean per-class F1, precision and recall over seeds (primary analysis)."""
    acc = defaultdict(list)
    for row in result["per_run"]:
        if row["variant"] != "dec014" or row["space"] != "full":
            continue
        for c in row["target_per_class"]:
            acc[(row["dataset"], row["model"], c["class_label"])].append(c)
    out = []
    for (dataset, model, label), items in sorted(acc.items()):
        out.append({"dataset": dataset, "model": model, "class_label": label, "class": CLASS_NAMES[label],
                    "support": items[0]["support"],
                    "precision": statistics.mean(i["precision"] for i in items),
                    "recall": statistics.mean(i["recall"] for i in items),
                    "f1": statistics.mean(i["f1"] for i in items)})
    return out


def write_outputs(result: dict, out_dir: str, meta: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "scores.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump({**meta, **result}, handle, indent=1)
        handle.write("\n")
    with open(os.path.join(out_dir, "gap_table.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        keys = sorted({k for e in result["summary"] for k in e if k not in ("classes", "seeds")},
                      key=lambda k: (k not in ("variant", "dataset", "space", "model"), k))
        writer.writerow(keys)
        for e in result["summary"]:
            writer.writerow([json.dumps(e[k]) if isinstance(e.get(k), list) else e.get(k, "") for k in keys])
    rows = per_class_table(result)
    with open(os.path.join(out_dir, "per_class.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="folder holding the experiment run folders (…/runs)")
    p.add_argument("--condition", default="C0")
    p.add_argument("--min-support", type=int, default=5)
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    runs = load_runs(args.folder, args.condition)
    result = score(runs, args.min_support, args.resamples)
    meta = {"condition": args.condition, "min_support": args.min_support, "rules": {
        "exclusions": "DEC-014 (primary); all 23 shared photographs (no_shared)",
        "prediction_spaces": "full (primary), restricted (sensitivity)",
        "bootstrap": "percentile, independent resamples; PlantVillage by leaf group, external by image; "
                     "stratified by class; seed-averaged macro-F1"},
        "runs": [r["record"]["run_id"] for r in runs]}
    write_outputs(result, args.out, meta)
    for e in result["summary"]:
        if e["variant"] == "dec014" and e["space"] == "full":
            ci = e.get("gap_macro_f1_ci")
            print(f"{e['dataset']:9} {e['model']:16} PV {e['source_macro_f1_mean']:.3f}  ext "
                  f"{e['target_macro_f1_mean']:.3f} ± {e['target_macro_f1_sd']:.3f}  gap {e['gap_macro_f1_mean']:.3f}"
                  + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
