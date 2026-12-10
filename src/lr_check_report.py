"""
Learning-rate check report (task 3.02; protocol section 6).

Reads the run records of a learning-rate check and applies the pre-declared
rule: for each model, the learning rate with the lowest PlantVillage
validation loss at the final epoch; failed runs cannot be chosen. A choice at
the edge of the tried range is flagged, because the best value may lie outside it.

    python -m src.lr_check_report RUNS_DIR/lrcheck --out results/v2/lrcheck
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys


def load_records(folder: str) -> list[dict]:
    records = []
    for path in sorted(glob.glob(os.path.join(folder, "*", "run_record.json"))):
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
        if record.get("kind") != "lrcheck":
            raise ValueError(f"{path} is not a learning-rate check run")
        records.append(record)
    if not records:
        raise FileNotFoundError(f"No run records under {folder}")
    return records


def summarise(records: list[dict]) -> list[dict]:
    rows = []
    for r in records:
        history = r.get("history", [])
        last = history[-1] if history else {}
        rows.append({
            "model": r["config"]["model"],
            "lr": r["config"]["lr"],
            "run_id": r["run_id"],
            "status": r["status"],
            "epochs_done": len(history),
            "epochs_planned": r["config"]["epochs"],
            "final_val_loss": last.get("val_loss"),
            "final_val_acc": last.get("val_acc"),
            "final_train_loss": last.get("train_loss"),
            "pv_val_macro_f1": r.get("evaluation", {}).get("pv_val", {}).get("macro_f1"),
            "train_minutes": round(r.get("train_seconds", 0) / 60, 1),
            "gpu": r["environment"].get("gpu"),
            "commit": r["code"]["commit"],
        })
    return sorted(rows, key=lambda x: (x["model"], x["lr"]))


def choose(rows: list[dict]) -> dict[str, dict]:
    """Per model: the chosen learning rate and why."""
    out = {}
    for model in sorted({r["model"] for r in rows}):
        tried = sorted(r["lr"] for r in rows if r["model"] == model)
        eligible = [r for r in rows if r["model"] == model and r["status"] == "complete"
                    and r["epochs_done"] == r["epochs_planned"] and r["final_val_loss"] is not None]
        if not eligible:
            out[model] = {"lr": None, "reason": "no completed run", "tried": tried}
            continue
        best = min(eligible, key=lambda r: r["final_val_loss"])
        out[model] = {
            "lr": best["lr"],
            "final_val_loss": best["final_val_loss"],
            "tried": tried,
            "failed": sorted(r["lr"] for r in rows if r["model"] == model and r["status"] == "failed"),
            "at_edge_of_range": best["lr"] in (tried[0], tried[-1]),
            "run_id": best["run_id"],
        }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="folder holding lrcheck-* run folders")
    p.add_argument("--out", required=True, help="folder for summary.csv and choice.json")
    args = p.parse_args(argv)
    rows = summarise(load_records(args.folder))
    choice = choose(rows)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.out, "choice.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"rule": "lowest PlantVillage validation loss at the final epoch (protocol section 6)",
                   "choice": choice}, handle, indent=2)
        handle.write("\n")
    for model, c in choice.items():
        edge = " (edge of range)" if c.get("at_edge_of_range") else ""
        print(f"{model}: lr {c['lr']}{edge}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
