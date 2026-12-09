"""
Class map between external evaluation datasets and the 15 PlantVillage classes.

The map lives in ``manifests/external/class_map.csv``. Each row links one external
class (a folder name in the external release) to one PlantVillage class label, with
a match type:

- ``exact``: the external class was built for, or is named after, the same crop and
  condition;
- ``conditional``: a plausible match with a caveat stated in ``note``;
- ``none``: the dataset has no class for this PlantVillage label
  (``external_class`` is empty).

Every dataset lists all 15 labels, so an unsupported class is explicit, never
silently missing. The number of images per class comes from the verified file
listing of the pinned release (``listed_images``).
"""

from __future__ import annotations

import csv
import os

try:
    from src.utils import CLASS_NAMES, NUM_CLASSES, PROJECT_ROOT
except ImportError:  # pragma: no cover - package-relative fallback
    from .utils import CLASS_NAMES, NUM_CLASSES, PROJECT_ROOT

CLASS_MAP_PATH = os.path.join(PROJECT_ROOT, "manifests", "external", "class_map.csv")
COLUMNS = ["dataset", "external_class", "class_label", "clean_name", "match", "listed_images", "note"]
MATCH_TYPES = ("exact", "conditional", "none")
MAPPED_MATCH_TYPES = ("exact", "conditional")


def load_class_map(path: str = CLASS_MAP_PATH) -> list[dict]:
    """Read the class map; ``class_label`` and ``listed_images`` become ints."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: expected columns {COLUMNS}, found {reader.fieldnames}")
        rows = []
        for row in reader:
            row = dict(row)
            row["class_label"] = int(row["class_label"])
            row["listed_images"] = int(row["listed_images"])
            rows.append(row)
    return rows


def validate(rows: list[dict]) -> list[str]:
    """Return a list of problems; an empty list means the map is consistent."""
    problems = []
    by_dataset: dict[str, list[dict]] = {}
    for row in rows:
        by_dataset.setdefault(row["dataset"], []).append(row)
        where = f"{row['dataset']}/{row['external_class'] or '<none>'}"
        label = row["class_label"]
        if not 0 <= label < NUM_CLASSES:
            problems.append(f"{where}: class_label {label} out of range")
            continue
        if row["clean_name"] != CLASS_NAMES[label]:
            problems.append(f"{where}: clean_name '{row['clean_name']}' is not '{CLASS_NAMES[label]}'")
        if row["match"] not in MATCH_TYPES:
            problems.append(f"{where}: unknown match type '{row['match']}'")
        if row["match"] == "none":
            if row["external_class"] or row["listed_images"]:
                problems.append(f"{where}: a 'none' row must have no external class and no images")
        elif not row["external_class"]:
            problems.append(f"{where}: a mapped row needs an external class")
        if row["match"] == "conditional" and not row["note"]:
            problems.append(f"{where}: a conditional match needs a note")

    for dataset, dataset_rows in by_dataset.items():
        names = [r["external_class"] for r in dataset_rows if r["external_class"]]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            problems.append(f"{dataset}: external classes listed twice: {duplicates}")
        for label in range(NUM_CLASSES):
            label_rows = [r for r in dataset_rows if r["class_label"] == label]
            if not label_rows:
                problems.append(f"{dataset}: class {label} ({CLASS_NAMES[label]}) is missing")
            elif any(r["match"] == "none" for r in label_rows) and len(label_rows) > 1:
                problems.append(f"{dataset}: class {label} is both mapped and 'none'")
    return problems


def mapping_for(dataset: str, rows: list[dict] | None = None) -> dict[str, dict]:
    """Return ``{external_class: row}`` for the mapped classes of one dataset."""
    rows = load_class_map() if rows is None else rows
    problems = validate(rows)
    if problems:
        raise ValueError("Class map is inconsistent: " + "; ".join(problems))
    mapping = {
        row["external_class"]: row
        for row in rows
        if row["dataset"] == dataset and row["match"] in MAPPED_MATCH_TYPES
    }
    if not mapping:
        raise KeyError(f"Dataset '{dataset}' has no mapped classes in the class map")
    return mapping
