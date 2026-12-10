"""
Datasets for protocol v2 (task 2.03).

Images are read through the frozen manifests only:

- PlantVillage split v2: ``manifests/plantvillage/splits/v2/{train,val,test}.csv``;
- external test sets: ``manifests/external/<dataset>/v1/images.csv``, rows with
  ``status == included``.

Each manifest file is checked against the SHA-256 recorded in its
``manifest.json`` before use, so a run can only read the frozen version.

Image locations come from the environment, so the same code runs on Kaggle,
Colab and locally:

=========================  ==================================================
Variable                   Directory that ...
=========================  ==================================================
``PDD_PLANTVILLAGE_ROOT``  holds the PlantVillage class folders (manifest paths
                           start ``Datasets/``; that prefix is replaced). Falls
                           back to ``DATASETS_DIR`` resolution in ``src.utils``.
``PDD_PLANTDOC_ROOT``      holds the PlantDoc ``train/`` and ``test/`` folders.
``PDD_FIELD_PV_ROOT``      holds the Field-PV class folders.
=========================  ==================================================

Each item is ``(image, label, index)``; ``index`` points back to the record, so
per-image outputs can be keyed by manifest path (task 2.10).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass

from PIL import Image
from torch.utils.data import Dataset

try:
    from src.utils import DATASETS_DIR, NUM_CLASSES, PROJECT_ROOT
except ImportError:  # pragma: no cover - package-relative fallback
    from .utils import DATASETS_DIR, NUM_CLASSES, PROJECT_ROOT

SPLIT_V2_DIR = os.path.join(PROJECT_ROOT, "manifests", "plantvillage", "splits", "v2")
EXTERNAL_DIR = os.path.join(PROJECT_ROOT, "manifests", "external")
PARTITIONS = ("train", "val", "test")
EXTERNAL_DATASETS = ("plantdoc", "field_pv")
ROOT_ENV = {
    "plantvillage": "PDD_PLANTVILLAGE_ROOT",
    "plantdoc": "PDD_PLANTDOC_ROOT",
    "field_pv": "PDD_FIELD_PV_ROOT",
}
_PV_PREFIX = "Datasets/"


@dataclass(frozen=True)
class Record:
    """One image as listed in a frozen manifest."""
    dataset: str      # "plantvillage", "plantdoc" or "field_pv"
    path: str         # path exactly as written in the manifest (the key for outputs)
    label: int        # PlantVillage class label, 0 to 14
    group: str        # leaf group (PlantVillage) or the path itself (external)
    also_in: str = ""  # overlap with another external test set, if any


@dataclass(frozen=True)
class ManifestInfo:
    """Which frozen file the records came from, for the run record."""
    dataset: str
    part: str         # partition ("train", "val", "test") or manifest version
    path: str         # repository-relative path of the CSV
    sha256: str
    rows: int


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified_csv(path_rel: str, expected_sha256: str) -> str:
    path = os.path.join(PROJECT_ROOT, path_rel)
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"{path_rel} does not match its manifest (sha256 {actual[:12]}..., "
            f"expected {expected_sha256[:12]}...). Frozen manifests must not change; "
            "check line endings or restore the file from Git."
        )
    return path


def _check_label(label: int, where: str) -> int:
    if not 0 <= label < NUM_CLASSES:
        raise ValueError(f"{where}: class_label {label} outside 0..{NUM_CLASSES - 1}")
    return label


def load_split_v2(partition: str) -> tuple[list[Record], ManifestInfo]:
    """Records of one PlantVillage v2 partition, after checking the frozen hash."""
    if partition not in PARTITIONS:
        raise ValueError(f"Unknown partition '{partition}'. Use one of {PARTITIONS}")
    with open(os.path.join(SPLIT_V2_DIR, "manifest.json"), encoding="utf-8") as handle:
        entry = json.load(handle)["splits"][partition]
    path = _verified_csv(entry["path"], entry["sha256"])
    with open(path, newline="", encoding="utf-8") as handle:
        records = [
            Record("plantvillage", row["image_path"],
                   _check_label(int(row["class_label"]), row["image_path"]), row["group_id"])
            for row in csv.DictReader(handle)
        ]
    if len(records) != entry["rows"]:
        raise ValueError(f"{entry['path']}: {len(records)} rows, manifest says {entry['rows']}")
    return records, ManifestInfo("plantvillage", partition, entry["path"], entry["sha256"], len(records))


def load_external(dataset: str, version: str = "v1") -> tuple[list[Record], ManifestInfo]:
    """Included records of an external test set, after checking the frozen hash.

    Overlap with another test set is kept in ``also_in``; whether to score such
    images (DEC-014) is decided at evaluation, not here.
    """
    if dataset not in EXTERNAL_DATASETS:
        raise ValueError(f"Unknown external dataset '{dataset}'. Use one of {EXTERNAL_DATASETS}")
    with open(os.path.join(EXTERNAL_DIR, dataset, version, "manifest.json"), encoding="utf-8") as handle:
        entry = json.load(handle)["images_csv"]
    path = _verified_csv(entry["path"], entry["sha256"])
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != entry["rows"]:
        raise ValueError(f"{entry['path']}: {len(rows)} rows, manifest says {entry['rows']}")
    records = [
        Record(dataset, row["image_path"],
               _check_label(int(row["class_label"]), row["image_path"]),
               row["image_path"], row["also_in"])
        for row in rows
        if row["status"] == "included"
    ]
    return records, ManifestInfo(dataset, version, entry["path"], entry["sha256"], len(records))


def shared_photographs(version: str = "v1") -> dict[str, dict[str, bool]]:
    """Photographs present in both external test sets (DEC-014).

    Returns ``{dataset: {manifest path: labels agree}}`` for PlantDoc and
    Field-PV, from the ``also_in`` column of the PlantDoc manifest (only
    included PlantDoc rows carry it).
    """
    plantdoc, _ = load_external("plantdoc", version)
    field_pv = {r.path: r for r in load_external("field_pv", version)[0]}
    out: dict[str, dict[str, bool]] = {"plantdoc": {}, "field_pv": {}}
    for record in plantdoc:
        for ref in filter(None, record.also_in.split(";")):
            dataset, path = ref.split(":", 1)
            if dataset != "field_pv" or path not in field_pv:
                raise ValueError(f"{record.path}: unexpected overlap reference '{ref}'")
            agree = field_pv[path].label == record.label
            out["plantdoc"][record.path] = agree
            out["field_pv"][path] = agree
    return out


def excluded_from_scoring(dataset: str, drop_all_shared: bool = False, version: str = "v1") -> set[str]:
    """Manifest paths not scored on an external set.

    DEC-014: a photograph whose copies in the two test sets carry different
    labels is left out of both. With ``drop_all_shared`` every shared photograph
    is left out, for the sensitivity check on how independent the sets are.
    """
    if dataset not in EXTERNAL_DATASETS:
        raise ValueError(f"Unknown external dataset '{dataset}'")
    shared = shared_photographs(version)[dataset]
    return {path for path, agree in shared.items() if drop_all_shared or not agree}


def data_root(dataset: str) -> str | None:
    """Directory holding a dataset's images, from the environment (see module doc)."""
    if dataset not in ROOT_ENV:
        raise ValueError(f"Unknown dataset '{dataset}'")
    root = os.environ.get(ROOT_ENV[dataset])
    if root:
        return root
    return DATASETS_DIR if dataset == "plantvillage" else None


def resolve_path(record: Record, root: str | None) -> str:
    """Absolute file path of a record's image under ``root``."""
    if root is None:
        raise FileNotFoundError(
            f"No image folder for {record.dataset}: set {ROOT_ENV[record.dataset]}"
        )
    rel = record.path.replace("\\", "/")
    if record.dataset == "plantvillage":
        if not rel.startswith(_PV_PREFIX):
            raise ValueError(f"PlantVillage path without '{_PV_PREFIX}' prefix: {record.path}")
        rel = rel[len(_PV_PREFIX):]
    return os.path.join(root, *rel.split("/"))


class ManifestDataset(Dataset):
    """Images of a list of records, returned as ``(image, label, index)``."""

    def __init__(self, records: list[Record], transform=None, root: str | None = None):
        datasets = {r.dataset for r in records}
        if len(datasets) > 1:
            raise ValueError(f"Records from several datasets: {sorted(datasets)}")
        self.records = list(records)
        self.transform = transform
        self.dataset = datasets.pop() if datasets else None
        self.root = root if root is not None or self.dataset is None else data_root(self.dataset)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(resolve_path(record, self.root)) as image:
            image = image.convert("RGB")
        if getattr(self.transform, "needs_mask", False):
            # Leaf-aware training transforms (C2) also need the leaf mask.
            mask_root = os.environ.get("PDD_MASK_ROOT")
            if not mask_root:
                raise FileNotFoundError("This transform needs leaf masks: set PDD_MASK_ROOT")
            from src.leaf_masks import load_mask, mask_rel
            # Only masks that passed the checks are uploaded; a missing mask means "none".
            has_mask = os.path.isfile(os.path.join(mask_root, *mask_rel(record.path).split("/")))
            mask = load_mask(mask_root, record.path, image.size) if has_mask else None
            image = self.transform(image, mask)
        elif self.transform is not None:
            image = self.transform(image)
        return image, record.label, index

    def missing_files(self) -> list[str]:
        """Manifest paths whose image file is not under the root."""
        return [r.path for r in self.records if not os.path.isfile(resolve_path(r, self.root))]
