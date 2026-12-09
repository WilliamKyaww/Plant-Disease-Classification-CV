"""
Stage the image datasets for the training platform and verify them there
(tasks 1.13 and 2.04).

``stage`` builds one upload folder per dataset, containing only images listed in
the frozen manifests, each checked against its recorded SHA-256:

- ``plantvillage``: the 20,638 images of ``manifests/plantvillage/image_index.csv``,
  copied from the local ``Datasets/`` folder, laid out as ``<class folder>/<file>``
  (the layout ``PDD_PLANTVILLAGE_ROOT`` expects);
- ``plantdoc``, ``field_pv``: the included images of each external manifest,
  downloaded from the pinned GitHub commit recorded in the manifest, laid out
  as the manifest's ``image_path``.

Each folder gets a ``dataset-metadata.json`` for ``kaggle datasets create`` and a
``PROVENANCE.json``. The datasets are uploaded as **private** datasets: PlantDoc
and FPDR carry no licence file, so they must not be republished.

``verify`` checks a folder of images on the platform against the same hashes
and exits non-zero on any missing or changed file.

    python -m src.platform_data stage --dataset plantvillage --out STAGING_DIR
    python -m src.platform_data verify --dataset plantvillage --root /kaggle/input/...
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

try:
    from src.data_v2 import EXTERNAL_DIR, PROJECT_ROOT, sha256_file
    from src.external_manifest import http_get
except ImportError:  # pragma: no cover - package-relative fallback
    from .data_v2 import EXTERNAL_DIR, PROJECT_ROOT, sha256_file
    from .external_manifest import http_get

DATASETS = ("plantvillage", "plantdoc", "field_pv")
IMAGE_INDEX = os.path.join(PROJECT_ROOT, "manifests", "plantvillage", "image_index.csv")
KAGGLE_OWNER = "williamkyaww"
KAGGLE_SLUG = {
    "plantvillage": "pdd-plantvillage-15class",
    "plantdoc": "pdd-plantdoc-eval-v1",
    "field_pv": "pdd-field-pv-eval-v1",
}
_META = {
    "plantvillage": {
        "title": "PDD PlantVillage 15-class (dissertation)",
        "licence": "CC-BY-SA-3.0",
        "description": "The 20,638 PlantVillage colour images of the 15 pepper, potato and tomato "
                       "classes used in a dissertation, byte-identical to the project's image index. "
                       "Source: spMohanty/PlantVillage-Dataset (CC BY-SA 3.0), via the Kaggle "
                       "dataset emmarex/plantdisease. Private working copy for training.",
    },
    "plantdoc": {
        "title": "PDD PlantDoc evaluation images v1",
        "licence": "unknown",
        "description": "Included images of the frozen PlantDoc manifest v1, from "
                       "pratikkayal/PlantDoc-Dataset at a pinned commit. The source repository has "
                       "no licence file: private copy for evaluation only, not for redistribution.",
    },
    "field_pv": {
        "title": "PDD Field-PV evaluation images v1",
        "licence": "unknown",
        "description": "The Field-PV images of the frozen manifest v1, from PatrickGui/FPDR "
                       "(data/Field-PlantVillage) at a pinned commit. The source repository has no "
                       "licence file: private copy for evaluation only, not for redistribution.",
    },
}


def expected_hashes(dataset: str) -> tuple[dict[str, str], dict]:
    """``{relative path on the platform: sha256}`` and facts about the source manifest."""
    if dataset == "plantvillage":
        with open(IMAGE_INDEX, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        prefix = "Datasets/"
        hashes = {r["image_path"][len(prefix):]: r["sha256"] for r in rows}
        info = {"manifest": "manifests/plantvillage/image_index.csv",
                "manifest_sha256": sha256_file(IMAGE_INDEX), "source": {"kind": "local", "folder": "Datasets/"}}
        return hashes, info
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Use one of {DATASETS}")
    folder = os.path.join(EXTERNAL_DIR, dataset, "v1")
    with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    images_csv = os.path.join(folder, "images.csv")
    with open(images_csv, newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["status"] == "included"]
    hashes = {r["image_path"]: r["sha256"] for r in rows}
    info = {"manifest": f"manifests/external/{dataset}/v1/images.csv",
            "manifest_sha256": sha256_file(images_csv), "source": manifest["source"]}
    return hashes, info


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _target(out_dir: str, rel: str) -> str:
    return os.path.join(out_dir, *rel.split("/"))


def stage(dataset: str, out_root: str, workers: int = 8, log=print) -> str:
    """Build the upload folder for one dataset; return its path."""
    hashes, info = expected_hashes(dataset)
    out_dir = os.path.join(out_root, dataset)
    os.makedirs(out_dir, exist_ok=True)

    if dataset == "plantvillage":
        src_root = os.path.join(PROJECT_ROOT, "Datasets")

        def fetch(rel: str) -> bytes:
            with open(_target(src_root, rel), "rb") as handle:
                return handle.read()
    else:
        source = info["source"]
        repo = source["repository"].removeprefix("https://github.com/")
        prefix = source.get("prefix", "").strip("/")

        def fetch(rel: str) -> bytes:
            full = f"{prefix}/{rel}" if prefix else rel
            url = (f"https://raw.githubusercontent.com/{repo}/{source['commit']}/"
                   f"{urllib.parse.quote(full, safe='/')}")
            return http_get(url)

    def one(item: tuple[str, str]) -> str | None:
        rel, sha = item
        target = _target(out_dir, rel)
        if os.path.isfile(target) and sha256_file(target) == sha:
            return None  # already staged
        data = fetch(rel)
        if _sha256_bytes(data) != sha:
            return rel
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as handle:
            handle.write(data)
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        bad = [r for r in pool.map(one, sorted(hashes.items())) if r]
    if bad:
        raise RuntimeError(f"{len(bad)} {dataset} images do not match their manifest hash, e.g. {bad[:3]}")

    extra = sorted(set(_listing(out_dir)) - set(hashes) - {"dataset-metadata.json", "PROVENANCE.json"})
    if extra:
        raise RuntimeError(f"Staging folder holds files outside the manifest, e.g. {extra[:3]}")

    meta = _META[dataset]
    with open(os.path.join(out_dir, "dataset-metadata.json"), "w", encoding="utf-8") as handle:
        json.dump({"title": meta["title"], "id": f"{KAGGLE_OWNER}/{KAGGLE_SLUG[dataset]}",
                   "licenses": [{"name": meta["licence"]}], "description": meta["description"]},
                  handle, indent=2)
    with open(os.path.join(out_dir, "PROVENANCE.json"), "w", encoding="utf-8") as handle:
        json.dump({"dataset": dataset, "images": len(hashes), "staged_utc":
                   datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "builder": "src/platform_data.py", **info}, handle, indent=2)
    log(f"{dataset}: {len(hashes)} images staged and verified in {out_dir}")
    return out_dir


def _listing(root: str) -> list[str]:
    out = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            out.append(os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/"))
    return out


def verify(dataset: str, root: str, workers: int = 8) -> dict:
    """Compare the images under ``root`` with the manifest hashes."""
    hashes, info = expected_hashes(dataset)

    def check(item: tuple[str, str]) -> str:
        rel, sha = item
        path = _target(root, rel)
        if not os.path.isfile(path):
            return "missing"
        return "ok" if sha256_file(path) == sha else "changed"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(sorted(hashes), pool.map(check, sorted(hashes.items()))))
    report = {
        "dataset": dataset,
        "root": root,
        "manifest": info["manifest"],
        "manifest_sha256": info["manifest_sha256"],
        "expected": len(hashes),
        "ok": sum(v == "ok" for v in results.values()),
        "missing": sorted(k for k, v in results.items() if v == "missing"),
        "changed": sorted(k for k, v in results.items() if v == "changed"),
    }
    report["passed"] = report["ok"] == report["expected"]
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stage or verify image datasets for the platform")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--dataset", required=True, choices=DATASETS)
    s.add_argument("--out", required=True, help="staging root; a folder per dataset is created in it")
    v = sub.add_parser("verify")
    v.add_argument("--dataset", required=True, choices=DATASETS)
    v.add_argument("--root", required=True)
    v.add_argument("--report", default=None, help="optional path for the JSON report")
    args = parser.parse_args(argv)

    if args.command == "stage":
        stage(args.dataset, args.out)
        return 0
    report = verify(args.dataset, args.root)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    print(f"{args.dataset}: {report['ok']}/{report['expected']} images match; "
          f"{len(report['missing'])} missing, {len(report['changed'])} changed")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
