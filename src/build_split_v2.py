"""
Build the leaf-grouped PlantVillage split (protocol v2).

Split v1 (``CSV/plantvillage_{train,val,test}.csv``) is left untouched. This
script reads the v1 label universe, groups photographs of the same leaf
(``src.leaf_groups``), and writes a new versioned split plus its evidence.

Run from the repository root:

    py -3.13 -m src.build_split_v2 --dry-run      # compute and report, write nothing
    py -3.13 -m src.build_split_v2                # write manifests/plantvillage/splits/v2

An existing split is never overwritten unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

try:
    from src import leaf_groups as lg
    from src.experiment_log import get_git_commit_hash
    from src.integrity import dhash_int, file_hash
    from src.utils import DATASETS_DIR, PROJECT_ROOT
except ImportError:  # pragma: no cover - package-relative fallback
    from . import leaf_groups as lg
    from .experiment_log import get_git_commit_hash
    from .integrity import dhash_int, file_hash
    from .utils import DATASETS_DIR, PROJECT_ROOT


LABELS_CSV = "CSV/plantvillage_multiclass_labels.csv"
V1_MANIFEST = "results/split_manifests/latest_split_manifest.json"
LEAF_MAP = "manifests/plantvillage/upstream/leaf-map.json"
IMAGE_INDEX = "manifests/plantvillage/image_index.csv"
DEFAULT_OUT = "manifests/plantvillage/splits/v2"

# Upstream provenance of the vendored leaf map (see manifests/plantvillage/upstream/PROVENANCE.md).
LEAF_MAP_SHA256 = "3b4b253683c6911744959a3870a92509b1faa1ee34e9f8585e21d0fe6337a25b"
LEAF_MAP_UPSTREAM = {
    "repository": "https://github.com/spMohanty/PlantVillage-Dataset",
    "file": "leaf-map.json",
    "repository_head_when_copied": "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a",
    "last_commit_touching_file": "40789680ba2e6382608dba47b397688fcbd0d04a",
    "copied_on": "2026-11-11",
}

LABEL_COLUMNS = ["image_path", "crop", "disease", "binary_label", "class_label", "clean_name"]
SPLIT_COLUMNS = LABEL_COLUMNS + ["group_id", "group_source"]
INDEX_COLUMNS = [
    "image_path", "sha256", "dhash64", "upstream_leaf_id",
    "group_id", "group_source", "image_source", "split_v2", "exclusion_reason",
]


def _abs(rel_path: str) -> str:
    return os.path.join(PROJECT_ROOT, *rel_path.split("/"))


def _sha256_lf(path: str) -> str:
    """SHA-256 of a text file with line endings normalised to LF."""
    with open(path, "rb") as handle:
        data = handle.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _write_csv(path: str, columns: list[str], rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _resolve_image(image_path: str) -> str:
    relative = image_path.replace("\\", "/").split("/", 1)[1]
    return os.path.join(DATASETS_DIR, *relative.split("/"))


def load_labels() -> list[dict]:
    with open(_abs(LABELS_CSV), newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    missing = [c for c in LABEL_COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"{LABELS_CSV} lacks columns: {missing}")
    rows.sort(key=lambda r: r["image_path"])
    return rows


def load_or_build_hashes(rows: list[dict], reuse_index: bool) -> None:
    """Attach ``sha256`` and ``dhash`` to every row, reusing the image index when allowed."""
    cached = {}
    index_path = _abs(IMAGE_INDEX)
    if reuse_index and os.path.exists(index_path):
        with open(index_path, newline="", encoding="utf-8") as handle:
            for rec in csv.DictReader(handle):
                cached[rec["image_path"]] = (rec["sha256"], int(rec["dhash64"], 16))
    todo = [r for r in rows if r["image_path"] not in cached]
    if todo:
        print(f"Hashing {len(todo)} images (SHA-256 and dHash)...")
    for count, row in enumerate(todo, start=1):
        path = _resolve_image(row["image_path"])
        cached[row["image_path"]] = (file_hash(path), dhash_int(path))
        if count % 5000 == 0:
            print(f"  {count}/{len(todo)}")
    for row in rows:
        row["sha256"], row["dhash"] = cached[row["image_path"]]


def verify_inputs() -> dict:
    """Check the label universe is the v1 one and the leaf map is the vendored one."""
    with open(_abs(V1_MANIFEST), encoding="utf-8") as handle:
        v1 = json.load(handle)
    expected = v1["all_labels_csv"]["sha256"]
    with open(_abs(LABELS_CSV), "rb") as handle:
        raw = handle.read()
    lf = raw.replace(b"\r\n", b"\n")
    variants = {hashlib.sha256(x).hexdigest() for x in (raw, lf, lf.replace(b"\n", b"\r\n"))}
    if expected not in variants:
        raise ValueError(f"{LABELS_CSV} does not match the hash recorded in the v1 manifest.")
    observed = file_hash(_abs(LEAF_MAP))
    if observed != LEAF_MAP_SHA256:
        raise ValueError(f"{LEAF_MAP} hash {observed} differs from the recorded upstream copy.")
    return {
        "labels_csv": {
            "path": LABELS_CSV,
            "sha256_lf": hashlib.sha256(lf).hexdigest(),
            "matches_v1_manifest": True,
            "rows": int(v1["all_labels_csv"]["rows"]),
        },
        "leaf_map": {"path": LEAF_MAP, "sha256": observed, **LEAF_MAP_UPSTREAM},
    }


def v1_assignment() -> dict:
    out = {}
    for name in lg.SPLIT_NAMES:
        with open(_abs(f"CSV/plantvillage_{name}.csv"), newline="", encoding="utf-8") as handle:
            for rec in csv.DictReader(handle):
                out[rec["image_path"]] = name
    return out


def build(seed: int, reuse_index: bool):
    inputs = verify_inputs()
    rows = load_labels()
    if len(rows) != inputs["labels_csv"]["rows"]:
        raise ValueError("Row count of the label CSV differs from the v1 manifest.")
    load_or_build_hashes(rows, reuse_index=reuse_index)
    with open(_abs(LEAF_MAP), encoding="utf-8") as handle:
        leaf_map = json.load(handle)

    grouping = lg.assign_groups(rows, leaf_map)
    class_of = [r["clean_name"] for r in rows]
    split = lg.assign_splits(rows, grouping, class_of, seed=seed)
    invariants = lg.check_invariants(rows, grouping, split)
    return inputs, rows, grouping, split, invariants


def summarise(rows, grouping, split, invariants) -> dict:
    n = len(rows)
    classes = sorted({r["clean_name"] for r in rows}, key=lambda c: int(next(r["class_label"] for r in rows if r["clean_name"] == c)))
    per_class = {}
    for cls in classes:
        idx = [i for i in range(n) if rows[i]["clean_name"] == cls]
        kept = [i for i in idx if split[i] in lg.SPLIT_NAMES]
        entry = {"images_v1": len(idx), "images_v2": len(kept), "excluded": len(idx) - len(kept)}
        for name in lg.SPLIT_NAMES:
            members = [i for i in kept if split[i] == name]
            groups = {grouping["group_id"][i] for i in members if grouping["group_source"][i] != "capture_sequence"}
            sequence_images = sum(1 for i in members if grouping["group_source"][i] == "capture_sequence")
            entry[name] = {
                "images": len(members),
                "share": round(len(members) / max(1, len(kept)), 4),
                "leaf_groups": len(groups),
                "capture_sequence_images": sequence_images,
            }
        per_class[cls] = entry

    reasons = Counter()
    for i in range(n):
        if split[i] == "excluded":
            reasons[grouping["exclusion"][i].split(":", 1)[0]] += 1

    v1 = v1_assignment()
    moved = Counter()
    for i in range(n):
        if split[i] in lg.SPLIT_NAMES:
            moved[f"{v1[rows[i]['image_path']]}->{split[i]}"] += 1

    return {
        "images_v1": n,
        "images_v2": sum(1 for s in split if s in lg.SPLIT_NAMES),
        "split_sizes": {name: sum(1 for s in split if s == name) for name in lg.SPLIT_NAMES},
        "excluded": {"total": sum(1 for s in split if s == "excluded"), "by_reason": dict(sorted(reasons.items()))},
        "image_source_counts": dict(sorted(Counter(grouping["image_source"]).items())),
        "leaf_groups_total": len({
            grouping["group_id"][i] for i in range(n)
            if split[i] in lg.SPLIT_NAMES and grouping["group_source"][i] != "capture_sequence"
        }),
        "near_duplicate_pairs": len(grouping["near_duplicate_pairs"]),
        "per_class": per_class,
        "v1_to_v2_movement": dict(sorted(moved.items())),
        "invariants": invariants,
        "flags": grouping["flags"],
    }


def write_outputs(out_rel: str, seed: int, inputs, rows, grouping, split, summary) -> dict:
    out_abs = _abs(out_rel)
    n = len(rows)
    paths = {}
    for i in range(n):
        rows[i]["group_id"] = grouping["group_id"][i]
        rows[i]["group_source"] = grouping["group_source"][i]

    for name in lg.SPLIT_NAMES:
        members = [rows[i] for i in range(n) if split[i] == name]
        path = os.path.join(out_abs, f"{name}.csv")
        _write_csv(path, SPLIT_COLUMNS, members)
        paths[name] = path

    excluded_rows = []
    for i in range(n):
        if split[i] == "excluded":
            rec = dict(rows[i])
            rec["exclusion_reason"] = grouping["exclusion"][i]
            excluded_rows.append(rec)
    excluded_path = os.path.join(out_abs, "excluded.csv")
    _write_csv(excluded_path, SPLIT_COLUMNS + ["exclusion_reason"], excluded_rows)

    index_rows = []
    for i in range(n):
        index_rows.append({
            "image_path": rows[i]["image_path"],
            "sha256": rows[i]["sha256"],
            "dhash64": f"{int(rows[i]['dhash']):016x}",
            "upstream_leaf_id": grouping["upstream_leaf_id"][i],
            "group_id": grouping["group_id"][i],
            "group_source": grouping["group_source"][i],
            "image_source": grouping["image_source"][i],
            "split_v2": split[i],
            "exclusion_reason": grouping["exclusion"][i],
        })
    index_path = _abs(IMAGE_INDEX)
    _write_csv(index_path, INDEX_COLUMNS, index_rows)

    def _entry(path, extra=None):
        entry = {
            "path": os.path.relpath(path, PROJECT_ROOT).replace("\\", "/"),
            "sha256": _sha256_lf(path),
        }
        entry.update(extra or {})
        return entry

    manifest = {
        "protocol_version": "v2",
        "description": "Leaf-grouped PlantVillage split. Supersedes split v1 for new experiments; v1 is retained unchanged.",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "label_column": "class_label",
        "fractions": lg.DEFAULT_FRACTIONS,
        "git_commit_at_build": get_git_commit_hash(repo_dir=PROJECT_ROOT),
        "builder": "src/build_split_v2.py",
        "rules": {
            "sequence_guard_gap": lg.SEQUENCE_GUARD_GAP,
            "min_sequence_series_size": lg.MIN_SEQUENCE_SERIES_SIZE,
            "near_duplicate_max_distance": lg.NEAR_DUPLICATE_MAX_DISTANCE,
            "explicit_leaf_series": sorted(lg.EXPLICIT_LEAF_SERIES),
            "series_aliases": {f"{k[0]}|{k[1]}": v for k, v in lg.SERIES_ALIASES.items()},
        },
        "inputs": inputs,
        "splits": {},
        "excluded": _entry(excluded_path, {"rows": len(excluded_rows), "by_reason": summary["excluded"]["by_reason"]}),
        "image_index": _entry(index_path, {"rows": n}),
        "invariants": summary["invariants"],
    }
    for name in lg.SPLIT_NAMES:
        members = [i for i in range(n) if split[i] == name]
        counts = Counter(int(rows[i]["class_label"]) for i in members)
        manifest["splits"][name] = _entry(paths[name], {
            "rows": len(members),
            "class_counts": {str(k): counts[k] for k in sorted(counts)},
        })

    manifest_path = os.path.join(out_abs, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    report_path = os.path.join(out_abs, "report.json")
    with open(report_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    return {"manifest": manifest_path, "report": report_path, "index": index_path, **paths, "excluded": excluded_path}


def print_summary(summary: dict) -> None:
    print("\nSplit v2 summary")
    print("-" * 78)
    print(f"images: v1 {summary['images_v1']} -> v2 {summary['images_v2']}  sizes: {summary['split_sizes']}")
    print(f"excluded: {summary['excluded']}")
    print(f"grouping evidence (images): {summary['image_source_counts']}")
    print(f"leaf groups: {summary['leaf_groups_total']}  near-duplicate pairs joined: {summary['near_duplicate_pairs']}")
    print(f"{'class':34s} {'v2':>6s} {'train':>12s} {'val':>12s} {'test':>12s}   leaves train/val/test")
    for cls, entry in summary["per_class"].items():
        cells = [f"{entry[name]['images']:5d} ({entry[name]['share']:.3f})" for name in lg.SPLIT_NAMES]
        leaves = "/".join(str(entry[name]["leaf_groups"]) for name in lg.SPLIT_NAMES)
        seq = sum(entry[name]["capture_sequence_images"] for name in lg.SPLIT_NAMES)
        print(f"{cls:34s} {entry['images_v2']:6d} {cells[0]:>12s} {cells[1]:>12s} {cells[2]:>12s}   {leaves}"
              + (f"  (+{seq} sequence images)" if seq else ""))
    print(f"invariants: {summary['invariants']}")
    print(f"v1 -> v2 movement: {summary['v1_to_v2_movement']}")
    for flag in summary["flags"]:
        print(f"flag: {flag}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the leaf-grouped PlantVillage split (protocol v2).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=DEFAULT_OUT, help="Repository-relative output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Compute and report without writing files.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing split (never do this casually).")
    parser.add_argument("--no-reuse-index", action="store_true", help="Recompute image hashes instead of reusing the index.")
    args = parser.parse_args(argv)

    manifest_path = os.path.join(_abs(args.out_dir), "manifest.json")
    if os.path.exists(manifest_path) and not (args.force or args.dry_run):
        print(f"Refusing to overwrite the frozen split at {args.out_dir}. Use --dry-run to inspect or --force to rebuild.")
        return 2

    inputs, rows, grouping, split, invariants = build(seed=args.seed, reuse_index=not args.no_reuse_index)
    summary = summarise(rows, grouping, split, invariants)
    print_summary(summary)

    problems = {k: v for k, v in invariants.items() if k != "sequence_min_cross_partition_distance" and v}
    if problems:
        print(f"\nINVARIANT VIOLATIONS: {problems}")
        return 1
    if args.dry_run:
        print("\nDry run: nothing written.")
        return 0

    written = write_outputs(args.out_dir, args.seed, inputs, rows, grouping, split, summary)
    print("\nWritten:")
    for name, path in written.items():
        print(f"  {name}: {os.path.relpath(path, PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
