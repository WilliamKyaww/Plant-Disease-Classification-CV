"""
Frozen manifests for external evaluation datasets (protocol v2).

A manifest lists every image of the classes we evaluate, with its SHA-256, dHash,
size and mapped class, and records which images are excluded and why. Exclusion
rules are fixed in advance (docs/research/protocol.md, section 3) and applied
mechanically; nothing is removed for being hard to classify.

Rules, in order of priority:

1. ``unreadable``: the file does not decode as an image.
2. ``matches_plantvillage``: byte-identical to, or within the dHash threshold of, a
   PlantVillage image. PlantVillage is the training source, so such an image would
   test memory, not transfer.
3. ``duplicate_conflicting_labels``: identical (bytes) or near-identical (dHash)
   copies carry different labels. Every copy is excluded. Byte identity is checked
   against all classes of the release, including classes we do not evaluate;
   near-identity only among the evaluated classes.
4. ``duplicate_of``: a further copy of an image with the same label. One copy is
   kept: the first by path among copies not excluded by a higher rule.

Overlap with another external test set is recorded in ``also_in`` and does not
exclude the image (both sets are test sets; nothing leaks into training).

Sources:

- a folder already on disk (Kaggle, Colab or local): ``--root``;
- a pinned commit of a GitHub repository, streamed into memory, nothing written to
  disk: ``--github OWNER/REPO --commit SHA [--prefix PATH]``. Each file is checked
  against the release's own git blob hash.

Run from the repository root, for example:

    py -3.13 -m src.external_manifest --dataset field_pv \
        --github PatrickGui/FPDR --commit 58e393c685ad065e7109c7685b0c05d488abfc6d \
        --prefix data/Field-PlantVillage --dry-run

An existing manifest is never overwritten unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import PIL
from PIL import Image

try:
    from src import class_map as cm
    from src.experiment_log import get_git_commit_hash
    from src.leaf_groups import NEAR_DUPLICATE_MAX_DISTANCE, hamming64, near_duplicate_pairs
    from src.utils import NUM_CLASSES, PROJECT_ROOT
except ImportError:  # pragma: no cover - package-relative fallback
    from . import class_map as cm
    from .experiment_log import get_git_commit_hash
    from .leaf_groups import NEAR_DUPLICATE_MAX_DISTANCE, hamming64, near_duplicate_pairs
    from .utils import NUM_CLASSES, PROJECT_ROOT


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
PLANTVILLAGE_INDEX = "manifests/plantvillage/image_index.csv"
CLASS_MAP = "manifests/external/class_map.csv"
OUTPUT_ROOT = "manifests/external"
USER_AGENT = "research-manifest-builder"

COLUMNS = [
    "image_path", "source_split", "external_class", "class_label", "clean_name", "match",
    "sha256", "git_blob_sha1", "dhash64", "width", "height", "mode",
    "status", "exclusion_reason", "duplicate_group", "also_in",
]


# --------------------------------------------------------------------------- hashing

def git_blob_sha1(data: bytes) -> str:
    """The hash git uses for a file's content, so files can be checked against a commit."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def dhash64(image: Image.Image) -> int:
    """64-bit difference hash; identical to ``src.integrity.dhash_int`` for the same pixels."""
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    gray = image.convert("L").resize((9, 8), resampling)
    pixels = list(gray.getdata())
    value = 0
    for row in range(8):
        start = row * 9
        for col in range(8):
            value = (value << 1) | (1 if pixels[start + col] > pixels[start + col + 1] else 0)
    return value


def describe_bytes(data: bytes) -> dict:
    info = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "git_blob_sha1": git_blob_sha1(data),
        "readable": False, "width": "", "height": "", "mode": "", "dhash": None, "error": "",
    }
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            info.update(width=image.width, height=image.height, mode=image.mode,
                        dhash=dhash64(image), readable=True)
    except Exception as exc:  # any decoding failure makes the file unreadable
        info["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return info


def near_matches(queries: list, references: list[int], max_distance: int) -> dict[int, list[int]]:
    """For each query hash, the indices of reference hashes within ``max_distance`` bits."""
    bands = max_distance + 1
    width = 64 // bands
    tables = []
    for band in range(bands):
        shift = band * width
        bits = width if band < bands - 1 else 64 - shift
        mask = (1 << bits) - 1
        table = defaultdict(list)
        for index, value in enumerate(references):
            table[(value >> shift) & mask].append(index)
        tables.append((shift, mask, table))
    result = {}
    for q_index, value in enumerate(queries):
        if value is None:
            continue
        candidates = set()
        for shift, mask, table in tables:
            candidates.update(table.get((value >> shift) & mask, ()))
        hits = sorted(i for i in candidates if hamming64(value, references[i]) <= max_distance)
        if hits:
            result[q_index] = hits
    return result


# --------------------------------------------------------------------------- sources

def http_get(url: str, accept: str | None = None, timeout: int = 60, attempts: int = 5) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    last_error = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410, 422):
                raise
            last_error = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
        time.sleep(min(30, 2 ** attempt))
    raise last_error


class DirectorySource:
    """Files already on disk. Absolute paths are never recorded."""

    kind = "directory"
    parallelism = 4

    def __init__(self, root: str, note: str = ""):
        if not os.path.isdir(root):
            raise FileNotFoundError(root)
        self.root = os.path.abspath(root)
        self.note = note

    def list_files(self) -> list[dict]:
        files = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames.sort()
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, self.root).replace("\\", "/")
                files.append({"path": rel, "blob_sha1": None})
        return sorted(files, key=lambda f: f["path"])

    def read(self, rel_path: str) -> bytes:
        with open(os.path.join(self.root, *rel_path.split("/")), "rb") as handle:
            return handle.read()

    def describe(self) -> dict:
        return {"kind": self.kind, "note": self.note}


class GitHubSource:
    """A pinned commit of a public GitHub repository, read into memory."""

    kind = "github"
    parallelism = 8
    TREE_URL = "https://api.github.com/repos/{repo}/git/trees/{sha}"
    RAW_URL = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"

    def __init__(self, repo: str, commit: str, prefix: str = "", fetch=None):
        if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
            raise ValueError("Pin a full 40-character commit SHA, not a branch name.")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo or ""):
            raise ValueError(f"Repository must look like OWNER/REPO: {repo!r}")
        self.repo = repo
        self.commit = commit
        self.prefix = prefix.strip("/")
        self._fetch = fetch or http_get

    def _tree(self, sha: str, recursive: bool = False) -> list[dict]:
        url = self.TREE_URL.format(repo=self.repo, sha=sha) + ("?recursive=1" if recursive else "")
        payload = json.loads(self._fetch(url, accept="application/vnd.github+json"))
        if payload.get("truncated"):
            raise RuntimeError(f"GitHub truncated the listing of {url}; use a deeper --prefix.")
        return payload["tree"]

    def list_files(self) -> list[dict]:
        sha = self.commit
        for part in [p for p in self.prefix.split("/") if p]:
            match = [e for e in self._tree(sha) if e["type"] == "tree" and e["path"] == part]
            if not match:
                raise FileNotFoundError(f"'{part}' not found in {self.repo}@{self.commit[:12]}")
            sha = match[0]["sha"]
        entries = self._tree(sha, recursive=True)
        files = [{"path": e["path"], "blob_sha1": e["sha"]} for e in entries if e["type"] == "blob"]
        return sorted(files, key=lambda f: f["path"])

    def read(self, rel_path: str) -> bytes:
        full = f"{self.prefix}/{rel_path}" if self.prefix else rel_path
        url = self.RAW_URL.format(repo=self.repo, commit=self.commit, path=urllib.parse.quote(full, safe="/"))
        return self._fetch(url)

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "repository": f"https://github.com/{self.repo}",
            "commit": self.commit,
            "prefix": self.prefix,
        }


# --------------------------------------------------------------------------- references

def load_reference(path: str) -> list[dict]:
    """Rows with ``image_path``, ``sha256`` and ``dhash64`` (hex). Unreadable rows have no dHash."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for column in ("image_path", "sha256", "dhash64"):
        if rows and column not in rows[0]:
            raise ValueError(f"{path} lacks column '{column}'")
    if rows and "status" in rows[0]:
        rows = [r for r in rows if r["status"] == "included"]
    return [
        {"image_path": r["image_path"], "sha256": r["sha256"],
         "dhash": int(r["dhash64"], 16) if r["dhash64"] else None}
        for r in rows
    ]


def _split_path(rel_path: str) -> tuple[str, str]:
    """Return ``(source_split, class_folder)`` for ``[split/...]class/file``."""
    parts = rel_path.split("/")
    if len(parts) < 2:
        return "", ""
    return "/".join(parts[:-2]), parts[-2]


# --------------------------------------------------------------------------- build

class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build(
    dataset: str,
    source,
    class_map_rows: list[dict] | None = None,
    plantvillage_index: str | None = PLANTVILLAGE_INDEX,
    flag_against: dict[str, str] | None = None,
    max_distance: int = NEAR_DUPLICATE_MAX_DISTANCE,
    log=print,
) -> tuple[list[dict], dict]:
    """
    Build the manifest rows for one dataset.

    ``flag_against`` maps another dataset's name to its ``images.csv``.
    Returns ``(rows, summary)``; nothing is written.
    """
    mapping = cm.mapping_for(dataset, class_map_rows)
    all_rows = class_map_rows if class_map_rows is not None else cm.load_class_map()
    files = source.list_files()

    ignored, unmapped = Counter(), Counter()
    images, others = [], []
    for record in files:
        split, folder = _split_path(record["path"])
        if os.path.splitext(record["path"])[1].lower() not in IMAGE_EXTENSIONS:
            ignored[folder or "<root>"] += 1
        elif folder in mapping:
            images.append({**record, "source_split": split, "external_class": folder})
        else:
            unmapped[folder or "<root>"] += 1
            others.append({**record, "folder": folder})

    done = Counter()
    lock = threading.Lock()

    def _read_and_describe(record):
        info = describe_bytes(source.read(record["path"]))
        if record["blob_sha1"] and info["git_blob_sha1"] != record["blob_sha1"]:
            raise ValueError(f"{record['path']}: content does not match the pinned release")
        with lock:
            done["n"] += 1
            if done["n"] % 100 == 0:
                log(f"  read {done['n']}/{len(images)} images")
        return info

    log(f"{dataset}: {len(files)} files listed; {len(images)} images in evaluated classes")
    with ThreadPoolExecutor(max_workers=source.parallelism) as pool:
        infos = list(pool.map(_read_and_describe, images))
        missing = [o for o in others if o["blob_sha1"] is None]
        if missing:  # directory sources: hash images of other classes for the conflict check
            blobs = list(pool.map(lambda o: git_blob_sha1(source.read(o["path"])), missing))
            for record, blob in zip(missing, blobs):
                record["blob_sha1"] = blob

    rows = []
    for record, info in zip(images, infos):
        mapped = mapping[record["external_class"]]
        rows.append({
            "image_path": record["path"], "source_split": record["source_split"],
            "external_class": record["external_class"], "class_label": mapped["class_label"],
            "clean_name": mapped["clean_name"], "match": mapped["match"],
            "sha256": info["sha256"], "git_blob_sha1": info["git_blob_sha1"],
            "dhash64": f"{info['dhash']:016x}" if info["readable"] else "",
            "width": info["width"], "height": info["height"], "mode": info["mode"],
            "_readable": info["readable"], "_dhash": info["dhash"], "_error": info["error"],
        })

    # Duplicate groups: byte identity across all classes; near identity among evaluated images.
    n = len(rows)
    nodes_label = [str(r["class_label"]) for r in rows] + [f"unmapped:{o['folder']}" for o in others]
    nodes_path = [r["image_path"] for r in rows] + [o["path"] for o in others]
    nodes_blob = [r["git_blob_sha1"] for r in rows] + [o["blob_sha1"] for o in others]
    uf = _UnionFind(len(nodes_path))
    first_with_blob = {}
    for index, blob in enumerate(nodes_blob):
        if blob in first_with_blob:
            uf.union(first_with_blob[blob], index)
        else:
            first_with_blob[blob] = index
    readable = [i for i in range(n) if rows[i]["_readable"]]
    for a, b in near_duplicate_pairs([rows[i]["_dhash"] for i in readable], max_distance=max_distance):
        uf.union(readable[a], readable[b])
    groups = defaultdict(list)
    for index in range(len(nodes_path)):
        groups[uf.find(index)].append(index)

    # PlantVillage matches.
    pv_match = {}
    if plantvillage_index:
        reference = load_reference(plantvillage_index)
        by_sha = {r["sha256"]: r["image_path"] for r in reference}
        ref_hashes = [r["dhash"] for r in reference if r["dhash"] is not None]
        ref_paths = [r["image_path"] for r in reference if r["dhash"] is not None]
        near = near_matches([r["_dhash"] for r in rows], ref_hashes, max_distance)
        for i, row in enumerate(rows):
            if row["sha256"] in by_sha:
                pv_match[i] = by_sha[row["sha256"]]
            elif i in near:
                pv_match[i] = ref_paths[near[i][0]]

    reasons = [""] * n
    for i in range(n):
        if not rows[i]["_readable"]:
            reasons[i] = "unreadable"
        elif i in pv_match:
            reasons[i] = f"matches_plantvillage:{pv_match[i]}"
    duplicate_group = [""] * n
    group_count = 0
    for members in groups.values():
        mapped_members = [m for m in members if m < n]
        if len(members) < 2 or not mapped_members:
            continue
        group_count += 1
        group_id = min(nodes_path[m] for m in members)
        for m in mapped_members:
            duplicate_group[m] = group_id
        if len({nodes_label[m] for m in members}) > 1:
            for m in mapped_members:
                if not reasons[m]:
                    reasons[m] = "duplicate_conflicting_labels"
            continue
        candidates = [m for m in mapped_members if not reasons[m]]
        if candidates:
            keep = min(candidates, key=lambda m: nodes_path[m])
            for m in candidates:
                if m != keep:
                    reasons[m] = f"duplicate_of:{nodes_path[keep]}"

    for i, row in enumerate(rows):
        row["status"] = "excluded" if reasons[i] else "included"
        row["exclusion_reason"] = reasons[i]
        row["duplicate_group"] = duplicate_group[i]
        row["also_in"] = ""

    # Overlap with other external test sets (recorded, not excluded).
    overlap = {}
    for other_name, other_path in sorted((flag_against or {}).items()):
        reference = load_reference(other_path)
        by_sha = {r["sha256"]: r["image_path"] for r in reference}
        ref_hashes = [r["dhash"] for r in reference if r["dhash"] is not None]
        ref_paths = [r["image_path"] for r in reference if r["dhash"] is not None]
        near = near_matches([r["_dhash"] for r in rows], ref_hashes, max_distance)
        hits = 0
        for i, row in enumerate(rows):
            match = by_sha.get(row["sha256"]) or (ref_paths[near[i][0]] if i in near else None)
            if match:
                hits += 1
                tag = f"{other_name}:{match}"
                row["also_in"] = f"{row['also_in']};{tag}" if row["also_in"] else tag
        overlap[other_name] = hits

    rows.sort(key=lambda r: r["image_path"])
    included = Counter(r["class_label"] for r in rows if r["status"] == "included")
    found = Counter(r["class_label"] for r in rows)
    classes, mismatches = [], []
    for label in range(NUM_CLASSES):
        entry = next(r for r in all_rows if r["dataset"] == dataset and r["class_label"] == label)
        classes.append({
            "class_label": label, "clean_name": entry["clean_name"],
            "external_class": entry["external_class"], "match": entry["match"],
            "listed": entry["listed_images"], "found": found[label], "included": included[label],
        })
        if entry["listed_images"] != found[label]:
            mismatches.append(f"class {label}: class map lists {entry['listed_images']}, source has {found[label]}")

    summary = {
        "counts": {
            "files_listed": len(files),
            "images_in_evaluated_classes": n,
            "included": sum(included.values()),
            "excluded": {
                "total": sum(1 for r in rows if r["status"] == "excluded"),
                "by_reason": dict(sorted(Counter(r["exclusion_reason"].split(":", 1)[0]
                                                 for r in rows if r["exclusion_reason"]).items())),
            },
            "duplicate_groups": group_count,
            "ignored_non_image_files": dict(sorted(ignored.items())),
            "images_in_other_classes": dict(sorted(unmapped.items())),
        },
        "classes": classes,
        "count_mismatches": mismatches,
        "overlap_with_other_test_sets": overlap,
        "unreadable_files": {r["image_path"]: r["_error"] for r in rows if not r["_readable"]},
    }
    for row in rows:
        for key in ("_readable", "_dhash", "_error"):
            row.pop(key)
    return rows, summary


# --------------------------------------------------------------------------- output

def _sha256_lf(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read().replace(b"\r\n", b"\n")).hexdigest()


def _rel(path: str) -> str:
    try:
        return os.path.relpath(os.path.abspath(path), PROJECT_ROOT).replace("\\", "/")
    except ValueError:
        return os.path.basename(path)


def write_outputs(out_dir: str, dataset: str, version: str, rows: list[dict], summary: dict,
                  source_description: dict, inputs: dict, max_distance: int, force: bool = False) -> dict:
    manifest_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(manifest_path) and not force:
        raise FileExistsError(f"Refusing to overwrite the frozen manifest at {out_dir}")
    os.makedirs(out_dir, exist_ok=True)
    images_path = os.path.join(out_dir, "images.csv")
    with open(images_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "dataset": dataset,
        "manifest_version": version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder": "src/external_manifest.py",
        "git_commit_at_build": get_git_commit_hash(repo_dir=PROJECT_ROOT),
        "pillow_version": PIL.__version__,
        "source": source_description,
        "inputs": inputs,
        "rules": {
            "image_extensions": list(IMAGE_EXTENSIONS),
            "near_duplicate_max_distance": max_distance,
            "exclusion_priority": ["unreadable", "matches_plantvillage",
                                   "duplicate_conflicting_labels", "duplicate_of"],
            "byte_identity_checked_against": "all classes of the release",
            "near_identity_checked_against": "evaluated classes only",
            "minimum_class_support": "applied at evaluation time (docs/research/protocol.md, section 4)",
        },
        "images_csv": {"path": _rel(images_path), "sha256": _sha256_lf(images_path), "rows": len(rows)},
        **summary,
    }
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return {"images": images_path, "manifest": manifest_path}


def _input_entry(path: str) -> dict:
    return {"path": _rel(path), "sha256": _sha256_lf(path)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build a frozen manifest for an external evaluation dataset.")
    parser.add_argument("--dataset", required=True, help="Dataset name as used in the class map, e.g. field_pv.")
    parser.add_argument("--version", default="v1")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", help="Folder holding the release on disk.")
    source.add_argument("--github", metavar="OWNER/REPO", help="Stream from a GitHub repository.")
    parser.add_argument("--commit", help="Full commit SHA to pin (with --github).")
    parser.add_argument("--prefix", default="", help="Folder inside the repository (with --github).")
    parser.add_argument("--source-note", default="", help="Where the folder came from (with --root).")
    parser.add_argument("--flag-against", action="append", default=[], metavar="IMAGES_CSV",
                        help="Another external manifest's images.csv to record overlap with.")
    parser.add_argument("--out-dir", help="Defaults to manifests/external/<dataset>/<version>.")
    parser.add_argument("--dry-run", action="store_true", help="Build and report; write nothing.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing manifest.")
    parser.add_argument("--accept-count-mismatch", action="store_true",
                        help="Write even if class counts differ from the class map.")
    args = parser.parse_args(argv)

    out_dir = args.out_dir or os.path.join(PROJECT_ROOT, *OUTPUT_ROOT.split("/"), args.dataset, args.version)
    if os.path.exists(os.path.join(out_dir, "manifest.json")) and not (args.force or args.dry_run):
        print(f"Refusing to overwrite the frozen manifest at {_rel(out_dir)}. Use --dry-run or --force.")
        return 2

    if args.github:
        src = GitHubSource(args.github, args.commit, args.prefix)
    else:
        src = DirectorySource(args.root, note=args.source_note)

    flag_against = {}
    for path in args.flag_against:
        parts = os.path.normpath(path).replace("\\", "/").split("/")
        flag_against[parts[-3] if len(parts) >= 3 else os.path.basename(path)] = path

    class_map_path = os.path.join(PROJECT_ROOT, *CLASS_MAP.split("/"))
    pv_path = os.path.join(PROJECT_ROOT, *PLANTVILLAGE_INDEX.split("/"))
    rows, summary = build(args.dataset, src, cm.load_class_map(class_map_path), pv_path, flag_against)

    counts = summary["counts"]
    print(f"\n{args.dataset}: {counts['images_in_evaluated_classes']} images in evaluated classes; "
          f"{counts['included']} included; excluded {counts['excluded']}")
    print(f"duplicate groups: {counts['duplicate_groups']}; overlap: {summary['overlap_with_other_test_sets']}")
    print(f"{'label':>5s}  {'class':32s} {'listed':>6s} {'found':>6s} {'included':>8s}")
    for entry in summary["classes"]:
        print(f"{entry['class_label']:>5d}  {entry['clean_name']:32s} {entry['listed']:>6d} "
              f"{entry['found']:>6d} {entry['included']:>8d}")
    for problem in summary["count_mismatches"]:
        print(f"COUNT MISMATCH: {problem}")
    for path, error in summary["unreadable_files"].items():
        print(f"unreadable: {path}: {error}")

    if summary["count_mismatches"] and not args.accept_count_mismatch:
        print("Not written: the source differs from the class map. Check the release, then use --accept-count-mismatch.")
        return 1
    if args.dry_run:
        print("Dry run: nothing written.")
        return 0

    inputs = {
        "class_map": _input_entry(class_map_path),
        "plantvillage_index": _input_entry(pv_path),
        "flag_against": {name: _input_entry(path) for name, path in sorted(flag_against.items())},
    }
    written = write_outputs(out_dir, args.dataset, args.version, rows, summary, src.describe(), inputs,
                            NEAR_DUPLICATE_MAX_DISTANCE, force=args.force)
    for name, path in written.items():
        print(f"written {name}: {_rel(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
