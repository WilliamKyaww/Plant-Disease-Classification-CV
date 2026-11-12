"""
Leaf-group assignment for PlantVillage images (protocol v2).

Why this exists
---------------
PlantVillage contains several photographs of the same physical leaf. A split that
assigns images independently (split v1) places photographs of one leaf on both
sides of the train/test boundary. Protocol v2 keeps every photograph of a leaf in
one partition.

Evidence used, in order of preference
-------------------------------------
1. ``upstream_leaf_map``      The dataset authors' ``leaf-map.json`` (capture id ->
                              class and leaf id).
2. ``upstream_leaf_map_alias`` The same map, reached through a documented series
                              alias (Tomato Target Spot only).
3. ``filename_leaf_id``       File names of the form ``<series> Leaf <n>[.k][ Day d]``,
                              where ``n`` identifies the leaf.
4. ``capture_sequence``       Series with no leaf identifier. In every mapped series
                              a leaf occupies one contiguous run of captures, so these
                              series are cut into contiguous train/val/test segments
                              separated by a guard gap (see ``SEQUENCE_GUARD_GAP``).
5. ``neighbour_of_mapped``    A stray unmapped image inside a mapped series is joined
                              to both neighbouring leaves.
6. ``singleton``              Images with no usable capture information.

Byte-identical and near-identical images are always joined into one group.

This module is deliberately free of torch/pandas so it can be unit-tested quickly.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

# --------------------------------------------------------------------------- constants

# Local (Kaggle-derived) folder name -> class name used in the upstream repository.
UPSTREAM_CLASS_BY_FOLDER = {
    "Pepper__bell___Bacterial_spot": "Pepper,_bell___Bacterial_spot",
    "Pepper__bell___healthy": "Pepper,_bell___healthy",
    "Potato___Early_blight": "Potato___Early_blight",
    "Potato___Late_blight": "Potato___Late_blight",
    "Potato___healthy": "Potato___healthy",
    "Tomato_Bacterial_spot": "Tomato___Bacterial_spot",
    "Tomato_Early_blight": "Tomato___Early_blight",
    "Tomato_Late_blight": "Tomato___Late_blight",
    "Tomato_Leaf_Mold": "Tomato___Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato__Target_Spot": "Tomato___Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato__Tomato_mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "Tomato_healthy": "Tomato___healthy",
}

# (upstream class, local series) -> series string used by the upstream leaf map.
# Verified 2026-11-11: all 1,404 local Target Spot capture numbers occur in the map
# under "com.g_fl", and that upstream series holds exactly 1,404 Target Spot entries.
SERIES_ALIASES = {
    ("Tomato___Target_Spot", "com.g_tgs_fl"): "com.g_fl",
}

# Series whose number is a leaf identifier rather than a capture counter.
# Trailing ".k" marks a repeat photograph and "Day d" a later photograph of that leaf.
EXPLICIT_LEAF_SERIES = frozenset(
    {"ghlb leaf", "ghlb2 leaf", "ghlb2es leaf", "ghlb_ps leaf", "gh_hl leaf"}
)

# Number of capture ranks removed between two segments of a ``capture_sequence``
# series. The longest leaf run observed in any mapped series is 17 captures, so a
# gap of 20 cannot be bridged by a leaf of that length.
SEQUENCE_GUARD_GAP = 20

# An unmapped series needs at least this many images to be segmented; smaller
# leftovers become singletons.
MIN_SEQUENCE_SERIES_SIZE = 50

# Hamming distance (64-bit dHash) at or below which two images are treated as the
# same photograph.
NEAR_DUPLICATE_MAX_DISTANCE = 2

SPLIT_NAMES = ("train", "val", "test")
DEFAULT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

_CAPTURE_RE = re.compile(r"^(?P<series>.+?)[ _](?P<num>\d+)(?P<rest>.*)$")


# --------------------------------------------------------------------------- parsing

def capture_id_from_path(image_path: str) -> str:
    """Return the capture identifier: the file stem after the ``<uuid>___`` prefix."""
    name = image_path.replace("\\", "/").rsplit("/", 1)[-1]
    stem = name.rsplit(".", 1)[0] if "." in name else name
    if "___" in stem:
        stem = stem.split("___", 1)[1]
    return stem.strip()


def parse_capture(capture_id: str):
    """
    Split a capture id into ``(series, number, rest)``.

    ``series`` is lower-cased; ``number`` is an int; ``number_text`` keeps the
    original digits (leading zeros matter for map lookups). Returns ``None`` when
    the id has no ``<series> <digits>`` structure.
    """
    match = _CAPTURE_RE.match(capture_id.strip())
    if not match:
        return None
    return {
        "series": match.group("series").lower(),
        "number": int(match.group("num")),
        "number_text": match.group("num"),
        "rest": match.group("rest").strip().lower(),
    }


def folder_from_path(image_path: str) -> str:
    """Return the class folder of a ``Datasets/<folder>/<file>`` path."""
    parts = image_path.replace("\\", "/").split("/")
    if len(parts) < 3:
        raise ValueError(f"Unexpected image path layout: {image_path}")
    return parts[-2]


def lookup_upstream_leaf(leaf_map: dict, upstream_class: str, capture_id: str, parsed):
    """
    Look an image up in the upstream leaf map.

    Returns ``(leaf_id, source)`` or ``(None, None)``. A capture id can be listed
    under several classes, so the value is filtered by ``upstream_class``.
    """
    def _pick(key):
        for value in leaf_map.get(key, ()):
            cls, _, leaf = value.partition(":::")
            if cls == upstream_class:
                return leaf
        return None

    leaf = _pick(capture_id.lower())
    if leaf is not None:
        return leaf, "upstream_leaf_map"

    if parsed is not None:
        alias = SERIES_ALIASES.get((upstream_class, parsed["series"]))
        if alias is not None and not parsed["rest"]:
            for key in (f"{alias} {parsed['number_text']}", f"{alias} {parsed['number']}"):
                leaf = _pick(key)
                if leaf is not None:
                    return leaf, "upstream_leaf_map_alias"
    return None, None


# --------------------------------------------------------------------------- union-find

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
            # Smaller index becomes the root so results do not depend on call order.
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def near_duplicate_pairs(dhashes: list[int], max_distance: int = NEAR_DUPLICATE_MAX_DISTANCE):
    """
    Return index pairs whose 64-bit dHash differs by at most ``max_distance`` bits.

    Uses the pigeonhole principle: split the hash into ``max_distance + 1`` bands; two
    hashes within ``max_distance`` bits must agree exactly on at least one band.
    """
    bands = max_distance + 1
    width = 64 // bands
    pairs = set()
    for band in range(bands):
        shift = band * width
        bits = width if band < bands - 1 else 64 - shift
        mask = (1 << bits) - 1
        buckets = defaultdict(list)
        for idx, value in enumerate(dhashes):
            buckets[(value >> shift) & mask].append(idx)
        for members in buckets.values():
            if len(members) < 2:
                continue
            for i in range(len(members)):
                a = members[i]
                for j in range(i + 1, len(members)):
                    b = members[j]
                    if hamming64(dhashes[a], dhashes[b]) <= max_distance:
                        pairs.add((a, b) if a < b else (b, a))
    return sorted(pairs)


# --------------------------------------------------------------------------- grouping

def assign_groups(records: list[dict], leaf_map: dict) -> dict:
    """
    Assign a leaf group to every image.

    ``records`` is a list of dicts with at least ``image_path``, ``sha256`` and
    ``dhash`` (int). Records must be in a deterministic order (sorted by path).

    Returns a dict with per-record lists:
      ``group_id``, ``group_source``, ``exclusion`` (reason or ""), ``sequence_key``
      (``(folder, series)`` for capture-sequence images, else ``None``),
      ``sequence_rank_key`` (sort key inside the sequence), ``upstream_leaf_id``,
    plus ``flags`` (review notes).
    """
    n = len(records)
    uf = _UnionFind(n)
    folder = [folder_from_path(r["image_path"]) for r in records]
    capture = [capture_id_from_path(r["image_path"]) for r in records]
    parsed = [parse_capture(c) for c in capture]
    source = [""] * n
    upstream_leaf = [""] * n
    exclusion = [""] * n
    flags: list[str] = []

    unknown = sorted(set(folder) - set(UPSTREAM_CLASS_BY_FOLDER))
    if unknown:
        raise ValueError(f"Folders without an upstream class mapping: {unknown}")

    # 1. upstream leaf map (direct and alias)
    by_leaf = defaultdict(list)
    for i in range(n):
        up_class = UPSTREAM_CLASS_BY_FOLDER[folder[i]]
        leaf, src = lookup_upstream_leaf(leaf_map, up_class, capture[i], parsed[i])
        if leaf is not None:
            source[i] = src
            upstream_leaf[i] = f"{up_class}:::{leaf}"
            by_leaf[(up_class, leaf)].append(i)
    for members in by_leaf.values():
        for other in members[1:]:
            uf.union(members[0], other)

    # 2. explicit leaf identifiers in file names (joined across class folders)
    by_name_leaf = defaultdict(list)
    series_folders = defaultdict(Counter)
    for i in range(n):
        if source[i] or parsed[i] is None:
            continue
        if parsed[i]["series"] in EXPLICIT_LEAF_SERIES:
            source[i] = "filename_leaf_id"
            by_name_leaf[(parsed[i]["series"], parsed[i]["number"])].append(i)
            series_folders[parsed[i]["series"]][folder[i]] += 1
    # A series normally lives in one class folder. If the same leaf number of a series
    # is filed under two classes, the copies outside the series' home folder are treated
    # as misfiled and excluded. Without a clear home folder every copy is excluded.
    home_folder = {}
    for series, counts in series_folders.items():
        best, best_n = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        home_folder[series] = best if best_n / sum(counts.values()) >= 0.95 else None
    for (series, number), members in sorted(by_name_leaf.items()):
        for other in members[1:]:
            uf.union(members[0], other)
        folders = Counter(folder[i] for i in members)
        if len(folders) > 1:
            home = home_folder[series]
            for i in members:
                if home is None:
                    exclusion[i] = "label_conflict_same_leaf_unresolved"
                elif folder[i] != home:
                    exclusion[i] = f"label_conflict_same_leaf_in:{home}"
            flags.append(
                f"label_conflict: leaf '{series} {number}' appears in {dict(folders)}; "
                + (f"copies outside '{home}' excluded" if home else "no clear home folder, all copies excluded")
            )

    # 3. series bookkeeping for the remaining images
    series_members = defaultdict(list)
    for i in range(n):
        if parsed[i] is not None:
            series_members[(folder[i], parsed[i]["series"])].append(i)

    def _rank_key(i):
        return (parsed[i]["number"], parsed[i]["rest"], records[i]["image_path"])

    sequence_key = [None] * n
    sequence_rank_key = [None] * n
    for key, members in sorted(series_members.items()):
        unresolved = [i for i in members if not source[i]]
        if not unresolved:
            continue
        resolved_fraction = 1.0 - len(unresolved) / len(members)
        ordered = sorted(members, key=_rank_key)
        position = {idx: pos for pos, idx in enumerate(ordered)}
        if resolved_fraction >= 0.5:
            # 5. stray image inside a mapped series: join both neighbours
            for i in unresolved:
                source[i] = "neighbour_of_mapped"
                pos = position[i]
                for neighbour_pos in (pos - 1, pos + 1):
                    if 0 <= neighbour_pos < len(ordered):
                        uf.union(i, ordered[neighbour_pos])
        elif len(unresolved) >= MIN_SEQUENCE_SERIES_SIZE:
            if len(unresolved) != len(members):
                # Segmenting only part of a series could separate an unmapped image
                # from a mapped photograph of the same leaf. Not seen in this dataset.
                raise NotImplementedError(
                    f"Series {key} is partly mapped ({len(members) - len(unresolved)} of "
                    f"{len(members)}); extend the grouping rules before building a split."
                )
            # 4. series without leaf identifiers: contiguous segments
            for i in unresolved:
                source[i] = "capture_sequence"
                sequence_key[i] = key
                sequence_rank_key[i] = _rank_key(i)

    # 6. everything else stands alone
    for i in range(n):
        if not source[i]:
            source[i] = "singleton"

    # byte-identical images: one group; redundant copies excluded; if the copies carry
    # different class labels the label is ambiguous and every copy is excluded.
    by_sha = defaultdict(list)
    for i, rec in enumerate(records):
        by_sha[rec["sha256"]].append(i)
    for members in by_sha.values():
        if len(members) < 2:
            continue
        for other in members[1:]:
            uf.union(members[0], other)
        if len({folder[i] for i in members}) > 1:
            for i in members:
                if not exclusion[i]:
                    exclusion[i] = "exact_duplicate_conflicting_labels"
            flags.append(
                "exact_duplicate_conflicting_labels: "
                + " | ".join(sorted(records[i]["image_path"] for i in members))
            )
            continue
        candidates = [i for i in members if not exclusion[i]]
        if not candidates:
            continue
        keep = min(candidates, key=lambda i: records[i]["image_path"])
        for i in candidates:
            if i != keep:
                exclusion[i] = f"exact_duplicate_of:{records[keep]['image_path']}"

    # near-identical images: one group, all copies kept
    dhashes = [int(r["dhash"]) for r in records]
    near_pairs = near_duplicate_pairs(dhashes)
    for a, b in near_pairs:
        uf.union(a, b)
        if folder[a] != folder[b]:
            flags.append(
                f"near_duplicate_cross_class: {records[a]['image_path']} <-> {records[b]['image_path']}"
            )

    # stable, readable group ids
    members_of = defaultdict(list)
    for i in range(n):
        members_of[uf.find(i)].append(i)
    group_id = [""] * n
    group_source = [""] * n
    for members in members_of.values():
        leaves = sorted({upstream_leaf[i] for i in members if upstream_leaf[i]})
        names = sorted({f"{parsed[i]['series']}#{parsed[i]['number']}" for i in members if source[i] == "filename_leaf_id"})
        if leaves:
            gid = "leaf|" + leaves[0]
        elif names:
            gid = "name|" + names[0]
        else:
            gid = "img|" + min(records[i]["image_path"] for i in members).rsplit("/", 1)[-1]
        if len(leaves) > 1 or (leaves and names):
            gid += f"|+{len(members)}"
        srcs = "+".join(sorted({source[i] for i in members}))
        for i in members:
            group_id[i] = gid
            group_source[i] = srcs

    return {
        "group_id": group_id,
        "group_source": group_source,
        "image_source": source,
        "exclusion": exclusion,
        "sequence_key": sequence_key,
        "sequence_rank_key": sequence_rank_key,
        "upstream_leaf_id": upstream_leaf,
        "near_duplicate_pairs": near_pairs,
        "flags": flags,
        "folder": folder,
        "series": [p["series"] if p is not None else "<none>" for p in parsed],
    }


# --------------------------------------------------------------------------- splitting

def segment_sequence(n_images: int, fractions: dict, gap: int, rng: random.Random):
    """
    Lay out one capture-sequence series as three contiguous segments with two gaps.

    Returns a list of length ``n_images`` holding ``"train"``, ``"val"``, ``"test"``
    or ``"gap"`` for each capture rank. If the series is too short to hold both
    gaps and useful held-out segments, everything goes to ``train``.
    """
    usable = n_images - 2 * gap
    if usable < 30:
        return ["train"] * n_images
    n_val = int(round(fractions["val"] * usable))
    n_test = int(round(fractions["test"] * usable))
    sizes = {"train": usable - n_val - n_test, "val": n_val, "test": n_test}
    order = list(SPLIT_NAMES)
    rng.shuffle(order)
    layout: list[str] = []
    for position, name in enumerate(order):
        layout.extend([name] * sizes[name])
        if position < len(order) - 1:
            layout.extend(["gap"] * gap)
    assert len(layout) == n_images
    return layout


def assign_splits(
    records: list[dict],
    grouping: dict,
    class_of: list,
    seed: int = 42,
    fractions: dict | None = None,
    gap: int = SEQUENCE_GUARD_GAP,
) -> list[str]:
    """
    Assign each image to ``train``/``val``/``test`` or ``excluded``.

    Images of one group always share a partition. Capture-sequence series are
    segmented first; remaining groups are distributed per class to approach the
    target fractions. Deterministic for a given ``seed`` and record order.
    """
    fractions = dict(fractions or DEFAULT_FRACTIONS)
    n = len(records)
    split = [""] * n
    exclusion = grouping["exclusion"]

    for i in range(n):
        if exclusion[i]:
            split[i] = "excluded"

    # 1. capture-sequence series
    sequences = defaultdict(list)
    for i in range(n):
        if grouping["sequence_key"][i] is not None and not exclusion[i]:
            sequences[grouping["sequence_key"][i]].append(i)
    for key in sorted(sequences):
        members = sorted(sequences[key], key=lambda i: grouping["sequence_rank_key"][i])
        rng = random.Random(f"{seed}|sequence|{key[0]}|{key[1]}")
        layout = segment_sequence(len(members), fractions, gap, rng)
        for i, name in zip(members, layout):
            if name == "gap":
                split[i] = "excluded"
                exclusion[i] = "sequence_guard_gap"
            else:
                split[i] = name

    # 2. groups: pin any group that touches an already-assigned (sequence) image
    group_members = defaultdict(list)
    for i in range(n):
        group_members[grouping["group_id"][i]].append(i)

    pinned = {}
    for gid, members in group_members.items():
        if grouping["group_source"][members[0]] == "capture_sequence":
            continue  # pure sequence images are not a leaf group
        fixed = {split[i] for i in members if split[i] in SPLIT_NAMES}
        if len(fixed) > 1:
            raise ValueError(
                f"Group {gid} is linked to capture-sequence images in several partitions: {sorted(fixed)}"
            )
        if fixed:
            pinned[gid] = next(iter(fixed))

    # 3. assignment of the remaining groups, stratified by class and capture series.
    #    Groups are taken in random order and each goes to the partition that is
    #    furthest below its target share. Stratifying by series keeps every capture
    #    campaign represented in every partition; random order (rather than
    #    largest-first) keeps leaf-group sizes comparable across partitions.
    series = grouping["series"]
    classes = sorted(set(class_of))
    for cls in classes:
        todo = defaultdict(list)
        for i in range(n):
            if class_of[i] == cls and not split[i]:
                todo[grouping["group_id"][i]].append(i)

        strata = defaultdict(list)
        for gid in sorted(todo):
            counts = Counter(series[i] for i in todo[gid])
            stratum = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            strata[stratum].append(gid)

        for stratum in sorted(strata):
            gids = strata[stratum]
            total = sum(len(todo[gid]) for gid in gids)
            target = {name: fractions[name] * total for name in SPLIT_NAMES}
            current = Counter()
            free = []
            for gid in gids:
                if gid in pinned:
                    for i in todo[gid]:
                        split[i] = pinned[gid]
                    current[pinned[gid]] += len(todo[gid])
                else:
                    free.append(gid)
            rng = random.Random(f"{seed}|class|{cls}|series|{stratum}")
            rng.shuffle(free)
            for gid in free:
                def _relative_deficit(name):
                    if target[name] <= 0:
                        return float("-inf")
                    return (target[name] - current[name]) / target[name]
                choice = max(SPLIT_NAMES, key=lambda name: (_relative_deficit(name), -SPLIT_NAMES.index(name)))
                for i in todo[gid]:
                    split[i] = choice
                current[choice] += len(todo[gid])

    # 4. a group may hold images of several classes (label conflicts kept in one group);
    #    make sure it still sits in one partition.
    for gid, members in group_members.items():
        if grouping["group_source"][members[0]] == "capture_sequence":
            continue
        used = {split[i] for i in members if split[i] in SPLIT_NAMES}
        if len(used) > 1:
            keep = sorted(used, key=SPLIT_NAMES.index)[0]
            for i in members:
                if split[i] in SPLIT_NAMES:
                    split[i] = keep

    assert all(split), "every image must be assigned or excluded"
    return split


# --------------------------------------------------------------------------- checks

def check_invariants(records: list[dict], grouping: dict, split: list[str], gap: int = SEQUENCE_GUARD_GAP) -> dict:
    """Return counts of violations of the v2 guarantees (all should be zero)."""
    n = len(records)
    result = {}

    by_group = defaultdict(set)
    for i in range(n):
        if split[i] in SPLIT_NAMES and grouping["group_source"][i] != "capture_sequence":
            by_group[grouping["group_id"][i]].add(split[i])
    result["groups_spanning_partitions"] = sum(1 for v in by_group.values() if len(v) > 1)

    by_leaf = defaultdict(set)
    for i in range(n):
        if split[i] in SPLIT_NAMES and grouping["upstream_leaf_id"][i]:
            by_leaf[grouping["upstream_leaf_id"][i]].add(split[i])
    result["upstream_leaves_spanning_partitions"] = sum(1 for v in by_leaf.values() if len(v) > 1)

    by_sha = defaultdict(set)
    for i, rec in enumerate(records):
        if split[i] in SPLIT_NAMES:
            by_sha[rec["sha256"]].add(split[i])
    result["identical_images_spanning_partitions"] = sum(1 for v in by_sha.values() if len(v) > 1)
    result["identical_images_kept_more_than_once"] = sum(
        1 for sha, v in Counter(rec["sha256"] for i, rec in enumerate(records) if split[i] in SPLIT_NAMES).items() if v > 1
    )

    result["near_duplicates_spanning_partitions"] = sum(
        1
        for a, b in grouping["near_duplicate_pairs"]
        if split[a] in SPLIT_NAMES and split[b] in SPLIT_NAMES and split[a] != split[b]
    )

    # capture-sequence series: images of different partitions are at least gap+1 ranks apart
    sequences = defaultdict(list)
    for i in range(n):
        if grouping["sequence_key"][i] is not None:
            sequences[grouping["sequence_key"][i]].append(i)
    too_close = 0
    min_distance = None
    for members in sequences.values():
        ordered = sorted(members, key=lambda i: grouping["sequence_rank_key"][i])
        last_seen = {}
        for rank, i in enumerate(ordered):
            if split[i] not in SPLIT_NAMES:
                continue
            for other, other_rank in last_seen.items():
                if other != split[i]:
                    distance = rank - other_rank
                    if min_distance is None or distance < min_distance:
                        min_distance = distance
                    if distance <= gap:
                        too_close += 1
            last_seen[split[i]] = rank
    result["sequence_pairs_closer_than_gap"] = too_close
    result["sequence_min_cross_partition_distance"] = min_distance
    return result
