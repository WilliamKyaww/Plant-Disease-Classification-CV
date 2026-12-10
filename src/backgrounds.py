"""
Background photographs for background replacement (task 5.04; owner's choice
of source, 2026-12-10: Wikimedia Commons, public domain or CC0 only).

``collect`` walks a fixed list of Commons categories, keeps files whose licence
is "Public domain" or "CC0" and whose title names none of the excluded words,
downloads a 1280-pixel rendition (a standard Wikimedia thumbnail width; other widths are rate-limited), and screens every image against PlantVillage,
PlantDoc and Field-PV (SHA-256, and dHash within 2 bits): a match is excluded,
because web-scraped test sets may contain Commons photographs. It then splits
the set by a hash rule into **train** (two thirds) and **stress** (one third,
held out for the similar-colour stress test, task 5.21), within each category,
and labels each photo green or non-green by its share of green pixels.

``manifest.csv`` records title, page, author, licence, category, hashes,
green share, split and status, so the set is frozen and attributable. Images
excluded on visual review are marked with ``exclude`` and a reason.

    python -m src.backgrounds collect --out BG_ROOT
    python -m src.backgrounds sheet --root BG_ROOT        # contact sheets for the visual check
    python -m src.backgrounds exclude --root BG_ROOT --files a.jpg,b.jpg --reason "shows a person"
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
import time
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

try:
    from src import data_v2
    from src.external_manifest import dhash64, near_matches
    from src.utils import PROJECT_ROOT
except ImportError:  # pragma: no cover
    from . import data_v2
    from .external_manifest import dhash64, near_matches
    from .utils import PROJECT_ROOT

UA = "pdd-dissertation-research/1.0 (Loughborough University student project; non-commercial)"
API = "https://commons.wikimedia.org/w/api.php"
CATEGORIES = {
    # non-green scenes
    "Soil_textures": "soil", "Soil": "soil", "Mulch": "mulch", "Compost": "compost", "Gravel": "gravel",
    "Sand_textures": "sand", "Bark_textures": "bark", "Wood_textures": "wood",
    "Concrete_textures": "concrete", "Stone_textures": "stone", "Leaf_litter": "leaf litter",
    "Paving_stones": "paving",
    # green scenes (for similar-colour tests)
    "Grass_textures": "grass", "Lawns": "grass", "Moss_textures": "moss", "Hedges": "hedge",
    "Foliage_textures": "foliage",
}
LICENCES = {"Public domain", "CC0"}
EXCLUDE_WORDS = re.compile(r"tomato|potato|pepper|capsicum|solanum|blight|disease|person|people|portrait|"
                           r"selfie|child|logo|map|diagram|drawing|painting|text", re.I)
PER_CATEGORY = 25
MIN_SIDE = 700
COLUMNS = ["file", "category", "group", "title", "page", "author", "licence", "width", "height",
           "sha256", "dhash64", "green_share", "split", "status", "reason"]


def api(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode({"format": "json", **params})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                return json.load(r)
        except Exception:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Commons API failed: {url}")


def download(url: str, attempts: int = 6) -> bytes | None:
    """Fetch a file, waiting and retrying when Wikimedia says "too many requests"."""
    import urllib.error
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504):
                return None
            wait = int(error.headers.get("Retry-After", 0) or 0) or 10 * (attempt + 1)
            time.sleep(min(wait, 120))
        except Exception:
            time.sleep(5 * (attempt + 1))
    return None


def candidates(category: str, limit: int) -> list[dict]:
    out, cont = [], {}
    while len(out) < limit:
        data = api({"action": "query", "generator": "categorymembers", "gcmtitle": f"Category:{category}",
                    "gcmtype": "file", "gcmlimit": "100", "prop": "imageinfo",
                    "iiprop": "url|size|sha1|extmetadata|mime", "iiurlwidth": "1280",
                    "iiextmetadatafilter": "LicenseShortName|Artist", **cont})
        for page in sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p["title"]):
            if not page.get("imageinfo"):   # the API sends image details in later batches
                continue
            info = page["imageinfo"][0]
            licence = info.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
            if licence not in LICENCES or info.get("mime") not in ("image/jpeg", "image/png"):
                continue
            if EXCLUDE_WORDS.search(page["title"]) or min(info["width"], info["height"]) < MIN_SIDE:
                continue
            artist = re.sub(r"<[^>]+>", "", info.get("extmetadata", {}).get("Artist", {}).get("value", "")).strip()
            out.append({"title": page["title"], "page": info["descriptionurl"], "thumb": info["thumburl"],
                        "licence": licence, "author": artist[:120]})
            if len(out) >= limit:
                break
        if "continue" not in data:
            break
        cont = {k: v for k, v in data["continue"].items()}
    return out


def green_share(image: Image.Image) -> float:
    hsv = np.asarray(image.convert("RGB").resize((128, 128)).convert("HSV")).astype(float)
    hue, sat, val = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    return float(((hue > 60) & (hue < 170) & (sat > 0.2) & (val > 0.15)).mean())


def reference_hashes() -> tuple[set[str], list[int]]:
    shas, dhashes = set(), []
    with open(os.path.join(PROJECT_ROOT, "manifests", "plantvillage", "image_index.csv"), encoding="utf-8") as h:
        for row in csv.DictReader(h):
            shas.add(row["sha256"])
            dhashes.append(int(row["dhash64"], 16))
    for name in ("plantdoc", "field_pv"):
        with open(os.path.join(PROJECT_ROOT, "manifests", "external", name, "v1", "images.csv"), encoding="utf-8") as h:
            for row in csv.DictReader(h):
                shas.add(row["sha256"])
                dhashes.append(int(row["dhash64"], 16))
    return shas, dhashes


def collect(out: str, per_category: int = PER_CATEGORY) -> list[dict]:
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    rows, seen = [], set()
    for category, group in CATEGORIES.items():
        found = candidates(category, per_category)
        print(f"{category}: {len(found)} candidates", flush=True)
        for c in found:
            if c["title"] in seen:
                continue
            seen.add(c["title"])
            name = hashlib.sha1(c["title"].encode()).hexdigest()[:16] + ".jpg"
            path = os.path.join(out, "images", name)
            if os.path.isfile(path):          # resume after an interruption
                image = Image.open(path).convert("RGB")
            else:
                data = download(c["thumb"])
                if data is None:
                    print(f"  skipped (download failed): {c['title']}", flush=True)
                    continue
                image = Image.open(io.BytesIO(data)).convert("RGB")
                image.save(path, quality=92)
                time.sleep(1.0)               # stay well inside Wikimedia's rate limits
            rows.append({"file": name, "category": category, "group": group, "title": c["title"],
                         "page": c["page"], "author": c["author"], "licence": c["licence"],
                         "width": image.width, "height": image.height,
                         "sha256": data_v2.sha256_file(path), "dhash64": f"{dhash64(image):016x}",
                         "green_share": round(green_share(image), 3), "split": "", "status": "ok", "reason": ""})
    shas, ref = reference_hashes()
    near = near_matches([int(r["dhash64"], 16) for r in rows], ref, 2)
    for i, r in enumerate(rows):
        if r["sha256"] in shas or near.get(i):
            r["status"], r["reason"] = "excluded", "matches a PlantVillage or test-set image"
    assign_splits(rows)
    write(out, rows)
    return rows


def assign_splits(rows: list[dict]) -> None:
    """Within each category, every third image (ordered by SHA-256) goes to the stress set."""
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    for items in by_cat.values():
        for k, r in enumerate(sorted(items, key=lambda r: r["sha256"])):
            r["split"] = "stress" if k % 3 == 2 else "train"


def write(root: str, rows: list[dict]) -> None:
    with open(os.path.join(root, "manifest.csv"), "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(root: str) -> list[dict]:
    with open(os.path.join(root, "manifest.csv"), newline="", encoding="utf-8") as h:
        return list(csv.DictReader(h))


def paths(root: str, split: str) -> list[str]:
    """Image paths of usable backgrounds in one split ("train" or "stress")."""
    return [os.path.join(root, "images", r["file"]) for r in read(root) if r["status"] == "ok" and r["split"] == split]


def sheet(root: str, per_sheet: int = 48) -> list[str]:
    from PIL import ImageDraw
    rows = [r for r in read(root) if r["status"] == "ok"]
    outs = []
    for s in range(0, len(rows), per_sheet):
        chunk = rows[s:s + per_sheet]
        canvas = Image.new("RGB", (8 * 200, ((len(chunk) + 7) // 8) * 215), "white")
        draw = ImageDraw.Draw(canvas)
        for i, r in enumerate(chunk):
            with Image.open(os.path.join(root, "images", r["file"])) as im:
                im = im.convert("RGB")
                im.thumbnail((196, 196))
            x, y = (i % 8) * 200, (i // 8) * 215
            canvas.paste(im, (x + 2, y + 2))
            draw.text((x + 2, y + 200), f"{s + i}:{r['file'][:8]} {r['group']}", fill="black")
        path = os.path.join(root, f"sheet_{s // per_sheet:02d}.jpg")
        canvas.save(path, quality=85)
        outs.append(path)
    return outs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("--per-category", type=int, default=PER_CATEGORY)
    c.add_argument("--categories", default="",
                   help="comma-separated Commons categories, each as Name=group (default: the built-in list)")
    mg = sub.add_parser("merge", help="add the rows and images of another collection, then redo the splits")
    mg.add_argument("--root", required=True)
    mg.add_argument("--extra", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--root", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--root", required=True)
    e = sub.add_parser("exclude")
    e.add_argument("--root", required=True)
    e.add_argument("--files", required=True, help="comma-separated file names or 8-character prefixes")
    e.add_argument("--reason", required=True)
    args = p.parse_args(argv)
    if args.command == "merge":
        import shutil
        rows, seen = read(args.root), {r["sha256"] for r in read(args.root)}
        added = 0
        for r in read(args.extra):
            if r["sha256"] in seen:
                continue
            shutil.copyfile(os.path.join(args.extra, "images", r["file"]), os.path.join(args.root, "images", r["file"]))
            rows.append(r)
            added += 1
        kept = [r for r in rows if r["status"] == "ok"]
        assign_splits(kept)
        for r in rows:
            if r["status"] != "ok":
                r["split"] = ""
        write(args.root, rows)
        print(f"{added} added; {len(kept)} usable")
        return 0
    if args.command == "collect":
        if args.categories:
            CATEGORIES.clear()
            CATEGORIES.update(dict(item.split("=", 1) for item in args.categories.split(",")))
        rows = collect(args.out, args.per_category)
        ok = [r for r in rows if r["status"] == "ok"]
        print(f"{len(rows)} downloaded, {len(ok)} usable: "
              f"{sum(r['split'] == 'train' for r in ok)} train, {sum(r['split'] == 'stress' for r in ok)} stress")
    elif args.command == "sheet":
        for path in sheet(args.root):
            print(path)
    elif args.command == "verify":
        rows = [r for r in read(args.root) if r["status"] == "ok"]
        bad = [r["file"] for r in rows
               if data_v2.sha256_file(os.path.join(args.root, "images", r["file"])) != r["sha256"]]
        print(f"{len(rows) - len(bad)}/{len(rows)} backgrounds match manifest.csv "
              f"({sum(r['split'] == 'train' for r in rows)} train, {sum(r['split'] == 'stress' for r in rows)} stress)")
        return 1 if bad else 0
    else:
        rows = read(args.root)
        keys = [k.strip() for k in args.files.split(",") if k.strip()]
        n = 0
        for r in rows:
            if any(r["file"].startswith(k) for k in keys) and r["status"] == "ok":
                r["status"], r["reason"] = "excluded", args.reason
                n += 1
        write(args.root, rows)
        print(f"{n} excluded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
