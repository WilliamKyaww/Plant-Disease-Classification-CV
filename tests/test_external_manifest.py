import csv
import io
import json
import os
import random
import tempfile
import unittest

from PIL import Image, ImageDraw

from src import external_manifest as em
from src.integrity import dhash_int
from src.leaf_groups import hamming64
from src.utils import CLASS_NAMES, NUM_CLASSES


def _pattern(seed: int, size=(160, 160)) -> Image.Image:
    rng = random.Random(seed)
    image = Image.new("RGB", size, tuple(rng.randrange(256) for _ in range(3)))
    draw = ImageDraw.Draw(image)
    for _ in range(6):
        x0, y0 = rng.randrange(size[0] - 40), rng.randrange(size[1] - 40)
        draw.rectangle([x0, y0, x0 + rng.randrange(20, 80), y0 + rng.randrange(20, 80)],
                       fill=tuple(rng.randrange(256) for _ in range(3)))
    return image


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _class_map(dataset="toy", mapped=None):
    mapped = mapped or {5: "ClassA", 7: "ClassB"}
    rows = []
    for label in range(NUM_CLASSES):
        name = mapped.get(label, "")
        rows.append({
            "dataset": dataset, "external_class": name, "class_label": label,
            "clean_name": CLASS_NAMES[label], "match": "exact" if name else "none",
            "listed_images": 0, "note": "",
        })
    return rows


def _write_reference(path, entries):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "sha256", "dhash64"], lineterminator="\n")
        writer.writeheader()
        for image_path, sha, dhash in entries:
            writer.writerow({"image_path": image_path, "sha256": sha, "dhash64": f"{dhash:016x}"})


class TestHelpers(unittest.TestCase):
    def test_dhash_matches_the_plantvillage_index_function(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.png")
            _pattern(1).save(path)
            with Image.open(path) as image:
                self.assertEqual(em.dhash64(image), dhash_int(path))

    def test_git_blob_hash_matches_git(self):
        # `printf 'hello\n' | git hash-object --stdin`
        self.assertEqual(em.git_blob_sha1(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a")

    def test_near_matches(self):
        refs = [0x0, 0xFFFF_FFFF_FFFF_FFFF, 0x0F0F]
        found = em.near_matches([0b11, None, 0xFFFF_FFFF_FFFF_FFF0], refs, 2)
        self.assertEqual(found, {0: [0]})

    def test_unreadable_bytes(self):
        info = em.describe_bytes(b"not an image")
        self.assertFalse(info["readable"])
        self.assertIsNone(info["dhash"])


class TestBuildFromDirectory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = os.path.join(self.tmp.name, "release")
        self.root = root
        p = {k: _png(_pattern(k)) for k in range(1, 8)}
        small3 = _png(_pattern(3).resize((120, 120), Image.Resampling.LANCZOS))
        hashes = [em.dhash64(_pattern(k)) for k in range(1, 8)]
        for a in range(len(hashes)):
            for b in range(a + 1, len(hashes)):
                self.assertGreater(hamming64(hashes[a], hashes[b]), 2, "test patterns must differ")
        self.assertLessEqual(hamming64(em.dhash64(_pattern(3)), em.dhash64(Image.open(io.BytesIO(small3)))), 2)

        files = {
            "train/ClassA/a1.png": p[1],
            "train/ClassA/a1_copy.png": p[1],
            "train/ClassA/a2.png": p[2],
            "train/ClassA/a3.png": p[3],
            "train/ClassA/a3_small.png": small3,
            "train/ClassA/bad.jpg": b"\xff\xd8 broken",
            "train/ClassA/notes.txt": b"not an image",
            "train/ClassB/b1.png": p[2],
            "train/ClassB/b2.png": p[5],
            "train/ClassB/b3.png": _png(_pattern(6)),
            "train/ClassB/b4.png": p[7],
            "test/ClassA/a4.png": p[4],
            "train/Other/o1.png": p[4],
        }
        for rel, data in files.items():
            path = os.path.join(root, *rel.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(data)

        import hashlib
        self.pv_index = os.path.join(self.tmp.name, "pv.csv")
        _write_reference(self.pv_index, [
            ("Datasets/X/pv_exact.JPG", hashlib.sha256(p[5]).hexdigest(), 0x1234),
            ("Datasets/X/pv_near.JPG", "f" * 64, em.dhash64(_pattern(6).resize((256, 256), Image.Resampling.LANCZOS))),
        ])
        self.assertLessEqual(hamming64(em.dhash64(_pattern(6)), em.dhash64(_pattern(6).resize((256, 256), Image.Resampling.LANCZOS))), 2)
        self.other = os.path.join(self.tmp.name, "other", "v1", "images.csv")
        os.makedirs(os.path.dirname(self.other))
        _write_reference(self.other, [("x/b4_copy.png", hashlib.sha256(p[7]).hexdigest(), 0xABCDEF)])

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self):
        return em.build("toy", em.DirectorySource(self.root), _class_map(), self.pv_index,
                        {"other": self.other}, log=lambda *_: None)

    def test_exclusion_rules(self):
        rows, summary = self._build()
        by_path = {r["image_path"]: r for r in rows}
        reason = {path: r["exclusion_reason"] for path, r in by_path.items()}
        self.assertEqual(reason["train/ClassA/a1.png"], "")
        self.assertEqual(reason["train/ClassA/a1_copy.png"], "duplicate_of:train/ClassA/a1.png")
        self.assertEqual(reason["train/ClassA/a2.png"], "duplicate_conflicting_labels")
        self.assertEqual(reason["train/ClassB/b1.png"], "duplicate_conflicting_labels")
        self.assertEqual(reason["train/ClassA/a3.png"], "")
        self.assertEqual(reason["train/ClassA/a3_small.png"], "duplicate_of:train/ClassA/a3.png")
        self.assertEqual(reason["train/ClassA/bad.jpg"], "unreadable")
        self.assertEqual(reason["train/ClassB/b2.png"], "matches_plantvillage:Datasets/X/pv_exact.JPG")
        self.assertEqual(reason["train/ClassB/b3.png"], "matches_plantvillage:Datasets/X/pv_near.JPG")
        self.assertEqual(reason["test/ClassA/a4.png"], "duplicate_conflicting_labels")
        self.assertEqual(reason["train/ClassB/b4.png"], "")
        self.assertEqual(by_path["train/ClassB/b4.png"]["also_in"], "other:x/b4_copy.png")
        self.assertEqual(by_path["test/ClassA/a4.png"]["source_split"], "test")
        self.assertEqual(by_path["test/ClassA/a4.png"]["duplicate_group"], "test/ClassA/a4.png")
        self.assertNotIn("train/ClassA/notes.txt", by_path)
        self.assertNotIn("train/Other/o1.png", by_path)

        counts = summary["counts"]
        self.assertEqual(counts["images_in_evaluated_classes"], 11)
        self.assertEqual(counts["included"], 3)
        self.assertEqual(counts["excluded"]["by_reason"], {
            "duplicate_conflicting_labels": 3, "duplicate_of": 2,
            "matches_plantvillage": 2, "unreadable": 1,
        })
        self.assertEqual(counts["ignored_non_image_files"], {"ClassA": 1})
        self.assertEqual(counts["images_in_other_classes"], {"Other": 1})
        self.assertEqual(summary["overlap_with_other_test_sets"], {"other": 1})
        classes = {c["class_label"]: c for c in summary["classes"]}
        self.assertEqual((classes[5]["found"], classes[5]["included"]), (7, 2))
        self.assertEqual((classes[7]["found"], classes[7]["included"]), (4, 1))
        self.assertEqual(len(summary["count_mismatches"]), 2)  # the toy class map lists 0 images

    def test_build_is_deterministic(self):
        first, _ = self._build()
        second, _ = self._build()
        self.assertEqual(first, second)

    def test_outputs_are_frozen(self):
        rows, summary = self._build()
        out_dir = os.path.join(self.tmp.name, "out")
        source = em.DirectorySource(self.root).describe()
        written = em.write_outputs(out_dir, "toy", "v1", rows, summary, source, {}, 2)
        with open(written["manifest"], encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.assertEqual(manifest["images_csv"]["rows"], len(rows))
        self.assertEqual(manifest["source"], {"kind": "directory", "note": ""})
        with open(written["images"], "rb") as handle:
            self.assertNotIn(b"\r\n", handle.read())
        with self.assertRaises(FileExistsError):
            em.write_outputs(out_dir, "toy", "v1", rows, summary, source, {}, 2)


class _FakeGitHub:
    def __init__(self, commit, files):
        self.commit = commit
        self.files = files
        self.urls = []

    def __call__(self, url, accept=None):
        self.urls.append(url)
        base = "https://api.github.com/repos/o/r/git/trees/"
        if url == base + self.commit:
            return json.dumps({"tree": [{"path": "data", "type": "tree", "sha": "t1"}], "truncated": False}).encode()
        if url == base + "t1":
            return json.dumps({"tree": [{"path": "Field PV", "type": "tree", "sha": "t2"}], "truncated": False}).encode()
        if url == base + "t2?recursive=1":
            tree = [{"path": "ClassA", "type": "tree", "sha": "t3"}]
            tree += [{"path": p, "type": "blob", "sha": em.git_blob_sha1(d)} for p, d in self.files.items()]
            return json.dumps({"tree": tree, "truncated": False}).encode()
        raw = f"https://raw.githubusercontent.com/o/r/{self.commit}/data/Field%20PV/"
        if url.startswith(raw):
            from urllib.parse import unquote
            return self.served(unquote(url[len(raw):]))
        raise AssertionError(f"unexpected URL {url}")

    def served(self, path):
        return self.files[path]


class TestGitHubSource(unittest.TestCase):
    COMMIT = "a" * 40

    def test_requires_a_pinned_commit(self):
        with self.assertRaises(ValueError):
            em.GitHubSource("o/r", "master")

    def test_lists_and_reads_through_the_prefix(self):
        files = {"ClassA/x,1.png": _png(_pattern(1)), "ClassA/y.png": _png(_pattern(2))}
        fake = _FakeGitHub(self.COMMIT, files)
        source = em.GitHubSource("o/r", self.COMMIT, "data/Field PV", fetch=fake)
        rows, summary = em.build("toy", source, _class_map(mapped={5: "ClassA"}), None, log=lambda *_: None)
        self.assertEqual([r["image_path"] for r in rows], ["ClassA/x,1.png", "ClassA/y.png"])
        self.assertEqual(summary["counts"]["included"], 2)
        self.assertEqual(source.describe()["commit"], self.COMMIT)
        self.assertTrue(any("x%2C1.png" in u for u in fake.urls))

    def test_tampered_content_is_rejected(self):
        files = {"ClassA/x.png": _png(_pattern(1))}
        fake = _FakeGitHub(self.COMMIT, files)
        fake.served = lambda path: _png(_pattern(2))
        source = em.GitHubSource("o/r", self.COMMIT, "data/Field PV", fetch=fake)
        with self.assertRaises(ValueError):
            em.build("toy", source, _class_map(mapped={5: "ClassA"}), None, log=lambda *_: None)


if __name__ == "__main__":
    unittest.main()
