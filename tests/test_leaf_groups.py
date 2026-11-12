import random
import unittest

from src import leaf_groups as lg


_UUID = "00000000-0000-0000-0000-{:012d}"


class _Factory:
    """Builds synthetic image records with unique hashes."""

    def __init__(self):
        self.count = 0
        self.rng = random.Random(1234)

    def make(self, folder, capture, sha=None, dhash=None):
        self.count += 1
        return {
            "image_path": f"Datasets/{folder}/{_UUID.format(self.count)}___{capture}.JPG",
            "sha256": sha or f"sha-{self.count:06d}",
            "dhash": self.rng.getrandbits(64) if dhash is None else dhash,
        }


def _sorted(records):
    return sorted(records, key=lambda r: r["image_path"])


class TestParsing(unittest.TestCase):
    def test_capture_id_strips_uuid_and_extension(self):
        path = "Datasets/Potato___Early_blight/c42b5e69-2673-42ef-8e14-a785fea3aad6___RS_Early.B 9107.JPG"
        self.assertEqual(lg.capture_id_from_path(path), "RS_Early.B 9107")

    def test_parse_plain_series(self):
        parsed = lg.parse_capture("UF.GRC_YLCV_Lab 01251")
        self.assertEqual((parsed["series"], parsed["number"], parsed["number_text"], parsed["rest"]),
                         ("uf.grc_ylcv_lab", 1251, "01251", ""))

    def test_parse_explicit_leaf_with_repeat_and_day(self):
        parsed = lg.parse_capture("GHLB_PS Leaf 17.1 Day 9")
        self.assertEqual((parsed["series"], parsed["number"], parsed["rest"]), ("ghlb_ps leaf", 17, ".1 day 9"))

    def test_unstructured_name_is_not_parsed(self):
        self.assertIsNone(lg.parse_capture("CG1"))
        self.assertIsNone(lg.parse_capture("bell-pepper-plant-61726"))


class TestUpstreamLookup(unittest.TestCase):
    def setUp(self):
        self.leaf_map = {
            "rs_hl 100": ["Potato___healthy:::7.0", "Tomato___healthy:::3.0"],
            "com.g_fl 0004": ["Tomato___Target_Spot:::12.0"],
        }

    def test_value_is_filtered_by_class(self):
        parsed = lg.parse_capture("RS_HL 100")
        self.assertEqual(lg.lookup_upstream_leaf(self.leaf_map, "Tomato___healthy", "RS_HL 100", parsed),
                         ("3.0", "upstream_leaf_map"))
        self.assertEqual(lg.lookup_upstream_leaf(self.leaf_map, "Potato___healthy", "RS_HL 100", parsed),
                         ("7.0", "upstream_leaf_map"))

    def test_target_spot_alias(self):
        parsed = lg.parse_capture("Com.G_TgS_FL 0004")
        self.assertEqual(lg.lookup_upstream_leaf(self.leaf_map, "Tomato___Target_Spot", "Com.G_TgS_FL 0004", parsed),
                         ("12.0", "upstream_leaf_map_alias"))

    def test_alias_is_class_specific(self):
        parsed = lg.parse_capture("Com.G_TgS_FL 0004")
        self.assertEqual(lg.lookup_upstream_leaf(self.leaf_map, "Tomato___healthy", "Com.G_TgS_FL 0004", parsed),
                         (None, None))


class TestGrouping(unittest.TestCase):
    def test_sources_and_group_membership(self):
        f = _Factory()
        leaf_map = {
            "rs_early.b 1": ["Potato___Early_blight:::1.0"],
            "rs_early.b 2": ["Potato___Early_blight:::1.0"],
            "rs_early.b 3": ["Potato___Early_blight:::2.0"],
        }
        records = [
            f.make("Potato___Early_blight", "RS_Early.B 1"),
            f.make("Potato___Early_blight", "RS_Early.B 2"),
            f.make("Potato___Early_blight", "RS_Early.B 3"),
            f.make("Tomato_Late_blight", "GHLB2 Leaf 121"),
            f.make("Tomato_Late_blight", "GHLB2 Leaf 121.1"),
            f.make("Tomato_Late_blight", "GHLB Leaf 2 Day 13"),
            f.make("Tomato_Late_blight", "GHLB Leaf 2.4 Day 12"),
            f.make("Tomato_healthy", "CG1"),
        ]
        records += [f.make("Tomato__Tomato_mosaic_virus", f"PSU_CG {2000 + k}") for k in range(60)]
        records = _sorted(records)
        g = lg.assign_groups(records, leaf_map)
        by_capture = {lg.capture_id_from_path(r["image_path"]): i for i, r in enumerate(records)}

        def gid(capture):
            return g["group_id"][by_capture[capture]]

        self.assertEqual(gid("RS_Early.B 1"), gid("RS_Early.B 2"))
        self.assertNotEqual(gid("RS_Early.B 1"), gid("RS_Early.B 3"))
        self.assertEqual(gid("GHLB2 Leaf 121"), gid("GHLB2 Leaf 121.1"))
        self.assertEqual(gid("GHLB Leaf 2 Day 13"), gid("GHLB Leaf 2.4 Day 12"))
        self.assertNotEqual(gid("GHLB2 Leaf 121"), gid("GHLB Leaf 2 Day 13"))
        self.assertEqual(g["image_source"][by_capture["CG1"]], "singleton")
        self.assertEqual(g["image_source"][by_capture["PSU_CG 2010"]], "capture_sequence")
        self.assertEqual(g["sequence_key"][by_capture["PSU_CG 2010"]], ("Tomato__Tomato_mosaic_virus", "psu_cg"))
        self.assertFalse(any(g["exclusion"]))

    def test_stray_image_in_mapped_series_joins_both_neighbours(self):
        f = _Factory()
        leaf_map = {f"rs_erly.b {k}": [f"Tomato___Early_blight:::{k // 4}.0"] for k in range(40) if k != 21}
        records = _sorted([f.make("Tomato_Early_blight", f"RS_Erly.B {k}") for k in range(40)])
        g = lg.assign_groups(records, leaf_map)
        by_num = {lg.parse_capture(lg.capture_id_from_path(r["image_path"]))["number"]: i for i, r in enumerate(records)}
        self.assertEqual(g["image_source"][by_num[21]], "neighbour_of_mapped")
        self.assertEqual(g["group_id"][by_num[21]], g["group_id"][by_num[20]])
        self.assertEqual(g["group_id"][by_num[21]], g["group_id"][by_num[22]])

    def test_misfiled_copy_of_a_leaf_is_excluded(self):
        f = _Factory()
        records = [f.make("Tomato_healthy", f"GH_HL Leaf {k}") for k in range(100, 130)]
        records.append(f.make("Tomato_healthy", "GH_HL Leaf 170.1"))
        records.append(f.make("Tomato_Late_blight", "GH_HL Leaf 170"))
        records = _sorted(records)
        g = lg.assign_groups(records, {})
        misfiled = next(i for i, r in enumerate(records) if "Tomato_Late_blight" in r["image_path"])
        kept = next(i for i, r in enumerate(records) if r["image_path"].endswith("GH_HL Leaf 170.1.JPG"))
        self.assertEqual(g["exclusion"][misfiled], "label_conflict_same_leaf_in:Tomato_healthy")
        self.assertEqual(g["exclusion"][kept], "")
        self.assertEqual(g["group_id"][misfiled], g["group_id"][kept])
        self.assertTrue(any(flag.startswith("label_conflict") for flag in g["flags"]))

    def test_exact_duplicates_keep_one_copy(self):
        f = _Factory()
        records = _sorted([
            f.make("Tomato_healthy", "CGa", sha="same"),
            f.make("Tomato_healthy", "CGb", sha="same"),
            f.make("Tomato_healthy", "CGc"),
        ])
        g = lg.assign_groups(records, {})
        self.assertEqual(g["exclusion"][0], "")
        self.assertTrue(g["exclusion"][1].startswith("exact_duplicate_of:"))
        self.assertEqual(g["group_id"][0], g["group_id"][1])
        self.assertNotEqual(g["group_id"][0], g["group_id"][2])

    def test_exact_duplicates_with_conflicting_labels_are_all_excluded(self):
        f = _Factory()
        records = _sorted([
            f.make("Potato___Early_blight", "web a", sha="same"),
            f.make("Potato___Late_blight", "web b", sha="same"),
        ])
        g = lg.assign_groups(records, {})
        self.assertEqual(set(g["exclusion"]), {"exact_duplicate_conflicting_labels"})

    def test_near_duplicates_share_a_group(self):
        f = _Factory()
        base = 0x0F0F0F0F0F0F0F0F
        records = _sorted([
            f.make("Tomato_healthy", "CGa", dhash=base),
            f.make("Tomato_healthy", "CGb", dhash=base ^ 0b11),
            f.make("Tomato_healthy", "CGc", dhash=base ^ 0b111),
        ])
        g = lg.assign_groups(records, {})
        self.assertEqual(g["group_id"][0], g["group_id"][1])
        # a and c differ by 3 bits, but b links them (2 bits to a, 1 bit to c)
        self.assertEqual(g["group_id"][0], g["group_id"][2])

    def test_partly_mapped_series_is_rejected(self):
        f = _Factory()
        leaf_map = {f"psu_cg {k}": ["Tomato___Tomato_mosaic_virus:::1.0"] for k in range(10)}
        records = _sorted([f.make("Tomato__Tomato_mosaic_virus", f"PSU_CG {k}") for k in range(100)])
        with self.assertRaises(NotImplementedError):
            lg.assign_groups(records, leaf_map)


class TestNearDuplicatePairs(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = random.Random(7)
        values = [rng.getrandbits(64) for _ in range(300)]
        values += [values[10] ^ 0b1, values[20] ^ (1 << 40), values[30] ^ ((1 << 5) | (1 << 60)), values[40] ^ 0b111]
        expected = sorted(
            (a, b)
            for a in range(len(values))
            for b in range(a + 1, len(values))
            if lg.hamming64(values[a], values[b]) <= 2
        )
        self.assertEqual(lg.near_duplicate_pairs(values, max_distance=2), expected)
        self.assertEqual(len(expected), 3)


class TestSplitting(unittest.TestCase):
    def test_sequence_layout_has_two_gaps(self):
        layout = lg.segment_sequence(200, lg.DEFAULT_FRACTIONS, gap=20, rng=random.Random(1))
        self.assertEqual(len(layout), 200)
        self.assertEqual(layout.count("gap"), 40)
        self.assertEqual(layout.count("val"), 24)
        self.assertEqual(layout.count("test"), 24)
        self.assertEqual(layout.count("train"), 112)
        # each partition is one contiguous run
        runs = [name for k, name in enumerate(layout) if k == 0 or layout[k - 1] != name]
        self.assertEqual(sorted(runs), ["gap", "gap", "test", "train", "val"])

    def test_short_sequence_goes_to_train(self):
        self.assertEqual(set(lg.segment_sequence(60, lg.DEFAULT_FRACTIONS, gap=20, rng=random.Random(1))), {"train"})

    def _dataset(self):
        f = _Factory()
        leaf_map = {}
        records = []
        for leaf in range(120):
            for shot in range(4):
                number = leaf * 4 + shot
                leaf_map[f"rs_early.b {number}"] = [f"Potato___Early_blight:::{leaf}.0"]
                records.append(f.make("Potato___Early_blight", f"RS_Early.B {number}"))
        records += [f.make("Tomato__Tomato_mosaic_virus", f"PSU_CG {k}") for k in range(300)]
        records += [f.make("Tomato_Late_blight", f"GHLB2 Leaf {k}") for k in range(80)]
        records += [f.make("Tomato_Late_blight", f"GHLB2 Leaf {k}.1") for k in range(0, 80, 2)]
        return _sorted(records), leaf_map

    def test_no_leaf_is_split_and_result_is_deterministic(self):
        records, leaf_map = self._dataset()
        classes = [lg.folder_from_path(r["image_path"]) for r in records]
        g = lg.assign_groups(records, leaf_map)
        split = lg.assign_splits(records, g, classes, seed=42)
        result = lg.check_invariants(records, g, split)
        for key, value in result.items():
            if key != "sequence_min_cross_partition_distance":
                self.assertEqual(value, 0, key)
        self.assertGreater(result["sequence_min_cross_partition_distance"], lg.SEQUENCE_GUARD_GAP)

        again = lg.assign_splits(records, lg.assign_groups(records, leaf_map), classes, seed=42)
        self.assertEqual(split, again)
        self.assertNotEqual(split, lg.assign_splits(records, lg.assign_groups(records, leaf_map), classes, seed=43))

    def test_fractions_are_respected_per_class(self):
        records, leaf_map = self._dataset()
        classes = [lg.folder_from_path(r["image_path"]) for r in records]
        g = lg.assign_groups(records, leaf_map)
        split = lg.assign_splits(records, g, classes, seed=42)
        for cls in set(classes):
            kept = [split[i] for i in range(len(records)) if classes[i] == cls and split[i] != "excluded"]
            for name, fraction in lg.DEFAULT_FRACTIONS.items():
                share = kept.count(name) / len(kept)
                self.assertAlmostEqual(share, fraction, delta=0.03, msg=f"{cls} {name}")

    def test_guard_gap_images_are_excluded_with_a_reason(self):
        records, leaf_map = self._dataset()
        classes = [lg.folder_from_path(r["image_path"]) for r in records]
        g = lg.assign_groups(records, leaf_map)
        split = lg.assign_splits(records, g, classes, seed=42)
        gap_images = [i for i in range(len(records)) if g["exclusion"][i] == "sequence_guard_gap"]
        self.assertEqual(len(gap_images), 2 * lg.SEQUENCE_GUARD_GAP)
        self.assertTrue(all(split[i] == "excluded" for i in gap_images))


if __name__ == "__main__":
    unittest.main()
