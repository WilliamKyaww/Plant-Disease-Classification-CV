import importlib.util
import os
import shutil
import tempfile
import unittest

from src.utils import PROJECT_ROOT


def _load_entry():
    path = os.path.join(PROJECT_ROOT, "kaggle_kernels", "train_v2", "run_v2.py")
    spec = importlib.util.spec_from_file_location("run_v2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestKaggleEntry(unittest.TestCase):
    """The attached datasets share folder names; the finders must pick the right one."""

    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base)
        # Leaf masks: same class folders as PlantVillage, PNG files, masks.csv at the top.
        m = os.path.join(self.base, "pdd-leaf-masks-v1", "Pepper__bell___healthy")
        os.makedirs(m)
        open(os.path.join(m, "a.png"), "w").close()
        open(os.path.join(self.base, "pdd-leaf-masks-v1", "masks.csv"), "w").close()
        # PlantVillage photos.
        p = os.path.join(self.base, "pdd-plantvillage-15class", "Pepper__bell___healthy")
        os.makedirs(p)
        open(os.path.join(p, "a.JPG"), "w").close()
        # Backgrounds and an earlier run's output that also holds a manifest.csv.
        os.makedirs(os.path.join(self.base, "pdd-backgrounds-v1", "images"))
        open(os.path.join(self.base, "pdd-backgrounds-v1", "manifest.csv"), "w").close()
        os.makedirs(os.path.join(self.base, "pdd-train-v2", "other"))
        open(os.path.join(self.base, "pdd-train-v2", "other", "manifest.csv"), "w").close()
        self.entry = _load_entry()

    def test_plantvillage_is_the_folder_with_photos(self):
        self.assertEqual(self.entry.find_plantvillage(self.base),
                         os.path.join(self.base, "pdd-plantvillage-15class"))

    def test_masks_and_backgrounds_found_by_name(self):
        self.assertEqual(self.entry.find_dataset_file("masks.csv", "leaf-masks", self.base),
                         os.path.join(self.base, "pdd-leaf-masks-v1"))
        self.assertEqual(self.entry.find_dataset_file("manifest.csv", "backgrounds", self.base),
                         os.path.join(self.base, "pdd-backgrounds-v1"))

    def test_missing_dataset_gives_none(self):
        self.assertIsNone(self.entry.find_dataset_file("masks.csv", "no-such", self.base))

    def test_external_sets_are_staged_only_when_a_command_scores_them(self):
        smoke = ["--smoke", "--condition", "C3", "--eval-sets", "pv_val"]
        full = ["--condition", "C3", "--seeds", "41,42,43"]               # runner default: all four sets
        check = ["--lr-check", "--condition", "C0"]                       # default: PlantVillage validation
        self.assertFalse(self.entry.needs_external([[smoke], [smoke]]))
        self.assertFalse(self.entry.needs_external([[check]]))
        self.assertTrue(self.entry.needs_external([[smoke], [full]]))
        self.assertTrue(self.entry.needs_external([[["--eval-sets", "pv_val,field_pv"]]]))

    def test_time_budget_stops_a_lane_between_runs(self):
        h = 3600
        should = self.entry.should_start
        self.assertTrue(should(0.4 * h, [], budget_s=11 * h, first_estimate_s=1.9 * h))
        self.assertTrue(should(9.0 * h, [1.7 * h, 1.8 * h], budget_s=11 * h))       # ends at 10.8 h
        self.assertFalse(should(9.5 * h, [1.6 * h, 1.8 * h], budget_s=11 * h))      # would end at 11.3 h
        self.assertFalse(should(9.5 * h, [], budget_s=11 * h, first_estimate_s=1.9 * h))

    def test_c3_lanes_cover_every_model_and_seed_once(self):
        runs = [(c[c.index("--models") + 1], c[c.index("--seeds") + 1], c[c.index("--condition") + 1])
                for lane in self.entry.LANES for c in lane]
        if {r[2] for r in runs} == {"C3"}:
            self.assertEqual(sorted(runs), sorted({(m, s, "C3") for m in ("resnet50", "convnext_tiny", "vit_small",
                                                                          "swin_tiny") for s in ("41", "42", "43")}))
            self.assertTrue(self.entry.needs_external(self.entry.LANES))
            self.assertTrue(self.entry.needs_leaf_assets(self.entry.LANES))

    def test_c3_needs_masks_and_backgrounds(self):
        for condition in ("C2", "A-BR", "A-LR", "C3"):
            self.assertTrue(self.entry.needs_leaf_assets([[["--condition", condition]]]), condition)
        self.assertFalse(self.entry.needs_leaf_assets([[["--condition", "C1"]], [["--condition", "C0"]]]))


class TestStressEntry(unittest.TestCase):
    """The stress-test entry finds one run folder per condition and refuses gaps."""

    def setUp(self):
        import json
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base)
        for cond in ("C0", "C1"):
            d = os.path.join(self.base, f"pdd-{cond.lower()}-checkpoints", f"{cond}-m-s41")
            os.makedirs(d)
            with open(os.path.join(d, "run_record.json"), "w") as h:
                json.dump({"kind": "experiment", "config": {"condition": cond}}, h)
        path = os.path.join(PROJECT_ROOT, "kaggle_kernels", "stress", "run_stress.py")
        spec = importlib.util.spec_from_file_location("run_stress", path)
        self.entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.entry)

    def test_one_root_per_condition(self):
        roots = self.entry.run_roots(["C0", "C1"], self.base)
        self.assertEqual(roots["C1"], os.path.join(self.base, "pdd-c1-checkpoints"))

    def test_missing_condition_stops(self):
        with self.assertRaises(SystemExit):
            self.entry.run_roots(["C0", "C2"], self.base)


if __name__ == "__main__":
    unittest.main()
