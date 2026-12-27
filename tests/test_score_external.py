import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from src import data_v2 as dv
from src import score_external as se


def _write_run(root, model, seed, wrong_external=0.0, rng=None):
    """A fake completed C0 run whose outputs cover the real frozen manifests."""
    rng = rng or np.random.default_rng(seed)
    run_id = f"C0-{model}-s{seed}-lr1e-4"
    folder = os.path.join(root, run_id)
    os.makedirs(os.path.join(folder, "outputs"))
    sets = {"pv_test": dv.load_split_v2("test"), "plantdoc": dv.load_external("plantdoc"),
            "field_pv": dv.load_external("field_pv")}
    evaluation = {}
    for name, (records, info) in sets.items():
        labels = np.array([r.label for r in records])
        preds = labels.copy()
        if name != "pv_test" and wrong_external:
            flip = rng.random(len(labels)) < wrong_external
            preds[flip] = (labels[flip] + 1) % 15
        logits = np.zeros((len(labels), 15), np.float32)
        logits[np.arange(len(labels)), preds] = 5.0
        npz = os.path.join(folder, "outputs", f"{name}.npz")
        np.savez_compressed(npz, logits=logits,
                            labels=labels.astype(np.int16), paths=np.array([r.path for r in records]),
                            manifest_sha256=np.array(info.sha256), run_id=np.array(run_id))
        evaluation[name] = {"outputs": f"outputs/{name}.npz", "outputs_sha256": dv.sha256_file(npz)}
    with open(os.path.join(folder, "run_record.json"), "w") as handle:
        json.dump({"run_id": run_id, "kind": "experiment", "status": "complete",
                   "config": {"model": model, "seed": seed, "condition": "C0"},
                   "evaluation": evaluation}, handle)


class TestScoreExternal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_perfect_model_has_no_gap_and_rules_are_applied(self):
        for seed in (41, 42):
            _write_run(self.tmp, "resnet50", seed)
        result = se.score(se.load_runs(self.tmp, "C0"), min_support=5, n_resamples=20)
        main = {(e["dataset"], e["space"]): e for e in result["summary"] if e["variant"] == "dec014"}
        pd_ = main[("plantdoc", "full")]
        self.assertEqual(len(pd_["classes"]), 12)                 # Spider Mites (2 images) not scored
        self.assertNotIn(11, pd_["classes"])
        self.assertEqual(pd_["n_target"], 1015)                   # 1,021 minus the 6 of DEC-014
        self.assertEqual(main[("field_pv", "full")]["n_target"], 221)
        self.assertEqual(len(main[("field_pv", "full")]["classes"]), 15)
        self.assertAlmostEqual(pd_["target_macro_f1_mean"], 1.0)
        self.assertAlmostEqual(pd_["gap_macro_f1_mean"], 0.0)
        self.assertEqual(pd_["gap_macro_f1_ci"], [0.0, 0.0])
        no_shared = [e for e in result["summary"] if e["variant"] == "no_shared" and e["dataset"] == "field_pv"]
        self.assertEqual(no_shared[0]["n_target"], 227 - 23)

    def test_errors_on_external_sets_open_a_gap(self):
        rng = np.random.default_rng(0)
        for seed in (41, 42, 43):
            _write_run(self.tmp, "vit_small", seed, wrong_external=0.4, rng=rng)
        result = se.score(se.load_runs(self.tmp, "C0"), min_support=5, n_resamples=50)
        e = next(e for e in result["summary"]
                 if e["variant"] == "dec014" and e["dataset"] == "field_pv" and e["space"] == "full")
        self.assertGreater(e["gap_macro_f1_mean"], 0.25)
        low, high = e["gap_macro_f1_ci"]
        self.assertLess(low, e["gap_macro_f1_mean"])
        self.assertGreater(high, e["gap_macro_f1_mean"])
        self.assertGreater(e["target_macro_f1_sd"], 0.0)
        out = os.path.join(self.tmp, "out")
        se.write_outputs(result, out, {"condition": "C0"})
        for name in ("scores.json", "gap_table.csv", "per_class.csv"):
            self.assertTrue(os.path.isfile(os.path.join(out, name)))

    def test_outputs_from_another_manifest_are_refused(self):
        _write_run(self.tmp, "resnet50", 41)
        npz = os.path.join(self.tmp, "C0-resnet50-s41-lr1e-4", "outputs", "field_pv.npz")
        with np.load(npz) as z:
            data = dict(z)
        data["manifest_sha256"] = np.array("0" * 64)
        np.savez_compressed(npz, **data)
        with self.assertRaises(ValueError):
            se.score(se.load_runs(self.tmp, "C0"), min_support=5, n_resamples=0)

    def test_outputs_must_match_the_record_hash_and_run(self):
        # Another seed's predictions pass the manifest check but not these two.
        _write_run(self.tmp, "resnet50", 41)
        _write_run(self.tmp, "resnet50", 42)
        se.load_runs(self.tmp, "C0")
        a = os.path.join(self.tmp, "C0-resnet50-s41-lr1e-4", "outputs", "plantdoc.npz")
        b = os.path.join(self.tmp, "C0-resnet50-s42-lr1e-4", "outputs", "plantdoc.npz")
        shutil.copyfile(b, a)
        with self.assertRaisesRegex(ValueError, "hash"):
            se.load_runs(self.tmp, "C0")
        # Same bytes as recorded, but the archive names another run.
        record_path = os.path.join(self.tmp, "C0-resnet50-s41-lr1e-4", "run_record.json")
        with open(record_path) as handle:
            record = json.load(handle)
        record["evaluation"]["plantdoc"]["outputs_sha256"] = dv.sha256_file(a)
        with open(record_path, "w") as handle:
            json.dump(record, handle)
        with self.assertRaisesRegex(ValueError, "belong to run"):
            se.load_runs(self.tmp, "C0")


if __name__ == "__main__":
    unittest.main()
