import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src import data_v2 as dv
from src import train_v2 as tr
from src import transforms_v2 as tv

SIZE = 16


def tiny_model(cfg):
    return nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 15),
    )


class RunnerFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.img_root = os.path.join(self.tmp, "images")
        rng = np.random.default_rng(0)
        records = []
        for label in range(15):
            for i in range(3):
                rel = f"Datasets/c{label}/{i}.png"
                path = os.path.join(self.img_root, f"c{label}", f"{i}.png")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                colour = rng.integers(0, 255, size=(20, 20, 3), dtype=np.uint8)
                Image.fromarray(colour).save(path)
                records.append(dv.Record("plantvillage", rel, label, f"leaf{label}-{i}"))
        self.records = records

    def datasets(self):
        train = dv.ManifestDataset(self.records, tv.train_transform_c0(SIZE), root=self.img_root)
        evals = {
            "pv_val": dv.ManifestDataset(self.records[::2], tv.eval_transform(SIZE), root=self.img_root),
            "pv_test": dv.ManifestDataset(self.records[1::2], tv.eval_transform(SIZE), root=self.img_root),
        }
        info = dv.ManifestInfo("plantvillage", "test", "x.csv", "ab" * 32, len(self.records[1::2]))
        return train, evals, {"pv_test": info}

    def cfg(self, **kw):
        base = dict(model="resnet50", seed=41, lr=1e-2, epochs=3, batch_size=8, image_size=SIZE,
                    num_workers=0, pretrained=False, smoke=True)
        base.update(kw)
        return tr.RunConfig(**base)

    def start(self, cfg, out_root, **kw):
        train, evals, manifests = self.datasets()
        return tr.train_run(cfg, train, evals, out_root, manifests, model_fn=tiny_model,
                            log=lambda *_: None, **kw)


class TestTrainRunner(RunnerFixture):
    def test_complete_run_writes_record_outputs_and_checkpoint(self):
        out = os.path.join(self.tmp, "out")
        record = self.start(self.cfg(), out)
        folder = tr.run_dir(out, self.cfg())
        self.assertTrue(folder.endswith(os.path.join("smoke", "smoke-C0-resnet50-s41-lr1e-2")))
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["kind"], "smoke")
        self.assertEqual(len(record["history"]), 3)
        for key in ("train_loss", "val_loss", "val_acc", "lr_end", "seconds"):
            self.assertIn(key, record["history"][0])
        for key in ("config", "model", "environment", "code", "manifests", "loss", "optimiser",
                    "checkpoint", "evaluation", "train_seconds", "transforms"):
            self.assertIn(key, record)
        self.assertEqual(record["model"]["weight_id"], "resnet50.tv2_in1k")
        self.assertIn("clean_tree", record["code"])
        ckpt = os.path.join(folder, record["checkpoint"]["path"])
        self.assertEqual(dv.sha256_file(ckpt), record["checkpoint"]["sha256"])
        self.assertFalse(os.path.exists(os.path.join(folder, "checkpoint_last.pt")))
        with open(os.path.join(folder, "run_record.json"), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["status"], "complete")

        out_npz = np.load(os.path.join(folder, "outputs", "pv_test.npz"))
        self.assertEqual(out_npz["logits"].shape, (len(self.records[1::2]), 15))
        self.assertEqual(list(out_npz["paths"]), [r.path for r in self.records[1::2]])
        self.assertEqual(str(out_npz["manifest_sha256"]), "ab" * 32)
        self.assertIn("macro_f1", record["evaluation"]["pv_test"])

    def test_completed_run_is_never_overwritten(self):
        out = os.path.join(self.tmp, "out")
        self.start(self.cfg(epochs=1), out)
        with self.assertRaises(tr.RunExistsError):
            self.start(self.cfg(epochs=1), out)

    def test_interrupted_run_resumes_to_the_same_final_state(self):
        straight_root = os.path.join(self.tmp, "straight")
        resumed_root = os.path.join(self.tmp, "resumed")
        straight = self.start(self.cfg(), straight_root)
        partial = self.start(self.cfg(), resumed_root, stop_after_epochs=1)
        self.assertEqual(partial["status"], "running")
        self.assertTrue(os.path.isfile(os.path.join(tr.run_dir(resumed_root, self.cfg()), "checkpoint_last.pt")))
        resumed = self.start(self.cfg(), resumed_root)
        self.assertEqual(len(resumed["resumes"]), 1)

        strip = lambda h: [{k: v for k, v in e.items() if k != "seconds"} for e in h]
        self.assertEqual(strip(straight["history"]), strip(resumed["history"]))
        a = torch.load(os.path.join(tr.run_dir(straight_root, self.cfg()), "checkpoint_final.pt"))
        b = torch.load(os.path.join(tr.run_dir(resumed_root, self.cfg()), "checkpoint_final.pt"))
        for key in a["model"]:
            self.assertTrue(torch.equal(a["model"][key], b["model"][key]), key)
        la = np.load(os.path.join(tr.run_dir(straight_root, self.cfg()), "outputs", "pv_test.npz"))["logits"]
        lb = np.load(os.path.join(tr.run_dir(resumed_root, self.cfg()), "outputs", "pv_test.npz"))["logits"]
        self.assertTrue(np.array_equal(la, lb))

    def test_resume_with_a_different_configuration_is_refused(self):
        out = os.path.join(self.tmp, "out")
        self.start(self.cfg(), out, stop_after_epochs=1)
        with self.assertRaises(tr.ConfigMismatchError):
            self.start(self.cfg(weight_decay=5e-2), out)

    def test_learning_rate_check_runs_keep_their_own_folder(self):
        out = os.path.join(self.tmp, "out")
        cfg = self.cfg(smoke=False, lr_check=True, epochs=1, eval_sets=("pv_val",))
        train, evals, manifests = self.datasets()
        record = tr.train_run(cfg, train, {"pv_val": evals["pv_val"]}, out, manifests,
                              model_fn=tiny_model, log=lambda *_: None)
        self.assertEqual(record["kind"], "lrcheck")
        self.assertEqual(list(record["evaluation"]), ["pv_val"])
        self.assertTrue(tr.run_dir(out, cfg).endswith(os.path.join("lrcheck", "lrcheck-C0-resnet50-s41-lr1e-2")))

    def test_diverged_run_is_recorded_as_failed_and_not_rerun(self):
        out = os.path.join(self.tmp, "out")
        cfg = self.cfg(epochs=2)
        with mock.patch.object(tr, "_train_one_epoch", side_effect=FloatingPointError("Non-finite training loss: nan")):
            with self.assertRaises(FloatingPointError):
                self.start(cfg, out)
        record = tr.read_record(tr.run_dir(out, cfg))
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["failed_in_epoch"], 1)
        self.assertTrue(tr.is_finished(tr.run_dir(out, cfg)))
        with self.assertRaises(tr.RunExistsError):
            self.start(cfg, out)

    def test_different_seeds_give_different_runs(self):
        out = os.path.join(self.tmp, "out")
        a = self.start(self.cfg(epochs=1, seed=41), out)
        b = self.start(self.cfg(epochs=1, seed=42), out)
        self.assertNotEqual(a["history"][0]["train_loss"], b["history"][0]["train_loss"])


class TestRunnerPieces(unittest.TestCase):
    def test_identifiers_and_folders(self):
        exp = tr.RunConfig(model="ViT-Small", seed=42, lr=1e-4)
        smoke = tr.RunConfig(model="vit_small", seed=42, lr=1e-4, smoke=True, max_per_class=4)
        self.assertEqual(exp.run_id, "C0-vit_small-s42-lr1e-4")
        self.assertEqual(smoke.run_id, "smoke-C0-vit_small-s42-lr1e-4")
        self.assertIn(os.path.join("runs", "C0-vit_small-s42-lr1e-4"), tr.run_dir("root", exp))
        self.assertIn(os.path.join("smoke", "smoke-C0-vit_small-s42-lr1e-4"), tr.run_dir("root", smoke))

    def test_learning_rates_in_identifiers(self):
        self.assertEqual(tr.format_lr(3e-5), "3e-5")
        self.assertEqual(tr.format_lr(1e-4), "1e-4")
        self.assertEqual(tr.format_lr(3e-4), "3e-4")
        self.assertEqual(tr.format_lr(2.5e-4), "2.5e-4")
        ids = {tr.RunConfig(model="resnet50", seed=41, lr=v, lr_check=True, eval_sets=("pv_val",)).run_id
               for v in (3e-5, 1e-4, 3e-4)}
        self.assertEqual(len(ids), 3)

    def test_invalid_configurations_rejected(self):
        with self.assertRaises(ValueError):
            tr.RunConfig(model="resnet50", seed=41, lr=1e-4, lr_check=True)       # external sets in a check
        with self.assertRaises(ValueError):
            tr.RunConfig(model="resnet50", seed=41, lr=1e-4, lr_check=True, smoke=True,
                         eval_sets=("pv_val",))
        with self.assertRaises(ValueError):
            tr.RunConfig(model="resnet50", seed=41, lr=1e-4, max_per_class=5)   # subset outside smoke
        with self.assertRaises(ValueError):
            tr.RunConfig(model="resnet50", seed=41, lr=1e-4, condition="C4")    # no such condition
        with self.assertRaises(ValueError):
            tr.RunConfig(model="efficientnet_b0", seed=41, lr=1e-4, condition="C3")   # C3: core models only
        with self.assertRaises(ValueError):
            tr.RunConfig(model="resnet50", seed=41, lr=1e-4, condition="C3",
                         extra={"c3": {"version": "other"}})                    # a different C3 definition
        with self.assertRaises(ValueError):
            tr.RunConfig(model="resnet50", seed=41, lr=1e-4, condition="C2", extra={"c3": {}})
        with self.assertRaises(ValueError):
            tr.RunConfig(model="resnet50", seed=41, lr=1e-4, eval_sets=("plantwild",))
        with self.assertRaises(ValueError):
            tr.RunConfig(model="resnet18", seed=41, lr=1e-4)

    def test_schedule_warms_up_then_decays_to_zero(self):
        f = tr.lr_lambda(warmup_steps=10, total_steps=110)
        self.assertAlmostEqual(f(0), 0.1)
        self.assertAlmostEqual(f(9), 1.0)
        self.assertAlmostEqual(f(10), 1.0)
        self.assertAlmostEqual(f(60), 0.5)
        self.assertAlmostEqual(f(110), 0.0)

    def test_class_weights_are_inverse_frequency(self):
        w = tr.class_weights([0, 0, 0, 1], num_classes=3)
        self.assertAlmostEqual(float(w[0]), 4 / (2 * 3))
        self.assertAlmostEqual(float(w[1]), 4 / (2 * 1))
        self.assertEqual(float(w[2]), 0.0)

    def test_subset_is_deterministic_and_capped(self):
        recs = [dv.Record("plantvillage", f"Datasets/a/{i}.jpg", i % 3, str(i)) for i in range(30)]
        a = tr.subset_per_class(recs, 4)
        self.assertEqual(a, tr.subset_per_class(list(reversed(recs)), 4))
        self.assertEqual(len(a), 12)
        self.assertEqual(tr.subset_per_class(recs, 0), recs)

    def test_missing_image_folder_reported_by_the_command_line(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        env = {"PDD_PLANTVILLAGE_ROOT": tmp}
        old = {k: os.environ.get(k) for k in ("PDD_PLANTVILLAGE_ROOT", "PDD_FIELD_PV_ROOT")}
        os.environ.update(env)
        os.environ.pop("PDD_FIELD_PV_ROOT", None)
        try:
            code = tr.main(["--models", "resnet50", "--seeds", "41", "--lr", "1e-4", "--smoke",
                            "--max-per-class", "1", "--epochs", "1", "--eval-sets", "pv_test,field_pv",
                            "--out-root", tmp])
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(code, 2)
        self.assertFalse(os.path.exists(os.path.join(tmp, "smoke")))


if __name__ == "__main__":
    unittest.main()
