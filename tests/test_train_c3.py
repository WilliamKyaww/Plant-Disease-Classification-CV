"""The v2 runner with condition C3 (tasks 5.08, 5.09; C3 review findings 2 to 4)."""
import json
import os
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

from src import c3
from src import data_v2 as dv
from src import robustness
from src import train_v2 as tr
from tests.test_train_v2 import RunnerFixture, tiny_model


class TinyBackbone(nn.Module):
    """A timm-like model: forward_intermediates, forward_head and get_classifier."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU())
        self.stage1 = nn.Sequential(nn.Conv2d(4, 6, 3, stride=2, padding=1), nn.ReLU())
        self.stage2 = nn.Conv2d(6, 8, 3, stride=2, padding=1)         # signed features
        self.fc = nn.Linear(8, 15)

    def forward_head(self, x):
        return self.fc(x.mean(dim=(2, 3)))

    def forward(self, x):
        return self.forward_head(self.stage2(self.stage1(self.stem(x))))

    def forward_intermediates(self, x, indices, norm=False, stop_early=False, output_fmt="NCHW",
                              intermediates_only=False):
        feats, x = [], self.stem(x)
        for i, stage in enumerate((self.stage1, self.stage2), start=1):
            x = stage(x)
            if i in indices:
                feats.append(x)
        return x, feats

    def get_classifier(self):
        return self.fc


TINY = c3.Layers(1, 2, "stage1", "stage2", 6, 8)


def tiny_c3(cfg):
    return c3.C3Model(TinyBackbone(), TINY)


class TestC3Runner(RunnerFixture):
    def c3cfg(self, **kw):
        return self.cfg(condition="C3", **kw)

    def run_c3(self, out_root, **kw):
        cfg = kw.pop("cfg", None) or self.c3cfg()
        train, evals, manifests = self.datasets()
        return tr.train_run(cfg, train, evals, out_root, manifests, model_fn=kw.pop("model_fn", tiny_c3),
                            log=lambda *_: None, **kw)

    def test_record_holds_the_specification_and_every_loss_part(self):
        out = os.path.join(self.tmp, "out")
        record = self.run_c3(out)
        folder = tr.run_dir(out, self.c3cfg())
        self.assertTrue(folder.endswith(os.path.join("smoke", "smoke-C3-resnet50-s41-lr1e-2")))
        self.assertEqual(record["config"]["extra"]["c3"], c3.spec("resnet50"))
        self.assertEqual(record["loss_extra"]["species"]["train_crop_counts"],
                         {"pepper": 6, "potato": 9, "tomato": 30})
        self.assertEqual(record["loss_extra"]["orthogonal"]["weight"], 0.1)
        self.assertLess(record["c3"]["forward_check_max_abs_diff"], 1e-6)
        self.assertGreater(record["model"]["training_parameters"], record["model"]["parameters"])
        for epoch in record["history"]:
            for key in ("train_disease_loss", "train_species_loss", "train_coc_loss", "train_total_loss",
                        "train_species_acc", "coc_max_abs_cosine", "coc_mean_abs_cosine",
                        "coc_valid_channels", "coc_degenerate_images", "skipped_steps", "val_loss"):
                self.assertIn(key, epoch)
            self.assertAlmostEqual(epoch["train_loss"], epoch["train_total_loss"], places=5)
            self.assertAlmostEqual(epoch["train_total_loss"], epoch["train_disease_loss"]
                                   + 1.0 * epoch["train_species_loss"] + 0.1 * epoch["train_coc_loss"], places=5)
            self.assertGreaterEqual(epoch["coc_max_abs_cosine"], epoch["coc_mean_abs_cosine"])
        # Smoke run: each weighted term reaches the shared backbone, at the start and the end.
        for when in ("start", "end"):
            norms = record["c3"]["gradient_norms"][when]
            for term in ("disease", "species", "coc"):
                self.assertTrue(np.isfinite(norms[term]) and norms[term] > 0, (when, term))

        # The final checkpoint is the plain model: strict load, same logits as the saved outputs.
        state = torch.load(os.path.join(folder, "checkpoint_final.pt"))
        self.assertEqual(set(state["model"]), set(TinyBackbone().state_dict()))
        plain = TinyBackbone()
        plain.load_state_dict(state["model"], strict=True)
        _, evals, _ = self.datasets()
        logits, _, _ = tr.predict_logits(plain, evals["pv_test"], self.c3cfg(), torch.device("cpu"), False)
        saved = np.load(os.path.join(folder, "outputs", "pv_test.npz"))["logits"]
        self.assertTrue(np.array_equal(logits, saved))

        # The species head is read on PlantVillage validation only.
        species = record["evaluation"]["pv_val"]["species_head"]
        self.assertEqual(dv.sha256_file(os.path.join(folder, species["outputs"])), species["outputs_sha256"])
        for key in ("crop_accuracy", "per_crop_recall", "disease_derived_crop_accuracy"):
            self.assertIn(key, species)
        self.assertNotIn("species_head", record["evaluation"]["pv_test"])
        self.assertEqual(sorted(os.listdir(os.path.join(folder, "outputs"))),
                         ["pv_test.npz", "pv_val.npz", "pv_val_species.npz"])

    def test_interrupted_run_restores_both_heads_and_the_optimiser(self):
        straight_root, resumed_root = os.path.join(self.tmp, "straight"), os.path.join(self.tmp, "resumed")
        straight = self.run_c3(straight_root)
        self.run_c3(resumed_root, stop_after_epochs=1)
        last = torch.load(os.path.join(tr.run_dir(resumed_root, self.c3cfg()), "checkpoint_last.pt"),
                          weights_only=False)
        tr.seed_everything(41)
        fresh = tiny_c3(None).state_dict()
        self.assertFalse(torch.equal(last["model"]["species_head.weight"], fresh["species_head.weight"]))
        self.assertEqual(len(last["optimizer"]["param_groups"][0]["params"]), len(list(tiny_c3(None).parameters())))
        resumed = self.run_c3(resumed_root)
        self.assertEqual(len(resumed["resumes"]), 1)
        self.assertIn("c3_forward_check_max_abs_diff", resumed["resumes"][0])
        strip = lambda h: [{k: v for k, v in e.items() if k != "seconds"} for e in h]
        self.assertEqual(strip(straight["history"]), strip(resumed["history"]))
        a = torch.load(os.path.join(tr.run_dir(straight_root, self.c3cfg()), "checkpoint_final.pt"))
        b = torch.load(os.path.join(tr.run_dir(resumed_root, self.c3cfg()), "checkpoint_final.pt"))
        for key in a["model"]:
            self.assertTrue(torch.equal(a["model"][key], b["model"][key]), key)

    def test_resume_with_a_changed_specification_is_refused(self):
        out = os.path.join(self.tmp, "out")
        self.run_c3(out, stop_after_epochs=1)
        original = c3.spec
        changed = lambda model: {**original(model), "total_loss": "L_disease + 1.0 * L_species + 0.2 * L_orthogonal"}
        with mock.patch.object(c3, "spec", side_effect=changed):
            with self.assertRaises(tr.ConfigMismatchError):
                self.run_c3(out, cfg=self.c3cfg())

    def test_c3_needs_the_c3_model(self):
        with self.assertRaises(TypeError):
            self.run_c3(os.path.join(self.tmp, "out"), model_fn=tiny_model)

    def test_c3_checkpoint_loads_through_the_robustness_loader(self):
        # A real ResNet50 (random weights) through the default model builder; the
        # robustness and stress-test loaders build the plain model and load strictly.
        out = os.path.join(self.tmp, "out")
        cfg = self.c3cfg(smoke=False, epochs=1)
        train, evals, manifests = self.datasets()
        record = tr.train_run(cfg, train, evals, out, manifests, log=lambda *_: None)
        runs = robustness.find_runs(os.path.join(out, "runs"), "C3", models=("resnet50",))
        self.assertEqual([r["record"]["run_id"] for r in runs], [record["run_id"]])
        model = robustness.load_model(runs[0], torch.device("cpu"))
        logits, _, _ = tr.predict_logits(model, evals["pv_test"], cfg, torch.device("cpu"), False)
        saved = np.load(os.path.join(tr.run_dir(out, cfg), "outputs", "pv_test.npz"))["logits"]
        self.assertTrue(np.allclose(logits, saved, atol=1e-6))
        # A changed checkpoint file is refused by its hash.
        ckpt = os.path.join(tr.run_dir(out, cfg), "checkpoint_final.pt")
        with open(ckpt, "ab") as handle:
            handle.write(b"x")
        with self.assertRaises(ValueError):
            robustness.find_runs(os.path.join(out, "runs"), "C3", models=("resnet50",))


class TestResumeState(RunnerFixture):
    def test_checkpoint_out_of_step_with_the_record_is_refused(self):
        out = os.path.join(self.tmp, "out")
        cfg = self.cfg()
        self.start(cfg, out, stop_after_epochs=2)
        path = os.path.join(tr.run_dir(out, cfg), "run_record.json")
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
        record["history"] = record["history"][:1]          # as if the record write after epoch 2 was lost
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        with self.assertRaises(tr.ResumeStateError):
            self.start(cfg, out)


if __name__ == "__main__":
    import unittest
    unittest.main()
