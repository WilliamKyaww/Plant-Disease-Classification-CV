"""C3: species head and channel orthogonal constraint (tasks 5.08, 5.09; DEC-016)."""
import math
import unittest

import numpy as np
import torch

from src import c3, data_v2, models_v2


def _image(*channels, positions=None):
    """One image's features as a 1 x C x P tensor (rows are channels)."""
    rows = [list(ch) for ch in channels]
    p = positions or max(len(r) for r in rows)
    return torch.tensor([[r + [0.0] * (p - len(r)) for r in rows]], dtype=torch.float32)


class TestOrthogonalLossByHand(unittest.TestCase):
    """Small examples worked out on paper (C3 review, findings 5 and 6)."""

    def test_signed_example_with_a_zero_channel(self):
        # Channels (1,0), (1,1), (0,-2) and an all-zero channel. Unit rows:
        # (1,0), (1,1)/sqrt2, (0,-1). Cosines: 1/sqrt2, 0, -1/sqrt2.
        # Squares 1/2, 0, 1/2 over 3 valid pairs: loss 1/3. The zero channel is left out.
        f = _image((1, 0), (1, 1), (0, -2), (0, 0))
        loss, info = c3.coc_loss(f)
        self.assertAlmostEqual(loss.item(), 1 / 3, places=6)
        self.assertEqual(info["valid_channels"].tolist(), [3.0])
        self.assertFalse(bool(info["degenerate"][0]))
        d = c3.coc_diagnostics(f)
        self.assertAlmostEqual(d["max_abs_cosine"].item(), 1 / math.sqrt(2), places=6)       # paper's form
        self.assertAlmostEqual(d["mean_abs_cosine"].item(), (2 / math.sqrt(2)) / 3, places=6)

    def test_opposite_channels_count_as_redundant(self):
        # Cosine -1: as far from orthogonal as +1.
        self.assertAlmostEqual(c3.coc_loss(_image((1, 0), (-1, 0)))[0].item(), 1.0, places=6)

    def test_orthogonal_channels_give_zero(self):
        self.assertAlmostEqual(c3.coc_loss(_image((1, 0), (0, 3)))[0].item(), 0.0, places=7)

    def test_duplicates_give_a_gradient_where_the_maximum_does_not(self):
        # Astra's example: (1,0,0), (1,0,0), (1,1,0). Cosines 1, 1/sqrt2, 1/sqrt2;
        # mean of squares (1 + 1/2 + 1/2) / 3 = 2/3. The largest |cosine| is 1 (the duplicate pair).
        f = _image((1, 0, 0), (1, 0, 0), (1, 1, 0)).requires_grad_(True)
        loss, _ = c3.coc_loss(f)
        self.assertAlmostEqual(loss.item(), 2 / 3, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(f.grad).all())
        self.assertGreater(f.grad.norm().item(), 0.1)
        self.assertAlmostEqual(c3.coc_diagnostics(f)["max_abs_cosine"].item(), 1.0, places=6)
        # The paper's maximum, taken on the duplicate pair, has zero gradient there.
        g = f.detach().clone().requires_grad_(True)
        u = g[0] / g[0].norm(dim=1, keepdim=True)
        (u[0] @ u[1]).backward()
        self.assertLess(g.grad.abs().max().item(), 1e-6)

    def test_tiny_channels_are_left_out_and_small_ones_kept(self):
        # Norm 1e-7 (<= 1e-6) is left out; norm 1e-5 is kept and counted as a full channel.
        left_out = c3.coc_loss(_image((1, 0), (0, 1), (1e-7, 0)))
        kept = c3.coc_loss(_image((1, 0), (0, 1), (1e-5, 0)))
        self.assertEqual(left_out[1]["valid_channels"].item(), 2)
        self.assertAlmostEqual(left_out[0].item(), 0.0, places=7)
        self.assertEqual(kept[1]["valid_channels"].item(), 3)
        self.assertAlmostEqual(kept[0].item(), 1 / 3, places=5)    # cosines 0, 1, 0 -> squares sum 1 over 3 pairs

    def test_degenerate_image_is_a_differentiable_zero(self):
        f = _image((0, 0), (3, 4), (0, 0)).requires_grad_(True)   # one valid channel
        loss, info = c3.coc_loss(f)
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(bool(info["degenerate"][0]))
        loss.backward()
        self.assertTrue(torch.isfinite(f.grad).all())
        self.assertEqual(f.grad.abs().max().item(), 0.0)
        zero = torch.zeros(1, 3, 2, requires_grad=True)
        loss, _ = c3.coc_loss(zero)
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.isfinite(zero.grad).all())

    def test_mixed_batch_weights_images_equally(self):
        # Image A: 1/3 (first example); image B: 2/3 (duplicates); image C: all zero (0, degenerate).
        a = [(1, 0, 0), (1, 1, 0), (0, -2, 0), (0, 0, 0)]
        b = [(1, 0, 0), (1, 0, 0), (1, 1, 0), (0, 0, 0)]
        c = [(0, 0, 0)] * 4
        batch = torch.tensor([a, b, c], dtype=torch.float32)
        loss, info = c3.coc_loss(batch)
        self.assertAlmostEqual(loss.item(), (1 / 3 + 2 / 3 + 0) / 3, places=6)
        self.assertEqual(info["degenerate"].tolist(), [False, False, True])
        d = c3.coc_diagnostics(batch)
        self.assertEqual(d["scored_images"].item(), 2)
        self.assertEqual(d["degenerate_images"].item(), 1)
        self.assertAlmostEqual(d["max_abs_cosine"].item(), 1 / math.sqrt(2) + 1.0, places=5)   # sum over images

    def test_four_dimensional_maps_are_channels_by_positions(self):
        # B x C x H x W is read as C channels of H*W positions.
        f = torch.tensor([[[[1.0, 0.0]], [[1.0, 1.0]], [[0.0, -2.0]]]])     # 1 x 3 x 1 x 2
        self.assertAlmostEqual(c3.coc_loss(f)[0].item(), 1 / 3, places=6)


class TestOrthogonalLossIdentity(unittest.TestCase):
    """The small-matrix identity gives the same value and gradient as the full C x C matrix."""

    def test_identity_matches_the_direct_computation(self):
        gen = torch.Generator().manual_seed(0)
        for shape in ((3, 50, 7), (2, 5, 40), (2, 16, 16)):        # C > P, C < P, C = P
            f = torch.randn(*shape, generator=gen)
            f[0, 1] = 0.0                                        # a dead channel
            f[1, 2] = -f[1, 3]                                   # an opposite pair
            a = f.clone().requires_grad_(True)
            b = f.clone().requires_grad_(True)
            la, _ = c3.coc_loss(a)
            lb = c3.coc_loss_direct(b)
            self.assertAlmostEqual(la.item(), lb.item(), places=5, msg=str(shape))
            la.backward()
            lb.backward()
            self.assertTrue(torch.allclose(a.grad, b.grad, atol=1e-6), shape)

    def test_half_precision_input_is_computed_in_float32(self):
        f = torch.randn(2, 8, 6, generator=torch.Generator().manual_seed(1))
        loss16, _ = c3.coc_loss(f.half())
        self.assertEqual(loss16.dtype, torch.float32)
        self.assertAlmostEqual(loss16.item(), c3.coc_loss(f.half().float())[0].item(), places=6)


class TestSpeciesLabels(unittest.TestCase):
    def test_crop_of_every_class(self):
        # 0-1 pepper, 2-4 potato, 5-14 tomato (src/utils.py label order).
        self.assertEqual(c3.crop_of_class(), [0, 0, 1, 1, 1] + [2] * 10)
        self.assertEqual(c3.CROPS, ["pepper", "potato", "tomato"])

    def test_crop_weights_from_the_training_split(self):
        records, _ = data_v2.load_split_v2("train")
        weights, counts = c3.crop_weights([r.label for r in records])
        self.assertEqual(counts, {"pepper": 1713, "potato": 1496, "tomato": 11041})
        self.assertEqual([round(float(w), 3) for w in weights], [2.773, 3.175, 0.430])
        self.assertAlmostEqual(float(weights[0]), 14250 / (3 * 1713), places=5)

    def test_spec_is_fixed_and_json_native(self):
        import json
        s = c3.spec("vit-small")
        self.assertEqual(json.loads(json.dumps(s)), s)
        self.assertEqual(s["species_head"]["layer"], "blocks.9")
        self.assertIn("patch tokens only", s["orthogonal_constraint"]["features"])
        self.assertEqual(s["orthogonal_constraint"]["weight"], 0.1)
        self.assertEqual(s["species_head"]["weight"], 1.0)
        self.assertEqual(s["species_head"]["evaluated_on"], ["pv_val"])
        self.assertEqual(c3.spec("resnet50")["orthogonal_constraint"]["layer"], "layer4")
        with self.assertRaises(ValueError):
            c3.spec("efficientnet_b0")


class TestC3Model(unittest.TestCase):
    """The four real architectures (random weights, CPU)."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.x = torch.randn(2, 3, 224, 224)

    def test_evaluation_gives_the_plain_model_logits_for_all_four(self):
        for name in models_v2.CORE_MODELS:
            with self.subTest(model=name):
                torch.manual_seed(1)
                model = c3.build_model(name, pretrained=False).eval()
                torch.manual_seed(1)
                plain = models_v2.build_model(name, pretrained=False).eval()
                # Built after the base model: the disease model's weights equal C0 to C2's for the same seed.
                for (k, v), (k2, v2) in zip(model.backbone.state_dict().items(), plain.state_dict().items()):
                    self.assertEqual(k, k2)
                    self.assertTrue(torch.equal(v, v2), k)
                calls = []
                model.species_head.register_forward_hook(lambda *_: calls.append(1))
                with torch.no_grad():
                    out = model(self.x)
                    self.assertEqual(calls, [])                        # species head unused at evaluation
                    self.assertIsInstance(out, torch.Tensor)
                    self.assertTrue(torch.equal(out, plain(self.x)))
                    train_path = model.train_outputs(self.x)           # same weights, training path
                    self.assertTrue(torch.equal(train_path.disease, out))
                layers = c3.LAYERS[name]
                self.assertEqual(tuple(train_path.species.shape), (2, 3))
                self.assertEqual(train_path.coc_features.shape[1], layers.coc_channels)
                positions = train_path.coc_features.shape[2] * train_path.coc_features.shape[3]
                self.assertEqual(positions, 196 if name == "vit_small" else 49)
                self.assertLess(c3.forward_check(model, 224, torch.device("cpu")), 1e-5)

    def test_species_loss_reaches_stage_three_only_and_constraint_reaches_stage_four(self):
        model = c3.build_model("resnet50", pretrained=False).train()
        x = torch.randn(2, 3, 64, 64)
        out = model.train_outputs(x)
        species = torch.nn.functional.cross_entropy(out.species, torch.tensor([0, 2]))
        species.backward(retain_graph=True)
        grad = lambda m: [p.grad for p in m.parameters()]
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grad(model.backbone.layer3)))
        self.assertTrue(all(g is None or g.abs().sum() == 0 for g in grad(model.backbone.layer4)))
        self.assertTrue(all(g is None for g in grad(model.backbone.fc)))
        model.zero_grad(set_to_none=True)
        coc, _ = c3.coc_loss(out.coc_features)
        coc.backward()
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grad(model.backbone.layer4)))
        self.assertTrue(all(g is None for g in grad(model.species_head)))
        self.assertTrue(all(g is None for g in grad(model.backbone.fc)))

    def test_species_head_runs_on_plantvillage_validation_only(self):
        model = c3.build_model("resnet50", pretrained=False)
        for name in ("pv_test", "plantdoc", "field_pv"):
            with self.assertRaises(ValueError):
                c3.predict_species(model, name, [], torch.device("cpu"), False)

    def test_crop_summary(self):
        logits = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3], [3, 0, 0]], np.float32)
        crops = np.array([0, 1, 2, 2])
        disease = np.zeros((4, 15), np.float32)
        disease[[0, 1, 2, 3], [1, 2, 5, 14]] = 1            # crops 0, 1, 2, 2: all right
        s = c3.crop_summary(logits, crops, disease)
        self.assertEqual(s["crop_accuracy"], 0.75)
        self.assertEqual(s["per_crop_recall"], {"pepper": 1.0, "potato": 1.0, "tomato": 0.5})
        self.assertEqual(s["disease_derived_crop_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
