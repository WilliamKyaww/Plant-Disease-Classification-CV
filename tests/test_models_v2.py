import json
import unittest

import torch

from src import models_v2 as mv

# Parameter counts with the 1,000-class ImageNet head (protocol section 5).
EXPECTED_PARAMS_M = {
    "resnet50": 25.6,
    "convnext_tiny": 28.6,
    "vit_small": 22.1,
    "swin_tiny": 28.3,
    "efficientnet_b0": 5.3,
}


class TestModelRegistryV2(unittest.TestCase):
    def test_five_models_with_imagenet_1k_weights(self):
        self.assertEqual(set(mv.MODEL_SPECS), set(EXPECTED_PARAMS_M))
        for spec in mv.MODEL_SPECS.values():
            self.assertTrue(spec.weight_id.endswith("_in1k"), spec.weight_id)
        self.assertEqual(mv.CORE_MODELS, ("resnet50", "convnext_tiny", "vit_small", "swin_tiny"))
        families = [mv.MODEL_SPECS[m].family for m in mv.CORE_MODELS]
        self.assertEqual(families.count("cnn"), 2)
        self.assertEqual(families.count("transformer"), 2)

    def test_output_shape_is_fifteen_classes(self):
        x = torch.zeros(2, 3, 224, 224)
        for name in mv.MODEL_SPECS:
            with self.subTest(model=name):
                model = mv.build_model(name, pretrained=False).eval()
                with torch.no_grad():
                    self.assertEqual(tuple(model(x).shape), (2, 15))

    def test_parameter_counts_match_the_protocol(self):
        for name, expected in EXPECTED_PARAMS_M.items():
            with self.subTest(model=name):
                model = mv.build_model(name, num_classes=1000, pretrained=False)
                self.assertAlmostEqual(mv.count_parameters(model) / 1e6, expected, delta=0.1)

    def test_unknown_name_rejected(self):
        for bad in ("resnet18", "vit_base", "", "efficientnet_b1"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                mv.get_spec(bad)

    def test_aliases(self):
        self.assertEqual(mv.get_spec("ViT-Small").name, "vit_small")
        self.assertEqual(mv.get_spec(" swin-tiny ").name, "swin_tiny")

    def test_description_records_the_weight_identifier(self):
        model = mv.build_model("vit_small", pretrained=False)
        info = mv.describe("vit_small", model)
        self.assertEqual(info["weight_id"], "deit_small_patch16_224.fb_in1k")
        self.assertEqual(info["pretrained_cfg"]["hf_hub_id"], "timm/deit_small_patch16_224.fb_in1k")
        self.assertEqual(info["parameters"], mv.count_parameters(model))
        json.dumps(info)  # must be serialisable for the run record


if __name__ == "__main__":
    unittest.main()
