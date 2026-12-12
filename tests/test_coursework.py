"""Official label-space checks alongside the preserved prototype tests."""

import unittest

import torch

from plant_disease_cnn import (
    CNNConfig, COURSEWORK_BASELINE_CONFIG, COURSEWORK_CLASS_NAMES, PlantDiseaseCNN,
)


class CourseworkContractTests(unittest.TestCase):
    def test_official_contract_and_output_shapes(self) -> None:
        self.assertEqual(len(COURSEWORK_CLASS_NAMES), 39)
        self.assertEqual(len(set(COURSEWORK_CLASS_NAMES)), 39)
        self.assertEqual(COURSEWORK_CLASS_NAMES[4], "Background_without_leaves")
        self.assertEqual(COURSEWORK_CLASS_NAMES[38], "Tomato___healthy")
        model = PlantDiseaseCNN(COURSEWORK_BASELINE_CONFIG).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 98_279)
        for size in (128, 256):
            with self.subTest(size=size), torch.inference_mode():
                logits = model(torch.randn(2, 3, size, size))
                self.assertEqual(tuple(logits.shape), (2, 39))
                self.assertTrue(torch.isfinite(logits).all().item())

    def test_38_class_checkpoint_is_not_accepted_as_official(self) -> None:
        prototype = PlantDiseaseCNN(CNNConfig(num_classes=38))
        official = PlantDiseaseCNN(COURSEWORK_BASELINE_CONFIG)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            official.load_state_dict(prototype.state_dict(), strict=True)
        self.assertEqual(CNNConfig().num_classes, 39)
        self.assertEqual(PlantDiseaseCNN().config.num_classes, 39)


if __name__ == "__main__":
    unittest.main()
