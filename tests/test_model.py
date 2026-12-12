"""Architecture smoke tests for handoff to Zoran's broader QA suite.

Run from the repository root: python -m unittest discover -s tests -v
Synthetic inputs check contracts, not plant-disease classification accuracy.
"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from plant_disease_cnn import CNNConfig, PlantDiseaseCNN


class ModelSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_baseline_shapes_and_finite_logits(self) -> None:
        model = PlantDiseaseCNN().eval()
        for batch_size in (1, 3):
            for resolution in (128, 256):
                with self.subTest(batch=batch_size, resolution=resolution):
                    with torch.no_grad():
                        logits = model(torch.randn(batch_size, 3, resolution, resolution))
                    self.assertEqual(tuple(logits.shape), (batch_size, 39))
                    self.assertTrue(torch.isfinite(logits).all().item())

    def test_intermediate_shapes_and_parameter_count(self) -> None:
        model = PlantDiseaseCNN().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 98_279)
        for resolution in (128, 256):
            with self.subTest(resolution=resolution), torch.no_grad():
                features = torch.randn(1, 3, resolution, resolution)
                for index, (block, channels) in enumerate(zip(model.features, (32, 64, 128)), 1):
                    features = block(features)
                    side = resolution // (2 ** index)
                    self.assertEqual(tuple(features.shape), (1, channels, side, side))
                self.assertEqual(tuple(model.global_pool(features).shape), (1, 128, 1, 1))

    def test_cross_entropy_backpropagates_through_every_parameter(self) -> None:
        configs = (
            CNNConfig(),
            CNNConfig(batch_norm=True, dropout=0.2),
            CNNConfig(convs_per_block=2),
            CNNConfig(convs_per_block=2, batch_norm=True, dropout=0.2),
        )
        for config in configs:
            with self.subTest(config=config):
                model = PlantDiseaseCNN(config).train()
                loss = nn.CrossEntropyLoss()(model(torch.randn(2, 3, 128, 128)), torch.tensor([0, 38]))
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
                self.assertGreater(model.features[0][0].weight.grad.abs().sum().item(), 0)

    def test_two_convolutions_preserve_spatial_shapes_and_parameter_budget(self) -> None:
        for batch_norm, count in ((False, 292_039), (True, 292_487)):
            model = PlantDiseaseCNN(CNNConfig(convs_per_block=2, batch_norm=batch_norm)).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            for batch_size, resolution in ((1, 128), (3, 256)):
                with self.subTest(bn=batch_norm, batch=batch_size, size=resolution):
                    images = torch.randn(batch_size, 3, resolution, resolution)
                    with torch.inference_mode():
                        features = images
                        for index, block in enumerate(model.features, 1):
                            features = block(features)
                            side = resolution // (2 ** index)
                            self.assertEqual(
                                tuple(features.shape),
                                (batch_size, model.config.channels[index - 1], side, side),
                            )
                        logits = model(images)
                    self.assertEqual(tuple(logits.shape), (batch_size, 39))
                    self.assertTrue(torch.isfinite(logits).all().item())

    def test_returns_raw_logits(self) -> None:
        model = PlantDiseaseCNN().eval()
        # A controlled head must retain negative and unnormalised scores.
        expected = torch.linspace(-2, 2, 39)
        with torch.no_grad():
            model.classifier[-1].weight.zero_()
            model.classifier[-1].bias.copy_(expected)
            logits = model(torch.randn(1, 3, 32, 32))
        torch.testing.assert_close(logits[0], expected)

    def test_configurable_depth_kernel_activation_head_and_classes(self) -> None:
        configs = (
            CNNConfig(channels=(8,), kernel_size=5, activation="gelu", head_hidden_dim=12, num_classes=7),
            CNNConfig(channels=(8, 16, 32, 64), batch_norm=True, dropout=0.2),
        )
        for config in configs:
            with self.subTest(config=config):
                model = PlantDiseaseCNN(config).train()
                logits = model(torch.randn(2, 3, 128, 128))
                self.assertEqual(tuple(logits.shape), (2, config.num_classes))
                logits.square().mean().backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)

    def test_rectangular_odd_and_minimum_spatial_sizes(self) -> None:
        model = PlantDiseaseCNN().eval()
        for height, width in ((129, 193), (8, 8)):
            with self.subTest(height=height, width=width), torch.no_grad():
                self.assertEqual(tuple(model(torch.randn(1, 3, height, width)).shape), (1, 39))

    def test_baseline_has_same_output_in_train_and_eval(self) -> None:
        model = PlantDiseaseCNN()
        images = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            training_logits = model.train()(images)
            evaluation_logits = model.eval()(images)
        torch.testing.assert_close(training_logits, evaluation_logits, rtol=0, atol=0)

    def test_batch_norm_updates_statistics_only_in_training(self) -> None:
        model = PlantDiseaseCNN(CNNConfig(batch_norm=True))
        norm = model.features[0][1]
        images = torch.randn(2, 3, 32, 32) + 2
        initial_mean = norm.running_mean.clone()
        with torch.no_grad():
            model.train()(images)
        self.assertEqual(norm.num_batches_tracked.item(), 1)
        self.assertFalse(torch.equal(initial_mean, norm.running_mean))
        training_mean = norm.running_mean.clone()
        training_var = norm.running_var.clone()
        with torch.inference_mode():
            first = model.eval()(images)
            second = model(images)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(norm.running_mean, training_mean, rtol=0, atol=0)
        torch.testing.assert_close(norm.running_var, training_var, rtol=0, atol=0)
        self.assertEqual(norm.num_batches_tracked.item(), 1)

    def test_dropout_masks_head_features_only_in_training(self) -> None:
        model = PlantDiseaseCNN(CNNConfig(dropout=0.5))
        observations: list[tuple[torch.Tensor, torch.Tensor]] = []

        def capture_dropout(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            observations.append((inputs[0].detach().clone(), output.detach().clone()))

        handle = model.classifier[0].register_forward_hook(capture_dropout)
        images = torch.randn(2, 3, 32, 32)
        try:
            with torch.no_grad():
                model.train()(images)
                model.eval()(images)
        finally:
            handle.remove()
        train_input, train_output = observations[0]
        eval_input, eval_output = observations[1]
        self.assertTrue(((train_input != 0) & (train_output == 0)).any().item())
        self.assertTrue((train_output != 0).any().item())
        self.assertTrue(((train_output == 0) | (train_output == 2 * train_input)).all().item())
        torch.testing.assert_close(eval_input, eval_output, rtol=0, atol=0)

    def test_checkpoint_reconstructs_architecture_weights_and_bn_buffers(self) -> None:
        configs = (
            CNNConfig(),
            CNNConfig(batch_norm=True, dropout=0.25, head_hidden_dim=64),
            CNNConfig(convs_per_block=2, batch_norm=True, dropout=0.2),
        )
        for config in configs:
            with self.subTest(config=config), tempfile.TemporaryDirectory() as directory:
                model = PlantDiseaseCNN(config)
                images = torch.randn(2, 3, 32, 32)
                with torch.no_grad():
                    model.train()(images)  # Populate BatchNorm buffers when enabled.
                    expected = model.eval()(images)
                path = Path(directory) / "model.pt"
                torch.save({"model_config": config.to_dict(), "model_state_dict": model.state_dict()}, path)
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                restored_config = CNNConfig.from_dict(checkpoint["model_config"])
                restored = PlantDiseaseCNN(restored_config)
                restored.load_state_dict(checkpoint["model_state_dict"], strict=True)
                self.assertEqual(restored_config, config)
                with torch.inference_mode():
                    actual = restored.eval()(images)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)

    def test_config_roundtrips_through_json(self) -> None:
        config = replace(
            CNNConfig(), channels=(16, 32), dropout=0.2, activation="gelu", convs_per_block=2,
        )
        self.assertEqual(CNNConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        # Checkpoints made before the new option retain one convolution per block.
        legacy_config = CNNConfig().to_dict()
        legacy_config.pop("convs_per_block")
        self.assertEqual(CNNConfig.from_dict(legacy_config), CNNConfig())
        with self.assertRaises(TypeError):
            CNNConfig.from_dict({"unknown_setting": True})

    def test_invalid_configs_are_rejected(self) -> None:
        for settings in (
            {"num_classes": 0}, {"num_classes": True}, {"channels": ()},
            {"channels": (32, 0)}, {"channels": (32, 2.5)},
            {"kernel_size": 2}, {"kernel_size": 0}, {"batch_norm": "false"},
            {"activation": "sigmoid"}, {"dropout": -0.1}, {"dropout": 1.0},
            {"dropout": float("nan")}, {"head_hidden_dim": 0},
            {"convs_per_block": 0}, {"convs_per_block": -1},
            {"convs_per_block": 1.5}, {"convs_per_block": True},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                CNNConfig(**settings)

    def test_invalid_input_shapes_are_rejected(self) -> None:
        model = PlantDiseaseCNN()
        for shape in ((3, 128, 128), (1, 1, 128, 128), (1, 128, 128, 3), (1, 3, 7, 8)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                model(torch.randn(*shape))


if __name__ == "__main__":
    unittest.main()
