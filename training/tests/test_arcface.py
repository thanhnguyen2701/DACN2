"""ArcFace formula, numerical stability, and legacy classifier compatibility."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from faceid.data import PREPROCESS_VERSION
from faceid.evaluate import load_checkpoint
from faceid.losses import arcface_logits
from faceid.models import ARCHITECTURE_VERSION, build_model


class ArcFaceLogitTests(unittest.TestCase):
    def test_angular_margin_changes_only_true_class(self):
        cosine = torch.tensor([[.8, .2, -.3], [.1, .5, -.4]])
        targets = torch.tensor([0, 1])
        actual = arcface_logits(cosine, targets)
        expected = cosine * 64
        for row, target in enumerate(targets.tolist()):
            expected[row, target] = 64 * math.cos(math.acos(float(cosine[row, target])) + .5)
        torch.testing.assert_close(actual, expected)
        self.assertTrue((actual[torch.arange(2), targets] < (cosine * 64)[torch.arange(2), targets]).all())

    def test_large_angle_fallback_preserves_monotonicity(self):
        cosine = torch.tensor([[-.99, .2], [-.9, .2], [-.8, .2]])
        actual = arcface_logits(cosine, torch.zeros(3, dtype=torch.long), scale=1, margin=.5)
        torch.testing.assert_close(actual[:2, 0], cosine[:2, 0] - math.sin(math.pi - .5) * .5)
        self.assertGreater(float(actual[2, 0]), float(actual[1, 0]))
        grid = torch.linspace(-1, 1, 10001)
        output = arcface_logits(torch.stack((grid, torch.zeros_like(grid)), dim=1),
                               torch.zeros(len(grid), dtype=torch.long), scale=1)[:, 0]
        self.assertTrue((torch.diff(output) >= 0).all())

    def test_zero_margin_is_exact_scaled_cosine(self):
        cosine = torch.tensor([[1., -1.], [-.25, .75]], requires_grad=True)
        output = arcface_logits(cosine, torch.tensor([0, 1]), margin=0)
        torch.testing.assert_close(output, cosine * 64, rtol=0, atol=0)
        output.sum().backward()
        torch.testing.assert_close(cosine.grad, torch.full_like(cosine, 64), rtol=0, atol=0)

    def test_endpoint_logits_and_gradients_stay_finite_under_autocast(self):
        cosine = torch.tensor([[1., 0.], [-1., 0.], [1 - 1e-7, 0.], [-1 + 1e-7, 0.]],
                              requires_grad=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            output = arcface_logits(cosine, torch.zeros(4, dtype=torch.long))
            loss = F.cross_entropy(output, torch.zeros(4, dtype=torch.long))
        self.assertEqual(output.dtype, torch.float32)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(cosine.grad).all())

    def test_rejects_nontraining_labels_and_invalid_parameters(self):
        cosine = torch.zeros(2, 3)
        for labels in (torch.tensor([-1, 0]), torch.tensor([0, 3]), torch.tensor([0., 1.])):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                arcface_logits(cosine, labels)
        for kwargs in ({"scale": 0}, {"scale": math.inf}, {"margin": -.1},
                       {"margin": math.pi / 2}, {"margin": math.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                arcface_logits(cosine, torch.tensor([0, 1]), **kwargs)


class ArcFaceModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        torch.set_num_threads(2)
        self.config = {"model": "tiny_conv", "modality": "normal_albedo",
                       "embedding_dim": 8, "pretrained": False, "loss_type": "arcface"}

    def test_cosine_head_normalizes_embedding_and_each_class_weight(self):
        model = build_model(self.config, 3).eval()
        embeddings = torch.randn(2, 8)
        actual = model.classification_logits(embeddings)
        expected = 64 * F.linear(F.normalize(embeddings, dim=1),
                                 F.normalize(model.classifier.weight, dim=1))
        torch.testing.assert_close(actual, expected)
        with torch.no_grad():
            model.classifier.weight.mul_(torch.tensor([.25, 2., 9.])[:, None])
        torch.testing.assert_close(model.classification_logits(embeddings * 7), actual)
        self.assertIsNone(model.classifier.bias)
        self.assertEqual(tuple(model.classifier.weight.shape), (3, 8))

    def test_label_free_inference_and_margin_training_share_embedding(self):
        model = build_model(self.config, 3).eval()
        inputs = torch.randn(2, 6, 16, 16)
        targets = torch.tensor([0, 2])
        embeddings = model.embed(inputs)
        torch.testing.assert_close(embeddings.norm(dim=1), torch.ones(2))
        inference = model(inputs)
        torch.testing.assert_close(inference, model.classification_logits(embeddings))
        expected = arcface_logits(inference / 64, targets)
        torch.testing.assert_close(model(inputs, targets), expected)

    def test_model_head_stays_float32_and_backward_finite_under_autocast(self):
        model = build_model(self.config, 3)
        inputs = torch.randn(2, 6, 16, 16)
        targets = torch.tensor([0, 2])
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            embeddings = model.embed(inputs)
            output = model.classification_logits(embeddings, targets)
            loss = F.cross_entropy(output, targets)
        self.assertEqual(embeddings.dtype, torch.float32)
        self.assertEqual(output.dtype, torch.float32)
        torch.testing.assert_close(embeddings.norm(dim=1), torch.ones(2))
        loss.backward()
        for branch in (model.backbones["normal"], model.backbones["albedo"], model.classifier):
            gradient = next(branch.parameters()).grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)

    def test_checkpoint_without_loss_type_loads_legacy_cross_entropy_head(self):
        config = {key: value for key, value in self.config.items() if key != "loss_type"}
        model = build_model(config, 3).eval()
        inputs = torch.randn(2, 6, 16, 16)
        reference = F.linear(model.embed(inputs), model.classifier.weight, model.classifier.bias)
        torch.testing.assert_close(model(inputs), reference, rtol=0, atol=0)
        torch.testing.assert_close(model(inputs, torch.tensor([-1, -1])), reference, rtol=0, atol=0)
        self.assertIn("classifier.bias", model.state_dict())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.pt"
            torch.save({"format_version": 1, "architecture_version": ARCHITECTURE_VERSION,
                        "preprocess_version": PREPROCESS_VERSION, "config": config,
                        "class_map": {"a": 0, "b": 1, "c": 2}, "model_state": model.state_dict()}, path)
            _, loaded = load_checkpoint(path)
        self.assertEqual(loaded.loss_type, "cross_entropy")
        self.assertIsNotNone(loaded.classifier.bias)
        torch.testing.assert_close(loaded(inputs), reference, rtol=0, atol=0)

    def test_arcface_checkpoint_restores_head_and_hyperparameters(self):
        config = dict(self.config, arcface_scale=32., arcface_margin=.3)
        model = build_model(config, 3).eval()
        inputs = torch.randn(2, 6, 16, 16)
        reference = model(inputs)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "arcface.pt"
            torch.save({"format_version": 1, "architecture_version": ARCHITECTURE_VERSION,
                        "preprocess_version": PREPROCESS_VERSION, "config": config,
                        "class_map": {"a": 0, "b": 1, "c": 2}, "model_state": model.state_dict()}, path)
            _, loaded = load_checkpoint(path)
        self.assertEqual(loaded.loss_type, "arcface")
        self.assertEqual(loaded.arcface_scale, 32.)
        self.assertEqual(loaded.arcface_margin, .3)
        self.assertIsNone(loaded.classifier.bias)
        torch.testing.assert_close(loaded(inputs), reference, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
