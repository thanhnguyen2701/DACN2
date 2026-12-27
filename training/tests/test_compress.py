"""Structured MLP pruning, compressed save/load and distillation loss."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from faceid.compress import (distillation_loss, forward_gflops, hidden_importance, hidden_widths, kept_width,
                             load_compressed, parameter_count, prune_mlp, save_compressed)
from faceid.models import build_model

CONFIG = {"model": "convnext_tiny", "modality": "normal_albedo", "embedding_dim": 32, "pretrained": False,
          "loss_type": "contrastive", "image_size": 32}


def model():
    torch.manual_seed(0)
    return build_model(CONFIG, 4).eval()


class PruningTests(unittest.TestCase):
    def test_kept_width_rounds_and_bounds(self):
        self.assertEqual(kept_width(384, 0.5), 192)
        self.assertEqual(kept_width(384, 0.0), 384)
        self.assertEqual(kept_width(16, 0.99), 8)
        with self.assertRaises(ValueError):
            kept_width(384, 1.0)

    def test_zero_ratio_is_exact_and_half_ratio_shrinks(self):
        x = torch.randn(3, 6, 32, 32)
        reference = model()
        expected = reference.embed(x)
        scores = hidden_importance(reference, [x], "cpu")
        same = model()
        prune_mlp(same, scores, 0.0)
        self.assertTrue(torch.allclose(same.embed(x), expected, atol=1e-6))
        pruned = model()
        widths = prune_mlp(pruned, scores, 0.5)
        self.assertEqual(widths, {name: width // 2 for name, width in hidden_widths(reference).items()})
        self.assertEqual(pruned.embed(x).shape, expected.shape)
        self.assertLess(parameter_count(pruned), 0.75 * parameter_count(reference))
        self.assertLess(forward_gflops(pruned, 32), 0.75 * forward_gflops(reference, 32))

    def test_pruning_keeps_the_most_important_units(self):
        reference = model()
        name = next(iter(hidden_widths(reference)))
        width = hidden_widths(reference)[name]
        scores = {k: torch.zeros(v) for k, v in hidden_widths(reference).items()}
        scores[name] = torch.arange(width, dtype=torch.float32)
        block = dict(reference.named_modules())[name].block
        top = block[3].weight[width // 2:].clone()
        prune_mlp(reference, scores, 0.5)
        self.assertTrue(torch.equal(block[3].weight, top))

    def test_save_load_roundtrip(self):
        x = torch.randn(2, 6, 32, 32)
        pruned = model()
        widths = prune_mlp(pruned, hidden_importance(pruned, [x], "cpu"), 0.25)
        source = {"config": CONFIG, "class_map": {"a": 0, "b": 1, "c": 2, "d": 3}, "preprocess_version": "v",
                  "normal_axes": None, "epoch": 3}
        with tempfile.TemporaryDirectory() as folder:
            path = save_compressed(Path(folder) / "m.pt", pruned, source, widths, {"ratio": 0.25})
            payload, loaded = load_compressed(path)
        self.assertEqual(payload["widths"], widths)
        self.assertTrue(torch.allclose(loaded.embed(x), pruned.embed(x), atol=1e-6))


class DistillationTests(unittest.TestCase):
    def test_loss_is_zero_for_identical_embeddings(self):
        e = F.normalize(torch.randn(5, 8), dim=1)
        loss, parts = distillation_loss(e, e)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        other, _ = distillation_loss(F.normalize(torch.randn(5, 8), dim=1), e)
        self.assertGreater(float(other), 0.1)


if __name__ == "__main__":
    unittest.main()
