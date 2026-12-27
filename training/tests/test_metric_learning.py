"""Analytical metric objectives and reproducible matched experiment training."""
from __future__ import annotations

import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from faceid.losses import batch_hard_triplet_loss, supervised_contrastive_loss
from faceid.models import build_model
from faceid.sampling import PKBatchSampler
from faceid.train import train, load_config
from faceid.evaluate import load_checkpoint


class MetricLossTests(unittest.TestCase):
    def test_triplet_analytical_squared_distance_and_zero_triplets(self):
        vectors = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])
        loss, stats = batch_hard_triplet_loss(vectors, labels, .2)
        self.assertAlmostEqual(float(loss.detach()), .2, places=6)
        self.assertEqual(stats["nonzero_triplet_count"], 4)
        loss.backward()
        self.assertTrue(torch.isfinite(vectors.grad).all())
        separated = torch.tensor([[1., 0.], [1., 0.], [-1., 0.], [-1., 0.]])
        loss, stats = batch_hard_triplet_loss(separated, labels)
        self.assertEqual(float(loss), 0)
        self.assertEqual(stats["nonzero_triplet_count"], 0)

    def test_supcon_analytical_self_exclusion(self):
        vectors = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]], requires_grad=True)
        loss, stats = supervised_contrastive_loss(vectors, torch.tensor([0, 0, 1, 1]), 1.)
        self.assertAlmostEqual(float(loss.detach()), math.log(math.e + 2) - 1, places=6)
        self.assertEqual(stats["positive_pair_count"], 4)
        self.assertEqual(stats["negative_pair_count"], 8)
        loss.backward()
        self.assertTrue(torch.isfinite(vectors.grad).all())
        self.assertGreater(float(vectors.grad.abs().sum()), 0)

    def test_permutation_and_autocast_are_stable(self):
        vectors = torch.tensor([[1., .2], [.3, 1.], [-1., .2], [-.2, -1.]], requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])
        order = torch.tensor([2, 0, 3, 1])
        for function in (batch_hard_triplet_loss, supervised_contrastive_loss):
            expected, _ = function(vectors, labels)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                actual, _ = function(vectors[order], labels[order])
            self.assertEqual(actual.dtype, torch.float32)
            torch.testing.assert_close(expected, actual)

    def test_invalid_pools_and_hyperparameters_fail(self):
        vectors = torch.eye(3)
        for function in (batch_hard_triplet_loss, supervised_contrastive_loss):
            for labels in (torch.arange(3), torch.zeros(3, dtype=torch.long)):
                with self.assertRaisesRegex(ValueError, "positive"):
                    function(vectors, labels)
            with self.assertRaises(ValueError):
                function(vectors, torch.tensor([0, 0, 1]), 0)

    def test_excluded_singleton_is_reported(self):
        vectors = torch.tensor([[1., 0.], [.9, .1], [0., 1.]])
        for function in (batch_hard_triplet_loss, supervised_contrastive_loss):
            loss, stats = function(vectors, torch.tensor([0, 0, 1]))
            self.assertEqual(stats["valid_anchor_count"], 2)
            self.assertEqual(stats["excluded_anchor_count"], 1)
            self.assertTrue(torch.isfinite(loss))


class PKSamplerTests(unittest.TestCase):
    def test_distinct_sessions_reproducibility_and_rng_isolation(self):
        rows = [{"id": str(identity), "session": str(session)} for identity in range(4) for session in range(3)]
        sampler = PKBatchSampler(rows, 3, 2, 5, 37)
        state = torch.get_rng_state().clone()
        batches = list(sampler)
        torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)
        self.assertEqual(batches, list(sampler))
        for batch in batches:
            self.assertEqual(len(set(batch)), 6)
            identities = [rows[index]["id"] for index in batch]
            self.assertEqual(len(set(identities)), 3)
            self.assertTrue(all(identities.count(identity) == 2 for identity in set(identities)))
        sampler.set_epoch(1)
        self.assertNotEqual(batches, list(sampler))
        restored = PKBatchSampler(rows, 3, 2, 5, 37)
        restored.set_epoch(1)
        self.assertEqual(list(sampler), list(restored))

    def test_singletons_and_duplicate_original_sessions_rejected(self):
        rows = [{"id": str(identity), "session": str(session)} for identity in range(3) for session in range(2)]
        with self.assertRaisesRegex(ValueError, "K distinct"):
            PKBatchSampler(rows[:-1], 2, 2, 1, 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            PKBatchSampler(rows + [rows[0]], 2, 2, 1, 0)


class MetricPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = {"model": "tiny_conv", "modality": "normal_albedo", "image_size": 16,
                       "embedding_dim": 8, "pretrained": False, "epochs": 2, "freeze_epochs": 0,
                       "batch_size": 4, "backbone_lr": .001, "head_lr": .003, "weight_decay": .01,
                       "seed": 41, "workers": 0, "num_threads": 2, "device": "cpu", "amp": False,
                       "sampler_type": "pk", "pk_identities": 2, "pk_sessions": 2, "batches_per_epoch": 2,
                       "monitor_test": True, "data_root": ".", "train_manifest": "train.csv",
                       "validation_gallery_manifest": "validation_gallery.csv",
                       "validation_probe_manifest": "validation_probe.csv",
                       "test_gallery_manifest": "test_gallery.csv", "test_probe_manifest": "test_probe.csv"}
        rng = np.random.default_rng(3)
        for split, ids, sessions in (("train", range(4), range(3)),
                                     ("validation_gallery", range(4, 6), [0]),
                                     ("validation_probe", range(4, 6), [1]),
                                     ("test_gallery", range(6, 8), [0]), ("test_probe", range(6, 8), [1])):
            rows = []
            for identity in ids:
                for session in sessions:
                    name = f"{identity}_{session}"
                    normal = np.broadcast_to([.5, .5, 1.], (8, 8, 3)).astype(np.float32).copy()
                    albedo = rng.random((8, 8, 3), dtype=np.float32)
                    np.save(self.root / f"{name}_n.npy", normal)
                    np.save(self.root / f"{name}_a.npy", albedo)
                    rows.append({"id": str(identity), "session": f"2020-01-0{session + 1}",
                                 "label": identity if split == "train" else -1,
                                 "normal_path": f"{name}_n.npy", "albedo_path": f"{name}_a.npy"})
            with (self.root / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    def tearDown(self):
        self.temporary.cleanup()

    def run_objective(self, objective, run_name, **kwargs):
        path = self.root / f"{run_name}.json"
        path.write_text(json.dumps({**self.config, "loss_type": objective, "output_dir": run_name}))
        with redirect_stdout(io.StringIO()):
            report = train(path, **kwargs)
        checkpoint, model = load_checkpoint(self.root / run_name / "last.pt")
        return report, checkpoint, model

    def test_matched_batches_no_fake_accuracy_and_exact_metric_resume(self):
        _, arc, _ = self.run_objective("arcface", "arc")
        for objective in ("triplet", "supcon"):
            report, whole, _ = self.run_objective(objective, objective)
            self.assertTrue(report["training_complete"])
            self.assertFalse(report["test_used_for_selection"])
            self.assertIsNone(whole["history"][0]["train_accuracy"])
            self.assertEqual([row["batch_sequence_sha256"] for row in arc["history"]],
                             [row["batch_sequence_sha256"] for row in whole["history"]])
            self.assertTrue(all(row["objective_diagnostics"]["valid_anchor_count"] == 8 for row in whole["history"]))
            self.run_objective(objective, objective + "_resume", stop_after_epochs=1)
            _, split, _ = self.run_objective(objective, objective + "_resume",
                                             resume=str(self.root / (objective + "_resume") / "last.pt"))
            for key in whole["model_state"]:
                torch.testing.assert_close(whole["model_state"][key], split["model_state"][key], rtol=0, atol=0)
            self.assertEqual(whole["best_rank1"], split["best_rank1"])

    def test_metric_heads_and_initialization_match_arcface(self):
        models, states = [], []
        for objective in ("arcface", "triplet", "supcon"):
            torch.manual_seed(4)
            models.append(build_model({**self.config, "loss_type": objective}, 4))
            states.append(torch.get_rng_state().clone())
        for model, state in zip(models[1:], states[1:]):
            torch.testing.assert_close(states[0], state, rtol=0, atol=0)
            for key, value in models[0].state_dict().items():
                if not key.startswith("classifier."):
                    torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
            self.assertEqual(len(list(model.classifier.parameters())), 0)
            with self.assertRaisesRegex(ValueError, "no trained"):
                model.classification_logits(torch.randn(4, 8))

    def test_bad_sampler_config_rejected(self):
        for changes in ({"sampler_type": "shuffle"}, {"batch_size": 8}, {"triplet_mining": "unknown"}):
            path = self.root / "invalid.json"
            path.write_text(json.dumps({**self.config, "loss_type": "triplet", "output_dir": "invalid", **changes}))
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
