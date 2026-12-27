"""Gallery loss for held-out identities, independent of the train classifier."""
from __future__ import annotations

import copy
import math
import unittest

import numpy as np
import torch
from torch.utils.data import Dataset

from faceid.evaluate import evaluate_embeddings, evaluate_model


def row(identity: str, session: str, date: str = "2020-01-01", label: int = -1) -> dict:
    return {"id": identity, "session": session, "capture_date": date, "label": label}


class EmbeddingDataset(Dataset):
    def __init__(self, vectors, rows):
        self.vectors = torch.tensor(vectors, dtype=torch.float32)
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.vectors[index], self.rows[index]["label"], index


class EmbeddingOnlyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.eye(2))
        self.register_buffer("unchanged", torch.ones(1))

    def embed(self, inputs):
        if torch.is_grad_enabled():
            raise AssertionError("Evaluation must disable autograd")
        return inputs @ self.weight

    def forward(self, inputs):
        raise AssertionError("Held-out loss must not call the training classifier")


class EvaluationLossTests(unittest.TestCase):
    def setUp(self):
        self.gallery = np.eye(2)
        self.gallery_rows = [row("a", "ga"), row("b", "gb")]

    @staticmethod
    def expected_loss(genuine_cosine, impostor_cosine, scale, margin):
        adjusted = (genuine_cosine * math.cos(margin)
                    - math.sqrt(1 - genuine_cosine ** 2) * math.sin(margin))
        return float(np.logaddexp(0, scale * (impostor_cosine - adjusted)))

    def test_analytic_loss_maps_ids_ignoring_minus_one_labels(self):
        report = evaluate_embeddings(self.gallery, self.gallery_rows,
                                     np.array([[.8, .6]]), [row("a", "pa", "2020-01-02")],
                                     False, 8.0, .25)
        self.assertAlmostEqual(report["loss"], self.expected_loss(.8, .6, 8, .25), places=6)
        self.assertEqual(report["loss_type"], "gallery_arcface")
        self.assertEqual(report["loss_details"]["class_count"], 2)
        self.assertEqual(report["loss_details"]["probe_count"], 1)
        self.assertEqual(report["loss_details"]["scale"], 8)
        self.assertEqual(report["loss_details"]["margin"], .25)
        self.assertEqual(report["cross_day_loss"], report["loss"])
        self.assertEqual(report["closed_set"]["rank1"], 1)
        self.assertNotIn("verification", report)
        # Arbitrary manifest labels cannot change a gallery-local target.
        changed = [dict(item, label=999) for item in self.gallery_rows]
        repeated = evaluate_embeddings(self.gallery, changed, np.array([[.8, .6]]),
                                       [row("a", "pa", "2020-01-02", 555)], False, 8, .25)
        self.assertEqual(repeated["loss"], report["loss"])

    def test_multiple_templates_use_max_cosine_and_are_scale_invariant(self):
        gallery = np.array([[0., 3.], [-2., 0.], [4., 0.]])
        rows = [row("b", "gb"), row("a", "ga1"), row("a", "ga2")]
        report = evaluate_embeddings(gallery, rows, np.array([[8., 6.]]), [row("a", "pa")],
                                     False, 8, .25)
        self.assertAlmostEqual(report["loss"], self.expected_loss(.8, .6, 8, .25), places=6)
        self.assertEqual(report["closed_set"]["gallery_template_count"], 3)
        self.assertEqual(report["closed_set"]["rank1"], 1)
        self.assertIn("no centroids", report["loss_details"]["center_rule"])
        reordered = evaluate_embeddings(gallery[::-1], rows[::-1], np.array([[.8, .6]]),
                                        [row("a", "pa")], False, 8, .25)
        self.assertEqual(report["loss"], reordered["loss"])

    def test_crossday_keeps_impostors_and_averages_only_selected_probes(self):
        gallery_rows = [row("a", "ga", "2020-01-01"), row("b", "gb", "2020-01-02")]
        probe = np.array([[.2, math.sqrt(.96)], [.8, .6]])
        probe_rows = [row("a", "pa1", "2020-01-02"), row("a", "pa2", "2020-01-01")]
        report = evaluate_embeddings(self.gallery, gallery_rows, probe, probe_rows, False, 8, .25)
        first = self.expected_loss(.2, math.sqrt(.96), 8, .25)
        second = self.expected_loss(.8, .6, 8, .25)
        self.assertAlmostEqual(report["loss"], (first + second) / 2, places=6)
        self.assertAlmostEqual(report["cross_day_loss"], first, places=6)
        self.assertEqual(report["cross_day_closed_set"]["gallery_identity_count"], 2)
        self.assertEqual(report["cross_day_closed_set"]["rank1"], 0)
        self.assertEqual(report["loss_details"]["cross_day_probe_count"], 1)

    def test_no_crossday_probes_produce_null_loss_and_zero_probe_count(self):
        report = evaluate_embeddings(self.gallery, self.gallery_rows, np.array([[.8, .6]]),
                                     [row("a", "pa")])
        self.assertIsNone(report["cross_day_loss"])
        self.assertEqual(report["cross_day_closed_set"]["probe_count"], 0)
        self.assertEqual(report["loss_details"]["cross_day_probe_count"], 0)

    def test_known_identity_session_and_class_count_guards(self):
        for rows, pattern in [([row("c", "pa")], "every identity in gallery"),
                              ([row("a", "ga")], "same identity/session")]:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                evaluate_embeddings(self.gallery, self.gallery_rows, np.array([[.8, .6]]), rows)
        with self.assertRaisesRegex(ValueError, "at least two gallery identities"):
            evaluate_embeddings(self.gallery[:1], self.gallery_rows[:1], np.array([[.8, .6]]), [row("a", "pa")])

    def test_rejects_nonfinite_zero_misaligned_or_empty_vectors(self):
        cases = [(np.array([[np.nan, 0.]]), [row("a", "pa")], "finite 2D"),
                 (np.zeros((1, 2)), [row("a", "pa")], "nonzero norm"),
                 (np.array([[1., 0.]]), [], "embedding count differ"),
                 (np.array([[1., 0., 0.]]), [row("a", "pa")], "dimensions differ"),
                 (np.array([1., 0.]), [row("a", "pa")], "finite 2D"),
                 (np.empty((0, 2)), [], "at least one probe")]
        for probe, rows, pattern in cases:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                evaluate_embeddings(self.gallery, self.gallery_rows, probe, rows)

    def test_evaluate_model_preserves_rng_weights_buffers_and_existing_gradients(self):
        model = EmbeddingOnlyModel()
        model.weight.grad = torch.full_like(model.weight, .3)
        prior_state = copy.deepcopy(model.state_dict())
        prior_grad = model.weight.grad.clone()
        gallery = EmbeddingDataset([[3., 0.], [0., 2.]], self.gallery_rows)
        probe = EmbeddingDataset([[8., 6.]], [row("a", "pa", "2020-01-02")])
        torch.manual_seed(2468)
        prior_rng = torch.get_rng_state().clone()
        report, gallery_vectors, probe_vectors = evaluate_model(model, gallery, probe,
                                                                 "cpu", 1, 0, False, 8, .25)
        torch.testing.assert_close(torch.get_rng_state(), prior_rng, rtol=0, atol=0)
        torch.testing.assert_close(model.weight.grad, prior_grad, rtol=0, atol=0)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, prior_state[name], rtol=0, atol=0)
        np.testing.assert_allclose(gallery_vectors, self.gallery)
        np.testing.assert_allclose(probe_vectors, [[.8, .6]], atol=1e-6)
        self.assertFalse(model.training)
        self.assertAlmostEqual(report["loss"], self.expected_loss(.8, .6, 8, .25), places=5)


if __name__ == "__main__":
    unittest.main()
