import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from faceid.contrastive import (ContrastivePKSampler, CrossBatchMemory, contrastive_loss, load_teacher,
                                resolve_contrastive, teacher_neighbors)
from faceid.losses import batch_hard_triplet_loss, supervised_contrastive_loss


def make_rows():
    rows = []
    # Identity A: three dates; B: one session; C..F: two sessions same/different dates.
    spec = {"A": ["2008-01-01", "2008-01-01", "2008-02-01", "2008-03-01"], "B": ["2008-01-05"],
            "C": ["2008-01-01", "2008-01-02"], "D": ["2008-01-01", "2008-01-01"],
            "E": ["2008-05-01", "2008-06-01"], "F": ["2008-07-01"]}
    for label, (identity, dates) in enumerate(spec.items()):
        for position, value in enumerate(dates):
            rows.append({"id": identity, "session": f"{value}_{position:02d}", "capture_date": value, "label": label})
    return rows


class ContrastiveTests(unittest.TestCase):
    def test_resolve_defaults_and_validation(self):
        params = resolve_contrastive(None)
        self.assertEqual(params["pk_slots"], 4)
        with self.assertRaises(ValueError):
            resolve_contrastive({"distill_weight": 1.0})
        with self.assertRaises(ValueError):
            resolve_contrastive({"triplet_weight": 0, "supcon_weight": 0})
        with self.assertRaises(ValueError):
            resolve_contrastive({"bogus": 1})

    def test_sampler_shapes_determinism_and_cross_day_slots(self):
        rows = make_rows()
        sampler = ContrastivePKSampler(rows, 3, 4, 20, seed=7)
        first, again = list(sampler), list(ContrastivePKSampler(rows, 3, 4, 20, seed=7))
        self.assertEqual(first, again)
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))
        seen = set()
        for batch in first:
            self.assertEqual(len(batch), 12)
            identities = {rows[i]["id"] for i in batch}
            self.assertEqual(len(identities), 3)
            for identity in identities:
                slots = [i for i in batch if rows[i]["id"] == identity]
                self.assertEqual(len(slots), 4)
                available_dates = {r["capture_date"] for r in rows if r["id"] == identity}
                # Cross-day first: the first min(K, dates) distinct dates are all present.
                self.assertEqual(len({rows[i]["capture_date"] for i in slots}), min(4, len(available_dates)))
            seen.update(batch)
        self.assertEqual(seen, set(range(len(rows))))

    def test_sampler_hard_neighbours(self):
        rows = make_rows()
        neighbors = {identity: ["A", "B", "C", "D", "E", "F"] for identity in "ABCDEF"}
        for identity in neighbors:
            neighbors[identity] = [n for n in neighbors[identity] if n != identity]
        sampler = ContrastivePKSampler(rows, 4, 2, 10, seed=1, neighbors=neighbors, hard_fraction=0.5)
        for batch in sampler:
            self.assertEqual(len({rows[i]["id"] for i in batch}), 4)

    def test_triplet_and_supcon_match_existing_without_memory(self):
        generator = torch.Generator().manual_seed(0)
        embeddings = F.normalize(torch.randn(12, 16, generator=generator), dim=1)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        params = resolve_contrastive({"triplet_weight": 1.0, "supcon_weight": 0.0, "triplet_margin": 0.2})
        ours, _ = contrastive_loss(embeddings, labels, params)
        reference, _ = batch_hard_triplet_loss(embeddings, labels, 0.2)
        self.assertAlmostEqual(float(ours), float(reference), places=6)
        params = resolve_contrastive({"triplet_weight": 0.0, "supcon_weight": 1.0, "supcon_temperature": 0.1})
        ours, _ = contrastive_loss(embeddings, labels, params)
        reference, _ = supervised_contrastive_loss(embeddings, labels, 0.1)
        self.assertAlmostEqual(float(ours), float(reference), places=5)

    def test_pairwise_loss_terms(self):
        params = resolve_contrastive({"triplet_weight": 0.0, "supcon_weight": 0.0, "pairwise_weight": 1.0})
        labels = torch.tensor([0, 0, 1, 1])
        separated = torch.tensor([[1., 0.], [1., 0.], [-1., 0.], [-1., 0.]])
        loss, stats = contrastive_loss(separated, labels, params)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        self.assertEqual(stats["active_pairwise_negative_fraction"], 0.0)
        # Positives at cosine 0 cost 1; the negative costs 0.3 (cosine 0.8) and 0.1 (cosine 0.6) over the 0.5 margin.
        angle = math.acos(0.8)
        vectors = torch.tensor([[1., 0.], [0., 1.], [math.cos(angle), math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        grouped = torch.tensor([[1., 0.], [0., 1.]]).requires_grad_(True)
        loss, stats = contrastive_loss(grouped, torch.tensor([0, 0]), resolve_contrastive(
            {"triplet_weight": 0.0, "supcon_weight": 0.0, "pairwise_weight": 1.0}),
            memory=(vectors[2:3], torch.tensor([1])))
        self.assertAlmostEqual(stats["pairwise_loss"], 1.0 + (0.3 + 0.1) / 2, places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(grouped.grad).all())

    def test_pairwise_push_is_not_diluted_by_easy_memory_keys(self):
        params = resolve_contrastive({"triplet_weight": 0.0, "supcon_weight": 0.0, "pairwise_weight": 1.0})
        embeddings = F.normalize(torch.tensor([[1., 0.1], [1., -0.1], [-1., 0.3], [-1., -0.3]]), dim=1)
        labels = torch.tensor([0, 0, 1, 1])
        hard = (F.normalize(torch.tensor([[1., 0.2]]), dim=1), torch.tensor([9]))
        easy = (torch.tensor([[0., 1.]]).repeat(100, 1), torch.full((100,), 8))
        one, _ = contrastive_loss(embeddings, labels, params, memory=hard)
        many, _ = contrastive_loss(embeddings, labels, params, memory=(torch.cat([hard[0], easy[0]]), torch.cat([hard[1], easy[1]])))
        self.assertAlmostEqual(float(one), float(many), places=6)

    def test_pairwise_keys_leave_triplet_supcon_loss_unchanged(self):
        generator = torch.Generator().manual_seed(4)
        embeddings = F.normalize(torch.randn(12, 16, generator=generator), dim=1)
        labels = torch.arange(4).repeat_interleave(3)
        default, default_stats = contrastive_loss(embeddings, labels, resolve_contrastive(None))
        unused, _ = contrastive_loss(embeddings, labels, resolve_contrastive({"pairwise_margin": 0.9}))
        self.assertEqual(float(default), float(unused))
        self.assertNotIn("pairwise_loss", default_stats)
        with self.assertRaises(ValueError):
            resolve_contrastive({"pairwise_margin": 0.0})
        with self.assertRaises(ValueError):
            resolve_contrastive({"triplet_weight": 0, "supcon_weight": 0, "pairwise_weight": 0})

    def test_loss_ablation_configs_differ_from_c1_only_in_sampling_and_loss(self):
        root = Path(__file__).resolve().parents[1] / "configs/contrastive"
        load = lambda name: json.loads((root / name).read_text(encoding="utf-8"))
        c1 = load("C1_small_contrastive_align.json")
        singles = {"pk_identities": 6, "pk_slots": 4, "negative_only_slots": 8}
        expected = {"C1O_small_contrastive_align_singles_negative.json": {},
                    "C1T_small_contrastive_align_singles_negative_triplet_only.json": {"supcon_weight": 0.0},
                    "C1S_small_contrastive_align_singles_negative_supcon_only.json": {"triplet_weight": 0.0},
                    "C1P_small_contrastive_align_singles_negative_pairwise_only.json": {
                        "triplet_weight": 0.0, "supcon_weight": 0.0, "pairwise_weight": 1.0, "pairwise_margin": 0.5}}
        for name, change in expected.items():
            config = load(name)
            self.assertEqual(config["contrastive"], {**c1["contrastive"], **singles, **change}, name)
            differing = {k for k in {*c1, *config} if c1.get(k) != config.get(k)}
            self.assertEqual(differing, {"contrastive", "experiment_id", "output_dir"}, name)
            self.assertEqual(config["batch_size"], 32)

    def test_singles_only_appear_once_and_batches_keep_size(self):
        rows = [{"id": "S" + str(i), "session": "2024-01-01_a", "capture_date": "2024-01-01"} for i in range(6)]
        rows += [{"id": identity, "session": f"2024-01-0{day}_a", "capture_date": f"2024-01-0{day}"}
                 for identity in "ABCD" for day in (1, 2)]
        sampler = ContrastivePKSampler(rows, 2, 4, 30, seed=3, negative_only_slots=4)
        seen = set()
        for batch in sampler:
            ids = [rows[i]["id"] for i in batch]
            self.assertEqual(len(batch), 12)
            singles = [identity for identity in ids if identity.startswith("S")]
            self.assertEqual(len(singles), 4)
            self.assertEqual(len(set(singles)), 4)
            self.assertEqual(len({identity for identity in ids if not identity.startswith("S")}), 2)
            seen.update(ids)
        self.assertEqual(len(seen), 10)
        self.assertEqual(list(sampler), list(ContrastivePKSampler(rows, 2, 4, 30, seed=3, negative_only_slots=4)))
        with self.assertRaises(ValueError):
            ContrastivePKSampler(rows, 2, 4, 30, seed=3, negative_only_slots=7)
        with self.assertRaises(ValueError):
            resolve_contrastive({"negative_only_slots": 2, "hard_identity_fraction": 0.5, "pk_identities": 2}, has_teacher=True)

    def test_default_sampler_batches_unchanged_by_negative_only_option(self):
        rows = make_rows()
        self.assertEqual(list(ContrastivePKSampler(rows, 3, 4, 20, seed=7)),
                         list(ContrastivePKSampler(rows, 3, 4, 20, seed=7, negative_only_slots=0)))

    def test_single_session_identity_never_anchors_but_still_repels(self):
        params = resolve_contrastive({"pk_identities": 2, "pk_slots": 2, "negative_only_slots": 1, "memory_size": 4,
                                      "supcon_weight": 0.0})
        labels = torch.tensor([0, 0, 1, 1, 2])
        embeddings = F.normalize(torch.tensor([[1., 0.], [1., 0.02], [-1., 0.], [-1., 0.02], [1., 0.01]]), dim=1)
        stale = (embeddings[4:], torch.tensor([2]))  # memory holds an older embedding of the single image
        loss, stats = contrastive_loss(embeddings, labels, params, memory=stale)
        self.assertEqual(stats["valid_anchor_count"], 4)
        self.assertGreater(float(loss), 0.0)  # identity 2 sits on identity 0: it acts as a hard negative
        without, _ = contrastive_loss(embeddings[:4], labels[:4], params)
        self.assertEqual(float(without), 0.0)

    def test_memory_adds_hard_negatives_and_ring_buffer(self):
        labels = torch.tensor([0, 0, 1, 1])
        embeddings = F.normalize(torch.tensor([[1., 0.], [0.9, 0.1], [-1., 0.], [-0.9, -0.1]]), dim=1)
        params = resolve_contrastive({"triplet_weight": 1.0, "supcon_weight": 0.0, "triplet_margin": 0.2})
        easy, stats = contrastive_loss(embeddings, labels, params)
        self.assertEqual(float(easy), 0.0)
        memory = CrossBatchMemory(3, 2, "cpu")
        memory.enqueue(torch.tensor([[0.99, 0.05]]), torch.tensor([7]))
        hard, stats = contrastive_loss(embeddings, labels, params, memory=memory.get())
        self.assertGreater(float(hard), 0.0)
        self.assertEqual(stats["memory_keys"], 1)
        memory.enqueue(torch.randn(5, 2), torch.arange(5))
        stored, stored_labels = memory.get()
        self.assertEqual(len(stored), 3)
        self.assertEqual(sorted(stored_labels.tolist()), [2, 3, 4])
        restored = CrossBatchMemory(3, 2, "cpu")
        restored.load_state_dict(memory.state_dict())
        self.assertTrue(torch.equal(restored.get()[0], memory.get()[0]))

    def test_repeated_session_views_are_positives(self):
        labels = torch.tensor([0, 0, 1, 1])
        embeddings = F.normalize(torch.randn(4, 8, generator=torch.Generator().manual_seed(3)), dim=1)
        params = resolve_contrastive(None)
        loss, stats = contrastive_loss(embeddings, labels, params)
        self.assertEqual(stats["valid_anchor_count"], 4)
        self.assertTrue(math.isfinite(float(loss)))

    def test_distillation_zero_when_student_equals_teacher_and_gradients(self):
        teacher = F.normalize(torch.randn(8, 16, generator=torch.Generator().manual_seed(1)), dim=1)
        labels = torch.arange(4).repeat_interleave(2)
        params = resolve_contrastive({"triplet_weight": 0.0, "supcon_weight": 0.0, "distill_weight": 1.0}, has_teacher=True)
        loss, _ = contrastive_loss(teacher.clone(), labels, params, teacher=teacher)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        student = torch.randn(8, 16, requires_grad=True)
        loss, _ = contrastive_loss(student, labels, params, teacher=teacher)
        loss.backward()
        self.assertGreater(float(loss), 0.0)
        self.assertTrue(torch.isfinite(student.grad).all())

    def test_teacher_loading_alignment_and_neighbors(self):
        rows = make_rows()
        vectors = np.random.default_rng(0).normal(size=(len(rows), 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "teacher.npz"
            reverse = list(reversed(range(len(rows))))
            np.savez(path, train_emb=vectors[reverse], train_ids=np.array([rows[i]["id"] for i in reverse]),
                     train_sessions=np.array([rows[i]["session"] for i in reverse]))
            teacher = load_teacher(path, rows)
            self.assertTrue(torch.allclose(teacher, F.normalize(torch.from_numpy(vectors), dim=1), atol=1e-6))
            with self.assertRaises(ValueError):
                load_teacher(path, rows + [{"id": "Z", "session": "none"}])
        neighbors = teacher_neighbors(teacher, rows, 3)
        self.assertEqual(set(neighbors), set("ABCDEF"))
        self.assertTrue(all(identity not in values and len(values) == 3 for identity, values in neighbors.items()))

    def test_embedding_distillation_pulls_student_onto_teacher(self):
        teacher = F.normalize(torch.randn(8, 16, generator=torch.Generator().manual_seed(5)), dim=1)
        labels = torch.arange(4).repeat_interleave(2)
        params = resolve_contrastive({"triplet_weight": 0.0, "supcon_weight": 0.0,
                                      "embedding_distill_weight": 1.0}, has_teacher=True)
        loss, stats = contrastive_loss(teacher.clone(), labels, params, teacher=teacher)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        loss, stats = contrastive_loss(-teacher, labels, params, teacher=teacher)
        self.assertAlmostEqual(stats["embedding_distill_loss"], 2.0, places=5)
        with self.assertRaises(ValueError):
            contrastive_loss(torch.randn(8, 8), labels, params, teacher=teacher)
        with self.assertRaises(ValueError):
            resolve_contrastive({"embedding_distill_weight": 1.0})


if __name__ == "__main__":
    unittest.main()
