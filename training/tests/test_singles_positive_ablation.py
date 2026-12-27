"""C1TD/C1SD/C1PD: the C1T/C1S/C1P losses with C1's batches (single-session identities as augmented-view positives)."""
import json
import unittest
from pathlib import Path

import torch

from faceid.contrastive import contrastive_loss, resolve_contrastive

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "training/configs/contrastive"
RUNS = {"C1TD": ("triplet_only", "C1T_small_contrastive_align_singles_negative_triplet_only"),
        "C1SD": ("supcon_only", "C1S_small_contrastive_align_singles_negative_supcon_only"),
        "C1PD": ("pairwise_only", "C1P_small_contrastive_align_singles_negative_pairwise_only")}
LOSS_KEYS = {"triplet_weight", "supcon_weight", "pairwise_weight", "pairwise_margin"}


def load(stem):
    return json.loads((CONFIGS / f"{stem}.json").read_text(encoding="utf-8"))


class SinglesPositiveAblationTests(unittest.TestCase):
    def test_only_the_loss_differs_from_c1(self):
        c1 = load("C1_small_contrastive_align")
        for eid, (suffix, old_stem) in RUNS.items():
            new = load(f"{eid}_small_contrastive_align_{suffix}")
            top = {k for k in c1.keys() | new.keys() if c1.get(k) != new.get(k)}
            self.assertEqual(top, {"contrastive", "experiment_id", "output_dir"}, eid)
            changed = {k for k in c1["contrastive"].keys() | new["contrastive"].keys()
                       if c1["contrastive"].get(k) != new["contrastive"].get(k)}
            self.assertLessEqual(changed, LOSS_KEYS, eid)
            old = load(old_stem)["contrastive"]
            self.assertEqual({k: old.get(k) for k in LOSS_KEYS}, {k: new["contrastive"].get(k) for k in LOSS_KEYS}, eid)
            self.assertNotIn("negative_only_slots", new["contrastive"])

    def test_repeated_single_session_views_are_positives(self):
        params = resolve_contrastive(load("C1PD_small_contrastive_align_pairwise_only")["contrastive"])
        embeddings = torch.nn.functional.normalize(torch.randn(8, 16), dim=1).requires_grad_()
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])  # identity 1 = one session repeated as 4 views
        loss, stats = contrastive_loss(embeddings, labels, params)
        self.assertEqual(stats["valid_anchor_count"], 8)
        loss.backward()
        self.assertGreater(float(embeddings.grad[4:].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
