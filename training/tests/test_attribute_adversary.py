"""Attribute adversary (C1V4E): gradient reversal, config guards, label loading, unchanged baseline models."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from faceid.models import FaceEncoder, GradientReversal
from faceid.train import grl_coefficient, load_attribute_labels, resolve_attribute_adversary

CONFIGS = Path(__file__).resolve().parents[1] / "configs/contrastive"
ADVERSARY = {"attributes": ["Emotion"], "weight": 1.0, "grl_max": 0.5, "hidden": 16}


class AttributeAdversaryTest(unittest.TestCase):
    def test_gradient_reversal(self):
        x = torch.ones(3, 4, requires_grad=True)
        GradientReversal.apply(x, 0.5).sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.full((3, 4), -0.5)))

    def test_schedule(self):
        self.assertEqual(grl_coefficient(0.0, 0.5), 0.0)
        self.assertAlmostEqual(grl_coefficient(1.0, 0.5), 0.5, places=3)
        self.assertLess(grl_coefficient(0.1, 0.5), grl_coefficient(0.5, 0.5))

    def test_config_guards(self):
        self.assertIsNone(resolve_attribute_adversary(None, None))
        self.assertEqual(resolve_attribute_adversary(dict(ADVERSARY), "labels.csv")["attributes"], ["Emotion"])
        for bad in ({**ADVERSARY, "attributes": ["Gender"]},      # identity attribute: never removed
                    {**ADVERSARY, "attributes": []}, {**ADVERSARY, "weight": 0},
                    {**ADVERSARY, "extra": 1}):
            with self.assertRaises(ValueError):
                resolve_attribute_adversary(bad, "labels.csv")
        with self.assertRaises(ValueError):
            resolve_attribute_adversary(dict(ADVERSARY), None)
        with self.assertRaises(ValueError):
            resolve_attribute_adversary(None, "labels.csv")

    def test_labels(self):
        path = Path(tempfile.mkdtemp()) / "labels.csv"
        path.write_text("id,session,Emotion,Pose\n1,a,1,0\n2,b,0,1\n", encoding="utf-8")
        rows = [{"id": "2", "session": "b"}, {"id": "1", "session": "a"}]
        self.assertEqual(load_attribute_labels(path, rows, ["Emotion", "Pose"]).tolist(), [[0, 1], [1, 0]])
        with self.assertRaises(ValueError):
            load_attribute_labels(path, rows + [{"id": "3", "session": "c"}], ["Emotion"])

    def test_other_modules_keep_their_initialization(self):
        def build(adversary):
            torch.manual_seed(0)
            return FaceEncoder("tiny_conv", "normal_albedo", 16, 4, False, loss_type="contrastive",
                               attribute_adversary=adversary)
        plain, adversarial = build(None), build(ADVERSARY)
        adversarial_state = adversarial.state_dict()
        for key, value in plain.state_dict().items():
            self.assertTrue(torch.equal(value, adversarial_state[key]), key)
        self.assertEqual(set(adversarial_state) - set(plain.state_dict()),
                         {k for k in adversarial_state if k.startswith("attribute_adversary.")})
        self.assertIsNone(plain.attribute_adversary)
        x = torch.randn(2, 6, 32, 32)
        self.assertTrue(torch.allclose(plain.embed(x), adversarial.embed(x)))

    def test_c1v4e_differs_from_c1v4_only_by_adversary(self):
        base = json.loads((CONFIGS / "C1V4_small_contrastive_align_protocol_v4.json").read_text(encoding="utf-8"))
        run = json.loads((CONFIGS / "C1V4E_small_contrastive_align_protocol_v4_emotion_adversary.json").read_text(encoding="utf-8"))
        changed = {k for k in base.keys() | run.keys() if base.get(k) != run.get(k)}
        self.assertEqual(changed, {"attribute_adversary", "attribute_labels_path", "experiment_id", "output_dir"})
        self.assertEqual(run["attribute_adversary"]["attributes"], ["Emotion"])
        catalog = json.loads((CONFIGS / "catalog.json").read_text(encoding="utf-8"))
        entry = next(e for e in catalog["experiments"] if e["experiment_id"] == "C1V4E")
        self.assertEqual(entry["comparison_id"], "C1V4")


if __name__ == "__main__":
    unittest.main()
