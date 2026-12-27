"""Multi-task attribute heads (C1V5MT / C1V5MTD) and the protocol v5 configs."""
import json
import unittest
from pathlib import Path

import torch

from faceid.models import AttributeAttention, DeterministicAdaptivePool2d, FaceEncoder
from faceid.train import class_balanced_weights, load_config, resolve_attribute_heads

CONFIGS = Path(__file__).resolve().parents[1] / "configs/contrastive"
HEADS = {"attributes": ["Spectacles", "Emotion"], "mode": "shared", "hidden": 16, "balancing": "uncertainty", "weight": 1.0}
V5 = {"C1V5": "C1V5_small_contrastive_align_protocol_v5.json",
      "C1V5R2": "C1V5R2_small_contrastive_align_protocol_v5_capture_shift_cross_period.json",
      "C1V5P2D": "C1V5P2D_small_contrastive_align_protocol_v5_digiface_init.json",
      "C1V5R2P2D": "C1V5R2P2D_small_contrastive_align_protocol_v5_capture_shift_cross_period_digiface_init.json",
      "C1V5MT": "C1V5MT_small_contrastive_align_protocol_v5_r2p2d_mtl_shared.json",
      "C1V5MTD": "C1V5MTD_small_contrastive_align_protocol_v5_r2p2d_mtl_disentangle.json",
      "C1V5R2MTR": "C1V5R2MTR_small_contrastive_align_protocol_v5_capture_shift_cross_period_mtl_reference.json",
      "C1V5MTR": "C1V5MTR_small_contrastive_align_protocol_v5_mtl_reference.json",
      "C1V5R2MTC": "C1V5R2MTC_small_contrastive_align_protocol_v5_capture_shift_cross_period_mtl_confusion.json"}
CONFUSION = {"attributes": ["Spectacles", "Emotion", "Pose"], "loss": "confusion", "weight": 0.3}
REFERENCE_ORDER = ["Spectacles", "Facial_Hair", "Emotion", "Pose", "Gender"]
V4 = {"C1V5": "C1V4_small_contrastive_align_protocol_v4.json",
      "C1V5R2": "C1V4R2_small_contrastive_align_protocol_v4_capture_shift_cross_period.json",
      "C1V5P2D": "C1V4P2D_small_contrastive_align_protocol_v4_digiface_init.json",
      "C1V5R2P2D": "C1V4R2P2D_small_contrastive_align_protocol_v4_capture_shift_cross_period_digiface_init.json"}


def build(heads, seed=0):
    torch.manual_seed(seed)
    return FaceEncoder("tiny_conv", "normal_albedo", 16, 4, False, loss_type="contrastive", attribute_heads=heads)


class AttributeHeadsTest(unittest.TestCase):
    def test_config_guards(self):
        self.assertIsNone(resolve_attribute_heads(None, None))
        self.assertEqual(resolve_attribute_heads(dict(HEADS), "labels.csv")["attributes"], ["Spectacles", "Emotion"])
        for bad in ({**HEADS, "attributes": ["Age"]}, {**HEADS, "attributes": []}, {**HEADS, "mode": "grl"},
                    {**HEADS, "balancing": "gradnorm"}, {**HEADS, "weight": 0}, {**HEADS, "hidden": 4},
                    {**HEADS, "extra": 1}):
            with self.assertRaises(ValueError):
                resolve_attribute_heads(bad, "labels.csv")
        with self.assertRaises(ValueError):
            resolve_attribute_heads(dict(HEADS), None)

    def test_class_balanced_weights(self):
        labels = torch.tensor([[0, 1], [0, 0], [1, 0], [0, 0]])
        weights = class_balanced_weights(labels)
        self.assertTrue(torch.allclose(weights[0], torch.tensor([4 / 6, 4 / 2])))
        with self.assertRaises(ValueError):
            class_balanced_weights(torch.zeros(3, 1, dtype=torch.long))

    def test_shared_heads_keep_identity_path(self):
        plain = build(None)
        shared = build(HEADS)
        state = shared.state_dict()
        for key, value in plain.state_dict().items():  # created last: same init for every other module
            self.assertTrue(torch.equal(value, state[key]), key)
        plain.eval(), shared.eval()
        x = torch.randn(3, 6, 32, 32)
        with torch.no_grad():
            embedding, logits = shared.embed_with_attributes(x)
            self.assertTrue(torch.allclose(embedding, plain.embed(x)))
            self.assertTrue(torch.allclose(shared.embed(x), embedding))
        self.assertEqual(set(logits), {"Spectacles", "Emotion"})
        self.assertEqual(tuple(logits["Emotion"].shape), (3, 2))

    def test_disentangle_splits_feature_maps_and_trains(self):
        model = build({**HEADS, "mode": "disentangle"})
        x = torch.randn(4, 6, 32, 32)
        embedding, logits = model.embed_with_attributes(x)
        self.assertEqual(tuple(embedding.shape), (4, 16))
        self.assertTrue(torch.allclose(embedding.norm(dim=1), torch.ones(4), atol=1e-5))
        labels = torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]])
        losses = torch.stack([torch.nn.functional.cross_entropy(logits[a], labels[:, i])
                              for i, a in enumerate(["Spectacles", "Emotion"])])
        loss = model.attribute_heads.weighted_loss(losses) + embedding.sum()
        self.assertAlmostEqual(float(model.attribute_heads.weighted_loss(losses)), float(0.5 * losses.sum()), places=5)
        loss.backward()
        for name in ("backbones.normal.0.weight", "attribute_heads.log_vars", "projection.0.weight"):
            self.assertIsNotNone(dict(model.named_parameters())[name].grad, name)
        attention = model.attribute_heads.attention["normal"][0]
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in attention.parameters()))

    def test_adversarial_config_guards(self):
        resolved = resolve_attribute_heads({**HEADS, "mode": "disentangle", "adversarial": True}, "labels.csv")
        self.assertTrue(resolved["adversarial"])
        self.assertNotIn("adversarial", resolve_attribute_heads({**HEADS, "adversarial": False}, "labels.csv"))
        for bad in ({**HEADS, "adversarial": True}, {**HEADS, "mode": "disentangle", "adversarial": 1}):
            with self.assertRaises(ValueError):
                resolve_attribute_heads(bad, "labels.csv")

    def test_adversarial_heads_reverse_gradient_on_remainder(self):
        heads = {**HEADS, "attributes": REFERENCE_ORDER, "mode": "disentangle", "adversarial": True}
        plain, model = build({**heads, "adversarial": False}), build(heads)
        state = model.state_dict()
        for key, value in plain.state_dict().items():  # adversary modules are created last
            if key != "attribute_heads.log_vars":
                self.assertTrue(torch.equal(value, state[key]), key)
        self.assertEqual(model.attribute_heads.task_names, REFERENCE_ORDER + [f"{a}:adversary" for a in REFERENCE_ORDER])
        self.assertEqual(tuple(model.attribute_heads.log_vars.shape), (10,))
        model.eval(), plain.eval()
        x = torch.randn(4, 6, 32, 32)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model.embed(x), plain.embed(x)))  # the adversary never changes the forward pass
        model.train()
        _, logits = model.embed_with_attributes(x)
        self.assertEqual(set(logits), set(model.attribute_heads.task_names))
        # Gradient of an adversary loss reaching the backbone is the negative of the same path without reversal.
        loss = logits["Gender:adversary"].sum()
        weight = model.backbones["normal"][0].weight
        reversed_grad = torch.autograd.grad(loss, weight, retain_graph=True)[0]
        model.attribute_heads.grl_coefficient = -1.0
        _, logits = model.embed_with_attributes(x)
        plain_grad = torch.autograd.grad(logits["Gender:adversary"].sum(), weight)[0]
        self.assertTrue(torch.allclose(reversed_grad, -plain_grad, atol=1e-5))
        model.attribute_heads.grl_coefficient = 1.0
        head = model.attribute_heads.adversary_heads["Gender"].weight
        self.assertIsNotNone(torch.autograd.grad(model.embed_with_attributes(x)[1]["Gender:adversary"].sum(), head)[0])

    def test_confusion_config_guards(self):
        heads = {**HEADS, "attributes": REFERENCE_ORDER, "mode": "disentangle"}
        self.assertEqual(resolve_attribute_heads({**heads, "adversarial": dict(CONFUSION)}, "labels.csv")["adversarial"],
                         CONFUSION)
        for bad in ({**CONFUSION, "attributes": ["Age"]}, {**CONFUSION, "attributes": []}, {**CONFUSION, "loss": "reverse"},
                    {**CONFUSION, "weight": 0}, {**CONFUSION, "extra": 1}):
            with self.assertRaises(ValueError):
                resolve_attribute_heads({**heads, "adversarial": bad}, "labels.csv")
        with self.assertRaises(ValueError):  # adversary attribute without its attribute head
            resolve_attribute_heads({**HEADS, "mode": "disentangle", "adversarial": dict(CONFUSION)}, "labels.csv")

    def test_confusion_adversary_trains_head_and_features_separately(self):
        heads = {**HEADS, "attributes": REFERENCE_ORDER, "mode": "disentangle"}
        plain, model = build(heads), build({**heads, "adversarial": dict(CONFUSION)})
        state = model.state_dict()
        for key, value in plain.state_dict().items():  # same init for every non-adversary module, same 5 log_vars
            self.assertTrue(torch.equal(value, state[key]), key)
        attributes = model.attribute_heads
        self.assertEqual(attributes.task_names, REFERENCE_ORDER)  # adversaries are not uncertainty tasks
        self.assertEqual(attributes.report_names, REFERENCE_ORDER + [f"{a}:adversary" for a in CONFUSION["attributes"]])
        self.assertEqual(set(attributes.adversary_heads), set(CONFUSION["attributes"]))
        model.eval(), plain.eval()
        x = torch.randn(4, 6, 32, 32)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model.embed(x), plain.embed(x)))
        model.train()
        _, logits = model.embed_with_attributes(x)
        self.assertEqual(set(logits), set(REFERENCE_ORDER) | {f"{a}:{kind}" for a in CONFUSION["attributes"]
                                                               for kind in ("adversary", "confusion")})
        self.assertTrue(torch.allclose(logits["Pose:adversary"], logits["Pose:confusion"]))  # same head, same input
        backbone, head = model.backbones["normal"][0].weight, attributes.adversary_heads["Pose"].weight
        # Head loss: trains the head, never the features.
        grads = torch.autograd.grad(logits["Pose:adversary"].sum(), [backbone, head], retain_graph=True, allow_unused=True)
        self.assertIsNone(grads[0])
        self.assertIsNotNone(grads[1])
        # Confusion loss: trains the features, never the head; bounded below by ln 2 (uniform prediction).
        confusion = -torch.nn.functional.log_softmax(logits["Pose:confusion"], dim=1).mean(dim=1).mean()
        self.assertGreaterEqual(float(confusion.detach()), float(torch.log(torch.tensor(2.0))) - 1e-6)
        grads = torch.autograd.grad(confusion, [backbone, head], allow_unused=True)
        self.assertIsNotNone(grads[0])
        self.assertIsNone(grads[1])

    def test_confusion_ramp_starts_after_unfreezing(self):
        from faceid.train import confusion_ramp
        config = {"freeze_epochs": 2, "epochs": 25}
        self.assertEqual(confusion_ramp(config, 0, 10, 100), 0.0)
        self.assertEqual(confusion_ramp(config, 1, 100, 100), 0.0)
        values = [confusion_ramp(config, e, 50, 100) for e in range(2, 25)]
        self.assertTrue(all(a < b for a, b in zip(values, values[1:])))
        self.assertGreater(confusion_ramp(config, 24, 100, 100), 0.99)

    def test_attention_is_an_exact_split(self):
        attention = AttributeAttention(8).eval()
        x = torch.randn(2, 8, 7, 7)
        remainder, attribute = attention(x)
        self.assertTrue(torch.allclose(remainder + attribute, x, atol=1e-6))

    def test_deterministic_pools_match_builtin(self):
        x = torch.randn(2, 3, 7, 5, requires_grad=True)
        for size in (1, 2, 3, 4):
            for mode, builtin in (("avg", torch.nn.AdaptiveAvgPool2d), ("max", torch.nn.AdaptiveMaxPool2d)):
                self.assertTrue(torch.allclose(DeterministicAdaptivePool2d(mode, size)(x), builtin(size)(x)), (mode, size))
        y = x.detach().clone().requires_grad_(True)
        DeterministicAdaptivePool2d("max", 3)(x).sum().backward()
        torch.nn.AdaptiveMaxPool2d(3)(y).sum().backward()
        self.assertTrue(torch.allclose(x.grad, y.grad))  # no ties in random data

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA only: the CPU adaptive pool kernels are deterministic")
    def test_attention_backward_under_cuda_determinism(self):
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            attention = AttributeAttention(32).cuda()
            x = torch.randn(4, 32, 7, 7, device="cuda", requires_grad=True)
            with torch.autocast("cuda", dtype=torch.float16):
                rest, attribute = attention(x)
            (rest.float().sum() + attribute.float().pow(2).sum()).backward()
            self.assertTrue(torch.isfinite(x.grad).all())
        finally:
            torch.use_deterministic_algorithms(previous)

    def test_checkpoint_round_trip(self):
        model = build({**HEADS, "mode": "disentangle"})
        clone = build({**HEADS, "mode": "disentangle"}, seed=1)
        clone.load_state_dict(model.state_dict(), strict=True)
        model.eval(), clone.eval()
        x = torch.randn(2, 6, 32, 32)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model.embed(x), clone.embed(x)))


class V5ConfigTest(unittest.TestCase):
    def load(self, name):
        return json.loads((CONFIGS / name).read_text(encoding="utf-8"))

    def test_v5_runs_differ_from_v4_only_by_protocol(self):
        protocol_keys = {"train_manifest", "validation_gallery_manifest", "validation_probe_manifest", "output_dir",
                         "experiment_id", "train_group", "selection_metric"}
        for eid, v4_name in V4.items():
            v4, v5 = self.load(v4_name), self.load(V5[eid])
            self.assertEqual({k for k in v4.keys() | v5.keys() if v4.get(k) != v5.get(k)} - protocol_keys, set(), eid)
            self.assertIn("protocol_v5/train.csv", v5["train_manifest"])
            self.assertIn("protocol_v5/validation_probe.csv", v5["validation_probe_manifest"])
            self.assertIsNone(v5["test_gallery_manifest"])
            self.assertFalse(v5["monitor_test"])

    def test_multitask_runs_differ_from_r2p2d_only_by_heads(self):
        base = self.load(V5["C1V5R2P2D"])
        for eid, mode in (("C1V5MT", "shared"), ("C1V5MTD", "disentangle")):
            config = self.load(V5[eid])
            diff = {k for k in base.keys() | config.keys() if base.get(k) != config.get(k)}
            self.assertEqual(diff, {"attribute_heads", "attribute_labels_path", "output_dir", "experiment_id"}, eid)
            self.assertEqual(config["attribute_heads"]["mode"], mode)
            self.assertEqual(config["attribute_heads"]["attributes"], ["Spectacles", "Emotion"])
            self.assertIn("protocol_v5/attribute_labels.csv", config["attribute_labels_path"])

    def test_reference_multitask_runs_differ_from_imagenet_bases_only_by_heads(self):
        for eid, base_id in (("C1V5R2MTR", "C1V5R2"), ("C1V5MTR", "C1V5")):
            base, config = self.load(V5[base_id]), self.load(V5[eid])
            diff = {k for k in base.keys() | config.keys() if base.get(k) != config.get(k)}
            self.assertEqual(diff, {"attribute_heads", "attribute_labels_path", "output_dir", "experiment_id"}, eid)
            self.assertNotIn("backbone_init_path", config)  # ImageNet, not DigiFace
            self.assertTrue(config["pretrained"])
            self.assertEqual(config["attribute_heads"], {"attributes": REFERENCE_ORDER, "mode": "disentangle",
                             "hidden": 128, "balancing": "uncertainty", "weight": 1.0, "adversarial": True})

    def test_confusion_run_differs_from_c1v5r2_only_by_heads(self):
        base, config = self.load(V5["C1V5R2"]), self.load(V5["C1V5R2MTC"])
        diff = {k for k in base.keys() | config.keys() if base.get(k) != config.get(k)}
        self.assertEqual(diff, {"attribute_heads", "attribute_labels_path", "output_dir", "experiment_id"})
        self.assertNotIn("backbone_init_path", config)
        self.assertEqual(config["attribute_heads"], {"attributes": REFERENCE_ORDER, "mode": "disentangle", "hidden": 128,
                         "balancing": "uncertainty", "weight": 1.0, "adversarial": CONFUSION})

    def test_v5_configs_load(self):
        for name in V5.values():
            config = load_config(CONFIGS / name)
            self.assertEqual(config["selection_metric"], "validation.closed_set.rank1")

    def test_catalog_hashes(self):
        import hashlib
        catalog = json.loads((CONFIGS / "catalog.json").read_text(encoding="utf-8"))
        entries = {e["experiment_id"]: e for e in catalog["experiments"]}
        for eid, name in V5.items():
            self.assertEqual(entries[eid]["config"], name)
            self.assertEqual(entries[eid]["config_sha256"], hashlib.sha256((CONFIGS / name).read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
