"""Numerical and recovery checks; synthetic fixtures make no quality claim."""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from faceid.data import decode_normals, masked_resize, preprocess_arrays
from faceid.evaluate import (evaluate_embeddings, identification_metrics, load_checkpoint,
                            verification_metrics)
from faceid.infer import rank_templates
from faceid.models import GlobalMeanPool2d, build_model
from faceid.train import (capture_rng, optimizer_step, restore_rng, seed_everything, train,
                          validate_resume)


class PreprocessingTests(unittest.TestCase):
    def test_decode_preserves_stored_components_and_rejects_invalid(self):
        encoded = np.array([[[1, .5, .5], [.5, 1, .5], [.5, .5, 1]],
                            [[0, 0, 0], [.5, .5, .5], [np.nan, .5, 1]]], dtype=np.float32)
        vectors, mask = decode_normals(encoded)
        torch.testing.assert_close(vectors[:, 0], torch.eye(3))
        self.assertTrue(mask[0].all())
        self.assertFalse(mask[1].any())
        self.assertTrue(torch.isfinite(vectors).all())
        self.assertEqual(float(vectors[:, 1].abs().sum()), 0)

    def test_masked_interpolation_preserves_direction_and_aspect(self):
        normals = np.empty((4, 8, 3), np.float32)
        normals[:] = [.5, .5, 1.0]
        normals[1:3, 3:5] = np.nan
        vectors, mask = decode_normals(normals)
        resized, valid = masked_resize(vectors, mask, 16, renormalize=True)
        self.assertEqual(tuple(resized.shape), (3, 16, 16))
        self.assertFalse(valid[:4].any())
        self.assertFalse(valid[12:].any())
        lengths = torch.linalg.vector_norm(resized, dim=0)
        torch.testing.assert_close(lengths[valid], torch.ones_like(lengths[valid]))
        self.assertEqual(float(resized[:2].abs().max()), 0)
        self.assertEqual(float(resized[:, ~valid].abs().sum()), 0)

    def test_opposing_vectors_do_not_create_nan_after_cancellation(self):
        vectors = torch.tensor([[[1., -1.]], [[0., 0.]], [[0., 0.]]])
        resized, valid = masked_resize(vectors, torch.ones(1, 2, dtype=torch.bool), 9, True)
        self.assertTrue(torch.isfinite(resized).all())
        lengths = torch.linalg.vector_norm(resized, dim=0)
        torch.testing.assert_close(lengths[valid], torch.ones_like(lengths[valid]))

    def test_fusion_keeps_albedo_hdr_values(self):
        normal = np.broadcast_to([.5, .5, 1.], (8, 8, 3)).astype(np.float32)
        albedo = np.full((8, 8, 3), 2.5, np.float32)
        result = preprocess_arrays(normal, albedo, 8, "normal_albedo")
        self.assertEqual(tuple(result.shape), (6, 8, 8))
        torch.testing.assert_close(result[3:], torch.full((3, 8, 8), 2.5))
        with self.assertRaisesRegex(ValueError, "requires an albedo"):
            preprocess_arrays(normal, None, 8, "normal_albedo")


class MatchingTests(unittest.TestCase):
    def test_rank_identities_not_individual_templates(self):
        gallery = np.array([[10., 0.], [1., .01], [0., 9.]])
        probe = np.array([[0., 5.], [5., 0.]])
        metrics = identification_metrics(gallery, ["a", "a", "b"], probe, ["b", "a"])
        self.assertEqual(metrics["rank1"], 1.0)
        self.assertEqual(metrics["gallery_identity_count"], 2)
        self.assertEqual(metrics["rank5_effective_k"], 2)
        self.assertFalse(metrics["threshold_used"])
        ranked = rank_templates(probe[0], gallery, ["a", "a", "b"])
        self.assertEqual(ranked[0]["id"], "b")
        self.assertAlmostEqual(ranked[0]["cosine_similarity"], 1)

    def test_crossday_eligibility_excludes_no_genuine_pair(self):
        embeddings = np.eye(2)
        allowed = np.array([[False, True], [True, True]])
        metrics = identification_metrics(embeddings, ["a", "b"], embeddings, ["a", "b"], allowed)
        self.assertEqual(metrics["probe_count"], 1)
        self.assertEqual(metrics["excluded_probe_count"], 1)
        self.assertEqual(metrics["rank1"], 1)

    def test_crossday_subset_retains_same_day_impostor_competitor(self):
        gallery = np.eye(2)
        gallery_rows = [{"id": "a", "session": "ga", "capture_date": "2020-01-01"},
                        {"id": "b", "session": "gb", "capture_date": "2020-01-02"}]
        probe = np.array([[.2, .98]])
        probe_rows = [{"id": "a", "session": "pa", "capture_date": "2020-01-02"}]
        metrics = evaluate_embeddings(gallery, gallery_rows, probe, probe_rows)
        crossday = metrics["cross_day_closed_set"]
        self.assertEqual(crossday["probe_count"], 1)
        self.assertEqual(crossday["gallery_identity_count"], 2)
        self.assertEqual(crossday["rank1"], 0)
        self.assertEqual(metrics["cross_day_verification"]["impostor_pairs"], 1)

    def test_roc_ties_and_unresolved_small_far(self):
        perfect = verification_metrics(np.array([.9, .8, .2, .1]), np.array([True, True, False, False]))
        self.assertEqual(perfect["eer_interpolated"], 0)
        self.assertEqual(perfect["auc"], 1)
        self.assertEqual(perfect["tar_at_far"]["0.001"]["tar"], 1)
        self.assertFalse(perfect["tar_at_far"]["0.001"]["target_resolved"])
        tied = verification_metrics(np.ones(4), np.array([True, True, False, False]))
        self.assertEqual(tied["eer_interpolated"], .5)
        self.assertEqual(tied["auc"], .5)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        seed_everything(37, 2)

    def test_two_independent_branches_receive_finite_gradient(self):
        config = {"model": "tiny_conv", "modality": "normal_albedo", "embedding_dim": 8, "pretrained": False}
        model = build_model(config, 2)
        first = next(model.backbones["normal"].parameters())
        second = next(model.backbones["albedo"].parameters())
        self.assertIsNot(first, second)
        inputs = torch.randn(2, 6, 16, 16)
        torch.nn.functional.cross_entropy(model(inputs), torch.tensor([0, 1])).backward()
        self.assertTrue(torch.isfinite(first.grad).all())
        self.assertTrue(torch.isfinite(second.grad).all())
        self.assertGreater(float(first.grad.abs().sum()), 0)
        self.assertGreater(float(second.grad.abs().sum()), 0)
        torch.testing.assert_close(model.embed(inputs).norm(dim=1), torch.ones(2))

    def test_global_mean_pool_matches_adaptive_output_and_gradient_cpu(self):
        first = torch.randn(2, 3, 7, 11, dtype=torch.float64, requires_grad=True)
        second = first.detach().clone().requires_grad_()
        expected = torch.nn.AdaptiveAvgPool2d(1)(first)
        actual = GlobalMeanPool2d()(second)
        torch.testing.assert_close(actual, expected)
        upstream = torch.randn_like(actual)
        expected.backward(upstream)
        actual.backward(upstream)
        torch.testing.assert_close(second.grad, first.grad)
        model = build_model({"model": "tiny_conv", "modality": "normal_albedo", "embedding_dim": 8,
                             "pretrained": False}, 2)
        self.assertFalse(any(isinstance(module, torch.nn.AdaptiveAvgPool2d) for module in model.modules()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable locally")
    def test_global_mean_pool_backward_with_strict_determinism_cuda(self):
        inputs = torch.randn(2, 3, 7, 11, device="cuda", requires_grad=True)
        GlobalMeanPool2d()(inputs).square().sum().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_rng_recovery_restores_loader_and_torch(self):
        generator = torch.Generator().manual_seed(11)
        state = capture_rng(generator)
        self.assertEqual(state["torch"].dtype, torch.uint8)
        self.assertEqual(state["loader"].dtype, torch.uint8)
        self.assertEqual(state["torch"].device.type, "cpu")
        self.assertTrue(all(value.dtype == torch.uint8 and value.device.type == "cpu"
                            for value in state["cuda"]))
        expected = torch.rand(4)
        expected_order = torch.randperm(9, generator=generator)
        restore_rng(state, generator)
        torch.testing.assert_close(torch.rand(4), expected)
        torch.testing.assert_close(torch.randperm(9, generator=generator), expected_order)

    def test_amp_real_float16_overflow_skips_then_recovers(self):
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.0)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scaler = torch.amp.GradScaler("cpu", init_scale=65536)
        skipped = 0
        for _ in range(10):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cpu", dtype=torch.float16):
                output = model(torch.tensor([[2.0]]))
                loss = output.float().square().sum()
            self.assertTrue(torch.isfinite(loss))
            scaler.scale(loss).backward()
            before = model.weight.detach().clone()
            step = optimizer_step(optimizer, scaler, model.parameters())
            json.dumps(step, allow_nan=False)
            if not step["step_applied"]:
                skipped += 1
                self.assertLess(step["scale_after"], step["scale_before"])
                self.assertIsNone(step["gradient_l2_before_clip"])
                torch.testing.assert_close(model.weight, before, rtol=0, atol=0)
            else:
                self.assertTrue(step["gradients_finite"])
                self.assertLess(float(model.weight.detach()), float(before))
                break
        else:
            self.fail("AMP did not recover a finite update after loss-scale backoff")
        self.assertGreater(skipped, 0)

    def test_full_precision_nonfinite_gradient_stays_an_error(self):
        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.SGD([parameter], lr=.1)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        parameter.grad = torch.full_like(parameter, float("inf"))
        with self.assertRaisesRegex(FloatingPointError, "AMP disabled"):
            optimizer_step(optimizer, scaler, [parameter])
        torch.testing.assert_close(parameter, torch.ones(1))

    def test_checkpoint_roundtrip_exact_resumed_training_and_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._make_synthetic_protocol(root)
            config = {"model": "tiny_conv", "modality": "normal_albedo", "image_size": 16,
                      "embedding_dim": 8, "pretrained": False, "freeze_epochs": 1, "epochs": 3,
                      "batch_size": 2, "backbone_lr": .005, "head_lr": .01, "weight_decay": 0,
                      "seed": 37, "workers": 0, "device": "cpu", "amp": False, "num_threads": 2,
                      "train_manifest": "train.csv", "validation_gallery_manifest": "gallery.csv",
                      "validation_probe_manifest": "probe.csv", "data_root": ".", "output_dir": "whole"}
            whole_config = root / "whole.json"
            whole_config.write_text(json.dumps(config), encoding="utf-8")
            config["output_dir"] = "split"
            split_config = root / "split.json"
            split_config.write_text(json.dumps(config), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                train(whole_config)
                partial = train(split_config, stop_after_epochs=1)
                self.assertFalse(partial["training_complete"])
                train(split_config, resume=str(root / "split/last.pt"))
            whole, model_whole = load_checkpoint(root / "whole/last.pt")
            split, model_split = load_checkpoint(root / "split/last.pt")
            for key in whole["model_state"]:
                torch.testing.assert_close(whole["model_state"][key], split["model_state"][key], rtol=0, atol=0)
            x = torch.randn(2, 6, 16, 16)
            torch.testing.assert_close(model_whole.embed(x), model_split.embed(x), rtol=0, atol=0)
            self.assertEqual(split["epoch"], 2)
            self.assertEqual(split["schedule_state"]["next_epoch"], 3)
            self.assertEqual(len(split["class_map"]), 2)
            self.assertTrue(all(row["gradients_finite"] for row in split["history"]))
            events = [json.loads(line) for line in (root / "split/training_events.jsonl").read_text().splitlines()]
            self.assertEqual(events[0]["event"], "training_start")
            self.assertEqual(events[0]["workers"], 0)
            self.assertFalse(events[0]["amp_enabled"])
            self.assertTrue(any(event["event"] == "batch_progress" for event in events))
            self.assertTrue(any(event["event"] == "validation_start" for event in events))
            self.assertTrue(split["history"][0]["backbone_frozen"])
            self.assertFalse(split["history"][1]["backbone_frozen"])
            # No new epochs or validation improvement: the prior selected model
            # must remain available after moving to a new cloud output folder.
            original_best_hash = hashlib.sha256((root / "split/best.pt").read_bytes()).hexdigest()
            config["output_dir"] = "relocated"
            relocated_config = root / "relocated.json"
            relocated_config.write_text(json.dumps(config), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                relocated_report = train(relocated_config, resume=str(root / "split/last.pt"))
            relocated_best = root / "relocated/best.pt"
            self.assertEqual(hashlib.sha256(relocated_best.read_bytes()).hexdigest(), original_best_hash)
            self.assertTrue((root / "relocated/last.pt").is_file())
            self.assertEqual(relocated_report["epochs_this_invocation"], 0)
            resolved = json.loads((root / "relocated/resolved_config.json").read_text())
            self.assertEqual(resolved["output_dir"], str((root / "relocated").resolve()))
            isolated = root / "isolated"
            isolated.mkdir()
            shutil.copyfile(root / "split/last.pt", isolated / "last.pt")
            config["output_dir"] = "missing_best_output"
            missing_config = root / "missing.json"
            missing_config.write_text(json.dumps(config), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(FileNotFoundError, "sibling best.pt"):
                train(missing_config, resume=str(isolated / "last.pt"))
            invalid_best = copy.deepcopy(split)
            invalid_best["class_map"] = {"wrong": 0}
            torch.save(invalid_best, isolated / "best.pt")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "class map"):
                train(missing_config, resume=str(isolated / "last.pt"))
            invalid_best["class_map"] = split["class_map"]
            invalid_best["best_rank1"] = 9.0
            torch.save(invalid_best, isolated / "best.pt")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "best score/epoch"):
                train(missing_config, resume=str(isolated / "last.pt"))
            broken = copy.deepcopy(split["manifest_sha256"])
            broken["train_manifest"] = "changed"
            with self.assertRaisesRegex(ValueError, "SHA256"):
                validate_resume(split, split["config"], broken, split["class_map"])
            changed = dict(split["config"], image_size=32)
            with self.assertRaisesRegex(ValueError, "config changed"):
                validate_resume(split, changed, split["manifest_sha256"], split["class_map"])
            relocated = dict(split["config"], data_root="/new/cloud/mount",
                             train_manifest="/new/cloud/train.csv", validation_gallery_manifest="/new/cloud/gallery.csv",
                             validation_probe_manifest="/new/cloud/probe.csv")
            validate_resume(split, relocated, split["manifest_sha256"], split["class_map"])
            with self.assertRaisesRegex(ValueError, "class map"):
                validate_resume(split, split["config"], split["manifest_sha256"], {"other": 0})

    @staticmethod
    def _make_synthetic_protocol(root: Path):
        train_rows, gallery_rows, probe_rows = [], [], []
        for identity in range(4):
            for session in range(2):
                normal = np.broadcast_to([.5, .5, 1.], (12, 16, 3)).astype(np.float32)
                # Pattern differs by identity and is unchanged across sessions.
                albedo = np.zeros((12, 16, 3), np.float32)
                albedo[:, :, identity % 3] = .25 + identity * .2
                normal_path, albedo_path = f"n{identity}_{session}.npy", f"a{identity}_{session}.npy"
                np.save(root / normal_path, normal)
                np.save(root / albedo_path, albedo)
                row = {"id": str(identity), "session": f"2020-01-0{session+1}_12-00-00",
                       "normal_path": normal_path, "albedo_path": albedo_path,
                       "label": identity if identity < 2 else -1,
                       "capture_date": f"2020-01-0{session+1}", "source_split": "synthetic"}
                if identity < 2:
                    train_rows.append(row)
                elif session == 0:
                    gallery_rows.append(row)
                else:
                    probe_rows.append(row)
        for filename, rows in [("train.csv", train_rows), ("gallery.csv", gallery_rows), ("probe.csv", probe_rows)]:
            with (root / filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
