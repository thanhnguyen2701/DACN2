"""ArcFace training, unseen split monitoring and checkpoint lifecycle regressions."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from faceid.evaluate import load_checkpoint
from faceid.train import load_config, train, validate_resume


class TrainingMonitoringTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        manifests = {name: [] for name in ("train", "validation_gallery", "validation_probe", "test_gallery", "test_probe")}
        for identity in range(6):
            for session in range(2):
                normal = np.broadcast_to([.5, .5, 1.], (12, 16, 3)).astype(np.float32)
                albedo = np.zeros((12, 16, 3), np.float32)
                albedo[:, :, identity % 3] = .2 + identity * .15
                normal_path, albedo_path = f"n{identity}_{session}.npy", f"a{identity}_{session}.npy"
                np.save(self.root / normal_path, normal)
                np.save(self.root / albedo_path, albedo)
                row = {"id": str(identity), "session": f"2020-01-0{session+1}_12-00-00",
                       "normal_path": normal_path, "albedo_path": albedo_path,
                       "label": identity if identity < 2 else -1,
                       "capture_date": f"2020-01-0{session+1}", "source_split": "synthetic"}
                split = "train" if identity < 2 else ("validation" if identity < 4 else "test")
                role = split if split == "train" else f"{split}_{'gallery' if session == 0 else 'probe'}"
                manifests[role].append(row)
        for name, rows in manifests.items():
            with (self.root / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        self.config = {
            "model": "tiny_conv", "modality": "normal_albedo", "image_size": 16,
            "embedding_dim": 8, "pretrained": False, "freeze_epochs": 1, "epochs": 3,
            "batch_size": 2, "backbone_lr": .005, "head_lr": .01, "weight_decay": .01,
            "seed": 37, "workers": 0, "device": "cpu", "amp": False, "num_threads": 2,
            "loss_type": "arcface", "arcface_scale": 16.0, "arcface_margin": .3,
            "monitor_test": True, "train_manifest": "train.csv",
            "validation_gallery_manifest": "validation_gallery.csv",
            "validation_probe_manifest": "validation_probe.csv",
            "test_gallery_manifest": "test_gallery.csv", "test_probe_manifest": "test_probe.csv",
            "data_root": ".", "output_dir": "run",
        }

    def tearDown(self):
        self.temporary.cleanup()

    def config_file(self, name, **updates):
        config = {**self.config, "output_dir": name, **updates}
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def quiet_train(self, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return train(*args, **kwargs)

    def test_monitored_losses_resume_exactly_and_select_only_validation(self):
        report = self.quiet_train(self.config_file("whole"))
        split_config = self.config_file("split")
        self.quiet_train(split_config, stop_after_epochs=1)
        resumed = self.quiet_train(split_config, resume=str(self.root / "split/last.pt"))
        whole, _ = load_checkpoint(self.root / "whole/last.pt")
        split, _ = load_checkpoint(self.root / "split/last.pt")
        for key in whole["model_state"]:
            torch.testing.assert_close(whole["model_state"][key], split["model_state"][key], rtol=0, atol=0)
        self.assertEqual(len(split["history"]), 3)
        for record in split["history"]:
            for key in ("train_loss", "validation_loss", "test_loss"):
                self.assertTrue(math.isfinite(record[key]))
            self.assertEqual(record["validation_loss"], record["validation"]["loss"])
            self.assertEqual(record["test_loss"], record["test"]["loss"])
            self.assertEqual(record["evaluation_loss_type"], "gallery_arcface")
            self.assertEqual(record["train_loss_type"], "arcface")
        self.assertTrue(report["test_used"])
        self.assertFalse(report["test_used_for_selection"])
        self.assertEqual(resumed["selection_metric"], "validation.closed_set.rank1")
        self.assertIn("blind", resumed["test_usage"])
        self.assertIn("test_gallery_manifest", split["manifest_sha256"])
        best, _ = load_checkpoint(self.root / "split/best.pt")
        ranks = [r["validation"]["closed_set"]["rank1"] for r in split["history"]]
        self.assertEqual(best["epoch"], ranks.index(max(ranks)))
        self.assertEqual(report["last_test_loss"], whole["history"][-1]["test_loss"])
        events = [json.loads(line) for line in (self.root / "split/training_events.jsonl").read_text().splitlines()]
        self.assertEqual(sum(e["event"] == "test_monitoring_start" for e in events), 3)

    def test_test_monitoring_does_not_change_training_weights_or_selection(self):
        self.quiet_train(self.config_file("monitored"))
        plain_report = self.quiet_train(self.config_file("plain", monitor_test=False))
        monitored, _ = load_checkpoint(self.root / "monitored/last.pt")
        plain, _ = load_checkpoint(self.root / "plain/last.pt")
        for key in plain["model_state"]:
            torch.testing.assert_close(monitored["model_state"][key], plain["model_state"][key], rtol=0, atol=0)
        torch.testing.assert_close(monitored["rng_state"]["torch"], plain["rng_state"]["torch"], rtol=0, atol=0)
        self.assertEqual(monitored["best_rank1"], plain["best_rank1"])
        for record in plain["history"]:
            self.assertIsNone(record["test_loss"])
            self.assertIsNone(record["test"])
        self.assertFalse(plain_report["test_used"])

    def test_invalid_monitoring_config_and_loss_hyperparameters_fail(self):
        for changes, message in [
            ({"test_probe_manifest": None}, "requires"),
            ({"monitor_test": "true"}, "boolean"),
            ({"loss_type": "unknown"}, "loss_type"),
            ({"arcface_scale": float("nan")}, "finite"),
            ({"arcface_scale": 0}, "scale"),
            ({"arcface_margin": math.pi / 2}, "margin"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                load_config(self.config_file("invalid", **changes))

    def test_test_identity_and_session_leakage_is_rejected(self):
        path = self.root / "test_gallery.csv"
        original = path.read_text(encoding="utf-8")
        path.write_text((self.root / "validation_gallery.csv").read_text(encoding="utf-8"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.quiet_train(self.config_file("overlap"))
        path.write_text(original, encoding="utf-8")
        path.write_text((self.root / "test_probe.csv").read_text(encoding="utf-8"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sessions overlap"):
            self.quiet_train(self.config_file("session_overlap"))

    def test_resume_rejects_objective_or_test_manifest_change(self):
        config_file = self.config_file("partial")
        self.quiet_train(config_file, stop_after_epochs=1)
        checkpoint, _ = load_checkpoint(self.root / "partial/last.pt")
        changed = {**checkpoint["config"], "loss_type": "cross_entropy"}
        with self.assertRaisesRegex(ValueError, "config changed"):
            validate_resume(checkpoint, changed, checkpoint["manifest_sha256"], checkpoint["class_map"])
        hashes = {**checkpoint["manifest_sha256"], "test_probe_manifest": "changed"}
        with self.assertRaisesRegex(ValueError, "SHA256"):
            validate_resume(checkpoint, checkpoint["config"], hashes, checkpoint["class_map"])

    def test_legacy_ce_checkpoint_can_resume_with_defaulted_new_config_fields(self):
        legacy = {**self.config, "output_dir": "legacy"}
        for key in ("loss_type", "arcface_scale", "arcface_margin", "monitor_test", "test_gallery_manifest", "test_probe_manifest"):
            legacy.pop(key)
        path = self.root / "legacy.json"
        path.write_text(json.dumps(legacy), encoding="utf-8")
        self.quiet_train(path, stop_after_epochs=1)
        # Match the serialized config shape of a checkpoint written by the CE trainer.
        for name in ("last.pt", "best.pt"):
            file = self.root / "legacy" / name
            checkpoint = torch.load(file, map_location="cpu", weights_only=True)
            for key in ("loss_type", "arcface_scale", "arcface_margin", "monitor_test"):
                checkpoint["config"].pop(key)
            torch.save(checkpoint, file)
        report = self.quiet_train(path, resume=str(self.root / "legacy/last.pt"))
        self.assertTrue(report["training_complete"])
        self.assertEqual(report["loss_type"], "cross_entropy")
        self.assertFalse(report["test_used"])


if __name__ == "__main__":
    unittest.main()
