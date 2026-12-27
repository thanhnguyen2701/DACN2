"""Identity-balanced retrieval scores and explicit checkpoint selection contracts."""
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
from unittest.mock import patch

import numpy as np
import torch

from faceid.data import FaceDataset
from faceid.evaluate import evaluate_embeddings, identification_metrics, load_checkpoint, main as evaluate_main
from faceid.sampling import IdentityBalancedBatchSampler, PKBatchSampler
from faceid.train import (DEFAULT_SELECTION_METRIC, SELECTION_METRICS, load_config,
                          make_training_loader, selection_score, train, validate_resume)


class MacroIdentificationTests(unittest.TestCase):
    def test_many_probes_from_one_identity_do_not_dominate_macro_rank1_or_rank5(self):
        gallery = np.eye(6)
        probes = np.array([[1., 0., 0., 0., 0., 0.]] * 9 + [[1., 1., 1., 1., 1., -1.]])
        result = identification_metrics(gallery, list("abcdef"), probes, ["a"] * 9 + ["f"])
        self.assertEqual(result["probe_count"], 10)
        self.assertEqual(result["identity_count"], 2)
        self.assertEqual(result["gallery_identity_count"], 6)
        self.assertEqual(result["rank1"], .9)
        self.assertEqual(result["rank5"], .9)
        self.assertEqual(result["macro_rank1"], .5)
        self.assertEqual(result["macro_rank5"], .5)
        # Exclusion removes a probe from both averaging denominators.
        allowed = np.ones((10, 6), dtype=bool)
        allowed[-1, -1] = False
        filtered = identification_metrics(gallery, list("abcdef"), probes, ["a"] * 9 + ["f"], allowed)
        self.assertEqual(filtered["identity_count"], 1)
        self.assertEqual(filtered["excluded_probe_count"], 1)
        self.assertEqual(filtered["macro_rank1"], 1.)

    def test_crossday_recomputes_identity_denominator_and_keeps_the_gallery(self):
        gallery_rows = [{"id": identity, "session": "g" + identity, "capture_date": "2020-01-01"}
                        for identity in "ab"]
        probe_rows = [{"id": "a", "session": f"a{i}", "capture_date": "2020-01-02" if i == 0 else "2020-01-01"}
                      for i in range(9)]
        probe_rows.append({"id": "b", "session": "b", "capture_date": "2020-01-01"})
        result = evaluate_embeddings(np.eye(2), gallery_rows, np.array([[1., 0.]] * 10), probe_rows, False)
        self.assertEqual(result["closed_set"]["rank1"], .9)
        self.assertEqual(result["closed_set"]["macro_rank1"], .5)
        crossday = result["cross_day_closed_set"]
        self.assertEqual(crossday["identity_count"], 1)
        self.assertEqual(crossday["gallery_identity_count"], 2)
        self.assertEqual(crossday["probe_count"], 1)
        self.assertEqual(crossday["macro_rank1"], 1.)
        self.assertEqual(crossday["macro_rank5"], 1.)
        for row in probe_rows:
            row["capture_date"] = "2020-01-01"
        empty = evaluate_embeddings(np.eye(2), gallery_rows, np.array([[1., 0.]] * 10), probe_rows, False)["cross_day_closed_set"]
        self.assertEqual(empty["identity_count"], 0)
        self.assertIsNone(empty["macro_rank1"])
        self.assertIsNone(empty["macro_rank5"])
        with self.assertRaisesRegex(ValueError, "eligible validation probes"):
            selection_score({"cross_day_closed_set": empty}, "validation.cross_day_closed_set.macro_rank1")


class SelectionLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        manifests = {name: [] for name in ("train", "gallery", "probe", "test_gallery", "test_probe")}
        for identity in range(6):
            for session in range(2):
                normal = np.broadcast_to([.5, .5, 1.], (8, 8, 3)).astype(np.float32).copy()
                albedo = np.zeros((8, 8, 3), np.float32)
                albedo[:, :, identity % 3] = .2 + identity * .15
                normal_path, albedo_path = f"n{identity}_{session}.npy", f"a{identity}_{session}.npy"
                np.save(self.root / normal_path, normal)
                np.save(self.root / albedo_path, albedo)
                row = {"id": str(identity), "session": f"2020-01-0{session + 1}_12-00-00",
                       "normal_path": normal_path, "albedo_path": albedo_path,
                       "label": identity if identity < 2 else -1,
                       "capture_date": f"2020-01-0{session + 1}"}
                role = "train" if identity < 2 else "gallery" if session == 0 else "probe"
                if identity >= 4:
                    role = "test_gallery" if session == 0 else "test_probe"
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
            "loss_type": "arcface", "train_manifest": "train.csv",
            "validation_gallery_manifest": "gallery.csv", "validation_probe_manifest": "probe.csv",
            "data_root": ".", "output_dir": "run",
        }
        # An epoch with the best pooled score deliberately differs from the
        # epoch with the best per-ID cross-day score; the final macro tie keeps 2.
        self.reports = []
        for micro, macro in [(.9, .4), (.7, .8), (.95, .8)]:
            metrics = {"closed_set": {"rank1": micro, "rank5": 1., "macro_rank1": micro, "macro_rank5": 1., "identity_count": 2},
                       "cross_day_closed_set": {"rank1": .6, "rank5": 1., "macro_rank1": macro, "macro_rank5": 1., "identity_count": 2},
                       "loss": 2., "loss_type": "gallery_arcface", "cross_day_loss": 2.}
            self.reports.append((metrics, None, None))

    def tearDown(self):
        self.temporary.cleanup()

    def config_file(self, name, **updates):
        path = self.root / f"{name}.json"
        path.write_text(json.dumps({**self.config, "output_dir": name, **updates}), encoding="utf-8")
        return path

    def quiet_train(self, path, reports, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()), patch("faceid.train.evaluate_model", side_effect=copy.deepcopy(reports)):
            return train(path, **kwargs)

    def test_macro_selection_resume_relocation_and_legacy_micro_fields(self):
        metric = "validation.cross_day_closed_set.macro_rank1"
        whole_path = self.config_file("whole", selection_metric=metric)
        whole_report = self.quiet_train(whole_path, self.reports)
        split_path = self.config_file("split", selection_metric=metric)
        self.quiet_train(split_path, self.reports[:1], stop_after_epochs=1)
        resumed_report = self.quiet_train(split_path, self.reports[1:], resume=str(self.root / "split/last.pt"))
        whole, _ = load_checkpoint(self.root / "whole/last.pt")
        last, _ = load_checkpoint(self.root / "split/last.pt")
        best, _ = load_checkpoint(self.root / "split/best.pt")
        for name in whole["model_state"]:
            torch.testing.assert_close(whole["model_state"][name], last["model_state"][name], rtol=0, atol=0)
        for report in [whole_report, resumed_report]:
            self.assertEqual(report["selection_metric"], metric)
            self.assertEqual(report["best_selection_score"], .8)
            self.assertEqual(report["selected_epoch"], 2)
            self.assertEqual(report["selected_validation_rank1"], .7)
            self.assertEqual(report["best_validation_rank1"], .95)
        self.assertEqual(best["epoch"], 1)
        self.assertEqual(best["best_rank1"], .9)
        self.assertEqual(last["best_rank1"], .95)
        self.assertEqual(last["best_selection_score"], .8)
        prior_hash = hashlib.sha256((self.root / "split/best.pt").read_bytes()).hexdigest()
        relocated = self.quiet_train(self.config_file("relocated", selection_metric=metric), [],
                                     resume=str(self.root / "split/last.pt"))
        self.assertEqual(relocated["epochs_this_invocation"], 0)
        self.assertEqual(relocated["selected_epoch"], 2)
        self.assertEqual(hashlib.sha256((self.root / "relocated/best.pt").read_bytes()).hexdigest(), prior_hash)
        changed = {**last["config"], "selection_metric": DEFAULT_SELECTION_METRIC}
        with self.assertRaisesRegex(ValueError, "config changed.*selection_metric"):
            validate_resume(last, changed, last["manifest_sha256"], last["class_map"])
        corrupted = copy.deepcopy(last)
        corrupted["best_selection_score"] = .9
        with self.assertRaisesRegex(ValueError, "best score/epoch"):
            validate_resume(corrupted, last["config"], last["manifest_sha256"], last["class_map"])

    def test_resume_repairs_stale_best_when_last_is_the_selected_epoch(self):
        # An interruption between writing last.pt and best.pt at a new best epoch leaves best.pt one selection behind.
        metric = "validation.cross_day_closed_set.macro_rank1"
        self.quiet_train(self.config_file("early", selection_metric=metric), self.reports[:1], stop_after_epochs=1)
        path = self.config_file("stale", selection_metric=metric)
        self.quiet_train(path, self.reports[:2], stop_after_epochs=2)
        shutil.copyfile(self.root / "early/best.pt", self.root / "stale/best.pt")  # epoch 1, while last.pt selects 2
        last_hash = hashlib.sha256((self.root / "stale/last.pt").read_bytes()).hexdigest()
        report = self.quiet_train(path, self.reports[2:], resume=str(self.root / "stale/last.pt"))
        self.assertEqual(report["selected_epoch"], 2)
        self.assertEqual(hashlib.sha256((self.root / "stale/best.pt").read_bytes()).hexdigest(), last_hash)
        best, _ = load_checkpoint(self.root / "stale/best.pt")
        self.assertEqual(best["epoch"], 1)

    def test_legacy_checkpoint_without_new_fields_resumes_default_selection(self):
        path = self.config_file("legacy")
        self.quiet_train(path, self.reports[:1], stop_after_epochs=1)
        for name in ["last.pt", "best.pt"]:
            file = self.root / "legacy" / name
            checkpoint = torch.load(file, map_location="cpu", weights_only=True)
            for field in ["selection_metric", "best_selection_score", "selected_epoch", "selected_validation_rank1", "best_validation_rank1"]:
                checkpoint.pop(field, None)
            for field in ["selection_metric", "pk_prefer_cross_day", "identity_balance_capture_dates"]:
                checkpoint["config"].pop(field, None)
            for record in checkpoint["history"]:
                record.pop("selection_metric", None)
                record.pop("selection_score", None)
                for cohort in ["closed_set", "cross_day_closed_set"]:
                    for field in ["macro_rank1", "macro_rank5", "identity_count"]:
                        record["validation"][cohort].pop(field, None)
            torch.save(checkpoint, file)
        report = self.quiet_train(path, self.reports[1:], resume=str(self.root / "legacy/last.pt"))
        self.assertEqual(report["selection_metric"], DEFAULT_SELECTION_METRIC)
        self.assertEqual(report["best_selection_score"], .95)
        self.assertEqual(report["selected_validation_rank1"], .95)
        self.assertEqual(report["selected_epoch"], 3)

    def test_standalone_test_reports_selected_checkpoint_and_manifest_provenance(self):
        metric = "validation.cross_day_closed_set.macro_rank1"
        self.quiet_train(self.config_file("standalone", selection_metric=metric), self.reports)
        checkpoint_file = self.root / "standalone/best.pt"
        output = self.root / "standalone/test_metrics.json"
        arguments = ["evaluate", "--checkpoint", str(checkpoint_file), "--split", "test",
                     "--gallery", str(self.root / "test_gallery.csv"), "--probe", str(self.root / "test_probe.csv"),
                     "--output", str(output)]
        with patch("sys.argv", arguments), contextlib.redirect_stdout(io.StringIO()) as stdout:
            evaluate_main()
        report = json.loads(output.read_text(encoding="utf-8"))
        compact = json.loads(stdout.getvalue())
        checkpoint, _ = load_checkpoint(checkpoint_file)
        self.assertEqual(report["checkpoint_epoch"], 2)
        self.assertEqual(report["selection_metric"], metric)
        self.assertEqual(report["manifest_sha256"], checkpoint["manifest_sha256"])
        self.assertNotIn("test_gallery_manifest", checkpoint["manifest_sha256"])
        for name, source in [("checkpoint_sha256", checkpoint_file),
                             ("gallery_manifest_sha256", self.root / "test_gallery.csv"),
                             ("probe_manifest_sha256", self.root / "test_probe.csv")]:
            expected = hashlib.sha256(source.read_bytes()).hexdigest()
            self.assertEqual(report[name], expected)
            self.assertEqual(compact[name], expected)
        self.assertEqual(compact["checkpoint_epoch"], report["checkpoint_epoch"])
        self.assertEqual(report["closed_set"]["identity_count"], 2)
        self.assertEqual(report["cross_day_closed_set"]["identity_count"], 2)

    def test_selection_whitelist_and_no_crossday_preflight(self):
        for metric in SELECTION_METRICS:
            self.assertEqual(load_config(self.config_file("valid", selection_metric=metric))["selection_metric"], metric)
        for metric in ["test.closed_set.rank1", "validation.closed_set.rank5", None, True, []]:
            with self.subTest(metric=metric), self.assertRaisesRegex(ValueError, "selection_metric"):
                load_config(self.config_file("invalid", selection_metric=metric))
        probe = self.root / "probe.csv"
        with probe.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row["capture_date"] = "2020-01-01"
        with probe.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        # Distinct sessions remain necessary; only the supplied capture date changes.
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "cross-day validation probes"):
            train(self.config_file("empty", selection_metric="validation.cross_day_closed_set.rank1"))
        self.assertFalse((self.root / "empty/last.pt").exists())

    def test_balanced_loader_options_and_resumed_epoch_sequences(self):
        for sampler, options, expected in [
            ("identity_balanced", {"identity_balance_capture_dates": True}, IdentityBalancedBatchSampler),
            ("pk", {"pk_prefer_cross_day": True, "pk_identities": 2, "pk_sessions": 2, "batch_size": 4}, PKBatchSampler),
        ]:
            with self.subTest(sampler=sampler):
                settings = {"sampler_type": sampler, "batches_per_epoch": 3, **options}
                config_path = self.config_file(sampler + "_whole", **settings)
                config = load_config(config_path)
                dataset = FaceDataset(config["train_manifest"], config["data_root"], config["image_size"], config["modality"])
                loader = make_training_loader(dataset, config)
                self.assertIsInstance(loader.batch_sampler, expected)
                self.assertEqual(len(loader), 3)
                self.quiet_train(config_path, self.reports)
                split_path = self.config_file(sampler + "_split", **settings)
                self.quiet_train(split_path, self.reports[:1], stop_after_epochs=1)
                self.quiet_train(split_path, self.reports[1:], resume=str(self.root / (sampler + "_split") / "last.pt"))
                whole, _ = load_checkpoint(self.root / (sampler + "_whole") / "last.pt")
                split, _ = load_checkpoint(self.root / (sampler + "_split") / "last.pt")
                self.assertEqual([row["batch_sequence_sha256"] for row in whole["history"]],
                                 [row["batch_sequence_sha256"] for row in split["history"]])
                for name in whole["model_state"]:
                    torch.testing.assert_close(whole["model_state"][name], split["model_state"][name], rtol=0, atol=0)
                changed = {**split["config"], next(iter(options)): False}
                with self.assertRaisesRegex(ValueError, "config changed"):
                    validate_resume(split, changed, split["manifest_sha256"], split["class_map"])
        for changes in [
            {"identity_balance_capture_dates": "true"}, {"pk_prefer_cross_day": 1},
            {"identity_balance_capture_dates": True}, {"pk_prefer_cross_day": True},
            {"sampler_type": "identity_balanced", "batches_per_epoch": 0},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_config(self.config_file("bad_sampler", **changes))


if __name__ == "__main__":
    unittest.main()
