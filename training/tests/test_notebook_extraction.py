"""Recovered notebook evidence stays attributable, complete and unmodified."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from tools.extract_experiment_notebook import extract_notebook, parse_output_objects


class NotebookExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "completed.ipynb"
        self.run = self.root / "run"
        self.evidence = self.root / "evidence"

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def epoch(number, test_rank1):
        def metrics(rank1, loss):
            return {"closed_set": {"rank1": rank1, "rank5": 1.},
                    "cross_day_closed_set": {"rank1": rank1 - .1, "rank5": 1.},
                    "loss": loss, "loss_type": "gallery_arcface", "cross_day_loss": loss + .1}
        validation, test = metrics(.8, 2.), metrics(test_rank1, 3.)
        return {"epoch": number, "train_loss": .2 / number, "train_accuracy": 1.,
                "validation": validation, "test": test, "validation_loss": 2., "test_loss": 3.,
                "optimizer_steps": 4, "amp_skipped_steps": 0, "train_samples": 8,
                "epoch_wall_seconds": 10., "batch_sequence_sha256": f"batch-{number}"}

    def fixture(self, change_report=None, change_epoch=None, change_standalone=None):
        epochs = [self.epoch(2, .2), self.epoch(3, .95)]
        if change_epoch:
            change_epoch(epochs)
        report = {"epochs_completed": 3, "training_complete": True, "best_validation_rank1": .8,
                  "config": {"epochs": 3, "loss_type": "arcface", "seed": 37},
                  "preserved_best_on_resume": {"selected_epoch": 1, "selected_validation_rank1": .6},
                  "overfit_check": {"first_train_loss": 8.}, "amp_skipped_steps_total": 2,
                  "epoch_wall_seconds_total": 29., "best_checkpoint": "/cloud/best.pt"}
        if change_report:
            change_report(report)
        profile = {"seconds_per_step": .1, "peak_gpu_allocated_bytes": 100, "parameters": 200}
        standalone = {"split": "test", "rank1": .2, "rank5": 1., "loss": 3.,
                      "loss_type": "gallery_arcface", "cross_day_loss": 3.1}
        if change_standalone:
            change_standalone(standalone)
        streams = [json.dumps(profile, indent=2) + "\n" + repr(profile),
                   "\n".join(json.dumps(row) for row in epochs) + "\n" + json.dumps(report) + "\n" + repr(report),
                   repr(standalone)]
        notebook = {"metadata": {"kernelspec": {"name": "python3"}},
                    "cells": [{"cell_type": "code", "source": ["# Completed evidence; never execute"],
                               "outputs": [{"output_type": "stream", "name": "stdout", "text": [text]}]}
                              for text in streams]}
        self.source.write_text(json.dumps(notebook), encoding="utf-8")
        return notebook

    def extract(self):
        return extract_notebook(self.source, self.run, self.evidence)

    def history(self):
        return [json.loads(line) for line in (self.run / "metrics.jsonl").read_text().splitlines()]

    def test_json_repr_dedup_snapshot_and_only_available_epoch1_fields(self):
        self.fixture()
        original = self.source.read_bytes()
        provenance = self.extract()
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual((self.evidence / self.source.name).read_bytes(), original)
        self.assertEqual(provenance["raw_epoch_count"], 2)
        self.assertEqual(provenance["reconstructed_epochs"], [1])
        self.assertEqual(provenance["selected_epoch"], 2)
        first, second, third = self.history()
        self.assertEqual(first["train_loss"], 8.)
        self.assertEqual(first["validation"]["closed_set"]["rank1"], .6)
        for key in ("train_accuracy", "optimizer_steps", "amp_skipped_steps", "train_samples", "epoch_wall_seconds", "test"):
            self.assertIsNone(first[key])
        self.assertIsNone(first["validation"]["closed_set"]["rank5"])
        self.assertFalse(first["raw_epoch_record_available"])
        self.assertTrue(second["raw_epoch_record_available"])
        self.assertEqual(second["test"]["closed_set"]["rank1"], .2)
        self.assertEqual(third["test"]["closed_set"]["rank1"], .95)
        selected = json.loads((self.run / "test_metrics.json").read_text())
        self.assertEqual(selected["selected_epoch"], 2)
        self.assertEqual(selected["closed_set"]["rank1"], .2)
        self.assertFalse(selected["checkpoint_file_verified"])
        self.assertEqual(provenance["aggregate_measurement_notes"]["known_epoch_wall_seconds_sum"], 20.)
        self.assertEqual(provenance["aggregate_measurement_notes"]["reported_epoch_wall_seconds_total"], 29.)

    def test_standalone_evaluation_must_match_selected_epoch_not_best_test(self):
        self.fixture(change_standalone=lambda value: value.update(rank1=.95))
        with self.assertRaisesRegex(ValueError, "selected epoch"):
            self.extract()
        self.assertFalse(self.run.exists())

    def test_missing_middle_epoch_cannot_be_reconstructed(self):
        self.fixture(change_epoch=lambda epochs: epochs.pop(0))
        with self.assertRaisesRegex(ValueError, "cannot be reconstructed"):
            self.extract()

    def test_epoch1_needs_preserved_best_actually_selected_at_epoch1(self):
        self.fixture(change_report=lambda report: report["preserved_best_on_resume"].update(selected_epoch=2))
        with self.assertRaisesRegex(ValueError, "cannot be reconstructed"):
            self.extract()

    def test_conflicting_duplicate_epoch_is_rejected(self):
        self.fixture(change_epoch=lambda epochs: epochs.append({**copy.deepcopy(epochs[0]), "train_loss": 100.}))
        with self.assertRaisesRegex(ValueError, "Conflicting epoch 2"):
            self.extract()

    def test_corrupt_epoch_json_and_error_outputs_are_rejected(self):
        notebook = self.fixture()
        notebook["cells"][1]["outputs"][0]["text"].insert(0, '{"epoch": 1, "train_loss": broken}\n')
        self.source.write_text(json.dumps(notebook))
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            self.extract()
        notebook = self.fixture()
        notebook["cells"][1]["outputs"].append({"output_type": "error", "ename": "RuntimeError"})
        self.source.write_text(json.dumps(notebook))
        with self.assertRaisesRegex(ValueError, "error output"):
            self.extract()

    def test_completion_and_best_report_cannot_disagree_with_recovered_metrics(self):
        self.fixture(change_report=lambda report: report.update(best_validation_rank1=.99))
        with self.assertRaisesRegex(ValueError, "reported best"):
            self.extract()
        self.fixture(change_report=lambda report: report["config"].update(epochs=4))
        with self.assertRaisesRegex(ValueError, "epoch budget"):
            self.extract()

    def test_multiline_json_profile_is_parsed_once_with_nested_objects(self):
        value = {"seconds_per_step": .1, "nested": {"key": "value"}}
        notebook = {"cells": [{"outputs": [{"output_type": "stream", "text": json.dumps(value, indent=2)}]}]}
        self.assertEqual(parse_output_objects(notebook), [(0, value)])


if __name__ == "__main__":
    unittest.main()
