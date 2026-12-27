"""Reports and recovered notebooks honor an explicit validation selection metric."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from tools.compare_experiments import selected_metric_score, summarize_run
from tools.extract_experiment_notebook import extract_notebook


PRIMARY = "validation.cross_day_closed_set.macro_rank1"


class ImprovementReportingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "completed.ipynb"
        self.config = {"model": "convnext_small", "loss_type": "arcface", "epochs": 3,
                       "train_group": "FULL317", "selection_metric": PRIMARY, "seed": 37}
        self.entry = {"experiment_id": "U0", "model": "convnext_small", "loss_type": "arcface",
                      "group": "FULL317", "run_dir": "run", "comparison_id": "B1"}
        self.history = [self.epoch(1, .92, .85, .70, .85),
                        self.epoch(2, .87, .75, .90, .70),
                        self.epoch(3, .90, .94, .88, .99)]
        self.report = {"epochs_completed": 3, "training_complete": True,
                       "config": self.config, "best_validation_rank1": .92,
                       "best_selection_score": .90, "selected_epoch": 2,
                       "best_checkpoint": "/cloud/primary_metric_run/best.pt"}

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def epoch(number, val_rank1, val_cross_day_rank1, val_cross_day_macro, test_rank1):
        validation = {
            "closed_set": {"rank1": val_rank1, "rank5": .99, "macro_rank1": val_rank1 - .02},
            "cross_day_closed_set": {"rank1": val_cross_day_rank1, "rank5": .98,
                                     "macro_rank1": val_cross_day_macro},
            "loss": 4. / number, "loss_type": "gallery_arcface", "cross_day_loss": 5. / number}
        test = {"closed_set": {"rank1": test_rank1, "rank5": 1., "macro_rank1": test_rank1 - .03},
                "cross_day_closed_set": {"rank1": test_rank1 - .05, "rank5": .99,
                                         "macro_rank1": test_rank1 - .07},
                "loss": 6. / number, "loss_type": "gallery_arcface", "cross_day_loss": 7. / number}
        return {"epoch": number, "train_loss": 1. / number, "validation": validation, "test": test,
                "validation_loss": validation["loss"], "test_loss": test["loss"],
                "optimizer_steps": 4, "train_samples": 16, "amp_skipped_steps": 0,
                "epoch_wall_seconds": 10., "batch_sequence_sha256": f"batch-{number}"}

    @staticmethod
    def compact(split, metrics):
        return {"split": split, "rank1": metrics["closed_set"]["rank1"],
                "rank5": metrics["closed_set"]["rank5"],
                "macro_rank1": metrics["closed_set"]["macro_rank1"],
                "cross_day_rank1": metrics["cross_day_closed_set"]["rank1"],
                "cross_day_rank5": metrics["cross_day_closed_set"]["rank5"],
                "cross_day_macro_rank1": metrics["cross_day_closed_set"]["macro_rank1"],
                "loss": metrics["loss"], "loss_type": metrics["loss_type"],
                "cross_day_loss": metrics["cross_day_loss"]}

    def write_run(self, *, config=None, history=None, report=None, run_dir="run"):
        path = self.root / run_dir
        path.mkdir(exist_ok=True)
        (path / "resolved_config.json").write_text(json.dumps(config or self.config), encoding="utf-8")
        (path / "run_report.json").write_text(json.dumps(report or self.report), encoding="utf-8")
        rows = self.history if history is None else history
        (path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return {**self.entry, "run_dir": run_dir}

    def write_notebook(self, *, history=None, report=None, standalone=None):
        rows = self.history if history is None else history
        if standalone is None:
            standalone = [self.compact(split, self.history[1][split]) for split in ("validation", "test")]
        objects = [*rows, report or self.report, *standalone]
        notebook = {"metadata": {"kernelspec": {"name": "python3"}},
                    "cells": [{"cell_type": "code", "source": ["# Evidence only; never executed"],
                               "outputs": [{"output_type": "stream", "name": "stdout",
                                            "text": ["".join(json.dumps(obj) + "\n" for obj in objects)]}]}]}
        self.source.write_text(json.dumps(notebook), encoding="utf-8")

    def extract(self):
        return extract_notebook(self.source, self.root / "recovered", self.root / "evidence")

    def test_summary_selects_primary_macro_instead_of_all_micro_or_best_test(self):
        entry = self.write_run()
        result = summarize_run(entry, self.root)
        row = result["row"]
        self.assertEqual(row["best_epoch"], 2)
        self.assertEqual(row["selection_metric"], PRIMARY)
        self.assertEqual(row["selection_score"], .90)
        self.assertEqual(row["val_rank1"], .87)
        self.assertEqual(row["val_cross_day_rank1"], .75)
        self.assertEqual(row["val_cross_day_macro_rank1"], .90)
        self.assertEqual(row["test_rank1"], .70)
        self.assertEqual(row["test_cross_day_macro_rank1"], self.history[1]["test"]["cross_day_closed_set"]["macro_rank1"])
        self.assertEqual(result["report"]["best_validation_rank1"], .92)
        self.assertEqual(result["report"]["best_selection_score"], .90)

    def test_all_allowed_validation_paths_and_earliest_tie(self):
        cases = (("validation.closed_set.rank1", 1), ("validation.closed_set.macro_rank1", 1),
                 ("validation.cross_day_closed_set.rank1", 3), (PRIMARY, 2))
        for index, (metric, expected_epoch) in enumerate(cases):
            with self.subTest(metric=metric):
                entry = self.write_run(config={**self.config, "selection_metric": metric}, run_dir=f"path-{index}")
                self.assertEqual(summarize_run(entry, self.root)["row"]["best_epoch"], expected_epoch)
        history = copy.deepcopy(self.history)
        history[2]["validation"]["cross_day_closed_set"]["macro_rank1"] = .90
        entry = self.write_run(history=history, run_dir="tie")
        self.assertEqual(summarize_run(entry, self.root)["row"]["best_epoch"], 2)

    def test_missing_selection_metric_keeps_legacy_all_validation_micro_rule(self):
        config = {key: value for key, value in self.config.items() if key != "selection_metric"}
        entry = self.write_run(config=config)
        row = summarize_run(entry, self.root)["row"]
        self.assertEqual(row["selection_metric"], "validation.closed_set.rank1")
        self.assertEqual(row["best_epoch"], 1)
        self.assertEqual(row["test_rank1"], .85)

    def test_test_metrics_and_unknown_paths_cannot_select_checkpoints(self):
        invalid = ("test.closed_set.rank1", "test.cross_day_closed_set.macro_rank1",
                   "validation.cross_day_closed_set.rank5", "validation.unknown.rank1")
        for index, metric in enumerate(invalid):
            with self.subTest(metric=metric):
                with self.assertRaisesRegex(ValueError, "selection_metric"):
                    selected_metric_score(self.history[0], metric)
                entry = self.write_run(config={**self.config, "selection_metric": metric}, run_dir=f"bad-{index}")
                with self.assertRaisesRegex(ValueError, "selection_metric"):
                    summarize_run(entry, self.root)
                report = {**self.report, "config": {**self.config, "selection_metric": metric}}
                self.write_notebook(report=report)
                with self.assertRaisesRegex(ValueError, "selection_metric"):
                    self.extract()
        self.assertFalse((self.root / "recovered").exists())

    def test_invalid_or_missing_primary_metric_fails_instead_of_falling_back(self):
        for value in (None, True, "0.9", -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(value=value):
                record = copy.deepcopy(self.history[0])
                record["validation"]["cross_day_closed_set"]["macro_rank1"] = value
                with self.assertRaisesRegex(ValueError, "macro_rank1"):
                    selected_metric_score(record, PRIMARY)
        history = copy.deepcopy(self.history)
        del history[0]["validation"]["cross_day_closed_set"]["macro_rank1"]
        entry = self.write_run(history=history)
        with self.assertRaisesRegex(ValueError, "macro_rank1.*epoch 1"):
            summarize_run(entry, self.root)

    def test_extraction_preserves_max_micro_and_selects_same_epoch_test(self):
        self.write_notebook()
        original = self.source.read_bytes()
        provenance = self.extract()
        self.assertEqual(provenance["selected_epoch"], 2)
        self.assertEqual(provenance["raw_epoch_count"], 3)
        self.assertEqual(provenance["reconstructed_epochs"], [])
        self.assertIn(PRIMARY, provenance["selection_rule"])
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual((self.root / "evidence" / self.source.name).read_bytes(), original)
        report = json.loads((self.root / "recovered/run_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["best_validation_rank1"], .92)
        self.assertEqual(report["best_selection_score"], .90)
        for split in ("validation", "test"):
            metrics = json.loads((self.root / "recovered" / f"{split}_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["selected_epoch"], 2)
            self.assertEqual(metrics["closed_set"], self.history[1][split]["closed_set"])
            self.assertEqual(metrics["cross_day_closed_set"], self.history[1][split]["cross_day_closed_set"])
            self.assertFalse(metrics["checkpoint_file_verified"])

    def test_extraction_rejects_disagreement_in_best_micro_primary_score_or_epoch(self):
        for key, bad_value in (("best_validation_rank1", .87), ("best_selection_score", .75), ("selected_epoch", 1)):
            with self.subTest(field=key):
                self.write_notebook(report={**self.report, key: bad_value})
                with self.assertRaisesRegex(ValueError, "reported"):
                    self.extract()
        self.assertFalse((self.root / "recovered").exists())

    def test_extraction_cannot_invent_missing_epoch_one_macro_metric(self):
        report = {**self.report, "preserved_best_on_resume": {"selected_epoch": 1,
                  "selected_validation_rank1": .92}, "overfit_check": {"first_train_loss": 1.}}
        self.write_notebook(history=self.history[1:], report=report)
        original = self.source.read_bytes()
        with self.assertRaisesRegex(ValueError, "validation.cross_day_closed_set.macro_rank1.*epoch 1"):
            self.extract()
        self.assertEqual(self.source.read_bytes(), original)
        self.assertFalse((self.root / "recovered").exists())

    def test_standalone_primary_macro_and_cross_day_metrics_must_match_selected_epoch(self):
        for field in ("macro_rank1", "cross_day_rank1", "cross_day_rank5", "cross_day_macro_rank1"):
            with self.subTest(field=field):
                standalone = [self.compact("validation", self.history[1]["validation"])]
                standalone[0][field] = .01
                self.write_notebook(standalone=standalone)
                with self.assertRaisesRegex(ValueError, "selected epoch"):
                    self.extract()


if __name__ == "__main__":
    unittest.main()
