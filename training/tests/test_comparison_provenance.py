"""Keep reconstructed epochs, reported totals and monitored controls explicit."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from tools.compare_experiments import (
    MANIFEST_KEYS, TEST_MANIFEST_KEYS, compare_controls, historical_baseline,
    read_history, summarize_run,
)

PROJECT = Path(__file__).resolve().parents[2]


def metric(epoch, rank1=.8, test_rank1=.7):
    return {"epoch": epoch, "train_loss": 1 / epoch, "train_samples": 2096,
            "optimizer_steps": 520, "amp_skipped_steps": 1 if epoch == 2 else 0,
            "epoch_wall_seconds": 10., "train_wall_seconds": 5.,
            "batch_sequence_sha256": f"same-batches-{epoch}",
            "validation_loss": 20., "test_loss": 19.,
            "validation": {"closed_set": {"rank1": rank1, "rank5": .97},
                           "cross_day_closed_set": {"rank1": rank1 - .01, "rank5": .96}},
            "test": {"closed_set": {"rank1": test_rank1, "rank5": .96},
                     "cross_day_closed_set": {"rank1": test_rank1 - .02, "rank5": .95}}}


def hashes():
    return {key: f"same-{key}-hash" for key in MANIFEST_KEYS + TEST_MANIFEST_KEYS}


class ComparisonProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.entry = {"experiment_id": "A1", "run_dir": "A1", "comparison_id": "B0",
                      "group": "FULL317", "model": "convnext_tiny", "loss_type": "arcface"}
        self.run = self.root / "A1"
        self.run.mkdir()
        self.config = {"model": "convnext_tiny", "loss_type": "arcface", "train_group": "FULL317",
                       "epochs": 20, "batch_size": 4, "sampler_type": "shuffle", "monitor_test": True}
        self.history = [metric(epoch, .87 if epoch >= 19 else .7,
                               .81 if epoch == 19 else .99 if epoch == 20 else .6)
                        for epoch in range(1, 21)]
        # Available recognition evidence is retained, but epoch 1 counters and
        # timings were not present in the exported notebook's raw epoch records.
        for key in ("train_samples", "optimizer_steps", "amp_skipped_steps", "epoch_wall_seconds",
                    "train_wall_seconds", "batch_sequence_sha256", "validation_loss", "test_loss"):
            self.history[0].pop(key)
        self.history[0]["raw_epoch_record_available"] = False
        self.report = {"epochs_completed": 20, "training_complete": True,
                       "amp_skipped_steps_total": 10, "epoch_wall_seconds_total": 5288.660587706999,
                       "manifest_sha256": hashes(), "peak_cuda_allocated_bytes": 2000}
        self.write_run()

    def tearDown(self):
        self.temporary.cleanup()

    def write_run(self):
        (self.run / "resolved_config.json").write_text(json.dumps(self.config), encoding="utf-8")
        (self.run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in self.history), encoding="utf-8")
        (self.run / "run_report.json").write_text(json.dumps(self.report), encoding="utf-8")
        (self.run / "gpu_profile.json").write_text(json.dumps({"amp_skipped_steps": 7}), encoding="utf-8")

    def test_reconstructed_first_epoch_keeps_unknown_totals_and_uses_measured_report_totals(self):
        result = summarize_run(self.entry, self.root)
        row = result["row"]
        self.assertEqual(row["run_status"], "complete")
        self.assertEqual(row["epochs_completed"], 20)
        self.assertEqual(row["measurement_provenance"], "partially_reconstructed")
        self.assertEqual(row["reconstructed_epochs"], [1])
        self.assertIn("raw epoch record unavailable", row["notes"])
        self.assertIsNone(row["optimizer_steps_total"])
        self.assertIsNone(row["train_sample_presentations_total"])
        self.assertIsNone(row["mean_train_samples_per_second"])
        self.assertEqual(row["optimizer_steps_known_subtotal"], 19 * 520)
        self.assertEqual(row["train_sample_presentations_known_subtotal"], 19 * 2096)
        self.assertEqual(row["optimizer_steps_recorded_epochs"], 19)
        self.assertEqual(row["amp_skipped_steps_total"], 10)  # Profile skips are a separate disposable model.
        self.assertEqual(row["amp_skipped_steps_known_subtotal"], 1)
        self.assertEqual(row["amp_skipped_steps_total_source"], "run_report")
        self.assertEqual(row["total_epoch_wall_seconds"], 5288.660587706999)
        self.assertEqual(row["epoch_wall_seconds_known_subtotal"], 190.)
        self.assertEqual(row["epoch_wall_seconds_total_source"], "run_report")
        self.assertEqual(result["history"][0], self.history[0])
        self.assertNotIn("optimizer_steps", result["history"][0])

    def test_tied_validation_scores_choose_epoch19_and_test_at_epoch19(self):
        row = summarize_run(self.entry, self.root)["row"]
        self.assertEqual(row["best_epoch"], 19)
        self.assertEqual(row["val_rank1"], .87)
        self.assertEqual(row["test_rank1"], .81)

    def test_stale_shorter_report_cannot_supply_full_run_totals(self):
        self.report["epochs_completed"] = 19
        self.write_run()
        row = summarize_run(self.entry, self.root)["row"]
        self.assertIsNone(row["amp_skipped_steps_total"])
        self.assertIsNone(row["total_epoch_wall_seconds"])
        self.assertEqual(row["amp_skipped_steps_known_subtotal"], 1)
        self.assertEqual(row["epoch_wall_seconds_known_subtotal"], 190.)

    def test_complete_epoch_measurements_supply_full_totals_and_throughput(self):
        self.history[0] = metric(1, .7, .6)
        self.write_run()
        row = summarize_run(self.entry, self.root)["row"]
        self.assertEqual(row["measurement_provenance"], "epoch_records")
        self.assertEqual(row["optimizer_steps_total"], 20 * 520)
        self.assertEqual(row["train_sample_presentations_total"], 20 * 2096)
        self.assertEqual(row["total_epoch_wall_seconds"], 200.)
        self.assertEqual(row["epoch_wall_seconds_total_source"], "epoch_records")
        self.assertEqual(row["mean_train_samples_per_second"], 2096 / 5)

    def test_read_history_ignores_only_a_final_partial_line_and_reports_reconstruction(self):
        path = self.run / "metrics.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write('{"epoch":21')
        rows, notes = read_history(path)
        self.assertEqual(len(rows), 20)
        self.assertTrue(any("Epoch 1 reconstructed" in note for note in notes))
        self.assertTrue(any("incomplete final JSON" in note for note in notes))


class ComparisonMonitoringTests(unittest.TestCase):
    def pair(self):
        config = {"monitor_test": True, "arcface_scale": 64., "arcface_margin": .5}
        reference = {"row": {"experiment_id": "A2", "group": "MULTI173", "model": "convnext_tiny",
                             "loss_type": "arcface", "pipeline_only": False, "catalog_variant": False},
                     "config": config, "history": [metric(1)], "report": {"manifest_sha256": hashes()}}
        run = copy.deepcopy(reference)
        run["row"].update(experiment_id="A3", loss_type="triplet")
        return run, reference

    def test_monitored_runs_require_identical_test_manifest_hashes(self):
        run, reference = self.pair()
        self.assertEqual(compare_controls(run, reference)[0], "matched_controls")
        run["report"]["manifest_sha256"]["test_probe_manifest"] = "different"
        status, notes = compare_controls(run, reference)
        self.assertEqual(status, "controls_mismatch")
        self.assertIn("Different hash test_probe_manifest", notes)
        run["report"]["manifest_sha256"].pop("test_probe_manifest")
        self.assertIn("Missing hash test_probe_manifest", compare_controls(run, reference)[1])

    def test_monitoring_scale_and_margin_are_controls_for_new_runs(self):
        for key, value in (("monitor_test", False), ("arcface_scale", 32.), ("arcface_margin", .3)):
            with self.subTest(key=key):
                run, reference = self.pair()
                run["config"][key] = value
                status, notes = compare_controls(run, reference)
                self.assertEqual(status, "controls_mismatch")
                self.assertIn(f"Different {key}", notes)

    def test_b0_preserves_historical_recognition_control_with_monitoring_and_timing_caveats(self):
        catalog_root = PROJECT / "training/configs/experiments"
        catalog = json.loads((catalog_root / "catalog.json").read_text(encoding="utf-8"))
        baseline = historical_baseline(catalog["baseline"], catalog_root)
        self.assertFalse(baseline["config"]["monitor_test"])
        self.assertEqual(baseline["config"]["arcface_scale"], 64.)
        self.assertEqual(baseline["config"]["arcface_margin"], .5)
        self.assertIsNone(baseline["row"]["test_rank1"])
        run = copy.deepcopy(baseline)
        run["row"].update(experiment_id="A1", loss_type="arcface")
        run["config"].update(loss_type="arcface", monitor_test=True)
        status, notes = compare_controls(run, baseline)
        self.assertEqual(status, "historical_control")
        self.assertTrue(any("test monitoring" in note for note in notes))
        self.assertTrue(any("test/gallery loss unavailable" in note for note in notes))
        self.assertFalse(any("Missing hash test_" in note for note in notes))


if __name__ == "__main__":
    unittest.main()
