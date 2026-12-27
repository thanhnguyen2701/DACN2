"""Isolated v2 delivery keeps legacy data staging and ties test evidence to selection."""
from __future__ import annotations

import base64
from contextlib import redirect_stdout
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

from tools import build_improvement_notebooks as builder
from tools.compare_improvements import compare


PRIMARY = "validation.cross_day_closed_set.macro_rank1"
PROJECT = Path(__file__).resolve().parents[2]


def digest(value):
    return hashlib.sha256(value).hexdigest()


class ImprovementDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.configs = self.root / "training/configs/improvements"
        self.protocol = self.root / "artifacts/experiments/protocol_v2"
        self.protocol.mkdir(parents=True)
        original = self.root / "training/configs/experiments/B1_small_arcface_full.json"
        original.parent.mkdir(parents=True)
        original.write_bytes((PROJECT / original.relative_to(self.root)).read_bytes())
        comparator = self.root / "training/tools/compare_improvements.py"
        comparator.parent.mkdir(parents=True)
        comparator.write_bytes((PROJECT / comparator.relative_to(self.root)).read_bytes())
        self.frozen_source = original
        self.original_bytes = original.read_bytes()
        names = ("train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv")
        for name in names:
            with (self.protocol / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["id", "session", "capture_date"])
                writer.writeheader()
                writer.writerows({"id": str(index), "session": f"2020-01-01_{index}", "capture_date": "2020-01-01"}
                                 for index in range(8 if name == "train.csv" else 2))
        self.protocol_summary = {"manifest_sha256": {name: digest((self.protocol / name).read_bytes()) for name in names}}
        (self.protocol / "summary.json").write_text(json.dumps(self.protocol_summary), encoding="utf-8")
        self.patches = [mock.patch.object(builder, "ROOT", self.root),
                        mock.patch.object(builder, "CONFIGS", self.configs),
                        mock.patch.object(builder, "PROTOCOL", self.protocol)]
        for patch in self.patches:
            patch.start()
        self.catalog = builder.prepare_configs()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.temporary.cleanup()

    def base_bundle(self):
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as archive:
            archive.writestr("legacy/kept.txt", b"locked v1 bytes")
        payload = content.getvalue()
        return {"payload_b64": base64.b64encode(payload).decode("ascii"), "sha256": digest(payload),
                "inventory": {"version": 1, "protocol_summary_sha256": "legacy-summary",
                              "data": {"source_files": 5954, "shards": [{"sha256": "unchanged-data"}]},
                              "code": {"path": "legacy-runtime.zip", "sha256": digest(payload)}}}

    def bundle(self):
        with mock.patch.object(builder, "build_runtime_bundle", return_value=self.base_bundle()):
            return builder.build_bundle()

    def state(self):
        return {"TRAINING_ROOT": self.root / "training", "PROTOCOL_ROOT": self.protocol,
                "RUN_ROOT": self.root / "run", "DATA_ROOT": self.root / "data",
                "NUM_WORKERS": 0, "RESUME_CHECKPOINT": None, "EXPERIMENT_ID": "U0",
                "json": json, "csv": csv, "Path": Path,
                "sha256": lambda path: digest(Path(path).read_bytes())}

    def configure(self, state):
        with redirect_stdout(io.StringIO()):
            exec(compile(builder.CONFIG_CELL, "v2_config_cell", "exec"), state)

    def test_prepared_variants_keep_locked_legacy_bytes_and_declare_each_change(self):
        self.assertEqual(self.frozen_source.read_bytes(), self.original_bytes)
        configs = {entry["experiment_id"]: json.loads((self.configs / entry["config"]).read_text())
                   for entry in self.catalog["experiments"]}
        self.assertEqual(set(configs), {"U0", "U1", "U2", "U3"})
        for config in configs.values():
            self.assertEqual(config["model"], "convnext_small")
            self.assertEqual(config["selection_metric"], PRIMARY)
            self.assertFalse(config["monitor_test"])
            self.assertFalse(config["identity_balance_capture_dates"])
            self.assertFalse(config["pk_prefer_cross_day"])
            self.assertIn("protocol_v2/train.csv", config["train_manifest"])
        self.assertEqual(configs["U0"]["sampler_type"], "shuffle")
        self.assertEqual(configs["U1"]["sampler_type"], "identity_balanced")
        self.assertEqual(configs["U1"]["batches_per_epoch"] * configs["U1"]["batch_size"], 8)
        self.assertEqual(configs["U2"]["backbone_lr"], 1e-5)
        self.assertEqual(configs["U2"]["head_lr"], 1e-4)
        self.assertEqual(configs["U3"]["weight_decay"], .05)
        self.assertFalse(self.catalog["target_is_measured"])
        self.assertEqual(self.catalog["target_metric"], "test.cross_day_closed_set.rank1")
        self.assertEqual(self.catalog["target_value"], .95)

    def test_bundle_deterministic_preserves_data_inventory_and_adds_v2_members(self):
        before = {p.relative_to(self.root).as_posix(): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        first, second = self.bundle(), self.bundle()
        self.assertEqual(first, second)
        self.assertEqual(first["inventory"]["data"], self.base_bundle()["inventory"]["data"])
        payload = base64.b64decode(first["payload_b64"])
        self.assertEqual(digest(payload), first["sha256"])
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(archive.read("legacy/kept.txt"), b"locked v1 bytes")
            self.assertIn("artifacts/experiments/protocol_v2/train.csv", archive.namelist())
            self.assertIn("training/configs/improvements/catalog.json", archive.namelist())
            self.assertIn("training/tools/compare_improvements.py", archive.namelist())
            self.assertEqual(archive.namelist(), sorted(archive.namelist()))
            for name in archive.namelist():
                self.assertEqual(digest(archive.read(name)), first["files"][name])
        after = {p.relative_to(self.root).as_posix(): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_training_and_comparison_notebooks_compile_with_isolated_protocols(self):
        bundle = self.bundle()
        for entry in self.catalog["experiments"]:
            notebook = builder.training_notebook(entry, bundle)
            self.assertEqual(notebook.metadata["protocol_version"], 2)
            self.assertEqual(notebook.metadata["faceid_runtime_sha256"], bundle["sha256"])
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    compile(cell.source, entry["notebook"], "exec")
                    self.assertFalse(cell.outputs)
            self.assertIn("DATA_PROTOCOL_ROOT = PROTOCOL_ROOT", notebook.cells[2].source)
            self.assertIn("artifacts/experiments/protocol_v2", notebook.cells[2].source)
            for index in (4, 5):
                self.assertIn("DATA_PROTOCOL_ROOT", notebook.cells[index].source)
            self.assertIn("EVALUATE_TEST = False", notebook.cells[1].source)
            self.assertIn("RESUME_CHECKPOINT = None", notebook.cells[1].source)
            self.assertIn("RUN_ROOT / 'best.pt'", notebook.cells[11].source)
            self.assertIn("if EVALUATE_TEST else []", notebook.cells[11].source)
            self.assertIn("print(json.dumps(row, allow_nan=False))", notebook.cells[12].source)
        comparison = builder.comparison_notebook(bundle)
        for cell in comparison.cells:
            if cell.cell_type == "code":
                compile(cell.source, "comparison.ipynb", "exec")
        self.assertNotIn("accelerator", comparison.metadata)

    def test_configuration_uses_v2_manifests_and_preserves_frozen_flags(self):
        state = self.state()
        self.configure(state)
        config = json.loads(state["CONFIG_PATH"].read_text())
        self.assertEqual(config["selection_metric"], PRIMARY)
        self.assertFalse(config["monitor_test"])
        self.assertEqual(config["train_manifest"], str(self.protocol / "train.csv"))
        self.assertEqual(config["test_probe_manifest"], str(self.protocol / "test_probe.csv"))
        self.assertEqual(config["output_dir"], str(self.root / "run"))

    def test_configuration_rejects_changed_config_or_manifest_before_run_write(self):
        state = self.state()
        entry = self.catalog["experiments"][0]
        source = self.configs / entry["config"]
        payload = source.read_bytes()
        source.write_bytes(payload + b" ")
        with self.assertRaisesRegex(ValueError, "Config/hash mismatch"):
            self.configure(state)
        self.assertFalse(state["RUN_ROOT"].exists())
        source.write_bytes(payload)
        with (self.protocol / "train.csv").open("a") as stream:
            stream.write("extra,row,2020-01-01\n")
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            self.configure(state)
        self.assertFalse(state["RUN_ROOT"].exists())

    def test_configuration_requires_explicit_resume_and_both_checkpoint_files(self):
        state = self.state()
        state["RUN_ROOT"].mkdir()
        (state["RUN_ROOT"] / "last.pt").write_bytes(b"checkpoint placeholder")
        with self.assertRaisesRegex(ValueError, "Run has last.pt"):
            self.configure(state)
        state["RESUME_CHECKPOINT"] = state["RUN_ROOT"] / "last.pt"
        with self.assertRaisesRegex(FileNotFoundError, "both last.pt and best.pt"):
            self.configure(state)
        (state["RUN_ROOT"] / "best.pt").write_bytes(b"best placeholder")
        self.configure(state)
        self.assertTrue(state["CONFIG_PATH"].is_file())


class ImprovementComparisonEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.runs = self.root / "runs"
        self.run = self.runs / "U0_fixture"
        self.run.mkdir(parents=True)
        self.test_hashes = {"test_gallery_manifest": "test-gallery-hash", "test_probe_manifest": "test-probe-hash"}
        self.catalog = {"selection_metric": PRIMARY, "target_metric": "test.cross_day_closed_set.rank1",
                        "target_value": .95, "test_manifest_sha256": self.test_hashes,
                        "experiments": [{"experiment_id": "U0", "model": "convnext_small", "loss_type": "arcface",
                                         "group": "FULL317_V2", "run_dir": "U0_fixture", "comparison_id": None,
                                         "purpose": "Reference", "planned_changes": []}]}
        self.catalog_path = self.root / "catalog.json"
        self.catalog_path.write_text(json.dumps(self.catalog), encoding="utf-8")
        config = {"model": "convnext_small", "loss_type": "arcface", "epochs": 1,
                  "selection_metric": PRIMARY, "train_group": "FULL317_V2", "monitor_test": False}
        (self.run / "resolved_config.json").write_text(json.dumps(config), encoding="utf-8")
        epoch = {"epoch": 1, "train_loss": .1, "validation": {
                    "closed_set": {"rank1": .9, "rank5": .99, "macro_rank1": .88},
                    "cross_day_closed_set": {"rank1": .85, "rank5": .98, "macro_rank1": .86}}, "test": None}
        (self.run / "metrics.jsonl").write_text(json.dumps(epoch) + "\n", encoding="utf-8")
        (self.run / "run_report.json").write_text(json.dumps({"epochs_completed": 1, "training_complete": True,
             "manifest_sha256": {"train_manifest": "train-hash", "validation_gallery_manifest": "val-gallery-hash",
                                 "validation_probe_manifest": "val-probe-hash"}}), encoding="utf-8")
        self.test = {"split": "test", "checkpoint_epoch": 1, "selection_metric": PRIMARY,
                     "checkpoint_sha256": "same-selected-checkpoint",
                     "gallery_manifest_sha256": self.test_hashes["test_gallery_manifest"],
                     "probe_manifest_sha256": self.test_hashes["test_probe_manifest"],
                     "closed_set": {"rank1": .96, "rank5": .99, "macro_rank1": .95},
                     "cross_day_closed_set": {"rank1": .94, "rank5": .98, "macro_rank1": .93}}
        (self.run / "validation_metrics.json").write_text(json.dumps({"split": "validation", "checkpoint_epoch": 1,
             "selection_metric": PRIMARY, "checkpoint_sha256": "same-selected-checkpoint"}), encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def compare(self, name="out"):
        return compare(self.catalog_path, self.runs, self.root / name)["rows"][0]

    def test_pending_run_and_no_test_are_unknown_not_projected(self):
        row = self.compare()
        self.assertEqual(row["run_status"], "complete")
        self.assertIsNone(row["test_cross_day_rank1"])
        (self.run / "metrics.jsonl").unlink()
        row = self.compare("pending")
        self.assertEqual(row["run_status"], "pending")
        self.assertIsNone(row["selection_score"])

    def test_accepts_standalone_test_only_for_selected_checkpoint_and_protocol(self):
        (self.run / "test_metrics.json").write_text(json.dumps(self.test), encoding="utf-8")
        row = self.compare()
        self.assertEqual(row["test_rank1"], .96)
        self.assertEqual(row["test_cross_day_rank1"], .94)
        self.assertEqual(row["test_macro_rank1"], .95)
        self.assertEqual(row["test_cross_day_macro_rank1"], .93)

    def test_mismatched_standalone_test_is_omitted(self):
        mismatches = (("checkpoint_epoch", 2), ("selection_metric", "validation.closed_set.rank1"),
                      ("split", "validation"), ("gallery_manifest_sha256", "other-gallery"),
                      ("probe_manifest_sha256", "other-probe"), ("checkpoint_sha256", "other-weights"))
        for index, (field, value) in enumerate(mismatches):
            with self.subTest(field=field):
                test = {**self.test, field: value}
                (self.run / "test_metrics.json").write_text(json.dumps(test), encoding="utf-8")
                row = self.compare(f"wrong-{index}")
                self.assertIsNone(row["test_rank1"])
                self.assertIsNone(row["test_cross_day_rank1"])
                self.assertIn("omitted", row["notes"])


if __name__ == "__main__":
    unittest.main()
