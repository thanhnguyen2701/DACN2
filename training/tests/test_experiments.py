"""Experiment notebook preflight and honest validation-based comparisons."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import nbformat
import torch

from faceid.models import build_model
from faceid.train import load_config
from tools.build_experiment_notebooks import CONFIGS, NOTEBOOKS, PROJECT, TRAINING, RUNTIME_CONFIG
from tools.compare_experiments import compare, compare_controls, summarize_run


class ExperimentNotebookTests(unittest.TestCase):
    def test_six_valid_configs_and_saved_notebook_sources(self):
        catalog = json.loads((CONFIGS / "catalog.json").read_text())
        self.assertEqual(len(catalog["experiments"]), 6)
        self.assertEqual({entry["experiment_id"] for entry in catalog["experiments"]}, {"A1", "A2", "A3", "A4", "B1", "B2"})
        for entry in catalog["experiments"]:
            path = CONFIGS / entry["config"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["config_sha256"])
            config = load_config(path)
            self.assertEqual(config["loss_type"], entry["loss_type"])
            self.assertEqual(config["model"], entry["model"])
            self.assertTrue(Path(config["train_manifest"]).is_file())
            self.assertTrue(config["monitor_test"])
            notebook = nbformat.read(NOTEBOOKS / entry["notebook"], as_version=4)
            nbformat.validate(notebook)
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    compile(cell.source, entry["notebook"], "exec")
                    # A2-B2 are now completed evidence supplied by the user.
                    # Preserve their outputs; clean generated notebooks are
                    # checked separately by the delivery-builder tests.
                    self.assertFalse([output for output in cell.outputs if output.output_type == "error"])
            text = "\n".join(cell.source for cell in notebook.cells)
            self.assertIn("batch_sequence", Path(TRAINING / "faceid/train.py").read_text())
            self.assertIn(entry["run_dir"], text)
            self.assertIn("resume", text.lower())
        comparison = nbformat.read(NOTEBOOKS / "00_Compare_Experiments.ipynb", as_version=4)
        for cell in comparison.cells:
            if cell.cell_type == "code":
                compile(cell.source, "comparison_notebook", "exec")
        self.assertNotIn("accelerator", comparison.metadata)

    def test_runtime_config_preflight_resolves_real_manifests(self):
        catalog = json.loads((CONFIGS / "catalog.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            for entry in catalog["experiments"]:
                source = load_config(CONFIGS / entry["config"])
                root = Path(directory) / entry["experiment_id"]
                state = {"TRAINING_ROOT": TRAINING, "PROJECT_ROOT": PROJECT, "EXPERIMENT_ID": entry["experiment_id"],
                         "DATA_ROOT": PROJECT / "datasets/Photometric_DB_Full", "RUN_ROOT": root,
                         "TRAIN_EPOCHS": 20, "BATCH_SIZE": source["batch_size"], "NUM_WORKERS": 0,
                         "PK_IDENTITIES": 4, "PK_SESSIONS": 2, "BATCHES_PER_EPOCH": source["batches_per_epoch"],
                         "MONITOR_TEST": True, "RESUME_CHECKPOINT": None,
                         "PROTOCOL_ROOT": PROJECT / "artifacts/week1/protocol", "Path": Path,
                         "json": json, "csv": __import__("csv"),
                         "sha256": lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()}
                with redirect_stdout(io.StringIO()):
                    exec(compile(RUNTIME_CONFIG, "runtime_preflight", "exec"), state)
                resolved = load_config(state["CONFIG_PATH"])
                self.assertEqual(Path(resolved["train_manifest"]), Path(source["train_manifest"]))
                (root / "last.pt").touch()
                with self.assertRaisesRegex(ValueError, "last.pt"):
                    exec(compile(RUNTIME_CONFIG, "runtime_preflight", "exec"), state)


class NewBackboneTests(unittest.TestCase):
    def test_new_backbones_real_cpu_forward_backward_and_reload(self):
        torch.set_num_threads(2)
        for name in ("convnext_small", "swin_t"):
            config = {"model": name, "modality": "normal", "embedding_dim": 8,
                      "pretrained": False, "loss_type": "arcface"}
            torch.manual_seed(13)
            model = build_model(config, 2)
            inputs, targets = torch.randn(2, 3, 32, 32), torch.tensor([0, 1])
            loss = torch.nn.functional.cross_entropy(model(inputs, targets), targets)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            first = next(model.backbones.parameters())
            self.assertIsNotNone(first.grad)
            self.assertTrue(torch.isfinite(first.grad).all())
            self.assertGreater(float(first.grad.abs().sum()), 0)
            model.eval()
            with torch.no_grad():
                expected = model.embed(inputs)
                torch.testing.assert_close(expected.norm(dim=1), torch.ones(2))
            model.freeze_backbones(True)
            self.assertTrue(all(not parameter.requires_grad for parameter in model.backbones.parameters()))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "state.pt"
                torch.save(model.state_dict(), path)
                del model
                restored = build_model(config, 2, reload_weights=True).eval()
                restored.load_state_dict(torch.load(path, weights_only=True))
                with torch.no_grad():
                    torch.testing.assert_close(expected, restored.embed(inputs), rtol=0, atol=0)
                del restored


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.catalog_path = CONFIGS / "catalog.json"
        self.catalog = json.loads(self.catalog_path.read_text())

    def tearDown(self):
        self.temporary.cleanup()

    def fixture(self, experiment_id, changed=None):
        entry = next(entry for entry in self.catalog["experiments"] if entry["experiment_id"] == experiment_id)
        root = self.root / "runs" / entry["run_dir"]
        root.mkdir(parents=True)
        config = {**load_config(CONFIGS / entry["config"]), "epochs": 2, **(changed or {})}
        (root / "resolved_config.json").write_text(json.dumps(config))
        history = []
        for epoch, val, test in ((1, .9, .2), (2, .8, .99)):
            history.append({"epoch": epoch, "train_loss": 1., "validation_loss": 2., "test_loss": 3.,
                            "validation": {"closed_set": {"rank1": val, "rank5": 1.},
                                           "cross_day_closed_set": {"rank1": val - .1, "rank5": 1.}},
                            "test": {"closed_set": {"rank1": test, "rank5": 1.},
                                     "cross_day_closed_set": {"rank1": test, "rank5": 1.}},
                            "batch_sequence_sha256": f"same-batches-{epoch}", "optimizer_steps": 2})
        (root / "metrics.jsonl").write_text("".join(json.dumps(record) + "\n" for record in history))
        (root / "run_report.json").write_text(json.dumps({"training_complete": True,
              "manifest_sha256": {"train_manifest": "t", "validation_gallery_manifest": "g", "validation_probe_manifest": "p",
                                  "test_gallery_manifest": "tg", "test_probe_manifest": "tp"}}))
        return entry, root

    def test_missing_runs_are_pending_with_null_scores(self):
        result = compare(self.catalog_path, self.root / "runs", self.root / "output", plots=False)
        self.assertEqual(len(result["rows"]), 7)
        for row in result["rows"][1:]:
            self.assertEqual(row["run_status"], "pending")
            self.assertIsNone(row["val_rank1"])
        self.assertEqual(result["rows"][0]["best_epoch"], 9)

    def test_best_uses_validation_and_same_epoch_test(self):
        self.fixture("A2")
        self.fixture("A3")
        result = compare(self.catalog_path, self.root / "runs", self.root / "output", plots=False)
        rows = {row["experiment_id"]: row for row in result["rows"]}
        self.assertEqual(rows["A3"]["best_epoch"], 1)
        self.assertEqual(rows["A3"]["test_rank1"], .2)
        self.assertEqual(rows["A3"]["comparison_status"], "matched_controls")

    def test_batch_or_actual_sampler_mismatch_is_flagged(self):
        reference, _ = self.fixture("A2")
        entry, path = self.fixture("A3", {"batch_size": 4})
        run = summarize_run(entry, self.root / "runs")
        control = summarize_run(reference, self.root / "runs")
        self.assertIn("Different batch_size", compare_controls(run, control)[1])
        run["config"]["batch_size"] = control["config"]["batch_size"]
        run["history"][0]["batch_sequence_sha256"] = "different"
        self.assertIn("Different actual batches in epoch 1", compare_controls(run, control)[1])

    def test_partial_history_never_claimed_complete(self):
        entry, path = self.fixture("A1", {"epochs": 20})
        with (path / "metrics.jsonl").open("a") as stream:
            stream.write('{"epoch":3')
        run = summarize_run(entry, self.root / "runs")
        self.assertEqual(run["row"]["run_status"], "partial")
        self.assertIn("incomplete", run["row"]["notes"])


if __name__ == "__main__":
    unittest.main()
