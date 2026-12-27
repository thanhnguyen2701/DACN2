"""Regressions for the actual Colab failure, user settings, and staged data."""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

import nbformat

from faceid.runtime import data_signature, run_logged
from tools.build_notebook import make_notebook, read_settings


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def notebook_cell(notebook, text):
    matches = [cell.source for cell in notebook.cells if cell.cell_type == "code" and text in cell.source]
    if len(matches) != 1:
        raise AssertionError(f"Expected one notebook cell containing {text!r}, found {len(matches)}")
    return matches[0]


def inventory_fixture():
    return {
        "version": 1,
        "code": {"path": "faceid_october_code.zip", "sha256": "old-code-hash"},
        "protocol_summary_sha256": "protocol-hash",
        "data": {"shards": [
            {"path": "faceid_paired_001.zip", "sha256": "raw-shard-hash", "bytes": 1024, "files": 10},
        ]},
    }


class ColabRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_success_streams_unicode_progress_before_child_finishes(self):
        acknowledgement = self.root / "progress_seen"
        marker = "Tiến độ trực tiếp ✓"

        class AcknowledgeProgress(io.StringIO):
            def write(self, value):
                result = super().write(value)
                if marker in self.getvalue() and not acknowledgement.exists():
                    acknowledgement.write_text("seen", encoding="utf-8")
                return result

        # A child cannot finish until notebook output has seen its first line.
        # Capturing everything until exit would time out and fail this test.
        child = (
            "import pathlib, sys, time\n"
            f"print({marker!r}, flush=True)\n"
            "ack = pathlib.Path(sys.argv[1])\n"
            "deadline = time.monotonic() + 3\n"
            "while not ack.exists() and time.monotonic() < deadline:\n"
            "    time.sleep(0.01)\n"
            "if not ack.exists():\n"
            "    raise RuntimeError('progress was buffered until child exit')\n"
            "print('stderr xác nhận', file=sys.stderr, flush=True)\n"
            "print('completed successfully', flush=True)\n"
        )
        captured = AcknowledgeProgress()
        log_path = self.root / "logs" / "profile.log"
        with redirect_stdout(captured):
            result = run_logged([sys.executable, "-c", child, str(acknowledgement)], log_path, cwd=self.root)
        self.assertEqual(result.returncode, 0)
        self.assertTrue(acknowledgement.exists())
        for expected in (marker, "stderr xác nhận", "completed successfully"):
            self.assertIn(expected, captured.getvalue())
            self.assertIn(expected, log_path.read_text(encoding="utf-8"))

    def test_failure_shows_traceback_appends_log_and_retains_checkpoint(self):
        checkpoint = self.root / "last.pt"
        checkpoint.write_bytes(b"completed epoch checkpoint fixture")
        log_path = self.root / "logs" / "train.log"
        log_path.parent.mkdir()
        log_path.write_text("previous session evidence\n", encoding="utf-8")
        failure_child = (
            "import sys\n"
            "print('Huấn luyện bắt đầu ✓', flush=True)\n"
            "print('stderr trước lỗi', file=sys.stderr, flush=True)\n"
            "raise RuntimeError('fixture child failure')\n"
        )
        captured = io.StringIO()
        with redirect_stdout(captured):
            with self.assertRaises(RuntimeError) as failure:
                run_logged([sys.executable, "-c", failure_child], log_path, cwd=self.root)
        self.assertIn(str(log_path.resolve()), str(failure.exception))
        self.assertIn("fixture child failure", str(failure.exception))
        for expected in ("Huấn luyện bắt đầu ✓", "stderr trước lỗi", "Traceback", "RuntimeError: fixture child failure"):
            self.assertIn(expected, captured.getvalue())
            self.assertIn(expected, log_path.read_text(encoding="utf-8"))
        after_failure = log_path.read_text(encoding="utf-8")
        self.assertTrue(after_failure.startswith("previous session evidence\n"))
        with redirect_stdout(io.StringIO()):
            run_logged([sys.executable, "-c", "print('resumed child success')"], log_path, cwd=self.root)
        after_success = log_path.read_text(encoding="utf-8")
        self.assertTrue(after_success.startswith(after_failure))
        self.assertIn("resumed child success", after_success)
        self.assertEqual(checkpoint.read_bytes(), b"completed epoch checkpoint fixture")

    def test_data_signature_survives_code_update_and_changes_with_shard(self):
        original = inventory_fixture()
        updated_code = copy.deepcopy(original)
        updated_code["code"]["sha256"] = "new-code-hash"
        updated_code["protocol_summary_sha256"] = "new-code-provenance-hash"
        updated_code["code"]["bytes"] = 9999
        self.assertEqual(data_signature(original), data_signature(updated_code))
        changed_shard = copy.deepcopy(updated_code)
        changed_shard["data"]["shards"][0]["sha256"] = "different-raw-data-hash"
        self.assertNotEqual(data_signature(updated_code), data_signature(changed_shard))


class ColabNotebookTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_rebuild_preserves_user_colab_paths_schedule_and_t4_metadata(self):
        user = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
            "from pathlib import Path\n"
            "PLATFORM = 'colab'\n"
            "CLOUD_FILES = Path('/content/drive/MyDrive/cloud người dùng')\n"
            "PROJECT_ROOT = Path('/kaggle/working/old' if PLATFORM == 'kaggle' else '/content/user_project')\n"
            "RUN_ROOT = Path('/kaggle/working/old_run' if PLATFORM == 'kaggle' else '/content/drive/MyDrive/user runs')\n"
            "EXISTING_DATA_ROOT = Path('/content/data/Photometric_DB_Full')\n"
            "ORIGINAL_ARCHIVES_ROOT = Path('/content/drive/MyDrive/ZIP gốc')\n"
            "RESUME_CHECKPOINT = RUN_ROOT / 'last.pt'\n"
            "TRAIN_EPOCHS = 11\nBATCH_SIZE = 3\nVERIFY_SAMPLE_HASHES = True\n"
            "LOSS_TYPE = 'arcface'\nARCFACE_SCALE = 32.0\nARCFACE_MARGIN = 0.3\nMONITOR_TEST = False\n"
        )])
        metadata = {
            "colab": {"gpuType": "T4", "provenance": [], "name": "user notebook"},
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        }
        user.metadata = copy.deepcopy(metadata)
        settings = read_settings(user)
        self.assertEqual(settings["CLOUD_FILES"], "/content/drive/MyDrive/cloud người dùng")
        self.assertEqual(settings["PROJECT_ROOT"], "/content/user_project")
        self.assertEqual(settings["RUN_ROOT"], "/content/drive/MyDrive/user runs")
        self.assertEqual(settings["ORIGINAL_ARCHIVES_ROOT"], "/content/drive/MyDrive/ZIP gốc")
        self.assertEqual(settings["RESUME_CHECKPOINT"], "/content/drive/MyDrive/user runs/last.pt")
        self.assertEqual((settings["TRAIN_EPOCHS"], settings["BATCH_SIZE"]), (11, 3))
        rebuilt = make_notebook(settings, copy.deepcopy(metadata))
        self.assertEqual(read_settings(rebuilt), settings)
        self.assertEqual(dict(rebuilt.metadata), metadata)
        cells = [cell for cell in rebuilt.cells if cell.cell_type == "code"]
        self.assertEqual(len(cells), 10)
        for index, cell in enumerate(cells):
            compile(cell.source, f"colab_cell_{index}", "exec")
        combined = "\n".join(cell.source for cell in rebuilt.cells).lower()
        self.assertNotIn("kaggle", combined)

    def config_namespace(self, run_root, resume=None):
        training_root = self.root / "training"
        config_root = training_root / "configs"
        config_root.mkdir(parents=True, exist_ok=True)
        (config_root / "fusion_convnext_tiny.json").write_text(json.dumps({"model": "fixture"}), encoding="utf-8")
        return {
            "Path": Path, "json": json, "TRAINING_ROOT": training_root,
            "PROTOCOL_ROOT": self.root / "protocol", "DATA_ROOT": self.root / "data",
            "RUN_ROOT": run_root, "RESUME_CHECKPOINT": resume,
            "TRAIN_EPOCHS": 20, "BATCH_SIZE": 4, "NUM_WORKERS": 0,
            "LOSS_TYPE": "arcface", "ARCFACE_SCALE": 64.0, "ARCFACE_MARGIN": 0.5,
            "MONITOR_TEST": True,
        }

    def test_runtime_config_propagates_arcface_settings_and_both_evaluation_splits(self):
        source = notebook_cell(make_notebook(), "CONFIG_PATH =")
        namespace = self.config_namespace(self.root / "new_arcface_run")
        namespace.update({"ARCFACE_SCALE": 32.0, "ARCFACE_MARGIN": 0.3, "MONITOR_TEST": False})
        with redirect_stdout(io.StringIO()):
            exec(compile(source, "colab_config", "exec"), namespace)
        config = json.loads(namespace["CONFIG_PATH"].read_text(encoding="utf-8"))
        self.assertEqual(config["loss_type"], "arcface")
        self.assertEqual(config["arcface_scale"], 32.0)
        self.assertEqual(config["arcface_margin"], 0.3)
        self.assertFalse(config["monitor_test"])
        for split in ("validation", "test"):
            for role in ("gallery", "probe"):
                self.assertEqual(config[f"{split}_{role}_manifest"],
                                 str(namespace["PROTOCOL_ROOT"] / f"{split}_{role}.csv"))

    def test_existing_checkpoint_guard_runs_before_runtime_config_write(self):
        source = notebook_cell(make_notebook(), "CONFIG_PATH =")
        run_root = self.root / "run"
        run_root.mkdir()
        checkpoint = run_root / "last.pt"
        checkpoint.write_bytes(b"completed epoch checkpoint")
        namespace = self.config_namespace(run_root)
        runtime_config = namespace["TRAINING_ROOT"] / "configs/runtime_fusion.json"
        runtime_config.write_text('{"saved_run_configuration": true}', encoding="utf-8")
        original_config = runtime_config.read_bytes()
        with self.assertRaisesRegex(ValueError, "last.pt"):
            with redirect_stdout(io.StringIO()):
                exec(compile(source, "colab_config", "exec"), namespace)
        self.assertEqual(runtime_config.read_bytes(), original_config)
        self.assertEqual(checkpoint.read_bytes(), b"completed epoch checkpoint")

    def test_missing_resume_checkpoint_guard_preserves_runtime_config(self):
        source = notebook_cell(make_notebook(), "CONFIG_PATH =")
        namespace = self.config_namespace(self.root / "run", self.root / "missing/last.pt")
        runtime_config = namespace["TRAINING_ROOT"] / "configs/runtime_fusion.json"
        runtime_config.write_text('{"saved_run_configuration": true}', encoding="utf-8")
        original_config = runtime_config.read_bytes()
        with self.assertRaises(FileNotFoundError):
            with redirect_stdout(io.StringIO()):
                exec(compile(source, "colab_config", "exec"), namespace)
        self.assertEqual(runtime_config.read_bytes(), original_config)

    def test_actual_staging_cell_reuses_complete_data_after_code_only_update(self):
        notebook = make_notebook()
        project = self.root / "project"
        protocol = project / "artifacts/week1/protocol"
        dataset = project / "datasets/Photometric_DB_Full"
        protocol.mkdir(parents=True)
        dataset.mkdir(parents=True)
        manifest_names = ("train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv")
        fields = ("id", "session", "normal_path", "albedo_path", "normal_sha256", "albedo_sha256")
        expected_paths = []
        for index, name in enumerate(manifest_names):
            row = {"id": str(index), "session": "2020-01-01_00-00-00"}
            for modality in ("normal", "albedo"):
                relative = f"{index}/{row['session']}/{modality}.npy"
                asset = dataset / relative
                asset.parent.mkdir(parents=True, exist_ok=True)
                asset.write_bytes(f"fixture:{index}:{modality}".encode())
                row[f"{modality}_path"] = relative
                row[f"{modality}_sha256"] = file_hash(asset)
                expected_paths.append(relative)
            with (protocol / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row)
        summary = {
            "manifest_sha256": {name: file_hash(protocol / name) for name in manifest_names},
            "partition_counts": {"train": {"sessions": 1, "identities": 1}},
        }
        (protocol / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        original = inventory_fixture()
        original["protocol_summary_sha256"] = file_hash(protocol / "summary.json")
        marker = project / "datasets/bundle_extracted.sha256"
        marker.write_text(data_signature(original), encoding="utf-8")
        updated = copy.deepcopy(original)
        updated["code"]["sha256"] = "updated-code-with-logging-fix"
        extractor = Mock(side_effect=AssertionError("Complete staged raw data must not be extracted again"))
        namespace = {
            "Path": Path, "csv": csv, "json": json, "inventory": updated,
            "data_signature": data_signature, "sha256": file_hash,
            "extract_checked": extractor, "EXISTING_DATA_ROOT": None,
            "ORIGINAL_ARCHIVES_ROOT": None,
            "PROJECT_ROOT": project, "PROTOCOL_ROOT": protocol,
            "CLOUD_FILES": self.root / "cloud_without_zips", "VERIFY_SAMPLE_HASHES": True,
        }
        with redirect_stdout(io.StringIO()):
            exec(compile(notebook_cell(notebook, "data_digest = data_signature"), "colab_staging", "exec"), namespace)
            exec(compile(notebook_cell(notebook, "seen_paths = set()"), "colab_verify", "exec"), namespace)
        extractor.assert_not_called()
        self.assertEqual(namespace["DATA_ROOT"], dataset)
        self.assertEqual(namespace["seen_paths"], set(expected_paths))
        self.assertEqual(marker.read_text(encoding="utf-8"), data_signature(updated))
        self.assertEqual(data_signature(original), data_signature(updated))

    def test_actual_staging_cell_accepts_original_zips_without_paired_shards(self):
        project = self.root / "project"
        protocol = project / "artifacts/week1/protocol"
        protocol.mkdir(parents=True)
        originals = self.root / "originals"
        originals.mkdir()
        session = "2008-02-23_12-21-31"
        row = {}
        members = {}
        for kind in ("normal", "albedo"):
            relative = f"1001/{session}/{kind}_map_new_crop.exr.npy"
            payload = f"small fixture:{kind}".encode()
            row[kind + "_path"] = relative
            row[kind + "_sha256"] = hashlib.sha256(payload).hexdigest()
            members["Photometric_DB_Full/" + relative] = payload
        names = ("train.csv", "validation_gallery.csv", "validation_probe.csv", "test_gallery.csv", "test_probe.csv")
        for name in names:
            with (protocol / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
        summary = {"manifest_sha256": {name: file_hash(protocol / name) for name in names}}
        (protocol / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        with zipfile.ZipFile(originals / "Photometric_DB_Full-20260920T153117Z-1-001.zip", "w") as archive:
            for name, payload in members.items():
                archive.writestr(name, payload)
            archive.writestr("Photometric_DB_Full/checkpoints/unused.pth", b"not a model input")
        inventory = inventory_fixture()
        inventory["protocol_summary_sha256"] = file_hash(protocol / "summary.json")
        extractor = Mock(side_effect=AssertionError("Original mode must not open paired shards"))
        namespace = {
            "Path": Path, "csv": csv, "json": json, "inventory": inventory,
            "data_signature": data_signature, "sha256": file_hash,
            "extract_checked": extractor, "EXISTING_DATA_ROOT": None,
            "ORIGINAL_ARCHIVES_ROOT": originals, "PROJECT_ROOT": project,
            "PROTOCOL_ROOT": protocol, "CLOUD_FILES": self.root / "cloud_without_shards",
        }
        with redirect_stdout(io.StringIO()):
            exec(compile(notebook_cell(make_notebook(), "data_digest = data_signature"), "original_zip_staging", "exec"), namespace)
        extractor.assert_not_called()
        report = json.loads((project / "original_zip_staging_report.json").read_text())
        self.assertEqual(report["required_file_count"], 2)
        self.assertEqual(report["extracted_file_count"], 2)
        self.assertEqual(report["archive_copy_bytes"], 0)
        for name, payload in members.items():
            self.assertEqual((project / "datasets" / name).read_bytes(), payload)
        self.assertFalse((namespace["DATA_ROOT"] / "checkpoints").exists())


if __name__ == "__main__":
    unittest.main()
