"""Sync delivery preserves user choices and executed notebook evidence."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import nbformat

from tools import sync_experiment_delivery as sync


def notebook(identity=None, *, executed=False, runtime_sha="fresh-runtime"):
    settings = ("from pathlib import Path\n"
                "drive.mount('/content/drive')\n"
                "CLOUD_FILES = Path('/content/drive/MyDrive/custom_cloud')\n"
                "PROJECT_ROOT = Path('/content/my_custom_project')\n"
                "RUN_ROOT = Path('/content/drive/MyDrive/custom_run')\n"
                "RESUME_CHECKPOINT = RUN_ROOT/'last.pt'\n"
                "STOP_AFTER_EPOCHS = None\n"
                "BATCH_SIZE = 4\n"
                "PK_IDENTITIES = 2\n"
                "BATCHES_PER_EPOCH = 488\n")
    if identity:
        settings += f"EXPERIMENT_ID = {identity!r}\n"
    else:
        settings += "RUNS_ROOT = Path('/content/drive/MyDrive/custom_runs')\nSUMMARY_ROOT = Path('/content/custom_summary')\n"
    result = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell("Explanation"),
                                           nbformat.v4.new_code_cell(settings),
                                           nbformat.v4.new_code_cell("updated_bootstrap = True\n")],
                                    metadata={"user_tag": "preserved", "faceid_runtime_sha256": runtime_sha})
    result.cells[1].metadata = {"custom_configuration_metadata": {"collapsed": False}}
    if executed:
        result.cells[2].execution_count = 7
        result.cells[2].outputs = [nbformat.v4.new_output("error", ename="FileNotFoundError",
                                                       evalue="Old catalog absent", traceback=["saved evidence"])]
    return result


class ExperimentSyncTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.project = Path(self.temporary.name)
        self.configs = self.project / "training/configs/experiments"
        self.notebooks = self.project / "training/notebooks/experiments"
        self.protocol = self.project / "artifacts/week1/protocol"
        self.cloud = self.project / "artifacts/week1/cloud"
        for path in (self.configs, self.notebooks, self.protocol, self.cloud):
            path.mkdir(parents=True)
        (self.protocol / "summary.json").write_text('{"locked":true}', encoding="utf-8")
        protocol_sha = sync.digest_file(self.protocol / "summary.json")
        entries = []
        for identity in ("A1", "A2", "A3", "A4", "B1", "B2"):
            config = self.configs / f"{identity}.json"
            config.write_text(json.dumps({"experiment_id": identity, "pretrained": True}), encoding="utf-8")
            entries.append({"experiment_id": identity, "config": config.name,
                            "config_sha256": sync.digest_file(config), "notebook": f"{identity}_Colab.ipynb"})
            nbformat.write(notebook(identity, executed=identity == "A1", runtime_sha="old-runtime"),
                           self.notebooks / f"{identity}_Colab.ipynb")
        nbformat.write(notebook(runtime_sha="old-runtime"), self.notebooks / "00_Compare_Experiments.ipynb")
        (self.configs / "catalog.json").write_text(json.dumps({"experiments": entries}), encoding="utf-8")
        self.data = self.cloud / "faceid_paired_001.zip"
        self.data.write_bytes(b"unmodified-existing-data-shard")
        self.inventory = {"version": 1, "protocol_summary_sha256": protocol_sha,
                          "code": {"path": "faceid_october_code.zip", "sha256": "old-code"},
                          "data": {"shards": [{"path": self.data.name, "bytes": self.data.stat().st_size,
                                               "sha256": "preserved-existing-data-checksum", "files": 17}]}}
        (self.cloud / "bundle_inventory.json").write_text(json.dumps(self.inventory), encoding="utf-8")
        self.runtime = {"version": 1, "sha256": "fresh-runtime", "bytes": 123, "files": ["faceid/train.py"],
                        "inventory": {"protocol_summary_sha256": protocol_sha,
                                      "data": copy.deepcopy(self.inventory["data"])}}
        self.patches = [mock.patch.object(sync, name, value) for name, value in
                        (("PROJECT", self.project), ("CONFIGS", self.configs),
                         ("NOTEBOOKS", self.notebooks), ("PROTOCOL", self.protocol))]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.temporary.cleanup()

    def pack_code(self, cloud, protocol):
        archive = cloud / "faceid_october_code.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            for path in self.notebooks.glob("*.ipynb"):
                bundle.write(path, "training/notebooks/experiments/" + path.name)
        return {"path": archive.name, "sha256": sync.digest_file(archive),
                "bytes": archive.stat().st_size, "files": 7}

    def make_experiment(self, entry, *, runtime_bundle):
        return notebook(entry["experiment_id"], runtime_sha=runtime_bundle["sha256"])

    def make_comparison(self, *, runtime_bundle):
        return notebook(runtime_sha=runtime_bundle["sha256"])

    def test_all_seven_share_one_capsule_preserve_settings_and_back_up_exact_executed_bytes(self):
        before = {path.name: path.read_bytes() for path in self.notebooks.glob("*.ipynb")}
        old = {name: nbformat.reads(payload.decode("utf-8"), as_version=4) for name, payload in before.items()}
        data_bytes, data_stat = self.data.read_bytes(), self.data.stat()
        with mock.patch.object(sync, "build_runtime_bundle", return_value=self.runtime) as capsule_build, \
                mock.patch.object(sync.builder, "make_experiment_notebook", side_effect=self.make_experiment) as experiments, \
                mock.patch.object(sync.builder, "make_comparison_notebook", side_effect=self.make_comparison) as comparison, \
                mock.patch.object(sync.pack_cloud, "pack_code", side_effect=self.pack_code) as code_pack:
            report = sync.synchronization("2026-10-14")
        self.assertEqual(capsule_build.call_count, 1)
        self.assertEqual(experiments.call_count, 6)
        self.assertEqual(comparison.call_count, 1)
        self.assertTrue(all(call.kwargs["runtime_bundle"] is self.runtime for call in experiments.call_args_list))
        self.assertIs(comparison.call_args.kwargs["runtime_bundle"], self.runtime)
        self.assertEqual(code_pack.call_count, 1)
        self.assertEqual(report["notebook_count"], 7)
        self.assertEqual(report["backup_count"], 1)
        self.assertEqual(report["previously_executed_notebook_count"], 1)
        self.assertFalse(report["gpu_used"])
        for path in self.notebooks.glob("*.ipynb"):
            fresh = nbformat.read(path, as_version=4)
            original_settings, fresh_settings = sync.settings_cell(old[path.name]), sync.settings_cell(fresh)
            self.assertEqual(fresh_settings.source, original_settings.source)
            self.assertEqual(fresh_settings.metadata, original_settings.metadata)
            self.assertEqual(fresh.metadata["user_tag"], old[path.name].metadata["user_tag"])
            self.assertEqual(fresh.metadata["faceid_runtime_sha256"], self.runtime["sha256"])
            self.assertTrue(all(not cell.outputs and cell.execution_count is None
                                for cell in fresh.cells if cell.cell_type == "code"))
        backup = Path(report["backup_files"][0]["path"])
        self.assertEqual(backup.read_bytes(), before["A1_Colab.ipynb"])
        self.assertIn(hashlib.sha256(before["A1_Colab.ipynb"]).hexdigest(), backup.name)
        self.assertEqual(self.data.read_bytes(), data_bytes)
        self.assertEqual((self.data.stat().st_size, self.data.stat().st_mtime_ns),
                         (data_stat.st_size, data_stat.st_mtime_ns))
        after_inventory = json.loads((self.cloud / "bundle_inventory.json").read_text(encoding="utf-8"))
        self.assertEqual({key: value for key, value in after_inventory.items() if key != "code"},
                         {key: value for key, value in self.inventory.items() if key != "code"})

    def test_config_catalog_hash_mismatch_stops_before_replacing_notebooks_or_packing(self):
        before = {path.name: path.read_bytes() for path in self.notebooks.glob("*.ipynb")}
        (self.configs / "A1.json").write_text('{"changed":true}', encoding="utf-8")
        with mock.patch.object(sync, "build_runtime_bundle") as build, \
                mock.patch.object(sync.pack_cloud, "pack_code") as pack, \
                self.assertRaisesRegex(ValueError, "Config/catalog SHA256 mismatch"):
            sync.synchronization()
        build.assert_not_called()
        pack.assert_not_called()
        self.assertEqual({path.name: path.read_bytes() for path in self.notebooks.glob("*.ipynb")}, before)

    def test_old_a1_experiment_id_mismatch_rejects_before_any_notebook_mutation(self):
        nbformat.write(notebook("A2", executed=True), self.notebooks / "A1_Colab.ipynb")
        before = {path.name: path.read_bytes() for path in self.notebooks.glob("*.ipynb")}
        with mock.patch.object(sync, "build_runtime_bundle", return_value=self.runtime), \
                mock.patch.object(sync.builder, "make_experiment_notebook", side_effect=self.make_experiment), \
                mock.patch.object(sync.pack_cloud, "pack_code") as pack, \
                self.assertRaisesRegex(ValueError, "EXPERIMENT_ID does not match"):
            sync.synchronization()
        pack.assert_not_called()
        self.assertEqual({path.name: path.read_bytes() for path in self.notebooks.glob("*.ipynb")}, before)

    def test_same_protocol_but_different_data_inventory_rejects_before_any_writes(self):
        before_notebooks = {path.name: path.read_bytes() for path in self.notebooks.glob("*.ipynb")}
        before_inventory = (self.cloud / "bundle_inventory.json").read_bytes()
        before_data = self.data.read_bytes()
        self.runtime["inventory"]["data"]["shards"][0]["sha256"] = "another-data-shard-checksum"
        with mock.patch.object(sync, "build_runtime_bundle", return_value=self.runtime), \
                mock.patch.object(sync.builder, "make_experiment_notebook") as experiments, \
                mock.patch.object(sync.builder, "make_comparison_notebook") as comparison, \
                mock.patch.object(sync.pack_cloud, "pack_code") as pack, \
                self.assertRaisesRegex(ValueError, "different data shards"):
            sync.synchronization()
        experiments.assert_not_called()
        comparison.assert_not_called()
        pack.assert_not_called()
        self.assertEqual({path.name: path.read_bytes() for path in self.notebooks.glob("*.ipynb")}, before_notebooks)
        self.assertEqual((self.cloud / "bundle_inventory.json").read_bytes(), before_inventory)
        self.assertEqual(self.data.read_bytes(), before_data)
        self.assertFalse((self.project / "artifacts/a1_debug").exists())

    def test_selected_next_runs_reset_only_run_controls_and_preserve_completed_a1_exactly(self):
        selected = ["A2", "A3", "A4", "B1", "B2"]
        before = {path.name: path.read_bytes() for path in self.notebooks.glob("*.ipynb")}
        original_settings = {name: sync.settings_cell(nbformat.reads(payload.decode("utf-8"), as_version=4)).source
                             for name, payload in before.items()}
        data_bytes, data_stat = self.data.read_bytes(), self.data.stat()
        with mock.patch.object(sync, "build_runtime_bundle", return_value=self.runtime), \
                mock.patch.object(sync.builder, "make_experiment_notebook", side_effect=self.make_experiment) as generated, \
                mock.patch.object(sync.builder, "make_comparison_notebook", side_effect=self.make_comparison), \
                mock.patch.object(sync.pack_cloud, "pack_code", side_effect=self.pack_code):
            report = sync.synchronization("2026-10-15", experiments=selected, include_comparison=True,
                                          reset_run_controls=True)
        self.assertEqual(generated.call_count, 5)
        self.assertEqual(report["notebook_count"], 6)
        self.assertEqual(report["backup_count"], 0)
        self.assertEqual(report["selected_experiments"], selected)
        self.assertEqual((self.notebooks / "A1_Colab.ipynb").read_bytes(), before["A1_Colab.ipynb"])
        untouched = report["untouched_notebooks"]
        self.assertEqual(len(untouched), 1)
        self.assertEqual(untouched[0]["before_sha256"], untouched[0]["sha256"])
        self.assertTrue(untouched[0]["execution_preserved"])
        self.assertEqual(untouched[0]["output_count"], 1)
        for identity in selected:
            path = self.notebooks / f"{identity}_Colab.ipynb"
            fresh = nbformat.read(path, as_version=4)
            expected = original_settings[path.name].replace("RESUME_CHECKPOINT = RUN_ROOT/'last.pt'", "RESUME_CHECKPOINT = None")
            expected = expected.replace("STOP_AFTER_EPOCHS = None", "STOP_AFTER_EPOCHS = 1")
            self.assertEqual(sync.settings_cell(fresh).source, expected)
            self.assertEqual(fresh.metadata["faceid_runtime_sha256"], self.runtime["sha256"])
        comparison = nbformat.read(self.notebooks / "00_Compare_Experiments.ipynb", as_version=4)
        self.assertEqual(sync.settings_cell(comparison).source, original_settings["00_Compare_Experiments.ipynb"])
        with zipfile.ZipFile(self.cloud / "faceid_october_code.zip") as bundle:
            self.assertEqual(bundle.read("training/notebooks/experiments/A1_Colab.ipynb"), before["A1_Colab.ipynb"])
        self.assertEqual(self.data.read_bytes(), data_bytes)
        self.assertEqual((self.data.stat().st_size, self.data.stat().st_mtime_ns),
                         (data_stat.st_size, data_stat.st_mtime_ns))
        self.assertEqual(json.loads((self.cloud / "bundle_inventory.json").read_text())["data"], self.inventory["data"])

    def test_unknown_selected_experiment_rejects_before_capsule_build_or_any_writes(self):
        before = {path.name: path.read_bytes() for path in self.notebooks.glob("*.ipynb")}
        before_inventory = (self.cloud / "bundle_inventory.json").read_bytes()
        with mock.patch.object(sync, "build_runtime_bundle") as build, \
                mock.patch.object(sync.pack_cloud, "pack_code") as pack, \
                self.assertRaisesRegex(ValueError, "Unknown experiment IDs: C1"):
            sync.synchronization(experiments=["A2", "C1"], reset_run_controls=True)
        build.assert_not_called()
        pack.assert_not_called()
        self.assertEqual({path.name: path.read_bytes() for path in self.notebooks.glob("*.ipynb")}, before)
        self.assertEqual((self.cloud / "bundle_inventory.json").read_bytes(), before_inventory)
        self.assertFalse((self.project / "artifacts/a1_debug").exists())


if __name__ == "__main__":
    unittest.main()
