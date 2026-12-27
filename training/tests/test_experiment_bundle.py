"""Run the actual Colab bootstrap against compatible and older code bundles."""
from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

from tools.build_experiment_notebooks import experiment_bootstrap_source
from tools.build_notebook import make_notebook

PROJECT = Path(__file__).resolve().parents[2]
CURRENT_CLOUD = PROJECT / "artifacts/week1/cloud"
PREVIOUS_CLOUD = PROJECT / "artifacts/experiments/verification/previous_cloud"
CATALOG_MEMBER = "training/configs/experiments/catalog.json"
A1_CONFIG_MEMBER = "training/configs/experiments/A1_tiny_arcface_full.json"


class ExperimentBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.project = self.root / "runtime_project"
        self.data = self.project / "datasets/Photometric_DB_Full/sentinel.npy"
        self.data.parent.mkdir(parents=True)
        self.data.write_bytes(b"existing data must remain unchanged")
        self.marker = self.project / "datasets/bundle_extracted.sha256"
        self.marker.write_bytes(b"existing verified data marker")
        self.checkpoint = self.project / "runs/last.pt"
        self.checkpoint.parent.mkdir()
        self.checkpoint.write_bytes(b"existing checkpoint must remain unchanged")
        template = make_notebook()
        bootstrap = next(cell.source for cell in template.cells
                         if cell.cell_type == "code" and "def extract_checked" in cell.source)
        self.source = experiment_bootstrap_source(bootstrap)
        with zipfile.ZipFile(CURRENT_CLOUD / "faceid_october_code.zip") as bundle:
            self.current_members = {name: bundle.read(name) for name in bundle.namelist()}

    def tearDown(self):
        self.temporary.cleanup()

    def snapshot(self):
        return {str(path.relative_to(self.project)): path.read_bytes()
                for path in self.project.rglob("*") if path.is_file()}

    def execute_bootstrap(self, cloud, experiment_id="A1"):
        namespace = {"Path": Path, "json": json, "os": os, "sys": sys,
                     "hashlib": hashlib, "zipfile": zipfile, "stat": stat,
                     "CLOUD_FILES": cloud, "PROJECT_ROOT": self.project}
        if experiment_id is not None:
            namespace["EXPERIMENT_ID"] = experiment_id
        previous_cwd, previous_path = Path.cwd(), sys.path[:]
        try:
            with redirect_stdout(io.StringIO()):
                exec(compile(self.source, "actual_experiment_colab_bootstrap", "exec"), namespace)
            return namespace
        finally:
            os.chdir(previous_cwd)
            sys.path[:] = previous_path

    def fixture_cloud(self, *, removed=(), changed=None):
        cloud = self.root / "fixture_cloud"
        cloud.mkdir(exist_ok=True)
        archive = cloud / "faceid_october_code.zip"
        changed = changed or {}
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name, payload in self.current_members.items():
                if name not in removed:
                    bundle.writestr(name, changed.get(name, payload))
        inventory = json.loads((CURRENT_CLOUD / "bundle_inventory.json").read_text(encoding="utf-8"))
        inventory["code"]["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        inventory["code"]["bytes"] = archive.stat().st_size
        (cloud / "bundle_inventory.json").write_text(json.dumps(inventory), encoding="utf-8")
        return cloud

    def assert_preserved(self, before):
        self.assertEqual(self.snapshot(), before)

    def test_actual_older_hash_matched_pair_is_rejected_before_extraction(self):
        inventory = json.loads((PREVIOUS_CLOUD / "bundle_inventory.json").read_text(encoding="utf-8"))
        actual = hashlib.sha256((PREVIOUS_CLOUD / inventory["code"]["path"]).read_bytes()).hexdigest()
        self.assertEqual(actual, inventory["code"]["sha256"])
        before = self.snapshot()
        with self.assertRaises(FileNotFoundError) as rejected:
            self.execute_bootstrap(PREVIOUS_CLOUD)
        self.assertIn("catalog.json", str(rejected.exception))
        for required_upload in ("faceid_october_code.zip", "bundle_inventory.json"):
            self.assertIn(required_upload, str(rejected.exception))
        self.assert_preserved(before)

    def test_stale_catalog_on_disk_does_not_make_an_older_zip_compatible(self):
        stale = self.project / CATALOG_MEMBER
        stale.parent.mkdir(parents=True)
        stale.write_bytes(self.current_members[CATALOG_MEMBER])
        before = self.snapshot()
        with self.assertRaises(FileNotFoundError):
            self.execute_bootstrap(PREVIOUS_CLOUD)
        self.assert_preserved(before)

    def test_current_bundle_extracts_code_and_preserves_existing_data_and_checkpoint(self):
        before = self.snapshot()
        namespace = self.execute_bootstrap(CURRENT_CLOUD)
        self.assertEqual(namespace["TRAINING_ROOT"], self.project / "training")
        self.assertTrue((self.project / CATALOG_MEMBER).is_file())
        selected = next(entry for entry in namespace["checked_experiment_bundle"]["experiments"]
                        if entry["experiment_id"] == "A1")
        self.assertEqual(selected["loss_type"], "arcface")
        for name, payload in before.items():
            self.assertEqual((self.project / name).read_bytes(), payload)
        self.assertEqual(list(self.project.rglob("*.npy")), [self.data])
        self.assertFalse(list(self.project.rglob("*.zip")))

    def test_missing_selected_config_rejects_before_any_extraction(self):
        cloud = self.fixture_cloud(removed=(A1_CONFIG_MEMBER,))
        before = self.snapshot()
        with self.assertRaises(FileNotFoundError) as rejected:
            self.execute_bootstrap(cloud)
        self.assertIn("A1_tiny_arcface_full.json", str(rejected.exception))
        self.assert_preserved(before)

    def test_changed_selected_config_with_a_matching_outer_inventory_is_rejected(self):
        cloud = self.fixture_cloud(changed={A1_CONFIG_MEMBER: b'{"loss_type": "cross_entropy"}'})
        before = self.snapshot()
        with self.assertRaises(ValueError) as rejected:
            self.execute_bootstrap(cloud)
        self.assertIn("A1_tiny_arcface_full.json", str(rejected.exception))
        self.assert_preserved(before)

    def test_missing_training_dependencies_reject_before_any_extraction(self):
        for member in ("training/faceid/train.py", "training/faceid/models.py",
                       "training/faceid/losses.py", "training/faceid/sampling.py",
                       "training/tools/profile_gpu.py"):
            with self.subTest(member=member):
                cloud = self.fixture_cloud(removed=(member,))
                before = self.snapshot()
                with self.assertRaises(FileNotFoundError) as rejected:
                    self.execute_bootstrap(cloud)
                self.assertIn(member, str(rejected.exception))
                self.assert_preserved(before)

    def test_multi_session_runs_require_their_manifest_and_provenance_before_extraction(self):
        for member in ("artifacts/experiments/protocol/train_multisession.csv",
                       "artifacts/experiments/protocol/multisession_provenance.json"):
            with self.subTest(member=member):
                cloud = self.fixture_cloud(removed=(member,))
                before = self.snapshot()
                with self.assertRaises(FileNotFoundError) as rejected:
                    self.execute_bootstrap(cloud, "A2")
                self.assertIn(member, str(rejected.exception))
                self.assert_preserved(before)

    def test_comparison_requires_historical_baselines_and_all_experiment_configs(self):
        for member in ("artifacts/experiments/baselines/B0_ce_epochs.csv",
                       "artifacts/experiments/baselines/B0_ce_summary.json",
                       "training/tools/compare_experiments.py",
                       "training/configs/experiments/B2_swin_t_arcface_full.json"):
            with self.subTest(member=member):
                cloud = self.fixture_cloud(removed=(member,))
                before = self.snapshot()
                with self.assertRaises(FileNotFoundError) as rejected:
                    self.execute_bootstrap(cloud, None)
                self.assertIn(member, str(rejected.exception))
                self.assert_preserved(before)

    def test_unknown_experiment_id_is_reported_before_extraction(self):
        before = self.snapshot()
        with self.assertRaises(ValueError) as rejected:
            self.execute_bootstrap(CURRENT_CLOUD, "NO_SUCH_EXPERIMENT")
        self.assertIn("NO_SUCH_EXPERIMENT", str(rejected.exception))
        self.assert_preserved(before)

    def test_current_comparison_bundle_bootstrap_needs_no_data_shards_or_gpu(self):
        namespace = self.execute_bootstrap(CURRENT_CLOUD, None)
        self.assertEqual(len(namespace["checked_experiment_bundle"]["experiments"]), 6)
        self.assertTrue((self.project / "artifacts/experiments/baselines/B0_ce_epochs.csv").is_file())
        self.assertEqual(list(self.project.rglob("*.npy")), [self.data])


if __name__ == "__main__":
    unittest.main()
