"""Execute notebook bootstraps with stale or absent external code bundles."""
from __future__ import annotations

import base64
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
import unittest
import zipfile
import hashlib

from tools.build_experiment_notebooks import embedded_bootstrap_source, RUNTIME_CONFIG
from tools.runtime_bundle import build_runtime_bundle

PROJECT = Path(__file__).resolve().parents[2]


class EmbeddedRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_runtime_bundle()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.original_cwd = Path.cwd()
        self.original_path = sys.path[:]
        self.original_modules = {key: module for key, module in sys.modules.items()
                                 if key in {"faceid", "tools"} or key.startswith(("faceid.", "tools."))}

    def tearDown(self):
        os.chdir(self.original_cwd)
        sys.path[:] = self.original_path
        for key in list(sys.modules):
            if key in {"faceid", "tools"} or key.startswith(("faceid.", "tools.")):
                sys.modules.pop(key, None)
        sys.modules.update(self.original_modules)
        self.temporary.cleanup()

    def state(self, project, experiment_id="A1"):
        return {"Path": Path, "json": json, "csv": csv, "os": os, "sys": sys,
                "zipfile": zipfile, "hashlib": hashlib, "stat": stat,
                "PROJECT_ROOT": project, "EXPERIMENT_ID": experiment_id,
                "CLOUD_FILES": PROJECT / "artifacts/arcface/previous_cloud"}

    def bootstrap(self, state, *, comparison=False):
        source = embedded_bootstrap_source(self.bundle, comparison=comparison)
        with redirect_stdout(io.StringIO()):
            exec(compile(source, "embedded_notebook_bootstrap", "exec"), state)

    def test_old_or_absent_drive_code_does_not_block_a1_and_multisession_config(self):
        for experiment_id, expected_count in (("A1", 2096), ("A2", 1952)):
            project = self.root / experiment_id
            sentinel = project / "datasets/Photometric_DB_Full/kept.npy"
            sentinel.parent.mkdir(parents=True)
            sentinel.write_bytes(b"existing data")
            state = self.state(project, experiment_id)
            if experiment_id == "A2":
                state["CLOUD_FILES"] = self.root / "no_code_or_inventory_on_drive"
            self.bootstrap(state)
            state.update(DATA_ROOT=project / "datasets/Photometric_DB_Full", RUN_ROOT=project / "run",
                         TRAIN_EPOCHS=20, BATCH_SIZE=4 if experiment_id == "A1" else 8,
                         NUM_WORKERS=0, PK_IDENTITIES=4, PK_SESSIONS=2,
                         BATCHES_PER_EPOCH=None if experiment_id == "A1" else 244,
                         MONITOR_TEST=True, RESUME_CHECKPOINT=None)
            with redirect_stdout(io.StringIO()):
                exec(compile(RUNTIME_CONFIG, "embedded_runtime_config", "exec"), state)
            self.assertEqual(len(state["train_rows"]), expected_count)
            self.assertEqual(state["config"]["loss_type"], "arcface")
            self.assertTrue(Path(state["config"]["train_manifest"]).is_relative_to(state["RUNTIME_ROOT"]))
            self.assertEqual(sentinel.read_bytes(), b"existing data")
            self.assertEqual(state["data_signature"](state["inventory"]),
                             state["data_signature"](self.bundle["inventory"]))

    def test_stale_faceid_module_is_replaced_without_reloading_torch(self):
        stale_package = types.ModuleType("faceid")
        stale_package.__path__ = []
        stale_runtime = types.ModuleType("faceid.runtime")
        stale_runtime.__file__ = str(self.root / "old/runtime.py")
        sentinel = object()
        stale_runtime.run_logged = sentinel
        sys.modules.update({"faceid": stale_package, "faceid.runtime": stale_runtime})
        previous_torch = sys.modules.get("torch")
        state = self.state(self.root / "project")
        self.bootstrap(state)
        self.assertIsNot(state["run_logged"], sentinel)
        self.assertTrue(Path(state["active_runtime"].__file__).is_relative_to(state["TRAINING_ROOT"]))
        self.assertIs(sys.modules.get("torch"), previous_torch)

    def test_corrupt_embedded_payload_fails_before_writing_runtime(self):
        changed = dict(self.bundle)
        raw = bytearray(base64.b64decode(changed["payload_b64"]))
        raw[0] ^= 1
        changed["payload_b64"] = base64.b64encode(raw).decode("ascii")
        state = self.state(self.root / "project")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            exec(compile(embedded_bootstrap_source(changed), "corrupt_embedded_runtime", "exec"), state)
        self.assertFalse(state["PROJECT_ROOT"].exists())

    def test_comparison_ignores_a_previous_experiment_id(self):
        state = self.state(self.root / "comparison", "UNKNOWN_PREVIOUS_ID")
        self.bootstrap(state, comparison=True)
        self.assertTrue((state["RUNTIME_ROOT"] / "artifacts/experiments/baselines/B0_ce_epochs.csv").is_file())


if __name__ == "__main__":
    unittest.main()
