"""Small source trees verify deterministic runtime capsules and provenance."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import stat
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

from faceid.runtime import data_signature
from tools.runtime_bundle import REQUIRED_MEMBERS, build_runtime_bundle


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


class RuntimeBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.project = Path(self.temporary.name)
        for name in REQUIRED_MEMBERS:
            if name.endswith(".py"):
                self.write(name, f'"""Runtime source fixture: {name}."""\n'.encode())
        self.write("training/configs/fusion_convnext_tiny.json", b'{"loss_type":"arcface"}\n')
        protocol = "artifacts/week1/protocol"
        names = ("train.csv", "validation_gallery.csv", "validation_probe.csv",
                 "test_gallery.csv", "test_probe.csv", "validation_probe_cross_day.csv",
                 "test_probe_cross_day.csv", "excluded.csv")
        manifest_hashes = {}
        for name in names:
            content = f"id,session\n1001,{name}\n".encode()
            self.write(f"{protocol}/{name}", content)
            manifest_hashes[name] = digest(content)
        summary = json.dumps({"manifest_sha256": manifest_hashes}, sort_keys=True).encode()
        self.write(f"{protocol}/summary.json", summary)
        entries = []
        for experiment_id in ("A1", "A2", "A3", "A4", "B1", "B2"):
            name = f"{experiment_id}_fixture.json"
            config = json.dumps({"experiment_id": experiment_id, "loss_type": "arcface"}, sort_keys=True).encode()
            self.write(f"training/configs/experiments/{name}", config)
            entries.append({"experiment_id": experiment_id, "config": name, "config_sha256": digest(config),
                            "group": "MULTI173" if experiment_id in {"A2", "A3", "A4"} else "FULL317"})
        self.write("training/configs/experiments/catalog.json", json.dumps({"experiments": entries}).encode())
        multi = b"id,session\n1001,one\n1001,two\n"
        self.write("artifacts/experiments/protocol/train_multisession.csv", multi)
        self.write("artifacts/experiments/protocol/multisession_provenance.json", json.dumps({
            "source": {"sha256_before": manifest_hashes["train.csv"]},
            "output_sha256": {"train_multisession.csv": digest(multi)},
        }).encode())
        self.write("artifacts/experiments/baselines/B0_ce_epochs.csv", b"epoch,train_loss\n1,2.0\n")
        self.write("artifacts/experiments/baselines/B0_ce_summary.json", b'{"best_epoch":1}\n')
        self.data_inventory = {"shards": [{"path": "faceid_paired_001.zip", "sha256": "a" * 64,
                                          "bytes": 9000, "files": 6}],
                               "source_files": 6, "source_bytes": 12000, "seconds": 123.0}
        self.write("artifacts/week1/cloud/bundle_inventory.json", json.dumps({
            "version": 1, "data_is_raw": True, "protocol_summary_sha256": digest(summary),
            "data": self.data_inventory,
            "code": {"path": "older_code.zip", "sha256": "b" * 64, "bytes": 123, "files": 1},
        }).encode())

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, name, payload):
        path = self.project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def snapshot(self):
        return {path.relative_to(self.project).as_posix(): path.read_bytes()
                for path in self.project.rglob("*") if path.is_file()}

    def test_same_sources_produce_identical_zip_and_fixed_metadata_without_side_effects(self):
        before = self.snapshot()
        captured = io.StringIO()
        with redirect_stdout(captured):
            first = build_runtime_bundle(self.project)
            second = build_runtime_bundle(self.project)
        self.assertEqual(first, second)
        self.assertEqual(first["version"], 1)
        self.assertEqual(captured.getvalue(), "")
        self.assertEqual(self.snapshot(), before)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(first["payload_b64"]))) as bundle:
            self.assertEqual(bundle.namelist(), sorted(bundle.namelist()))
            for info in bundle.infolist():
                self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
                self.assertEqual(info.create_system, 3)
                self.assertTrue(stat.S_ISREG(info.external_attr >> 16))
                self.assertEqual((info.external_attr >> 16) & 0o777, 0o644)
                self.assertEqual(info.compress_type, zipfile.ZIP_DEFLATED)

    def test_zip_and_every_member_match_returned_hashes_without_recursive_inventory(self):
        result = build_runtime_bundle(self.project)
        payload = base64.b64decode(result["payload_b64"], validate=True)
        self.assertEqual(len(payload), result["bytes"])
        self.assertEqual(digest(payload), result["sha256"])
        code = result["inventory"]["code"]
        self.assertEqual(code["path"], "faceid_experiments_runtime.zip")
        self.assertEqual(code["sha256"], result["sha256"])
        self.assertEqual(code["bytes"], result["bytes"])
        self.assertEqual(code["files"], len(result["files"]))
        metadata = {item["path"]: item for item in result["files"]}
        with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
            self.assertEqual(set(bundle.namelist()), set(metadata))
            self.assertTrue(REQUIRED_MEMBERS.issubset(bundle.namelist()))
            self.assertFalse(any("inventory" in name for name in bundle.namelist()))
            for name in bundle.namelist():
                content = bundle.read(name)
                self.assertEqual(digest(content), metadata[name]["sha256"])
                self.assertEqual(len(content), metadata[name]["bytes"])

    def test_forbidden_large_or_recursive_artifacts_are_excluded(self):
        forbidden = ("datasets/Photometric_DB_Full/large.npy", "datasets/original.zip",
                     "training/notebooks/experiments/A1.ipynb", "training/tools/build_experiment_notebooks.py",
                     "training/tools/runtime_bundle.py", "training/tests/test_runtime_bundle.py",
                     "training/.venv/installed.py", "artifacts/runs/last.pt",
                     "artifacts/week1/cloud/faceid_paired_001.zip")
        for name in forbidden:
            self.write(name, b"must never enter a runtime capsule")
        result = build_runtime_bundle(self.project)
        members = {item["path"] for item in result["files"]}
        self.assertTrue(members.isdisjoint(forbidden))
        self.assertTrue(all("\\" not in name and ":" not in name and ".." not in Path(name).parts
                            and not name.startswith("/") for name in members))
        self.assertIn("artifacts/week1/protocol/test_probe_cross_day.csv", members)
        self.assertIn("artifacts/week1/protocol/excluded.csv", members)

    def test_data_inventory_and_cache_signature_survive_runtime_source_changes(self):
        before = build_runtime_bundle(self.project)
        self.write("training/faceid/train.py", b'"""Updated training implementation."""\n')
        after = build_runtime_bundle(self.project)
        self.assertNotEqual(before["sha256"], after["sha256"])
        self.assertEqual(before["inventory"]["data"], self.data_inventory)
        self.assertEqual(after["inventory"]["data"], self.data_inventory)
        self.assertEqual(data_signature(before["inventory"]), data_signature(after["inventory"]))
        self.assertEqual(before["inventory"]["protocol_summary_sha256"], after["inventory"]["protocol_summary_sha256"])

    def test_changed_config_with_stale_catalog_checksum_is_rejected(self):
        self.write("training/configs/experiments/A1_fixture.json", b'{"loss_type":"cross_entropy"}\n')
        with self.assertRaisesRegex(ValueError, "catalog/config SHA-256 mismatch"):
            build_runtime_bundle(self.project)

    def test_unsafe_catalog_config_path_is_rejected(self):
        path = self.project / "training/configs/experiments/catalog.json"
        catalog = json.loads(path.read_text())
        catalog["experiments"][0]["config"] = "../../outside.json"
        path.write_text(json.dumps(catalog), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid experiment config name"):
            build_runtime_bundle(self.project)

    def test_cloud_protocol_digest_mismatch_is_rejected(self):
        path = self.project / "artifacts/week1/cloud/bundle_inventory.json"
        inventory = json.loads(path.read_text())
        inventory["protocol_summary_sha256"] = "0" * 64
        path.write_text(json.dumps(inventory), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "protocol summary SHA-256 differ"):
            build_runtime_bundle(self.project)

    def test_changed_manifest_or_multi_subset_is_rejected_before_packaging(self):
        cases = (("artifacts/week1/protocol/test_probe.csv", "Protocol manifest SHA-256"),
                 ("artifacts/experiments/protocol/train_multisession.csv", "MULTI173 manifest SHA-256"))
        for name, message in cases:
            with self.subTest(name=name):
                path = self.project / name
                original = path.read_bytes()
                path.write_bytes(original + b"altered row\n")
                with self.assertRaisesRegex(ValueError, message):
                    build_runtime_bundle(self.project)
                path.write_bytes(original)

    def test_missing_runtime_dependency_is_reported(self):
        (self.project / "training/faceid/sampling.py").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "sampling.py"):
            build_runtime_bundle(self.project)


if __name__ == "__main__":
    unittest.main()
