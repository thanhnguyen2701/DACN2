"""Small protocol fixtures exercise splits and actual-byte leakage checks."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from faceid.protocol import MANIFEST_NAMES, build_protocol


class ProtocolFixture:
    def __init__(self, base: Path):
        self.root = base / "dataset"
        self.root.mkdir()
        self.qc_path = base / "qc.csv"
        self.sources = {name: [] for name in ("train_split.csv", "gallery_split.csv", "probe_split.csv")}
        self.qc = []

    def add(self, identity, session, source="train_split.csv", gender="1", valid=True, normal=None, albedo=None):
        identity = str(identity)
        self.sources[source].append({"id": identity, "session": session, "Gender": gender})
        if any(row["id"] == identity and row["session"] == session for row in self.qc):
            return
        folder = self.root / identity / session
        folder.mkdir(parents=True, exist_ok=True)
        normal = normal if normal is not None else f"normal:{identity}:{session}".encode()
        albedo = albedo if albedo is not None else f"albedo:{identity}:{session}".encode()
        normal_path, albedo_path = folder / "normal.npy", folder / "albedo.npy"
        normal_path.write_bytes(normal)
        albedo_path.write_bytes(albedo)
        self.qc.append({
            "id": identity, "session": session,
            "normal_path": normal_path.relative_to(self.root).as_posix(),
            "albedo_path": albedo_path.relative_to(self.root).as_posix(),
            "normal_valid": str(valid), "albedo_valid": str(valid), "pair_valid": str(valid),
            "reasons": "" if valid else "nonfinite_normal", "metadata_valid": "True",
            "metadata_conflict": "False", "cross_id_exact_duplicate": "False",
            "normal_sha256": hashlib.sha256(normal).hexdigest(),
            "albedo_sha256": hashlib.sha256(albedo).hexdigest(),
        })

    def write(self, reverse=False):
        for name, rows in self.sources.items():
            self.write_csv(self.root / name, list(reversed(rows)) if reverse else rows, ("id", "session", "Gender"))
        fields = list(self.qc[0])
        self.write_csv(self.qc_path, list(reversed(self.qc)) if reverse else self.qc, fields)

    @staticmethod
    def write_csv(path, rows, fields):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.fixture = ProtocolFixture(self.base)

    def tearDown(self):
        self.temp.cleanup()

    def baseline(self):
        for identity, gender in (("10", "0"), ("11", "1"), ("12", "0"), ("13", "1")):
            self.fixture.add(identity, "2020-01-01_10-00-00", gender=gender)
            self.fixture.add(identity, "2020-01-02_10-00-00", gender=gender)
        self.fixture.add("90", "2020-02-01_10-00-00", "gallery_split.csv")
        self.fixture.add("90", "2020-02-01_11-00-00", "probe_split.csv")
        self.fixture.add("90", "2020-02-02_10-00-00", "probe_split.csv")

    def run_protocol(self, validation_ids=2, seed=7, output_name="output"):
        self.fixture.write()
        output = self.base / output_name
        summary = build_protocol(self.fixture.root, self.fixture.qc_path, output, seed, validation_ids)
        return output, summary

    def test_identity_disjoint_labels_and_distinct_gallery_probe_sessions(self):
        self.baseline()
        output, summary = self.run_protocol()
        partition = {key: set(value) for key, value in summary["identity_partition"].items()}
        self.assertFalse(partition["train"] & partition["validation"])
        self.assertFalse(partition["train"] & partition["test"])
        self.assertFalse(partition["validation"] & partition["test"])
        self.assertEqual(partition["test"], {"90"})
        labels = {int(row["label"]) for row in read_rows(output / "train.csv")}
        self.assertEqual(labels, {0, 1})
        for prefix in ("validation", "test"):
            gallery = read_rows(output / f"{prefix}_gallery.csv")
            probes = read_rows(output / f"{prefix}_probe.csv")
            self.assertEqual({r["id"] for r in gallery}, {r["id"] for r in probes})
            self.assertFalse({(r["id"], r["session"]) for r in gallery} & {(r["id"], r["session"]) for r in probes})
            self.assertTrue(all(row["label"] == "-1" for row in gallery + probes))
        self.assertEqual(summary["counts"]["test_probe.csv"], {"identities": 1, "sessions": 2})
        self.assertEqual(summary["counts"]["test_probe_cross_day.csv"], {"identities": 1, "sessions": 1})

    def test_reproducible_manifests_and_hashes(self):
        self.baseline()
        first, summary = self.run_protocol()
        second, repeated = self.run_protocol(output_name="repeat")
        self.assertEqual(summary, repeated)
        for name in (*MANIFEST_NAMES, "excluded.csv", "summary.json"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
        self.fixture.write(reverse=True)
        third = self.base / "reordered"
        reordered = build_protocol(self.fixture.root, self.fixture.qc_path, third, 7, 2)
        self.assertEqual(summary["identity_partition"], reordered["identity_partition"])
        for name in MANIFEST_NAMES:
            self.assertEqual((first / name).read_bytes(), (third / name).read_bytes())
        self.assertNotEqual(summary["source_sha256"], reordered["source_sha256"])
        self.assertEqual(json.loads((first / "summary.json").read_text()), summary)

    def test_qc_drop_missing_test_role_and_outside_sessions_quarantined(self):
        self.baseline()
        self.fixture.add("91", "2020-02-01_10-00-00", "gallery_split.csv")
        self.fixture.add("91", "2020-02-02_10-00-00", "probe_split.csv", valid=False)
        self.fixture.add("14", "2020-01-01_10-00-00", valid=False)
        self.fixture.add("999", "2020-03-01_10-00-00")
        self.fixture.sources["train_split.csv"] = [r for r in self.fixture.sources["train_split.csv"] if r["id"] != "999"]
        output, summary = self.run_protocol()
        self.assertEqual(summary["held_out_test"]["excluded_ids"], [{"id": "91", "missing_roles_after_filter": ["probe"]}])
        self.assertEqual(summary["qc"]["outside_original_splits"], 1)
        for name in MANIFEST_NAMES:
            self.assertFalse({"14", "91", "999"} & {r["id"] for r in read_rows(output / name)})
        reasons = {row["reason"] for row in read_rows(output / "excluded.csv")}
        self.assertTrue({"qc_failed", "test_identity_missing_role", "outside_original_splits"} <= reasons)

    def test_exact_duplicate_gallery_probe_removed_using_actual_bytes(self):
        self.fixture.add("90", "2020-02-01_10-00-00", "gallery_split.csv", normal=b"same normal")
        self.fixture.add("90", "2020-02-01_11-00-00", "probe_split.csv", normal=b"same normal")
        self.fixture.add("90", "2020-02-02_10-00-00", "probe_split.csv")
        output, summary = self.run_protocol(validation_ids=0)
        probes = read_rows(output / "test_probe.csv")
        self.assertEqual([r["session"] for r in probes], ["2020-02-02_10-00-00"])
        self.assertEqual(summary["qc"]["exclusions_by_reason"]["exact_duplicate_source"], 1)
        self.assertTrue(summary["guards"]["no_exact_duplicate_bytes_across_primary_roles"])

    def test_cross_identity_actual_duplicates_all_rejected_even_without_qc_flag(self):
        self.fixture.add("10", "2020-01-01_10-00-00", normal=b"ambiguous")
        self.fixture.add("90", "2020-02-01_10-00-00", "gallery_split.csv", normal=b"ambiguous")
        self.fixture.add("90", "2020-02-02_10-00-00", "probe_split.csv")
        output, summary = self.run_protocol(validation_ids=0)
        self.assertEqual(summary["qc"]["exclusions_by_reason"]["actual_cross_id_exact_duplicate"], 2)
        self.assertEqual(summary["identity_partition"], {"train": [], "validation": [], "test": []})
        self.assertFalse(read_rows(output / "train.csv"))
        self.assertFalse(read_rows(output / "test_probe.csv"))

    def test_foreign_paths_and_stale_hashes_are_rejected(self):
        self.baseline()
        foreign = self.base / "foreign.npy"
        foreign.write_bytes(b"foreign")
        row = next(r for r in self.fixture.qc if r["id"] == "10")
        row["normal_path"] = "../foreign.npy"
        row["normal_sha256"] = hashlib.sha256(b"foreign").hexdigest()
        stale = next(r for r in self.fixture.qc if r["id"] == "11")
        (self.fixture.root / stale["albedo_path"]).write_bytes(b"modified after QC")
        output, summary = self.run_protocol(validation_ids=0)
        reasons = summary["qc"]["exclusions_by_reason"]
        self.assertEqual(reasons["invalid_asset_path"], 1)
        self.assertEqual(reasons["asset_hash_mismatch"], 1)
        rows = read_rows(output / "train.csv")
        self.assertFalse(any(r["normal_path"].startswith("..") for r in rows))

    def test_metadata_and_cross_id_qc_flags_are_respected(self):
        self.baseline()
        self.fixture.qc[0]["metadata_conflict"] = "True"
        self.fixture.qc[1]["cross_id_exact_duplicate"] = "True"
        self.fixture.qc[2]["metadata_valid"] = "False"
        _, summary = self.run_protocol(validation_ids=0)
        reasons = summary["qc"]["exclusions_by_reason"]
        self.assertEqual(reasons["metadata_conflict"], 1)
        self.assertEqual(reasons["qc_cross_id_exact_duplicate"], 1)
        self.assertEqual(reasons["metadata_invalid"], 1)

    def test_multi_day_priority_and_validation_shortfall_are_explicit(self):
        self.fixture.add("10", "2020-01-01_10-00-00")
        self.fixture.add("10", "2020-01-01_11-00-00")
        self.fixture.add("11", "2020-01-01_10-00-00")
        self.fixture.add("11", "2020-01-02_10-00-00")
        self.fixture.add("12", "2020-01-01_10-00-00")
        _, selected = self.run_protocol(validation_ids=1)
        self.assertEqual(selected["identity_partition"]["validation"], ["11"])
        _, short = self.run_protocol(validation_ids=5, output_name="short")
        self.assertEqual(short["validation_selection"]["selected_identities"], 2)
        self.assertEqual(short["validation_selection"]["shortfall"], 3)
        self.assertEqual(short["identity_partition"]["train"], ["12"])

    def test_original_identity_overlap_fails_before_writing(self):
        self.fixture.add("10", "2020-01-01_10-00-00")
        self.fixture.add("10", "2020-01-02_10-00-00", "gallery_split.csv")
        self.fixture.add("10", "2020-01-03_10-00-00", "probe_split.csv")
        self.fixture.write()
        with self.assertRaisesRegex(ValueError, "original train/test identity overlap"):
            build_protocol(self.fixture.root, self.fixture.qc_path, self.base / "bad")
        self.assertFalse((self.base / "bad").exists())


if __name__ == "__main__":
    unittest.main()
