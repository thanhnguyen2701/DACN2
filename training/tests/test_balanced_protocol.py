"""Group balance, immutable test, provenance and rare-category feasibility."""
import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from faceid.balanced_protocol import (
    ATTRIBUTES, MANIFESTS, PRIMARY, build_balanced_protocol, digest, read_rows,
)

PROJECT = Path(__file__).resolve().parents[2]
FIELDS = ("id", "session", "normal_path", "albedo_path", "label", "capture_date",
          "source_split", "normal_sha256", "albedo_sha256")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fixture(base):
    source = base / "v1"
    source.mkdir()
    metadata = base / "cleaned_metadata.csv"
    manifests = {name: [] for name in MANIFESTS}
    meta_rows = []
    partition = {"train": [], "validation": ["00"], "test": ["90", "91"]}
    for index in list(range(40)) + [90, 91]:
        identity = f"{index:02}"
        test = index >= 90
        split = "test" if test else "validation" if index == 0 else "train"
        if split == "train":
            partition[split].append(identity)
        for session_index in range(1 if index == 3 else 2):
            # Beard has only one eligible non-test ID and a singleton reserve.
            day = 1 if index in {2, 3} else session_index + 1
            session = f"2020-01-{day:02}_10-0{session_index}-00"
            name = "train.csv" if split == "train" else f"{split}_{'gallery' if session_index == 0 else 'probe'}.csv"
            row = {"id": identity, "session": session,
                   "normal_path": f"{identity}/{session}/normal.npy",
                   "albedo_path": f"{identity}/{session}/albedo.npy",
                   "normal_sha256": hashlib.sha256(f"normal {identity} {session}".encode()).hexdigest(),
                   "albedo_sha256": hashlib.sha256(f"albedo {identity} {session}".encode()).hexdigest(),
                   "label": str(index) if split == "train" else "-1", "capture_date": session[:10],
                   "source_split": "train_split.csv" if not test else "gallery_split.csv" if session_index == 0 else "probe_split.csv"}
            manifests[name].append(row)
            meta_rows.append({"id": identity, "session": session,
                              "Gender": "male" if index % 2 == 0 else "female",
                              "Spectacles": "yes" if index % 3 == 0 else "no",
                              "Facial_Hair": "beard" if index in {2, 3, 90} else "none",
                              "Pose": str(session_index + 1),
                              "Quality": "dark" if index % 11 == 0 else "ok",
                              "Occlusion": "-hand-other" if index == 7 else "",
                              "Emotion": "positive" if index % 3 == 0 else "blankstare"})
    for prefix in ("validation", "test"):
        manifests[f"{prefix}_probe_cross_day.csv"] = manifests[f"{prefix}_probe.csv"][:]
    for name, rows in manifests.items():
        write_csv(source / name, rows, FIELDS)
    write_csv(metadata, meta_rows, ("id", "session", *ATTRIBUTES))
    summary = {"protocol_sha256": "fixture-protocol", "identity_partition": partition,
               "manifest_sha256": {name: digest(source / name) for name in MANIFESTS},
               "metadata_sha256": {"cleaned_metadata.csv": digest(metadata)}}
    (source / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return source, metadata


class BalancedProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.source, self.metadata = fixture(self.base)

    def tearDown(self):
        self.temp.cleanup()

    def build(self, name="v2"):
        output = self.base / name
        summary = build_balanced_protocol(self.source, self.metadata, output, validation_ids=8,
                                          min_multi_day=6, restarts=2, proposals=600,
                                          max_identity_fraction=0.3)
        return output, summary

    def test_deterministic_whole_id_partition_and_fixed_test(self):
        original_hashes = {path.name: digest(path) for path in self.source.iterdir()}
        first, summary = self.build()
        second, repeated = self.build("repeat")
        self.assertEqual(summary, repeated)
        self.assertEqual({path.name: path.read_bytes() for path in first.iterdir()},
                         {path.name: path.read_bytes() for path in second.iterdir()})
        self.assertEqual(original_hashes, {path.name: digest(path) for path in self.source.iterdir()})
        for name in MANIFESTS:
            if name.startswith("test"):
                self.assertEqual((first / name).read_bytes(), (self.source / name).read_bytes())
        partitions = [set(summary["identity_partition"][split]) for split in ("train", "validation", "test")]
        self.assertFalse(partitions[0] & partitions[1] or partitions[0] & partitions[2] or partitions[1] & partitions[2])
        before = Counter((r["id"], r["session"]) for name in PRIMARY for r in read_rows(self.source / name)[0])
        after = Counter((r["id"], r["session"]) for name in PRIMARY for r in read_rows(first / name)[0])
        self.assertEqual(before, after)
        self.assertTrue(all(count == 1 for count in after.values()))
        for split in ("validation", "test"):
            gallery = read_rows(first / f"{split}_gallery.csv")[0]
            probe = read_rows(first / f"{split}_probe.csv")[0]
            self.assertEqual({r["id"] for r in gallery}, {r["id"] for r in probe})
            self.assertFalse({(r["id"], r["session"]) for r in gallery} & {(r["id"], r["session"]) for r in probe})

    def test_feasible_rare_marginal_and_impossible_joint_reported(self):
        output, summary = self.build()
        self.assertIn("02", summary["identity_partition"]["validation"])
        self.assertIn("03", summary["identity_partition"]["train"])
        self.assertGreaterEqual(summary["validation_selection"]["selected_multi_day_identities"], 6)
        feasibility = json.loads((output / "coverage_feasibility.json").read_text())
        beard = next(r for r in feasibility if r["attributes"] == ["Facial_Hair"] and r["values"] == ["beard"])
        self.assertTrue(beard["necessary_conditions_for_three_way_coverage"])
        impossible = next(r for r in feasibility if r["attributes"] == ["Occlusion"] and r["values"] == ["-hand-other"])
        self.assertFalse(impossible["necessary_conditions_for_three_way_coverage"])
        self.assertIn("fewer_than_three_distinct_identities", impossible["limitations"])
        self.assertIn("absent_from_fixed_test", impossible["limitations"])
        self.assertIn({"attribute": "Facial_Hair", "value": "beard",
                       "reason": "absent after whole-ID validation assignment and >=2-session training filter"},
                      summary["multisession_attribute_limitations"])

    def test_reject_changed_metadata_or_manifest_without_writing(self):
        self.metadata.write_text(self.metadata.read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            self.build()
        self.assertFalse((self.base / "v2").exists())

    def test_reject_manifest_hash_and_existing_or_v1_output(self):
        (self.source / "train.csv").write_bytes((self.source / "train.csv").read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "manifest SHA256 mismatch"):
            self.build()
        self.assertFalse((self.base / "v2").exists())
        with self.assertRaisesRegex(ValueError, "separate"):
            build_balanced_protocol(self.source, self.metadata, self.source)
        output = self.base / "occupied"
        output.mkdir()
        (output / "keep.txt").write_text("keep")
        with self.assertRaises(FileExistsError):
            build_balanced_protocol(self.source, self.metadata, output)


class RealBalancedArtifactTests(unittest.TestCase):
    """Audit the committed metadata-only artifact without redoing a long search."""
    @classmethod
    def setUpClass(cls):
        cls.output = PROJECT / "artifacts/experiments/protocol_v2"
        if not (cls.output / "summary.json").is_file():
            raise unittest.SkipTest("prepared real v2 artifact unavailable")
        cls.source = PROJECT / "artifacts/week1/protocol"
        cls.summary = json.loads((cls.output / "summary.json").read_text(encoding="utf-8"))

    def test_full_partition_fixed_test_and_declared_hashes(self):
        before = Counter((r["id"], r["session"]) for name in PRIMARY for r in read_rows(self.source / name)[0])
        after = Counter((r["id"], r["session"]) for name in PRIMARY for r in read_rows(self.output / name)[0])
        self.assertEqual(sum(after.values()), 2977)
        self.assertEqual(before, after)
        partition = self.summary["identity_partition"]
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            self.assertFalse(set(partition[left]) & set(partition[right]))
        for name in MANIFESTS:
            self.assertEqual(digest(self.output / name), self.summary["manifest_sha256"][name])
            if name.startswith("test"):
                self.assertEqual((self.output / name).read_bytes(), (self.source / name).read_bytes())
        train = read_rows(self.output / "train.csv")[0]
        self.assertEqual({int(r["label"]) for r in train}, set(range(len(partition["train"]))))
        multi = read_rows(self.output / "train_multisession.csv")[0]
        self.assertTrue(set((r["id"], r["session"]) for r in multi) <= set((r["id"], r["session"]) for r in train))
        self.assertTrue(all(count >= 2 for count in Counter(r["id"] for r in multi).values()))
        asset_index = self.summary["data_required_paths_manifest"]
        self.assertEqual(digest(self.output / asset_index["path"]), asset_index["sha256"])
        assets = read_rows(self.output / asset_index["path"])[0]
        self.assertEqual(len(assets), 5954)
        self.assertEqual(len({r["path"] for r in assets}), 5954)
        inherited_assets = {(r[f"{m}_path"], r[f"{m}_sha256"])
                            for name in PRIMARY for r in read_rows(self.source / name)[0]
                            for m in ("normal", "albedo")}
        self.assertEqual({(r["path"], r["sha256"]) for r in assets}, inherited_assets)

    def test_before_after_balance_and_actual_probe_cap(self):
        before, after = self.summary["metadata_distance"]["before"], self.summary["metadata_distance"]["after"]
        # Cross-day recognition is the declared v2 design target. Some pooled
        # marginals trade off against matching that cohort; do not claim every
        # all-session attribute improves simultaneously.
        cross = self.summary["cross_day_metadata_distance"]
        self.assertTrue(all(cross["after"][a] < cross["before"][a] for a in ATTRIBUTES))
        self.assertLess(after["Facial_Hair"], 0.04)
        self.assertLess(after["Quality"], before["Quality"])
        distribution = json.loads((self.output / "metadata_distribution_before_after.json").read_text(encoding="utf-8"))
        val = distribution["after"]["validation"]
        self.assertGreaterEqual(val["Quality"]["dark"]["identities"], 1)
        self.assertIn("2178", self.summary["identity_partition"]["validation"])
        self.assertIn("2125", self.summary["identity_partition"]["train"])
        probes = read_rows(self.output / "validation_probe.csv")[0]
        self.assertLessEqual(max(Counter(r["id"] for r in probes).values()) / len(probes), 0.1)
        cross_probes = read_rows(self.output / "validation_probe_cross_day.csv")[0]
        self.assertLessEqual(max(Counter(r["id"] for r in cross_probes).values()) / len(cross_probes), 0.1)
        self.assertGreaterEqual(self.summary["validation_selection"]["selected_multi_day_identities"], 27)


if __name__ == "__main__":
    unittest.main()
