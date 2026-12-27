"""Protocol v4 (100 test IDs): checked independently of the builder on the real locked v2 manifests."""
import csv
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from faceid.balanced_protocol import digest
from faceid.test100_protocol import build_test100_protocol

PROJECT = Path(__file__).resolve().parents[2]
V2 = PROJECT / "artifacts/experiments/protocol_v2"
META = PROJECT / "datasets/Photometric_DB_Full"


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def keys(items):
    return {(r["id"], r["session"]) for r in items}


@unittest.skipUnless((V2 / "summary.json").exists() and (META / "encoded_metadata.csv").exists(), "locked data absent")
class Test100Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "v4"
        cls.summary = build_test100_protocol(V2, META / "cleaned_metadata.csv", META / "encoded_metadata.csv",
                                             cls.out, proposals=1500)
        cls.v4 = {n: rows(cls.out / n) for n in ("train.csv", "test_gallery.csv", "test_probe.csv",
                                                   "test_probe_cross_day.csv", "train_multisession.csv")}
        cls.v2 = {n: rows(V2 / n) for n in ("train.csv", "test_gallery.csv", "test_probe.csv", "test_probe_cross_day.csv")}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts(self):
        ids = lambda items: {r["id"] for r in items}
        self.assertEqual(len(ids(self.v4["test_gallery.csv"])), 100)
        self.assertEqual(len(self.v4["test_gallery.csv"]), 100)
        self.assertEqual(ids(self.v4["test_gallery.csv"]), ids(self.v4["test_probe.csv"]))

    def test_validation_bytes_unchanged(self):
        for name in ("validation_gallery.csv", "validation_probe.csv", "validation_probe_cross_day.csv"):
            self.assertEqual(digest(self.out / name), digest(V2 / name))

    def test_original_test_kept(self):
        old = {r["id"] for r in self.v2["test_gallery.csv"]}
        for name in ("test_gallery.csv", "test_probe.csv", "test_probe_cross_day.csv"):
            self.assertEqual(keys(r for r in self.v4[name] if r["id"] in old), keys(self.v2[name]))

    def test_sessions_partitioned_once(self):
        v2_all = keys(self.v2["train.csv"]) | keys(self.v2["test_gallery.csv"]) | keys(self.v2["test_probe.csv"])
        v4_parts = [keys(self.v4[n]) for n in ("train.csv", "test_gallery.csv", "test_probe.csv")]
        self.assertEqual(set().union(*v4_parts), v2_all)
        self.assertEqual(sum(map(len, v4_parts)), len(v2_all))
        train_ids = {r["id"] for r in self.v4["train.csv"]}
        self.assertFalse(train_ids & {r["id"] for r in self.v4["test_gallery.csv"]})

    def test_new_ids_follow_rule(self):
        old = {r["id"] for r in self.v2["test_gallery.csv"]}
        sessions = defaultdict(list)
        for r in self.v2["train.csv"]:
            sessions[r["id"]].append(r)
        encoded = {(r["id"], r["session"]): (float(r["Pose"]), float(r["Emotion"]), n)
                   for n, r in enumerate(rows(META / "encoded_metadata.csv"))}
        cross = keys(self.v4["test_probe_cross_day.csv"])
        new = [g for g in self.v4["test_gallery.csv"] if g["id"] not in old]
        self.assertEqual(len(new), 32)
        for gallery in new:
            items = sessions[gallery["id"]]
            self.assertTrue(2 <= len(items) <= 7)
            self.assertGreaterEqual(len({r["capture_date"] for r in items}), 2)
            expected = min(items, key=lambda r: encoded[(r["id"], r["session"])])
            self.assertEqual(gallery["session"], expected["session"])
            self.assertTrue(any((r["id"], r["session"]) in cross for r in items))

    def test_train_labels_contiguous(self):
        for name in ("train.csv", "train_multisession.csv"):
            label = {}
            for r in self.v4[name]:
                self.assertEqual(label.setdefault(r["id"], r["label"]), r["label"])
            self.assertEqual(sorted(int(v) for v in label.values()), list(range(len(label))))


if __name__ == "__main__":
    unittest.main()
