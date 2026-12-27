"""Protocol v5 (reference split): checks on the generated manifests against protocol v2 and the reference rule."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from faceid.test100_protocol import minh_gallery_order as reference_gallery_order
from faceid.v5_protocol import ATTRIBUTE_COLUMNS, VALIDATION_ALIASES, evaluation_ids

ROOT = Path(__file__).resolve().parents[2]
V2, V5 = ROOT / "artifacts/experiments/protocol_v2", ROOT / "artifacts/experiments/protocol_v5"
ENCODED = ROOT / "datasets/Photometric_DB_Full/encoded_metadata.csv"


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class ReferenceRuleTest(unittest.TestCase):
    def test_session_count_rule(self):
        encoded = [{"id": i, "session": f"s{n}"} for i, count in (("a", 3), ("b", 4), ("c", 7), ("d", 8), ("e", 1))
                   for n in range(count)]
        self.assertEqual(evaluation_ids(encoded), ["b", "c"])


@unittest.skipUnless((V5 / "summary.json").is_file() and ENCODED.is_file(), "protocol v5 not generated")
class V5ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v2 = {n: rows(V2 / f"{n}.csv") for n in ("train", "validation_gallery", "validation_probe",
                                                       "test_gallery", "test_probe")}
        cls.v5 = {n: rows(V5 / f"{n}.csv") for n in ("train", "test_gallery", "test_probe", "test_probe_cross_day")}
        cls.summary = json.loads((V5 / "summary.json").read_text(encoding="utf-8"))
        cls.encoded = rows(ENCODED)

    def test_counts_match_reference(self):
        train, gallery, probe = self.v5["train"], self.v5["test_gallery"], self.v5["test_probe"]
        self.assertEqual(len({r["id"] for r in train}), 352)
        self.assertEqual(len(train), 2621)  # reference 2622: 2173/2007-12-05_09-41-38 has no normal map here
        self.assertEqual(self.summary["sessions_missing_here"], ["2173/2007-12-05_09-41-38"])
        self.assertEqual((len(gallery), len({r["id"] for r in gallery})), (68, 68))
        self.assertEqual(len(probe), 288)
        self.assertEqual(len(self.v5["test_probe_cross_day"]), 157)

    def test_test_is_v2_test_and_aliases_are_byte_copies(self):
        for name in ("test_gallery.csv", "test_probe.csv", "test_probe_cross_day.csv"):
            self.assertEqual((V5 / name).read_bytes(), (V2 / name).read_bytes())
        for alias, name in VALIDATION_ALIASES.items():
            self.assertEqual((V5 / alias).read_bytes(), (V5 / name).read_bytes())

    def test_reference_rule_reproduces_test(self):
        test_ids = sorted({r["id"] for r in self.v5["test_gallery"]})
        self.assertEqual(evaluation_ids(self.encoded), test_ids)
        order = {(r["id"], r["session"]): (float(r["Pose"]), float(r["Emotion"]), n) for n, r in enumerate(self.encoded)}
        sessions = self.v5["test_gallery"] + self.v5["test_probe"]
        for identity in test_ids:
            mine = [r for r in sessions if r["id"] == identity]
            gallery = reference_gallery_order(mine, order)[0]
            self.assertIn((gallery["id"], gallery["session"]),
                          {(r["id"], r["session"]) for r in self.v5["test_gallery"]})

    def test_train_is_v2_train_plus_validation_with_fresh_labels(self):
        key = lambda r: (r["id"], r["session"], r["normal_sha256"], r["albedo_sha256"])
        v2 = sorted(key(r) for n in ("train", "validation_gallery", "validation_probe") for r in self.v2[n])
        self.assertEqual(sorted(key(r) for r in self.v5["train"]), v2)
        ids = sorted({r["id"] for r in self.v5["train"]})
        self.assertEqual({r["id"]: int(r["label"]) for r in self.v5["train"]}, {i: n for n, i in enumerate(ids)})
        self.assertFalse(set(ids) & {r["id"] for r in self.v5["test_gallery"]})
        # Every identity outside 4..7 reference sessions is training, every one inside is test.
        counts = Counter(r["id"] for r in self.encoded)
        self.assertTrue(all(not 4 <= counts[i] <= 7 for i in ids))

    def test_attribute_labels_are_reference_encoding(self):
        labels = {(r["id"], r["session"]): r for r in rows(V5 / "attribute_labels.csv")}
        encoded = {(r["id"], r["session"]): r for r in self.encoded}
        used = [(r["id"], r["session"]) for n in ("train", "test_gallery", "test_probe") for r in self.v5[n]]
        self.assertEqual(sorted(labels), sorted(used))
        for k in used:
            self.assertEqual([labels[k][a] for a in ATTRIBUTE_COLUMNS], [encoded[k][a] for a in ATTRIBUTE_COLUMNS])

    def test_manifest_hashes(self):
        import hashlib
        for name, expected in self.summary["manifest_sha256"].items():
            self.assertEqual(hashlib.sha256((V5 / name).read_bytes()).hexdigest(), expected, name)


if __name__ == "__main__":
    unittest.main()
