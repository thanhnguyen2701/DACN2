"""C1V4 (protocol v4: validation 100 IDs, no test) must be C1 with only the manifests, run id and output directory changed;
C1V4B must be C1V4 with only the seed (R2B's) changed."""
import json
import unittest
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs/contrastive"
MANIFESTS = ("train", "validation_gallery", "validation_probe", "test_gallery", "test_probe")


class C1V4ConfigTest(unittest.TestCase):
    def test_only_protocol_differs_from_c1(self):
        c1 = json.loads((CONFIGS / "C1_small_contrastive_align.json").read_text(encoding="utf-8"))
        v4 = json.loads((CONFIGS / "C1V4_small_contrastive_align_protocol_v4.json").read_text(encoding="utf-8"))
        changed = {key for key in c1.keys() | v4.keys() if c1.get(key) != v4.get(key)}
        allowed = {f"{split}_manifest" for split in MANIFESTS} | {"experiment_id", "output_dir", "train_group"}
        self.assertEqual(changed - allowed, set())
        for split in MANIFESTS[:3]:
            self.assertTrue(v4[f"{split}_manifest"].endswith(f"protocol_v4_val100/{split}.csv"))
        self.assertIsNone(v4["test_gallery_manifest"])
        self.assertIsNone(v4["test_probe_manifest"])
        self.assertFalse(v4["monitor_test"])
        self.assertEqual(v4["experiment_id"], "C1V4")

    def test_catalog_entry_matches_file(self):
        import hashlib
        catalog = json.loads((CONFIGS / "catalog.json").read_text(encoding="utf-8"))
        entry = next(e for e in catalog["experiments"] if e["experiment_id"] == "C1V4")
        payload = (CONFIGS / entry["config"]).read_bytes()
        self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["config_sha256"])
        self.assertEqual(entry["comparison_id"], "C1")

    def test_seed_b_differs_from_c1v4_only_by_seed(self):
        import hashlib
        v4 = json.loads((CONFIGS / "C1V4_small_contrastive_align_protocol_v4.json").read_text(encoding="utf-8"))
        name = "C1V4B_small_contrastive_align_protocol_v4_seedB.json"
        seed_b = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
        r2b = json.loads((CONFIGS / "C1V4R2B_small_contrastive_align_protocol_v4_capture_shift_cross_period_seedB.json")
                         .read_text(encoding="utf-8"))
        changed = {key for key in v4.keys() | seed_b.keys() if v4.get(key) != seed_b.get(key)}
        self.assertEqual(changed, {"seed", "experiment_id", "output_dir"})
        self.assertEqual(seed_b["seed"], r2b["seed"])  # paired with C1V4R2B
        self.assertEqual(seed_b["experiment_id"], "C1V4B")
        catalog = json.loads((CONFIGS / "catalog.json").read_text(encoding="utf-8"))
        entry = next(e for e in catalog["experiments"] if e["experiment_id"] == "C1V4B")
        self.assertEqual(entry["config"], name)
        self.assertEqual(hashlib.sha256((CONFIGS / name).read_bytes()).hexdigest(), entry["config_sha256"])
        self.assertEqual(entry["comparison_id"], "C1V4")

    def test_digiface_runs_differ_from_their_baselines_only_by_init(self):
        import hashlib
        catalog = json.loads((CONFIGS / "catalog.json").read_text(encoding="utf-8"))
        entries = {e["experiment_id"]: e for e in catalog["experiments"]}
        c1p2d = json.loads((CONFIGS / entries["C1P2D"]["config"]).read_text(encoding="utf-8"))
        for run, base in (("C1V4P2D", "C1V4"), ("C1V4R2P2D", "C1V4R2")):
            payload = (CONFIGS / entries[run]["config"]).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), entries[run]["config_sha256"])
            self.assertEqual(entries[run]["comparison_id"], base)
            new = json.loads(payload)
            old = json.loads((CONFIGS / entries[base]["config"]).read_text(encoding="utf-8"))
            changed = {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
            self.assertEqual(changed, {"backbone_init_path", "backbone_init_branches", "experiment_id", "output_dir"})
            # the same notebook-25 export and branches as C1P2D on protocol v2
            self.assertEqual(new["backbone_init_path"], c1p2d["backbone_init_path"])
            self.assertEqual(new["backbone_init_branches"], ["normal", "albedo"])
            self.assertEqual(new["seed"], 20261022)


if __name__ == "__main__":
    unittest.main()
