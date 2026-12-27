"""FRC: FR backbone inside the C1 pipeline (no ONNX file needed for these checks)."""
import json
import unittest
from pathlib import Path

from faceid.data import LANDMARK_VARIANTS, PREPROCESS_VARIANTS, dataset_options
from faceid.models import FR_MODELS, _make_backbone

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "training/configs/contrastive"


class FRContrastiveTests(unittest.TestCase):
    def test_variant_registered_and_reads_landmarks(self):
        self.assertIn("arcface112_v1", PREPROCESS_VARIANTS)
        self.assertIn("arcface112_v1", LANDMARK_VARIANTS)
        with self.assertRaisesRegex(ValueError, "landmarks_csv"):
            dataset_options({"preprocess_variant": "arcface112_v1"}, axes={"horizontal_channel": 1})

    def test_fr_backbone_needs_onnx_path(self):
        self.assertIn("fr_w600k_r50", FR_MODELS)
        with self.assertRaisesRegex(ValueError, "fr_onnx_path"):
            _make_backbone("fr_w600k_r50", True, "albedo", None)

    def test_frc_config_differs_from_c1_only_where_intended(self):
        c1 = json.loads((CONFIGS / "C1_small_contrastive_align.json").read_text(encoding="utf-8"))
        frc = json.loads((CONFIGS / "FRC_fr_r50_dualbranch_contrastive_arcface112.json").read_text(encoding="utf-8"))
        changed = {key for key in c1.keys() | frc.keys() if c1.get(key) != frc.get(key)}
        self.assertEqual(changed, {"model", "image_size", "preprocess_variant", "fr_onnx_path", "augmentation",
                                   "experiment_id", "output_dir"})
        self.assertEqual({k for k in c1["augmentation"] if c1["augmentation"][k] != frc["augmentation"][k]}, {"translate_px"})
        self.assertEqual(frc["augmentation"]["translate_px"] * 2, c1["augmentation"]["translate_px"])
        self.assertEqual(frc["contrastive"], c1["contrastive"])
        self.assertEqual(frc["image_size"], 112)


if __name__ == "__main__":
    unittest.main()
