"""Eye/mouth occlusion augmentation and per-image albedo brightness normalization."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from faceid.augment import AUGMENTATION_DEFAULTS, augment_sample, resolve_augmentation
from faceid.data import (ALBEDO_FACE_MEDIAN_TARGET, apply_albedo_normalization, normalize_albedo_brightness)
from faceid.pipeline import preprocess_for_checkpoint
from faceid.train import load_config

TRAINING = Path(__file__).resolve().parents[1]
AXES = {"horizontal_channel": 2, "horizontal_sign": 1, "vertical_channel": 1, "vertical_sign": 1, "depth_channel": 0}


def face(size=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    normals = torch.randn(3, size, size, generator=g)
    normals = normals / normals.norm(dim=0, keepdim=True)
    albedo = (0.2 + 0.6 * torch.rand(1, size, size, generator=g)).repeat(3, 1, 1)
    return torch.cat([normals, albedo])


def only(**keys):
    """Augmentation with every other transform disabled."""
    return resolve_augmentation({"enabled": True, "crop_scale": [1.0, 1.0], "translate_px": 0.0, "hflip_p": 0.0,
                                 "rotate_degrees": 0.0, "albedo_gain": [1.0, 1.0], "albedo_gamma": [1.0, 1.0],
                                 "albedo_noise_std": 0.0, "erase_p": 0.0, **keys})


class OcclusionTests(unittest.TestCase):
    def test_disabled_occlusion_draws_exactly_the_legacy_stream(self):
        params = resolve_augmentation({"enabled": True})
        self.assertEqual((params["eye_occlusion_p"], params["mouth_occlusion_p"]), (0.0, 0.0))
        x, used = face(), torch.Generator().manual_seed(7)
        augment_sample(x, used, params, AXES)
        expected = torch.Generator().manual_seed(7)
        torch.rand(15, generator=expected, dtype=torch.float64)
        torch.randn((1, 64, 64), generator=expected)
        self.assertTrue(torch.equal(used.get_state(), expected.get_state()))

    def test_eye_occluder_covers_eyes_and_spares_mouth(self):
        x = face()
        for seed in range(12):
            y = augment_sample(x, torch.Generator().manual_seed(seed), only(eye_occlusion_p=1.0), AXES)
            self.assertTrue((y[:, 25:27, 21:24] == 0).all(), seed)   # image-left eye ~ (0.35W, 0.40H)
            self.assertTrue((y[:, 25:27, 41:43] == 0).all(), seed)   # image-right eye ~ (0.65W, 0.40H)
            self.assertTrue(torch.equal(y[:, 44:50, 26:38], x[:, 44:50, 26:38]), seed)

    def test_mouth_occluder_covers_mouth_and_spares_eyes(self):
        x = face()
        for seed in range(12):
            y = augment_sample(x, torch.Generator().manual_seed(seed), only(mouth_occlusion_p=1.0), AXES)
            self.assertTrue((y[:, 46:48, 28:36] == 0).all(), seed)   # mouth ~ (0.506W, 0.73H)
            self.assertTrue(torch.equal(y[:, 20:30, :], x[:, 20:30, :]), seed)

    def test_occlusion_requires_landmark_alignment(self):
        base = json.loads((TRAINING / "configs/contrastive/C1_small_contrastive_align.json").read_text(encoding="utf-8"))
        for key in ("train_manifest", "validation_gallery_manifest", "validation_probe_manifest",
                    "test_gallery_manifest", "test_probe_manifest", "data_root", "normal_axes_path", "landmarks_csv"):
            base[key] = str((TRAINING / "configs/contrastive" / base[key]).resolve())
        base["augmentation"] = {**base["augmentation"], "eye_occlusion_p": 0.3}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "c.json"
            path.write_text(json.dumps({**base, "preprocess_variant": "resize_pad_v1", "landmarks_csv": None}))
            with self.assertRaisesRegex(ValueError, "landmark_align_v1"):
                load_config(path)
            path.write_text(json.dumps({**base, "albedo_normalization": "gamma"}))
            with self.assertRaisesRegex(ValueError, "albedo_normalization"):
                load_config(path)
            path.write_text(json.dumps({**base, "albedo_normalization": "face_median"}))
            self.assertEqual(load_config(path)["albedo_normalization"], "face_median")
        self.assertIn("eye_occlusion_p", AUGMENTATION_DEFAULTS)


class AlbedoNormalizationTests(unittest.TestCase):
    def test_face_box_median_hits_target_and_is_scale_invariant(self):
        x = face(seed=3)
        one = normalize_albedo_brightness(x[3:])
        box = one[0, int(0.30 * 64):int(0.85 * 64), int(0.25 * 64):int(0.75 * 64)]
        self.assertAlmostEqual(float(box.median()), ALBEDO_FACE_MEDIAN_TARGET, places=5)
        self.assertTrue(torch.allclose(normalize_albedo_brightness(x[3:] * 2.7), one, atol=1e-6))

    def test_normals_untouched_and_masked_pixels_stay_zero(self):
        x = face(seed=4)
        x[:, :, :5] = 0
        y = apply_albedo_normalization(x, "normal_albedo", "face_median")
        self.assertTrue(torch.equal(y[:3], x[:3]))
        self.assertTrue((y[:, :, :5] == 0).all())
        self.assertTrue(torch.equal(apply_albedo_normalization(x, "normal_albedo", None), x))
        self.assertTrue(torch.equal(apply_albedo_normalization(x[:3], "normal", "face_median"), x[:3]))
        self.assertTrue(torch.allclose(apply_albedo_normalization(x[3:], "albedo", "face_median"), y[3:]))

    def test_inference_pipeline_applies_the_checkpoint_normalization(self):
        rng = np.random.default_rng(5)
        normal = rng.normal(size=(40, 40, 3)).astype(np.float32)
        normal = (normal / np.linalg.norm(normal, axis=-1, keepdims=True) + 1) / 2
        albedo = np.repeat(rng.uniform(0.1, 0.3, size=(40, 40, 1)).astype(np.float32), 3, axis=-1)
        config = {"image_size": 32, "modality": "normal_albedo"}
        plain, _ = preprocess_for_checkpoint(normal, albedo, config)
        normed, _ = preprocess_for_checkpoint(normal, albedo, {**config, "albedo_normalization": "face_median"})
        self.assertTrue(torch.equal(plain[:3], normed[:3]))
        self.assertTrue(torch.allclose(normed[3:], normalize_albedo_brightness(plain[3:])))


if __name__ == "__main__":
    unittest.main()
