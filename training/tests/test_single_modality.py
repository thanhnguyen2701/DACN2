import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from faceid.data import FaceDataset, load_input
from faceid.models import FaceEncoder

AXES = {"horizontal_channel": 2, "horizontal_sign": 1, "vertical_channel": 1, "vertical_sign": 1, "depth_channel": 0}
AUGMENT = {"enabled": True}


def write_sample(folder: Path, name: str, seed: int):
    rng = np.random.default_rng(seed)
    h, w = 40, 36
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
    z = np.sqrt(np.clip(1.2 - x ** 2 - y ** 2, 0.05, None))
    vectors = np.stack([z, -y, x], -1)  # stored order (depth, up, right) as measured on Photoface
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    normal = ((vectors + 1) / 2).astype(np.float32)
    albedo = np.repeat(rng.uniform(0.1, 1.3, (h, w, 1)), 3, axis=-1).astype(np.float32)
    np.save(folder / f"{name}_n.npy", normal)
    np.save(folder / f"{name}_a.npy", albedo)
    return {"id": name, "session": "2008-01-01_00-00-00", "normal_path": f"{name}_n.npy",
            "albedo_path": f"{name}_a.npy", "label": seed, "capture_date": "2008-01-01"}


class SingleModalityTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        rows = [write_sample(self.folder, f"p{i}", i) for i in range(3)]
        self.manifest = self.folder / "m.csv"
        with self.manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def dataset(self, modality, augmentation=None):
        return FaceDataset(self.manifest, self.folder, 32, modality, axes=AXES, augmentation=augmentation)

    def test_slicing_equals_direct_loading_without_augmentation(self):
        fused = self.dataset("normal_albedo")[0][0]
        albedo, normal = self.dataset("albedo")[0][0], self.dataset("normal")[0][0]
        self.assertEqual(albedo.shape[0], 3)
        self.assertTrue(torch.equal(albedo, fused[3:]))
        self.assertTrue(torch.equal(normal, fused[:3]))
        direct = load_input(self.folder / "p0_n.npy", self.folder / "p0_a.npy", 32, "albedo")
        self.assertTrue(torch.equal(albedo, direct))
        direct = load_input(self.folder / "p0_n.npy", None, 32, "normal")
        self.assertTrue(torch.equal(normal, direct))

    def test_augmented_branches_are_slices_of_the_fused_augmentation(self):
        key = (1, 1234567)
        fused = self.dataset("normal_albedo", AUGMENT)[key][0]
        self.assertTrue(torch.equal(self.dataset("albedo", AUGMENT)[key][0], fused[3:]))
        self.assertTrue(torch.equal(self.dataset("normal", AUGMENT)[key][0], fused[:3]))

    def test_single_branch_model_accepts_three_channels(self):
        model = FaceEncoder("tiny_conv", "albedo", 16, 3, False, loss_type="contrastive")
        out = model.embed(self.dataset("albedo")[0][0][None])
        self.assertEqual(tuple(out.shape), (1, 16))

    def test_albedo_flip_tta_mirrors_without_sign_change(self):
        from faceid.embedding_bank import _embed_dataset
        model = FaceEncoder("tiny_conv", "albedo", 16, 3, False, loss_type="contrastive").eval()
        dataset = self.dataset("albedo")
        plain, flipped, _ = _embed_dataset(model, dataset, "cpu", 2, AXES)
        x = dataset[0][0][None]
        with torch.inference_mode():
            expected = torch.nn.functional.normalize(model.embed(x.flip(-1)), dim=1).numpy()[0]
        self.assertTrue(np.allclose(flipped[0], expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
