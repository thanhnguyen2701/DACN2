"""DigiFace-1M pretraining (faceid.digiface) and backbone_init in the C1 pipeline."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from faceid import digiface
from faceid.data import ALBEDO_FACE_BOX, ALBEDO_FACE_MEDIAN_TARGET, ALIGN_EYE_X, ALIGN_EYE_Y
from faceid.models import FaceEncoder, load_backbone_init
from faceid.train import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "training/configs/contrastive"


def eye_image(background=0.2):
    image = np.full((112, 112), background, np.float32)
    yy, xx = np.mgrid[0:112, 0:112]
    for x, y in digiface.ARCFACE_EYES_112:
        image += 0.7 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
    return torch.from_numpy(np.clip(image * 255, 0, 255).astype(np.uint8))[None]


class GeometryTests(unittest.TestCase):
    def test_arcface_eyes_land_on_c1_eye_template(self):
        out = digiface.make_batch(eye_image(), 224, train=False)[0, 0].numpy()
        for half, target_x in zip((slice(0, 112), slice(112, 224)), ALIGN_EYE_X):
            region = out[:, half]
            y, x = np.unravel_index(region.argmax(), region.shape)
            x += half.start
            self.assertLess(abs((x + 0.5) - target_x * 224), 1.5)
            self.assertLess(abs((y + 0.5) - ALIGN_EYE_Y * 224), 1.5)

    def test_eval_batch_gray_three_channels_median_and_zero_outside_source(self):
        image = torch.randint(20, 235, (2, 112, 112), dtype=torch.uint8)
        out = digiface.make_batch(image, 224, train=False)
        self.assertEqual(tuple(out.shape), (2, 3, 224, 224))
        self.assertTrue(torch.equal(out[:, 0], out[:, 2]))
        y0, y1, x0, x1 = ALBEDO_FACE_BOX
        box = out[:, 0, int(y0 * 224):int(y1 * 224), int(x0 * 224):int(x1 * 224)].flatten(1)
        for row in box:
            self.assertAlmostEqual(float(row[row > 0].median()), ALBEDO_FACE_MEDIAN_TARGET, places=3)
        self.assertEqual(float(out[:, :, 212:].abs().sum()), 0.0)  # below the 112 crop: no source pixels

    def test_train_batch_is_reproducible_and_valid(self):
        image = torch.randint(0, 256, (6, 112, 112), dtype=torch.uint8)
        aug = {**digiface.DEFAULT_AUGMENTATION, "blur_p": 0.5, "downscale_p": 0.5, "erase_p": 0.5}
        runs = []
        for _ in range(2):
            torch.manual_seed(0)
            runs.append(digiface.make_batch(image, 64, train=True, generator=torch.Generator().manual_seed(3), aug=aug))
        self.assertTrue(torch.equal(*runs))
        self.assertTrue(torch.isfinite(runs[0]).all() and (runs[0] >= 0).all())
        self.assertFalse(torch.equal(runs[0], digiface.make_batch(image, 64, train=False)))

    def test_blur_keeps_flat_region_and_zero_outside(self):
        x = torch.zeros(1, 1, 32, 32)
        x[..., 8:24, 8:24] = 0.5
        y = digiface.gaussian_blur(x, torch.tensor([2.0]))
        self.assertTrue(torch.allclose(y[..., 8:24, 8:24], x[..., 8:24, 8:24], atol=1e-5))
        self.assertEqual(float(y[..., :8, :].abs().sum()), 0.0)

    def test_gray_decoding_is_bt601_luma_in_threads(self):
        rgb = np.random.default_rng(1).integers(0, 256, (112, 112, 3), dtype=np.uint8)
        expected = np.clip(np.rint(rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)), 0, 255)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for k in range(16):
                paths.append(Path(tmp) / f"{k}.png")
                cv2.imwrite(str(paths[-1]), np.dstack([rgb[..., ::-1], np.full((112, 112), 255, np.uint8)]))  # BGRA
            out = digiface.load_images(paths, threads=8).numpy()
        self.assertLessEqual(int(np.abs(out.astype(int) - expected.astype(int)).max()), 1)

    def test_holdout_split_is_deterministic(self):
        ids = [str(i) for i in range(50)]
        train, held = digiface.split_identities(ids, 5)
        self.assertEqual(set(held), set(digiface.split_identities(list(reversed(ids)), 5)[1]))
        self.assertEqual(len(held), 5)
        self.assertFalse(set(train) & set(held))


class BackboneInitTests(unittest.TestCase):
    def test_export_loads_into_selected_branches_only(self):
        source = FaceEncoder("tiny_conv", "albedo", 16, 4, False, loss_type="arcface")
        target = FaceEncoder("tiny_conv", "normal_albedo", 16, 4, False, loss_type="contrastive")
        before_normal = {k: v.clone() for k, v in target.backbones["normal"].state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "backbone_init.pt"
            digiface.export_backbone(source, path, {"source": "test"})
            meta = load_backbone_init(target, str(path), ["albedo"])
            self.assertEqual(meta["source"], "test")
            for key, value in source.backbones["albedo"].state_dict().items():
                self.assertTrue(torch.equal(target.backbones["albedo"].state_dict()[key], value))
            for key, value in before_normal.items():
                self.assertTrue(torch.equal(target.backbones["normal"].state_dict()[key], value))
            with self.assertRaisesRegex(ValueError, "branches"):
                load_backbone_init(target, str(path), ["albedo", "albedo"])
            payload = torch.load(path, weights_only=True)
            payload["model"] = "convnext_small"
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "convnext_small"):
                load_backbone_init(target, str(path), ["albedo"])

    def test_configs_differ_from_c1_only_in_backbone_init(self):
        c1 = json.loads((CONFIGS / "C1_small_contrastive_align.json").read_text(encoding="utf-8"))
        for name, branches in (("C1P2D_small_contrastive_align_digiface_init.json", ["normal", "albedo"]),
                               ("C1P2DA_small_contrastive_align_digiface_init_albedo.json", ["albedo"])):
            config = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
            changed = {k for k in c1.keys() | config.keys() if c1.get(k) != config.get(k)}
            self.assertEqual(changed, {"experiment_id", "output_dir", "backbone_init_path", "backbone_init_branches"})
            self.assertEqual(config["backbone_init_branches"], branches)
            loaded = load_config(CONFIGS / name)
            self.assertTrue(loaded["backbone_init_path"].endswith("backbone_init.pt"))

    def test_config_validation(self):
        base = json.loads((CONFIGS / "C1P2D_small_contrastive_align_digiface_init.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(dir=CONFIGS) as tmp:
            for patch, message in (({"backbone_init_branches": None}, "go together"),
                                   ({"backbone_init_branches": ["depth"]}, "branches"),
                                   ({"backbone_init_branches": []}, "branches")):
                path = Path(tmp) / "bad.json"
                path.write_text(json.dumps({**base, **patch}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_config(path)


class PretrainSmokeTests(unittest.TestCase):
    def test_tiny_pretrain_exports_a_loadable_backbone(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "digiface" / "subjects_0-7"
            for identity in range(8):
                folder = root / str(identity)
                folder.mkdir(parents=True)
                for k in range(3):
                    cv2.imwrite(str(folder / f"{k}.png"), rng.integers(0, 255, (112, 112, 4), dtype=np.uint8))
            config = {"digiface_roots": [str(Path(tmp) / "digiface")], "output_dir": str(Path(tmp) / "out"),
                      "model": "tiny_conv", "pretrained": False, "image_size": 32, "embedding_dim": 16, "epochs": 2,
                      "batch_size": 4, "holdout_identities": 2, "holdout_probes_per_identity": 2, "device": "cpu",
                      "amp": False, "decode_threads": 2, "log_every": 1}
            first = digiface.pretrain(config, stop_after_epochs=1)
            self.assertFalse(first["complete"])
            report = digiface.pretrain(config)  # resumes from last.pt
            self.assertTrue(report["complete"])
            self.assertEqual((report["train_identities"], report["train_images"]), (6, 18))
            self.assertEqual([r["epoch"] for r in report["history"]], [0, 1])
            target = FaceEncoder("tiny_conv", "normal_albedo", 16, 4, False, loss_type="contrastive")
            meta = load_backbone_init(target, report["backbone_init"], ["normal", "albedo"])
            self.assertEqual(meta["train_identities"], 6)


class NotebookTests(unittest.TestCase):
    def test_notebooks_25_and_26_build(self):
        from tools import build_contrastive_notebook as contrastive
        from tools import build_digiface_notebook as nb25
        sources = [c.source for c in nb25.build().cells if c.cell_type == "code"]
        self.assertTrue(any("faceid.digiface" in s for s in sources))
        self.assertTrue(any("wacv-2023" in s for s in sources))
        bundle = contrastive.build_bundle()
        self.assertIn("training/faceid/digiface.py", bundle["files"])
        notebook = contrastive.build_notebook(bundle, "C1P2D", "26_test.ipynb", ("26",))
        code = [c.source for c in notebook.cells if c.cell_type == "code"]
        config = next(s for s in code if "CONTRASTIVE_CATALOG" in s)
        self.assertLess(config.index("backbone_init_sha256"), config.index("RUN_ROOT.mkdir"))
        self.assertTrue(any("26_digiface_init_validation_allpairs" in s and "C1P2DA_best" in s for s in code))
        self.assertTrue(any("BACKBONE_INIT = Path(" in s for s in code))


if __name__ == "__main__":
    unittest.main()
