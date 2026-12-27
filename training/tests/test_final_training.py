"""Final-series training changes: physical augmentation, EMA, warmup, landmark alignment.

Synthetic spheres are built in the convention given by an axes dict (never a
hard-coded channel order). The real-data smoke uses a handful of local
train/validation sessions only; no test manifest is read anywhere.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training"
PROTOCOL = ROOT / "artifacts/experiments/protocol_v2"
DATA_ROOT = ROOT / "datasets/Photometric_DB_Full"
MEASURED_AXES = ROOT / "artifacts/final_selection/normal_axes.json"

try:  # Written concurrently by another agent; a stub keeps these tests runnable alone.
    from faceid import normal_axes  # noqa: F401
except ImportError:  # pragma: no cover - only before faceid.normal_axes exists
    stub = types.ModuleType("faceid.normal_axes")

    def _hflip(x, axes):
        result = x.flip(-1).clone()
        result[..., axes["horizontal_channel"], :, :] *= -1
        return result

    def _rotate(x, degrees, axes):
        raise unittest.SkipTest("faceid.normal_axes.rotate_input is not available yet")

    stub.hflip_input, stub.rotate_input = _hflip, _rotate
    stub.load_axes = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
    stub.save_axes = lambda report, path: Path(path).write_text(json.dumps(report), encoding="utf-8")
    sys.modules["faceid.normal_axes"] = stub

from faceid import augment
from faceid.augment import SeededBatchSampler, augment_sample, epoch_seed, resolve_augmentation
from faceid.data import (ALIGN_EYE_X, ALIGN_EYE_Y, PREPROCESS_VERSION, FaceDataset, dataset_options,
                         decode_normals, masked_resize, preprocess_arrays, preprocess_version_for, _array3)
from faceid.evaluate import extract_embeddings, load_checkpoint
from faceid.models import ARCHITECTURE_VERSION, build_model
from faceid.normal_axes import hflip_input, rotate_input
from faceid.train import ModelEMA, epoch_learning_rates, load_config, loss_config_defaults, train, validate_resume

# Spot measurement on 3 sessions (channel 2 horizontal, channel 1 vertical-up) and
# an alternative signed permutation: code must follow whichever report it gets.
SPOT_AXES = {"horizontal_channel": 2, "horizontal_sign": 1, "vertical_channel": 1, "vertical_sign": 1, "depth_channel": 0}
ALT_AXES = {"horizontal_channel": 1, "horizontal_sign": -1, "vertical_channel": 0, "vertical_sign": -1, "depth_channel": 2}
NEUTRAL = {"enabled": True, "crop_scale": [1.0, 1.0], "translate_px": 0.0, "hflip_p": 0.0, "rotate_degrees": 0.0,
           "albedo_gain": [1.0, 1.0], "albedo_gamma": [1.0, 1.0], "albedo_noise_std": 0.0, "erase_p": 0.0}


def conventions() -> list[dict]:
    result = [SPOT_AXES, ALT_AXES]
    if MEASURED_AXES.is_file():
        report = json.loads(MEASURED_AXES.read_text(encoding="utf-8"))
        result.append({key: report[key] for key in SPOT_AXES})
    return result


def sphere_field(h: int, w: int, axes: dict, center=None, radius=None, dtype=np.float64):
    """Signed unit normals (3 x H x W) of a sphere in the given convention + inside mask.

    Pixel centres are at integer + 0.5 in edge coordinates; centre/radius in pixels.
    """
    cx, cy = center if center is not None else (w / 2, h / 2)
    radius = radius or 0.4 * min(h, w)
    yy, xx = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    right, up = (xx - cx) / radius, -(yy - cy) / radius
    rho = right ** 2 + up ** 2
    inside = rho < 1
    vectors = np.zeros((3, h, w), dtype)
    vectors[axes["horizontal_channel"]] = axes["horizontal_sign"] * right
    vectors[axes["vertical_channel"]] = axes["vertical_sign"] * up
    vectors[axes["depth_channel"]] = np.sqrt(np.clip(1 - rho, 0, None))
    return np.where(inside[None], vectors, 0), inside, rho


def sphere_input(size: int, axes: dict) -> tuple[torch.Tensor, np.ndarray]:
    vectors, inside, rho = sphere_field(size, size, axes)
    albedo = np.where(inside, 0.3 + 0.4 * np.sqrt(np.clip(1 - rho, 0, None)), 0)
    x = np.concatenate([vectors, np.repeat(albedo[None], 3, axis=0)])
    return torch.from_numpy(x.astype(np.float32)), rho


def wrong(axes: dict) -> dict:
    return dict(axes, vertical_sign=-axes["vertical_sign"])


class PhysicalGeometryTests(unittest.TestCase):
    def test_hflip_leaves_centered_sphere_exactly_invariant_in_every_convention(self):
        for axes in conventions():
            x, _ = sphere_input(48, axes)
            flipped = hflip_input(x, axes)
            torch.testing.assert_close(flipped, x, rtol=0, atol=0)
            torch.testing.assert_close(hflip_input(flipped, axes), x, rtol=0, atol=0)
            # Image-left half points left after mirroring (sign * channel < 0).
            h = axes["horizontal_channel"]
            left = axes["horizontal_sign"] * flipped[h, :, :24]
            self.assertLess(float(left[x[axes["depth_channel"], :, :24] > 0].mean()), -0.2)
            # Negating the vertical channel instead is not a symmetry of the sphere.
            bad = x.flip(-1).clone()
            bad[axes["vertical_channel"]] *= -1
            self.assertGreater(float((bad - x).abs().max()), 0.5)
            # Batched input works the same.
            torch.testing.assert_close(hflip_input(x[None].repeat(2, 1, 1, 1), axes)[1], x, rtol=0, atol=0)

    def test_rotation_leaves_centered_sphere_invariant_and_wrong_sign_does_not(self):
        for axes in conventions():
            x, rho = sphere_input(64, axes)
            core = torch.from_numpy(rho < 0.85)
            for degrees in (-10.0, 7.5, 10.0):
                rotated = rotate_input(x, degrees, axes)
                self.assertLess(float((rotated - x)[:, core].abs().max()), 0.01)
                lengths = torch.linalg.vector_norm(rotated[:3], dim=0)
                valid = lengths > 0
                torch.testing.assert_close(lengths[valid], torch.ones_like(lengths[valid]), rtol=0, atol=1e-5)
                self.assertEqual(float(rotated[:, ~valid].abs().sum()), 0.0)
            self.assertGreater(float((rotate_input(x, 10.0, wrong(axes)) - x)[:, core].abs().max()), 0.1)

    def test_augment_flip_and_rotation_paths_preserve_sphere(self):
        for axes in conventions():
            x, rho = sphere_input(64, axes)
            core = torch.from_numpy(rho < 0.85)
            flip = resolve_augmentation(dict(NEUTRAL, hflip_p=1.0))
            out = augment_sample(x, torch.Generator().manual_seed(1), flip, axes)
            torch.testing.assert_close(out, hflip_input(x, axes), rtol=0, atol=0)
            torch.testing.assert_close(out, x, rtol=0, atol=0)
            rotate = resolve_augmentation(dict(NEUTRAL, rotate_degrees=10.0))
            for seed in range(4):
                out = augment_sample(x, torch.Generator().manual_seed(seed), rotate, axes)
                self.assertLess(float((out - x)[:, core].abs().max()), 0.01)

    def test_full_augmentation_keeps_unit_normals_zero_invalid_and_albedo_on_mask(self):
        x, _ = sphere_input(64, SPOT_AXES)
        params = resolve_augmentation({"enabled": True, "erase_p": 1.0})
        for seed in range(6):
            out = augment_sample(x, torch.Generator().manual_seed(seed), params, SPOT_AXES)
            self.assertEqual(tuple(out.shape), (6, 64, 64))
            self.assertTrue(torch.isfinite(out).all())
            lengths = torch.linalg.vector_norm(out[:3], dim=0)
            valid = lengths > 0
            torch.testing.assert_close(lengths[valid], torch.ones_like(lengths[valid]), rtol=0, atol=1e-5)
            self.assertEqual(float(out[3:, ~valid].abs().sum()), 0.0)
            # Gray albedo stays gray: one noise field shared by the three channels.
            torch.testing.assert_close(out[3], out[4], rtol=0, atol=0)
        erase = resolve_augmentation(dict(NEUTRAL, erase_p=1.0, erase_area=[0.1, 0.1]))
        out = augment_sample(x, torch.Generator().manual_seed(0), erase, SPOT_AXES)
        changed = (out != x).any(dim=0)
        self.assertTrue(bool((out[:, changed] == 0).all()))  # same rectangle zeroed in both branches
        rows, columns = changed.nonzero(as_tuple=True)
        box = (rows.max() - rows.min() + 1) * (columns.max() - columns.min() + 1)
        self.assertLessEqual(int(box), round(0.1 * 64 * 64 * 1.2))

    def test_scale_translate_moves_content_without_changing_directions(self):
        axes = SPOT_AXES
        x, _ = sphere_input(64, axes)
        out = augment.scale_translate(x, 1.0, 4.0, 0.0)  # sample 4 px to the right: content moves left
        torch.testing.assert_close(out[:, :, 10:50], x[:, :, 14:54], rtol=0, atol=1e-5)
        zoomed = augment.scale_translate(x, 0.9, 0.0, 0.0)
        expected, _, rho = sphere_field(64, 64, axes, radius=0.4 * 64 / 0.9)
        core = torch.from_numpy(rho < 0.8)
        self.assertLess(float((zoomed[:3] - torch.from_numpy(expected).float())[:, core].abs().max()), 0.02)


class AugmentationDeterminismTests(unittest.TestCase):
    def test_same_seed_same_output_and_global_rng_untouched(self):
        x, _ = sphere_input(48, SPOT_AXES)
        params = resolve_augmentation({"enabled": True})
        state = torch.get_rng_state()
        first = augment_sample(x, torch.Generator().manual_seed(123), params, SPOT_AXES)
        second = augment_sample(x, torch.Generator().manual_seed(123), params, SPOT_AXES)
        other = augment_sample(x, torch.Generator().manual_seed(124), params, SPOT_AXES)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertGreater(float((first - other).abs().max()), 0)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_seeded_batch_sampler_depends_only_on_seed_epoch_and_position(self):
        inner = [[0, 1], [2, 3], [1, 0]]
        a, b = SeededBatchSampler(inner, 5), SeededBatchSampler(inner, 5)
        self.assertEqual(list(a), list(b))
        self.assertEqual([[index for index, _ in batch] for batch in a], inner)
        b.set_epoch(1)
        self.assertNotEqual(list(a), list(b))
        self.assertNotEqual(epoch_seed(5, 0), epoch_seed(6, 0))
        seeds = [seed for batch in a for _, seed in batch]
        self.assertEqual(len(set(seeds)), len(seeds))  # repeated index gets a fresh draw
        with self.assertRaises(ValueError):
            a.set_epoch(-1)

    def test_resolve_augmentation_defaults_and_validation(self):
        self.assertIsNone(resolve_augmentation(None))
        params = resolve_augmentation({"enabled": True})
        self.assertEqual(params["crop_scale"], [0.85, 1.0])
        self.assertEqual(params["rotate_degrees"], 10.0)
        self.assertFalse(resolve_augmentation({})["enabled"])
        for bad in ({"enabled": 1}, {"enabled": True, "flip": 1}, {"enabled": True, "crop_scale": [0.9, 1.2]},
                    {"enabled": True, "hflip_p": 1.5}, {"enabled": True, "albedo_gain": [1.2, 1.1]},
                    {"enabled": True, "rotate_degrees": 90}, {"enabled": True, "translate_px": True}):
            with self.assertRaises(ValueError, msg=str(bad)):
                resolve_augmentation(bad)

    def test_augmented_dataset_requires_seeded_keys(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_sphere_session(root, "s0", SPOT_AXES)
            manifest = write_manifest(root / "m.csv", [synthetic_row("s0")])
            data = FaceDataset(manifest, root, 32, "normal_albedo", axes=SPOT_AXES,
                               augmentation={"enabled": True})
            with self.assertRaisesRegex(ValueError, "SeededBatchSampler"):
                data[0]
            first, second = data[(0, 99)][0], data[(0, 99)][0]
            torch.testing.assert_close(first, second, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "axes"):
                FaceDataset(manifest, root, 32, "normal_albedo", augmentation={"enabled": True})
            plain = FaceDataset(manifest, root, 32, "normal_albedo", augmentation={"enabled": False})
            self.assertIsNone(plain.augmentation)


class EmaAndScheduleTests(unittest.TestCase):
    def test_ema_update_math_with_ramped_decay(self):
        model = nn.Linear(1, 1, bias=False)
        model.register_buffer("steps", torch.tensor(0))
        with torch.no_grad():
            model.weight.fill_(1.0)
        ema = ModelEMA(model, decay=0.5)
        expected, values = 1.0, [3.0, -1.0, 2.0, 5.0]
        for n, value in enumerate(values):
            with torch.no_grad():
                model.weight.fill_(value)
                model.steps.fill_(n + 1)
            decay = min(0.5, (1 + n) / (10 + n))
            self.assertAlmostEqual(ema.effective_decay(), decay)
            ema.update(model)
            expected = decay * expected + (1 - decay) * value
            self.assertAlmostEqual(float(ema.module.weight), expected, places=6)
            self.assertEqual(int(ema.module.steps), n + 1)  # integer buffers are copied
        self.assertEqual(ema.state(), {"policy": "ema_ramped_v1", "decay": 0.5, "updates": 4})
        self.assertFalse(any(parameter.requires_grad for parameter in ema.module.parameters()))
        self.assertTrue(model.weight.requires_grad)

    def test_unfreeze_warmup_ramps_backbone_only_and_default_is_legacy(self):
        legacy = {"freeze_epochs": 2, "epochs": 6, "backbone_lr": 1e-3, "head_lr": 1e-2}
        warm = dict(legacy, unfreeze_warmup_epochs=1)
        for epoch in range(6):
            for fraction in (0.1, 0.5, 1.0):
                if epoch != 2:
                    self.assertEqual(epoch_learning_rates(warm, epoch, fraction), epoch_learning_rates(legacy, epoch))
                self.assertEqual(epoch_learning_rates(dict(legacy, unfreeze_warmup_epochs=0), epoch, fraction),
                                 epoch_learning_rates(legacy, epoch))
        self.assertEqual(epoch_learning_rates(warm, 1, 0.5), (0.0, 1e-2))
        backbone, head = epoch_learning_rates(warm, 2, 0.25)
        self.assertAlmostEqual(backbone, 0.25e-3)
        self.assertAlmostEqual(head, 1e-2)
        self.assertAlmostEqual(epoch_learning_rates(warm, 2, 1.0)[0], epoch_learning_rates(legacy, 2)[0])
        two = dict(legacy, unfreeze_warmup_epochs=2)
        self.assertAlmostEqual(epoch_learning_rates(two, 3, 0.5)[0], epoch_learning_rates(legacy, 3)[0] * 0.75)


class BackwardCompatibilityTests(unittest.TestCase):
    def test_legacy_versions_and_resize_pad_are_unchanged(self):
        self.assertEqual(PREPROCESS_VERSION, "photoface_masked_vectors_v1")
        self.assertEqual(ARCHITECTURE_VERSION, "dual_branch_feature_fusion_v1")
        self.assertEqual(preprocess_version_for({}), PREPROCESS_VERSION)
        self.assertEqual(preprocess_version_for({"preprocess_variant": "landmark_align_v1"}),
                         "photoface_landmark_align_v1")
        rng = np.random.default_rng(0)
        normal = rng.uniform(0, 1, (30, 22, 3)).astype(np.float32)
        normal[..., 0] = 1.0
        normal = ((torch.nn.functional.normalize(torch.from_numpy(normal * 2 - 1), dim=2) + 1) / 2).numpy()
        normal[:3] = np.nan
        albedo = rng.uniform(0, 1.3, (30, 22, 3)).astype(np.float32)
        vectors, mask = decode_normals(normal)
        colors = torch.nan_to_num(_array3(albedo, "albedo"))
        reference = torch.cat([masked_resize(vectors, mask, 16, renormalize=True)[0],
                               masked_resize(colors, mask & torch.isfinite(colors).all(0), 16)[0]])
        torch.testing.assert_close(preprocess_arrays(normal, albedo, 16), reference, rtol=0, atol=0)

    def test_old_style_config_validates_with_defaults(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"model": "tiny_conv", "modality": "normal_albedo", "image_size": 16, "embedding_dim": 8,
                      "pretrained": False, "freeze_epochs": 0, "epochs": 2, "batch_size": 2, "backbone_lr": .01,
                      "head_lr": .01, "weight_decay": 0, "seed": 1, "workers": 0, "device": "cpu",
                      "train_manifest": "t.csv", "validation_gallery_manifest": "g.csv",
                      "validation_probe_manifest": "p.csv", "data_root": ".", "output_dir": "out"}
            (root / "c.json").write_text(json.dumps(config), encoding="utf-8")
            loaded = load_config(root / "c.json")
            for key, value in {"augmentation": None, "normal_axes_path": None, "ema_decay": None,
                               "unfreeze_warmup_epochs": 0, "preprocess_variant": "resize_pad_v1",
                               "landmarks_csv": None}.items():
                self.assertEqual(loaded[key], value)
            self.assertEqual(loss_config_defaults(config)["preprocess_variant"], "resize_pad_v1")
            options = dataset_options(config)
            self.assertEqual(options, {"preprocess_variant": "resize_pad_v1", "landmarks": None,
                                       "axes": None, "augmentation": None, "albedo_normalization": None})
            for path in sorted((TRAINING / "configs").rglob("*.json")):
                if path.name != "catalog.json" and "final" not in path.parts:
                    load_config(path)  # every locked legacy config still validates

    def test_legacy_checkpoint_loads_and_embeds_identically(self):
        config = {"model": "tiny_conv", "modality": "normal_albedo", "embedding_dim": 8, "pretrained": False,
                  "image_size": 16, "loss_type": "arcface", "arcface_scale": 64.0, "arcface_margin": 0.5}
        torch.manual_seed(0)
        model = build_model(config, 3).eval()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index in range(3):
                write_sphere_session(root, f"s{index}", SPOT_AXES, radius_scale=0.3 + 0.05 * index)
            manifest = write_manifest(root / "m.csv", [synthetic_row(f"s{i}") for i in range(3)])
            path = root / "legacy.pt"
            torch.save({"format_version": 1, "architecture_version": ARCHITECTURE_VERSION,
                        "preprocess_version": "photoface_masked_vectors_v1", "config": config,
                        "class_map": {"a": 0, "b": 1, "c": 2}, "model_state": model.state_dict()}, path)
            checkpoint, loaded = load_checkpoint(path)
            legacy = FaceDataset(manifest, root, 16, "normal_albedo")
            current = FaceDataset(manifest, root, 16, "normal_albedo", **dataset_options(checkpoint["config"]))
            reference = extract_embeddings(model, legacy, "cpu", batch_size=2)
            np.testing.assert_array_equal(extract_embeddings(loaded, current, "cpu", batch_size=2), reference)
            for version, message in (("photoface_unknown", "differs"), ("photoface_landmark_align_v1", "disagrees")):
                torch.save({**checkpoint, "preprocess_version": version}, root / "bad.pt")
                with self.assertRaisesRegex(ValueError, message):
                    load_checkpoint(root / "bad.pt")
            aligned = {**checkpoint, "preprocess_version": "photoface_landmark_align_v1",
                       "config": {**config, "preprocess_variant": "landmark_align_v1"}}
            torch.save(aligned, root / "aligned.pt")
            self.assertEqual(load_checkpoint(root / "aligned.pt")[0]["preprocess_version"], "photoface_landmark_align_v1")


def synthetic_row(session: str, identity: str = "1", label: int = -1) -> dict:
    return {"id": identity, "session": session, "normal_path": f"{session}_n.npy",
            "albedo_path": f"{session}_a.npy", "label": label, "capture_date": "2020-01-01"}


def write_manifest(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_sphere_session(root: Path, session: str, axes: dict, h: int = 40, w: int = 36,
                         center=None, radius_scale: float = 0.4, albedo=None):
    vectors, inside, rho = sphere_field(h, w, axes, center=center, radius=radius_scale * min(h, w))
    encoded = np.where(inside[None], (vectors + 1) / 2, 0).transpose(1, 2, 0).astype(np.float32)
    if albedo is None:
        albedo = np.where(inside, 0.2 + 0.5 * np.sqrt(np.clip(1 - rho, 0, None)), 0)
    np.save(root / f"{session}_n.npy", encoded)
    np.save(root / f"{session}_a.npy", np.repeat(albedo[..., None], 3, axis=2).astype(np.float32))


class LandmarkAlignmentTests(unittest.TestCase):
    """Head tilted by phi in the image; alignment must undo it and rotate the normals with it."""

    H, W, S = 120, 100, 64

    def scene(self, axes: dict, phi_degrees: float):
        center = np.array([52.0, 63.0])  # landmarks convention: origin at the top-left pixel centre
        radius = 40.0
        phi = math.radians(phi_degrees)
        rotation = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
        eyes = np.stack([center + rotation @ [-15, -10], center + rotation @ [15, -10]])
        vectors, inside, _ = sphere_field(self.H, self.W, axes, center=center + 0.5, radius=radius)
        encoded = np.where(inside[None], (vectors + 1) / 2, 0).transpose(1, 2, 0).astype(np.float32)
        albedo = np.where(inside, 0.2, 0.0)
        for x, y in eyes:
            albedo[int(round(y)) - 1:int(round(y)) + 2, int(round(x)) - 1:int(round(x)) + 2] = 1.0
        albedo = np.repeat(albedo[..., None], 3, axis=2).astype(np.float32)
        s1, s2 = complex(*(eyes[0] + 0.5)), complex(*(eyes[1] + 0.5))
        d1 = complex(ALIGN_EYE_X[0] * self.S, ALIGN_EYE_Y * self.S)
        d2 = complex(ALIGN_EYE_X[1] * self.S, ALIGN_EYE_Y * self.S)
        a = (d2 - d1) / (s2 - s1)
        mapped = a * complex(*(center + 0.5)) + d1 - a * s1
        expected, expected_inside, rho = sphere_field(self.S, self.S, axes, center=(mapped.real, mapped.imag),
                                                      radius=radius * abs(a))
        return encoded, albedo, eyes, expected, rho, a

    def test_alignment_maps_eyes_to_template_and_keeps_sphere_physical(self):
        for axes in conventions():
            for phi in (0.0, 20.0, -12.0):
                encoded, albedo, eyes, expected, rho, a = self.scene(axes, phi)
                self.assertAlmostEqual(math.degrees(np.angle(a)), -phi, places=6)
                out = preprocess_arrays(encoded, albedo, self.S, eyes=eyes, axes=axes)
                core = torch.from_numpy(rho < 0.8)
                error = (out[:3] - torch.from_numpy(expected).float())[:, core].abs().max()
                self.assertLess(float(error), 0.01, f"{axes} phi={phi}")
                lengths = torch.linalg.vector_norm(out[:3], dim=0)
                valid = lengths > 0
                torch.testing.assert_close(lengths[valid], torch.ones_like(lengths[valid]), rtol=0, atol=1e-5)
                self.assertEqual(float(out[3:, ~valid].abs().sum()), 0.0)
                gray = out[3].numpy()
                half = np.arange(self.S)[None, :] < self.S / 2
                for mask, target_x in ((half, ALIGN_EYE_X[0]), (~half, ALIGN_EYE_X[1])):
                    row, column = np.unravel_index(np.argmax(np.where(mask, gray, 0)), gray.shape)
                    self.assertLessEqual(abs(row + 0.5 - ALIGN_EYE_Y * self.S), 1.0)
                    self.assertLessEqual(abs(column + 0.5 - target_x * self.S), 1.0)
                if phi:
                    wrong_out = preprocess_arrays(encoded, albedo, self.S, eyes=eyes, axes=wrong(axes))
                    self.assertGreater(float((wrong_out[:3] - torch.from_numpy(expected).float())[:, core].abs().max()), 0.1)

    def test_alignment_requires_axes_and_ordered_eyes(self):
        encoded, albedo, eyes, *_ = self.scene(SPOT_AXES, 10.0)
        with self.assertRaisesRegex(ValueError, "axes"):
            preprocess_arrays(encoded, albedo, self.S, eyes=eyes)
        with self.assertRaisesRegex(ValueError, "ordered"):
            preprocess_arrays(encoded, albedo, self.S, eyes=eyes[::-1], axes=SPOT_AXES)
        self.assertEqual(tuple(preprocess_arrays(encoded, albedo, self.S, "albedo", eyes=eyes).shape), (3, 64, 64))

    def test_dataset_counts_fallbacks_and_rejects_absent_or_mismatched_sessions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for session in ("ok", "missing", "outside", "wrong"):
                write_sphere_session(root, session, SPOT_AXES)
            rows = [synthetic_row(session) for session in ("ok", "missing", "outside")]
            manifest = write_manifest(root / "m.csv", rows)
            eyes = np.array([[12.0, 14.0], [24.0, 14.0]])
            record = lambda status, points, width=36, height=40: {
                "status": status, "points": points, "width": width, "height": height}
            five = np.vstack([eyes, [[18, 22], [13, 30], [23, 30]]])
            landmarks = {("1", "ok"): record("ok", five), ("1", "missing"): record("missing", None, None, None),
                         ("1", "outside"): record("out_of_crop", five)}
            data = FaceDataset(manifest, root, 32, "normal_albedo", preprocess_variant="landmark_align_v1",
                               landmarks=landmarks, axes=SPOT_AXES)
            self.assertEqual(data.alignment_summary["aligned"], 1)
            self.assertEqual(data.alignment_summary["fallback_resize_pad"], 2)
            self.assertEqual(data.alignment_summary["fallback_by_status"], {"missing": 1, "out_of_crop": 1})
            self.assertEqual(data.preprocess_version, "photoface_landmark_align_v1")
            plain = FaceDataset(manifest, root, 32, "normal_albedo")
            torch.testing.assert_close(data[1][0], plain[1][0], rtol=0, atol=0)  # fallback = resize_pad_v1
            normal = np.load(root / "ok_n.npy")
            albedo = np.load(root / "ok_a.npy")
            torch.testing.assert_close(data[0][0], preprocess_arrays(normal, albedo, 32, eyes=eyes, axes=SPOT_AXES),
                                       rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "absent"):
                FaceDataset(manifest, root, 32, "normal_albedo", preprocess_variant="landmark_align_v1",
                            landmarks={("1", "ok"): landmarks[("1", "ok")]}, axes=SPOT_AXES)
            with self.assertRaisesRegex(ValueError, "axes"):
                FaceDataset(manifest, root, 32, "normal_albedo", preprocess_variant="landmark_align_v1",
                            landmarks=landmarks)
            mismatched = write_manifest(root / "w.csv", [synthetic_row("wrong")])
            data = FaceDataset(mismatched, root, 32, "normal_albedo", preprocess_variant="landmark_align_v1",
                               landmarks={("1", "wrong"): record("ok", five, width=50)}, axes=SPOT_AXES)
            with self.assertRaisesRegex(ValueError, "differs from NPY shape"):
                data[0]


class FinalConfigTests(unittest.TestCase):
    def test_final_configs_and_catalog(self):
        folder = TRAINING / "configs/final"
        catalog = json.loads((folder / "catalog.json").read_text(encoding="utf-8"))
        self.assertEqual(catalog["target_metric"], "test.cross_day_closed_set.rank1")
        self.assertEqual(catalog["target_value"], 0.95)
        self.assertIn("lock", catalog["test_policy"])
        locked = TRAINING / "configs/metric_improvements/M0_small_arcface_pairs_b4.json"
        self.assertEqual(hashlib.sha256(locked.read_bytes()).hexdigest(), catalog["base_config_sha256"])
        metric_catalog = json.loads((locked.parent / "catalog.json").read_text(encoding="utf-8"))
        self.assertEqual(catalog["base_config_sha256"], metric_catalog["experiments"][0]["config_sha256"])
        self.assertEqual([e["experiment_id"] for e in catalog["experiments"]], ["F1A", "F1B", "F2A", "F2B"])
        base = json.loads(locked.read_text(encoding="utf-8"))
        for entry in catalog["experiments"]:
            path = folder / entry["config"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["config_sha256"])
            config = load_config(path)
            self.assertFalse(config["monitor_test"])
            self.assertEqual(config["loss_type"], "arcface")
            self.assertEqual(config["arcface_scale"], 30.0)
            self.assertEqual(config["arcface_margin"], 0.5)
            self.assertEqual(config["selection_metric"], "validation.cross_day_closed_set.rank1")
            self.assertEqual(config["ema_decay"], 0.999)
            self.assertEqual(config["unfreeze_warmup_epochs"], 1)
            self.assertEqual(config["seed"], 20261022 if entry["experiment_id"].endswith("A") else 20261023)
            self.assertEqual(config["augmentation"], resolve_augmentation({"enabled": True}))
            self.assertTrue(config["normal_axes_path"].endswith(str(Path("artifacts/final_selection/normal_axes.json"))))
            self.assertEqual(Path(config["output_dir"]).parent, (ROOT / "artifacts/final_selection/runs").resolve())
            aligned = entry["experiment_id"].startswith("F2")
            self.assertEqual(config["preprocess_variant"], "landmark_align_v1" if aligned else "resize_pad_v1")
            self.assertEqual(bool(config["landmarks_csv"]), aligned)
            raw = json.loads(path.read_text(encoding="utf-8"))
            for key in ("model", "batch_size", "epochs", "freeze_epochs", "backbone_lr", "head_lr",
                        "sampler_type", "coverage_batch_size", "pair_identities", "batches_per_epoch"):
                self.assertEqual(raw[key], base[key], key)

    def test_invalid_final_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = json.loads((TRAINING / "configs/final/F1_small_arcface_aug_ema_s30_seedA.json").read_text(encoding="utf-8"))
            for key in ("train_manifest", "validation_gallery_manifest", "validation_probe_manifest",
                        "test_gallery_manifest", "test_probe_manifest", "data_root", "normal_axes_path"):
                base[key] = str((TRAINING / "configs/final" / base[key]).resolve())
            cases = [({"normal_axes_path": None}, "normal_axes_path"),
                     ({"ema_decay": 1.0}, "ema_decay"), ({"ema_decay": True}, "ema_decay"),
                     ({"unfreeze_warmup_epochs": 19}, "unfreeze_warmup_epochs"),
                     ({"unfreeze_warmup_epochs": -1}, "unfreeze_warmup_epochs"),
                     ({"preprocess_variant": "crop_v9"}, "preprocess_variant"),
                     ({"preprocess_variant": "landmark_align_v1"}, "landmarks_csv"),
                     ({"augmentation": {"enabled": True, "mixup": 1}}, "Unknown augmentation"),
                     ({"modality": "normal", "normal_axes_path": None}, "normal_axes_path")]
            for change, message in cases:
                (root / "c.json").write_text(json.dumps({**base, **change}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message, msg=str(change)):
                    load_config(root / "c.json")
            # Single-branch ablations augment the fused tensor and keep one branch (tests/test_single_modality.py).
            for modality in ("normal", "albedo"):
                (root / "c.json").write_text(json.dumps({**base, "modality": modality}), encoding="utf-8")
                self.assertEqual(load_config(root / "c.json")["modality"], modality)
            # Flip/rotation off: no axes report needed.
            off = {**base, "normal_axes_path": None,
                   "augmentation": {"enabled": True, "hflip_p": 0.0, "rotate_degrees": 0.0}}
            (root / "c.json").write_text(json.dumps(off), encoding="utf-8")
            self.assertIsNone(load_config(root / "c.json")["normal_axes_path"])


def pick_real_rows():
    """4 train identities x 3 sessions over >= 2 dates, 3 validation identities (no test rows)."""
    if not (PROTOCOL / "train.csv").is_file() or not DATA_ROOT.is_dir():
        raise unittest.SkipTest("Local protocol_v2 data is unavailable")
    def read(name):
        with (PROTOCOL / name).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    by_id = {}
    for row in read("train.csv"):
        by_id.setdefault(row["id"], []).append(row)
    train_rows = []
    for identity in sorted(by_id):
        rows = sorted(by_id[identity], key=lambda r: r["session"])
        dates = {r["capture_date"] for r in rows}
        if len(dates) >= 2 and len(rows) >= 3:
            chosen = [next(r for r in rows if r["capture_date"] == min(dates))]
            chosen += [r for r in rows if r["capture_date"] != min(dates)][:2]
            train_rows += [{**r, "label": len(train_rows) // 3} for r in chosen]
        if len(train_rows) == 12:
            break
    gallery, probe = read("validation_gallery.csv"), read("validation_probe.csv")
    identities = sorted({r["id"] for r in gallery})[:3]
    gallery = [r for r in gallery if r["id"] in identities]
    dates = {identity: {r["capture_date"] for r in gallery if r["id"] == identity} for identity in identities}
    probe = sorted((r for r in probe if r["id"] in identities),
                   key=lambda r: (r["capture_date"] in dates[r["id"]], r["id"], r["session"]))[:6]
    if probe[0]["capture_date"] in dates[probe[0]["id"]]:
        raise unittest.SkipTest("No cross-day validation probe among the first identities")
    for row in train_rows + gallery + probe:
        if not (DATA_ROOT / row["normal_path"]).is_file() or not (DATA_ROOT / row["albedo_path"]).is_file():
            raise unittest.SkipTest("Local Photoface arrays are unavailable")
    return train_rows, gallery, probe


class RealDataTrainingSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_rows, cls.gallery_rows, cls.probe_rows = pick_real_rows()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        for name, rows in (("train.csv", cls.train_rows), ("gallery.csv", cls.gallery_rows), ("probe.csv", cls.probe_rows)):
            write_manifest(cls.root / name, rows)
        axes = json.loads(MEASURED_AXES.read_text(encoding="utf-8")) if MEASURED_AXES.is_file() else SPOT_AXES
        (cls.root / "axes.json").write_text(json.dumps(axes), encoding="utf-8")
        from faceid.landmarks import CSV_COLUMNS, session_record
        with (cls.root / "landmarks.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(CSV_COLUMNS))
            writer.writeheader()
            for row in cls.train_rows + cls.gallery_rows + cls.probe_rows:
                shape = np.load(DATA_ROOT / row["normal_path"], mmap_mode="r").shape
                record = session_record((DATA_ROOT / row["normal_path"]).parent, shape)
                writer.writerow({**record, "id": row["id"], "session": row["session"]})
        cls.config = {"model": "tiny_conv", "modality": "normal_albedo", "image_size": 32, "embedding_dim": 16,
                      "loss_type": "arcface", "arcface_scale": 30.0, "arcface_margin": 0.5, "monitor_test": False,
                      "pretrained": False, "freeze_epochs": 1, "epochs": 3, "batch_size": 4,
                      "backbone_lr": 0.003, "head_lr": 0.01, "weight_decay": 0.01, "seed": 20261022,
                      "workers": 0, "num_threads": 2, "device": "cpu", "amp": False,
                      "train_manifest": "train.csv", "validation_gallery_manifest": "gallery.csv",
                      "validation_probe_manifest": "probe.csv", "data_root": str(DATA_ROOT),
                      "sampler_type": "coverage_pairs", "coverage_batch_size": 2, "pair_identities": 1,
                      "batches_per_epoch": 6, "selection_metric": "validation.cross_day_closed_set.rank1",
                      "ema_decay": 0.9, "unfreeze_warmup_epochs": 1, "augmentation": {"enabled": True},
                      "normal_axes_path": "axes.json", "progress_every_batches": 100}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def write_config(self, name: str, **changes) -> Path:
        path = self.root / f"{name}.json"
        path.write_text(json.dumps({**self.config, "output_dir": name, **changes}), encoding="utf-8")
        return path

    def quiet(self, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return train(*args, **kwargs)

    def test_augmented_ema_warmup_run_resumes_exactly_and_serves_ema_weights(self):
        whole = self.quiet(self.write_config("whole"))
        self.assertTrue(whole["training_complete"])
        self.assertEqual(whole["evaluated_weights"], "ema")
        self.assertFalse(whole["test_used"])
        split_config = self.write_config("split")
        self.quiet(split_config, stop_after_epochs=1)
        self.quiet(split_config, resume=str(self.root / "split/last.pt"))
        a = torch.load(self.root / "whole/last.pt", map_location="cpu", weights_only=True)
        b = torch.load(self.root / "split/last.pt", map_location="cpu", weights_only=True)
        for state in ("model_state", "raw_model_state"):
            for key in a[state]:
                torch.testing.assert_close(a[state][key], b[state][key], rtol=0, atol=0, msg=f"{state}.{key}")
        self.assertEqual(a["ema_state"], b["ema_state"])
        self.assertEqual(a["ema_state"]["updates"], 18)
        self.assertEqual([r["batch_sequence_sha256"] for r in a["history"]],
                         [r["batch_sequence_sha256"] for r in b["history"]])
        self.assertEqual(a["preprocess_version"], PREPROCESS_VERSION)
        self.assertEqual(set(a["preprocess_assets"]), {"normal_axes_sha256"})
        self.assertTrue(any(not torch.equal(a["model_state"][k], a["raw_model_state"][k]) for k in a["model_state"]))
        # load_checkpoint serves the EMA weights unchanged.
        checkpoint, model = load_checkpoint(self.root / "whole/best.pt")
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, checkpoint["model_state"][key], rtol=0, atol=0)
        history = a["history"]
        self.assertEqual(history[0]["backbone_lr"], 0.0)
        self.assertAlmostEqual(history[1]["backbone_lr"], 0.003 / 6)  # first warmup step
        self.assertAlmostEqual(history[1]["backbone_lr_last_step"], 0.003)
        self.assertTrue(all(r["evaluated_weights"] == "ema" and r["test"] is None for r in history))
        self.assertEqual(set(a["manifest_sha256"]), {"train_manifest", "validation_gallery_manifest",
                                                      "validation_probe_manifest"})
        # Changing the axes report content must block resume.
        changed = dict(checkpoint["config"])
        (self.root / "axes2.json").write_text(json.dumps(dict(SPOT_AXES, note="x")), encoding="utf-8")
        changed["normal_axes_path"] = str(self.root / "axes2.json")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            validate_resume(a, changed, a["manifest_sha256"], a["class_map"])

    def test_workers_do_not_change_augmented_batches(self):
        config = load_config(self.write_config("loader"))
        from faceid.train import make_training_loader
        options = dataset_options(config, train=True)
        data = FaceDataset(config["train_manifest"], config["data_root"], 32, "normal_albedo", **options)
        batches = {}
        for workers in (0, 2):
            loader = make_training_loader(data, {**config, "workers": workers}, torch.Generator().manual_seed(1))
            loader.batch_sampler.set_epoch(1)
            batches[workers] = [(inputs, indices) for inputs, _, indices in loader]
        for (x0, i0), (x2, i2) in zip(batches[0], batches[2]):
            torch.testing.assert_close(x0, x2, rtol=0, atol=0)
            torch.testing.assert_close(i0, i2, rtol=0, atol=0)

    def test_landmark_aligned_variant_trains_and_records_version(self):
        report = self.quiet(self.write_config("aligned", epochs=2, preprocess_variant="landmark_align_v1",
                                              landmarks_csv="landmarks.csv"))
        self.assertTrue(report["training_complete"])
        self.assertEqual(report["preprocess_version"], "photoface_landmark_align_v1")
        summary = report["alignment_summary"]["train"]
        self.assertEqual(summary["sessions"], 12)
        self.assertEqual(summary["aligned"] + summary["fallback_resize_pad"], 12)
        checkpoint, model = load_checkpoint(self.root / "aligned/best.pt")
        self.assertEqual(checkpoint["preprocess_version"], "photoface_landmark_align_v1")
        self.assertEqual(set(checkpoint["normal_axes"]), set(SPOT_AXES))
        options = dataset_options(checkpoint["config"], axes=checkpoint["normal_axes"])
        gallery = FaceDataset(self.root / "gallery.csv", DATA_ROOT, 32, "normal_albedo", **options)
        self.assertEqual(gallery.preprocess_variant, "landmark_align_v1")
        embeddings = extract_embeddings(model, gallery, "cpu", batch_size=4)
        np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5)
        # CLIs must use the checkpoint's variant and report its version (not resize_pad).
        import sys
        from unittest import mock
        from faceid import evaluate as evaluate_module, infer as infer_module
        argv = ["evaluate", "--checkpoint", str(self.root / "aligned/best.pt"), "--gallery", str(self.root / "gallery.csv"),
                "--probe", str(self.root / "probe.csv"), "--data-root", str(DATA_ROOT),
                "--output", str(self.root / "cli_eval.json"), "--landmarks-csv", str(self.root / "landmarks.csv"),
                "--templates-output", str(self.root / "cli_templates.npz")]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            evaluate_module.main()
        cli_report = json.loads((self.root / "cli_eval.json").read_text(encoding="utf-8"))
        self.assertEqual(cli_report["preprocess_version"], "photoface_landmark_align_v1")
        self.assertEqual(cli_report["preprocess_variant"], "landmark_align_v1")
        with np.load(self.root / "cli_templates.npz", allow_pickle=False) as templates:
            np.testing.assert_allclose(templates["embeddings"], embeddings, atol=1e-5)
        row = gallery.rows[0]
        argv = ["infer", "--checkpoint", str(self.root / "aligned/best.pt"),
                "--normal", str(DATA_ROOT / row["normal_path"]), "--albedo", str(DATA_ROOT / row["albedo_path"]),
                "--landmarks", str((DATA_ROOT / row["normal_path"]).parent / "face_mesh_landmarks_crop.txt"),
                "--output", str(self.root / "cli_infer.npz")]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            infer_module.main()
        with np.load(self.root / "cli_infer.npz", allow_pickle=False) as single:
            metadata = json.loads(str(single["metadata"]))
            self.assertEqual(metadata["preprocess_version"], "photoface_landmark_align_v1")
            self.assertEqual(metadata["alignment"], "aligned")
            np.testing.assert_allclose(single["embedding"], embeddings[0], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
