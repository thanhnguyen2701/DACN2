"""C1V4R1/R2: normal-frame normalization, capture-shift augmentation (blur, downscale, relief, normal noise) and
capture-period-aware P x K sampling."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from faceid.augment import (augment_sample, masked_downscale, masked_gaussian_blur, perturb_normals,
                            resolve_augmentation, scale_relief)
from faceid.contrastive import ContrastivePKSampler, resolve_contrastive
from faceid.data import apply_normal_normalization, canonicalize_normal_frame
from faceid.train import load_config

TRAINING = Path(__file__).resolve().parents[1]
CONFIGS = TRAINING / "configs/contrastive"
AXES = {"horizontal_channel": 2, "horizontal_sign": 1, "vertical_channel": 1, "vertical_sign": 1, "depth_channel": 0}
RUNS = {"C1V4R1": "C1V4R1_small_contrastive_align_protocol_v4_capture_shift.json",
        "C1V4R2": "C1V4R2_small_contrastive_align_protocol_v4_capture_shift_cross_period.json",
        "C1V4R2B": "C1V4R2B_small_contrastive_align_protocol_v4_capture_shift_cross_period_seedB.json"}


def face(size=48, seed=0):
    """Unit normals and a gray albedo inside a centred disc; zeros (invalid) outside."""
    g = torch.Generator().manual_seed(seed)
    normals = torch.randn(3, size, size, generator=g)
    normals = normals / normals.norm(dim=0, keepdim=True)
    albedo = (0.2 + 0.6 * torch.rand(1, size, size, generator=g)).repeat(3, 1, 1)
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    disc = ((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (0.4 * size) ** 2
    return torch.cat([normals, albedo]) * disc, disc


def only(**keys):
    return resolve_augmentation({"enabled": True, "crop_scale": [1.0, 1.0], "translate_px": 0.0, "hflip_p": 0.0,
                                 "rotate_degrees": 0.0, "albedo_gain": [1.0, 1.0], "albedo_gamma": [1.0, 1.0],
                                 "albedo_noise_std": 0.0, "erase_p": 0.0, **keys})


def high_frequency(x):
    return (x[:, 1:, :] - x[:, :-1, :]).abs().mean() + (x[:, :, 1:] - x[:, :, :-1]).abs().mean()


class CaptureShiftAugmentationTests(unittest.TestCase):
    def assert_valid_maps(self, y, disc):
        lengths = y[:3].norm(dim=0)
        self.assertTrue(torch.allclose(lengths[disc], torch.ones_like(lengths[disc]), atol=1e-4))
        self.assertTrue((y[:, ~disc] == 0).all())
        self.assertTrue(torch.isfinite(y).all())

    def test_defaults_are_off_and_keep_the_legacy_stream(self):
        params = resolve_augmentation({"enabled": True})
        self.assertEqual((params["blur_p"], params["downscale_p"], params["normal_noise_p"], params["normal_relief_p"]),
                         (0.0, 0.0, 0.0, 0.0))
        x, _ = face()
        used = torch.Generator().manual_seed(3)
        augment_sample(x, used, params, AXES)
        expected = torch.Generator().manual_seed(3)
        torch.rand(15, generator=expected, dtype=torch.float64)
        torch.randn((1, 48, 48), generator=expected)
        self.assertTrue(torch.equal(used.get_state(), expected.get_state()))

    def test_enabled_capture_shift_draws_after_the_legacy_stream(self):
        x, _ = face()
        used = torch.Generator().manual_seed(3)
        augment_sample(x, used, only(blur_p=0.5, normal_noise_p=0.5), AXES)
        expected = torch.Generator().manual_seed(3)
        torch.rand(15, generator=expected, dtype=torch.float64)
        torch.randn((1, 48, 48), generator=expected)
        torch.rand(8, generator=expected, dtype=torch.float64)
        torch.randn((3, 48, 48), generator=expected)
        self.assertTrue(torch.equal(used.get_state(), expected.get_state()))

    def test_blur_keeps_mask_and_unit_normals_and_removes_detail(self):
        x, disc = face()
        y = masked_gaussian_blur(x, 1.5)
        self.assert_valid_maps(y, disc)
        self.assertLess(float(high_frequency(y[3:])), 0.6 * float(high_frequency(x[3:])))
        constant = torch.cat([torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1).expand(3, 48, 48),
                              torch.full((3, 48, 48), 0.5)]) * disc
        self.assertTrue(torch.allclose(masked_gaussian_blur(constant, 1.5)[:, disc], constant[:, disc], atol=1e-5))

    def test_downscale_keeps_mask_and_unit_normals_and_removes_detail(self):
        x, disc = face()
        y = masked_downscale(x, 0.5)
        self.assert_valid_maps(y, disc)
        self.assertLess(float(high_frequency(y[3:])), 0.8 * float(high_frequency(x[3:])))
        self.assertTrue(torch.allclose(masked_downscale(x, 1.0)[:, disc], x[:, disc], atol=1e-4))

    def test_normal_noise_angle_scale_and_albedo_untouched(self):
        x, disc = face()
        noise = torch.randn((3, 48, 48), generator=torch.Generator().manual_seed(1))
        y = perturb_normals(x, noise, 3.0)
        self.assert_valid_maps(y, disc)
        self.assertTrue(torch.equal(y[3:], x[3:]))
        angle = torch.rad2deg(torch.arccos((x[:3] * y[:3]).sum(0)[disc].clamp(-1, 1)))
        self.assertGreater(float(angle.mean()), 1.0)
        self.assertLess(float(angle.mean()), 8.0)

    def test_relief_scales_tilt_and_keeps_depth_sign(self):
        x, disc = face()
        x[0] = torch.where(disc, x[0].abs() + 0.2, x[0])  # depth channel 0 points at the camera
        x[:3] = torch.where(disc, x[:3] / x[:3].norm(dim=0, keepdim=True).clamp_min(1e-6), x[:3])
        for factor in (0.7, 1.4):
            y = scale_relief(x, factor, depth_channel=0)
            self.assert_valid_maps(y, disc)
            self.assertTrue(torch.equal(y[3:], x[3:]))
            tilt_x = (x[1:3].norm(dim=0) / x[0])[disc]
            tilt_y = (y[1:3].norm(dim=0) / y[0])[disc]
            self.assertTrue(torch.allclose(tilt_y, factor * tilt_x, rtol=1e-4))
        self.assertTrue(torch.allclose(scale_relief(x, 1.0, 0), x, atol=1e-6))

    def test_relief_needs_axes(self):
        x, _ = face()
        with self.assertRaises(ValueError):
            augment_sample(x, torch.Generator().manual_seed(0), only(normal_relief_p=1.0), None)

    def test_full_augmentation_output_is_valid(self):
        x, disc = face()
        params = only(blur_p=1.0, downscale_p=1.0, normal_noise_p=1.0, normal_relief_p=1.0)
        for seed in range(5):
            y = augment_sample(x, torch.Generator().manual_seed(seed), params, AXES)
            self.assert_valid_maps(y, disc)

    def test_validation(self):
        for bad in ({"downscale_factor": [0.5, 1.2]}, {"blur_p": 1.5}, {"normal_noise_deg": [0.0, 2.0]},
                    {"blur_sigma_px": [1.0, 20.0]}, {"normal_relief_scale": [0.1, 1.0]},
                    {"normal_relief_scale": [1.0, 5.0]}, {"normal_relief_p": -0.1}):
            with self.assertRaises(ValueError, msg=bad):
                resolve_augmentation({"enabled": True, **bad})


def tilted_face(direction, size=48):
    """A bumpy unit-normal map whose mean points along `direction` (channel order = AXES, depth channel 0)."""
    x, disc = face(size, seed=2)
    base = torch.tensor(direction, dtype=torch.float32).view(3, 1, 1)
    normals = base + 0.3 * x[:3]
    normals = normals / normals.norm(dim=0, keepdim=True)
    return torch.cat([normals * disc, x[3:]]), disc


class NormalFrameTests(unittest.TestCase):
    def test_mean_normal_maps_to_depth_axis(self):
        for direction in ([0.85, 0.5, 0.1], [0.9, -0.2, 0.4], [1.0, 0.0, 0.0]):
            x, disc = tilted_face(direction)
            y = canonicalize_normal_frame(x[:3], depth_channel=0)
            lengths = y.norm(dim=0)
            self.assertTrue(torch.allclose(lengths[disc], torch.ones_like(lengths[disc]), atol=1e-5))
            self.assertTrue((y[:, ~disc] == 0).all())
            box = y[:, int(0.30 * 48):int(0.85 * 48), int(0.25 * 48):int(0.75 * 48)]
            valid = box.norm(dim=0) > 0.5
            mean = box[:, valid].mean(1)
            mean = mean / mean.norm()
            self.assertGreater(float(mean[0]), 0.99999, direction)
            # A rotation keeps every angle between normals.
            i, j = torch.nonzero(disc)[0], torch.nonzero(disc)[-1]
            before = float(x[:3, i[0], i[1]] @ x[:3, j[0], j[1]])
            after = float(y[:, i[0], i[1]] @ y[:, j[0], j[1]])
            self.assertAlmostEqual(before, after, places=5)

    def test_degenerate_inputs_are_left_alone(self):
        empty = torch.zeros(3, 48, 48)
        self.assertTrue(torch.equal(canonicalize_normal_frame(empty, 0), empty))
        x, disc = tilted_face([-1.0, 0.0, 0.0])
        y = canonicalize_normal_frame(x[:3], 0)
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.allclose(y.norm(dim=0)[disc], torch.ones(int(disc.sum())), atol=1e-5))

    def test_apply_dispatch(self):
        x, disc = tilted_face([0.85, 0.5, 0.1])
        self.assertTrue(torch.equal(apply_normal_normalization(x, "normal_albedo", None, None), x))
        self.assertTrue(torch.equal(apply_normal_normalization(x[3:], "albedo", "face_mean_frame", None), x[3:]))
        with self.assertRaises(ValueError):
            apply_normal_normalization(x, "normal_albedo", "face_mean_frame", None)
        with self.assertRaises(ValueError):
            apply_normal_normalization(x, "normal_albedo", "unknown", AXES)
        y = apply_normal_normalization(x, "normal_albedo", "face_mean_frame", AXES)
        self.assertTrue(torch.equal(y[3:], x[3:]))
        self.assertTrue(torch.allclose(y[:3], canonicalize_normal_frame(x[:3], 0)))
        self.assertTrue(torch.allclose(apply_normal_normalization(x[:3], "normal", "face_mean_frame", AXES), y[:3]))


def period_rows():
    rows = []
    spec = {"A": ["2008-01-01", "2008-02-01", "2008-03-01", "2009-07-01", "2009-08-01"],
            "B": ["2008-01-05", "2008-01-06"], "C": ["2009-07-01", "2009-07-02", "2009-07-03"],
            "D": ["2008-04-01", "2009-09-01"], "E": ["2008-05-01"], "F": ["2008-06-01", "2008-06-02"]}
    for label, (identity, dates) in enumerate(spec.items()):
        for position, value in enumerate(dates):
            rows.append({"id": identity, "session": f"{value}_{position:02d}", "capture_date": value, "label": label})
    return rows


class CrossPeriodSamplerTests(unittest.TestCase):
    def test_defaults_leave_batches_unchanged(self):
        rows = period_rows()
        legacy = list(ContrastivePKSampler(rows, 3, 4, 15, seed=5))
        same = list(ContrastivePKSampler(rows, 3, 4, 15, seed=5, cross_period_boundary="2008-09-01"))
        self.assertEqual(legacy, same)

    def test_slots_alternate_periods_for_two_period_identities(self):
        rows = period_rows()
        sampler = ContrastivePKSampler(rows, 3, 4, 40, seed=5, cross_period_boundary="2008-09-01",
                                       prefer_cross_period=True)
        self.assertEqual(sampler.multi_period, ["A", "D"])
        checked = 0
        for batch in sampler:
            for identity in ("A", "D"):
                slots = [i for i in batch if rows[i]["id"] == identity]
                if slots:
                    periods = [rows[i]["capture_date"] >= "2008-09-01" for i in slots]
                    self.assertEqual(sum(periods), 2)  # K=4: two sessions from each period
                    checked += 1
        self.assertGreater(checked, 10)

    def test_repeat_oversamples_two_period_identities(self):
        rows = period_rows()
        def frequency(repeat):
            sampler = ContrastivePKSampler(rows, 3, 4, 300, seed=5, cross_period_boundary="2008-09-01",
                                           prefer_cross_period=True, cross_period_repeat=repeat)
            seen = [rows[i]["id"] for batch in sampler for i in set(batch)]
            counts = {identity: sum(1 for batch in sampler for i in batch if rows[i]["id"] == identity) / 4
                      for identity in "ABCDEF"}
            return (counts["A"] + counts["D"]) / sum(counts.values()), set(seen)
        base, seen = frequency(1)
        boosted, _ = frequency(2)
        self.assertEqual(seen, set("ABCDEF"))
        self.assertGreater(boosted, base + 0.1)

    def test_resolve_guards(self):
        params = resolve_contrastive(None)
        self.assertEqual((params["cross_period_boundary"], params["prefer_cross_period"], params["cross_period_repeat"]),
                         (None, False, 1))
        for bad in ({"prefer_cross_period": True}, {"cross_period_repeat": 2}, {"cross_period_repeat": 0},
                    {"cross_period_boundary": "2008-13-01"}, {"prefer_cross_period": 1, "cross_period_boundary": "2008-09-01"}):
            with self.assertRaises(ValueError, msg=bad):
                resolve_contrastive(bad)


class CaptureShiftConfigTests(unittest.TestCase):
    def load(self, name):
        return json.loads((CONFIGS / name).read_text(encoding="utf-8"))

    def flat(self, config, prefix=""):
        out = {}
        for key, value in config.items():
            if isinstance(value, dict):
                out.update(self.flat(value, f"{prefix}{key}."))
            else:
                out[prefix + key] = value
        return out

    def test_runs_differ_from_c1v4_only_by_the_planned_keys(self):
        base = self.flat(self.load("C1V4_small_contrastive_align_protocol_v4.json"))
        capture = {"albedo_normalization", "augmentation.albedo_gain", "augmentation.albedo_gamma",
                   "augmentation.blur_p", "augmentation.blur_sigma_px", "augmentation.downscale_p",
                   "augmentation.downscale_factor", "augmentation.normal_noise_p", "augmentation.normal_noise_deg",
                   "augmentation.normal_relief_p", "augmentation.normal_relief_scale", "normal_normalization"}
        period = {"contrastive.cross_period_boundary", "contrastive.prefer_cross_period", "contrastive.cross_period_repeat"}
        allowed = {"C1V4R1": capture, "C1V4R2": capture | period, "C1V4R2B": capture | period | {"seed"}}
        for eid, name in RUNS.items():
            run = self.flat(self.load(name))
            changed = {k for k in base.keys() | run.keys() if base.get(k) != run.get(k)} - {"experiment_id", "output_dir"}
            self.assertEqual(changed, allowed[eid], eid)
            self.assertEqual(run["experiment_id"], eid)
            self.assertEqual(run["albedo_normalization"], "face_median")
            self.assertEqual(run["normal_normalization"], "face_mean_frame")
            self.assertFalse(run["monitor_test"])
            self.assertIsNone(run["test_probe_manifest"])
        r2, r2b = self.load(RUNS["C1V4R2"]), self.load(RUNS["C1V4R2B"])
        self.assertEqual(r2b["seed"], 20261023)
        self.assertEqual({k: v for k, v in r2.items() if k not in ("seed", "experiment_id", "output_dir")},
                         {k: v for k, v in r2b.items() if k not in ("seed", "experiment_id", "output_dir")})

    def test_catalog_entries_and_load_config(self):
        catalog = json.loads((CONFIGS / "catalog.json").read_text(encoding="utf-8"))
        comparison = {"C1V4R1": "C1V4", "C1V4R2": "C1V4", "C1V4R2B": "C1V4R2"}
        for eid, name in RUNS.items():
            entry = next(e for e in catalog["experiments"] if e["experiment_id"] == eid)
            self.assertEqual(entry["config"], name)
            self.assertEqual(hashlib.sha256((CONFIGS / name).read_bytes()).hexdigest(), entry["config_sha256"])
            self.assertEqual(entry["comparison_id"], comparison[eid])
            config = self.load(name)
            for key in ("train_manifest", "validation_gallery_manifest", "validation_probe_manifest", "data_root",
                        "normal_axes_path", "landmarks_csv"):
                config[key] = str((CONFIGS / config[key]).resolve())
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "c.json"
                path.write_text(json.dumps(config))
                resolved = load_config(path)
            self.assertEqual(resolved["augmentation"]["blur_p"], 0.25)
            self.assertEqual(resolved["normal_normalization"], "face_mean_frame")
            without_axes = dict(config, normal_axes_path=None)
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "c.json"
                path.write_text(json.dumps(without_axes))
                with self.assertRaises(ValueError):
                    load_config(path)
            self.assertEqual(resolved["contrastive"]["prefer_cross_period"], eid != "C1V4R1")


if __name__ == "__main__":
    unittest.main()
