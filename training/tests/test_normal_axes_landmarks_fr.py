"""Normal-axis geometry, 5-point landmarks and ONNX FR preprocessing on synthetic fixtures."""
from __future__ import annotations

import csv
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from faceid.fr_albedo import (ARCFACE_TEMPLATE_112, FRModel, _warp_torch, albedo_to_uint8, align_112,
                              alignment_matrix, build_fr_bank, combine_flip, prepare_session, save_fr_bank)
from faceid.landmarks import (CSV_COLUMNS, apply_affine, five_points, load_landmarks, parse_crop_landmarks,
                              session_record, similarity_from_5pt)
from faceid.normal_axes import (ccw_degrees_of_pixel_affine, hflip_input, load_axes, measure_axes,
                                rotate_input, rotate_normal_components, save_axes, validate_axes)

TRAINING = Path(__file__).resolve().parents[1]
MEASURED_PATH = TRAINING.parent / "artifacts/final_selection/normal_axes.json"
# Fallback equals the measured report (80/80 train sessions) so tests run without artifacts.
MEASURED = (load_axes(MEASURED_PATH) if MEASURED_PATH.is_file() else
            {"horizontal_channel": 2, "horizontal_sign": 1, "vertical_channel": 1, "vertical_sign": 1,
             "depth_channel": 0})
ALL_CONVENTIONS = [{"horizontal_channel": h, "horizontal_sign": hs, "vertical_channel": v, "vertical_sign": vs,
                    "depth_channel": 3 - h - v}
                   for h, v in itertools.permutations(range(3), 2) for hs in (1, -1) for vs in (1, -1)]


def sphere(axes: dict, size: int = 64, radius: float = 28.0, center=None, albedo: bool = True) -> torch.Tensor:
    """Decoded unit normals of a sphere facing the camera, stored in `axes` convention; zeros outside."""
    cy, cx = center or ((size - 1) / 2, (size - 1) / 2)
    yy, xx = torch.meshgrid(torch.arange(size, dtype=torch.float64), torch.arange(size, dtype=torch.float64),
                            indexing="ij")
    right, up = (xx - cx) / radius, -(yy - cy) / radius
    inside = right ** 2 + up ** 2 < 1
    depth = torch.sqrt((1 - right ** 2 - up ** 2).clamp_min(0))
    normals = torch.zeros(3, size, size, dtype=torch.float64)
    normals[axes["horizontal_channel"]] = axes["horizontal_sign"] * right
    normals[axes["vertical_channel"]] = axes["vertical_sign"] * up
    normals[axes["depth_channel"]] = depth
    normals = torch.where(inside, normals, 0.0)
    if not albedo:
        return normals.float()
    shade = torch.where(inside, 0.3 + 0.5 * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 200), 0.0)
    return torch.cat([normals, shade.expand(3, -1, -1)]).float()


def interior(size=64, radius=24.0):
    yy, xx = np.mgrid[0:size, 0:size]
    return torch.from_numpy(((xx - (size - 1) / 2) ** 2 + (yy - (size - 1) / 2) ** 2) < radius ** 2)


class NormalAxesTests(unittest.TestCase):
    def test_measured_report_is_a_signed_permutation(self):
        validate_axes(MEASURED)
        for bad in ({**MEASURED, "vertical_channel": MEASURED["horizontal_channel"]},
                    {**MEASURED, "horizontal_sign": 0}):
            with self.assertRaises(ValueError):
                validate_axes(bad)

    def test_flip_leaves_centered_sphere_invariant_in_every_convention(self):
        for axes in ALL_CONVENTIONS:
            x = sphere(axes)
            torch.testing.assert_close(hflip_input(x, axes), x, atol=1e-6, rtol=0)
            torch.testing.assert_close(hflip_input(hflip_input(x, axes), axes), x)

    def test_wrong_flip_breaks_sphere_symmetry(self):
        x = sphere(MEASURED)
        wrong = x.flip(-1).clone()
        wrong[MEASURED["vertical_channel"]] *= -1
        self.assertGreater(float((wrong - x).abs().max()), 0.5)
        self.assertGreater(float((x.flip(-1) - x).abs().max()), 0.5)  # mirror without negation is wrong too

    def test_flip_negates_horizontal_on_image_left_after_mirror(self):
        h, hs = MEASURED["horizontal_channel"], MEASURED["horizontal_sign"]
        plane = torch.zeros(6, 8, 8)
        plane[h] = hs * 0.6  # every pixel points image-right
        plane[MEASURED["depth_channel"]] = 0.8
        flipped = hflip_input(plane, MEASURED)
        self.assertTrue(bool((hs * flipped[h] < 0).all()))  # now points image-left
        torch.testing.assert_close(flipped[3:], plane[3:].flip(-1))

    def test_rotation_leaves_centered_sphere_invariant(self):
        mask = interior()
        for axes in (MEASURED, ALL_CONVENTIONS[5], ALL_CONVENTIONS[-1]):
            x = sphere(axes)
            for degrees in (10.0, -7.5, 37.0, 90.0):
                rotated = rotate_input(x, degrees, axes)
                torch.testing.assert_close(rotated[:, mask], x[:, mask], atol=0.03, rtol=0)
                lengths = torch.linalg.vector_norm(rotated[:3], dim=0)
                valid = lengths > 0
                torch.testing.assert_close(lengths[valid], torch.ones_like(lengths[valid]), atol=1e-5, rtol=0)

    def test_rotation_with_wrong_vector_direction_is_detected(self):
        x, mask = sphere(MEASURED), interior()
        wrong = rotate_input(x, 30.0, MEASURED)
        wrong[:3] = rotate_normal_components(wrong[:3], -60.0, MEASURED)  # net -30 deg on vectors only
        self.assertGreater(float((wrong[:, mask] - x[:, mask]).abs().max()), 0.2)

    def test_rotation_direction_is_counter_clockwise_on_screen(self):
        h, v, d = (MEASURED[k] for k in ("horizontal_channel", "vertical_channel", "depth_channel"))
        x = torch.zeros(6, 33, 33)
        x[h], x[d] = MEASURED["horizontal_sign"] * 0.6, 0.8  # uniform normals pointing image-right
        x[3:, 16, 26] = 1.0  # albedo dot to the right of the center
        rotated = rotate_input(x, 90.0, MEASURED)
        y, xx = divmod(int(rotated[3].argmax()), 33)
        self.assertEqual((y, xx), (6, 16))  # dot moved above the center
        center = rotated[:3, 10:23, 10:23]
        torch.testing.assert_close(MEASURED["vertical_sign"] * center[v], torch.full_like(center[v], 0.6), atol=1e-5, rtol=0)
        torch.testing.assert_close(center[h], torch.zeros_like(center[h]), atol=1e-5, rtol=0)

    def test_rotation_keeps_invalid_pixels_zero_and_batches(self):
        x = sphere(MEASURED)
        outside = ~interior(radius=29.5)
        rotated = rotate_input(x, 12.0, MEASURED)
        self.assertEqual(float(rotated[:, outside].abs().max()), 0.0)
        batch = torch.stack([x, hflip_input(x, MEASURED)])
        together = rotate_input(batch, torch.tensor([5.0, -9.0]), MEASURED)
        torch.testing.assert_close(together[0], rotate_input(x, 5.0, MEASURED))
        torch.testing.assert_close(together[1], rotate_input(batch[1], -9.0, MEASURED))
        torch.testing.assert_close(hflip_input(batch, MEASURED)[1], x, atol=1e-6, rtol=0)

    def test_ccw_angle_of_pixel_affine(self):
        angle = np.radians(20.0)  # y-down matrix [[c, s], [-s, c]] turns CCW on screen
        matrix = np.array([[np.cos(angle), np.sin(angle), 0], [-np.sin(angle), np.cos(angle), 0]])
        self.assertAlmostEqual(ccw_degrees_of_pixel_affine(matrix), 20.0)

    def test_measure_axes_recovers_synthetic_conventions(self):
        for axes in (MEASURED, {"horizontal_channel": 1, "horizontal_sign": -1, "vertical_channel": 0,
                                "vertical_sign": -1, "depth_channel": 2}):
            with tempfile.TemporaryDirectory() as tmp:
                rows = []
                for i in range(4):
                    session = Path(tmp) / f"id{i}" / "s"
                    session.mkdir(parents=True)
                    center = (60 + 3 * i, 58 - 2 * i)
                    normals = sphere(axes, size=120, radius=45, center=center, albedo=False).numpy()
                    encoded = ((normals + 1) / 2).transpose(1, 2, 0)
                    encoded[np.linalg.norm(normals, axis=0) == 0] = [1.0, 0.5, 0.5]  # flat background
                    np.save(session / "normal_map_new_crop.exr.npy", encoded.astype(np.float32))
                    lines = ["Crop box: 0,0,120,120"] + [f"Landmark {k}: {int(center[1] + 30 * np.cos(t))},"
                                                         f"{int(center[0] + 30 * np.sin(t))}"
                                                         for k, t in enumerate(np.linspace(0, 6.28, 40))]
                    (session / "face_mesh_landmarks_crop.txt").write_text("\n".join(lines))
                    rows.append({"id": f"id{i}", "session": "s", "normal_path": f"id{i}/s/normal_map_new_crop.exr.npy"})
                report = measure_axes(rows, tmp, max_sessions=10)
                self.assertEqual(validate_axes(report), validate_axes(axes))
                self.assertEqual((report["sessions_measured"], report["agreement"]), (4, 1.0))
                save_axes(report, Path(tmp) / "axes.json")
                self.assertEqual(validate_axes(load_axes(Path(tmp) / "axes.json")), validate_axes(axes))


def mesh_file(path: Path, box=(10, 20, 110, 140), swap_eyes=False, count=478):
    points = {i: (50.0, 60.0) for i in range(count)}
    left_eye, right_eye = ((30, 50), (40, 52)), ((60, 52), (70, 50))
    if swap_eyes:
        left_eye, right_eye = right_eye, left_eye
    for idx, point in zip((33, 133, 362, 263), (*left_eye, *right_eye)):
        points[idx] = point
    points.update({1: (50, 70), 61: (65, 90) if swap_eyes else (38, 90), 291: (38, 90) if swap_eyes else (62, 90)})
    lines = [f"Crop box: {box[0]},{box[1]},{box[2]},{box[3]}"] + [f"Landmark {i}: {int(x)},{int(y)}"
                                                                for i, (x, y) in points.items()]
    path.write_text("\n".join(lines))


class LandmarkTests(unittest.TestCase):
    def test_five_points_assign_left_right_by_x(self):
        with tempfile.TemporaryDirectory() as tmp:
            for swap in (False, True):
                mesh_file(Path(tmp) / "face_mesh_landmarks_crop.txt", swap_eyes=swap)
                box, points = parse_crop_landmarks(Path(tmp) / "face_mesh_landmarks_crop.txt")
                self.assertEqual(box, (10, 20, 110, 140))
                five = five_points(points)
                np.testing.assert_allclose(five, [[35, 51], [65, 51], [50, 70], [38, 90], [62 if not swap else 65, 90]])
                self.assertLess(five[0, 0], five[1, 0])
                self.assertLess(five[3, 0], five[4, 0])

    def test_session_record_statuses_and_csv_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cases = {"ok": ((10, 20, 110, 140), (120, 100, 3)), "size_mismatch": ((10, 20, 110, 140), (100, 100, 3)),
                     "out_of_crop": ((10, 20, 70, 140), (120, 60, 3)), "missing": (None, (120, 100, 3))}
            records = []
            for status, (box, shape) in cases.items():
                session = tmp / status
                session.mkdir()
                if box:
                    mesh_file(session / "face_mesh_landmarks_crop.txt", box=box)
                record = {**session_record(session, shape), "id": status, "session": "s"}
                self.assertEqual(record["status"], status)
                records.append(record)
            self.assertEqual(session_record(tmp / "ok", None)["status"], "missing")
            with (tmp / "lm.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                writer.writerows(records)
            loaded = load_landmarks(tmp / "lm.csv")
            np.testing.assert_allclose(loaded[("ok", "s")]["points"][0], [35, 51])
            self.assertIsNone(loaded[("missing", "s")]["points"])
            self.assertEqual(loaded[("ok", "s")]["width"], 100)

    def test_umeyama_recovers_similarity_without_reflection(self):
        rng = np.random.default_rng(0)
        src = rng.uniform(0, 200, (5, 2))
        angle, scale = np.radians(17), 0.6
        linear = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        dst = src @ linear.T + [12, -7]
        matrix = similarity_from_5pt(src, dst)
        np.testing.assert_allclose(matrix, np.hstack([linear, [[12], [-7]]]), atol=1e-9)
        mirrored = similarity_from_5pt(src, src * [-1, 1])
        self.assertGreater(np.linalg.det(mirrored[:, :2]), 0)
        try:
            from skimage.transform import SimilarityTransform
        except ImportError:
            return
        noisy = dst + rng.normal(0, 2, dst.shape)
        if hasattr(SimilarityTransform, "from_estimate"):
            reference = SimilarityTransform.from_estimate(src, noisy)
        else:
            reference = SimilarityTransform()
            reference.estimate(src, noisy)
        np.testing.assert_allclose(similarity_from_5pt(src, noisy), reference.params[:2], atol=1e-8)


class FakeSession:
    def run(self, _, feeds):
        blob = next(iter(feeds.values()))
        self.last = blob
        # Embedding = per-channel mean plus left/right column asymmetry (detects mirroring).
        mean = blob.mean(axis=(2, 3))
        asym = blob[:, 0, :, :56].mean(axis=(1, 2)) - blob[:, 0, :, 56:].mean(axis=(1, 2))
        return [np.concatenate([mean, asym[:, None], np.ones((len(blob), 1))], axis=1)]


def fake_model(swap_rb=True) -> FRModel:
    model = FRModel.__new__(FRModel)
    model.session, model.input_name, model.swap_rb = FakeSession(), "input", swap_rb
    model.path, model.sha256, model.providers = Path("fake.onnx"), "0" * 64, ["CPUExecutionProvider"]
    return model


class FRAlbedoTests(unittest.TestCase):
    def test_import_does_not_require_onnxruntime(self):
        code = ("import sys, builtins; real = builtins.__import__\n"
                "def guard(name, *a, **k):\n"
                "    if name.split('.')[0] in {'onnxruntime', 'cv2'}: raise ImportError(name)\n"
                "    return real(name, *a, **k)\n"
                "builtins.__import__ = guard\n"
                "import faceid.fr_albedo as f, numpy as np\n"
                "img = f.align_112(np.zeros((50, 40, 3), np.uint8), None)\n"
                "print('onnxruntime' in sys.modules, img.shape)")
        result = subprocess.run([sys.executable, "-c", code], cwd=TRAINING, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "False (112, 112, 3)")

    def test_albedo_scaling_uses_valid_99th_percentile(self):
        albedo = np.tile(np.linspace(0, 2, 100, dtype=np.float32).reshape(10, 10, 1), (1, 1, 3))
        mask = np.ones((10, 10), bool)
        mask[0, :5] = False
        image = albedo_to_uint8(albedo, mask)
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue((image[..., 0] == image[..., 2]).all())
        self.assertEqual(int(image[0, :5].max()), 0)
        scale = np.percentile(albedo[..., 0][mask], 99)
        self.assertEqual(int(image[5, 5, 0]), int(round(min(albedo[5, 5, 0] / scale, 1) * 255)))
        self.assertEqual(int(image[9, 9, 0]), 255)

    def test_alignment_maps_landmarks_onto_template(self):
        points = np.array([[70.0, 90], [130, 88], [101, 125], [78, 160], [124, 158]])
        image = np.zeros((220, 200, 3), np.uint8)
        for x, y in points:
            image[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2] = 255
        aligned = align_112(image, points, backend="torch")
        matrix, flag = alignment_matrix(image.shape, points)
        self.assertTrue(flag)
        mapped = apply_affine(matrix, points)
        np.testing.assert_allclose(mapped, ARCFACE_TEMPLATE_112, atol=3.0)
        for x, y in mapped:
            self.assertGreater(int(aligned[int(round(y)), int(round(x)), 0]), 100)
        fallback, flag = alignment_matrix(image.shape, None)
        self.assertFalse(flag)
        np.testing.assert_allclose(apply_affine(fallback, [[99.5, 109.5]]), [[55.5, 55.5]])

    def test_torch_warp_matches_cv2(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("cv2 unavailable")
        rng = np.random.default_rng(1)
        image = rng.integers(0, 256, (90, 80, 3), dtype=np.uint8)
        matrix = similarity_from_5pt(ARCFACE_TEMPLATE_112 * 0.8 + [5, 9], ARCFACE_TEMPLATE_112)
        expected = cv2.warpAffine(image, matrix, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0)
        difference = np.abs(_warp_torch(image, matrix, 112).astype(int) - expected.astype(int))
        self.assertLessEqual(int(np.percentile(difference[8:-8, 8:-8], 99)), 2)

    def test_model_preprocessing_and_flip_pair(self):
        model = fake_model()
        batch = np.zeros((2, 112, 112, 3), np.uint8)
        batch[0, :, :, 0] = 255  # blue in BGR
        batch[1, :, :56, :] = 255  # bright left half
        plain, flipped = model.embed_pair(batch)
        blob = model.session.last
        self.assertEqual(blob.shape, (2, 3, 112, 112))
        self.assertAlmostEqual(float(blob[0, 2].mean()), 1.0)  # blue moved to the last (RGB) channel
        self.assertAlmostEqual(float(blob[0, 0].mean()), -1.0)
        np.testing.assert_allclose(np.linalg.norm(plain, axis=1), 1, atol=1e-6)
        self.assertGreater(plain[1, 3], 0)
        self.assertLess(flipped[1, 3], 0)
        np.testing.assert_allclose(model.embed(batch, flip_tta=True), combine_flip(plain, flipped))

    def test_bank_build_and_save_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, landmarks = [], {}
            for i, (identity, session) in enumerate([("a", "2008-01-01_1"), ("a", "2008-02-01_1"), ("b", "2008-01-01_2")]):
                folder = root / identity / session
                folder.mkdir(parents=True)
                normal = np.zeros((120, 100, 3), np.float32)
                normal[...] = [1.0, 0.5, 0.5]
                np.save(folder / "n.npy", normal)
                np.save(folder / "a.npy", np.full((120, 100, 3), 0.2 + 0.1 * i, np.float32))
                rows.append({"id": identity, "session": session, "normal_path": f"{identity}/{session}/n.npy",
                             "albedo_path": f"{identity}/{session}/a.npy", "capture_date": session[:10]})
                if i != 2:
                    landmarks[(identity, session)] = {"status": "ok", "points": ARCFACE_TEMPLATE_112 * 0.9 + [3, 4]}
            bank = build_fr_bank({"validation_gallery": rows[:2], "validation_probe": rows[2:]}, root, landmarks,
                                 fake_model(), batch_size=2, source_name="fake")
            self.assertEqual(bank["meta"]["landmark_fallback_counts"], {"validation_gallery": 0, "validation_probe": 1})
            self.assertEqual(bank["meta"]["kind"], "fr_onnx")
            image, aligned, _ = prepare_session(np.load(root / rows[2]["albedo_path"]), None, None)
            self.assertFalse(aligned)
            path = save_fr_bank(bank, root / "bank.npz")
            with np.load(path, allow_pickle=False) as stored:
                self.assertEqual(set(stored.files) >= {"meta", "validation_gallery_emb", "validation_gallery_emb_flip",
                                                       "validation_probe_ids", "validation_probe_dates"}, True)
                meta = json.loads(str(stored["meta"]))
                self.assertEqual(meta["bank_format"], "faceid_embedding_bank_v1")
                self.assertEqual(stored["validation_gallery_dates"].tolist(), ["2008-01-01", "2008-02-01"])


if __name__ == "__main__":
    unittest.main()
