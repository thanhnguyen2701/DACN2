"""Deterministic preprocessing for Photoface stored normal and albedo arrays.

Normal channels remain in their stored order; which channel is image-horizontal
or vertical is measured (faceid.normal_axes), never assumed here. The validity
mask only describes usable vectors, not a segmented face foreground.

Variants: "resize_pad_v1" (masked resize + center pad, the original pipeline)
and "landmark_align_v1" (eye-centre similarity warp; in-plane normal components
rotate with the image). Train-only augmentation lives in faceid.augment; no
ImageNet normalization or albedo clipping is applied.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

PREPROCESS_VARIANTS = {"resize_pad_v1": "photoface_masked_vectors_v1",
                       "landmark_align_v1": "photoface_landmark_align_v1",
                       # FR-native input (faceid.fr_finetune.prepare_pair): ArcFace five-point template at 112 px,
                       # rotated unit normals + gray albedo / p99 in [0, 1] (3 copies); centre crop without landmarks.
                       "arcface112_v1": "fr_arcface112_gray_p99_v1"}
# Variants that read the five-point landmark table (and rotate normals with the measured axes).
LANDMARK_VARIANTS = frozenset({"landmark_align_v1", "arcface112_v1"})
FR_SIZE = 112
PREPROCESS_VERSION = PREPROCESS_VARIANTS["resize_pad_v1"]
KNOWN_PREPROCESS_VERSIONS = frozenset(PREPROCESS_VARIANTS.values())
# Eye centres land here in the square output frame (fractions of image_size).
ALIGN_EYE_X, ALIGN_EYE_Y = (0.35, 0.65), 0.40
# Per-image albedo brightness normalization: scale so the median of valid albedo inside the
# face box (fractions y0, y1, x0, x1 of the aligned frame) equals the train-split median
# measured on 300 aligned train sessions (p5 0.255, p50 0.3776, p95 0.729; 2026-10-26).
ALBEDO_NORMALIZATIONS = (None, "face_median")
ALBEDO_FACE_BOX = (0.30, 0.85, 0.25, 0.75)
ALBEDO_FACE_MEDIAN_TARGET = 0.3776
# Per-image normal-frame normalization (C1V4R1, 2026-12-03): the mean face normal of the two capture periods differs
# by ~32 deg (12/2007-6/2008 vs 6/2009-2/2010; within-period session spread ~9-10 deg), a calibration/frame shift.
# "face_mean_frame" rotates every normal of an image by the minimal rotation taking the mean valid normal inside
# ALBEDO_FACE_BOX onto the viewer (+depth) axis. Deterministic, per image, train and evaluation alike.
NORMAL_NORMALIZATIONS = (None, "face_mean_frame")
NORMAL_MIN_NORM = 0.98
NORMAL_MAX_NORM = 1.02


def preprocess_version_for(config: dict) -> str:
    """Checkpoint version string implied by a config (legacy configs: resize_pad_v1)."""
    variant = config.get("preprocess_variant") or "resize_pad_v1"
    if variant not in PREPROCESS_VARIANTS:
        raise ValueError(f"preprocess_variant must be one of {sorted(PREPROCESS_VARIANTS)}")
    return PREPROCESS_VARIANTS[variant]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "session", "normal_path", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest {path} requires columns {sorted(required)}")
        rows = []
        keys = set()
        for row in reader:
            row = {key: (value or "").strip() for key, value in row.items()}
            if not row["id"] or not row["session"] or not row["normal_path"]:
                raise ValueError(f"Empty identity/session/normal path in {path}")
            key = (row["id"], row["session"])
            if key in keys:
                raise ValueError(f"Duplicate session {key} in {path}")
            keys.add(key)
            row["label"] = int(row["label"]) if row["label"] else -1
            row["capture_date"] = row.get("capture_date") or row["session"][:10]
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def resolve_sample_path(data_root: str | Path, relative: str) -> Path:
    root = Path(data_root).resolve()
    path = (root / relative.replace("\\", "/")).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Sample path escapes data root: {relative}")
    return path


def _array3(array: np.ndarray, name: str) -> torch.Tensor:
    array = np.asarray(array)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape H x W x 3, got {array.shape}")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must be numeric")
    return torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).permute(2, 0, 1)


def decode_normals(array: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode signed components and reject nonfinite/nonusable vectors."""
    encoded = _array3(array, "normal")
    vectors = 2.0 * encoded - 1.0
    lengths = torch.linalg.vector_norm(vectors, dim=0)
    mask = (torch.isfinite(vectors).all(dim=0)
            & (encoded >= -1e-5).all(dim=0) & (encoded <= 1 + 1e-5).all(dim=0)
            & (lengths >= NORMAL_MIN_NORM)
            & (lengths <= NORMAL_MAX_NORM))
    safe = torch.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0)
    vectors = torch.where(mask.unsqueeze(0), safe / lengths.clamp_min(1e-8), 0.0)
    return vectors, mask


def masked_resize(values: torch.Tensor, mask: torch.Tensor, image_size: int,
                  renormalize: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize weighted valid pixels with bilinear interpolation, then center pad."""
    if values.ndim != 3 or mask.shape != values.shape[1:]:
        raise ValueError("Expected CHW values and matching HW validity mask")
    if image_size < 8:
        raise ValueError("image_size must be at least 8")
    h, w = mask.shape
    scale = image_size / max(h, w)
    target = (max(1, round(h * scale)), max(1, round(w * scale)))
    weights = mask.float()[None, None]
    numerator = F.interpolate(torch.where(mask.unsqueeze(0), values, 0.0)[None], size=target,
                              mode="bilinear", align_corners=False)[0]
    denominator = F.interpolate(weights, size=target, mode="bilinear",
                                align_corners=False)[0, 0]
    valid = denominator > 1e-6
    resized = numerator / denominator.clamp_min(1e-6)
    if renormalize:
        lengths = torch.linalg.vector_norm(resized, dim=0)
        valid &= torch.isfinite(lengths) & (lengths > 1e-6)
        resized = resized / lengths.clamp_min(1e-6)
    resized = torch.where(valid.unsqueeze(0), resized, 0.0)
    pad_h, pad_w = image_size - target[0], image_size - target[1]
    padding = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
    return F.pad(resized, padding), F.pad(valid, padding)


def masked_grid_sample(values: torch.Tensor, mask: torch.Tensor, grid: torch.Tensor,
                       renormalize: bool = False, min_weight: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Weight-normalized bilinear sampling of valid pixels; grid is 1 x h x w x 2 (align_corners=False)."""
    if values.ndim != 3 or mask.shape != values.shape[1:]:
        raise ValueError("Expected CHW values and matching HW validity mask")
    grid = grid.to(values.dtype)
    numerator = F.grid_sample(torch.where(mask.unsqueeze(0), values, 0.0)[None], grid, mode="bilinear",
                              padding_mode="zeros", align_corners=False)[0]
    denominator = F.grid_sample(mask.to(values.dtype)[None, None], grid, mode="bilinear",
                                padding_mode="zeros", align_corners=False)[0, 0]
    valid = denominator > min_weight
    sampled = numerator / denominator.clamp_min(1e-6)
    if renormalize:
        lengths = sampled.square().sum(dim=0).sqrt()  # faster on CPU than a dim-0 linalg norm
        valid &= torch.isfinite(lengths) & (lengths > 1e-6)
        sampled = sampled / lengths.clamp_min(1e-6)
    return torch.where(valid.unsqueeze(0), sampled, 0.0), valid


def axes_geometry(axes: dict) -> dict:
    """The five signed-permutation keys of a measured normal-axes report."""
    keys = ("horizontal_channel", "horizontal_sign", "vertical_channel", "vertical_sign", "depth_channel")
    if not isinstance(axes, dict) or any(key not in axes for key in keys):
        raise ValueError(f"Normal axes report requires {list(keys)}")
    geometry = {key: int(axes[key]) for key in keys}
    if sorted(geometry[key] for key in keys if key.endswith("_channel")) != [0, 1, 2]:
        raise ValueError("Normal axes channels must be a permutation of 0..2")
    if geometry["horizontal_sign"] not in (-1, 1) or geometry["vertical_sign"] not in (-1, 1):
        raise ValueError("Normal axes signs must be +1 or -1")
    return geometry


def rotate_inplane_normals(vectors: torch.Tensor, rotation: complex, axes: dict) -> torch.Tensor:
    """Rotate in-plane normal components by the unit complex `rotation`, expressed in
    x-right/y-down pixel axes (the same matrix that moved the pixels)."""
    geometry = axes_geometry(axes)
    hc, vc = geometry["horizontal_channel"], geometry["vertical_channel"]
    hs, vs = geometry["horizontal_sign"], geometry["vertical_sign"]
    c, s = float(rotation.real), float(rotation.imag)
    right, down = hs * vectors[hc], -vs * vectors[vc]  # sign*channel points image-up; y points down
    result = vectors.clone()
    result[hc] = hs * (c * right - s * down)
    result[vc] = -vs * (s * right + c * down)
    return result


def alignment_grid(eyes, source_hw: tuple[int, int], image_size: int) -> tuple[torch.Tensor, complex]:
    """Sampling grid of the eye-centre similarity dst = a * src + b and its unit rotation a/|a|.

    eyes: [[image-left x, y], [image-right x, y]] in NPY pixels, origin at the
    top-left pixel centre (faceid.landmarks convention). Targets: ALIGN_EYE_X/Y.
    """
    eyes = np.asarray(eyes, dtype=np.float64)
    if eyes.shape != (2, 2) or not np.isfinite(eyes).all():
        raise ValueError("Alignment needs two finite eye centres")
    # Continuous edge coordinates: pixel i spans [i, i + 1).
    s1, s2 = complex(*(eyes[0] + 0.5)), complex(*(eyes[1] + 0.5))
    if abs(s2 - s1) < 2 or s2.real <= s1.real:
        raise ValueError("Alignment needs distinct eyes ordered image-left then image-right")
    d1 = complex(ALIGN_EYE_X[0] * image_size, ALIGN_EYE_Y * image_size)
    d2 = complex(ALIGN_EYE_X[1] * image_size, ALIGN_EYE_Y * image_size)
    a = (d2 - d1) / (s2 - s1)
    centers = np.arange(image_size, dtype=np.float64) + 0.5
    u, v = np.meshgrid(centers, centers, indexing="xy")
    source = (u + 1j * v - d1) / a + s1
    h, w = source_hw
    grid = np.stack([2 * source.real / w - 1, 2 * source.imag / h - 1], axis=-1)[None]
    return torch.from_numpy(grid.astype(np.float32)), a / abs(a)


def preprocess_arrays(normal: np.ndarray, albedo: np.ndarray | None,
                      image_size: int, modality: str = "normal_albedo", *,
                      eyes=None, axes: dict | None = None) -> torch.Tensor:
    """resize_pad_v1 when eyes is None; otherwise landmark_align_v1 with measured axes."""
    if modality not in {"normal", "albedo", "normal_albedo"}:
        raise ValueError(f"Unsupported modality: {modality}")
    normals, mask = decode_normals(normal)
    if not mask.any():
        raise ValueError("Normal map has no usable finite vectors")
    if eyes is None:
        def geometry(values, valid, renormalize):
            return masked_resize(values, valid, image_size, renormalize=renormalize)[0]
    else:
        if image_size < 8:
            raise ValueError("image_size must be at least 8")
        if modality != "albedo" and axes is None:
            raise ValueError("Landmark alignment rotates normals and requires a measured axes report")
        grid, rotation = alignment_grid(eyes, tuple(mask.shape), image_size)

        def geometry(values, valid, renormalize):
            warped, kept = masked_grid_sample(values, valid, grid, renormalize=renormalize)
            if renormalize:
                warped = torch.where(kept.unsqueeze(0), rotate_inplane_normals(warped, rotation, axes), 0.0)
            return warped
    channels = []
    if modality in {"normal", "normal_albedo"}:
        channels.append(geometry(normals, mask, True))
    if modality in {"albedo", "normal_albedo"}:
        if albedo is None:
            raise ValueError(f"{modality} requires an albedo map")
        colors = _array3(albedo, "albedo")
        if colors.shape != normals.shape:
            raise ValueError("Albedo and normal maps must have matching shape")
        color_mask = mask & torch.isfinite(colors).all(dim=0)
        if not color_mask.any():
            raise ValueError("Albedo map has no usable finite pixels")
        colors = torch.nan_to_num(colors, nan=0.0, posinf=0.0, neginf=0.0)
        channels.append(geometry(colors, color_mask, False))
    result = torch.cat(channels, dim=0)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite preprocessed input")
    if eyes is not None and not bool(result.abs().sum()):
        raise ValueError("Landmark alignment left no valid pixels")
    return result


def normalize_albedo_brightness(albedo: torch.Tensor) -> torch.Tensor:
    """Scale a C x H x W albedo so its valid face-box median equals ALBEDO_FACE_MEDIAN_TARGET.

    Valid means positive (masked/padded pixels are exactly zero). Falls back to every valid
    pixel when the box holds fewer than 16, and leaves an all-invalid map unchanged.
    """
    h, w = albedo.shape[-2:]
    y0, y1, x0, x1 = ALBEDO_FACE_BOX
    gray = albedo[0]
    box = gray[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    values = box[box > 0]
    if values.numel() < 16:
        values = gray[gray > 0]
    if values.numel() == 0:
        return albedo
    return albedo * (ALBEDO_FACE_MEDIAN_TARGET / float(values.median().clamp_min(1e-4)))


def apply_albedo_normalization(inputs: torch.Tensor, modality: str, method: str | None) -> torch.Tensor:
    """Normalize the albedo channels of a preprocessed tensor in place of their position."""
    if method is None or modality == "normal":
        return inputs
    if method not in ALBEDO_NORMALIZATIONS:
        raise ValueError(f"albedo_normalization must be one of {ALBEDO_NORMALIZATIONS}")
    if modality == "albedo":
        return normalize_albedo_brightness(inputs)
    return torch.cat([inputs[:3], normalize_albedo_brightness(inputs[3:])], dim=0)


def canonicalize_normal_frame(normals: torch.Tensor, depth_channel: int) -> torch.Tensor:
    """Rotate a 3 x H x W unit-normal map so the mean valid normal of the face box points along +depth.

    Uses the minimal (Rodrigues) rotation; invalid (zero) pixels stay zero and unit normals stay unit.
    Leaves the map unchanged when the face box has fewer than 16 valid pixels or the mean is degenerate.
    """
    h, w = normals.shape[-2:]
    y0, y1, x0, x1 = ALBEDO_FACE_BOX
    box = normals[:, int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    valid = box.square().sum(0).sqrt() > 0.5
    if int(valid.sum()) < 16:
        return normals
    mean = box[:, valid].double().mean(1)
    if float(mean.norm()) < 1e-6:
        return normals
    m = mean / mean.norm()
    f = torch.zeros(3, dtype=torch.float64)
    f[depth_channel] = 1.0
    v, c = torch.linalg.cross(m, f), float(m @ f)
    s = float(v.norm())
    if s < 1e-9:
        if c > 0:
            return normals
        # Opposite directions: rotate 180 deg about any axis orthogonal to f.
        axis = torch.zeros(3, dtype=torch.float64)
        axis[(depth_channel + 1) % 3] = 1.0
        rotation = 2 * torch.outer(axis, axis) - torch.eye(3, dtype=torch.float64)
    else:
        k = torch.tensor([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=torch.float64)
        rotation = torch.eye(3, dtype=torch.float64) + k + k @ k * ((1 - c) / s ** 2)
    valid_all = normals.square().sum(0, keepdim=True).sqrt() > 0.5
    rotated = torch.einsum("ij,jhw->ihw", rotation.to(normals.dtype), normals)
    return torch.where(valid_all, rotated, torch.zeros_like(rotated))


def apply_normal_normalization(inputs: torch.Tensor, modality: str, method: str | None,
                               axes: dict | None) -> torch.Tensor:
    """Normalize the normal channels of a preprocessed tensor (no-op for albedo-only inputs)."""
    if method is None or modality == "albedo":
        return inputs
    if method not in NORMAL_NORMALIZATIONS:
        raise ValueError(f"normal_normalization must be one of {NORMAL_NORMALIZATIONS}")
    if axes is None:
        raise ValueError("normal_normalization needs the measured normal axes report (depth channel)")
    normals = canonicalize_normal_frame(inputs[:3], axes_geometry(axes)["depth_channel"])
    return normals if modality == "normal" else torch.cat([normals, inputs[3:]], dim=0)


def load_input(normal_path: str | Path, albedo_path: str | Path | None,
               image_size: int, modality: str, *, eyes=None, axes: dict | None = None) -> torch.Tensor:
    normal = np.load(normal_path, allow_pickle=False)
    albedo = np.load(albedo_path, allow_pickle=False) if albedo_path is not None else None
    return preprocess_arrays(normal, albedo, image_size, modality, eyes=eyes, axes=axes)


def dataset_options(config: dict, *, train: bool = False, landmarks: dict | None = None,
                    axes: dict | None = None, landmarks_csv: str | Path | None = None,
                    axes_path: str | Path | None = None) -> dict:
    """FaceDataset keyword arguments for a (checkpoint) config; augmentation only when train=True.

    Explicit landmarks/axes (e.g. checkpoint["normal_axes"]) or relocated paths
    override the config paths, which may point to another machine.
    """
    variant = config.get("preprocess_variant") or "resize_pad_v1"
    preprocess_version_for({"preprocess_variant": variant})
    augmentation = config.get("augmentation") if train else None
    # Albedo-only alignment also runs on the fused tensor (normals are rotated before slicing).
    needs_axes = variant in LANDMARK_VARIANTS
    if augmentation is not None:
        from .augment import augmentation_needs_axes, resolve_augmentation
        augmentation = resolve_augmentation(augmentation)
        needs_axes |= augmentation["enabled"] and augmentation_needs_axes(augmentation)
    if axes is None and needs_axes:
        path = axes_path or config.get("normal_axes_path")
        if not path:
            raise ValueError("This preprocessing/augmentation needs normal_axes_path (measured axes report)")
        from .normal_axes import load_axes
        axes = load_axes(path)
    landmarks = landmarks if variant in LANDMARK_VARIANTS else None
    if variant in LANDMARK_VARIANTS and landmarks is None:
        path = landmarks_csv or config.get("landmarks_csv")
        if not path:
            raise ValueError(f"{variant} needs landmarks_csv")
        from .landmarks import load_landmarks
        landmarks = load_landmarks(path)
    options = {"preprocess_variant": variant, "landmarks": landmarks, "axes": axes, "augmentation": augmentation,
               "albedo_normalization": config.get("albedo_normalization")}
    if config.get("normal_normalization") is not None:  # key only when used: older callers keep their kwargs
        options["normal_normalization"] = config["normal_normalization"]
    return options


class FaceDataset(Dataset):
    """Manifest dataset. Geometry follows preprocess_variant; augmentation is train-only.

    With augmentation every item is addressed by an (index, sample_seed) key from
    faceid.augment.SeededBatchSampler, so each draw depends only on that key and
    not on DataLoader worker count, worker order or global RNG state.
    """

    def __init__(self, manifest: str | Path, data_root: str | Path,
                 image_size: int, modality: str, *, preprocess_variant: str = "resize_pad_v1",
                 landmarks: dict | None = None, axes: dict | None = None,
                 augmentation: dict | None = None, albedo_normalization: str | None = None,
                 normal_normalization: str | None = None):
        if albedo_normalization not in ALBEDO_NORMALIZATIONS:
            raise ValueError(f"albedo_normalization must be one of {ALBEDO_NORMALIZATIONS}")
        if normal_normalization not in NORMAL_NORMALIZATIONS:
            raise ValueError(f"normal_normalization must be one of {NORMAL_NORMALIZATIONS}")
        if normal_normalization is not None and axes is None:
            raise ValueError("normal_normalization needs the measured normal axes report")
        self.albedo_normalization, self.normal_normalization = albedo_normalization, normal_normalization
        self.rows = read_manifest(manifest)
        self.data_root = Path(data_root).resolve()
        self.image_size = image_size
        self.modality = modality
        self.preprocess_variant = preprocess_variant
        self.preprocess_version = preprocess_version_for({"preprocess_variant": preprocess_variant})
        self.axes = axes_geometry(axes) if axes is not None else None
        self.eyes, self.expected_hw = [None] * len(self.rows), [None] * len(self.rows)
        self.alignment_summary = None
        self.fr_records = None
        if preprocess_variant == "landmark_align_v1":
            self._prepare_alignment(landmarks)
        elif preprocess_variant == "arcface112_v1":
            self._prepare_fr_alignment(landmarks)
        self.augmentation = None
        if augmentation is not None:
            from .augment import augmentation_needs_axes, resolve_augmentation
            params = resolve_augmentation(augmentation)
            if params["enabled"]:
                # Single-modality runs augment the full normal+albedo tensor, then keep one branch
                # (see __getitem__), so geometry and validity match the fused recipe exactly.
                if augmentation_needs_axes(params) and self.axes is None:
                    raise ValueError("Flip/rotation augmentation requires a measured normal axes report")
                self.augmentation = params

    def _prepare_alignment(self, landmarks: dict | None):
        if landmarks is None:
            raise ValueError("landmark_align_v1 requires a landmark table (faceid.landmarks.load_landmarks)")
        if self.axes is None:
            # Albedo-only runs still align through the fused tensor (see __getitem__), which rotates normals.
            raise ValueError("landmark_align_v1 rotates normals and requires a measured axes report")
        from .landmarks import record_points
        absent = [(row["id"], row["session"]) for row in self.rows if (row["id"], row["session"]) not in landmarks]
        if absent:
            raise ValueError(f"{len(absent)} manifest sessions are absent from the landmark table, e.g. {absent[0]}")
        fallback = {}
        for index, row in enumerate(self.rows):
            record = landmarks[(row["id"], row["session"])]
            points = record.get("points")
            points = record_points(record) if points is None else points
            if record.get("status") == "ok" and points is not None:
                self.eyes[index] = np.asarray(points, dtype=np.float64)[:2]
                if record.get("width") and record.get("height"):
                    self.expected_hw[index] = (int(record["height"]), int(record["width"]))
            else:
                status = record.get("status") if record.get("status") != "ok" else "ok_without_points"
                fallback[status] = fallback.get(status, 0) + 1
        self.alignment_summary = {"preprocess_variant": "landmark_align_v1", "sessions": len(self.rows),
                                  "aligned": len(self.rows) - sum(fallback.values()),
                                  "fallback_resize_pad": sum(fallback.values()),
                                  "fallback_by_status": dict(sorted(fallback.items()))}

    def _prepare_fr_alignment(self, landmarks: dict | None):
        if self.image_size != FR_SIZE:
            raise ValueError(f"arcface112_v1 uses the ArcFace 112 template; image_size must be {FR_SIZE}")
        if landmarks is None or self.axes is None:
            raise ValueError("arcface112_v1 requires a landmark table and a measured axes report")
        absent = [(row["id"], row["session"]) for row in self.rows if (row["id"], row["session"]) not in landmarks]
        if absent:
            raise ValueError(f"{len(absent)} manifest sessions are absent from the landmark table, e.g. {absent[0]}")
        self.fr_records = [landmarks[(row["id"], row["session"])] for row in self.rows]
        fallback = {}
        for record in self.fr_records:
            if record.get("status") != "ok" or record.get("points") is None:
                status = record.get("status") if record.get("status") != "ok" else "ok_without_points"
                fallback[status] = fallback.get(status, 0) + 1
        self.alignment_summary = {"preprocess_variant": "arcface112_v1", "sessions": len(self.rows),
                                  "aligned": len(self.rows) - sum(fallback.values()),
                                  "fallback_center_crop": sum(fallback.values()),
                                  "fallback_by_status": dict(sorted(fallback.items()))}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        index, sample_seed = key if isinstance(key, tuple) else (key, None)
        row = self.rows[index]
        normal_path = resolve_sample_path(self.data_root, row["normal_path"])
        albedo_path = None
        # A single-modality ablation is the fused input minus one branch: preprocess (and augment)
        # both maps, then slice. Branches are resized independently, so slicing equals direct loading.
        load_modality = self.modality
        if self.modality == "normal" and row.get("albedo_path"):
            load_modality = "normal_albedo"
        if load_modality != "normal":
            if not row.get("albedo_path"):
                raise ValueError("Selected modality requires manifest albedo_path")
            albedo_path = resolve_sample_path(self.data_root, row["albedo_path"])
        if self.modality == "albedo":
            load_modality = "normal_albedo"
        eyes = self.eyes[index]
        if self.fr_records is not None:
            if load_modality != "normal_albedo":
                raise ValueError("arcface112_v1 prepares both maps; the manifest needs normal_path and albedo_path")
            from .fr_finetune import prepare_pair
            inputs, _ = prepare_pair(np.load(normal_path, allow_pickle=False), np.load(albedo_path, allow_pickle=False),
                                     self.fr_records[index], self.axes, size=FR_SIZE)
        elif eyes is None:
            inputs = load_input(normal_path, albedo_path, self.image_size, load_modality)
        else:
            normal = np.load(normal_path, allow_pickle=False)
            if self.expected_hw[index] is not None and tuple(normal.shape[:2]) != self.expected_hw[index]:
                raise ValueError(f"Landmark frame {self.expected_hw[index]} differs from NPY shape "
                                 f"for {row['id']}/{row['session']}")
            albedo = np.load(albedo_path, allow_pickle=False) if albedo_path is not None else None
            inputs = preprocess_arrays(normal, albedo, self.image_size, load_modality, eyes=eyes, axes=self.axes)
        # Brightness normalization is part of preprocessing (train and evaluation alike), before augmentation.
        inputs = apply_albedo_normalization(inputs, load_modality, self.albedo_normalization)
        inputs = apply_normal_normalization(inputs, load_modality, self.normal_normalization, self.axes)
        if self.augmentation is not None:
            if sample_seed is None:
                raise ValueError("Augmented items need (index, sample_seed) keys; use faceid.augment.SeededBatchSampler")
            if load_modality != "normal_albedo":
                raise ValueError("Augmentation needs both normal and albedo maps in the manifest")
            from .augment import augment_sample
            generator = torch.Generator().manual_seed(int(sample_seed))
            inputs = augment_sample(inputs, generator, self.augmentation, self.axes)
        if load_modality != self.modality:
            inputs = inputs[:3] if self.modality == "normal" else inputs[3:]
        return inputs, row["label"], index
