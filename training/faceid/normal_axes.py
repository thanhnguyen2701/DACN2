"""Measured image-plane convention of stored normal channels plus physically correct flip/rotation.

The data docstring claims stored order (pz, -px, py); this module never assumes
it. measure_axes() estimates, from real faces, which decoded channel points to
the image right / image up / camera, and every geometric augmentation takes
that report. Image y points down, while "vertical" components are signed so
that sign * channel points image-up; rotations therefore work in the
(right, up) frame. Positive degrees mean counter-clockwise on screen.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .landmarks import LANDMARK_FILE, parse_crop_landmarks

DEFAULT_AXES_PATH = "artifacts/final_selection/normal_axes.json"
AXES_KEYS = ("horizontal_channel", "horizontal_sign", "vertical_channel", "vertical_sign", "depth_channel")
NORMAL_CHANNELS = slice(0, 3)


def validate_axes(axes: dict) -> dict:
    """Return the five geometry keys after checking they form a signed permutation."""
    missing = [key for key in AXES_KEYS if key not in axes]
    if missing:
        raise ValueError(f"Axes report lacks {missing}")
    channels = [int(axes[key]) for key in ("horizontal_channel", "vertical_channel", "depth_channel")]
    if sorted(channels) != [0, 1, 2]:
        raise ValueError(f"Axes channels must be a permutation of 0..2, got {channels}")
    for key in ("horizontal_sign", "vertical_sign"):
        if int(axes[key]) not in (-1, 1):
            raise ValueError(f"{key} must be +1 or -1")
    return {key: int(axes[key]) for key in AXES_KEYS}


def save_axes(report: dict, path: str | Path):
    validate_axes(report)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def load_axes(path: str | Path) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_axes(report)
    return report


def _decode(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vectors = 2.0 * np.load(path, allow_pickle=False).astype(np.float64) - 1.0
    lengths = np.linalg.norm(vectors, axis=2)
    valid = np.isfinite(vectors).all(axis=2) & (lengths >= 0.98) & (lengths <= 1.02)
    return np.where(valid[..., None], vectors, 0.0), valid


def _face_region(session_dir: Path, shape: tuple[int, int]) -> tuple[np.ndarray, str]:
    """Landmark bounding box when available, else the central half of the crop."""
    height, width = shape
    try:
        _, points = parse_crop_landmarks(session_dir / LANDMARK_FILE)
        points = points[np.isfinite(points).all(axis=1)]
        x0, y0 = np.clip(points.min(axis=0), 0, [width - 1, height - 1]).astype(int)
        x1, y1 = np.clip(points.max(axis=0), 0, [width - 1, height - 1]).astype(int)
        if x1 - x0 >= 16 and y1 - y0 >= 16:
            region = np.zeros(shape, bool)
            region[y0:y1 + 1, x0:x1 + 1] = True
            return region, "landmark_bbox"
    except (OSError, ValueError):
        pass
    region = np.zeros(shape, bool)
    region[height // 4:3 * height // 4, width // 4:3 * width // 4] = True
    return region, "center_half"


def session_axis_statistics(normal_path: str | Path, session_dir: str | Path | None = None) -> dict:
    """Per-channel correlation with image-right x and image-up (-y) inside the face region."""
    normal_path = Path(normal_path)
    vectors, valid = _decode(normal_path)
    region, region_kind = _face_region(Path(session_dir or normal_path.parent), valid.shape)
    region &= valid
    if region.sum() < 256:
        raise ValueError(f"Too few valid face pixels in {normal_path}")
    yy, xx = np.nonzero(region)
    values = vectors[yy, xx]
    right, up = xx.astype(np.float64), -yy.astype(np.float64)
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 else 0.0
    x0, x1 = xx.min(), xx.max()
    y0, y1 = yy.min(), yy.max()
    left_third, right_third = xx < x0 + (x1 - x0) / 3, xx > x1 - (x1 - x0) / 3
    top_third, bottom_third = yy < y0 + (y1 - y0) / 3, yy > y1 - (y1 - y0) / 3
    channels = []
    for c in range(3):
        v = values[:, c]
        channels.append({"mean": float(v.mean()), "corr_right": corr(v, right), "corr_up": corr(v, up),
                         "left_third_mean": float(v[left_third].mean()),
                         "right_third_mean": float(v[right_third].mean()),
                         "top_third_mean": float(v[top_third].mean()),
                         "bottom_third_mean": float(v[bottom_third].mean())})
    depth = int(np.argmax([ch["mean"] for ch in channels]))
    planar = [c for c in range(3) if c != depth]
    horizontal = max(planar, key=lambda c: abs(channels[c]["corr_right"]))
    vertical = next(c for c in planar if c != horizontal)
    return {"region": region_kind, "pixels": int(region.sum()), "channels": channels,
            "decision": {"horizontal_channel": horizontal,
                         "horizontal_sign": 1 if channels[horizontal]["corr_right"] >= 0 else -1,
                         "vertical_channel": vertical,
                         "vertical_sign": 1 if channels[vertical]["corr_up"] >= 0 else -1,
                         "depth_channel": depth}}


def _spread_sessions(rows: list[dict], max_sessions: int) -> list[dict]:
    """Deterministic, identity-spread subset: round-robin over sorted identities."""
    by_id: dict[str, list[dict]] = {}
    for row in sorted(rows, key=lambda r: (r["id"], r["session"])):
        by_id.setdefault(row["id"], []).append(row)
    ids = sorted(by_id)
    if len(ids) > max_sessions:
        ids = [ids[int(i)] for i in np.linspace(0, len(ids) - 1, max_sessions).round()]
    # Hash order spreads capture dates within an identity without RNG state.
    order = {i: sorted(by_id[i], key=lambda r: hashlib.sha256(f"{r['id']}/{r['session']}".encode()).hexdigest())
             for i in ids}
    chosen = []
    for depth in range(max(len(v) for v in order.values())):
        chosen += [order[i][depth] for i in ids if depth < len(order[i])]
    return chosen[:max_sessions]


def measure_axes(rows: list[dict], data_root: str | Path, max_sessions: int = 80) -> dict:
    """Majority-vote axis report from up to max_sessions manifest rows (identity-spread)."""
    root = Path(data_root).resolve()
    sessions, failures = [], []
    for row in _spread_sessions(rows, max_sessions):
        path = (root / row["normal_path"].replace("\\", "/")).resolve()
        try:
            stats = session_axis_statistics(path)
        except (OSError, ValueError) as error:
            failures.append({"id": row["id"], "session": row["session"], "error": str(error)})
            continue
        sessions.append({"id": row["id"], "session": row["session"], **stats})
    if not sessions:
        raise ValueError("No session could be measured")
    votes = Counter(tuple(s["decision"][k] for k in AXES_KEYS) for s in sessions)
    winner, count = votes.most_common(1)[0]
    report = dict(zip(AXES_KEYS, winner))
    h, v, d = report["horizontal_channel"], report["vertical_channel"], report["depth_channel"]
    median = lambda c, key: float(np.median([s["channels"][c][key] for s in sessions]))
    signed = lambda c, sign, key: [sign * s["channels"][c][key] for s in sessions]
    evidence = {
        "method": "Pearson correlation of decoded channels (2a-1) with image-right x and image-up -y "
                  "inside the landmark bounding box; depth = largest mean channel; majority vote of "
                  "per-session (channel, sign) decisions",
        "votes": {json.dumps(dict(zip(AXES_KEYS, key))): n for key, n in votes.most_common()},
        "median_corr_right": [median(c, "corr_right") for c in range(3)],
        "median_corr_up": [median(c, "corr_up") for c in range(3)],
        "median_mean": [median(c, "mean") for c in range(3)],
        "horizontal_left_third_negative_fraction": float(np.mean(np.array(signed(h, report["horizontal_sign"], "left_third_mean")) < 0)),
        "horizontal_right_third_positive_fraction": float(np.mean(np.array(signed(h, report["horizontal_sign"], "right_third_mean")) > 0)),
        "vertical_top_above_bottom_fraction": float(np.mean(np.array(signed(v, report["vertical_sign"], "top_third_mean"))
                                                            > np.array(signed(v, report["vertical_sign"], "bottom_third_mean")))),
        "depth_positive_fraction": float(np.mean([s["channels"][d]["mean"] > 0 for s in sessions])),
        "regions": dict(Counter(s["region"] for s in sessions)),
        "failures": failures,
        "sessions": [{"id": s["id"], "session": s["session"], "decision": s["decision"],
                      "corr_right": [round(ch["corr_right"], 4) for ch in s["channels"]],
                      "corr_up": [round(ch["corr_up"], 4) for ch in s["channels"]],
                      "mean": [round(ch["mean"], 4) for ch in s["channels"]]} for s in sessions],
        "doc_claim": "data.py docstring: stored order (pz, -px, py); not trusted, reported for comparison",
    }
    return {**report, "sessions_measured": len(sessions), "identities_measured": len({s["id"] for s in sessions}),
            "agreement": count / len(sessions), "image_frame": "x right, y down; sign*channel points image-right/up",
            "rotation_convention": "positive degrees = counter-clockwise on screen", "evidence": evidence}


def _torch():
    import torch
    return torch


def hflip_input(x, axes: dict):
    """Mirror along W; negate the normal horizontal channel (albedo only mirrored). [..., C, H, W]."""
    geometry = validate_axes(axes)
    if x.ndim < 3 or x.shape[-3] not in (3, 6):
        raise ValueError("Expected [..., 3 or 6, H, W] input with normal channels first")
    result = x.flip(-1).clone()
    h = geometry["horizontal_channel"]
    result[..., h, :, :] = -result[..., h, :, :]
    return result


def rotate_normal_components(normals, degrees, axes: dict):
    """Rotate in-plane (right, up) vector components by `degrees` CCW; no pixel motion.

    normals: [..., 3, H, W]; degrees: float or tensor broadcastable to the batch dims.
    """
    torch = _torch()
    geometry = validate_axes(axes)
    h, v = geometry["horizontal_channel"], geometry["vertical_channel"]
    hs, vs = geometry["horizontal_sign"], geometry["vertical_sign"]
    angle = torch.as_tensor(degrees, dtype=normals.dtype, device=normals.device) * (math.pi / 180)
    angle = angle.reshape(angle.shape + (1, 1)) if angle.ndim else angle
    cos, sin = torch.cos(angle), torch.sin(angle)
    right, up = hs * normals[..., h, :, :], vs * normals[..., v, :, :]
    result = normals.clone()
    result[..., h, :, :] = hs * (cos * right - sin * up)
    result[..., v, :, :] = vs * (sin * right + cos * up)
    return result


def rotation_theta(degrees, height: int, width: int, batch: int, dtype=None, device=None):
    """affine_grid theta (output -> input, normalized coords) for CCW on-screen rotation about the center."""
    torch = _torch()
    angle = torch.as_tensor(degrees, dtype=dtype or torch.float32, device=device).reshape(-1) * (math.pi / 180)
    angle = angle.expand(batch) if angle.numel() == 1 else angle
    if angle.numel() != batch:
        raise ValueError("degrees must be a scalar or one angle per batch item")
    cos, sin = torch.cos(angle), torch.sin(angle)
    zero = torch.zeros_like(cos)
    # Pixel offsets from the center (y down): p_in = [[c, -s], [s, c]] q_out.
    return torch.stack([torch.stack([cos, -sin * height / width, zero], -1),
                        torch.stack([sin * width / height, cos, zero], -1)], -2)


def _item_angles(degrees, n: int, like):
    """Scalar or per-item angles as a length-n tensor matching `like` dtype/device."""
    angles = _torch().as_tensor(degrees, dtype=like.dtype, device=like.device).reshape(-1)
    if angles.numel() not in (1, n):
        raise ValueError("degrees must be a scalar or one angle per batch item")
    return angles.expand(n)


def warp_input(x, theta, axes: dict, normal_rotation_degrees=None, min_weight: float = 0.5):
    """Masked bilinear warp of [..., C, H, W] by affine_grid theta; zeros outside / invalid.

    Validity comes from nonzero normal vectors; values are weight-normalized like
    data.masked_resize so invalid pixels never bleed in. Normals are rotated by
    normal_rotation_degrees (CCW) and renormalized.
    """
    torch = _torch()
    from torch.nn import functional as F
    if x.ndim < 3 or x.shape[-3] not in (3, 6):
        raise ValueError("Expected [..., 3 or 6, H, W] input with normal channels first")
    shape = x.shape
    batch = x.reshape(-1, *shape[-3:])
    n = batch.shape[0]
    theta = theta.to(batch.dtype).reshape(-1, 2, 3)
    theta = theta.expand(n, 2, 3) if len(theta) == 1 else theta
    # square().sum().sqrt() is ~10x faster than linalg.vector_norm on CPU for small channel dims.
    valid = (batch[:, NORMAL_CHANNELS].square().sum(dim=1, keepdim=True).sqrt() > 0.5).to(batch.dtype)
    grid = F.affine_grid(theta, (n, 1, shape[-2], shape[-1]), align_corners=False)
    numerator = F.grid_sample(batch * valid, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    weight = F.grid_sample(valid, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    keep = weight >= min_weight
    values = torch.where(keep, numerator / weight.clamp_min(1e-6), torch.zeros_like(numerator))
    normals = values[:, NORMAL_CHANNELS]
    if normal_rotation_degrees is not None:
        normals = rotate_normal_components(normals, _item_angles(normal_rotation_degrees, n, batch), axes)
    lengths = normals.square().sum(dim=1, keepdim=True).sqrt()
    keep = keep & (lengths > 1e-6)
    normals = torch.where(keep, normals / lengths.clamp_min(1e-6), torch.zeros_like(normals))
    rest = torch.where(keep, values[:, 3:], torch.zeros_like(values[:, 3:]))
    return torch.cat([normals, rest], dim=1).reshape(shape)


def rotate_input(x, degrees, axes: dict):
    """Rotate image content CCW about the center and rotate in-plane normal components with it."""
    validate_axes(axes)
    n = int(np.prod(x.shape[:-3])) if x.ndim > 3 else 1
    theta = rotation_theta(degrees, x.shape[-2], x.shape[-1], n, dtype=x.dtype, device=x.device)
    return warp_input(x, theta, axes, normal_rotation_degrees=degrees)


def ccw_degrees_of_pixel_affine(matrix) -> float:
    """On-screen CCW rotation angle of a 2 x 3 pixel-coordinate (y-down) affine src -> dst."""
    matrix = np.asarray(matrix, np.float64)
    # In y-down pixel coords [[c, -s], [s, c]] turns clockwise on screen by atan2(s, c).
    return -math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
