"""MediaPipe crop landmarks: parsing, 5-point extraction and similarity fitting.

Numpy only (no torch / cv2 / skimage) so the module also runs in a minimal
ONNX environment. Coordinates are float pixels in the NPY crop frame: x to the
image right, y to the image bottom, origin at the top-left pixel center.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

LANDMARK_FILE = "face_mesh_landmarks_crop.txt"
CROP_RE = re.compile(r"Crop box:\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)")
LANDMARK_RE = re.compile(r"Landmark\s+(\d+):\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")
MESH_POINT_COUNT = 478
# MediaPipe FaceMesh indices; eye centre = mean of two eye corners.
EYE_A, EYE_B, NOSE_TIP, MOUTH_A, MOUTH_B = (33, 133), (362, 263), 1, 61, 291
FIVE_POINT_NAMES = ("e1", "e2", "n", "m1", "m2")
CSV_COLUMNS = ("id", "session", "width", "height", "e1x", "e1y", "e2x", "e2y", "nx", "ny",
               "m1x", "m1y", "m2x", "m2y", "status")
STATUSES = ("ok", "missing", "out_of_crop", "size_mismatch")


def parse_crop_landmarks(path: str | Path) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Return (x1, y1, x2, y2) crop box (exclusive x2/y2) and N x 2 points by index."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    box = CROP_RE.search(text)
    if box is None:
        raise ValueError(f"No crop box in {path}")
    found = {int(i): (float(x), float(y)) for i, x, y in LANDMARK_RE.findall(text)}
    if not found:
        raise ValueError(f"No landmarks in {path}")
    count = max(found) + 1
    points = np.full((count, 2), np.nan, dtype=np.float64)
    for index, point in found.items():
        points[index] = point
    return tuple(int(v) for v in box.groups()), points


def five_points(points: np.ndarray) -> np.ndarray:
    """5 x 2 [image-left eye, image-right eye, nose tip, image-left mouth, image-right mouth].

    Left/right are assigned by x (not by MediaPipe subject-side naming), so the
    order matches the ArcFace template regardless of index semantics.
    """
    points = np.asarray(points, dtype=np.float64)
    needed = (*EYE_A, *EYE_B, NOSE_TIP, MOUTH_A, MOUTH_B)
    if len(points) <= max(needed) or not np.isfinite(points[list(needed)]).all():
        raise ValueError("Landmark set lacks the 5-point indices")
    eyes = sorted([points[list(EYE_A)].mean(axis=0), points[list(EYE_B)].mean(axis=0)], key=lambda p: p[0])
    mouth = sorted([points[MOUTH_A], points[MOUTH_B]], key=lambda p: p[0])
    return np.stack([eyes[0], eyes[1], points[NOSE_TIP], mouth[0], mouth[1]])


def session_record(session_dir: str | Path, array_shape: tuple[int, ...] | None) -> dict:
    """One CSV record; array_shape is the NPY (H, W, ...) shape or None when absent."""
    record = {key: "" for key in CSV_COLUMNS}
    path = Path(session_dir) / LANDMARK_FILE
    if array_shape is None or not path.is_file():
        return {**record, "status": "missing"}
    try:
        box, points = parse_crop_landmarks(path)
        pts = five_points(points)
    except (OSError, ValueError):
        return {**record, "status": "missing"}
    height, width = int(array_shape[0]), int(array_shape[1])
    record.update(width=width, height=height)
    for name, (x, y) in zip(FIVE_POINT_NAMES, pts):
        record[f"{name}x"], record[f"{name}y"] = float(x), float(y)
    if (box[2] - box[0], box[3] - box[1]) != (width, height):
        record["status"] = "size_mismatch"
    elif not ((pts[:, 0] >= 0) & (pts[:, 0] < width) & (pts[:, 1] >= 0) & (pts[:, 1] < height)).all():
        record["status"] = "out_of_crop"
    else:
        record["status"] = "ok"
    return record


def record_points(record: dict) -> np.ndarray | None:
    """5 x 2 float points of a CSV/loaded record, or None if coordinates are absent."""
    try:
        return np.array([[float(record[f"{n}x"]), float(record[f"{n}y"])] for n in FIVE_POINT_NAMES])
    except (KeyError, TypeError, ValueError):
        return None


def load_landmarks(path: str | Path) -> dict[tuple[str, str], dict]:
    """Map (id, session) -> record with 'points' (5 x 2 or None), 'width', 'height', 'status'."""
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(CSV_COLUMNS).issubset(reader.fieldnames or []):
            raise ValueError(f"Landmark CSV {path} requires columns {list(CSV_COLUMNS)}")
        for row in reader:
            row = {key: (value or "").strip() for key, value in row.items()}
            if row["status"] not in STATUSES:
                raise ValueError(f"Unknown landmark status {row['status']!r} in {path}")
            key = (row["id"], row["session"])
            if key in result:
                raise ValueError(f"Duplicate landmark session {key} in {path}")
            result[key] = {**row, "points": record_points(row),
                           "width": int(row["width"]) if row["width"] else None,
                           "height": int(row["height"]) if row["height"] else None}
    return result


def similarity_from_5pt(src_pts, dst_pts) -> np.ndarray:
    """Least-squares similarity (Umeyama 1991, no reflection) as a 2 x 3 matrix src -> dst."""
    src, dst = np.asarray(src_pts, np.float64), np.asarray(dst_pts, np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 2:
        raise ValueError("Similarity fit needs matching N x 2 point sets with N >= 2")
    if not (np.isfinite(src).all() and np.isfinite(dst).all()):
        raise ValueError("Similarity fit needs finite points")
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    variance = (src_c ** 2).sum() / len(src)
    if variance <= 1e-12:
        raise ValueError("Degenerate source points")
    u, singular, vt = np.linalg.svd(dst_c.T @ src_c / len(src))
    sign = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[1, 1] = -1
    rotation = u @ sign @ vt
    scale = float(np.trace(np.diag(singular) @ sign) / variance)
    linear = scale * rotation
    return np.hstack([linear, (dst_mean - linear @ src_mean)[:, None]])


def apply_affine(matrix: np.ndarray, points) -> np.ndarray:
    points = np.asarray(points, np.float64)
    return points @ np.asarray(matrix)[:, :2].T + np.asarray(matrix)[:, 2]
