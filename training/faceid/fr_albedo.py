"""Zero-shot 2D face recognition on landmark-aligned Photoface albedo (ONNX ArcFace).

Heavy dependencies are optional and imported lazily: onnxruntime (FRModel),
cv2 (faster warp; torch grid_sample fallback), torch (fallback warp only).
The module imports with numpy alone so it runs in a minimal ONNX venv.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .landmarks import similarity_from_5pt

ARCFACE_TEMPLATE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                                 [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)
MODEL_URLS = {
    "buffalo_l": ("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", "w600k_r50.onnx"),
    "antelopev2": ("https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip", "glintr100.onnx"),
}
SPLITS = ("train", "validation_gallery", "validation_probe", "test_gallery", "test_probe")
FR_PREPROCESS_VERSION = "albedo_p99_uint8_arcface112_v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normal_valid_mask(normal: np.ndarray) -> np.ndarray:
    """Same validity rule as data.decode_normals (decoded length in [0.98, 1.02])."""
    vectors = 2.0 * np.asarray(normal, np.float64) - 1.0
    lengths = np.linalg.norm(vectors, axis=-1)
    return np.isfinite(vectors).all(axis=-1) & (lengths >= 0.98) & (lengths <= 1.02)


def albedo_to_uint8(albedo: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """H x W x 3 uint8: grayscale albedo / 99th percentile of valid pixels, clipped, x255."""
    albedo = np.asarray(albedo, np.float64)
    if albedo.ndim != 3 or albedo.shape[-1] != 3:
        raise ValueError(f"albedo must be H x W x 3, got {albedo.shape}")
    gray = albedo.mean(axis=-1)
    valid = np.isfinite(gray) if valid_mask is None else (np.asarray(valid_mask, bool) & np.isfinite(gray))
    if not valid.any():
        raise ValueError("Albedo has no valid pixels")
    scale = float(np.percentile(gray[valid], 99))
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Albedo 99th percentile is not positive")
    image = np.where(valid, np.clip(gray / scale, 0.0, 1.0), 0.0)
    return np.repeat(np.round(image * 255.0).astype(np.uint8)[..., None], 3, axis=-1)


def _warp_torch(image: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    """cv2.warpAffine(INTER_LINEAR, constant 0) equivalent with pixel-centre coordinates."""
    import torch
    from torch.nn import functional as F
    height, width = image.shape[:2]
    inverse = np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))[:2]
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    src = np.stack([xs, ys], -1) @ inverse[:, :2].T + inverse[:, 2]
    grid = np.stack([(2 * src[..., 0] + 1) / width - 1, (2 * src[..., 1] + 1) / height - 1], -1)
    tensor = torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1)[None]
    out = F.grid_sample(tensor, torch.from_numpy(grid.astype(np.float32))[None], mode="bilinear",
                        padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0).numpy()
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def warp_affine(image: np.ndarray, matrix: np.ndarray, size: int = 112, backend: str = "auto") -> np.ndarray:
    if backend in {"auto", "cv2"}:
        try:
            import cv2
            return cv2.warpAffine(image, np.asarray(matrix, np.float64), (size, size), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        except ImportError:
            if backend == "cv2":
                raise
    return _warp_torch(image, np.asarray(matrix, np.float64), size)


def alignment_matrix(image_shape: tuple[int, ...], five_pts) -> tuple[np.ndarray, bool]:
    """2 x 3 crop -> 112 matrix and aligned flag (False = centre-crop fallback for None points)."""
    if five_pts is None:
        return center_crop_matrix(image_shape), False
    return similarity_from_5pt(five_pts, ARCFACE_TEMPLATE_112), True


def align_112(image_uint8: np.ndarray, five_pts, backend: str = "auto") -> np.ndarray:
    """112 x 112 x 3 image aligned to the ArcFace template; five_pts=None -> centre-crop fallback."""
    return warp_affine(image_uint8, alignment_matrix(image_uint8.shape, five_pts)[0], 112, backend)


def center_crop_matrix(image_shape: tuple[int, ...], fraction: float = 0.8) -> np.ndarray:
    """Fallback without usable landmarks: central square (fraction of min side) scaled to 112."""
    height, width = image_shape[:2]
    scale = 112.0 / (fraction * min(height, width))
    return np.array([[scale, 0, 55.5 - scale * (width - 1) / 2], [0, scale, 55.5 - scale * (height - 1) / 2]])


def prepare_session(albedo: np.ndarray, normal: np.ndarray | None, record: dict | None,
                    backend: str = "auto") -> tuple[np.ndarray, bool, np.ndarray]:
    """Aligned 112 BGR uint8 image, aligned flag (False = centre-crop fallback), 2 x 3 matrix."""
    valid = normal_valid_mask(normal) if normal is not None else None
    image = albedo_to_uint8(albedo, valid)
    usable = record is not None and record.get("status") == "ok" and record.get("points") is not None
    matrix, aligned = alignment_matrix(image.shape, record["points"] if usable else None)
    return warp_affine(image, matrix, 112, backend), aligned, matrix


class FRModel:
    """ONNX ArcFace-style recognizer: BGR uint8 112 x 112 -> unit embeddings."""

    def __init__(self, onnx_path: str | Path, providers: list[str] | None = None, swap_rb: bool = True):
        import onnxruntime as ort  # lazy: training code never needs it
        self.path = Path(onnx_path)
        available = ort.get_available_providers()
        providers = [p for p in (providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]) if p in available]
        options = ort.SessionOptions()
        # insightface exports declare a static {1, 512} output; batched runs only warn about it.
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.path), options, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.swap_rb = swap_rb  # insightface ArcFaceONNX feeds RGB (cv2 blobFromImages swapRB=True)
        self.sha256 = sha256_file(self.path)
        self.providers = self.session.get_providers()

    def _forward(self, batch: np.ndarray) -> np.ndarray:
        batch = np.asarray(batch)
        if batch.ndim != 4 or batch.shape[1:] != (112, 112, 3) or batch.dtype != np.uint8:
            raise ValueError("Expected N x 112 x 112 x 3 uint8 BGR batch")
        pixels = batch[..., ::-1] if self.swap_rb else batch
        blob = ((pixels.astype(np.float32) - 127.5) / 127.5).transpose(0, 3, 1, 2)
        vectors = self.session.run(None, {self.input_name: np.ascontiguousarray(blob)})[0].astype(np.float64)
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or (lengths < 1e-8).any():
            raise FloatingPointError("Nonfinite or zero FR embedding")
        return (vectors / lengths).astype(np.float32)

    def embed_pair(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(plain, horizontally mirrored) unit embeddings."""
        return self._forward(batch), self._forward(np.ascontiguousarray(np.asarray(batch)[:, :, ::-1]))

    def embed(self, batch: np.ndarray, flip_tta: bool = False) -> np.ndarray:
        if not flip_tta:
            return self._forward(batch)
        return combine_flip(*self.embed_pair(batch))


def combine_flip(plain: np.ndarray, flipped: np.ndarray) -> np.ndarray:
    """Flip-TTA embedding: normalize(e + e_flip)."""
    total = np.asarray(plain, np.float64) + np.asarray(flipped, np.float64)
    return (total / np.linalg.norm(total, axis=1, keepdims=True).clip(1e-12)).astype(np.float32)


def download_model(name: str, dest: str | Path, timeout: float = 600) -> dict:
    """Download an insightface release zip and extract only the recognition ONNX (+ sha256 record)."""
    if name not in MODEL_URLS:
        raise ValueError(f"Unknown FR model {name}; choose from {sorted(MODEL_URLS)}")
    url, member_name = MODEL_URLS[name]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    target, archive = dest / member_name, dest / f"{name}.zip"
    if not target.is_file():
        if not archive.is_file():
            partial = archive.with_suffix(".zip.part")
            with urllib.request.urlopen(url, timeout=timeout) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream, 1024 * 1024)
            partial.replace(archive)
        with zipfile.ZipFile(archive) as bundle:
            # Extract by basename only: no archive path ever reaches the filesystem.
            members = [m for m in bundle.namelist() if Path(m).name == member_name]
            if not members:
                raise FileNotFoundError(f"{member_name} not in {archive.name}")
            partial = target.with_suffix(".onnx.part")
            with bundle.open(members[0]) as source, partial.open("wb") as stream:
                shutil.copyfileobj(source, stream, 1024 * 1024)
            partial.replace(target)
    record = {"name": name, "url": url, "onnx": member_name, "onnx_sha256": sha256_file(target),
              "zip_sha256": sha256_file(archive) if archive.is_file() else None,
              "license_note": "InsightFace pretrained models: non-commercial research use only",
              "recorded_utc": datetime.now(timezone.utc).isoformat()}
    (dest / f"{name}_download.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {**record, "path": str(target)}


def read_manifest_rows(path: str | Path) -> list[dict]:
    """Torch-free manifest reader with data.read_manifest's capture_date rule."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(stream)]
    for row in rows:
        row["capture_date"] = row.get("capture_date") or row["session"][:10]
    return rows


def _resolve(root: Path, relative: str) -> Path:
    path = (root / relative.replace("\\", "/")).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Sample path escapes data root: {relative}")
    return path


def build_fr_bank(rows_by_split: dict[str, list[dict]], data_root: str | Path, landmarks: dict,
                  model: FRModel, batch_size: int = 64, flip: bool = True, source_name: str = "fr_buffalo_l",
                  backend: str = "auto", progress=None) -> dict:
    """Bank as {"meta", "splits": {split: {emb, ids, sessions, dates, emb_flip}}} (embedding_bank layout).

    emb holds plain unit embeddings and emb_flip the mirrored-image unit
    embeddings; flip-TTA = combine_flip(emb, emb_flip). Sessions without usable
    landmarks use the centre-crop fallback and are listed in meta.
    """
    root = Path(data_root).resolve()
    splits, fallbacks = {}, {}
    for split, rows in rows_by_split.items():
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split}")
        plain, mirrored, aligned_flags = [], [], []
        for start in range(0, len(rows), batch_size):
            images = []
            for row in rows[start:start + batch_size]:
                albedo = np.load(_resolve(root, row["albedo_path"]), allow_pickle=False)
                normal = np.load(_resolve(root, row["normal_path"]), allow_pickle=False)
                image, aligned, _ = prepare_session(albedo, normal, landmarks.get((row["id"], row["session"])), backend)
                images.append(image)
                aligned_flags.append(aligned)
            batch = np.stack(images)
            if flip:
                e, f = model.embed_pair(batch)
                plain.append(e), mirrored.append(f)
            else:
                plain.append(model.embed(batch))
            if progress:
                progress(split, min(start + batch_size, len(rows)), len(rows))
        splits[split] = {"emb": np.concatenate(plain).astype(np.float32),
                         "emb_flip": np.concatenate(mirrored).astype(np.float32) if flip else None,
                         "ids": [r["id"] for r in rows], "sessions": [r["session"] for r in rows],
                         "dates": [r["capture_date"] for r in rows]}
        fallbacks[split] = [f"{r['id']}/{r['session']}" for r, ok in zip(rows, aligned_flags) if not ok]
    meta = {
        "source_name": source_name, "kind": "fr_onnx", "onnx_sha256": model.sha256, "onnx_file": model.path.name,
        "epoch": None, "preprocess_version": FR_PREPROCESS_VERSION, "axes": None,
        "created_utc": datetime.now(timezone.utc).isoformat(), "splits": list(rows_by_split),
        "flip_embeddings": bool(flip), "landmark_fallback_sessions": fallbacks,
        "landmark_fallback_counts": {k: len(v) for k, v in fallbacks.items()},
        "template": "ArcFace 112 five-point (image-left eye, image-right eye, nose, image-left mouth, image-right mouth)",
        "input": "BGR uint8 112x112, (x-127.5)/127.5, NCHW" + (", R/B swapped as insightface" if model.swap_rb else ""),
        "providers": model.providers,
    }
    return {"meta": meta, "splits": splits}


def save_fr_bank(bank: dict, path: str | Path) -> Path:
    """embedding_bank.save_bank when torch is importable; identical npz layout otherwise."""
    try:
        from .embedding_bank import save_bank
    except ImportError:  # minimal ONNX venv without torch
        save_bank = None
    if save_bank is not None:
        return save_bank(path, bank["splits"], bank["meta"])
    arrays = {}
    for split, record in bank["splits"].items():
        arrays[f"{split}_emb"] = np.asarray(record["emb"], np.float32)
        arrays.update({f"{split}_{k}": np.asarray([str(v) for v in record[k]]) for k in ("ids", "sessions", "dates")})
        if record.get("emb_flip") is not None:
            arrays[f"{split}_emb_flip"] = np.asarray(record["emb_flip"], np.float32)
    meta = {"bank_format": "faceid_embedding_bank_v1", **bank["meta"], "splits": sorted(bank["splits"])}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, meta=np.array(json.dumps(meta, sort_keys=True, allow_nan=False)), **arrays)
    temporary.replace(path)
    return path
