"""Embedding banks: per-source unit embeddings for every protocol split in one npz.

A bank is the only artifact fusion, calibration and release packaging read, so
model inference runs once per source. Test arrays may be stored here, but only
``fusion.evaluate_test_once`` (after a selection lock) may score them.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import FaceDataset, sha256_file

SPLITS = ("train", "validation_gallery", "validation_probe", "test_gallery", "test_probe")
TEST_SPLITS = ("test_gallery", "test_probe")
BANK_FORMAT = "faceid_embedding_bank_v1"
DEFAULT_VARIANT = "resize_pad_v1"


def _unit32(vectors: np.ndarray, name: str) -> np.ndarray:
    """float32 unit rows; already-unit rows are kept bit-exact (matches extract_embeddings)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError(f"{name} must be a finite 2D matrix")
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths <= 1e-8):
        raise ValueError(f"{name} contains a zero embedding")
    if np.all(np.abs(lengths - 1) < 1e-5):
        return vectors
    return vectors / lengths[:, None]


RECORD_KEYS = ("emb", "ids", "sessions", "dates", "emb_flip")


def _nested(splits: dict) -> dict[str, dict]:
    """Accept nested ``{split: record}`` or flat ``{"<split>_emb": ...}`` (fr_albedo.build_fr_bank)."""
    if all(key in SPLITS for key in splits):
        return splits
    nested = {}
    for split in SPLITS:
        if f"{split}_emb" not in splits:
            continue
        prefix = f"{split}_"
        record = {"extra": {}}
        for key, value in splits.items():
            if key.startswith(prefix) and not any(key.startswith(f"{other}_") and len(other) > len(split)
                                                  for other in SPLITS):
                suffix = key[len(prefix):]
                if suffix in RECORD_KEYS:
                    record[suffix] = value
                else:
                    record["extra"][suffix] = value
        nested[split] = record
    unknown = {key for key in splits if not any(key.startswith(f"{split}_") for split in nested)}
    if unknown or not nested:
        raise ValueError(f"Unknown bank arrays: {sorted(unknown)}")
    return nested


def save_bank(path: str | Path, splits: dict[str, dict], meta: dict) -> Path:
    """Write ``{split: {emb, ids, sessions, dates[, emb_flip, extra]}}`` plus JSON meta (no pickle).

    ``extra`` holds optional per-row arrays (e.g. FR ``aligned`` flags) stored as ``<split>_<name>``.
    """
    arrays = {}
    splits = _nested(splits)
    for split, record in splits.items():
        if split not in SPLITS:
            raise ValueError(f"Unknown bank split: {split}")
        emb = _unit32(record["emb"], f"{split}_emb")
        columns = {key: np.asarray([str(value) for value in record[key]]) for key in ("ids", "sessions", "dates")}
        if any(len(values) != len(emb) for values in columns.values()):
            raise ValueError(f"{split}: metadata length differs from embedding count")
        if len(set(zip(columns["ids"].tolist(), columns["sessions"].tolist()))) != len(emb):
            raise ValueError(f"{split}: duplicate identity/session rows")
        arrays[f"{split}_emb"] = emb
        arrays.update({f"{split}_{key}": values for key, values in columns.items()})
        if record.get("emb_flip") is not None:
            flip = _unit32(record["emb_flip"], f"{split}_emb_flip")
            if flip.shape != emb.shape:
                raise ValueError(f"{split}: flip embeddings differ in shape")
            arrays[f"{split}_emb_flip"] = flip
        for name, values in (record.get("extra") or {}).items():
            values = np.asarray(values)
            if name in RECORD_KEYS or values.dtype == object or len(values) != len(emb):
                raise ValueError(f"{split}: extra array {name!r} must be a per-row non-object array")
            arrays[f"{split}_{name}"] = values
    dims = {array.shape[1] for key, array in arrays.items() if key.endswith("_emb")}
    if len(dims) > 1:
        raise ValueError("All splits of one bank must share an embedding dimension")
    meta = {"bank_format": BANK_FORMAT, **meta, "splits": sorted(splits)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, meta=np.array(json.dumps(meta, sort_keys=True, allow_nan=False)), **arrays)
    temporary.replace(path)
    return path


def load_bank(path: str | Path) -> dict:
    """Return ``{"meta": dict, "splits": {split: {emb, ids, sessions, dates, emb_flip|None}}, "path"}``."""
    with np.load(path, allow_pickle=False) as stored:
        meta = json.loads(str(stored["meta"]))
        splits = {}
        for split in SPLITS:
            if f"{split}_emb" not in stored.files:
                continue
            standard = {f"{split}_{key}" for key in RECORD_KEYS}
            others = [other for other in SPLITS if other != split and other.startswith(split)]
            extra = {name[len(split) + 1:]: stored[name] for name in stored.files
                     if name.startswith(f"{split}_") and name not in standard
                     and not any(name.startswith(f"{other}_") for other in others)}
            splits[split] = {"extra": extra, "emb": stored[f"{split}_emb"].astype(np.float32),
                             "ids": stored[f"{split}_ids"].astype(str).tolist(),
                             "sessions": stored[f"{split}_sessions"].astype(str).tolist(),
                             "dates": stored[f"{split}_dates"].astype(str).tolist(),
                             "emb_flip": (stored[f"{split}_emb_flip"].astype(np.float32)
                                          if f"{split}_emb_flip" in stored.files else None)}
    return {"meta": meta, "splits": splits, "path": str(path)}


def bank_rows(bank: dict, split: str) -> list[dict]:
    """Manifest-like rows (id, session, capture_date) for ``evaluate.evaluate_embeddings``."""
    record = bank["splits"][split]
    return [{"id": i, "session": s, "capture_date": d}
            for i, s, d in zip(record["ids"], record["sessions"], record["dates"])]


def bank_source_sha(bank_or_meta: dict) -> str:
    meta = bank_or_meta.get("meta", bank_or_meta)
    value = meta.get("checkpoint_sha256") or meta.get("onnx_sha256")
    if not value:
        raise ValueError("Bank meta lacks checkpoint_sha256/onnx_sha256")
    return value


def checkpoint_dataset(checkpoint: dict, manifest: str | Path, data_root: str | Path,
                       landmarks_csv: str | Path | None = None, axes: dict | None = None) -> FaceDataset:
    """Evaluation dataset with the checkpoint's own preprocessing variant (never augmented)."""
    config = checkpoint["config"]
    variant = config.get("preprocess_variant") or DEFAULT_VARIANT
    if variant == DEFAULT_VARIANT:
        extra = {}
        if config.get("normal_normalization") is not None:  # the frame rotation needs the measured depth channel
            extra = {"normal_normalization": config["normal_normalization"], "axes": axes or checkpoint.get("normal_axes")}
        return FaceDataset(manifest, data_root, config["image_size"], config["modality"],
                           albedo_normalization=config.get("albedo_normalization"), **extra)
    from .data import dataset_options
    options = dataset_options(config, train=False, axes=axes or checkpoint.get("normal_axes"),
                              landmarks_csv=landmarks_csv)
    options.pop("augmentation", None)
    return FaceDataset(manifest, data_root, config["image_size"], config["modality"], **options)


def model_output_unit(vectors: torch.Tensor) -> np.ndarray:
    """Same float32 arithmetic as evaluate.extract_embeddings (bank and runtime share it)."""
    vectors = vectors.float().cpu().numpy()
    if not np.isfinite(vectors).all():
        raise FloatingPointError("Nonfinite embedding")
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths < 1e-8):
        raise FloatingPointError("Zero embedding")
    return vectors / lengths[:, None]


@torch.inference_mode()
def _embed_dataset(model, dataset, device: str, batch_size: int, axes: dict | None,
                   progress_every: int = 0) -> tuple[np.ndarray, np.ndarray | None, float]:
    if axes is not None:
        from .normal_axes import hflip_input
    plain, flipped, start, seen = [], [], time.perf_counter(), 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(0))
    for inputs, _, _ in loader:
        inputs = inputs.to(device)
        plain.append(model_output_unit(model.embed(inputs)))
        if axes is not None:
            # Albedo-only inputs are plain gray images: mirror without touching any normal channel.
            mirrored = inputs.flip(-1) if getattr(model, "modality", None) == "albedo" else hflip_input(inputs, axes)
            flipped.append(model_output_unit(model.embed(mirrored)))
        seen += len(inputs)
        if progress_every and seen % progress_every < len(inputs):
            print(json.dumps({"embedded": seen, "of": len(dataset),
                              "seconds": round(time.perf_counter() - start, 1)}), flush=True)
    seconds = time.perf_counter() - start
    return (_unit32(np.concatenate(plain), "embeddings"),
            _unit32(np.concatenate(flipped), "flip embeddings") if flipped else None, seconds)


def extract_checkpoint_bank(checkpoint_path: str | Path, manifests: dict[str, str | Path],
                            data_root: str | Path, device: str = "cpu", batch_size: int = 16,
                            axes: dict | None = None, splits: tuple[str, ...] | list[str] | None = None,
                            source_name: str | None = None, landmarks_csv: str | Path | None = None,
                            progress_every: int = 0) -> dict:
    """Embed manifests with one checkpoint; ``axes`` adds physically-correct flip-TTA arrays."""
    from .evaluate import load_checkpoint
    splits = list(splits or [split for split in SPLITS if split in manifests])
    unknown = set(splits) - set(SPLITS)
    if unknown or not splits:
        raise ValueError(f"Unknown or empty splits: {sorted(unknown)}")
    checkpoint_sha = sha256_file(checkpoint_path)
    checkpoint, model = load_checkpoint(checkpoint_path, device)
    class_ids = set(checkpoint["class_map"])
    records, timing = {}, {}
    for split in splits:
        dataset = checkpoint_dataset(checkpoint, manifests[split], data_root, landmarks_csv, axes)
        if split != "train" and class_ids & {row["id"] for row in dataset.rows}:
            raise ValueError(f"{split} identities overlap the checkpoint training classes")
        emb, flip, seconds = _embed_dataset(model, dataset, device, batch_size, axes, progress_every)
        records[split] = {"emb": emb, "emb_flip": flip, "ids": [r["id"] for r in dataset.rows],
                          "sessions": [r["session"] for r in dataset.rows],
                          "dates": [r["capture_date"] for r in dataset.rows]}
        timing[split] = {"images": len(dataset), "seconds": seconds,
                         "seconds_per_image": seconds / max(1, len(dataset)),
                         "forward_passes_per_image": 2 if flip is not None else 1,
                         "alignment": getattr(dataset, "alignment_summary", None)}
    config = checkpoint["config"]
    meta = {"source_name": source_name or Path(checkpoint_path).parent.name + "_" + Path(checkpoint_path).stem,
            "kind": "checkpoint", "checkpoint_sha256": checkpoint_sha,
            "checkpoint_file": Path(checkpoint_path).name, "epoch": int(checkpoint["epoch"]) + 1,
            "preprocess_version": checkpoint["preprocess_version"],
            "preprocess_variant": config.get("preprocess_variant") or DEFAULT_VARIANT,
            "architecture_version": checkpoint["architecture_version"],
            "model": config["model"], "modality": config["modality"],
            "embedding_dim": int(config["embedding_dim"]), "axes": axes,
            "manifest_sha256": {split: sha256_file(manifests[split]) for split in splits},
            "device": device, "timing": timing,
            "created_utc": datetime.now(timezone.utc).isoformat()}
    return {"meta": meta, "splits": records}


def write_bank(bank: dict, path: str | Path) -> Path:
    return save_bank(path, bank["splits"], bank["meta"])
