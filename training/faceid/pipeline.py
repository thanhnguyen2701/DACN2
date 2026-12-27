"""Release packaging and the deployable enroll/identify fusion pipeline.

Release layout (``release/v1.0``)::

  models/<source>.pt   inference-only checkpoints (load with evaluate.load_checkpoint)
  fr/<source>.onnx     face-recognition ONNX models for the albedo branch
  stats/<source>.npz   train-mean (centering) and train cohort (T/Z/S-norm)
  fusion.json          sources, weights, normalization, thresholds, axes, versions
  MODEL_CARD.md        Vietnamese model card
  checksums.json       sha256 of every file above

The runtime scores with the same fusion.py functions used for validation
selection, so an enrolled gallery reproduces validation fused scores exactly.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import fusion
from .data import PREPROCESS_VERSION, apply_albedo_normalization, apply_normal_normalization, preprocess_arrays, sha256_file
from .embedding_bank import DEFAULT_VARIANT, bank_source_sha, load_bank, model_output_unit

RELEASE_FORMAT = "faceid_release_v1"
TRAINING_ONLY_KEYS = ("optimizer_state", "scaler_state", "rng_state", "raw_model_state", "ema_state")
# ------------------------------------------------------------------ landmarks
def sample_five_points(landmarks, shape: tuple[int, int]) -> tuple[np.ndarray | None, str]:
    """Mesh txt path or 5 x 2 array -> (points, status) with landmarks.session_record's rules."""
    from .landmarks import five_points, parse_crop_landmarks
    if landmarks is None:
        return None, "missing"
    height, width = int(shape[0]), int(shape[1])
    if isinstance(landmarks, (str, Path)):
        try:
            box, mesh = parse_crop_landmarks(landmarks)
            points = five_points(mesh)
        except (OSError, ValueError):
            return None, "missing"
        if (box[2] - box[0], box[3] - box[1]) != (width, height):
            return None, "size_mismatch"
    else:
        points = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    if not ((points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)).all():
        return None, "out_of_crop"
    return points, "ok"


# ------------------------------------------------------------------ checkpoints
def strip_checkpoint(source: str | Path, destination: str | Path) -> dict:
    """Drop optimizer/scaler/RNG/EMA-resume state; keep everything load_checkpoint needs."""
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    stripped = {key: value for key, value in checkpoint.items() if key not in TRAINING_ONLY_KEYS}
    stripped.update({"inference_only": True, "stripped_from_sha256": sha256_file(source)})
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(stripped, temporary)
    temporary.replace(destination)
    reloaded = torch.load(destination, map_location="cpu", weights_only=True)
    if reloaded["model_state"].keys() != checkpoint["model_state"].keys() or not all(
            torch.equal(reloaded["model_state"][k], checkpoint["model_state"][k]) for k in checkpoint["model_state"]):
        raise ValueError("Stripped checkpoint weights differ from the source")
    return {"file": str(destination), "sha256": sha256_file(destination),
            "source_sha256": stripped["stripped_from_sha256"], "dropped": [k for k in TRAINING_ONLY_KEYS if k in checkpoint]}


def preprocess_for_checkpoint(normal: np.ndarray, albedo: np.ndarray | None, config: dict,
                              five_points: np.ndarray | None = None, axes: dict | None = None) -> tuple[torch.Tensor, str]:
    """Checkpoint input with its own variant (same rules as FaceDataset); returns (tensor, status)."""
    tensor, status = _geometry_for_checkpoint(normal, albedo, config, five_points, axes)
    tensor = apply_albedo_normalization(tensor, config["modality"], config.get("albedo_normalization"))
    return apply_normal_normalization(tensor, config["modality"], config.get("normal_normalization"), axes), status


def _geometry_for_checkpoint(normal, albedo, config, five_points, axes):
    variant = config.get("preprocess_variant") or DEFAULT_VARIANT
    if variant == DEFAULT_VARIANT:
        return preprocess_arrays(normal, albedo, config["image_size"], config["modality"]), "ok"
    if variant != "landmark_align_v1":
        raise ValueError(f"Unsupported preprocess_variant {variant}")
    if five_points is None:  # FaceDataset falls back to resize_pad for status != ok
        return preprocess_arrays(normal, albedo, config["image_size"], config["modality"]), "fallback_resize_pad"
    return preprocess_arrays(normal, albedo, config["image_size"], config["modality"],
                             eyes=np.asarray(five_points, dtype=np.float64)[:2], axes=axes), "aligned"


def _load_array(value) -> np.ndarray:
    return np.load(value, allow_pickle=False) if isinstance(value, (str, Path)) else np.asarray(value)


# --------------------------------------------------------------------- package
def _model_card(fusion_config: dict) -> str:
    rows = "\n".join(f"| {s['name']} | {s['kind']} | {w:.2f} | {s['flip_tta']} | {s['center']} | {s['normalization']} |"
                     for s, w in zip(fusion_config["sources"], fusion_config["weights"]))
    threshold = fusion_config.get("threshold") or {}
    validation = fusion_config.get("validation_metrics") or {}
    val_lines = "\n".join(f"- {key}: {value}" for key, value in validation.items()) or "- (không ghi)"
    return f"""# Thẻ mô hình {fusion_config['version']}

Nhận diện khuôn mặt 1:N tập đóng từ bản đồ pháp tuyến (photometric stereo) và albedo.

## Nguồn và trọng số ghép điểm

| Nguồn | Loại | Trọng số | Lật TTA | Trừ trung bình | Chuẩn hóa điểm |
|---|---|---|---|---|---|
{rows}

## Cách chọn

- Cấu hình được chọn **chỉ trên validation** rồi khóa (`lock_spec_sha256 = {fusion_config['lock_spec_sha256']}`).
- Test protocol v2 được đánh giá đúng một lần sau khi khóa; xem báo cáo test riêng.
- Ngưỡng người lạ: {threshold.get('value', 'không có')} (FPIR mục tiêu {threshold.get('fpir_target', '-')}, chọn trên validation, leave-one-identity-out).

## Chỉ số validation lúc khóa

{val_lines}

## Yêu cầu đầu vào

- `normal_map_new_crop.exr.npy` (H×W×3 float32, mã hóa [0,1], giải mã 2a−1) và `albedo_map_new_crop.exr.npy` cùng kích thước.
- Nguồn FR trên albedo cần 5 điểm mốc (MediaPipe 33/133, 362/263, 1, 61/291) trong hệ pixel của ảnh crop; thiếu điểm mốc thì dùng crop giữa và bị gắn cờ.
- Phiên bản tiền xử lý: {', '.join(sorted({s.get('preprocess_version') or '-' for s in fusion_config['sources']}))}.

## Giới hạn

- Huấn luyện và đánh giá trên Photoface; dữ liệu tháng 11 phải được tạo bằng cùng quy trình thu nhận và crop.
- Mô hình InsightFace (nếu có) chỉ dùng cho mục đích phi thương mại.
- Các ảnh probe cùng người không phải phép thử độc lập; khoảng tin cậy chỉ mang tính tham khảo.
"""


def package_release(lock_path: str | Path, out_dir: str | Path, model_files: dict[str, str | Path],
                    bank_files: dict[str, str | Path], open_set: dict | None = None, fpir_target: float | None = None,
                    axes: dict | None = None, version: str = "v1.0", validation_metrics: dict | None = None,
                    overwrite: bool = False) -> dict:
    """Assemble a self-verifying release from a selection lock and its banks."""
    lock = fusion.read_selection_lock(lock_path)
    spec = lock["spec"]
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    sources = []
    for source in spec["sources"]:
        name = source["name"]
        bank = load_bank(bank_files[name])
        model_path = Path(model_files[name])
        original_sha = sha256_file(model_path)
        if not (bank_source_sha(bank) == source["sha256"] == original_sha):
            raise ValueError(f"{name}: model file, bank and lock sha256 disagree")
        meta, entry = bank["meta"], {**source}
        if meta["kind"] == "checkpoint":
            info = strip_checkpoint(model_path, out / "models" / f"{name}.pt")
            entry.update({"kind": "checkpoint", "file": f"models/{name}.pt", "file_sha256": info["sha256"],
                          "preprocess_version": meta.get("preprocess_version", PREPROCESS_VERSION),
                          "preprocess_variant": meta.get("preprocess_variant", DEFAULT_VARIANT)})
            if source["flip_tta"] or entry["preprocess_variant"] == "landmark_align_v1":
                axes = axes or meta.get("axes") or torch.load(model_path, map_location="cpu",
                                                              weights_only=True).get("normal_axes")
                if not axes:
                    raise ValueError(f"{name}: flip-TTA/landmark alignment needs the measured normal axes")
                if meta.get("axes") and meta["axes"] != axes:
                    raise ValueError(f"{name}: bank was extracted with different normal axes")
        elif meta["kind"] == "fr_onnx":
            target = out / "fr" / f"{name}.onnx"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(model_path, target)
            entry.update({"kind": "fr_onnx", "file": f"fr/{name}.onnx", "file_sha256": sha256_file(target),
                          "preprocess_version": meta.get("preprocess_version")})
        else:
            raise ValueError(f"{name}: unsupported bank kind {meta['kind']}")
        state = fusion.source_state(bank, source)
        if state["mean"] is not None or state["cohort"] is not None:
            stats = out / "stats" / f"{name}.npz"
            stats.parent.mkdir(parents=True, exist_ok=True)
            arrays = {key: state[key].astype(np.float64) for key in ("mean", "cohort") if state[key] is not None}
            np.savez_compressed(stats, **arrays)
            entry["stats_file"] = f"stats/{name}.npz"
        entry["source_sha256"] = original_sha
        sources.append(entry)
    threshold = None
    if open_set is not None and fpir_target is not None:
        point = open_set["operating_points"][str(fpir_target)]
        threshold = {"value": point["threshold"], "fpir_target": fpir_target, "validation_fpir": point["fpir"],
                     "validation_fnir": point["fnir"], "calibrated_on": open_set.get("calibrated_on", "validation")}
    config = {"release_format": RELEASE_FORMAT, "version": version,
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "lock_spec_sha256": lock["spec_sha256"], "sources": sources, "weights": spec["weights"],
              "threshold": threshold, "open_set_operating_points": (open_set or {}).get("operating_points"),
              "axes": axes, "validation_metrics": validation_metrics,
              "landmark_requirements": {
                  "fr_onnx": "5 points from face_mesh_landmarks_crop.txt (eyes 33/133, 362/263; nose 1; mouth 61/291), "
                             "NPY crop pixel frame; missing -> center-crop fallback (flagged)",
                  "landmark_align_v1": "same 5 points; missing -> resize_pad fallback (flagged)"},
              "scoring": "per-source cosine -> normalization -> max over identity templates -> weighted sum"}
    (out / "fusion.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out / "MODEL_CARD.md").write_text(_model_card(config), encoding="utf-8")
    checksums = {path.relative_to(out).as_posix(): sha256_file(path)
                 for path in sorted(out.rglob("*")) if path.is_file() and path.name != "checksums.json"}
    (out / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    return config


def verify_release(release_dir: str | Path) -> dict:
    release = Path(release_dir)
    checksums = json.loads((release / "checksums.json").read_text(encoding="utf-8"))
    bad = [name for name, digest in checksums.items() if sha256_file(release / name) != digest]
    if bad:
        raise ValueError(f"Release files changed after packaging: {bad}")
    return checksums


# --------------------------------------------------------------------- runtime
class FusionPipeline:
    """Multi-template gallery; identify() ranks enrolled IDs and applies the release threshold."""

    def __init__(self, release_dir: Path, config: dict, sources: list[dict], device: str):
        self.release_dir, self.config, self.sources, self.device = release_dir, config, sources, device
        self.weights = [float(w) for w in config["weights"]]
        self.gallery_ids: list[str] = []
        self.templates: dict[str, list[np.ndarray]] = {s["name"]: [] for s in sources}
        self.last_flags: dict = {}

    @classmethod
    def load(cls, release_dir: str | Path, device: str = "cpu", verify: bool = True,
             providers: list[str] | None = None) -> "FusionPipeline":
        from .evaluate import load_checkpoint
        release = Path(release_dir)
        if verify:
            verify_release(release)
        config = json.loads((release / "fusion.json").read_text(encoding="utf-8"))
        if config.get("release_format") != RELEASE_FORMAT:
            raise ValueError("Unsupported release format")
        sources = []
        for entry in config["sources"]:
            state = {**fusion.validate_source_spec(entry), "mean": None, "cohort": None}
            if entry.get("stats_file"):
                with np.load(release / entry["stats_file"], allow_pickle=False) as stats:
                    state.update({key: stats[key] for key in ("mean", "cohort") if key in stats.files})
            runtime = {"name": entry["name"], "kind": entry["kind"], "state": state, "entry": entry}
            if entry["kind"] == "checkpoint":
                checkpoint, model = load_checkpoint(release / entry["file"], device)
                runtime.update({"model": model, "model_config": checkpoint["config"]})
            else:
                from .fr_albedo import FRModel
                runtime["model"] = FRModel(str(release / entry["file"]), providers)
            sources.append(runtime)
        return cls(release, config, sources, device)

    @torch.inference_mode()
    def embed(self, normal, albedo, landmarks=None) -> dict[str, np.ndarray]:
        """Per-source transformed unit embeddings (flip-TTA and centering applied)."""
        normal, albedo = _load_array(normal), _load_array(albedo)
        points, status = sample_five_points(landmarks, normal.shape[:2])
        result, flags = {}, {"landmarks": status}
        for source in self.sources:
            state = source["state"]
            if source["kind"] == "checkpoint":
                inputs, flags[source["name"]] = preprocess_for_checkpoint(normal, albedo, source["model_config"],
                                                                          points, self.config.get("axes"))
                inputs = inputs[None].to(self.device)
                emb = model_output_unit(source["model"].embed(inputs))
                flip = None
                if state["flip_tta"]:
                    from .normal_axes import hflip_input
                    flip = model_output_unit(source["model"].embed(hflip_input(inputs, self.config["axes"])))
            else:
                from .fr_albedo import prepare_session
                # Same alignment/fallback rule as fr_albedo.build_fr_bank.
                aligned, ok, _ = prepare_session(albedo, normal, {"status": status, "points": points})
                flags[source["name"]] = "aligned" if ok else "center_crop_fallback"
                batch = np.ascontiguousarray(aligned[None])
                if state["flip_tta"]:
                    emb, flip = source["model"].embed_pair(batch)
                else:
                    emb, flip = source["model"].embed(batch), None
            result[source["name"]] = fusion.transform_embeddings(emb, flip, state["flip_tta"], state["mean"])[0]
        self.last_flags = flags
        return result

    def _sample(self, sample) -> dict[str, np.ndarray]:
        if isinstance(sample, dict) and all(s["name"] in sample for s in self.sources) and "normal" not in sample:
            return {name: np.asarray(value, dtype=np.float64) for name, value in sample.items()}
        if isinstance(sample, dict):
            return self.embed(sample["normal"], sample["albedo"], sample.get("landmarks"))
        return self.embed(*sample)

    def enroll(self, identity: str, samples) -> int:
        """Add one template per sample (dict normal/albedo/landmarks, tuple, or precomputed embeddings)."""
        count = 0
        for sample in samples:
            embeddings = self._sample(sample)
            for name in self.templates:
                self.templates[name].append(np.asarray(embeddings[name], dtype=np.float64))
            self.gallery_ids.append(str(identity))
            count += 1
        return count

    def scores(self, sample) -> tuple[np.ndarray, list[str], dict[str, np.ndarray]]:
        if len(set(self.gallery_ids)) < 1:
            raise ValueError("Gallery is empty; enroll identities first")
        embeddings, per_source = self._sample(sample), {}
        identities = None
        for source in self.sources:
            gallery = np.stack(self.templates[source["name"]])
            matrix, identities = fusion.state_identity_scores(embeddings[source["name"]][None], gallery,
                                                              self.gallery_ids, source["state"])
            per_source[source["name"]] = matrix
        fused = fusion.fuse_scores([per_source[s["name"]] for s in self.sources], self.weights)
        return fused[0], identities, {name: matrix[0] for name, matrix in per_source.items()}

    def identify(self, sample, top_k: int = 5, threshold: float | str | None = "release") -> dict:
        """Ranked IDs (stable order on ties); accept when the top fused score >= threshold."""
        fused, identities, per_source = self.scores(sample)
        if threshold == "release":
            threshold = (self.config.get("threshold") or {}).get("value")
        order = np.argsort(-fused, kind="stable")[:top_k]
        ranked = [{"id": identities[i], "score": float(fused[i]),
                   "per_source": {name: float(values[i]) for name, values in per_source.items()}} for i in order]
        accepted = None if threshold is None else bool(ranked[0]["score"] >= float(threshold))
        return {"ranked": ranked, "top1": ranked[0]["id"], "threshold": threshold, "accepted": accepted,
                "decision": ranked[0]["id"] if accepted in (None, True) else None, "flags": dict(self.last_flags)}

    def save_gallery(self, path: str | Path):
        arrays = {f"emb_{name}": np.stack(values) for name, values in self.templates.items()}
        np.savez_compressed(path, ids=np.asarray(self.gallery_ids), meta=np.array(json.dumps(
            {"lock_spec_sha256": self.config["lock_spec_sha256"], "sources": [s["name"] for s in self.sources]})), **arrays)

    def load_gallery(self, path: str | Path):
        with np.load(path, allow_pickle=False) as stored:
            meta = json.loads(str(stored["meta"]))
            if meta["lock_spec_sha256"] != self.config["lock_spec_sha256"]:
                raise ValueError("Gallery was enrolled with a different release")
            self.gallery_ids = stored["ids"].astype(str).tolist()
            self.templates = {s["name"]: list(stored[f"emb_{s['name']}"].astype(np.float64)) for s in self.sources}


def release_digest(release_dir: str | Path) -> str:
    return hashlib.sha256((Path(release_dir) / "checksums.json").read_bytes()).hexdigest()
