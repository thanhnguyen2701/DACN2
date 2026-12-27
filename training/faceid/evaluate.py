"""Identity ranking, gallery ArcFace loss, and validation-only calibration."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import FaceDataset, KNOWN_PREPROCESS_VERSIONS, PREPROCESS_VERSION, dataset_options, preprocess_version_for, sha256_file
from .losses import arcface_logits
from .models import ARCHITECTURE_VERSION, build_model


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[dict, torch.nn.Module]:
    # All checkpoint fields are tensors or primitive containers; no executable pickle.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    # Any installed variant loads; build datasets with data.dataset_options(checkpoint["config"]).
    if checkpoint.get("preprocess_version") not in KNOWN_PREPROCESS_VERSIONS:
        raise ValueError("Checkpoint preprocessing version differs from installed code")
    if checkpoint["preprocess_version"] != preprocess_version_for(checkpoint.get("config", {})):
        raise ValueError("Checkpoint preprocessing version disagrees with its config preprocess_variant")
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("Checkpoint architecture version differs from installed code")
    model = build_model(checkpoint["config"], len(checkpoint["class_map"]), reload_weights=True)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    return checkpoint, model


@torch.inference_mode()
def extract_embeddings(model, dataset: FaceDataset, device: str,
                       batch_size: int = 16, workers: int = 0) -> np.ndarray:
    model.eval()
    result = []
    for inputs, _, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                   num_workers=workers, generator=torch.Generator().manual_seed(0)):
        vectors = model.embed(inputs.to(device)).float().cpu().numpy()
        if not np.isfinite(vectors).all():
            raise FloatingPointError("Nonfinite embedding during evaluation")
        lengths = np.linalg.norm(vectors, axis=1)
        if np.any(lengths < 1e-8):
            raise FloatingPointError("Zero embedding during evaluation")
        result.append(vectors / lengths[:, None])
    return np.concatenate(result, axis=0)


def _unit(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be a finite 2D matrix")
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths <= 1e-8):
        raise ValueError("Embeddings must have nonzero norm")
    return vectors / lengths[:, None]


def identification_metrics(gallery: np.ndarray, gallery_ids: list[str],
                           probe: np.ndarray, probe_ids: list[str],
                           allowed: np.ndarray | None = None) -> dict:
    """Rank identities; macro accuracy gives each eligible probe ID equal weight."""
    gallery, probe = _unit(gallery), _unit(probe)
    if len(gallery_ids) != len(gallery) or len(probe_ids) != len(probe):
        raise ValueError("Identity count and embedding count differ")
    scores = probe @ gallery.T
    if allowed is not None:
        if allowed.shape != scores.shape:
            raise ValueError("Allowed-pair mask shape differs from score matrix")
        scores = np.where(allowed, scores, -np.inf)
    identities = sorted(set(gallery_ids))
    identity_scores = np.column_stack([
        scores[:, np.array(gallery_ids) == identity].max(axis=1) for identity in identities])
    eligible = np.array([identity in identities and np.isfinite(identity_scores[i, identities.index(identity)])
                         for i, identity in enumerate(probe_ids)])
    if not eligible.any():
        return {"probe_count": 0, "identity_count": 0, "excluded_probe_count": len(probe),
                "macro_rank1": None, "macro_rank5": None, "reason": "No genuine eligible pairs"}
    ranked = np.argsort(-identity_scores[eligible], axis=1, kind="stable")
    true_columns = np.array([identities.index(identity) for identity, keep in zip(probe_ids, eligible) if keep])
    ranks = np.argmax(ranked == true_columns[:, None], axis=1) + 1
    effective_rank5 = min(5, len(identities))
    eligible_ids = np.asarray(probe_ids)[eligible]
    probe_identities = sorted(set(eligible_ids))
    macro_rank1 = float(np.mean([np.mean(ranks[eligible_ids == identity] == 1)
                                for identity in probe_identities]))
    macro_rank5 = float(np.mean([np.mean(ranks[eligible_ids == identity] <= effective_rank5)
                                for identity in probe_identities]))
    cmc = {str(rank): float(np.mean(ranks <= rank)) for rank in range(1, min(20, len(identities)) + 1)}
    top_scores = identity_scores[eligible].max(axis=1)
    top_ties = ((identity_scores[eligible] == top_scores[:, None]).sum(axis=1) > 1).sum()
    return {"probe_count": int(eligible.sum()), "identity_count": len(probe_identities),
            "excluded_probe_count": int((~eligible).sum()),
            "gallery_identity_count": len(identities), "gallery_template_count": len(gallery),
            "rank1": float(np.mean(ranks == 1)), "rank5": float(np.mean(ranks <= effective_rank5)),
            "macro_rank1": macro_rank1, "macro_rank5": macro_rank5,
            "macro_averaging": "mean per-identity accuracy over identities with eligible probes; each identity has equal weight",
            "rank5_effective_k": effective_rank5, "cmc": cmc,
            "mean_correct_identity_rank": float(ranks.mean()), "top_score_tie_count": int(top_ties),
            "matching": "unit embedding cosine; identity score=max template score; stable ID tie order",
            "threshold_used": False}


def verification_metrics(scores: np.ndarray, genuine: np.ndarray,
                         far_targets=(0.001, 0.01, 0.1)) -> dict:
    """Empirical ROC with tie groups; no parametric tail extrapolation."""
    scores, genuine = np.asarray(scores).ravel(), np.asarray(genuine, dtype=bool).ravel()
    valid = np.isfinite(scores)
    scores, genuine = scores[valid], genuine[valid]
    positives, negatives = int(genuine.sum()), int((~genuine).sum())
    if not positives or not negatives:
        return {"genuine_pairs": positives, "impostor_pairs": negatives,
                "reason": "ROC requires both genuine and impostor pairs"}
    order = np.argsort(-scores, kind="stable")
    ordered_scores, ordered_labels = scores[order], genuine[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered_scores) != 0), len(scores) - 1]
    tpr = np.r_[0.0, np.cumsum(ordered_labels)[ends] / positives]
    fpr = np.r_[0.0, np.cumsum(~ordered_labels)[ends] / negatives]
    thresholds = np.r_[np.nextafter(ordered_scores[0], np.inf), ordered_scores[ends]]
    difference = fpr - (1 - tpr)
    crossing = int(np.flatnonzero(difference >= 0)[0])
    if crossing == 0:
        eer, eer_threshold = float(fpr[0]), float(thresholds[0])
    else:
        a, b = crossing - 1, crossing
        fraction = -difference[a] / (difference[b] - difference[a])
        eer = float(fpr[a] + fraction * (fpr[b] - fpr[a]))
        eer_threshold = float(thresholds[a] + fraction * (thresholds[b] - thresholds[a]))
    operating_points = {}
    for target in far_targets:
        index = int(np.flatnonzero(fpr <= target)[-1])
        operating_points[str(target)] = {"tar": float(tpr[index]), "observed_far": float(fpr[index]),
                                         "threshold": float(thresholds[index]),
                                         "false_accepts": int(round(fpr[index] * negatives)),
                                         "far_resolution": 1 / negatives,
                                         "target_resolved": bool(target >= 1 / negatives)}
    return {"genuine_pairs": positives, "impostor_pairs": negatives, "eer_interpolated": eer,
            "eer_threshold_interpolated": eer_threshold, "tar_at_far": operating_points,
            "auc": float(np.trapezoid(tpr, fpr)),
            "roc": {"far": fpr.tolist(), "tar": tpr.tolist(), "threshold": thresholds.tolist()},
            "uncertainty_note": "Pairs share identities/sessions; point estimates are not independent trials."}


def evaluate_embeddings(gallery: np.ndarray, gallery_rows: list[dict],
                        probe: np.ndarray, probe_rows: list[dict],
                        include_verification: bool = True,
                        arcface_scale: float = 64.0, arcface_margin: float = 0.5) -> dict:
    """Evaluate unseen IDs using gallery templates as fixed ArcFace references.

    Evaluation labels in manifests are deliberately -1 because these identities
    are absent from the training classifier. Rebuild local targets from gallery
    IDs; the training classifier is never used or fitted on this split. The loss
    uses max cosine per identity, matching the existing retrieval score rule.
    """
    gallery, probe = _unit(gallery), _unit(probe)
    if len(gallery_rows) != len(gallery) or len(probe_rows) != len(probe):
        raise ValueError("Identity count and embedding count differ")
    if gallery.shape[1] != probe.shape[1]:
        raise ValueError("Gallery and probe embedding dimensions differ")
    gid, pid = [row["id"] for row in gallery_rows], [row["id"] for row in probe_rows]
    gkeys = {(row["id"], row["session"]) for row in gallery_rows}
    if gkeys & {(row["id"], row["session"]) for row in probe_rows}:
        raise ValueError("Gallery and probe contain the same identity/session")
    if not set(pid).issubset(gid):
        raise ValueError("Closed-set probes require every identity in gallery")
    identities = sorted(set(gid))
    if len(identities) < 2:
        raise ValueError("Gallery ArcFace loss requires at least two gallery identities")
    if not len(probe):
        raise ValueError("Gallery ArcFace loss requires at least one probe")
    result = {"closed_set": identification_metrics(gallery, gid, probe, pid)}
    # Select cross-day genuine probes, preserving the entire competing gallery.
    # Removing same-day impostor templates would make the ranking task easier.
    gallery_dates = {identity: {row["capture_date"] for row in gallery_rows if row["id"] == identity}
                     for identity in set(gid)}
    crossday = np.array([row["capture_date"] not in gallery_dates[row["id"]]
                         for row in probe_rows], dtype=bool)
    crossday_metric = identification_metrics(gallery, gid, probe[crossday],
                                              [identity for identity, keep in zip(pid, crossday) if keep])
    crossday_metric["excluded_probe_count"] = int((~crossday).sum())
    crossday_metric["probe_selection"] = "capture date differs from all same-ID gallery dates; full gallery retained"
    result["cross_day_closed_set"] = crossday_metric
    # Fixed gallery references are recomputed for each evaluated model. This is
    # a held-out retrieval diagnostic, not CE against train-only class weights.
    scores = probe @ gallery.T
    identity_scores = np.clip(np.column_stack([
        scores[:, np.array(gid) == identity].max(axis=1) for identity in identities]), -1.0, 1.0)
    identity_columns = {identity: column for column, identity in enumerate(identities)}
    targets = torch.tensor([identity_columns[identity] for identity in pid], dtype=torch.long)
    with torch.inference_mode():
        logits = arcface_logits(torch.from_numpy(identity_scores), targets,
                                scale=arcface_scale, margin=arcface_margin)
        losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    if not torch.isfinite(losses).all():
        raise FloatingPointError("Nonfinite gallery ArcFace loss during evaluation")
    result.update({
        "loss": float(losses.mean()), "loss_type": "gallery_arcface",
        "cross_day_loss": float(losses[torch.from_numpy(crossday)].mean()) if crossday.any() else None,
        "loss_details": {
            "scale": float(arcface_scale), "margin": float(arcface_margin),
            "class_count": len(identities), "probe_count": len(probe),
            "cross_day_probe_count": int(crossday.sum()),
            "identity_score": "maximum cosine over unit gallery templates for each identity",
            "target_mapping": "sorted gallery identity IDs; manifest label and training classifier unused",
            "reference_rule": "fixed gallery embeddings; no fitted class centers or split optimization",
            "center_rule": "no centroids; maximum cosine over each identity's unit gallery templates",
            "comparability_note": "Track within the same split, gallery, scale and margin. Gallery loss is not "
                                  "directly comparable to training classifier loss or a split with different IDs/templates.",
        },
    })
    if include_verification:
        genuine = np.array(pid)[:, None] == np.array(gid)[None, :]
        result["verification"] = verification_metrics(scores, genuine)
        result["cross_day_verification"] = verification_metrics(scores[crossday], genuine[crossday])
    return result


def evaluate_model(model, gallery_dataset: FaceDataset, probe_dataset: FaceDataset,
                   device: str, batch_size: int, workers: int = 0,
                   include_verification: bool = False,
                   arcface_scale: float = 64.0, arcface_margin: float = 0.5) -> tuple[dict, np.ndarray, np.ndarray]:
    gallery = extract_embeddings(model, gallery_dataset, device, batch_size, workers)
    probe = extract_embeddings(model, probe_dataset, device, batch_size, workers)
    return evaluate_embeddings(gallery, gallery_dataset.rows, probe, probe_dataset.rows,
                               include_verification, arcface_scale, arcface_margin), gallery, probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gallery")
    parser.add_argument("--probe")
    parser.add_argument("--data-root")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--calibrate-threshold", action="store_true")
    parser.add_argument("--threshold-report", help="Apply previously calibrated validation thresholds")
    parser.add_argument("--templates-output", help="Save gallery embeddings as safe npz")
    parser.add_argument("--landmarks-csv", help="landmarks_5pt.csv for landmark_align_v1 checkpoints (overrides config path)")
    parser.add_argument("--axes", help="Normal axes json (default: the checkpoint's stored normal_axes)")
    args = parser.parse_args()
    if args.calibrate_threshold and args.split != "validation":
        parser.error("Thresholds may only be calibrated on validation")
    start = time.perf_counter()
    checkpoint, model = load_checkpoint(args.checkpoint, args.device)
    config = checkpoint["config"]
    torch.set_num_threads(int(config.get("num_threads", config.get("cpu_threads", 4))))
    gallery_path = args.gallery or config["validation_gallery_manifest"]
    probe_path = args.probe or config["validation_probe_manifest"]
    if args.split == "test" and (not args.gallery or not args.probe):
        parser.error("Test evaluation requires explicit held-out gallery/probe paths")
    if args.calibrate_threshold:
        for key, path in [("validation_gallery_manifest", gallery_path), ("validation_probe_manifest", probe_path)]:
            if sha256_file(path) != checkpoint["manifest_sha256"][key]:
                parser.error("Threshold calibration requires the checkpoint's validation manifests")
    data_root = args.data_root or config["data_root"]
    # Build inputs with the checkpoint's own preprocessing variant (never train augmentation).
    options = dataset_options(config, axes=None if args.axes else checkpoint.get("normal_axes"),
                              landmarks_csv=args.landmarks_csv, axes_path=args.axes)
    gallery_data = FaceDataset(gallery_path, data_root, config["image_size"], config["modality"], **options)
    probe_data = FaceDataset(probe_path, data_root, config["image_size"], config["modality"], **options)
    preprocess_version = checkpoint["preprocess_version"]
    if set(checkpoint["class_map"]) & {row["id"] for row in gallery_data.rows + probe_data.rows}:
        raise ValueError("Evaluation identities overlap training classifier identities")
    report, gallery, probe = evaluate_model(model, gallery_data, probe_data, args.device,
                                            config["batch_size"], config.get("workers", 0),
                                            include_verification=args.calibrate_threshold,
                                            arcface_scale=config.get("arcface_scale", 64.0),
                                            arcface_margin=config.get("arcface_margin", 0.5))
    report.update({"split": args.split, "checkpoint_sha256": sha256_file(args.checkpoint),
                   "checkpoint_epoch": checkpoint["epoch"] + 1,
                   "selection_metric": config.get("selection_metric", "validation.closed_set.rank1"),
                   "manifest_sha256": checkpoint["manifest_sha256"],
                   "gallery_manifest_sha256": sha256_file(gallery_path),
                   "probe_manifest_sha256": sha256_file(probe_path),
                   "preprocess_version": preprocess_version, "preprocess_variant": options["preprocess_variant"],
                   "alignment_summary": gallery_data.alignment_summary and {
                       "gallery": gallery_data.alignment_summary, "probe": probe_data.alignment_summary},
                   "model": config["model"],
                   "modality": config["modality"], "pipeline_only": config["model"] == "tiny_conv"})
    if args.calibrate_threshold:
        report["threshold_calibrated_on"] = "validation"
    if args.threshold_report:
        calibration = json.loads(Path(args.threshold_report).read_text(encoding="utf-8"))
        if calibration.get("threshold_calibrated_on") != "validation":
            raise ValueError("Threshold report was not calibrated on validation")
        if calibration.get("checkpoint_sha256") != report["checkpoint_sha256"]:
            raise ValueError("Threshold report belongs to a different checkpoint")
        scores = _unit(probe) @ _unit(gallery).T
        genuine = np.array([r["id"] for r in probe_data.rows])[:, None] == np.array([r["id"] for r in gallery_data.rows])[None, :]
        points = calibration["verification"]["tar_at_far"]
        applied = {}
        for target, point in points.items():
            accepted = scores >= point["threshold"]
            applied[target] = {"threshold": point["threshold"], "tar": float(accepted[genuine].mean()),
                               "far": float(accepted[~genuine].mean()) if (~genuine).any() else None}
        report["validation_threshold_application"] = applied
    if args.templates_output:
        target = Path(args.templates_output)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, embeddings=gallery,
                            identities=np.array([r["id"] for r in gallery_data.rows]),
                            sessions=np.array([r["session"] for r in gallery_data.rows]),
                            metadata=np.array(json.dumps({"checkpoint_sha256": report["checkpoint_sha256"],
                                                          "preprocess_version": preprocess_version})))
    report["wall_seconds"] = time.perf_counter() - start
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(target), "loss": report["loss"], "loss_type": report["loss_type"],
                      "cross_day_loss": report["cross_day_loss"], "rank1": report["closed_set"].get("rank1"),
                      "checkpoint_epoch": report["checkpoint_epoch"],
                      "checkpoint_sha256": report["checkpoint_sha256"], "selection_metric": report["selection_metric"],
                      "gallery_manifest_sha256": report["gallery_manifest_sha256"],
                      "probe_manifest_sha256": report["probe_manifest_sha256"],
                      "pipeline_only": report["pipeline_only"], "wall_seconds": report["wall_seconds"]}))


if __name__ == "__main__":
    main()
