"""Run CPU-only real-input pipeline checks and record experiment delivery evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import nbformat
import torch

from faceid.evaluate import load_checkpoint
from faceid.train import load_config, train
from tools.profile_gpu import profile
from tools.compare_experiments import compare

PROJECT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts/experiments/verification")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = PROJECT / "artifacts/arcface/smoke_protocol"
    if not (source / "test_probe.csv").is_file():
        raise FileNotFoundError("Prepare smoke with --include-test before this check")
    base = load_config(PROJECT / "training/configs/fusion_convnext_tiny.json")
    results, batch_sequences = {}, []
    for objective in ("cross_entropy", "arcface", "triplet", "supcon"):
        config = {**base, "model": "tiny_conv", "pretrained": False, "image_size": 32,
                  "embedding_dim": 16, "loss_type": objective, "epochs": 3, "freeze_epochs": 0,
                  "sampler_type": "pk", "pk_identities": 2, "pk_sessions": 2,
                  "batches_per_epoch": 3, "batch_size": 4, "device": "cpu", "amp": False,
                  "output_dir": str(output / "smoke" / objective), "monitor_test": True}
        for key, name in (("train_manifest", "train.csv"), ("validation_gallery_manifest", "validation_gallery.csv"),
                          ("validation_probe_manifest", "validation_probe.csv"),
                          ("test_gallery_manifest", "test_gallery.csv"), ("test_probe_manifest", "test_probe.csv")):
            config[key] = str(source / name)
        config_path = output / f"smoke_{objective}.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        report = train(config_path)
        checkpoint, _ = load_checkpoint(output / "smoke" / objective / "last.pt")
        batch_sequences.append([row["batch_sequence_sha256"] for row in checkpoint["history"]])
        if not report["training_complete"] or not report["all_applied_gradients_finite"]:
            raise ValueError(f"Incomplete/nonfinite pipeline: {objective}")
        if report["test_used_for_selection"] or report["last_test_loss"] is None:
            raise ValueError("Monitoring/selection contract failed")
        if objective in {"triplet", "supcon"} and any(row["train_accuracy"] is not None for row in checkpoint["history"]):
            raise ValueError("Metric objective reported classifier accuracy")
        measurement = profile(config_path, steps=1)
        (output / f"smoke_{objective}_profile.json").write_text(json.dumps(measurement, indent=2), encoding="utf-8")
        results[objective] = {"pipeline_only": True, "epochs": report["epochs_completed"],
                              "first_train_loss": checkpoint["history"][0]["train_loss"],
                              "last_train_loss": checkpoint["history"][-1]["train_loss"],
                              "last_validation_gallery_loss": report["last_validation_loss"],
                              "last_test_gallery_loss": report["last_test_loss"],
                              "finite_applied_gradients": report["all_applied_gradients_finite"],
                              "test_used_for_selection": report["test_used_for_selection"],
                              "profile_objective": measurement["loss_type"],
                              "objective_diagnostics": checkpoint["history"][-1]["objective_diagnostics"]}
    if any(sequence != batch_sequences[0] for sequence in batch_sequences[1:]):
        raise ValueError("CPU objective checks used different batch sequences")
    notebooks = []
    for path in sorted((PROJECT / "training/notebooks/experiments").glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                compile(cell.source, f"{path.name}:{index}", "exec")
        notebooks.append({"name": path.name, "sha256": digest(path),
                          "code_cells_compiled": sum(cell.cell_type == "code" for cell in notebook.cells)})
    if len(notebooks) != 7:
        raise ValueError("Expected six training notebooks plus one comparison")
    catalog_path = PROJECT / "training/configs/experiments/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    board = PROJECT / "Bao_cao_tong_hop/Bang_theo_doi_thuc_nghiem.csv"
    with board.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    by_id = {entry["experiment_id"]: entry for entry in catalog["experiments"]}
    for row in rows:
        if row["experiment_id"] == "B0":
            continue
        entry = by_id[row["experiment_id"]]
        row["code_status"] = "implemented_cpu_verified"
        row["run_status"] = "awaiting_gpu_lower_priority" if row["experiment_id"] == "B2" else "awaiting_gpu"
        row["config_path"] = "training/configs/experiments/" + entry["config"]
        if entry["group"] == "MULTI173":
            row["train_manifest"] = "artifacts/experiments/protocol/train_multisession.csv"
        row["notes"] = f"Runnable notebook {entry['notebook']}; GPU metrics pending; CPU results are pipeline checks only"
    with board.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = compare(catalog_path, PROJECT / "artifacts/experiments/runs", PROJECT / "artifacts/experiments/comparison")
    evidence = {"client_date": "2026-10-12", "cuda_available": torch.cuda.is_available(),
                "new_gpu_training_performed": False, "same_cpu_batch_sequences": True,
                "notebooks": notebooks, "objectives": results,
                "original_ce_notebook_sha256": digest(PROJECT / "training/notebooks/Train_2D_3D_Colab.ipynb"),
                "comparison_states": {row["experiment_id"]: row["run_status"] for row in summary["rows"]},
                "limitations": ["tiny_conv CPU tests verify plumbing, not ConvNeXt/Swin recognition quality",
                                "Colab GPU training, pretrained downloads, AMP and VRAM require actual runtime validation"]}
    (output / "pipeline_verification.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
